"""Render a film module to mp4: frames in parallel, one libx264 file per shot, concat by stream copy,
sound muxed last with the video stream copied.

A film module exposes:
    total_frames: int
    frame_spec(i) -> core.FrameSpec
optional:
    shots: list[(start, end)]      (or a `timeline` with shot_ranges()); default = 90-frame chunks
    finish: FinishParams           caption_style: CaptionStyle
    audio: path                    out_path: path
"""
from __future__ import annotations

import importlib
import multiprocessing as mp
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from types import ModuleType

import numpy as np

from ..core import HEIGHT, WIDTH
from .timebase import fps, set_fps

_W: dict = {}


def resolve_film(film: str | ModuleType) -> ModuleType:
    if isinstance(film, ModuleType):
        return film
    mod = _resolve(film)
    if hasattr(mod, "fps"):
        set_fps(mod.fps)
    return mod


def _resolve(film: str) -> ModuleType:
    for name in (film, f"toon.films.{film}", f"toon.films.{film}.film"):
        try:
            mod = importlib.import_module(name)
        except ModuleNotFoundError as e:
            if e.name and name.startswith(e.name):
                continue
            raise
        if hasattr(mod, "frame_spec"):
            return mod
        try:
            sub = importlib.import_module(name + ".film")
            if hasattr(sub, "frame_spec"):
                return sub
        except ModuleNotFoundError:
            pass
    raise ImportError(f"no film module with frame_spec() for {film!r}")


def film_shots(mod: ModuleType) -> list[tuple[int, int]]:
    if hasattr(mod, "shots"):
        return [tuple(s) for s in mod.shots]
    if hasattr(mod, "timeline"):
        return mod.timeline.shot_ranges()
    n = mod.total_frames
    return [(a, min(n, a + 90)) for a in range(0, n, 90)]


def prewarm(mod: ModuleType, shots) -> float:
    """Build sprites once in the parent (filling the disk sprite cache) before workers start:
    `film.prewarm()` if the film defines it, else the first frame of every shot."""
    import time as _t
    t = _t.time()
    if hasattr(mod, "prewarm"):
        mod.prewarm()
    else:
        for s, _ in shots:
            mod.frame_spec(s)
    return _t.time() - t


def _init_worker(film_name: str, scale: float, rate: int):
    import cv2
    cv2.setNumThreads(1)
    set_fps(rate)
    mod = resolve_film(film_name)
    _W["mod"] = mod
    _W["scale"] = scale


def _render_one(i: int) -> bytes:
    from .captions import DEFAULT_CAPTION_STYLE
    from .compose import render_frame
    from .finish import DEFAULT_FINISH
    mod = _W["mod"]
    img = render_frame(mod.frame_spec(i), scale=_W["scale"], finish=getattr(mod, "finish", DEFAULT_FINISH),
                       caption_style=getattr(mod, "caption_style", DEFAULT_CAPTION_STYLE))
    return img.tobytes()


def render_still(film: str | ModuleType, index: int, scale: float = 1.0) -> np.ndarray:
    from .captions import DEFAULT_CAPTION_STYLE
    from .compose import render_frame
    from .finish import DEFAULT_FINISH
    mod = resolve_film(film)
    return render_frame(mod.frame_spec(index), scale=scale, finish=getattr(mod, "finish", DEFAULT_FINISH),
                        caption_style=getattr(mod, "caption_style", DEFAULT_CAPTION_STYLE))


def _ffmpeg_writer(path: Path, w: int, h: int, crf: int, preset: str):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps()),
           "-i", "-", "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
           "-movflags", "+faststart", str(path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def render_film(film: str | ModuleType, out_path: str | Path | None = None, audio: str | Path | None = None,
                workers: int | None = None, preview_scale: float = 1.0, frames: tuple[int, int] | None = None,
                crf: int = 17, preset: str = "medium", verbose: bool = True) -> dict:
    """Render `film` to `out_path`. Returns stats {frames, seconds, s_per_frame, bytes}."""
    mod = resolve_film(film)
    if hasattr(mod, "fps"):
        set_fps(mod.fps)
    film_name = mod.__name__
    out_path = Path(out_path or getattr(mod, "out_path"))
    audio = audio if audio is not None else getattr(mod, "audio", None)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    a, b = frames if frames else (0, mod.total_frames)
    shots = [(max(s, a), min(e, b)) for s, e in film_shots(mod) if e > a and s < b]
    if not shots:
        shots = [(a, b)]
    w, h = int(round(WIDTH * preview_scale)), int(round(HEIGHT * preview_scale))
    w, h = w - w % 2, h - h % 2
    workers = workers or max(1, (os.cpu_count() or 4) - 1)
    tmp = Path(tempfile.mkdtemp(prefix=f".shots_{out_path.stem}_", dir=out_path.parent))
    t0 = time.time()
    warm = prewarm(mod, shots)
    if verbose:
        print(f"  prewarm {warm:.1f}s", flush=True)
    order = [i for s, e in shots for i in range(s, e)]
    shot_of = {}
    for k, (s, e) in enumerate(shots):
        for i in range(s, e):
            shot_of[i] = k
    files = [tmp / f"shot_{k:03d}.mp4" for k in range(len(shots))]
    # Films that prewarm can fork their workers: children inherit every sprite, set layer and lazily
    # built raster from the parent (copy-on-write), so they start instantly and share memory. Opt out
    # with `fork_workers = False` on the film or TOON_SPAWN=1.
    use_fork = getattr(mod, "fork_workers", hasattr(mod, "prewarm")) and not os.environ.get("TOON_SPAWN")
    if use_fork:
        import cv2
        cv2.setNumThreads(1)
    ctx = mp.get_context("fork" if use_fork else "spawn")
    cur, proc = -1, None
    with ctx.Pool(workers, initializer=_init_worker, initargs=(film_name, preview_scale, fps())) as pool:
        for n, (i, buf) in enumerate(zip(order, pool.imap(_render_one, order, chunksize=2))):
            k = shot_of[i]
            if k != cur:
                if proc:
                    proc.stdin.close()
                    proc.wait()
                proc = _ffmpeg_writer(files[k], w, h, crf, preset)
                cur = k
            if len(buf) != w * h * 3:  # odd preview sizes: crop to even
                arr = np.frombuffer(buf, np.uint8).reshape(int(round(HEIGHT * preview_scale)), int(round(WIDTH * preview_scale)), 3)
                buf = np.ascontiguousarray(arr[:h, :w]).tobytes()
            proc.stdin.write(buf)
            if verbose and n % 30 == 0:
                print(f"  frame {i} ({n + 1}/{len(order)})  {time.time() - t0:.1f}s", flush=True)
    if proc:
        proc.stdin.close()
        proc.wait()
    render_s = time.time() - t0
    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{f.name}'\n" for f in files))
    video = tmp / "video.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(video)], check=True)
    if audio:
        dur = (b - a) / fps()
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-ss", f"{a / fps():.3f}", "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0",
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-t", f"{dur:.3f}", "-movflags", "+faststart",
                        str(out_path)], check=True)
    else:
        shutil.move(str(video), str(out_path))
    shutil.rmtree(tmp, ignore_errors=True)
    stats = {"frames": len(order), "seconds": time.time() - t0, "render_seconds": render_s,
             "s_per_frame_wall": render_s / max(1, len(order)), "workers": workers, "bytes": out_path.stat().st_size,
             "out": str(out_path)}
    if verbose:
        print(f"wrote {out_path}  {stats['bytes'] / 1e6:.1f} MB  {len(order)} frames in {stats['seconds']:.1f}s "
              f"({stats['s_per_frame_wall']:.3f} s/frame wall, {workers} workers)")
    return stats


def contact_sheet(video: str | Path, out_png: str | Path | None = None, every_s: float = 1 / 3, cols: int = 8,
                  thumb_w: int = 216) -> Path:
    """Grid of frames every `every_s` seconds, each labelled with frame number and time (Pillow;
    this ffmpeg has no drawtext)."""
    from PIL import Image, ImageDraw, ImageFont
    video = Path(video)
    out_png = Path(out_png) if out_png else video.with_name(video.stem + "_contact.png")
    th = int(round(thumb_w * HEIGHT / WIDTH))
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"scale={thumb_w}:{th}", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, th, thumb_w, 3)
    step = every_s * fps()
    picks = [int(round(k * step)) for k in range(int(len(frames) / step) + 1) if int(round(k * step)) < len(frames)]
    rows = (len(picks) + cols - 1) // cols
    lab = 22
    sheet = Image.new("RGB", (cols * thumb_w, rows * (th + lab)), (24, 18, 16))
    d = ImageDraw.Draw(sheet)
    try:
        from ..fonts import truetype
        font = truetype("rounded_bold", 15)
    except (OSError, RuntimeError):
        font = ImageFont.load_default()
    for k, f in enumerate(picks):
        x, y = (k % cols) * thumb_w, (k // cols) * (th + lab)
        sheet.paste(Image.fromarray(frames[f]), (x, y + lab))
        d.text((x + 4, y + 3), f"f{f}  {f / fps():.2f}s", fill=(255, 226, 26), font=font)
    sheet.save(out_png)
    return out_png
