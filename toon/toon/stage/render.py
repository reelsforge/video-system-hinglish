"""CLI:  uv run python -m toon.stage.render <film> [--frames a:b] [--still N] [--preview] [-o out.mp4]

<film> is a module path (toon.films._stage_demo) or a short name under toon.films (_stage_demo).
--still N writes a PNG of frame N (next to the output, or -o path.png).
--preview renders at half size with a faster x264 preset.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from PIL import Image

from .encode import render_film, render_still, resolve_film


def main(argv=None):
    ap = argparse.ArgumentParser(prog="toon.stage.render")
    ap.add_argument("film")
    ap.add_argument("--frames", help="a:b frame range (b exclusive)")
    ap.add_argument("--still", type=int, help="render one frame to PNG")
    ap.add_argument("--preview", action="store_true", help="half size, fast preset")
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("-o", "--out")
    ap.add_argument("--audio")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--crf", type=int, default=17)
    args = ap.parse_args(argv)
    scale = args.scale if args.scale else (0.5 if args.preview else 1.0)
    mod = resolve_film(args.film)
    if args.still is not None:
        t = time.time()
        img = render_still(mod, args.still, scale)
        out = Path(args.out) if args.out else Path(getattr(mod, "out_path", "out.mp4")).with_name(
            f"{mod.__name__.split('.')[-1]}_still_{args.still:04d}.png")
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img).save(out)
        print(f"wrote {out} in {time.time() - t:.2f}s")
        return
    frames = None
    if args.frames:
        a, b = args.frames.split(":")
        frames = (int(a or 0), int(b) if b else mod.total_frames)
    out = args.out
    if out is None and args.preview:
        base = Path(getattr(mod, "out_path"))
        out = base.with_name(base.stem + "_preview.mp4")
    render_film(mod, out, audio=args.audio, workers=args.workers, preview_scale=scale, frames=frames,
                crf=args.crf if not args.preview else 23, preset="medium" if not args.preview else "veryfast")


if __name__ == "__main__":
    main()
