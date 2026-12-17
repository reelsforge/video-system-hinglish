"""Shared timing and timeline builder for the film nirma-detergent (24 fps, 1080 x 1920). Made by tools/new_film.py from
toon/toon/films/pet_rock/common.py: the slug is on one line, everything else is derived from it.

shots.py exports

    SHOTS: list[ShotDef]      # in story order, one per shot id in films/nirma-detergent/film.json
    def prewarm(): ...        # build the sprites the shots need (film.py also calls the library prewarms)

and film.py turns them into the module the renderer wants:

    cd toon && PYTHONPATH=. uv run python -m toon.stage.render toon.films.nirma_detergent.film --workers 4 [--preview]

Everything a shot needs about time comes from films/nirma-detergent/timings.json (written by audio/build.sh):

    R["S1"]            -> (start, end) frames of the shot, end exclusive (the last shot includes the tail)
    BEATS["S1"]        -> start frames of the sub-beats listed in the plan's "shot_beats"
    EV["rock_clunk"]   -> frame of a sound event from the plan's "events" (see EV_NOTES)
    wf("rock", after)  -> start frame of the first narrated word containing that text at or after frame `after`
    T.words            -> every narrated word with .w .start .end .f0 .f1
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from toon.core import Camera
from toon.stage import Shot, Timeline, set_fps
from toon.stage.captions import CaptionStyle
from toon.stage.finish import FinishParams
from toon.stage.timing import load_film_timing

SLUG = "nirma-detergent"

fps = set_fps(24)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FILM = ROOT / "films" / SLUG
OUT = FILM / "out"

if not (FILM / "timings.json").exists():
    raise FileNotFoundError(f"{FILM / 'timings.json'} is missing: narrate the film first "
                            f"(cd audio && ./build.sh ../films/{SLUG} --scratch)")
_d = json.loads((FILM / "timings.json").read_text())
T = load_film_timing(FILM / "timings.json")
W = T.words
TOTAL = int(round(float(_d["duration"]) * fps))

SHOT_IDS = [s["id"] for s in _d["shots"]]
_starts = [int(round(float(s["start"]) * fps)) for s in _d["shots"]]
R: dict[str, tuple[int, int]] = {
    sid: (_starts[k], _starts[k + 1] if k + 1 < len(_starts) else TOTAL) for k, sid in enumerate(SHOT_IDS)}
BEATS: dict[str, list[int]] = {
    s["id"]: [int(round(float(b["start"]) * fps)) for b in s["beats"]] for s in _d["shots"] if s.get("beats")}
EV: dict[str, int] = {e.id: e.frame for e in T.events}
EV_NOTES: dict[str, str] = {e.id: f"{e.kind} @ {e.time:.2f}s" for e in T.events}


def wf(text: str, after: int = 0) -> int:
    """Start frame of the first narrated word containing `text` (case-insensitive) at or after frame `after`."""
    t = text.lower()
    for w in W:
        if w.f0 >= after and t in w.w.lower():
            return w.f0
    raise KeyError(text)


def local(sid: str, i: int) -> tuple[int, int, float]:
    """(frame within the shot, shot length in frames, seconds within the shot)."""
    a, e = R[sid]
    return i - a, e - a, (i - a) / fps


@dataclass
class ShotDef:
    sid: str                                   # "S1", "S2", ...: the frame range comes from R[sid]
    scene: Callable                            # scene(i, cam) -> list[Placed]  or  (list[Placed], background_rgb)
    camera: object                             # a CameraRig (has .at(i)) or a callable camera(i) -> Camera
    background: tuple = (0, 0, 0)
    enter: object = None                       # the whip INTO this shot (blur_whip / zoom_whip / ZoomWhip), or None = cut
    clamp: Callable[[Camera], Camera] | None = None   # applied to the FINAL camera (after whips): keep set edges out
    caption_y: float | None = None             # fixed caption height (fraction of frame height); default 0.79
    keep_clear: object = None                  # callable(i) -> [screen boxes px] the caption must avoid
    name: str = ""


@dataclass
class _PRShot(Shot):
    clamp: object = None


class PRTimeline(Timeline):
    """Timeline that applies each shot's clamp to the final camera (after whips), then calls the scene."""

    def _raw(self, i: int):
        s = self.shot_at(i)
        cam = s.camera.at(i) if hasattr(s.camera, "at") else s.camera(i)
        for cut, w in self.whips:
            cam = w.apply(i, cam, cut)
        if getattr(s, "clamp", None) is not None:
            cam = s.clamp(cam)
        res = s.scene(i, cam)
        placed, bg = res if isinstance(res, tuple) else (res, s.background)
        return s, list(placed), cam, bg


# the pet-rock finish: the drawing stays crisp, a little grain and vignette
finish = FinishParams(ink_soften_px=0.25, unsharp_amount=0.0, rim_amount=0.0, mottle_amount=0.006,
                      mottle_size_px=40.0, chroma_blur_px=0.0, saturation=1.0, warmth=0.0,
                      black_lift=(0.0, 0.0, 0.0), bloom_threshold=0.92, bloom_amount=0.06,
                      vignette=0.11, grain_amount=0.011, grain_size_px=1.25)
caption_style = CaptionStyle(outline_px=7.0, embolden_px=2.5, shadow_px=5.0)

# captions stop when the narration stops: the tail belongs to the end card
CAPTIONS_END = W[-1].f1 + 8


def build_timeline(defs: list[ShotDef], captions: bool = True) -> PRTimeline:
    tl = PRTimeline(total_frames=TOTAL, captions=T.captions(end_frame=CAPTIONS_END) if captions else [])
    for d in defs:
        a, e = R[d.sid]
        tl.add(_PRShot(a, e, d.scene, d.camera, background=d.background, name=d.name or d.sid,
                       caption_y=d.caption_y, keep_clear=d.keep_clear, clamp=d.clamp), enter=d.enter)
    return tl


def film_globals(defs: list[ShotDef], out_name: str, prewarms=()) -> dict:
    """The attributes toon.stage.render needs from a film module; use as globals().update(film_globals(...))."""
    missing = [s for s in SHOT_IDS if s not in {d.sid for d in defs}]
    if missing:
        raise ValueError(f"timings.json has shots with no ShotDef in shots.py: {missing}")
    tl = build_timeline(defs)
    ranges = tl.shot_ranges()

    def prewarm():
        for fn in prewarms:
            fn()
        for a, e in ranges:
            for f in sorted({a, (a + e) // 2, e - 1}):
                tl.frame_spec(f)

    final_mix = FILM / "audio" / "mix.wav"
    audio = final_mix if final_mix.exists() else FILM / "audio" / "scratch_mix.wav"
    return dict(fps=fps, timeline=tl, frame_spec=tl.frame_spec, shots=ranges, total_frames=TOTAL,
                out_path=OUT / out_name, audio=audio, finish=finish,
                caption_style=caption_style, prewarm=prewarm)
