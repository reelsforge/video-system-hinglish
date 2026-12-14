"""Kon-Tiki animatic (storyboard roughs cut to the scratch narration).

    PYTHONPATH=. uv run python -m toon.stage.render kontiki_board          (from the toon/ folder)
    PYTHONPATH=. uv run python -m toon.films.kontiki_board.sheets          (board sheets, contact, timing table)

Shots, words and timings are read from films/kontiki-full/{film.json, timings.json} when this module is
imported, so a re-render re-times everything from whatever the sound worker last wrote.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from toon.core import Placed, Sprite
from toon.stage import CaptionStyle, FinishParams, Shot, Timeline, set_fps
from toon.stage.timing import captions_from_words

from . import timing as TM
from .kit import TINTS, Ctx
from .shots import BUILDERS

fps = set_fps(24)
T = TM.load()
OUT = TM.FILM / "out" / "board"
VERSION = "v2"
out_path = OUT / f"animatic_{VERSION}.mp4"
audio = T.audio
total_frames = T.total

ctx = {}
for st in T.shots:
    ctx[st.id] = Ctx(st, T.words, ctx)
plans = {st.id: BUILDERS[st.id](ctx[st.id]) for st in T.shots}


def _tint_sprite(rgb):
    a = np.zeros((96, 54, 4), np.uint8)
    a[..., :3] = rgb
    a[..., 3] = 255
    return Sprite(name="tint", rgba=a, pivot=(0.0, 0.0), px_per_unit=0.05)


TINT_SP = {k: _tint_sprite(v) for k, v in TINTS.items()}


def _scene(plan):
    tint = TINT_SP[plan.scene]

    def scene(i):
        pl = [p for lay in plan.layers if (p := lay.placed(i)) is not None]
        if plan.dynamic:
            pl += plan.dynamic(i)
        pl.append(Placed(tint, 0.0, 0.0, fixed=True, blend="multiply", tag="tint"))
        return pl, plan.bg
    return scene


def shot_captions():
    """Captions chunked inside each shot (a word belongs to the shot its first frame falls in), so no chunk
    spans a cut; each chunk ends at the next chunk, 14 frames after its last word, or at the cut."""
    caps = []
    for st in T.shots:
        ws = [w for w in T.words if st.f0 <= w.f0 < st.f1]
        if not ws:
            continue
        for cp in captions_from_words(ws, 3, tail_frames=14):
            cp.end_frame = min(cp.end_frame, st.f1)
            cp.start_frame = max(cp.start_frame, st.f0)
            if cp.end_frame > cp.start_frame:
                caps.append(cp)
    return caps


timeline = Timeline(total_frames=total_frames, captions=shot_captions())
for k, st in enumerate(T.shots):
    p = plans[st.id]
    timeline.add(Shot(st.f0, st.f1, _scene(p), p.rig, background=p.bg, name=st.id, caption_y=p.caption_y),
                 enter=p.enter if k else None)

frame_spec = timeline.frame_spec
shots = timeline.shot_ranges()

finish = FinishParams(ink_soften_px=0.35, unsharp_amount=0.3, rim_amount=0.0, mottle_amount=0.012, mottle_size_px=40.0,
                      chroma_blur_px=0.0, saturation=1.0, warmth=0.0, black_lift=(0.02, 0.02, 0.03), bloom_threshold=0.95,
                      bloom_amount=0.05, vignette=0.06, grain_amount=0.01, grain_size_px=1.4)
caption_style = CaptionStyle(outline_px=7.0, embolden_px=2.5, shadow_px=5.0)


def all_layers():
    return [lay for p in plans.values() for lay in p.layers]


def prewarm():
    """Rasterise every layer (threads: rsvg-convert runs in subprocesses) and build their mip chains in the
    parent so forked workers share them."""
    lays = all_layers()
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda l_: l_.sprite, lays))
    from toon.stage.compose import _pyramid
    for l_ in lays:
        _pyramid(l_.sprite.rgba)
    for sp in TINT_SP.values():
        _pyramid(sp.rgba)
