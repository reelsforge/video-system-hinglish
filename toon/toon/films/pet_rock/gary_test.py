"""Gary test reel: the bust (tired -> blink -> idea brow pop -> grin, slow push-in), then the figure poses.

    cd toon && PYTHONPATH=. uv run python -m toon.stage.render toon.films.pet_rock.gary_test --workers 3
8 s, 24 fps, 1080x1920 -> films/pet-rock/out/gary/gary_test.mp4
"""
from __future__ import annotations

import math
from dataclasses import replace

from toon.core import Camera
from toon.stage import CameraRig, Shot, Timeline, set_fps, zoom_whip
from toon.stage.anim import progress
from toon.stage.camera import clamp_camera
from toon.stage.captions import CaptionStyle
from toon.stage.finish import FinishParams
from toon.films.pet_rock import gary as G
from toon.films.pet_rock import gary_fig as GF

fps = set_fps(24)
out_path = G.OUTDIR / "gary_test.mp4"
BG = (31, 79, 184)                   # cobalt
A_END = 108                          # 4.5 s of bust
total_frames = 192                   # 8.0 s

# ------------------------------------------------------------------ shot A: the bust
BS = 1.30                            # bust scale: head ~1170 units
BLINK_T = 1.05
IDEA_F = 46                          # the idea lands (frame)
GRIN_F = 80


def a_args(i: int) -> dict:
    t = i / fps
    st: dict = {}
    mv: dict = {}
    if i < IDEA_F:
        expr = "tired"
        st.update(G.blink_state(t, [BLINK_T]))
    elif i < GRIN_F:
        expr = "idea"
        # the brow pop: the swap to the idea brows is the pop; they overshoot a hair and settle (an up-move of more than
        # ~2 units opens a gap under the idea brow_l, whose underside is the upper lid)
        k = i - IDEA_F
        pop = [0.0, 3.5, 3.0, 2.0, 1.0, 0.4, 0.0][k] if k < 7 else 0.0
        mv["brows"] = (0.0, pop, 0.0)
    else:
        expr = "grin"
        k = i - GRIN_F
        mv["mouth"] = (0.0, [10.0, 4.0, -2.0, -1.0, 0.0][k] if k < 5 else 0.0, 0.0)
        mv["moustache"] = (0.0, [-6.0, -3.0, 1.0, 0.0][k] if k < 4 else 0.0, 0.0)
        st["eyes"] = "grin"
    rot = 0.7 * math.sin(2 * math.pi * t / 4.4) + (1.2 * progress(i, GRIN_F, GRIN_F + 6, "out") if i >= GRIN_F else 0.0)
    return dict(expr=expr, state=st, moves=mv, x=0.0, y=0.0, scale=BS, rot=rot, t=t,
                stretch=1.0 + (0.04 * math.exp(-(i - GRIN_F) / 3.0) if i >= GRIN_F else 0.0))


def scene_a(i: int):
    a = a_args(i)
    return G.bust(a.pop("expr"), **a), BG


class BustCam:
    """Slow push-in on the face; the final camera is clamped inside the bust card (no cut edge shows)."""

    def __init__(self):
        fx, fy = G.bust_point("eye_l", scale=BS)
        gx, gy = G.bust_point("eye_r", scale=BS)
        ey = (fy + gy) / 2
        self.rig = CameraRig(Camera(x=0.0, y=ey + 330.0, zoom=1.0), seed=5)
        self.rig.move(0, A_END, "inout", zoom=1.42, y=ey + 170.0)

    def at(self, i):
        cam = self.rig.at(i)
        a = a_args(i)
        x0, y0, x1, y1 = G.bust_bounds(x=0.0, y=0.0, scale=BS, rot=a["rot"])
        x, y, z = clamp_camera(cam.x, cam.y, cam.zoom, cam.roll, (x0, y0 - 4000.0, x1, y1), 0.0, 6.0)
        return replace(cam, x=x, y=y, zoom=z)


# ------------------------------------------------------------------ shot B: the figure
FH = 1560.0                          # figure height (units), soles at y = +800
FEET_Y = 800.0
B0 = A_END


def b_args(i: int) -> dict:
    t = (i - B0) / fps
    s = i - B0
    # stand 0-12, look down 12-28, hold, back up 36-46, lift the box 46-70, hold
    if s < 12:
        return dict(pose="stand", k=0.0, t=t)
    if s < 46:
        k = progress(s, 12, 28, "inout") - progress(s, 36, 46, "inout")
        return dict(pose="look_down", k=k, t=t)
    return dict(pose="lift_box", k=progress(s, 46, 70, "inout"), t=t)


def scene_b(i: int):
    a = b_args(i)
    return GF.figure(a["pose"], x=-40.0, y=FEET_Y, height=FH, t=a["t"], k=a["k"]), BG


rig_b = CameraRig(Camera(x=0.0, y=FEET_Y - FH / 2 + 10.0, zoom=1.0), seed=6)
rig_b.move(B0, total_frames, "inout", zoom=1.06, y=FEET_Y - FH / 2 - 40.0)

timeline = Timeline(total_frames=total_frames, captions=[])
timeline.add(Shot(0, A_END, scene_a, BustCam(), background=BG, name="A bust: tired, blink, idea, grin"))
timeline.add(Shot(A_END, total_frames, scene_b, rig_b, background=BG, name="B figure poses"),
             enter=zoom_whip("out", frames=4, peak_px=160.0))

frame_spec = timeline.frame_spec
shots = timeline.shot_ranges()
finish = FinishParams(ink_soften_px=0.25, unsharp_amount=0.0, rim_amount=0.0, mottle_amount=0.006,
                      mottle_size_px=40.0, chroma_blur_px=0.0, saturation=1.0, warmth=0.0,
                      black_lift=(0.0, 0.0, 0.0), bloom_threshold=0.92, bloom_amount=0.06,
                      vignette=0.11, grain_amount=0.011, grain_size_px=1.25)
caption_style = CaptionStyle(outline_px=7.0, embolden_px=2.5, shadow_px=5.0)


def prewarm():
    G.prewarm()
    for a, e in shots:
        for f in sorted({a, (a + e) // 2, e - 1}):
            frame_spec(f)
