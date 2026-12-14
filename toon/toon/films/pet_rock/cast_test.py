"""cast_test (9 s, 24 fps, 1080 x 1920): the Pet Rock supporting cast through the real stage.

    PYTHONPATH=. uv run python -m toon.stage.render toon.films.pet_rock.cast_test --workers 3      (from toon/)
    -> films/pet-rock/out/cast/cast_test.mp4

  0.0-2.5 s  friends complaining, camera trucks across the three faces (heavy -> woman -> cap)
  2.5-3.6 s  the laugh: cut wider, heads back, glasses jump, the right glass tips, camera shake
  3.6-6.6 s  the buyer: sceptical (box leans in, eyes narrow), then impressed (k 0 -> 1), push-in on his face
  6.6-9.0 s  the child hugging the box: squeezes, bounce, hair sway, slow push
"""
from __future__ import annotations

import math

from toon.core import Camera
from toon.films.pet_rock import cast as C

fps = 24
total_frames = 9 * fps
out_path = C.OUTDIR / "cast_test.mp4"
audio = None

A0, A1 = 0, 60          # complain
B0, B1 = 60, 86         # laugh
D0, D1 = 86, 158        # buyer
E0, E1 = 158, 216       # child

BAR = (46, 28, 22)
STORE = (226, 208, 178)
XMAS = (62, 26, 30)


def _sm(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def complain_scene(i):
    return C.friends("complain", x=0.0, y=0.0, t=(i - A0) / fps + 0.4)


def complain_cam(i):
    u = _sm((i - A0) / (A1 - A0 - 1))
    h = C.friends_point("heavy")
    c = C.friends_point("cap")
    w = C.friends_point("woman")
    z = 1.6
    b = C.friends_bounds()
    half = 1080 / 2 / z
    x = h[0] + (c[0] - h[0]) * u
    x = min(max(x, b[0] + half + 10), b[2] - half - 10)       # never show the drawing's side edges
    y = (h[1] + w[1] + c[1]) / 3 + 120
    return Camera(x=x, y=y, zoom=z)


def laugh_scene(i):
    t = (i - B0) / fps
    tip = _sm((t - 0.35) / 0.55)
    return C.friends("laugh", x=0.0, y=0.0, t=t, tip=tip)


def laugh_cam(i):
    t = (i - B0) / fps
    env = math.exp(-t * 1.2) * _sm(t / 0.08)
    sx = 14.0 * env * math.sin(2 * math.pi * 7.0 * t)
    sy = 10.0 * env * math.sin(2 * math.pi * 9.0 * t + 1.0)
    return Camera(x=0.0, y=215.0, zoom=1.07 + 0.03 * _sm(t / 0.2), shake=(sx, sy))


def buyer_scene(i):
    t = (i - D0) / fps
    k = _sm((t - 1.5) / 1.1)
    return C.buyer("impressed", x=0.0, y=0.0, t=t + 0.8, k=k)


def buyer_cam(i):
    t = (i - D0) / fps
    u = _sm(t / 3.0)
    fx, fy = C.buyer_point("face")
    return Camera(x=-100 + (fx - 20 - (-100)) * u, y=260 + (fy + 30 - 260) * u, zoom=0.95 + 0.5 * u)


def child_scene(i):
    t = (i - E0) / fps
    sq = _sm((t - 0.25) / 0.35) * (1 - _sm((t - 1.3) / 0.4)) + 0.7 * _sm((t - 1.8) / 0.3)
    return C.child(x=0.0, y=0.0, t=t, squeeze=sq)


def child_cam(i):
    t = (i - E0) / fps
    u = t / ((E1 - E0) / fps)
    z = 1.32 + 0.16 * u
    return Camera(x=90.0, y=min(986.0 - 960.0 / z - 12, 260.0) - 60 * u, zoom=z)


def prewarm():
    C.prewarm()


def _timeline():
    from toon.stage import Shot, Timeline
    tl = Timeline(total_frames=total_frames)
    tl.add(Shot(A0, A1, complain_scene, complain_cam, background=BAR, name="friends complain"))
    tl.add(Shot(B0, B1, laugh_scene, laugh_cam, background=BAR, name="friends laugh"))
    tl.add(Shot(D0, D1, buyer_scene, buyer_cam, background=STORE, name="buyer"))
    tl.add(Shot(E0, E1, child_scene, child_cam, background=XMAS, name="child"))
    return tl


try:
    from toon.stage.finish import FinishParams as _FP
    timeline = _timeline()
    frame_spec = timeline.frame_spec
    shots = timeline.shot_ranges()
    finish = _FP(ink_soften_px=0.25, unsharp_amount=0.0, rim_amount=0.0, mottle_amount=0.006, mottle_size_px=40.0,
                 chroma_blur_px=0.0, saturation=1.0, warmth=0.0, black_lift=(0.0, 0.0, 0.0), bloom_threshold=0.92,
                 bloom_amount=0.05, vignette=0.08, grain_amount=0.008, grain_size_px=1.2)
except ImportError:
    pass
