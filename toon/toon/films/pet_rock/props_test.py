"""Props motion test (11 s, 24 fps, 1080 x 1920):

    PYTHONPATH=. uv run python -m toon.stage.render toon.films.pet_rock.props_test --workers 3

Beats: gift wrap rips off the box ("1975") > flaps open on the rock, glint > the rock rolls once and stops
under the price sign > SIT / STAY cards, ticks, gold star, flower > the booklet riffles > the order form is
stamped > the newspaper spins in > the counter races to 1,000,000 under falling notes > dog, cat, slipper >
end card.
"""
from __future__ import annotations

import math

from toon.core import Camera, FrameSpec
from toon.films.pet_rock import props as P
from toon.films.pet_rock.props_kit import ROOT, clamp01, ease_inout, ease_out

fps = 24
total_frames = 264
out_path = ROOT / "films" / "pet-rock" / "out" / "props" / "props_test.mp4"
audio = None
BG = (236, 224, 202)
BEATS = [(0, 30, "wrap"), (30, 54, "open"), (54, 82, "roll"), (82, 114, "cards"), (114, 138, "book"),
         (138, 162, "stamp"), (162, 186, "news"), (186, 214, "count"), (214, 238, "pets"), (238, 264, "end")]
shots = [(a, b) for a, b, _ in BEATS]


def prewarm():
    P.prewarm()


def _u(i, a, b):
    return clamp01((i - a) / max(1, b - a))


def _race(u):
    return u ** 2.4 / (u ** 2.4 + (1 - u) ** 2.4) if 0 < u < 1 else float(u >= 1)


def scene(i: int):
    for a, b, name in BEATS:
        if a <= i < b:
            break
    t = (i - a) / fps
    cam = Camera(x=0.0, y=0.0, zoom=1.0)
    pl = []
    if name == "wrap":
        pl += P.box_closed(0, 260, scale=1.25)
        pl += P.wrapping_paper(ease_inout(_u(i, 6, 30)) * 1.0, 0, 260, scale=1.25, z=-0.5)
        pl += P.year_card("1975", 540, 1640, t=t - 0.1)
        cam = Camera(x=0, y=-200, zoom=1.0 + 0.04 * t)
    elif name == "open":
        k = ease_out(_u(i, a + 2, a + 14), 2.0)
        pl += P.box_open(0, 300, scale=1.0, flaps=k, settle=_u(i, a + 10, a + 22), glint=math.sin(math.pi * _u(i, a + 14, b)))
        cam = Camera(x=40, y=-60, zoom=1.0 + 0.08 * _u(i, a, b))
    elif name == "roll":
        u = _u(i, a + 2, a + 20)
        e = 1 - (1 - u) ** 2.2
        roll = 360.0 * e
        L = P.rock_roll_travel(360.0)
        x0 = -L
        pl += P.rock(x0, 260, roll=roll, glint=0.8 * math.sin(math.pi * _u(i, a + 20, b)))
        pl += P.price_sign("$3.95", 0, -330, t=t)
        cam = Camera(x=x0 + L * e, y=0, zoom=1.0)
    elif name == "cards":
        pl += P.rock(0, 120)
        pl += P.flower(18, -128, rot=-8) if i >= a + 26 else []
        pl += P.command_card("SIT", -260, 520, t=t - 0.0)
        pl += P.tick((i - (a + 8)) / 3, -180, 230)
        pl += P.command_card("STAY", 260, 520, t=t - 0.5)
        pl += P.tick((i - (a + 20)) / 3, 340, 230)
        pl += P.gold_star(_u(i, a + 22, b), 120, -30, scale=0.9)
        pl += P.price_tag("1¢", 205, 40, rot=10, t=t)
        cam = Camera(x=0, y=100, zoom=1.15)
    elif name == "book":
        pl += P.booklet(0, 380, scale=1.25, open=0.7 * ease_inout(_u(i, a + 4, b - 2)))
        cam = Camera(x=-120, y=200, zoom=1.0)
    elif name == "stamp":
        hit = a + 10
        pl += P.order_form(0, 0, scale=1.4, stamped=_u(i, hit, hit + 8) if i >= hit else 0.0)
        sx, sy = P.STAMP_AT
        tx, ty = sx * 1.4, sy * 1.4
        if i < hit:
            h = 600 * (1 - ease_inout(_u(i, a, hit)) ** 2)
            press = 0.0
        else:
            h = 0 if i < hit + 3 else 700 * ease_inout(_u(i, hit + 3, hit + 12))
            press = 1.0 if i < hit + 2 else 0.0
        if h < 900:
            pl += P.stamp(tx, ty - h, z=-1, scale=1.3, rot=-11, press=press)
        cam = Camera(x=0, y=0, zoom=1.0, shake=((6, -4) if hit <= i < hit + 2 else (0, 0)))
    elif name == "news":
        pl += P.newspaper("PET ROCK MANIA", 0, 0, scale=1.45, spin=_u(i, a, a + 16))
    elif name == "count":
        u = _race(_u(i, a + 2, b - 4))
        v = 1_000_000 * u
        v1 = 1_000_000 * _race(_u(i + 1, a + 2, b - 4))
        pl += P.counter(v, 7, 0, 0, scale=1.5, rate=(v1 - v) * fps)
        pl += P.banknotes(t, seed=4, n=26, width=1300, height=2300, depths=(60.0, 140.0, 380.0, 220.0, -150.0))
    elif name == "pets":
        pl += P.dog(80, -480, t=t, leash_to=(-700, -560), scale=1.15)
        pl += P.cat(-190, 420, t=t + 0.4, with_bowl=True, scale=0.95)
        pl += P.slipper(250, 840, t=t, scale=0.75)
    elif name == "end":
        pl += P.end_card(t=t)
    return FrameSpec(i, pl, cam, background=BG)


def frame_spec(i: int) -> FrameSpec:
    return scene(i)
