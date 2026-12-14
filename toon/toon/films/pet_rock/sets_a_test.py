"""Pet Rock sets A test reel (11 s, 24 fps, 1080x1920): the bar and the writer's desk alive, with the moves the
film asks of them.

  0-119    bar: slow drift, rack focus bar top -> back wall, push to the bar-top rock spot (3x)
  120-203  desk at night: typing, the page feeding up, a ball of paper thrown into the basket, then a push
           into the lamp pool (5x) with shallow focus, typewriter blurred behind
  204-263  desk at sunset: slow pull-out from the window side

    PYTHONPATH=. uv run python -m toon.stage.render toon.films.pet_rock.sets_a_test --workers 3
"""
from __future__ import annotations

import math

from toon.core import Camera, FrameSpec, Placed
from toon.films.pet_rock import sets_a as sa

fps = 24
total_frames = 264
shots = [(0, 120), (120, 204), (204, 264)]
out_path = sa.OUT / "sets_a_test.mp4"


def prewarm():
    sa.prewarm()


def _e(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def _lerp(a, b, u):
    return a + (b - a) * u


def _bar(f: int):
    t = f / fps
    rs = sa.ANCHORS["bar"]["rock_spot"]
    # drift (0-40), rack focus to the back wall (40-70), push in to the rock spot with focus back on the bar top
    u_d = f / 120.0
    x0, y0 = -20.0 + 40.0 * u_d, 0.0
    zoom = 1.04 + 0.03 * u_d
    if f < 40:
        fz = sa.FOCUS["bar"]["bar_top"]
    elif f < 72:
        fz = _lerp(sa.FOCUS["bar"]["bar_top"], sa.FOCUS["bar"]["back_wall"], _e((f - 40) / 32.0))
    else:
        fz = sa.FOCUS["bar"]["back_wall"]
    ap = 1.6
    if f >= 78:
        u = _e((f - 78) / 40.0)
        zoom = math.exp(_lerp(math.log(zoom), math.log(3.0), u))
        tx, ty = sa.aim(rs["x"], rs["y"] - 40.0, rs["z"], zoom)
        x0, y0 = _lerp(x0, tx, u), _lerp(y0, ty, u)
        fz = _lerp(sa.FOCUS["bar"]["back_wall"], rs["z"], _e((f - 78) / 26.0))
        ap = _lerp(1.6, 1.2, u)
    cam = sa.clamp("bar", Camera(x=x0, y=y0, zoom=zoom, focus_z=fz, aperture=ap))
    return sa.bar(t, cam), cam


def _desk_night(f: int):
    g = f - 120
    t = f / fps
    typing = 1.0 if g < 44 else max(0.0, 1.0 - (g - 44) / 8.0)
    paper = min(1.0, g / 60.0) * 0.6
    lp = sa.ANCHORS["desk"]["lamp_pool"]
    zoom, x, y, fz, ap = 1.12, 40.0, -60.0, sa.FOCUS["desk"]["typewriter"], 0.9
    if g >= 46:
        u = _e((g - 46) / 36.0)
        zoom = math.exp(_lerp(math.log(1.12), math.log(5.0), u))
        tx, ty = sa.aim(lp["x"], lp["y"] - 60.0, lp["z"], zoom)
        x, y = _lerp(x, tx, u), _lerp(y, ty, u)
        fz = _lerp(fz, lp["z"], u)
        ap = _lerp(0.9, 3.0, u)
    cam = sa.clamp("desk", Camera(x=x, y=y, zoom=zoom, focus_z=fz, aperture=ap))
    pl = sa.desk(t, cam, typing=typing, paper=paper)
    pl += sa.paper_ball((g - 14) / 22.0, seed=1)
    return pl, cam


def _desk_sunset(f: int):
    g = f - 204
    t = f / fps
    u = _e(g / 59.0)
    zoom = math.exp(_lerp(math.log(1.55), math.log(1.0), u))
    sl = sa.ANCHORS["desk"]["window_sill"]
    tx, ty = sa.aim(sl["x"] - 120.0, sl["y"] + 160.0, 0.0, 1.55)
    cam = sa.clamp("desk", Camera(x=_lerp(tx, 0.0, u), y=_lerp(ty, 0.0, u), zoom=zoom,
                                  focus_z=sa.FOCUS["desk"]["desk_top"], aperture=0.5))
    return sa.desk(t, cam, mode="sunset"), cam


def frame_spec(i: int) -> FrameSpec:
    if i < 120:
        pl, cam = _bar(i)
        bg = sa.STAGE_BG["bar"]
    elif i < 204:
        pl, cam = _desk_night(i)
        bg = sa.STAGE_BG["desk"]
    else:
        pl, cam = _desk_sunset(i)
        bg = sa.STAGE_BG["desk"]
    return FrameSpec(i, list(pl), cam, bg)


__all__ = ["fps", "total_frames", "shots", "out_path", "prewarm", "frame_spec", "Placed"]
