"""smoke-test: the shots, staged with the pet-rock library (gary, cast, props, sets_a, sets_b).

    SHOTS: list[ShotDef]   one per shot id in films/smoke-test/film.json, in story order (common.R gives the frames)
    prewarm()              builds the sprites these shots use before the renderer forks its workers

Two working examples to copy from:
    S1  Gary's bust at the bar (pet-rock S5): slow push-in with a small orbit, a blink on the first word
    S2  the rock alone in the desk lamp pool (pet-rock S13): a constant-rate push-in

More to borrow: toon/toon/films/pet_rock/shots_a.py and shots_b.py stage every set, prop and character.
"""
from __future__ import annotations

import math
from dataclasses import replace

from toon.core import Camera
from toon.stage import CameraRig
from toon.stage.camera import clamp_camera
from toon.films.pet_rock import gary as G
from toon.films.pet_rock import props as P
from toon.films.pet_rock import sets_a as SA
from toon.films.smoke_test.common import R, ShotDef, fps, wf

FPS = float(fps)

# ---------------------------------------------------------------- S1: Gary at the bar
S1 = R["S1"]
BA = SA.ANCHORS["bar"]
GB = BA["gary_bust"]
GX, GY, GZ = GB["x"], GB["y"], GB["z"]
_eye = G.bust_point("eye_l", x=GX, y=GY)[1]
F_BLINK = S1[0] + 10                                       # a blink early in the shot

rig1 = CameraRig(Camera(x=GX + 40.0, y=_eye + 150.0, zoom=1.22, focus_z=GZ, aperture=2.0), seed=201)
rig1.push_in(S1[0], S1[1], by=1.25, y=_eye + 120.0)
rig1.orbit(S1[0], S1[1], amount=-60.0, pivot_z=GZ, roll=0.0, ease_name="linear")


def clamp1(cam):
    """Keep the bar set's edges and the bust card's bottom edge out of frame."""
    cam = SA.clamp("bar", cam, 8.0)
    x0, y0, x1, y1 = G.bust_bounds(x=GX, y=GY)
    x, y, zm = clamp_camera(cam.x, cam.y, cam.zoom, cam.roll, (x0, y0 - 4000.0, x1, y1), GZ, 8.0)
    return replace(cam, x=x, y=y, zoom=zm)


def scene_s1(i, cam):
    t = i / FPS
    expr = "blink" if F_BLINK <= i < F_BLINK + 2 else "tired"
    pl = SA.bar(t, cam, bar_top=False, stool=False)
    pl += G.bust(expr, x=GX, y=GY, z=GZ, t=t, rot=0.4 * math.sin(2 * math.pi * t / 4.3))
    return pl, SA.STAGE_BG["bar"]


# ---------------------------------------------------------------- S2: the rock in the desk lamp pool
S2 = R["S2"]
LP = SA.ANCHORS["desk"]["lamp_pool"]
ROCK_S = 170.0 / P.ROCK_W                                  # the rock about 170 units wide
ROCK_Z = LP["z"] - 1.0
ROCK_X, ROCK_Y = LP["x"], LP["y"]
ROCK_C = (ROCK_X, ROCK_Y - 0.5 * 280.0 * ROCK_S)           # the rock's centre (the camera's aim point)
Z0, Z1 = 2.6, 3.6                                          # push-in: zoom 2.6 -> 3.6 over the shot


def cam2(i):
    u = (i - S2[0]) / max(1, S2[1] - 1 - S2[0])
    zm = Z0 * (Z1 / Z0) ** min(1.0, max(0.0, u))            # constant rate in log zoom
    x, y = SA.aim(ROCK_C[0], ROCK_C[1], ROCK_Z, zm)
    return Camera(x=x, y=y, zoom=zm, focus_z=ROCK_Z, aperture=2.2)


def clamp2(cam):
    return SA.clamp("desk", cam, 8.0)


def scene_s2(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0, paper=0.85)
    pl += P.rock(ROCK_X, ROCK_Y, ROCK_Z, ROCK_S)
    return pl, SA.STAGE_BG["desk"]


SHOTS: list[ShotDef] = [
    ShotDef("S1", scene_s1, rig1, clamp=clamp1, name="S1 Gary at the bar"),
    ShotDef("S2", scene_s2, cam2, clamp=clamp2, name="S2 the rock in the lamp pool"),
]


def prewarm():
    """Sprites built here (none yet: the library prewarms in film.py cover gary, props and the bar/desk sets)."""
