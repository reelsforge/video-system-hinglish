"""raju-test: showcase of our original code-drawn Indian character Raju (bust views/expressions + bone-rigged pose)."""
from __future__ import annotations

from toon.core import Camera
from toon.stage import CameraRig
from toon.films.pet_rock import sets_a as SA
from toon.films.indian_cast import raju as RJ
from toon.films.raju_test.common import R, ShotDef, fps

FPS = float(fps)

# ---------------------------------------------------------------- S1: Raju bust (neutral front -> blink -> idea 34 -> grin front)
S1 = R["S1"]
rig1 = CameraRig(Camera(x=35.0, y=-180.0, zoom=1.32, focus_z=40.0, aperture=1.8), seed=401)
rig1.push_in(S1[0], S1[1], by=1.18, y=-190.0)


def clamp1(cam):
    return SA.clamp("desk", cam, 8.0)


def scene_s1(i, cam):
    t = i / FPS
    u = i - S1[0]
    if u < 14:
        expr, view = "neutral", "front"
    elif u < 16:
        expr, view = "blink", "front"
    elif u < 32:
        expr, view = "idea", "34"
    else:
        expr, view = "grin", "front"
    pl = SA.desk(t, cam, typing=0.0, chair=False)
    pl += RJ.bust(expr, view, x=35.0, y=-200.0, z=40.0, scale=1.0, t=t)
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S2: Raju bone-rigged figure at sunset desk
S2 = R["S2"]
rig2 = CameraRig(Camera(x=0.0, y=-120.0, zoom=1.15, focus_z=40.0, aperture=1.2), seed=402)
rig2.pull_out(S2[0], S2[1], by=1.15, y=-100.0)


def clamp2(cam):
    return SA.clamp("desk", cam, 8.0)


def scene_s2(i, cam):
    t = i / FPS
    u = i - S2[0]
    mode = "point" if u < 55 else "celebrate"
    pl = SA.desk(t, cam, mode="sunset", typing=0.0, lamp=0.0, chair=False)
    pl += RJ.pose(mode, x=0.0, y=240.0, z=40.0, scale=0.85, t=t)
    return pl, SA.STAGE_BG["desk"]


SHOTS: list[ShotDef] = [
    ShotDef("S1", scene_s1, rig1, clamp=clamp1, name="S1 Raju bust expressions"),
    ShotDef("S2", scene_s2, rig2, clamp=clamp2, name="S2 Raju figure poses"),
]


def prewarm():
    RJ.prewarm()
