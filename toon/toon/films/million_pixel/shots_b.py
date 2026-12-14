"""million-pixel, second half: S10-S18 (10 squares, newspapers, TV, full grid, Alex grin, eBay $38,100, $1,037,100, turn & end card)."""
from __future__ import annotations

from dataclasses import replace

from toon.core import WIDTH, Camera
from toon.stage import CameraRig, blur_whip
from toon.stage.camera import clamp_camera
from toon.films.pet_rock import gary as G
from toon.films.pet_rock import props as P
from toon.films.pet_rock import sets_a as SA
from toon.films.pet_rock import sets_b as SB
from toon.films.million_pixel import gfx as GX
from toon.films.million_pixel.common import EV, R, ShotDef, fps

FPS = float(fps)

LP = SA.ANCHORS["desk"]["lamp_pool"]
DX, DY, DZ = LP["x"], LP["y"], LP["z"] - 4.0
TV_B = SB.ANCHORS["tv"]["bust"]


def _log_push_cam(sid: str, cx: float, cy: float, z: float, z0: float, z1: float, ap: float = 2.0, set_fn=SA):
    a, b = R[sid]
    def f(i):
        u = min(1.0, max(0.0, (i - a) / max(1, b - 1 - a)))
        zm = z0 * (z1 / z0) ** u
        x, y = set_fn.aim(cx, cy, z, zm)
        return Camera(x=x, y=y, zoom=zm, focus_z=z, aperture=ap)
    return f


def desk_clamp(cam):
    return SA.clamp("desk", cam, 8.0)


def tv_clamp(cam):
    return SB.clamp("tv", cam, 8.0)


# ---------------------------------------------------------------- S10: Click - Ten more squares
S10 = R["S10"]
cam10 = _log_push_cam("S10", DX, DY - 20.0, DZ, 2.5, 3.1, ap=2.2)


def scene_s10(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0)
    filled = 14 if i >= EV["click_2"] else 4
    pl += GX.pixel_grid(filled, DX, DY - 20.0, DZ, scale=0.62, t=max(0.0, (i - EV["click_2"]) / FPS))
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S11: Newspapers print the page
S11 = R["S11"]
cam11 = _log_push_cam("S11", DX, DY - 20.0, DZ, 2.3, 2.85, ap=2.0)


def scene_s11(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0)
    spin = min(1.0, max(0.0, (i - S11[0]) / 10.0))
    pl += P.newspaper("MILLION DOLLAR PAGE", DX, DY - 20.0, DZ - 4.0, scale=0.52, spin=spin)
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S12: Television crews call
S12 = R["S12"]
rig12 = CameraRig(Camera(x=0.0, y=-80.0, zoom=1.15, focus_z=0.0, aperture=1.2), seed=312)
rig12.push_in(S12[0], S12[1], by=1.22, y=-90.0)


def scene_s12(i, cam):
    t = i / FPS
    pl = SB.tv_studio(t, cam)
    pl += P.tv_frame(0.0, -90.0, -4.0, scale=0.85, glare=1.0)
    pl += GX.pixel_grid(45, 0.0, -90.0, -2.0, scale=0.52, t=1.0)
    return pl, SB.STAGE_BG["tv"]


# ---------------------------------------------------------------- S13: Click - The grid fills wall to wall
S13 = R["S13"]
cam13 = _log_push_cam("S13", DX, DY - 20.0, DZ, 3.1, 2.4, ap=2.2)


def scene_s13(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0)
    u = min(1.0, max(0.0, (i - EV["click_3"]) / 18.0))
    filled = 60 + int(39 * u)
    pl += GX.pixel_grid(filled, DX, DY - 20.0, DZ, scale=0.62, t=1.0)
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S14: In four months, Alex grins
S14 = R["S14"]
GZ14 = 40.0
GX14, GY14 = 35.0, 120.0
_eye14 = G.bust_point("eye_l", x=GX14, y=GY14, scale=0.95)[1]
rig14 = CameraRig(Camera(x=GX14 + 20.0, y=_eye14 + 120.0, zoom=1.22, focus_z=GZ14, aperture=2.0), seed=314)
rig14.push_in(S14[0], S14[1], by=1.25, y=_eye14 + 90.0)


def clamp14(cam):
    cam = SA.clamp("desk", cam, 8.0)
    x0, y0, x1, y1 = G.bust_bounds(x=GX14, y=GY14, scale=0.95)
    x, y, zm = clamp_camera(cam.x, cam.y, cam.zoom, cam.roll, (x0, y0 - 4000.0, x1, y1), GZ14, 8.0)
    return replace(cam, x=x, y=y, zoom=zm)


def scene_s14(i, cam):
    t = i / FPS
    f_blink = S14[0] + 8
    if i < f_blink:
        expr = "idea"
    elif i < f_blink + 2:
        expr = "blink"
    else:
        expr = "grin"
    pl = SA.desk(t, cam, typing=0.0, chair=False)
    pl += G.bust(expr, x=GX14, y=GY14, z=GZ14, scale=0.95, t=t)
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S15: Final 1,000 on eBay for $38,100
S15 = R["S15"]
cam15 = _log_push_cam("S15", DX, DY - 20.0, DZ, 2.3, 2.9, ap=2.0)


def scene_s15(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0)
    pl += GX.pixel_grid(99, DX, DY - 20.0, DZ, scale=0.60, t=1.0)
    if i >= EV["gavel_stamp"]:
        pl += GX.badge("$38,100", "FINAL 1,000 ON EBAY", DX, DY - 20.0, DZ - 6.0,
                       scale=0.72, rot=-3.0, t=(i - EV["gavel_stamp"]) / FPS, bg="#f9be54")
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S16: Total $1,037,100 + banknotes
S16 = R["S16"]
cam16 = _log_push_cam("S16", DX, DY - 20.0, DZ, 2.8, 2.25, ap=2.0)


def scene_s16(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0)
    pl += GX.pixel_grid(100, DX, DY - 20.0, DZ, scale=0.60, t=1.0)
    pl += GX.badge("$1,037,100", "TOTAL GROSS", DX, DY - 20.0, DZ - 6.0,
                   scale=0.78, t=max(0.0, (i - EV["register_total"]) / FPS), bg="#ffe21a")
    pl += P.banknotes(t, seed=1037, n=16, width=1080, height=1300)
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S17: Quiet turn - full grid repeat of S2
S17 = R["S17"]
cam17 = _log_push_cam("S17", DX, DY - 20.0, DZ, 2.5, 2.9, ap=2.2)


def scene_s17(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0)
    pl += GX.pixel_grid(100, DX, DY - 20.0, DZ, scale=0.62, t=1.0)
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S18: Sunset desk + end card
S18 = R["S18"]
rig18 = CameraRig(Camera(x=DX + 10.0, y=DY - 30.0, zoom=1.45, focus_z=DZ, aperture=1.4), seed=318)
rig18.pull_out(S18[0], S18[1], by=1.25, x=DX, y=DY - 40.0)


def scene_s18(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, mode="sunset", typing=0.0, lamp=0.0)
    pl += GX.pixel_grid(100, DX, DY - 20.0, DZ, scale=0.60, t=1.0)
    # End card appears in the final 3.0s tail
    tail_start = S18[1] - int(3.0 * FPS)
    if i >= tail_start:
        pl += P.end_card("Don't sell the space.", "Sell the story.", (i - tail_start) / FPS)
    return pl, SA.STAGE_BG["desk"]


SHOTS: list[ShotDef] = [
    ShotDef("S10", scene_s10, cam10, clamp=desk_clamp, name="S10 ten more squares"),
    ShotDef("S11", scene_s11, cam11, enter=blur_whip("right", 5), clamp=desk_clamp, name="S11 newspapers"),
    ShotDef("S12", scene_s12, rig12, enter=blur_whip("left", 5), clamp=tv_clamp, name="S12 television"),
    ShotDef("S13", scene_s13, cam13, enter=blur_whip("right", 5), clamp=desk_clamp, name="S13 grid fills"),
    ShotDef("S14", scene_s14, rig14, clamp=clamp14, name="S14 four months grin"),
    ShotDef("S15", scene_s15, cam15, clamp=desk_clamp, name="S15 eBay $38,100"),
    ShotDef("S16", scene_s16, cam16, clamp=desk_clamp, name="S16 $1,037,100 total"),
    ShotDef("S17", scene_s17, cam17, clamp=desk_clamp, name="S17 quiet turn"),
    ShotDef("S18", scene_s18, rig18, clamp=desk_clamp, name="S18 sunset + end card"),
]


def prewarm():
    for n in (14, 45, 99, 100):
        GX.pixel_grid_sprite(n, False)
