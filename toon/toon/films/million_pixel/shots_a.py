"""million-pixel, first half: S1-S9 (desk hook, Alex at desk, grid setup, friends at table, first click, blogs)."""
from __future__ import annotations

import math
from dataclasses import replace

from toon.core import HEIGHT, WIDTH, Camera
from toon.stage import CameraRig, blur_whip, zoom_whip
from toon.stage.camera import clamp_camera
from toon.films.pet_rock import cast as C
from toon.films.pet_rock import gary as G
from toon.films.pet_rock import props as P
from toon.films.pet_rock import sets_a as SA
from toon.films.million_pixel import gfx as GX
from toon.films.million_pixel.common import EV, R, ShotDef, fps, wf

FPS = float(fps)

LP = SA.ANCHORS["desk"]["lamp_pool"]
DX, DY, DZ = LP["x"], LP["y"], LP["z"] - 4.0

BA = SA.ANCHORS["bar"]
GB = BA["gary_bust"]
FR = BA["friends"]


def _log_push_cam(sid: str, cx: float, cy: float, z: float, z0: float, z1: float, ap: float = 2.0):
    a, b = R[sid]
    def f(i):
        u = min(1.0, max(0.0, (i - a) / max(1, b - 1 - a)))
        zm = z0 * (z1 / z0) ** u
        x, y = SA.aim(cx, cy, z, zm)
        return Camera(x=x, y=y, zoom=zm, focus_z=z, aperture=ap)
    return f


def desk_clamp(cam):
    return SA.clamp("desk", cam, 8.0)


def bar_clamp(cam):
    return SA.clamp("bar", cam, 8.0)


# ---------------------------------------------------------------- S1: Year card 2005 over blank grid
S1 = R["S1"]
cam1 = _log_push_cam("S1", DX, DY - 40.0, DZ, 2.2, 2.7, ap=2.0)


def scene_s1(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0, paper=0.0)
    pl += GX.pixel_grid(0, DX, DY - 20.0, DZ, scale=0.62, t=(i - EV["card_snap"]) / FPS)
    pl += P.year_card("2005", WIDTH / 2, 340.0, t=max(0.0, (i - EV["card_snap"]) / FPS))
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S2: Blank grid + $1,000,000 badge
S2 = R["S2"]
cam2 = _log_push_cam("S2", DX, DY - 30.0, DZ, 2.5, 3.2, ap=2.2)


def scene_s2(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0, paper=0.0)
    pl += GX.pixel_grid(0, DX, DY - 20.0, DZ, scale=0.62, t=1.0)
    if i >= EV["tag_stamp"]:
        pl += GX.badge("$1,000,000", "BLANK WEBPAGE", DX, DY - 20.0, DZ - 6.0,
                       scale=0.72, rot=-4.0, t=(i - EV["tag_stamp"]) / FPS)
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S3: Alex (Gary bust) at night desk, tired + coin
S3 = R["S3"]
GZ3 = 40.0
GX3, GY3 = 35.0, 120.0
_eye3 = G.bust_point("eye_l", x=GX3, y=GY3, scale=0.95)[1]
rig3 = CameraRig(Camera(x=GX3 + 20.0, y=_eye3 + 120.0, zoom=1.25, focus_z=GZ3, aperture=2.0), seed=303)
rig3.push_in(S3[0], S3[1], by=1.22, y=_eye3 + 90.0)


def clamp3(cam):
    cam = SA.clamp("desk", cam, 8.0)
    x0, y0, x1, y1 = G.bust_bounds(x=GX3, y=GY3, scale=0.95)
    x, y, zm = clamp_camera(cam.x, cam.y, cam.zoom, cam.roll, (x0, y0 - 4000.0, x1, y1), GZ3, 8.0)
    return replace(cam, x=x, y=y, zoom=zm)


def scene_s3(i, cam):
    t = i / FPS
    f_blink = S3[0] + 12
    expr = "blink" if f_blink <= i < f_blink + 2 else "tired"
    pl = SA.desk(t, cam, typing=0.0, chair=False)
    pl += G.bust(expr, x=GX3, y=GY3, z=GZ3, scale=0.95, t=t)
    if i >= EV["coin_clink"]:
        pl += P.coin(DX - 110.0, DY + 20.0, DZ, scale=1.2, t=(i - EV["coin_clink"]) / FPS)
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S4: Wide desk at night, blank screen glow, idea
S4 = R["S4"]
rig4 = CameraRig(Camera(x=DX - 10.0, y=DY - 60.0, zoom=1.35, focus_z=DZ, aperture=1.2), seed=304)
rig4.pull_out(S4[0], S4[1], by=1.18, x=DX, y=DY - 40.0)


def scene_s4(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0, lamp=1.0)
    pl += GX.pixel_grid(0, DX, DY - 20.0, DZ, scale=0.58, t=1.0)
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S5: Grid 1000 x 1000 pixels
S5 = R["S5"]
cam5 = _log_push_cam("S5", DX, DY - 20.0, DZ, 2.4, 3.1, ap=2.2)


def scene_s5(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0)
    pl += GX.pixel_grid(0, DX, DY - 20.0, DZ, scale=0.62, t=max(0.0, (i - EV["grid_draw"]) / FPS))
    pl += GX.badge("1000 x 1000", "ONE MILLION PIXELS", DX, DY + 130.0, DZ - 6.0,
                   scale=0.62, t=max(0.0, (i - EV["grid_draw"]) / FPS), bg="#ffffff")
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S6: $1 / PIXEL dead-still punch hold
S6 = R["S6"]
_x6, _y6 = SA.aim(DX, DY - 20.0, DZ, 2.8)
cam6 = Camera(x=_x6, y=_y6, zoom=2.8, focus_z=DZ, aperture=2.2)


def scene_s6(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0)
    pl += GX.pixel_grid(1, DX, DY - 20.0, DZ, scale=0.62, highlight_first=True, t=1.0)
    pl += GX.badge("$1 / PIXEL", "10x10 BLOCKS", DX, DY + 125.0, DZ - 6.0,
                   scale=0.66, rot=2.0, t=(i - S6[0]) / FPS)
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S7: Friends & family buy first squares (bar table)
S7 = R["S7"]
FR_S = 0.44
_tbl = C.friends_point("table", scale=FR_S)
FR_X = FR["x"] - _tbl[0]
FR_Y = FR["table_top_y"] + 70.0 * FR_S - _tbl[1] + 55.0
rig7 = CameraRig(Camera(x=FR["x"] - 40.0, y=FR["y"] - 140.0, zoom=1.18, focus_z=FR["z"], aperture=1.0), seed=307)
rig7.push_in(S7[0], S7[1], by=1.18, x=FR["x"], y=FR["y"] - 120.0)


def scene_s7(i, cam):
    t = i / FPS
    pl = SA.bar(t, cam, table=False)
    pl += C.friends("laugh", x=FR_X, y=FR_Y, z=FR["z"], scale=FR_S, t=t)
    pl += P.banknotes(t, seed=77, n=10, width=1080, height=1200)
    return pl, SA.STAGE_BG["bar"]


# ---------------------------------------------------------------- S8: Click 1 - one tiny square lights up
S8 = R["S8"]
cam8 = _log_push_cam("S8", DX, DY - 20.0, DZ, 2.6, 3.3, ap=2.2)


def scene_s8(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0)
    filled = 1 if i >= EV["click_1"] else 0
    pl += GX.pixel_grid(filled, DX, DY - 20.0, DZ, scale=0.62, highlight_first=True,
                        t=max(0.0, (i - EV["click_1"]) / FPS))
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S9: Blogs link to the grid
S9 = R["S9"]
cam9 = _log_push_cam("S9", DX, DY - 20.0, DZ, 2.3, 2.9, ap=2.0)


def scene_s9(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0)
    pl += GX.pixel_grid(4, DX, DY - 20.0, DZ, scale=0.58, t=1.0)
    pl += GX.blog_cards(DX, DY - 10.0, DZ - 6.0, scale=0.82, t=(i - S9[0]) / FPS)
    return pl, SA.STAGE_BG["desk"]


SHOTS: list[ShotDef] = [
    ShotDef("S1", scene_s1, cam1, clamp=desk_clamp, name="S1 2005 blank grid"),
    ShotDef("S2", scene_s2, cam2, clamp=desk_clamp, name="S2 $1,000,000 tag"),
    ShotDef("S3", scene_s3, rig3, clamp=clamp3, name="S3 Alex at desk"),
    ShotDef("S4", scene_s4, rig4, clamp=desk_clamp, name="S4 wide desk"),
    ShotDef("S5", scene_s5, cam5, clamp=desk_clamp, name="S5 1000x1000 grid"),
    ShotDef("S6", scene_s6, lambda i: cam6, clamp=desk_clamp, name="S6 $1 per pixel hold"),
    ShotDef("S7", scene_s7, rig7, enter=blur_whip("right", 5), clamp=bar_clamp, name="S7 friends buy first"),
    ShotDef("S8", scene_s8, cam8, enter=blur_whip("left", 5), clamp=desk_clamp, name="S8 click 1 square"),
    ShotDef("S9", scene_s9, cam9, clamp=desk_clamp, name="S9 blogs link"),
]


def prewarm():
    GX.pixel_grid_sprite(0, False)
    GX.pixel_grid_sprite(1, True)
    GX.pixel_grid_sprite(4, False)
