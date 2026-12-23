"""fevicol-bond, second half: S10-S18 (carpenters testing solid wood bond, Mazboot/Aasaan/Ready beat,
1970 30g tube, repeat beat with drifting tubes, workshop store impressed, school bag tube,
TV studio ad, quiet lamp-pool dabba, sunset rim-lit Raju + Hinglish end card)."""
from __future__ import annotations

from dataclasses import replace

from toon.core import WIDTH, Camera
from toon.stage import CameraRig, blur_whip
from toon.stage.camera import clamp_camera
from toon.films.pet_rock import cast as C
from toon.films.pet_rock import props as P
from toon.films.pet_rock import sets_a as SA
from toon.films.pet_rock import sets_b as SB
from toon.films.indian_cast import raju as RJ
from toon.films.fevicol_bond import gfx as GX
from toon.films.fevicol_bond.common import EV, R, ShotDef, fps

FPS = float(fps)

LP = SA.ANCHORS["desk"]["lamp_pool"]
DX, DY, DZ = LP["x"], LP["y"], LP["z"] - 4.0

BA = SA.ANCHORS["bar"]
FR = BA["friends"]
ST_B = SB.ANCHORS["store"]["buyer_bust"]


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


def store_clamp(cam):
    return SB.clamp("store", cam, 8.0)


def tv_clamp(cam):
    return SB.clamp("tv", cam, 8.0)


# ---------------------------------------------------------------- S10: Carpenters testing solid bond at table
S10 = R["S10"]
FR_S = 0.44
_tbl = C.friends_point("table", scale=FR_S)
FR_X = FR["x"] - _tbl[0]
FR_Y = FR["table_top_y"] + 70.0 * FR_S - _tbl[1] + 55.0
rig10 = CameraRig(Camera(x=FR["x"] - 35.0, y=FR["y"] - 140.0, zoom=1.12, focus_z=FR["z"], aperture=1.0), seed=310)
rig10.push_in(S10[0], S10[1], by=1.20, x=FR["x"], y=FR["y"] - 120.0)


def scene_s10(i, cam):
    t = i / FPS
    pl = SA.bar(t, cam, table=False)
    pl += C.friends("laugh", x=FR_X, y=FR_Y, z=FR["z"], scale=FR_S, t=(i - S10[0]) / FPS)
    if i >= EV["bond_hit"]:
        pl += GX.wood_joint(False, FR["x"], FR["y"] - 45.0, FR["z"] - 8.0, scale=0.72,
                            t=(i - EV["bond_hit"]) / FPS)
    return pl, SA.STAGE_BG["bar"]


# ---------------------------------------------------------------- S11: Mazboot. Aasaan. Ready.
S11 = R["S11"]
cam11 = _log_push_cam("S11", DX, DY - 25.0, DZ, 2.2, 2.72, ap=2.0)


def scene_s11(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0)
    if i >= EV["beat_mazboot_1"]:
        pl += GX.wood_joint(False, DX - 65.0, DY - 15.0, DZ + 2.0, scale=0.50,
                            t=(i - EV["beat_mazboot_1"]) / FPS)
    if i >= EV["beat_aasaan_1"]:
        pl += GX.fevicol_dabba(DX + 60.0, DY - 38.0, DZ, scale=0.55, rot=2.5,
                               t=(i - EV["beat_aasaan_1"]) / FPS)
    if i >= EV["beat_ready_1"]:
        pl += GX.badge("100% MAZBOOT", "READY TO USE", DX, DY + 80.0, DZ - 6.0,
                       scale=0.52, rot=-2.0, t=(i - EV["beat_ready_1"]) / FPS)
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S12: 1970 30-gram tube
S12 = R["S12"]
cam12 = _log_push_cam("S12", DX, DY - 25.0, DZ, 2.25, 2.75, ap=2.2)


def scene_s12(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0)
    pl += GX.fevicol_tube(DX, DY - 40.0, DZ, scale=0.64, rot=-4.0, t=max(0.0, (i - S12[0]) / FPS))
    pl += P.year_card("1970", WIDTH / 2, 340.0, t=max(0.0, (i - EV["tube_1970"]) / FPS))
    if i >= EV["tube_pop"]:
        pl += GX.badge("30 GRAM TUBE", "POCKET PACK", DX, DY + 80.0, DZ - 6.0,
                       scale=0.52, rot=-2.0, t=(i - EV["tube_pop"]) / FPS)
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S13: Repeat beat + drifting 30g tubes
S13 = R["S13"]
cam13 = _log_push_cam("S13", DX, DY - 25.0, DZ, 2.25, 2.75, ap=2.0)


def scene_s13(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0)
    if i >= EV["beat_mazboot_2"]:
        pl += GX.wood_joint(False, DX - 65.0, DY - 15.0, DZ + 2.0, scale=0.48,
                            t=(i - EV["beat_mazboot_2"]) / FPS)
    if i >= EV["beat_aasaan_2"]:
        pl += GX.fevicol_tube(DX + 60.0, DY - 38.0, DZ, scale=0.55, rot=4.0,
                              t=(i - EV["beat_aasaan_2"]) / FPS)
    if i >= EV["beat_ready_2"]:
        pl += GX.badge("HAR HAATH MEIN", "FEVICOL 30G", DX, DY + 80.0, DZ - 6.0,
                       scale=0.52, rot=-2.0, t=(i - EV["beat_ready_2"]) / FPS)
    pl += GX.drifting_tubes(t, seed=1970, n=12, width=1080, height=1300)
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S14: Pehle workshop (store impressed)
S14 = R["S14"]
cam14 = _log_push_cam("S14", ST_B["x"], ST_B["y"] - 220.0, ST_B["z"], 1.05, 1.28, ap=1.4)


def scene_s14(i, cam):
    t = i / FPS
    pl = SB.store(t, cam, shelf_boxes=True)
    pl += C.buyer("impressed", x=ST_B["x"], y=ST_B["y"] - 240.0, z=ST_B["z"], scale=0.44, t=t, k=1.0)
    pl += GX.fevicol_dabba(ST_B["x"] - 170.0, ST_B["y"] - 140.0, ST_B["z"] - 6.0, scale=0.68,
                           t=max(0.0, (i - S14[0]) / FPS))
    return pl, SB.STAGE_BG["store"]


# ---------------------------------------------------------------- S15: Phir school bag (30g tube + school badge)
S15 = R["S15"]
cam15 = _log_push_cam("S15", DX, DY - 25.0, DZ, 2.2, 2.72, ap=2.0)


def scene_s15(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0)
    pl += GX.fevicol_tube(DX, DY - 42.0, DZ, scale=0.66, rot=6.0, t=max(0.0, (i - S15[0]) / FPS))
    if i >= EV["school_pop"]:
        pl += GX.badge("SCHOOL BAG", "HAR DESK PAR", DX, DY + 80.0, DZ - 6.0,
                       scale=0.52, rot=-2.0, t=(i - EV["school_pop"]) / FPS)
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S16: Phir har ghar (TV ad)
S16 = R["S16"]
rig16 = CameraRig(Camera(x=0.0, y=-80.0, zoom=1.12, focus_z=0.0, aperture=1.2), seed=316)
rig16.push_in(S16[0], S16[1], by=1.20, y=-90.0)


def scene_s16(i, cam):
    t = i / FPS
    pl = SB.tv_studio(t, cam)
    pl += P.tv_frame(0.0, -90.0, -4.0, scale=0.85, glare=1.0)
    pl += GX.fevicol_dabba(-90.0, -90.0, -2.0, scale=0.66, rot=-4.0, t=1.0)
    pl += GX.badge("HAR GHAR KA", "MAJBOOT JOD", 85.0, -90.0, -2.0, scale=0.76,
                   t=max(0.0, (i - EV["tv_chime"]) / FPS))
    return pl, SB.STAGE_BG["tv"]


# ---------------------------------------------------------------- S17: Quiet turn - Fevicol dabba alone in lamp pool
S17 = R["S17"]
cam17 = _log_push_cam("S17", DX, DY - 20.0, DZ, 2.4, 2.75, ap=2.2)


def scene_s17(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0)
    pl += GX.fevicol_dabba(DX, DY - 20.0, DZ, scale=0.68, t=1.0)
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S18: Sunset desk with rim-lit Raju (grin/celebrate) + Hinglish end card
S18 = R["S18"]
GX18, GY18, GZ18 = 35.0, -270.0, 40.0
_eye18 = RJ.bust_point("eye_l", x=GX18, y=GY18, scale=0.85)[1]
rig18 = CameraRig(Camera(x=GX18 + 15.0, y=_eye18 + 75.0, zoom=1.22, focus_z=GZ18, aperture=1.4), seed=318)
rig18.pull_out(S18[0], S18[1], by=1.18, x=GX18, y=_eye18 + 55.0)


def clamp18(cam):
    cam = SA.clamp("desk", cam, 8.0)
    x0, y0, x1, y1 = RJ.bust_bounds(x=GX18, y=GY18, scale=0.85)
    x, y, zm = clamp_camera(cam.x, cam.y, cam.zoom, cam.roll, (x0, y0 - 4000.0, x1, y1), GZ18, 8.0)
    return replace(cam, x=x, y=y, zoom=zm)


def scene_s18(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, mode="sunset", typing=0.0, lamp=0.0, chair=False)
    pl += RJ.bust("grin", "34", x=GX18, y=GY18, z=GZ18, scale=0.85, t=t, rim=True)
    pl += GX.fevicol_dabba(DX + 20.0, DY - 15.0, DZ, scale=0.62, t=1.0)
    tail_start = S18[1] - int(3.0 * FPS)
    if i >= tail_start:
        pl += GX.end_card("Dukaandaar nahi.", "Ustaad ko apna brand banao.", (i - tail_start) / FPS)
    return pl, SA.STAGE_BG["desk"]


SHOTS: list[ShotDef] = [
    ShotDef("S10", scene_s10, rig10, enter=blur_whip("left", 5), clamp=bar_clamp, name="S10 carpenters wood test"),
    ShotDef("S11", scene_s11, cam11, enter=blur_whip("right", 5), clamp=desk_clamp, name="S11 Mazboot Aasaan Ready"),
    ShotDef("S12", scene_s12, cam12, clamp=desk_clamp, name="S12 1970 30g tube"),
    ShotDef("S13", scene_s13, cam13, clamp=desk_clamp, name="S13 repeat beat + drifting tubes"),
    ShotDef("S14", scene_s14, cam14, enter=blur_whip("left", 5), clamp=store_clamp, name="S14 workshop store"),
    ShotDef("S15", scene_s15, cam15, enter=blur_whip("right", 5), clamp=desk_clamp, name="S15 school bag tube"),
    ShotDef("S16", scene_s16, rig16, enter=blur_whip("left", 5), clamp=tv_clamp, name="S16 TV har ghar"),
    ShotDef("S17", scene_s17, cam17, clamp=desk_clamp, name="S17 quiet turn"),
    ShotDef("S18", scene_s18, rig18, clamp=clamp18, name="S18 sunset Raju + end card"),
]


def prewarm():
    GX.fevicol_tube_sprite()
    GX.badge_sprite("100% MAZBOOT", "READY TO USE", GX.YELLOW, GX.INK)
    GX.badge_sprite("30 GRAM TUBE", "POCKET PACK", GX.YELLOW, GX.INK)
    GX.badge_sprite("HAR HAATH MEIN", "FEVICOL 30G", GX.YELLOW, GX.INK)
    GX.badge_sprite("SCHOOL BAG", "HAR DESK PAR", GX.YELLOW, GX.INK)
    GX.badge_sprite("HAR GHAR KA", "MAJBOOT JOD", GX.YELLOW, GX.INK)
    GX.end_card_bg()
    sz = min(GX.fit_size(p, "rockwell_bold", 840.0, 96.0)
             for L in ("Dukaandaar nahi.", "Ustaad ko apna brand banao.")
             for p in GX._split_line(L))
    for L in ("Dukaandaar nahi.", "Ustaad ko apna brand banao."):
        GX.end_line_sprite(L, round(sz, 1))
