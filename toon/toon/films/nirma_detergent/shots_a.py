"""nirma-detergent, first half: S1-S9 (1969 cycle hook, Karsanbhai at night desk, Surf Rs. 13 luxury, lab & bucket, Nirma reveal, Cycle/Packet/Rs.3 beat, guarantee stamp)."""
from __future__ import annotations

from dataclasses import replace

from toon.core import WIDTH, Camera
from toon.stage import CameraRig, blur_whip
from toon.stage.camera import clamp_camera
from toon.films.pet_rock import cast as C
from toon.films.pet_rock import gary as G
from toon.films.pet_rock import props as P
from toon.films.pet_rock import sets_a as SA
from toon.films.pet_rock import sets_b as SB
from toon.films.nirma_detergent import gfx as GX
from toon.films.nirma_detergent.common import EV, R, ShotDef, fps, wf

FPS = float(fps)

LP = SA.ANCHORS["desk"]["lamp_pool"]
DX, DY, DZ = LP["x"], LP["y"], LP["z"] - 4.0

ST_L = SB.ANCHORS["store"]["counter_top_left"]
ST_R = SB.ANCHORS["store"]["counter_top_right"]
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


def store_clamp(cam):
    return SB.clamp("store", cam, 8.0)


# ---------------------------------------------------------------- S1: 1969 cycle wheel + Nirma packet + Rs. 3 stamp
S1 = R["S1"]
cam1 = _log_push_cam("S1", DX, DY - 20.0, DZ, 2.2, 2.75, ap=2.0)


def scene_s1(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0, paper=0.0)
    pl += GX.cycle_wheel(DX - 55.0, DY + 5.0, DZ + 2.0, scale=0.68, t=t, spin_dps=240.0)
    pl += GX.nirma_packet(DX + 45.0, DY - 15.0, DZ, scale=0.64, rot=3.0, t=max(0.0, (i - S1[0]) / FPS))
    if i >= EV["price_stamp_3"]:
        pl += GX.badge("Rs. 3 / KG", "DOOR TO DOOR", DX, DY + 115.0, DZ - 6.0,
                       scale=0.62, rot=-2.5, t=(i - EV["price_stamp_3"]) / FPS)
    pl += P.year_card("1969", WIDTH / 2, 340.0, t=max(0.0, (i - EV["card_snap"]) / FPS))
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S2: Karsanbhai (Gary rig) at night desk
S2 = R["S2"]
GZ2 = 40.0
GX2, GY2 = 35.0, -170.0
_eye2 = G.bust_point("eye_l", x=GX2, y=GY2, scale=0.88)[1]
rig2 = CameraRig(Camera(x=GX2 + 20.0, y=_eye2 + 80.0, zoom=1.22, focus_z=GZ2, aperture=2.0), seed=202)
rig2.push_in(S2[0], S2[1], by=1.24, y=_eye2 + 50.0)


def clamp2(cam):
    cam = SA.clamp("desk", cam, 8.0)
    x0, y0, x1, y1 = G.bust_bounds(x=GX2, y=GY2, scale=0.88)
    x, y, zm = clamp_camera(cam.x, cam.y, cam.zoom, cam.roll, (x0, y0 - 4000.0, x1, y1), GZ2, 8.0)
    return replace(cam, x=x, y=y, zoom=zm)


def scene_s2(i, cam):
    t = i / FPS
    f_turn = wf("Karsanbhai", S2[0])
    if i < f_turn - 2:
        expr = "tired"
    elif i < f_turn:
        expr = "blink"
    else:
        expr = "idea"
    pl = SA.desk(t, cam, typing=0.0, chair=False)
    pl += G.bust(expr, x=GX2, y=GY2, z=GZ2, scale=0.88, t=t)
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S3: Store counter with Surf Rs. 13/kg
S3 = R["S3"]
cam3 = _log_push_cam("S3", -160.0, ST_L["y"] - 140.0, ST_L["z"], 1.05, 1.35, ap=1.4)


def scene_s3(i, cam):
    t = i / FPS
    pl = SB.store(t, cam, shelf_boxes=True)
    pl += GX.surf_box(-160.0, ST_L["y"] - 160.0, ST_L["z"] - 4.0, scale=0.95, t=max(0.0, (i - S3[0]) / FPS))
    pl += P.price_sign("Rs. 13", 120.0, ST_L["y"] - 420.0, ST_L["z"] - 6.0, scale=0.95, t=t)
    return pl, SB.STAGE_BG["store"]


# ---------------------------------------------------------------- S4: Dead-still punch hold on Rs. 13 luxury
S4 = R["S4"]
_x4, _y4 = SA.aim(-160.0, ST_L["y"] - 150.0, ST_L["z"] - 4.0, 1.65)
cam4 = Camera(x=_x4, y=_y4, zoom=1.65, focus_z=ST_L["z"] - 4.0, aperture=2.0)


def scene_s4(i, cam):
    t = i / FPS
    pl = SB.store(t, cam, shelf_boxes=True)
    pl += GX.surf_box(-160.0, ST_L["y"] - 160.0, ST_L["z"] - 4.0, scale=0.95, t=1.0)
    pl += GX.badge("Rs. 13 / KG", "LUXURY PRICE", -160.0, ST_L["y"] + 45.0, ST_L["z"] - 8.0,
                   scale=0.95, rot=-3.0, t=1.0, bg="#cd2f27", fg="#ffffff")
    return pl, SB.STAGE_BG["store"]


# ---------------------------------------------------------------- S5: Night lab formula at desk
S5 = R["S5"]
rig5 = CameraRig(Camera(x=DX - 10.0, y=DY - 50.0, zoom=1.35, focus_z=DZ, aperture=1.4), seed=205)
rig5.pull_out(S5[0], S5[1], by=1.20, x=DX, y=DY - 30.0)


def scene_s5(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0, lamp=1.0)
    pl += GX.beaker_prop(DX - 20.0, DY - 20.0, DZ, scale=0.72, t=max(0.0, (i - EV["beaker_pop"]) / FPS))
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S6: Backyard bucket mixing powder
S6 = R["S6"]
cam6 = _log_push_cam("S6", DX, DY - 20.0, DZ, 2.3, 2.9, ap=2.2)


def scene_s6(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0)
    pl += GX.bucket_prop(DX, DY - 15.0, DZ, scale=0.64, t=max(0.0, (i - EV["bucket_splash"]) / FPS))
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S7: Yellow Nirma packet reveal
S7 = R["S7"]
cam7 = _log_push_cam("S7", DX, DY - 20.0, DZ, 2.4, 3.05, ap=2.2)


def scene_s7(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0)
    pl += GX.nirma_packet(DX, DY - 20.0, DZ, scale=0.68, t=max(0.0, (i - S7[0]) / FPS))
    if i >= EV["nirma_reveal"]:
        pl += GX.badge("NIRMA", "Rs. 3 / KG", DX, DY + 115.0, DZ - 6.0,
                       scale=0.58, rot=-2.0, t=(i - EV["nirma_reveal"]) / FPS)
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S8: Running beat 1 - Cycle. Yellow packet. Teen rupaye.
S8 = R["S8"]
cam8 = _log_push_cam("S8", DX, DY - 20.0, DZ, 2.2, 2.75, ap=2.0)


def scene_s8(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0)
    if i >= EV["beat_cycle_1"]:
        pl += GX.cycle_wheel(DX - 65.0, DY + 10.0, DZ + 2.0, scale=0.58, t=t, spin_dps=220.0)
    if i >= EV["beat_pack_1"]:
        pl += GX.nirma_packet(DX + 55.0, DY - 20.0, DZ, scale=0.62, rot=2.0, t=(i - EV["beat_pack_1"]) / FPS)
    if i >= EV["beat_price_1"]:
        pl += GX.badge("Rs. 3 / KG", "TEEN RUPAYE", DX, DY + 115.0, DZ - 6.0,
                       scale=0.62, rot=-2.0, t=(i - EV["beat_price_1"]) / FPS)
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S9: Money-back guarantee with buyer in store
S9 = R["S9"]
cam9 = _log_push_cam("S9", ST_B["x"], ST_B["y"] - 220.0, ST_B["z"], 1.05, 1.30, ap=1.4)


def scene_s9(i, cam):
    t = i / FPS
    pl = SB.store(t, cam, shelf_boxes=True)
    pl += C.buyer("sceptical", x=ST_B["x"], y=ST_B["y"] - 240.0, z=ST_B["z"], scale=0.44, t=t)
    if i >= EV["guarantee_stamp"]:
        pl += GX.badge("MONEY BACK", "GUARANTEE", ST_B["x"] + 160.0, ST_B["y"] - 320.0, ST_B["z"] - 8.0,
                       scale=0.82, rot=-5.0, t=(i - EV["guarantee_stamp"]) / FPS, bg="#4f8f3a", fg="#ffffff")
    return pl, SB.STAGE_BG["store"]


SHOTS: list[ShotDef] = [
    ShotDef("S1", scene_s1, cam1, clamp=desk_clamp, name="S1 1969 cycle hook"),
    ShotDef("S2", scene_s2, rig2, clamp=clamp2, name="S2 Karsanbhai at desk"),
    ShotDef("S3", scene_s3, cam3, clamp=store_clamp, name="S3 Surf Rs 13"),
    ShotDef("S4", scene_s4, lambda i: cam4, clamp=store_clamp, name="S4 luxury hold"),
    ShotDef("S5", scene_s5, rig5, enter=blur_whip("left", 5), clamp=desk_clamp, name="S5 lab formula"),
    ShotDef("S6", scene_s6, cam6, clamp=desk_clamp, name="S6 backyard bucket"),
    ShotDef("S7", scene_s7, cam7, clamp=desk_clamp, name="S7 Nirma reveal"),
    ShotDef("S8", scene_s8, cam8, clamp=desk_clamp, name="S8 cycle packet Rs 3"),
    ShotDef("S9", scene_s9, cam9, enter=blur_whip("right", 5), clamp=store_clamp, name="S9 money back"),
]


def prewarm():
    GX.nirma_packet_sprite()
    GX.surf_box_sprite()
    GX.cycle_wheel_sprite()
    GX.beaker_sprite()
    GX.bucket_sprite()
    GX.badge_sprite("Rs. 3 / KG", "DOOR TO DOOR", GX.YELLOW, GX.INK)
    GX.badge_sprite("Rs. 13 / KG", "LUXURY PRICE", "#cd2f27", "#ffffff")
    GX.badge_sprite("Rs. 3 / KG", "TEEN RUPAYE", GX.YELLOW, GX.INK)
    GX.badge_sprite("MONEY BACK", "GUARANTEE", "#4f8f3a", "#ffffff")
