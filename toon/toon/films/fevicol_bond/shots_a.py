"""fevicol-bond, first half: S1-S9 (1959 saresh pot hook, Balvant/Raju at night desk, smelly saresh workshop,
dead-still broken wood joint, night lab resin beaker, clean white resin drop, Fevicol dabba reveal,
sceptical shopkeeper, Balvant/Raju 34 pivot to carpenters)."""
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
from toon.films.fevicol_bond.common import EV, R, ShotDef, fps, wf

FPS = float(fps)

LP = SA.ANCHORS["desk"]["lamp_pool"]
DX, DY, DZ = LP["x"], LP["y"], LP["z"] - 4.0
ST_L = SB.ANCHORS["store"]["counter_top_left"]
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


# ---------------------------------------------------------------- S1: 1959 boiling saresh pot hook
S1 = R["S1"]
cam1 = _log_push_cam("S1", DX, DY - 20.0, DZ, 2.2, 2.75, ap=2.0)


def scene_s1(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0, paper=0.0)
    pl += GX.saresh_pot(DX, DY - 15.0, DZ, scale=0.72, t=max(0.0, (i - S1[0]) / FPS))
    pl += P.year_card("1959", WIDTH / 2, 340.0, t=max(0.0, (i - EV["card_snap"]) / FPS))
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S2: Balvant Parekh (Raju bust) at night desk
S2 = R["S2"]
GZ2 = 40.0
GX2, GY2 = 35.0, -270.0
_eye2 = RJ.bust_point("eye_l", x=GX2, y=GY2, scale=0.85)[1]
rig2 = CameraRig(Camera(x=GX2 + 15.0, y=_eye2 + 75.0, zoom=1.18, focus_z=GZ2, aperture=2.0), seed=302)
rig2.push_in(S2[0], S2[1], by=1.22, y=_eye2 + 45.0)


def clamp2(cam):
    cam = SA.clamp("desk", cam, 8.0)
    x0, y0, x1, y1 = RJ.bust_bounds(x=GX2, y=GY2, scale=0.85)
    x, y, zm = clamp_camera(cam.x, cam.y, cam.zoom, cam.roll, (x0, y0 - 4000.0, x1, y1), GZ2, 8.0)
    return replace(cam, x=x, y=y, zoom=zm)


def scene_s2(i, cam):
    t = i / FPS
    f_turn = wf("Balvant", S2[0])
    if i < f_turn - 2:
        expr = "neutral"
    elif i < f_turn:
        expr = "blink"
    else:
        expr = "idea"
    pl = SA.desk(t, cam, typing=0.0, chair=False)
    pl += RJ.bust(expr, "front", x=GX2, y=GY2, z=GZ2, scale=0.85, t=t)
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S3: Carpenters using smelly saresh glue
S3 = R["S3"]
cam3 = _log_push_cam("S3", -140.0, ST_L["y"] - 140.0, ST_L["z"], 1.05, 1.32, ap=1.4)


def scene_s3(i, cam):
    t = i / FPS
    pl = SB.store(t, cam, shelf_boxes=True)
    pl += GX.saresh_pot(-150.0, ST_L["y"] - 150.0, ST_L["z"] - 4.0, scale=0.95, t=max(0.0, (i - S3[0]) / FPS))
    if i >= EV["saresh_warn"]:
        pl += GX.badge("SARESH GLUE", "ANIMAL FAT", 110.0, ST_L["y"] - 320.0, ST_L["z"] - 6.0,
                       scale=0.86, rot=-3.0, t=(i - EV["saresh_warn"]) / FPS, bg="#cd2f27", fg="#ffffff")
    return pl, SB.STAGE_BG["store"]


# ---------------------------------------------------------------- S4: Dead-still punch hold on broken wood joint
S4 = R["S4"]
_x4, _y4 = SA.aim(-150.0, ST_L["y"] - 150.0, ST_L["z"] - 4.0, 1.60)
cam4 = Camera(x=_x4, y=_y4, zoom=1.60, focus_z=ST_L["z"] - 4.0, aperture=2.0)


def scene_s4(i, cam):
    t = i / FPS
    pl = SB.store(t, cam, shelf_boxes=True)
    pl += GX.wood_joint(True, -150.0, ST_L["y"] - 165.0, ST_L["z"] - 4.0, scale=0.92, t=1.0)
    pl += GX.badge("WEAK BOND", "TOOT JAATA THA", -150.0, ST_L["y"] + 45.0, ST_L["z"] - 8.0,
                   scale=0.88, rot=-2.5, t=1.0, bg="#cd2f27", fg="#ffffff")
    return pl, SB.STAGE_BG["store"]


# ---------------------------------------------------------------- S5: Night lab chemical formula
S5 = R["S5"]
rig5 = CameraRig(Camera(x=DX - 10.0, y=DY - 50.0, zoom=1.32, focus_z=DZ, aperture=1.4), seed=305)
rig5.pull_out(S5[0], S5[1], by=1.20, x=DX, y=DY - 30.0)


def scene_s5(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0, lamp=1.0)
    pl += GX.resin_beaker(DX - 10.0, DY - 20.0, DZ, scale=0.72, t=max(0.0, (i - EV["lab_pop"]) / FPS))
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S6: Clean white ready-to-use resin drop
S6 = R["S6"]
cam6 = _log_push_cam("S6", DX, DY - 25.0, DZ, 2.25, 2.75, ap=2.2)


def scene_s6(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0)
    pl += GX.resin_drop(DX, DY - 45.0, DZ, scale=0.64, t=max(0.0, (i - S6[0]) / FPS))
    if i >= EV["resin_clean"]:
        pl += GX.badge("NO HEAT", "READY TO USE", DX, DY + 78.0, DZ - 6.0,
                       scale=0.52, rot=-2.0, t=(i - EV["resin_clean"]) / FPS, bg="#e7f5ff", fg=GX.INK)
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S7: Fevicol dabba reveal
S7 = R["S7"]
cam7 = _log_push_cam("S7", DX, DY - 25.0, DZ, 2.35, 2.90, ap=2.2)


def scene_s7(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0)
    pl += GX.fevicol_dabba(DX, DY - 42.0, DZ, scale=0.64, t=max(0.0, (i - S7[0]) / FPS))
    if i >= EV["fevicol_pop"]:
        pl += GX.badge("FEVICOL", "1959 LAUNCH", DX, DY + 80.0, DZ - 6.0,
                       scale=0.52, rot=-2.0, t=(i - EV["fevicol_pop"]) / FPS)
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S8: Sceptical shopkeeper
S8 = R["S8"]
cam8 = _log_push_cam("S8", ST_B["x"], ST_B["y"] - 220.0, ST_B["z"], 1.05, 1.28, ap=1.4)


def scene_s8(i, cam):
    t = i / FPS
    pl = SB.store(t, cam, shelf_boxes=True)
    pl += C.buyer("sceptical", x=ST_B["x"], y=ST_B["y"] - 240.0, z=ST_B["z"], scale=0.44, t=t)
    if i >= EV["shop_sceptic"]:
        pl += GX.badge("KAUN LEGA?", "NO DEMAND", ST_B["x"] + 165.0, ST_B["y"] - 320.0, ST_B["z"] - 8.0,
                       scale=0.80, rot=-5.0, t=(i - EV["shop_sceptic"]) / FPS, bg="#cd2f27", fg="#ffffff")
    return pl, SB.STAGE_BG["store"]


# ---------------------------------------------------------------- S9: Balvant (Raju 34 idea) pivots straight to carpenters
S9 = R["S9"]
_eye9 = RJ.bust_point("eye_l", x=GX2, y=GY2, scale=0.85)[1]
rig9 = CameraRig(Camera(x=GX2 + 20.0, y=_eye9 + 75.0, zoom=1.18, focus_z=GZ2, aperture=2.0), seed=309)
rig9.push_in(S9[0], S9[1], by=1.20, y=_eye9 + 45.0)


def scene_s9(i, cam):
    t = i / FPS
    f_turn = wf("carpenters", S9[0])
    if i < f_turn - 2:
        expr, view = "neutral", "front"
    elif i < f_turn:
        expr, view = "blink", "front"
    else:
        expr, view = "idea", "34"
    pl = SA.desk(t, cam, typing=0.0, chair=False)
    pl += RJ.bust(expr, view, x=GX2, y=GY2, z=GZ2, scale=0.85, t=t)
    if i >= EV["pivot_card"]:
        pl += GX.badge("CARPENTERS", "DIRECT PITCH", GX2 + 145.0, _eye9 - 175.0, GZ2 - 8.0,
                       scale=0.56, rot=4.0, t=(i - EV["pivot_card"]) / FPS)
    return pl, SA.STAGE_BG["desk"]


SHOTS: list[ShotDef] = [
    ShotDef("S1", scene_s1, cam1, clamp=desk_clamp, name="S1 1959 saresh pot hook"),
    ShotDef("S2", scene_s2, rig2, clamp=clamp2, name="S2 Balvant Raju intro"),
    ShotDef("S3", scene_s3, cam3, enter=blur_whip("left", 5), clamp=store_clamp, name="S3 saresh animal fat"),
    ShotDef("S4", scene_s4, lambda i: cam4, clamp=store_clamp, name="S4 broken wood hold"),
    ShotDef("S5", scene_s5, rig5, enter=blur_whip("right", 5), clamp=desk_clamp, name="S5 night lab resin"),
    ShotDef("S6", scene_s6, cam6, clamp=desk_clamp, name="S6 clean white drop"),
    ShotDef("S7", scene_s7, cam7, clamp=desk_clamp, name="S7 Fevicol dabba reveal"),
    ShotDef("S8", scene_s8, cam8, enter=blur_whip("left", 5), clamp=store_clamp, name="S8 sceptical shopkeeper"),
    ShotDef("S9", scene_s9, rig9, enter=blur_whip("right", 5), clamp=clamp2, name="S9 Raju 34 carpenter pivot"),
]


def prewarm():
    GX.saresh_pot_sprite()
    GX.wood_joint_sprite(True)
    GX.wood_joint_sprite(False)
    GX.resin_beaker_sprite()
    GX.resin_drop_sprite()
    GX.fevicol_dabba_sprite()
    GX.badge_sprite("SARESH GLUE", "ANIMAL FAT", "#cd2f27", "#ffffff")
    GX.badge_sprite("WEAK BOND", "TOOT JAATA THA", "#cd2f27", "#ffffff")
    GX.badge_sprite("NO HEAT", "READY TO USE", "#e7f5ff", GX.INK)
    GX.badge_sprite("FEVICOL", "1959 LAUNCH", GX.YELLOW, GX.INK)
    GX.badge_sprite("KAUN LEGA?", "NO DEMAND", "#cd2f27", "#ffffff")
    GX.badge_sprite("CARPENTERS", "DIRECT PITCH", GX.YELLOW, GX.INK)
