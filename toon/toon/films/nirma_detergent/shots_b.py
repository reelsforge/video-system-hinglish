"""nirma-detergent, second half: S10-S17 (neighbours laugh/try, repeat beat + rupee notes, kirana store, TV jingle, newspaper, 1980s #1 grin, quiet turn, sunset + Hinglish end card)."""
from __future__ import annotations

from dataclasses import replace

from toon.core import Camera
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

BA = SA.ANCHORS["bar"]
FR = BA["friends"]
ST_B = SB.ANCHORS["store"]["buyer_bust"]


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


def bar_clamp(cam):
    return SA.clamp("bar", cam, 8.0)


def store_clamp(cam):
    return SB.clamp("store", cam, 8.0)


def tv_clamp(cam):
    return SB.clamp("tv", cam, 8.0)


# ---------------------------------------------------------------- S10: Neighbours laugh, then try Nirma packet
S10 = R["S10"]
FR_S = 0.44
_tbl = C.friends_point("table", scale=FR_S)
FR_X = FR["x"] - _tbl[0]
FR_Y = FR["table_top_y"] + 70.0 * FR_S - _tbl[1] + 55.0
rig10 = CameraRig(Camera(x=FR["x"] - 35.0, y=FR["y"] - 140.0, zoom=1.15, focus_z=FR["z"], aperture=1.0), seed=210)
rig10.push_in(S10[0], S10[1], by=1.20, x=FR["x"], y=FR["y"] - 120.0)


def scene_s10(i, cam):
    t = i / FPS
    pl = SA.bar(t, cam, table=False)
    pl += C.friends("laugh", x=FR_X, y=FR_Y, z=FR["z"], scale=FR_S, t=(i - S10[0]) / FPS)
    if i >= EV["packet_drop"]:
        pl += GX.nirma_packet(FR["x"], FR["y"] - 40.0, FR["z"] - 8.0, scale=0.68,
                              t=(i - EV["packet_drop"]) / FPS)
    return pl, SA.STAGE_BG["bar"]


# ---------------------------------------------------------------- S11: Repeat Cycle / Packet / Rs. 3 + fluttering Rs. notes
S11 = R["S11"]
cam11 = _log_push_cam("S11", DX, DY - 20.0, DZ, 2.3, 2.9, ap=2.0)


def scene_s11(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0)
    if i >= EV["beat_cycle_2"]:
        pl += GX.cycle_wheel(DX - 65.0, DY + 10.0, DZ + 2.0, scale=0.58, t=t, spin_dps=280.0)
    if i >= EV["beat_pack_2"]:
        pl += GX.nirma_packet(DX + 55.0, DY - 20.0, DZ, scale=0.62, rot=2.0, t=(i - EV["beat_pack_2"]) / FPS)
    if i >= EV["beat_price_2"]:
        pl += GX.badge("Rs. 3 / KG", "TEEN RUPAYE", DX, DY + 115.0, DZ - 6.0,
                       scale=0.62, rot=-2.0, t=(i - EV["beat_price_2"]) / FPS)
    pl += GX.rupee_notes(t, seed=1969, n=12, width=1080, height=1300)
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S12: Mohalle ki dukaan - buyer impressed + Nirma packets
S12 = R["S12"]
cam12 = _log_push_cam("S12", ST_B["x"], ST_B["y"] - 80.0, ST_B["z"], 1.0, 1.25, ap=1.4, set_fn=SB)


def scene_s12(i, cam):
    t = i / FPS
    pl = SB.store(t, cam, shelf_boxes=True)
    pl += C.buyer("impressed", x=ST_B["x"], y=ST_B["y"], z=ST_B["z"], scale=0.55, t=t, k=1.0)
    pl += GX.nirma_packet(ST_B["x"] - 160.0, ST_B["y"] - 40.0, ST_B["z"] - 6.0, scale=0.72,
                          t=max(0.0, (i - EV["store_chime"]) / FPS))
    return pl, SB.STAGE_BG["store"]


# ---------------------------------------------------------------- S13: TV jingle
S13 = R["S13"]
rig13 = CameraRig(Camera(x=0.0, y=-80.0, zoom=1.12, focus_z=0.0, aperture=1.2), seed=213)
rig13.push_in(S13[0], S13[1], by=1.20, y=-90.0)


def scene_s13(i, cam):
    t = i / FPS
    pl = SB.tv_studio(t, cam)
    pl += P.tv_frame(0.0, -90.0, -4.0, scale=0.85, glare=1.0)
    pl += GX.nirma_packet(-90.0, -90.0, -2.0, scale=0.68, rot=-4.0, t=1.0)
    pl += GX.badge("WASHING POWDER", "NIRMA JINGLE", 85.0, -90.0, -2.0, scale=0.78,
                   t=max(0.0, (i - EV["tv_chime"]) / FPS))
    return pl, SB.STAGE_BG["tv"]


# ---------------------------------------------------------------- S14: Poora desh - newspaper spin + gold star
S14 = R["S14"]
cam14 = _log_push_cam("S14", DX, DY - 20.0, DZ, 2.2, 2.75, ap=2.0)


def scene_s14(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0)
    spin = min(1.0, max(0.0, (i - S14[0]) / 10.0))
    pl += P.newspaper("NIRMA #1 IN INDIA", DX, DY - 20.0, DZ - 4.0, scale=0.52, spin=spin)
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S15: 1980s #1 - Karsanbhai grinning + badge
S15 = R["S15"]
GZ15 = 40.0
GX15, GY15 = 35.0, 120.0
_eye15 = G.bust_point("eye_l", x=GX15, y=GY15, scale=0.95)[1]
rig15 = CameraRig(Camera(x=GX15 + 20.0, y=_eye15 + 120.0, zoom=1.18, focus_z=GZ15, aperture=2.0), seed=215)
rig15.push_in(S15[0], S15[1], by=1.22, y=_eye15 + 90.0)


def clamp15(cam):
    cam = SA.clamp("desk", cam, 8.0)
    x0, y0, x1, y1 = G.bust_bounds(x=GX15, y=GY15, scale=0.95)
    x, y, zm = clamp_camera(cam.x, cam.y, cam.zoom, cam.roll, (x0, y0 - 4000.0, x1, y1), GZ15, 8.0)
    return replace(cam, x=x, y=y, zoom=zm)


def scene_s15(i, cam):
    t = i / FPS
    f_blink = S15[0] + 6
    if i < f_blink:
        expr = "idea"
    elif i < f_blink + 2:
        expr = "blink"
    else:
        expr = "grin"
    pl = SA.desk(t, cam, typing=0.0, chair=False)
    pl += G.bust(expr, x=GX15, y=GY15, z=GZ15, scale=0.95, t=t)
    if i >= EV["crown_pop"]:
        pl += GX.badge("1980s #1", "BEAT SURF", GX15 + 145.0, _eye15 - 110.0, GZ15 - 8.0,
                       scale=0.82, rot=4.0, t=(i - EV["crown_pop"]) / FPS)
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S16: Quiet turn - Nirma packet alone in lamp pool
S16 = R["S16"]
cam16 = _log_push_cam("S16", DX, DY - 20.0, DZ, 2.4, 2.75, ap=2.2)


def scene_s16(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0)
    pl += GX.nirma_packet(DX, DY - 20.0, DZ, scale=0.68, t=1.0)
    return pl, SA.STAGE_BG["desk"]


# ---------------------------------------------------------------- S17: Sunset desk + custom Hinglish end card
S17 = R["S17"]
rig17 = CameraRig(Camera(x=DX + 10.0, y=DY - 30.0, zoom=1.4, focus_z=DZ, aperture=1.4), seed=217)
rig17.pull_out(S17[0], S17[1], by=1.22, x=DX, y=DY - 40.0)


def scene_s17(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, mode="sunset", typing=0.0, lamp=0.0)
    pl += GX.nirma_packet(DX, DY - 20.0, DZ, scale=0.64, t=1.0)
    tail_start = S17[1] - int(3.0 * FPS)
    if i >= tail_start:
        pl += GX.end_card("Product wahi.", "Keemat aur bharosa naya.", (i - tail_start) / FPS)
    return pl, SA.STAGE_BG["desk"]


SHOTS: list[ShotDef] = [
    ShotDef("S10", scene_s10, rig10, enter=blur_whip("left", 5), clamp=bar_clamp, name="S10 neighbours laugh & try"),
    ShotDef("S11", scene_s11, cam11, enter=blur_whip("right", 5), clamp=desk_clamp, name="S11 repeat beat + Rs notes"),
    ShotDef("S12", scene_s12, cam12, enter=blur_whip("left", 5), clamp=store_clamp, name="S12 kirana store"),
    ShotDef("S13", scene_s13, rig13, enter=blur_whip("right", 5), clamp=tv_clamp, name="S13 TV jingle"),
    ShotDef("S14", scene_s14, cam14, enter=blur_whip("left", 5), clamp=desk_clamp, name="S14 newspaper"),
    ShotDef("S15", scene_s15, rig15, clamp=clamp15, name="S15 1980s #1 grin"),
    ShotDef("S16", scene_s16, cam16, clamp=desk_clamp, name="S16 quiet turn"),
    ShotDef("S17", scene_s17, rig17, clamp=desk_clamp, name="S17 sunset + end card"),
]


def prewarm():
    GX.rupee_note_sprite()
    GX.badge_sprite("WASHING POWDER", "NIRMA JINGLE", GX.YELLOW, GX.INK)
    GX.badge_sprite("1980s #1", "BEAT SURF", GX.YELLOW, GX.INK)
    P.newspaper_sprite("NIRMA #1 IN INDIA")
    GX.end_card_bg()
    sz = min(GX.fit_size(p, "rockwell_bold", 840.0, 96.0)
             for L in ("Product wahi.", "Keemat aur bharosa naya.")
             for p in GX._split_line(L))
    for L in ("Product wahi.", "Keemat aur bharosa naya."):
        GX.end_line_sprite(L, round(sz, 1))
