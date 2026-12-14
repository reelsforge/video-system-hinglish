"""Pet Rock, second half: shots S16-S30 (frames 665-1460), staged from the asset modules' public API.

    cd toon && PYTHONPATH=. uv run python -m toon.stage.render toon.films.pet_rock.film_b --frames 665:1460 --workers 3

Every shot pushes or pulls at a constant log rate with the set's layers at their depths, focus on the subject;
S18 is locked off (deadpan) and S27 is the fixed S13 extreme close-up. Picture lands on common.EV frames.
"""
from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache

import numpy as np

from toon.core import HEIGHT, WIDTH, Camera, Placed
from toon.stage import CameraRig, blur_whip
from toon.stage import lens
from toon.stage.anim import ease, progress
from toon.stage.camera import clamp_camera
from toon.stage.whip import BlurWhip
from toon.films.pet_rock import cast, gary, props, sets_a, sets_b
from toon.films.pet_rock import shots_b_fx as FX
from toon.films.pet_rock.common import BEATS, CAPTIONS_END, EV, R, ShotDef, fps, wf

# ============================================================================ shared

DESK = sets_a.ANCHORS["desk"]
POOL = DESK["lamp_pool"]
PX, PY, ZP = POOL["x"], POOL["y"], -1.0          # the rock's contact point in every desk shot
RS = 170.0 / props.ROCK_W                          # the rock is 170 units wide on the desk
RH = props.rock_size()[1] * RS                     # ... and about 113 tall
RCY = PY - RH / 2                                  # its centre
DESK_BG = sets_a.STAGE_BG["desk"]
STORE = sets_b.ANCHORS["store"]
STORE_BG = sets_b.STAGE_BG["store"]


def T(i: int) -> float:
    return i / fps


def desk_clamp(cam: Camera) -> Camera:
    return sets_a.clamp("desk", cam)


def store_clamp(cam: Camera) -> Camera:
    return sets_b.clamp("store", cam)


def xmas_clamp(cam: Camera) -> Camera:
    return sets_b.clamp("xmas", cam)


def with_z(pl, z=None, coc=None, dz=0.0):
    out = []
    for p in pl:
        q = replace(p, z=(p.z + dz) if z is None else z)
        if coc is not None:
            q.coc_override = coc
        out.append(q)
    return out


def bump(cam: Camera, i: int, zooms: dict | None = None, shakes: dict | None = None) -> Camera:
    """Per-frame extras on a camera: zoom multipliers and screen-space shakes (px)."""
    z = (zooms or {}).get(i, 1.0)
    sx, sy = (shakes or {}).get(i, (0.0, 0.0))
    if z == 1.0 and sx == 0 and sy == 0:
        return cam
    return replace(cam, zoom=cam.zoom * z, shake=(cam.shake[0] + sx, cam.shake[1] + sy))


def jolt(f: int, amp: float = 10.0, n: int = 5, seed: int = 0) -> dict:
    """A short decaying jolt from frame f: {frame: (dx, dy)} px."""
    rng = np.random.default_rng(seed)
    out = {}
    for k in range(n):
        a = amp * 0.5 ** k
        ang = rng.uniform(0, 2 * math.pi)
        out[f + k] = (a * 0.5 * math.cos(ang), a * (1.0 if k % 2 == 0 else -0.8))
    return out


def rig(cam: Camera, seed: int, idle: float = 1.0) -> CameraRig:
    return CameraRig(cam, idle_drift=idle, seed=seed)


def screen_to_world(sx: float, sy: float, z: float, cam: Camera) -> tuple[float, float]:
    """The world point at depth z that shows at screen px (sx, sy) under cam (no roll, shake)."""
    m, pan = lens.layer_scale(z, cam.zoom), lens.pan_factor(z, cam.zoom)
    return (sx - WIDTH / 2 + pan * cam.x) / m, (sy - HEIGHT / 2 + pan * cam.y) / m


def puffs(i: int, f0: int, x: float, y: float, z: float, width: float, n: int = 6, life: int = 9,
          scale: float = 0.55, seed: int = 0) -> list[Placed]:
    """A little dust kicked out sideways along a contact line (x +- width/2, y) from frame f0."""
    k = i - f0
    if k < 0 or k >= life:
        return []
    rng = np.random.default_rng(seed)
    u = (k + 1) / life
    out = []
    for j in range(n):
        side = -1 if j % 2 == 0 else 1
        x0 = x + side * width * rng.uniform(0.25, 0.5)
        dx = side * rng.uniform(40, 90) * (1 - (1 - u) ** 2)
        dy = -rng.uniform(10, 40) * (1 - (1 - u) ** 2)
        s = scale * rng.uniform(0.6, 1.1) * (0.5 + 0.9 * u)
        out.append(Placed(FX.puff(), x0 + dx, y + dy, z, scale_x=s, scale_y=s * 0.7,
                          opacity=0.75 * (1 - u) ** 1.3, tag="fx:dust"))
    return out


def rock(i_or_none=None, **kw) -> list[Placed]:
    """The star on the desk at its fixed size and spot (kwargs override)."""
    a = dict(x=PX, y=PY, z=ZP, scale=RS)
    a.update(kw)
    return props.rock(a.pop("x"), a.pop("y"), **a)


# ============================================================================ S16  A bed of wood shavings.
S16 = R["S16"]
LAND16 = 676                                      # the rock lands in the shavings (on "wood")
_seat = next(p for p in props.box_open(PX, PY, ZP, RS) if p.tag == "prop:rock")   # the rock's centre in the box
S16_ROCK_C = (_seat.x, _seat.y)


def s16_lift(i: int) -> float:
    if i >= LAND16:
        return 0.0
    u = (i - S16[0]) / (LAND16 - S16[0])
    return 380.0 * (1.0 - ease("in", u))          # eases down, snapping the last part


def scene_s16(i: int, cam: Camera):
    pl = sets_a.desk(T(i), cam)
    settle = min(1.0, max(0.0, (i - LAND16) / 14.0))
    box = props.box_open(PX, PY, ZP, RS, flaps=1.0, settle=settle, rock_lift=s16_lift(i), detail=2)
    f = progress(i, 670, 679, "inout")               # focus pull: the rim -> the rock
    for p in box:
        if p.tag.startswith("prop:rock") or p.tag == "prop:glint":
            p.coc_override = 7.0 * (1 - f)
        elif p.tag in ("prop:box_back",):
            p.coc_override = 2.5 * (1 - f)
        elif p.tag in ("prop:box_shadow",):
            continue
        else:                                       # rim: front wall, shavings, flaps
            p.coc_override = 3.5 * f
    return pl + box, DESK_BG


r16 = rig(Camera(x=S16_ROCK_C[0], y=S16_ROCK_C[1] + 70.0, zoom=3.3, focus_z=0.0, aperture=2.0), seed=161)
r16.push_in(S16[0], S16[1], by=1.22, y=S16_ROCK_C[1] + 50.0)

# ============================================================================ S17  And a complete training manual.
S17 = R["S17"]
E_MAN = EV["stamp_manual"]                         # 720
BOOK_S = 0.55
BOOK_X, BOOK_Y, BOOK_Z = PX + 330.0, PY + 74.0, -12.0   # beside the box, a little nearer (in front of the mug)
BOOK_H = 410.0 * BOOK_S
OPEN17 = 730                                       # the closed cover and title hold 720..729; cover flip + riffle 730..734


def book_drop(i: int) -> tuple[float, float]:
    """(dy, squash) of the booklet slapping down on E_MAN."""
    seq = {E_MAN - 3: (-300.0, 1.0), E_MAN - 2: (-170.0, 1.04), E_MAN - 1: (-60.0, 1.03), E_MAN: (0.0, 0.9),
           E_MAN + 1: (0.0, 0.97)}
    if i < E_MAN - 3:
        return None, 1.0
    return seq.get(i, (0.0, 1.0))


def scene_s17(i: int, cam: Camera):
    pl = sets_a.desk(T(i), cam)
    pl += props.box_open(PX, PY, ZP, RS, flaps=1.0, settle=1.0)
    dy, sq = book_drop(i)
    if dy is not None:
        op = min(1.0, max(0.0, (i - OPEN17 + 1) / 5.0))
        bk = props.booklet(BOOK_X, BOOK_Y + dy, BOOK_Z, BOOK_S, open=op, title=True, detail=2)
        for p in bk:
            p.scale_y *= sq
            p.scale_x *= 1.0 + (1.0 - sq) * 0.6
            p.y = BOOK_Y + dy + (p.y - BOOK_Y - dy) * sq
        # a soft contact shadow under the booklet (on the desk)
        if dy == 0.0:
            pl.append(Placed(FX.puff(), BOOK_X + 8, BOOK_Y + 2, BOOK_Z + 0.5, scale_x=2.6, scale_y=0.28,
                             opacity=0.55, blend="multiply", tag="fx:book_shadow"))
        pl += bk
    pl += puffs(i, E_MAN, BOOK_X, BOOK_Y - 4, BOOK_Z - 0.5, 190.0, n=7, seed=17)
    return pl, DESK_BG


r17 = rig(Camera(x=PX + 130.0, y=PY - 110.0, zoom=2.25, focus_z=0.0, aperture=1.8), seed=171)
r17.push_in(S17[0], S17[1] - 1, by=1.55, x=BOOK_X - 10.0, y=BOOK_Y - BOOK_H * 0.62)
BUMP17 = {E_MAN: (0.0, 7.0), E_MAN + 1: (0.0, -3.0)}


def cam_s17(i: int) -> Camera:
    cam = r17.at(i)
    return bump(cam, i, {E_MAN: 1.012}, BUMP17)


# ============================================================================ S18  Sit. It sits. Stay. It stays.  (locked off)
S18 = R["S18"]
F_SIT, F_STAY = S18[0], wf("stay", S18[0])         # 735, 773
E_TS, E_TY = EV["tick_sits"], EV["tick_stays"]     # 757, 796
CARD_S = RH / 240.0                                # the card (stand included) as tall as the rock
CARD_X, CARD_Y = PX + 165.0, PY - 6.0              # to the rock's right, a clear gap between them
TICK_S = 0.88                                      # 1.6x the old 0.55
TICK_X, TICK_Y = CARD_X + 134.0 * CARD_S - 8.0, CARD_Y - 226.0 * CARD_S - 12.0   # on the card face's top-right corner
DROP18 = F_STAY - 6                                # the SIT card falls back flat before STAY pops


def scene_s18(i: int, cam: Camera):
    pl = sets_a.desk(T(i), cam) + rock()
    if i < DROP18 + 4:
        cd = props.command_card("SIT", x=CARD_X, y=CARD_Y, z=ZP - 2, scale=CARD_S, t=(i - F_SIT) / fps)
        k = i - DROP18
        if k >= 0:                                 # falls back onto the desk: the card foreshortens to nothing
            for p in cd:
                p.scale_y *= (0.78, 0.48, 0.2, 0.06)[k]
        pl += cd
        if i >= E_TS and k < 1:
            pl += props.tick(min(1.0, (i - E_TS + 1) / 3.0), x=TICK_X, y=TICK_Y, z=ZP - 3, scale=TICK_S)
    if i >= F_STAY:
        pl += props.command_card("STAY", x=CARD_X, y=CARD_Y, z=ZP - 2, scale=CARD_S, t=(i - F_STAY) / fps)
        if i >= E_TY:
            pl += props.tick(min(1.0, (i - E_TY + 1) / 3.0), x=TICK_X, y=TICK_Y, z=ZP - 3, scale=TICK_S)
    return pl, DESK_BG


CAM18 = Camera(x=PX + 80.0, y=PY - 66.0, zoom=2.3, focus_z=0.0, aperture=1.4)
PUNCH18 = {E_TS: 1.03, E_TS + 1: 1.03, E_TS + 2: 1.012, E_TY: 1.03, E_TY + 1: 1.03, E_TY + 2: 1.012}


def cam_s18(i: int) -> Camera:
    return bump(CAM18, i, PUNCH18)


# ============================================================================ S19  Play dead. Your rock is a natural.
S19 = R["S19"]
F_DEAD = wf("dead", S19[0])                        # 822
E_BELL = EV["bell_natural"]                        # 852
RACK1 = (843, 849)                                 # focus to Gary
BLINK19 = 850                                      # 850, 851 blink; "idea" from 852
RACK2 = (857, 864)                                 # back to the rock and the star
GARY_Z = 250.0
FLOWER = (PX + 18.0, PY - RH + 4.0)
STAR = (PX + 114.0, PY - 16.0)

r19 = rig(Camera(x=PX + 10.0, y=PY - 128.0, zoom=3.0, focus_z=0.0, aperture=1.9), seed=191)
r19.push_in(S19[0], S19[1], by=1.18)
r19.focus_pull(*RACK1, to_z=GARY_Z)
r19.focus_pull(*RACK2, to_z=0.0)
_C19 = r19.base((S19[0] + S19[1]) / 2)
GARY19_S = 0.205
GARY19_LIFT = 120.0                                  # px his chin sits above the desk's back edge
# his chin just under the desk's back edge: only the face shows over the desk, the wall behind
_gx, _gy = screen_to_world(400.0, 0.0, GARY_Z, _C19)
_m19 = lens.layer_scale(GARY_Z, _C19.zoom)
_edge = HEIGHT / 2 + _C19.zoom * (-58.0 - _C19.y)          # the desk's back edge on screen (world y -58 at z 0)
GARY19 = (_gx, (_edge - GARY19_LIFT - HEIGHT / 2 + lens.pan_factor(GARY_Z, _C19.zoom) * _C19.y) / _m19 - 407.0 * GARY19_S)


def gary19(i: int) -> list[Placed]:
    if i < BLINK19:
        st = "tired"
    elif i < BLINK19 + 2:
        st = "blink"
    else:
        st = "idea"
    return gary.bust(st, x=GARY19[0], y=GARY19[1], z=GARY_Z, scale=GARY19_S, t=T(i))


def scene_s19(i: int, cam: Camera):
    pl = sets_a.desk(T(i), cam) + gary19(i) + rock()
    if i >= F_DEAD:
        dy = {F_DEAD: -20.0, F_DEAD + 1: -6.0, F_DEAD + 2: 1.5}.get(i, 0.0)
        pl += props.flower(FLOWER[0], FLOWER[1] + dy, ZP - 1, 0.55, rot=-6.0)
    if i >= E_BELL:
        pl += props.gold_star(min(1.0, (i - E_BELL + 1) / 14.0), x=STAR[0], y=STAR[1], z=ZP - 1, scale=0.6,
                              tilt=0.8)
    return pl, DESK_BG


# ============================================================================ S20  Roll over? It may need a little help.
S20 = R["S20"]
E_ROLL, E_STOP = EV["roll"], EV["roll_stop"]       # 868, 884
RAMP_DEG = 14.0
SLOPE = -0.1785                                    # the roll line runs parallel to the desk's front edge
ROLL_DEG = 360.0                                   # one full turn: it stops upright in the lamp pool
TOTAL = props.rock_roll_travel(ROLL_DEG) * RS      # true travel along the ground, world units
L_RAMP = TOTAL / 3.0                               # the accelerating part is down the ramp
BDESK = (-190.0, 214.0)                            # where it lands on the desk (in front of the typewriter)
_p = (1.0 / math.hypot(1.0, SLOPE), SLOPE / math.hypot(1.0, SLOPE))


def desk_y(x: float) -> float:
    return BDESK[1] + SLOPE * (x - BDESK[0])

DROP = 16.0                                        # the ramp's surface is this far above the desk at its foot
_u = (math.cos(math.radians(RAMP_DEG)), math.sin(math.radians(RAMP_DEG)))
_v = (-_u[1], _u[0])
B_RAMP = (BDESK[0], BDESK[1] - DROP)
A_RAMP = (B_RAMP[0] - L_RAMP * _u[0], B_RAMP[1] - L_RAMP * _u[1])
RAMP_BS = 0.86                                     # the booklet, as long as the ramp plus the rock's seat
RAMP_LEN = 340.0 * RAMP_BS
RAMP_FLAT = 0.24                                   # lying down: the cover seen at a grazing angle
RAMP_H = 410.0 * RAMP_BS * RAMP_FLAT
# booklet pivot (base centre): its top surface line passes through the roll line, its right end at B_RAMP
_c = (B_RAMP[0] - (RAMP_LEN / 2 - 10.0) * _u[0], B_RAMP[1] - (RAMP_LEN / 2 - 10.0) * _u[1])
BOOK20 = (_c[0] - _v[0] * (-RAMP_H * 0.55), _c[1] - _v[1] * (-RAMP_H * 0.55))
_lb = (BOOK20[0] - RAMP_LEN / 2 * _u[0], BOOK20[1] - RAMP_LEN / 2 * _u[1])    # left bottom corner
WEDGE20 = (_lb[0] + 26.0, desk_y(_lb[0] + 26.0) + 6.0)
WEDGE_S = max(0.6, (WEDGE20[1] - _lb[1]) / 34.0)

_rolls = np.arange(0.0, ROLL_DEG + 0.01, 1.0)
_travel = np.array([props.rock_roll_travel(r) * RS for r in _rolls])


def roll_s(i: float) -> float:
    """Distance rolled (world units) at frame i: accelerating down the ramp, steady across, dead stop."""
    u = min(1.0, max(0.0, (i - E_ROLL) / (E_STOP - E_ROLL)))
    vmax = TOTAL / 0.75
    return vmax * u * u if u <= 0.5 else vmax * (0.25 + (u - 0.5))


def rock20(i: int) -> list[Placed]:
    s = roll_s(i)
    roll = float(np.interp(s, _travel, _rolls))
    if s < L_RAMP:
        x, y, rot = A_RAMP[0] + s * _u[0], A_RAMP[1] + s * _u[1], RAMP_DEG
    else:
        d = s - L_RAMP
        k = min(1.0, d / 34.0)
        x, y = BDESK[0] + d * _p[0], BDESK[1] + d * _p[1] - DROP * (1 - k) ** 2
        rot = RAMP_DEG * (1 - k) ** 2
    return props.rock(x, y, ZP - 2, RS, rot=rot, roll=roll, travel=False)


def scene_s20(i: int, cam: Camera):
    # no mug (or its steam) in the punchline: the rock must stop alone in the lamp pool
    pl = [p for p in sets_a.desk(T(i), cam) if p.tag not in ("set:desk:mug", "fx:desk:steam")]
    pl.append(Placed(FX.wedge(), WEDGE20[0], WEDGE20[1], ZP - 0.5, scale_x=1.1, scale_y=WEDGE_S, tag="prop:wedge"))
    bk = props.booklet(BOOK20[0], BOOK20[1], ZP - 1, RAMP_BS, rot=RAMP_DEG, title=True, detail=1)
    for p in bk:                                   # lay it down: squash along its own vertical
        p.scale_y *= RAMP_FLAT
        dx, dy = p.x - BOOK20[0], p.y - BOOK20[1]
        a = math.radians(RAMP_DEG)
        lx, ly = dx * math.cos(a) + dy * math.sin(a), -dx * math.sin(a) + dy * math.cos(a)
        ly *= RAMP_FLAT
        p.x, p.y = BOOK20[0] + lx * math.cos(a) - ly * math.sin(a), BOOK20[1] + lx * math.sin(a) + ly * math.cos(a)
    pl.append(Placed(FX.puff(), BOOK20[0] + 10, desk_y(BOOK20[0]) + 4, ZP - 0.4, scale_x=4.2, scale_y=0.35, opacity=0.5,
                     blend="multiply", tag="fx:book_shadow"))
    pl += bk + rock20(i)
    return pl, DESK_BG


_stop = (BDESK[0] + (TOTAL - L_RAMP) * _p[0], BDESK[1] + (TOTAL - L_RAMP) * _p[1])
r20 = rig(Camera(x=-250.0, y=BDESK[1] - 150.0, zoom=2.05, focus_z=0.0, aperture=1.6), seed=201)
r20.move(E_ROLL + 2, E_STOP + 5, "inout", x=_stop[0] - 50.0, y=_stop[1] - 140.0)
r20.push_rate(E_STOP + 2, S20[1], per_second=0.10)

# ============================================================================ S21  Then a luxury department store orders hundreds.
S21 = R["S21"]
E_HUND = EV["stamp_hundreds"]                      # 967
CUT21 = E_HUND - 8                                 # 959: hard cut to the order-form insert
IMP21 = (949, 955)                                 # sceptical -> impressed (ends on the last buyer frame)
BUY = STORE["buyer_bust"]
BUYER_S = 0.42
BUYER = (BUY["x"], BUY["y"] - 986.0 * BUYER_S, BUY["z"])     # face centre; the drawing's bottom on the counter line
FORM_S = 1.0
FORM_RY = 0.84                                     # the form lies on the counter, seen at a steep angle


def scene_s21(i: int, cam: Camera):
    if i < CUT21:
        pl = sets_b.store(T(i), cam)
        k = progress(i, *IMP21, "linear")
        pl += cast.buyer("impressed", x=BUYER[0], y=BUYER[1], z=BUYER[2], scale=BUYER_S, t=(i - S21[0]) / fps + 1.2,
                         k=k)
        return pl, STORE_BG
    pl = [Placed(FX.counter_top(), 0.0, 0.0, 300.0, tag="fx:counter_top")]
    stamped = 0.0 if i < E_HUND else (0.5 if i == E_HUND else 1.0)
    form = props.order_form(x=0.0, y=60.0, z=0.0, scale=FORM_S, stamped=stamped)
    for p in form:
        p.y = 60.0 + (p.y - 60.0) * FORM_RY
        p.scale_y *= FORM_RY
    pl += form
    sx, sy = props.STAMP_AT[0] * FORM_S, 60.0 + props.STAMP_AT[1] * FORM_S * FORM_RY
    k = i - E_HUND
    if k < 0:                                      # comes down, accelerating
        u = (i - CUT21) / (E_HUND - CUT21)
        off, press = -760.0 * (1 - ease("in", u)), 0.0
    else:
        off, press = {0: (0.0, 1.0), 1: (-50.0, 0.3), 2: (-190.0, 0.0), 3: (-460.0, 0.0), 4: (-900.0, 0.0)}.get(
            k, (None, 0.0))
    if off is not None:
        pl += props.stamp(x=sx, y=sy + off, z=-60.0, scale=1.05, rot=-11.0, press=press)
    pl += puffs(i, E_HUND, sx, sy + 10, -59.0, 220.0, n=6, life=7, scale=0.45, seed=21)
    return pl, (90, 50, 28)


r21 = rig(Camera(x=BUYER[0] - 40.0, y=BUYER[1] + 190.0, zoom=2.6, focus_z=BUYER[2], aperture=1.7), seed=211)
r21.push_in(S21[0], CUT21, by=1.25, y=BUYER[1] + 150.0)
r21i = rig(Camera(x=10.0, y=40.0, zoom=1.85, focus_z=0.0, aperture=0.6), seed=212)
r21i.push_rate(CUT21, S21[1], per_second=0.14)
J21 = jolt(E_HUND, amp=16.0, n=5, seed=21)


def cam_s21(i: int) -> Camera:
    if i < CUT21:
        cam = r21.at(i)
        x0, y0, x1, y1 = cast.buyer_bounds(x=BUYER[0], y=BUYER[1], scale=BUYER_S, extended=False)
        x, y, zm = clamp_camera(cam.x, cam.y, cam.zoom, 0.0, (x0, y0 - 4000.0, x1, y1 + 4000.0), BUYER[2], 8.0)
        return replace(cam, x=x)
    return bump(r21i.at(i), i, {E_HUND: 1.07}, J21)


# ============================================================================ S22  Then the newspapers call.
S22 = R["S22"]
E_SLAM, E_PHONE = EV["newspaper_slam"], EV["phone"]   # 989, 1002
NEWS_S = 1.1


def scene_s22(i: int, cam: Camera):
    pl = [Placed(FX.card("news", "#1a1d36", "#5b5474", gr=0.42, gy=0.45), 0.0, 0.0, 400.0, tag="fx:card")]
    spin = min(1.0, (i - S22[0] + 1) / (E_SLAM - S22[0] + 1))
    pl += props.newspaper(x=0.0, y=-30.0, z=0.0, scale=NEWS_S, spin=spin, rot=-3.0 if spin >= 1 else 0.0)
    k = i - E_PHONE
    if 0 <= k < 12 and (k // 2) % 3 != 2:          # rings in bursts at the top-right corner
        s = 1.0 + 0.1 * (k % 2)
        pl.append(Placed(FX.ring_arcs(), WIDTH - 46.0, 70.0, 0.0, scale_x=s, scale_y=s, fixed=True, tag="fx:ring"))
    return pl, (26, 29, 54)


r22 = rig(Camera(x=0.0, y=-30.0, zoom=1.0, focus_z=0.0, aperture=0.0), seed=221)
r22.push_in(E_SLAM, S22[1], by=1.16)
J22 = jolt(E_SLAM, amp=18.0, n=5, seed=22)
RING22 = {E_PHONE + k: ((2.0 if k % 2 == 0 else -2.0), (1.0 if k % 4 < 2 else -1.0)) for k in range(8)}


def cam_s22(i: int) -> Camera:
    cam = bump(r22.at(i), i, {E_SLAM: 1.03}, J22)
    return bump(cam, i, None, RING22)


# ============================================================================ S23  Then television.
S23 = R["S23"]
TVB = sets_b.ANCHORS["tv"]["bust"]
TV_C = (0.0, TVB["head_y"] + 30.0)                 # the screen centre: Gary's head and shoulders in it
TV_Z = -6.0
GARY23_S = 330.0 / 900.0


def scene_s23(i: int, cam: Camera):
    t = T(i)
    pl = sets_b.tv_studio(t, cam)
    k = i - EV["applause"]
    bob = 4.0 * math.exp(-k / 6.0) * math.sin(k * 0.9) if k >= 0 else 0.0
    pl += gary.bust("grin", x=TVB["x"], y=TVB["head_y"] + bob, z=TVB["z"], scale=GARY23_S, t=t)
    pl.append(Placed(FX.tv_wall(), TV_C[0], TV_C[1], TV_Z, tag="fx:tv_wall"))
    pl += props.tv_frame(TV_C[0], TV_C[1], TV_Z, 1.0, glare=1.0)
    return pl, sets_b.STAGE_BG["tv"]


r23 = rig(Camera(x=TV_C[0], y=TV_C[1], zoom=1.9, focus_z=0.0, aperture=0.9), seed=231)
r23.move(S23[0], S23[1], "out", zoom=1.0, x=TV_C[0] + 70.0, y=TV_C[1] + 80.0)

# ============================================================================ S24  One cent of rock. Four dollars at the till.
S24 = R["S24"]
F_FOUR = wf("four", S24[0])                        # 1064: the whip to the till
E_REG = EV["register_2"]                           # 1084
TAG = (PX + 74.0, PY - 30.0)
REG = STORE["register"]
WHIP24 = BlurWhip(frames=5, direction="right", location=True)

r24a = rig(Camera(x=PX + 50.0, y=RCY - 6.0, zoom=2.7, focus_z=0.0, aperture=1.9), seed=241)
r24a.push_in(S24[0], F_FOUR, by=1.3, x=PX + 62.0)
TILL = (REG["x"], REG["y"] + 40.0)
r24b = rig(Camera(x=TILL[0], y=TILL[1], zoom=2.85, focus_z=REG["z"], aperture=1.5), seed=242)
r24b.push_in(F_FOUR, S24[1], by=1.12)
J24 = jolt(E_REG, amp=9.0, n=4, seed=24)
SIGN24 = (REG["x"] - 8.0, TILL[1] - 330.0)          # the nail is above the frame: strings run up out of shot


def scene_s24(i: int, cam: Camera):
    t = T(i)
    if i < F_FOUR:
        pl = sets_a.desk(t, cam) + rock()
        pl += props.price_tag("1¢", x=TAG[0], y=TAG[1], z=ZP - 1.5, scale=0.62, rot=8.0, t=t)
        return pl, DESK_BG
    k = i - E_REG
    keys = {-1: 0.6, 0: 1.0, 1: 1.0, 2: 0.75, 3: 0.45, 4: 0.2}.get(k, 0.0)
    drawer = 0.0 if k < 0 else (0.7 if k == 0 else 1.0)
    pl = sets_b.store(t, cam, drawer=drawer, keys=keys)
    pl += props.price_sign("$3.95", x=SIGN24[0], y=SIGN24[1], z=REG["z"] - 1.0, scale=0.5, t=t)
    return pl, STORE_BG


def cam_s24(i: int) -> Camera:
    if i < F_FOUR:
        return desk_clamp(WHIP24.apply(i, r24a.at(i), F_FOUR))
    cam = WHIP24.apply(i, r24b.at(i), F_FOUR)
    return store_clamp(bump(cam, i, {E_REG: 1.02}, J24))


# ============================================================================ S25  By the new year, more than a million are sold.
S25 = R["S25"]
E_RUN, E_MIL = EV["counter_runup"], EV["stamp_million"]   # 1095, 1129
SLOTS = sets_b.shelf_box_slots()
FLY = 7                                            # frames a box is seen flying


def launch(slot: dict) -> int:
    return E_RUN + 1 + slot["col"] * 5 + slot["row"]


def counter_value(i: float) -> float:
    u = min(1.0, max(0.0, (i - E_RUN) / (E_MIL - E_RUN)))
    k = 4.2
    return 1e6 * (math.exp(k * u) - 1) / (math.exp(k) - 1)


def flying_box(slot: dict, k: int) -> list[Placed]:
    u = (k + 1) / FLY
    s0 = slot["w"] / 830.0
    x = slot["x"] + 6.0 + 520.0 * u ** 1.5
    y = slot["bottom_y"] - 60.0 * math.sin(math.pi * u * 0.8) + 260.0 * u * u
    z = slot["z"] - 420.0 * u
    pl = props.box_closed(x, y, z, s0 * (1.0 + 2.4 * u * u), rot=22.0 * u, shadow=False)
    return pl


def scene_s25(i: int, cam: Camera):
    t = T(i)
    hidden = {s["index"] for s in SLOTS if i >= launch(s)}
    pl = sets_b.store(t, cam, shelf_boxes=hidden)
    for s in SLOTS:
        k = i - launch(s)
        if 0 <= k < FLY and not s["behind_register"]:
            pl += flying_box(s, k)
    v = counter_value(i)
    rate = (counter_value(i + 0.5) - counter_value(i - 0.5)) * fps if i < E_MIL else 0.0
    pk = {E_MIL: 1.12, E_MIL + 1: 1.04}.get(i, 1.0)
    jy = {E_MIL: 10.0, E_MIL + 1: -4.0}.get(i, 0.0)
    for p in props.counter(v, 7, x=0.0, y=0.0, scale=1.25 * pk, rate=rate):
        pl.append(replace(p, x=WIDTH / 2 + p.x, y=1400.0 + jy + p.y, fixed=True))
    return pl, STORE_BG


r25 = rig(Camera(x=-50.0, y=60.0, zoom=1.27, focus_z=sets_b.FOCUS["store"]["boxes"], aperture=0.9), seed=251)
r25.move(S25[0], S25[1], "linear", x=130.0)
r25.push_rate(S25[0], S25[1], per_second=0.10)
J25 = jolt(E_MIL, amp=14.0, n=5, seed=25)


def cam_s25(i: int) -> Camera:
    return bump(r25.at(i), i, {E_MIL: 1.06}, J25)


# ============================================================================ S26  Gary is a millionaire.
S26 = R["S26"]
F_MILL = wf("millionaire", S26[0])                 # 1162
BLINK26 = F_MILL - 2                               # 1160, 1161
GARY26_S = 1.1


def gary26_expr(i: int) -> str:
    if i >= F_MILL:
        return "grin"
    if i >= BLINK26:
        return "blink"
    return "tired"


def _notes26(i: int) -> list[Placed]:
    return props.banknotes((i - S26[0]) / fps + 1.6, seed=5, n=26, x=0.0, y=60.0, width=1500.0, height=2600.0,
                           depths=(-230.0, -110.0, 0.0, 220.0, 480.0), speed=0.9)


def _unused_front26() -> set[int]:
    """Notes allowed in front of Gary: those that stay in the outer thirds (clear of eyes, nose and mouth) for the
    whole shot; every other one flies behind him."""
    keep = None
    for i in range(S26[0], S26[1]):
        ok = {k for k, p in enumerate(_notes26(i))
              if p.z <= 0 and abs(lens.layer_scale(p.z, 1.25) * p.x) > 390.0}
        keep = ok if keep is None else keep & ok
    return keep or set()




def scene_s26(i: int, cam: Camera):
    t = T(i)
    pl = [Placed(FX.card("gold", "#d98a24", "#ffe9a8", gr=0.5, gy=0.33, vignette=0.45), 0.0, 0.0, 900.0,
                 tag="fx:card")]
    tt = (i - S26[0]) / fps + 1.6
    tt = (i - S26[0]) / fps + 1.6
    pl += [p for p in _notes26(i) if p.z > 0]                 # behind him: anywhere
    front = []                                                # in front: two narrow strips at the frame's outer edges
    for sx, sd in ((-1, 7), (1, 8)):
        front += props.banknotes(tt, seed=sd, n=4, x=sx * 430.0, y=60.0, width=150.0, height=2600.0,
                                 depths=(-110.0, 0.0), speed=0.9)
    st = 1.0 + (0.035 if i == F_MILL else (0.015 if i == F_MILL + 1 else 0.0))
    pl += gary.bust(gary26_expr(i), x=0.0, y=0.0, z=0.0, scale=GARY26_S, t=t, stretch=st)
    pl += front
    return pl, (217, 138, 36)


r26 = rig(Camera(x=0.0, y=46.0, zoom=1.07, focus_z=0.0, aperture=1.6), seed=261)
r26.push_in(S26[0], S26[1], by=1.12)
r26.punch_in(F_MILL, by=1.08, frames=2)
_BB26 = gary.bust_bounds(x=0.0, y=0.0, scale=GARY26_S)


def bust_clamp26(cam: Camera) -> Camera:
    x, y, z = clamp_camera(cam.x, cam.y, cam.zoom, cam.roll, (_BB26[0], _BB26[1] - 4000.0, _BB26[2], _BB26[3]),
                           0.0, 8.0)
    return replace(cam, x=x, y=y, zoom=z)


# ============================================================================ S27  And he never really sold a rock.  (as S13)
S27 = R["S27"]


def cam_s27(i: int) -> Camera:
    """S13's camera, run over S27's frames: same aim, zoom 4.0 -> 4.35 log-linear, focus on the rock, aperture 2.5."""
    from toon.films.pet_rock import shots_a
    return shots_a.s13_camera(i, S27[0], S27[1])


def clamp27(cam: Camera) -> Camera:
    from toon.films.pet_rock import shots_a
    return shots_a.desk_clamp(cam)


def scene_s27(i: int, cam: Camera):
    from toon.films.pet_rock import shots_a
    return sets_a.desk(T(i), cam, typing=0.0, paper=0.85) + shots_a.desk_rock(), DESK_BG


# ============================================================================ S28  He sold the box. The joke. The story.
S28 = R["S28"]
B28 = BEATS["S28"]                                 # 1229, 1254, 1268
CARDS28 = (("box", "#2b7486", "#6cc0c4"), ("book", "#5a8a36", "#b7d27a"), ("news", "#b13f2c", "#f08a5e"))


def beat28(i: int) -> int:
    return 2 if i >= B28[2] else (1 if i >= B28[1] else 0)


def scene_s28(i: int, cam: Camera):
    b = beat28(i)
    nm, base, gl = CARDS28[b]
    pl = [Placed(FX.card(nm, base, gl, gr=0.45, gy=0.42), 0.0, 0.0, 500.0, tag="fx:card")]
    if b == 0:
        pl += props.box_closed(0.0, 330.0, 0.0, 0.88, detail=2)
    elif b == 1:
        pl += props.booklet(0.0, 300.0, 0.0, 1.5, title=True, detail=2)
    else:
        pl += props.newspaper(x=0.0, y=-40.0, z=0.0, scale=1.0, rot=2.5)
    return pl, (40, 40, 40)


def cam_s28(i: int) -> Camera:
    b = beat28(i)
    f0 = B28[b]
    k = i - f0
    z0 = (1.0, 1.0, 1.0)[b]
    punch = {0: 1.0, 1: 1.07}.get(k, 1.11)          # 2-frame punch-in at the cut, then held
    zoom = z0 * punch * math.exp(0.12 * max(0, k - 1) / fps)
    drift = 6.0 * math.sin(i / 17.0)
    return Camera(x=drift, y=(0.0, 0.0, -40.0)[b], zoom=zoom, focus_z=0.0, aperture=0.0)


# ============================================================================ S29  People don't buy the product.
S29 = R["S29"]
F_BUY = wf("buy", S29[0])                          # 1304
CB = sets_b.ANCHORS["xmas"]["child_bust"]
CHILD_S = 0.5
CHILD = (CB["x"], CB["y"] - 986.0 * CHILD_S, CB["z"])
r29 = rig(Camera(x=CHILD[0] + 48.0, y=CHILD[1] + 52.0, zoom=2.2, focus_z=CHILD[2], aperture=2.5), seed=291)
r29.push_in(S29[0], S29[1], by=1.14)
_K29 = r29.base((S29[0] + S29[1]) / 2)


def squeeze29(i: int) -> float:
    k = i - F_BUY
    a = {0: 0.55, 1: 0.9}.get(k, 1.0 if 1 < k < 12 else 0.0) if k >= 0 else 0.0
    if 12 <= k < 16:
        a = 1.0 - (k - 11) / 4.0
    k2 = i - (F_BUY + 22)
    if k2 >= 0:
        a = max(a, {0: 0.35, 1: 0.55}.get(k2, 0.6 if k2 < 10 else max(0.0, 0.6 - (k2 - 9) * 0.15)))
    return a


def scene_s29(i: int, cam: Camera):
    t = T(i)
    pl = sets_b.xmas(t, cam, fg=True, fg_zoom=_K29.zoom, fg_at=(_K29.x, _K29.y))
    pl += cast.child(x=CHILD[0], y=CHILD[1], z=CHILD[2], scale=CHILD_S, t=(i - S29[0]) / fps, squeeze=squeeze29(i))
    return pl, sets_b.STAGE_BG["xmas"]


_CBB = cast.child_bounds(x=CHILD[0], y=CHILD[1], scale=CHILD_S)


def clamp29(cam: Camera) -> Camera:
    cam = xmas_clamp(cam)
    x, y, z = clamp_camera(cam.x, cam.y, cam.zoom, cam.roll, (_CBB[0], _CBB[1] - 4000.0, _CBB[2], _CBB[3]),
                           CHILD[2], 4.0)
    return replace(cam, x=x, y=y, zoom=z)


# ============================================================================ S30  They buy how it makes them feel.  + end card
S30 = R["S30"]
GW = DESK["gary_window"]
SILL = DESK["window_sill"]
LOOK30 = (1349, 1355)
GX30 = 0.0                                       # a step left of the anchor: the lamp shade (z 45) would cover his face
END30 = CAPTIONS_END                               # the end card starts when the narration stops
SILL_ROCK_S = 64.0 / props.ROCK_W                 # enlarged: about a third of his head's width, reads against the sky


def scene_s30(i: int, cam: Camera):
    t = T(i)
    # the lamp (off at sunset) and the mug are taken out of this shot: the lamp (z 45) stood between Gary and the
    # sill rock, the mug sat under the caption
    pl = [p for p in sets_a.desk(t, cam, mode="sunset", chair=False) if not p.tag.startswith("set:desk:lamp") and p.tag not in ("set:desk:mug", "fx:desk:steam")]
    k = progress(i, *LOOK30, "linear")
    pl += gary.figure("look_down", x=GW["x"] + GX30, y=GW["y"], z=GW["z"], height=GW["height_units"], t=t, k=k)
    pl += props.rock(SILL["x"], SILL["y"], SILL["z"] - 1.0, SILL_ROCK_S)
    if i >= END30:
        for p in props.end_card(t=(i - END30) / fps):
            p.coc_override = 0.0
            pl.append(p)
    return pl, DESK_BG


CAM30_X0, CAM30_Y0 = 195.0, -235.0                 # Gary waist-up and the sill rock together
CAM30_X1, CAM30_Y1 = 150.0, -150.0
# the lamp (z 45) stands between Gary (z 300) and the sill: keep the camera left of x ~ 100 so the parallax keeps
# the shade clear of his face, the rock right of it
r30 = rig(Camera(x=CAM30_X0, y=CAM30_Y0, zoom=2.2, focus_z=GW["z"], aperture=1.0), seed=301)
r30.push_in(S30[0], END30, zoom=1.3, x=CAM30_X1, y=CAM30_Y1)


# ============================================================================ the shot list

SHOTS: list[ShotDef] = [
    ShotDef("S16", scene_s16, r16, DESK_BG, clamp=desk_clamp, name="S16 into the shavings"),
    ShotDef("S17", scene_s17, cam_s17, DESK_BG, clamp=desk_clamp, name="S17 the manual"),
    ShotDef("S18", scene_s18, cam_s18, DESK_BG, clamp=desk_clamp, name="S18 sit, stay (locked off)"),
    ShotDef("S19", scene_s19, r19, DESK_BG, clamp=desk_clamp, name="S19 play dead, gold star"),
    ShotDef("S20", scene_s20, r20, DESK_BG, clamp=desk_clamp, name="S20 roll over"),
    ShotDef("S21", scene_s21, cam_s21, STORE_BG, enter=blur_whip("right", frames=5, location=True),
            clamp=store_clamp, name="S21 the buyer, ORDERED"),
    ShotDef("S22", scene_s22, cam_s22, (26, 29, 54), caption_y=0.86, name="S22 PET ROCK MANIA"),
    ShotDef("S23", scene_s23, r23, sets_b.STAGE_BG["tv"], name="S23 on television"),
    ShotDef("S24", scene_s24, cam_s24, DESK_BG, name="S24 one cent, four dollars"),
    ShotDef("S25", scene_s25, cam_s25, STORE_BG, clamp=store_clamp, caption_y=0.845, name="S25 a million sold"),
    ShotDef("S26", scene_s26, r26, (217, 138, 36), clamp=bust_clamp26, caption_y=0.88, name="S26 millionaire"),
    ShotDef("S27", scene_s27, cam_s27, DESK_BG, clamp=clamp27, name="S27 the rock alone"),
    ShotDef("S28", scene_s28, cam_s28, (40, 40, 40), name="S28 box, joke, story"),
    ShotDef("S29", scene_s29, r29, sets_b.STAGE_BG["xmas"], enter=blur_whip("left", frames=5, location=True),
            clamp=clamp29, name="S29 the child's hug"),
    ShotDef("S30", scene_s30, r30, DESK_BG, clamp=desk_clamp, name="S30 sunset, end card"),
]


def prewarm():
    FX.prewarm()
    FX.card("news", "#1a1d36", "#5b5474", gr=0.42, gy=0.45)
    FX.card("gold", "#d98a24", "#ffe9a8", gr=0.5, gy=0.33, vignette=0.45)
    for nm, base, gl in CARDS28:
        FX.card(nm, base, gl, gr=0.45, gy=0.42)
