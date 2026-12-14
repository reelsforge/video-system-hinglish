"""Pet Rock, first half: shots S1-S15 (frames 0-665), staged from the asset modules' public API.

    SHOTS: list[ShotDef]   in story order (common.R gives every frame range)
    prewarm()              builds the few sprites drawn here (streaks, speed lines, hole patches)

Test film: toon.films.pet_rock.film_a.  Units, depth and camera conventions: toon.core / toon.stage.lens.

Shared framing numbers the second half repeats (S27 = S13):
    S13_ROCK  world point the S13 camera is aimed at (sets_a.aim at depth ROCK_Z), zoom 4.0 -> 4.35 at a constant
              log rate over the shot, focus_z = ROCK_Z, aperture 2.5, no idle drift.
"""
from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache

import numpy as np

from toon.core import HEIGHT, WIDTH, Camera, Placed, Sprite
from toon.stage import CameraRig, blur_whip, zoom_whip
from toon.stage.camera import clamp_camera
from toon.stage.compose import world_to_screen
from toon.stage import lens
from toon.films.pet_rock import cast as C
from toon.films.pet_rock import gary as G
from toon.films.pet_rock import props as P
from toon.films.pet_rock import sets_a as SA
from toon.films.pet_rock import sets_b as SB
from toon.films.pet_rock.common import BEATS, EV, R, W, ShotDef, fps, wf

FPS = float(fps) if fps else 24.0


# ============================================================================ helpers

def c01(u: float) -> float:
    return min(1.0, max(0.0, u))


def smooth(u: float) -> float:
    u = c01(u)
    return u * u * (3 - 2 * u)


def lerp(a, b, u):
    return a + (b - a) * u


def loglerp(a, b, u):
    return math.exp(lerp(math.log(a), math.log(b), u))


def proj(cam: Camera, x: float, y: float, z: float) -> tuple[float, float]:
    M = world_to_screen(cam, z)
    v = M @ np.array([x, y, 1.0])
    return float(v[0]), float(v[1])


def unproj(cam: Camera, sx: float, sy: float, z: float) -> tuple[float, float]:
    """World point at depth z that lands on screen pixel (sx, sy) (no roll)."""
    m, pan = lens.layer_scale(z, cam.zoom), lens.pan_factor(z, cam.zoom)
    ox = cam.shake[0] + cam.pan_offset[0]
    oy = cam.shake[1] + cam.pan_offset[1]
    return (sx - ox - WIDTH / 2 + pan * cam.x) / m, (sy - oy - HEIGHT / 2 + pan * cam.y) / m


def sbox(cam: Camera, pts, z: float, pad: float = 0.0):
    q = [proj(cam, x, y, z) for x, y in pts]
    xs, ys = [a for a, _ in q], [b for _, b in q]
    return (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)


def tagged(pl, *keys):
    return [p for p in pl if any(k in p.tag for k in keys)]


def untagged(pl, *keys):
    return [p for p in pl if not any(k in p.tag for k in keys)]


def pulse(i, at, up=2, hold=6, down=8):
    k = i - at
    if k < 0 or k > up + hold + down:
        return 0.0
    if k < up:
        return (k + 1) / up
    if k < up + hold:
        return 1.0
    return 1.0 - (k - up - hold) / down


class Cam:
    """A camera callable with .at(i) (what ShotDef wants) plus the shot's clamp, for keep-clear boxes."""

    def __init__(self, fn, clamp=None):
        self.fn, self.clamp = fn, clamp

    def at(self, i):
        return self.fn(i)

    def final(self, i):
        c = self.fn(i)
        return self.clamp(c) if self.clamp else c


def rig_cam(rig: CameraRig, clamp=None) -> Cam:
    return Cam(rig.at, clamp)


BOX_W_NAT = 810.0       # box_closed's drawn width at scale 1 (measured: x -405..405)
ROCK_W_NAT = P.ROCK_W   # 420


# ============================================================================ procedural sprites

@lru_cache(maxsize=None)
def streak_sprite(seed: int) -> Sprite:
    """Full-frame horizontal rewind streaks (screen-fixed): long thin cream lines with soft ends."""
    rng = np.random.default_rng(300 + seed)
    h, w = HEIGHT // 2, WIDTH // 2
    a = np.zeros((h, w), np.float32)
    for _ in range(46):
        y = int(rng.uniform(0, h))
        L = int(rng.uniform(0.25, 0.9) * w)
        x0 = int(rng.uniform(-0.2, 1.0) * w)
        th = int(rng.integers(1, 3))
        xs = np.arange(max(0, x0), min(w, x0 + L))
        if len(xs) == 0:
            continue
        u = (xs - x0) / max(1, L)
        prof = np.sin(np.pi * u) ** 0.6 * rng.uniform(0.35, 0.85)
        a[y:y + th, xs] = np.maximum(a[y:y + th, xs], prof[None, :])
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = 255, 240, 205
    rgba[..., 3] = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    return Sprite(f"sa_streaks_{seed}", rgba, (w / 2, h / 2), 0.5)


@lru_cache(maxsize=None)
def speedline_sprite() -> Sprite:
    """One speed line: a tapered pale dash, pivot at its right end."""
    w, h = 840, 20                           # 420 x 10 units: 8-10 px thick on screen
    xs = np.linspace(0, 1, w)
    ys = np.linspace(-1, 1, h)
    th = 0.55 + 0.45 * xs                    # thickens toward the right (the dog)
    edge = np.clip((th[None, :] - np.abs(ys[:, None])) * 6.0, 0, 1)
    a = edge * np.clip(xs[None, :] * 3.0, 0, 1)
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = 255, 246, 220
    rgba[..., 3] = (a * 250).astype(np.uint8)
    return Sprite("sa_speedline", rgba, (w, h / 2), 2.0)


@lru_cache(maxsize=None)
def hole_patch_sprite(k: int) -> Sprite:
    """A soft disc in the closed box's own cardboard colour, sampled around hole k (hides it until its pop)."""
    sp = P.box_closed_sprite(2.0)
    hx, hy, r = P.box_holes()[k]
    ppu = sp.px_per_unit
    cx, cy = sp.pivot[0] + hx * ppu, sp.pivot[1] + hy * ppu
    A = sp.rgba
    yy, xx = np.mgrid[0:A.shape[0], 0:A.shape[1]]
    d = np.hypot(xx - cx, yy - cy) / ppu
    ring = (d > r * 1.9) & (d < r * 2.6) & (A[..., 3] > 250)
    px = A[ring][:, :3].astype(np.float32)
    lum = px.mean(1)
    px = px[lum >= np.percentile(lum, 35)]          # cardboard, not ink
    col = np.median(px, 0)
    n = 96
    g = np.linspace(-1, 1, n)
    dd = np.hypot(g[None, :], g[:, None])
    a = np.clip((1.0 - dd) / 0.12, 0, 1)
    rgba = np.zeros((n, n, 4), np.uint8)
    rgba[..., :3] = col.astype(np.uint8)
    rgba[..., 3] = (a * 255).astype(np.uint8)
    rad = r * 1.8                                   # covers the hole and its ink ring
    return Sprite(f"sa_hole_patch_{k}", rgba, (n / 2, n / 2), n / (2 * rad))


# ============================================================================ S1 / S2: Christmas morning, the gift

XS = SB.ANCHORS["xmas"]["box_spot"]
BOX_S_X = XS["box_w_units"] / BOX_W_NAT          # 300-unit box
BOX_CY_X = XS["y"] - 0.5 * 720 * BOX_S_X         # box centre (world y)
S1, S2 = R["S1"], R["S2"]
F_1975 = wf("1975")
F_ROCK2 = wf("rock", S2[0])


def xmas_clamp(cam):
    return SB.clamp("xmas", cam, 8.0)


S1_KEY = Camera(x=XS["x"], y=BOX_CY_X - 40.0, zoom=2.45)
r1 = CameraRig(Camera(x=XS["x"] - 30.0, y=BOX_CY_X - 30.0, zoom=2.1, focus_z=0.0, aperture=1.4), seed=101)
r1.push_in(S1[0], S1[1], zoom=3.0, x=XS["x"], y=BOX_CY_X - 45.0)   # 1.5x, constant log rate


def scene_s1(i, cam):
    t = i / FPS
    pl = SB.xmas(t, cam, fg_zoom=S1_KEY.zoom, fg_at=(S1_KEY.x, S1_KEY.y))
    pl += P.box_closed(XS["x"], XS["y"], 0.0, BOX_S_X)
    k = c01((i - EV["paper_rip"]) / 26.0)
    pl += P.wrapping_paper(k, XS["x"], XS["y"], z=-0.5, scale=BOX_S_X, seed=0)
    pl += P.year_card("1975", WIDTH / 2, 330.0, t=(i - F_1975) / FPS)
    return pl, SB.STAGE_BG["xmas"]


# S2: the open box, closer; the rock seat comes from box_open itself
def _rock_seat():
    pl = P.box_open(XS["x"], XS["y"], 0.0, BOX_S_X, flaps=1.0)
    r = next(p for p in pl if p.tag == "prop:rock")
    return r.x, r.y


ROCK_X2, ROCK_Y2 = _rock_seat()
S2_KEY = Camera(x=ROCK_X2, y=ROCK_Y2 - 15.0, zoom=3.3)
r2 = CameraRig(Camera(x=ROCK_X2 - 10.0, y=ROCK_Y2 - 20.0, zoom=3.15, focus_z=0.0, aperture=1.5),
               seed=102)
r2.push_rate(S2[0], S2[1], per_second=0.07, x=ROCK_X2, y=ROCK_Y2 - 10.0)
r2.punch_in(F_ROCK2, by=1.2, frames=1, at=(ROCK_X2, ROCK_Y2 + 10.0))


def scene_s2(i, cam):
    t = i / FPS
    f0 = EV["box_pop_glint"]
    flaps = c01((i - f0 + 1) / 5.0)
    settle = c01((i - f0 - 2) / 16.0)
    glint = max(math.sin(math.pi * c01((i - f0 - 6) / 10.0)), math.sin(math.pi * c01((i - F_ROCK2) / 9.0)))
    pl = SB.xmas(t, cam, fg_zoom=S2_KEY.zoom, fg_at=(S2_KEY.x, S2_KEY.y))
    pl += P.box_open(XS["x"], XS["y"], 0.0, BOX_S_X, flaps=flaps, settle=settle, glint=glint)
    return pl, SB.STAGE_BG["xmas"]


# ============================================================================ S3: the store, boxes stream along the counter

S3 = R["S3"]
ST = SB.ANCHORS["store"]
BOX_S_ST = ST["counter_top_left"]["box_w_units"] / BOX_W_NAT
SIGN = ST["sign_board"]
SIGN_S = 0.82
SIGN_NAIL = ((SIGN["x0"] + SIGN["x1"]) / 2, (SIGN["y0"] + SIGN["y1"]) / 2 - 191.0 * SIGN_S)
BOX_Z_ST = 16.0             # behind the register (15), in front of the counter top (40): boxes slide INTO the till
REG_HIDE_X = ST["register"]["x"] + 40.0


def counter_y(x):
    a, b = ST["counter_top_left"], ST["counter_top_right"]
    return lerp(a["y"], b["y"], (x - a["x"]) / (b["x"] - a["x"]))


def store_clamp(cam):
    return SB.clamp("store", cam, 8.0)


r3 = CameraRig(Camera(x=-280.0, y=60.0, zoom=1.2, focus_z=BOX_Z_ST, aperture=0.9), seed=103)
r3.move(S3[0], S3[1], "linear", x=50.0, y=70.0)
r3.push_rate(S3[0], S3[1], per_second=0.16)

BOX_V = 46.0                # units per frame along the counter (fast)


def scene_s3(i, cam):
    t = i / FPS
    drawer = max(pulse(i, EV["register_1"], 2, 5, 7), pulse(i, EV["register_1"] + 12, 2, 5, 7))
    keys = max(pulse(i, EV["register_1"] - 1, 1, 3, 4), pulse(i, EV["register_1"] + 11, 1, 3, 4))
    pl = SB.store(t, cam, drawer=drawer, keys=keys)
    pl += P.price_sign("$3.95", SIGN_NAIL[0], SIGN_NAIL[1], z=SIGN["z"] - 1.0, scale=SIGN_S, t=t, sway=1.6)
    for k in range(14):
        s0 = S3[0] - 14 + 3.2 * k
        x = -980.0 + BOX_V * (i - s0)
        if x > REG_HIDE_X or x < -1100:
            continue
        pl += P.box_closed(x, counter_y(x), BOX_Z_ST, BOX_S_ST)
    return pl, SB.STAGE_BG["store"]


# ============================================================================ S4: the bar, wide, eight months earlier

S4 = R["S4"]
BA = SA.ANCHORS["bar"]
FR = BA["friends"]
FR_S4 = 0.40                                                 # the group about 440 units wide
_tbl = C.friends_point("table", scale=FR_S4)
FR4_X = FR["x"] - _tbl[0]
FR4_Y = FR["table_top_y"] + 70.0 * FR_S4 - _tbl[1] + 60.0    # table top of their drawing on the set's table line


def bar_clamp(cam):
    return SA.clamp("bar", cam, 8.0)


r4 = CameraRig(Camera(x=-30.0, y=10.0, zoom=1.06, focus_z=FR["z"], aperture=0.5), seed=104)
r4.move(S4[0], S4[1], "linear", x=40.0, y=30.0, zoom=1.15)


def friends_small(t, z=None):
    return C.friends("complain", x=FR4_X, y=FR4_Y, z=FR["z"] if z is None else z, scale=FR_S4, t=t)


def scene_s4(i, cam):
    t = i / FPS
    pl = SA.bar(t, cam, table=False)
    fr = friends_small(t + 1.0)
    # the friends sit among the set's own layers at their depth: draw them just in front of the table layer
    pl += fr
    pl += P.year_card("APRIL 1975", WIDTH / 2, 330.0, t=(i - S4[0]) / FPS)
    k = i - S4[0]
    if 0 <= k < 6:
        pl.append(Placed(streak_sprite(k % 3), WIDTH / 2, HEIGHT / 2, -900.0, opacity=0.85 * (1 - k / 6.0),
                         fixed=True, blend="add", tag="fx:streaks"))
    return pl, SA.STAGE_BG["bar"]


# ============================================================================ S5 / S8: Gary at the bar

S5, S8 = R["S5"], R["S8"]
GB = BA["gary_bust"]
GZ = GB["z"]
F_BROKE = wf("broke")
F_PERFECT = wf("perfect")


def gary_clamp_fn(gx, gy, scale=1.0):
    def f(cam):
        cam = SA.clamp("bar", cam, 8.0)
        x0, y0, x1, y1 = G.bust_bounds(x=gx, y=gy, scale=scale)
        x, y, zm = clamp_camera(cam.x, cam.y, cam.zoom, cam.roll, (x0, y0 - 4000.0, x1, y1), GZ, 8.0)
        return replace(cam, x=x, y=y, zoom=zm)
    return f


def gary_box(cam, expr, gx, gy, scale=1.0):
    cr = G.bust_point("crown", expr, x=gx, y=gy, scale=scale)
    ch = G.bust_point("chin", expr, x=gx, y=gy, scale=scale)
    el = G.bust_point("eye_l", expr, x=gx, y=gy, scale=scale)
    er = G.bust_point("eye_r", expr, x=gx, y=gy, scale=scale)
    return sbox(cam, [(el[0] - 260, cr[1]), (er[0] + 260, ch[1] + 30)], GZ)


G5_X, G5_Y = GB["x"], GB["y"]
_eye5 = G.bust_point("eye_l", x=G5_X, y=G5_Y)[1]
r5 = CameraRig(Camera(x=G5_X + 40.0, y=_eye5 + 150.0, zoom=1.22, focus_z=GZ, aperture=2.0), seed=105)
r5.push_in(S5[0], S5[1], by=1.3, y=_eye5 + 120.0)
r5.orbit(S5[0], S5[1], amount=-90.0, pivot_z=GZ, roll=0.0, ease_name="linear")
cam5 = rig_cam(r5, gary_clamp_fn(G5_X, G5_Y))

COIN_F0, COIN_F1 = F_BROKE + 1, F_BROKE + 22


def coin_placed(i, cam):
    if not (COIN_F0 <= i < COIN_F1):
        return []
    u = (i - COIN_F0) / (COIN_F1 - COIN_F0)
    sx = lerp(330.0, 250.0, u)
    sy = 2150.0 - 4 * 1450.0 * u * (1 - u) * 1.0 + (420.0 * u * u)
    zc = -300.0
    x, y = unproj(cam, sx, sy, zc)
    pl = P.coin(x, y, zc, scale=1.6, rot=25.0 * u, tilt=(i - COIN_F0) * 38.0)
    return [replace(p, coc_override=7.0) for p in pl]


def scene_s5(i, cam):
    t = i / FPS
    expr = "blink" if F_BROKE <= i < F_BROKE + 2 else "tired"
    pl = SA.bar(t, cam, bar_top=False, stool=False)
    pl += G.bust(expr, x=G5_X, y=G5_Y, z=GZ, t=t, rot=0.4 * math.sin(2 * math.pi * t / 4.3))
    pl += coin_placed(i, cam)
    return pl, SA.STAGE_BG["bar"]


def keep_s5(i):
    return [gary_box(cam5.final(i), "tired", G5_X, G5_Y)]


# S8: closer, lamp_2 behind his head as a halo (Gary placed lower so the lamp sits just above his crown)
L2 = BA["lamp_2"]
G8_X = L2["x"] - 10.0
G8_Y = L2["y"] + 560.0
_eye8 = G.bust_point("eye_l", x=G8_X, y=G8_Y)[1]
r8 = CameraRig(Camera(x=G8_X + 20.0, y=_eye8 + 70.0, zoom=1.55, focus_z=GZ, aperture=2.2), seed=108)
r8.push_in(S8[0], S8[1], by=1.22, x=G8_X + 10.0, y=_eye8 + 60.0)
cam8 = rig_cam(r8, gary_clamp_fn(G8_X, G8_Y))
BLINK8 = F_PERFECT - 2


def scene_s8(i, cam):
    t = i / FPS
    mv = {}
    if i < BLINK8:
        expr = "tired"
    elif i < F_PERFECT:
        expr = "blink"
    else:
        expr = "idea"
        k = i - F_PERFECT
        mv["brows"] = (0.0, [2.0, 1.5, 1.0, 0.5, 0.0][k] if k < 5 else 0.0, 0.0)
    pl = SA.bar(t, cam, bar_top=False, stool=False)
    pl += G.bust(expr, moves=mv, x=G8_X, y=G8_Y, z=GZ, t=t, rot=0.3 * math.sin(2 * math.pi * t / 3.9))
    return pl, SA.STAGE_BG["bar"]


def keep_s8(i):
    return [gary_box(cam8.final(i), "tired", G8_X, G8_Y)]


# ============================================================================ S6 / S10: the friends, close

S6, S10 = R["S6"], R["S10"]
FZ = 120.0                     # the group stands in front of the blurred bar
FX, FY = 230.0, -240.0         # the woman's face (the drawing's pivot)
FACES = {n: C.friends_point(n, x=FX, y=FY) for n in ("heavy", "woman", "cap")}
FB = C.friends_bounds(x=FX, y=FY)


def friends_clamp(cam):
    cam = SA.clamp("bar", cam, 8.0)
    x, y, zm = clamp_camera(cam.x, cam.y, cam.zoom, cam.roll, (FB[0] + 30.0, FB[1] - 4000.0, FB[2] - 20.0, FB[3] - 10.0),
                            FZ, 8.0)
    return replace(cam, x=x, y=y, zoom=zm)


_fy6 = (FACES["heavy"][1] + FACES["woman"][1] + FACES["cap"][1]) / 3
r6 = CameraRig(Camera(x=FACES["heavy"][0] + 120.0, y=_fy6 + 170.0, zoom=1.62, focus_z=FZ, aperture=1.8), seed=106)
r6.move(S6[0], S6[1], "linear", x=FACES["cap"][0] - 110.0, y=_fy6 + 150.0)
r6.push_rate(S6[0], S6[1], per_second=0.08)
cam6 = rig_cam(r6, friends_clamp)


def friends_boxes(cam):
    out = []
    for n, (x, y) in FACES.items():
        out.append(sbox(cam, [(x - 150, y - 230), (x + 150, y + 200)], FZ))
    return out


def scene_s6(i, cam):
    t = i / FPS
    pl = SA.bar(t, cam, bar_top=False, stool=False, table=False)
    pl += C.friends("complain", x=FX, y=FY, z=FZ, t=(i - S6[0]) / FPS + 0.4)
    return pl, SA.STAGE_BG["bar"]


F_LAUGH = EV["group_laugh"]
r10 = CameraRig(Camera(x=FX - 20.0, y=_fy6 + 250.0, zoom=1.12, focus_z=FZ, aperture=1.6), seed=110)
r10.push_rate(S10[0], S10[1], per_second=0.14)
r10.impact_shake(S10[0], amp=9.0, decay_s=0.25, freq_hz=9.0, roll=0.5, zoom_kick=0.01)
r10.impact_shake(F_LAUGH, amp=16.0, decay_s=0.45, freq_hz=8.0, roll=0.8, zoom_kick=0.015)
cam10 = rig_cam(r10, friends_clamp)


def scene_s10(i, cam):
    t = i / FPS
    pl = SA.bar(t, cam, bar_top=False, stool=False, table=False)
    pl += C.friends("laugh", x=FX, y=FY, z=FZ, t=(i - S10[0]) / FPS, tip=smooth((i - F_LAUGH) / 9.0))
    return pl, SA.STAGE_BG["bar"]


# ============================================================================ S7: three inserts on flat cards

S7 = R["S7"]
B7 = BEATS["S7"]
CARD_COL = [(252, 177, 47), (126, 195, 252), (250, 140, 106)]    # gary yellow, beach sky, gary skin
INS = [(B7[0], B7[1]), (B7[1], B7[2]), (B7[2], S7[1])]


def ins_of(i):
    for k, (a, b) in enumerate(INS):
        if a <= i < b:
            return k, a, b
    return 2, INS[2][0], INS[2][1]


INS_CAM = [(1.0, 0.0, 60.0), (1.0, -10.0, 70.0), (1.0, 0.0, 100.0)]   # (zoom, x, y) per insert


def cam7(i):
    k, a, b = ins_of(i)
    z0, x, y = INS_CAM[k]
    f = i - a
    punch = [1 / 1.22, 1 / 1.09][f] if f < 2 else 1.0
    z = z0 * math.exp(0.16 * f / FPS) * punch
    return Camera(x=x + 6.0 * f / FPS, y=y, zoom=z, focus_z=0.0, aperture=0.0)


def scene_s7(i, cam):
    k, a, b = ins_of(i)
    t = (i - a) / FPS
    pl = []
    if k == 0:
        # the dog straining right, the leash running off to an off-screen hand, speed lines streaming left
        for n in range(9):
            ly = -330.0 + 82.0 * n + 22 * math.sin(n * 2.1)
            ph = ((i * 0.55 + n * 0.37) % 1.0)          # each line crosses the frame in about 2 frames
            lx = 900.0 - 2200.0 * ph + 90.0 * (n % 3)
            pl.append(Placed(speedline_sprite(), lx, ly, -0.5 if n % 3 == 0 else 0.5,
                             scale_x=0.8 + 0.4 * (n % 2), opacity=0.95, tag="fx:speed"))
        pl += P.dog(20.0, 250.0, 0.0, 1.28, t=t + 0.2, leash_to=(-1500.0, 20.0), rate=3.2)
    elif k == 1:
        narrow = smooth((i - a - 3) / 6.0)
        pl += P.cat(-115.0, 380.0, 0.0, 1.45, t=t + 0.3, narrow=narrow, with_bowl=True)
    else:
        pl += P.slipper(0.0, 270.0, 0.0, 1.62, t=t + 0.2, period=1.1)
    return pl, CARD_COL[k]


# ============================================================================ S9: the rock on the bar top

S9 = R["S9"]
RS = BA["rock_spot"]
ROCK_S9 = RS["rock_width_units"] / ROCK_W_NAT
ROCK_Z9 = RS["z"] - 1.0
F_CLUNK = EV["rock_clunk"]
FALL = 6
HOLD9 = F_CLUNK + 2          # from here everything holds dead still


def _cam9_raw(i):
    zm = loglerp(2.75, 2.92, c01((i - S9[0]) / (F_CLUNK - S9[0])))
    x, y = SA.aim(RS["x"] + 20.0, RS["y"] - 70.0, RS["z"], zm)
    return Camera(x=x, y=y, zoom=zm, focus_z=RS["z"], aperture=1.4)


_r9drift = CameraRig(Camera(), seed=109)


def cam9(i):
    j = min(i, F_CLUNK - 1)
    c = _cam9_raw(j)
    if i < F_CLUNK:
        d = _r9drift.at(i)
        return replace(c, shake=d.shake, zoom=c.zoom * d.zoom)
    d = _r9drift.at(F_CLUNK - 1)
    base = replace(c, shake=d.shake, zoom=c.zoom * d.zoom)
    k = i - F_CLUNK
    if k == 0:
        return replace(base, zoom=base.zoom * 1.14, shake=(base.shake[0], base.shake[1] + 14.0))
    if k == 1:
        return replace(base, zoom=base.zoom * 1.04, shake=(base.shake[0] - 3.0, base.shake[1] - 6.0))
    return base


def scene_s9(i, cam):
    t = i / FPS
    if i >= HOLD9:
        frozen = SA.bar(HOLD9 / FPS, cam)
        live = SA.bar(t, cam)
        pl = untagged(frozen, "smoke", "bubble", "haze") + tagged(live, "smoke", "bubble", "haze")
        pl.sort(key=lambda p: -p.z)
    else:
        pl = SA.bar(t, cam)
    if i >= F_CLUNK - FALL:
        u = c01((i - (F_CLUNK - FALL)) / FALL)
        lift = (1.0 - u * u) * 900.0 / ROCK_S9
        pl += P.rock(RS["x"], RS["y"], ROCK_Z9, ROCK_S9, lift=lift, roll=0.0)
    return pl, SA.STAGE_BG["bar"]


# ============================================================================ the desk at night: S11, S13, S14, S15

S11, S13, S14, S15 = R["S11"], R["S13"], R["S14"], R["S15"]
DK = SA.ANCHORS["desk"]
LP = DK["lamp_pool"]
ROCK_S_D = 170.0 / ROCK_W_NAT
ROCK_Z = LP["z"] - 1.0
ROCK_XD, ROCK_YD = LP["x"], LP["y"]
S13_ROCK = (ROCK_XD, ROCK_YD - 0.5 * 280.0 * ROCK_S_D)        # the rock's centre: the S13 / S27 aim point
BOX_S_D = 2.0 * 170.0 / BOX_W_NAT                              # the box about twice the rock's width
BOX_XD, BOX_YD, BOX_ZD = LP["x"] + 95.0, LP["y"] - 34.0, LP["z"] - 0.5
DESK_BG = SA.STAGE_BG["desk"]


def desk_clamp(cam):
    return SA.clamp("desk", cam, 8.0)


def desk_rock():
    return P.rock(ROCK_XD, ROCK_YD, ROCK_Z, ROCK_S_D)


# S11
F_TYPE = EV["typewriter"]
_tw = DK["typewriter"]
r11 = CameraRig(Camera(x=-90.0, y=-40.0, zoom=1.15, focus_z=SA.FOCUS["desk"]["typewriter"], aperture=1.3), seed=111)
_a11 = SA.aim(S13_ROCK[0] - 30.0, S13_ROCK[1] - 40.0, ROCK_Z, 1.75)
r11.push_in(S11[0], S11[1], zoom=1.75, x=_a11[0], y=_a11[1])
r11.focus_pull(S11[0] + 10, S11[1] - 6, to_z=ROCK_Z)
r11.set_aperture(S11[0], S11[1], 1.9)


def scene_s11(i, cam):
    t = i / FPS
    paper = lerp(0.15, 0.85, c01((i - S11[0]) / (S11[1] - S11[0])))
    pl = SA.desk(t, cam, typing=1.0, paper=paper)
    pl += SA.paper_ball((i - (S11[0] + 3)) / 18.0, seed=0)
    pl += SA.paper_ball((i - (S11[0] + 21)) / 18.0, seed=1)
    pl += desk_rock()
    return pl, DESK_BG


# S13: the rock alone, extreme close-up (S27 repeats these exact numbers)
S13_Z0, S13_Z1, S13_AP = 4.0, 4.35, 2.5


def s13_camera(i, a=None, e=None):
    a = S13[0] if a is None else a
    e = S13[1] if e is None else e
    zm = loglerp(S13_Z0, S13_Z1, (i - a) / (e - 1 - a))
    x, y = SA.aim(S13_ROCK[0], S13_ROCK[1], ROCK_Z, zm)
    return Camera(x=x, y=y, zoom=zm, focus_z=ROCK_Z, aperture=S13_AP)


def scene_s13(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0, paper=0.85) + desk_rock()
    return pl, DESK_BG


# S14: a flat die-cut sheet slides in behind the rock and folds up into the box in snaps
F_SLIDE0 = S14[0] + 1
SLIDE_N = 11                                                    # the flat sheet slides in over 11 frames
F_FOLD = [S14[0] + 13 + 2 * k for k in range(4)]                # 3 fast 2-frame snaps, the box lands at +19 and holds
_mid14 = ((S13_ROCK[0] + BOX_XD) / 2, (ROCK_YD + BOX_YD - 300.0) / 2 + 10.0)


def cam14(i):
    u = (i - S14[0]) / (S14[1] - 1 - S14[0])
    zm = loglerp(2.6, 2.3, 1 - (1 - c01(u)) ** 2.2)              # slow pull-out, easing out
    x, y = SA.aim(_mid14[0], _mid14[1], 0.0, zm)
    return Camera(x=x, y=y, zoom=zm, focus_z=ROCK_Z, aperture=2.0)


r14 = CameraRig(Camera(), seed=114)


def cam14_full(i):
    c = cam14(i)
    d = r14.at(i)
    return replace(c, shake=d.shake, zoom=c.zoom * d.zoom)


def scene_s14(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0, paper=0.85)
    st = sum(1 for f in F_FOLD if i >= f)
    f_land = F_FOLD[st - 1] if st else F_SLIDE0
    k = 0.2 * st + 0.2 * min(0.99, 0.25 * (i - f_land) / 3.0)   # the landing squash settles in 3 frames
    sq = 1.0 + 0.05 * (1 - min(1.0, (k * 5 - min(4, int(k * 5))) * 4)) if st > 0 else 1.0
    slide = 1.0 - (1.0 - c01((i - F_SLIDE0) / SLIDE_N)) ** 3
    dx = -520.0 * (1.0 - slide)
    if i >= F_SLIDE0:
        sh = [p for p in P.box_closed(BOX_XD + dx, BOX_YD, BOX_ZD + 0.3, BOX_S_D) if p.tag == "prop:box_shadow"]
        pl += [replace(p, opacity=p.opacity * (0.45 + 0.55 * st / 4)) for p in sh]
        pl += P.cardboard_flat(k, BOX_XD + dx, BOX_YD, BOX_ZD, BOX_S_D)
        if st == 4:      # the folded box lands unpunched: S15 punches its holes
            pl += hole_patches(BOX_XD, BOX_YD, sx=1 / sq ** 0.5, sy=sq)
    pl += desk_rock()
    return pl, DESK_BG


# S15: the finished box, air holes punched one by one
F_AIR = wf("air", S15[0])
HOLES = P.box_holes()
F_HOLE = [F_AIR + 4 * k for k in range(len(HOLES))]
F_HOLE[-1] = min(F_HOLE[-1], S15[1] - 2)
_box15 = (BOX_XD - 10.0, BOX_YD - 0.5 * 720 * BOX_S_D + 20.0)
r15 = CameraRig(Camera(), seed=115)


def cam15(i):
    u = (i - S15[0]) / (S15[1] - 1 - S15[0])
    zm = loglerp(2.15, 2.6, u)
    x, y = SA.aim(_box15[0] - 40.0 + 80.0 * u, _box15[1], BOX_ZD, zm)
    d = r15.at(i)
    # sideways truck: the camera travels right while the box stays near centre: near layers slide past
    T = lerp(-60.0, 60.0, u)
    pf = lens.pan_factor(BOX_ZD, zm)
    return Camera(x=x + T, y=y, zoom=zm * d.zoom, focus_z=BOX_ZD, aperture=2.0, roll=lerp(-0.4, 0.4, u),
                  shake=d.shake, pan_offset=(pf * T, 0.0))


def hole_patches(bx, by, upto=None, sx=1.0, sy=1.0):
    out = []
    for k, (hx, hy, r) in enumerate(HOLES):
        if upto is not None and upto[k]:
            continue
        out.append(Placed(hole_patch_sprite(k), bx + hx * BOX_S_D * sx, by + hy * BOX_S_D * sy, BOX_ZD - 0.1,
                          scale_x=BOX_S_D * sx, scale_y=BOX_S_D * sy, tag="prop:hole_patch"))
    return out


def scene_s15(i, cam):
    t = i / FPS
    pl = SA.desk(t, cam, typing=0.0, paper=0.85)
    pl += P.box_closed(BOX_XD, BOX_YD, BOX_ZD, BOX_S_D)
    for k, (hx, hy, r) in enumerate(HOLES):
        x, y = BOX_XD + hx * BOX_S_D, BOX_YD + hy * BOX_S_D
        if i < F_HOLE[k] or i - F_HOLE[k] < 1:
            pl.append(Placed(hole_patch_sprite(k), x, y, BOX_ZD - 0.1, scale_x=BOX_S_D, scale_y=BOX_S_D,
                             tag="prop:hole_patch"))
        if i >= F_HOLE[k]:
            pl += P.air_hole_pop(c01((i - F_HOLE[k] + 1) / 10.0), x, y, BOX_ZD - 0.2, BOX_S_D, r=r)
    pl += desk_rock()
    return pl, DESK_BG


# ============================================================================ S12: the beach

S12 = R["S12"]
BE = SB.ANCHORS["beach"]
HS = BE["hero_stone"]
SK = BE["sack"]
F_POUR = EV["stones_pour"]
F_ONE = next(w.f0 for w in W if w.f0 >= S12[0] and w.w.lower().strip(".,") == "one")
F_CENT = wf("cent", S12[0])
STONE_Z = 790.0
STONE_S = 62.0 / ROCK_W_NAT


def beach_clamp(cam):
    return SB.clamp("beach", cam, 8.0)


_hero_c = HS["centre"]
_a12 = (_hero_c[0] + 10.0, _hero_c[1] + 10.0)
r12 = CameraRig(Camera(x=110.0, y=-20.0, zoom=1.08, focus_z=SK["z"], aperture=0.7), seed=112)
r12.push_rate(S12[0], F_ONE, per_second=0.10)
r12.move(F_ONE, F_ONE + 16, "inout", x=_a12[0], y=_a12[1], zoom=1.8)
r12.push_rate(F_ONE + 16, S12[1], per_second=0.10)
r12.focus_pull(F_ONE + 2, F_ONE + 15, to_z=HS["z"])
r12.set_aperture(F_ONE, F_ONE + 16, 1.2)


def stones(i):
    out = []
    for k in range(5):
        f0 = F_POUR + 4 * k
        u = (i - f0) / 13.0
        if not (0 <= u <= 1.0):
            continue
        sx0, sy0 = SK["x"] - 520.0 + 25 * k, SK["y"] - 40.0 + 30 * (k % 2)
        ex, ey = SK["x"] - 30.0 + 22 * k, SK["y"] + 50.0
        peak = SK["y"] - 330.0 - 25 * (k % 3)
        x = lerp(sx0, ex, u)
        y = (1 - u) ** 2 * sy0 + 2 * (1 - u) * u * (2 * peak - (sy0 + ey) / 2) + u * u * ey
        out += P.rock(x, y, STONE_Z, STONE_S * (0.85 + 0.12 * (k % 3)), shadow=False, roll=0.0, travel=False,
                      rot=260.0 * u + 40 * k)
    return out


def scene_s12(i, cam):
    t = i / FPS
    pl = SB.beach(t, cam)
    if i >= F_ONE:
        # the push cranes down past the near boulders: they slide out under the lens (as nearer layers do on a
        # descending camera) so nothing in front of the hero rock stays in frame; the near ground goes soft
        u = smooth((i - F_ONE) / 12.0)
        out = []
        for p in pl:
            if p.tag in ("set:stone_A", "set:stone_B", "set:stone_C") or (p.tag == "fx:glint" and p.z < -100):
                if u >= 1.0:
                    continue
                dx = (-700.0 if p.tag == "set:stone_A" else 700.0) * u
                p = replace(p, x=p.x + dx, y=p.y + 900.0 * u)
            elif p.tag == "set:g6":
                p = replace(p, coc_override=lerp(0.0, 16.0, u))
            out.append(p)
        pl = out
    pl += stones(i)
    pl += P.rock(HS["x"], HS["y"], HS["z"], HS["scale"], glint=math.sin(math.pi * c01((i - F_ONE - 14) / 12.0)))
    if i >= F_CENT - 2:
        flip = 0.5 * (1.0 - smooth((i - F_CENT + 2) / 4.0))
        tx, ty = HS["x"] - 70.0, HS["y"] - 0.93 * 279 * HS["scale"]
        pl += P.price_tag("1¢", tx, ty, HS["z"] - 1.0, scale=1.15, t=t, flip=flip, rot=28.0)
    return pl, SB.STAGE_BG["beach"]


# ============================================================================ keep-clear boxes for captions

def keep_s2(i):
    cam = xmas_clamp(r2.at(i))
    return [sbox(cam, [(XS["x"] - 190, BOX_CY_X - 200), (XS["x"] + 190, XS["y"])], 0.0)]


def keep_s1(i):
    cam = xmas_clamp(r1.at(i))
    return [sbox(cam, [(XS["x"] - 160, BOX_CY_X - 150), (XS["x"] + 160, XS["y"])], 0.0)]


def keep_s6(i):
    return friends_boxes(cam6.final(i))


def keep_s10(i):
    return friends_boxes(cam10.final(i))


def keep_desk(camfn, extra=()):
    def f(i):
        cam = desk_clamp(camfn(i))
        out = [sbox(cam, [(ROCK_XD - 90, ROCK_YD - 120), (ROCK_XD + 90, ROCK_YD + 8)], ROCK_Z)]
        for (x0, y0, x1, y1) in extra:
            out.append(sbox(cam, [(x0, y0), (x1, y1)], BOX_ZD))
        return out
    return f


_BOXR = (BOX_XD - 175, BOX_YD - 310, BOX_XD + 175, BOX_YD + 6)


def keep_s12(i):
    cam = beach_clamp(r12.at(i))
    w = HS["width_units"] / 2
    return [sbox(cam, [(HS["x"] - w, HS["y"] - 300), (HS["x"] + w + 150, HS["y"] + 10)], 0.0)]


def keep_s9(i):
    cam = bar_clamp(cam9(i))
    return [sbox(cam, [(RS["x"] - 90, RS["y"] - 120), (RS["x"] + 90, RS["y"] + 10)], ROCK_Z9)]


# ============================================================================ the shot list

SHOTS: list[ShotDef] = [
    ShotDef("S1", scene_s1, r1, enter=None, clamp=xmas_clamp, keep_clear=keep_s1, name="S1 the gift, paper rips"),
    ShotDef("S2", scene_s2, r2, clamp=xmas_clamp, keep_clear=keep_s2, name="S2 flaps pop, the rock"),
    ShotDef("S3", scene_s3, r3, enter=blur_whip("right", frames=5, location=True), clamp=store_clamp,
            caption_y=0.845, name="S3 boxes stream to the till"),
    ShotDef("S4", scene_s4, r4, enter=zoom_whip("out", frames=6, peak_px=200.0), clamp=bar_clamp,
            name="S4 the bar, April 1975"),
    ShotDef("S5", scene_s5, cam5, clamp=gary_clamp_fn(G5_X, G5_Y), keep_clear=keep_s5, name="S5 Gary, broke"),
    ShotDef("S6", scene_s6, cam6, clamp=friends_clamp, keep_clear=keep_s6, name="S6 the friends complain"),
    ShotDef("S7", scene_s7, cam7, name="S7 walking, feeding, mess"),
    ShotDef("S8", scene_s8, cam8, clamp=gary_clamp_fn(G8_X, G8_Y), caption_y=0.905, name="S8 Gary: perfect"),
    ShotDef("S9", scene_s9, cam9, clamp=bar_clamp, keep_clear=keep_s9, name="S9 it's a rock"),
    ShotDef("S10", scene_s10, cam10, enter=None, clamp=friends_clamp,
            keep_clear=keep_s10, name="S10 everyone laughs"),
    ShotDef("S11", scene_s11, r11, enter=blur_whip("left", frames=5, location=True), clamp=desk_clamp,
            keep_clear=keep_desk(r11.at), name="S11 home, writing"),
    ShotDef("S12", scene_s12, r12, enter=blur_whip("right", frames=5, location=True), clamp=beach_clamp,
            caption_y=0.88, name="S12 beach stones, one cent"),
    ShotDef("S13", scene_s13, s13_camera, clamp=desk_clamp, keep_clear=keep_desk(s13_camera),
            name="S13 a rock is worth nothing"),
    ShotDef("S14", scene_s14, cam14_full, clamp=desk_clamp, keep_clear=keep_desk(cam14_full, [_BOXR]),
            name="S14 the box folds up"),
    ShotDef("S15", scene_s15, cam15, clamp=desk_clamp, keep_clear=keep_desk(cam15, [_BOXR]),
            name="S15 air holes"),
]


def prewarm():
    for s in range(3):
        streak_sprite(s)
    speedline_sprite()
    for k in range(len(HOLES)):
        hole_patch_sprite(k)
