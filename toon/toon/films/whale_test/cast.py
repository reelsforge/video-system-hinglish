"""The captain: an original caricature drawn entirely with the ink kit.

Heads are drawn in head-local units (1 unit = 1 world unit; the head with hair and beard is about
470 x 600 units) and rasterised at HEAD_SCALE px per unit, so an extreme close-up that fills a
1080 x 1920 frame (zoom ~3) is still supersampled. Body parts are rasterised at BODY_SCALE.

Every feature reseeds the pen from its own name, so the parts an expression does not touch redraw
identically from head to head and frame to frame.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from toon.core import Placed, Sprite
from toon.draw import kit
from toon.draw.ink import arc, blob, catmull_rom, lerp, offset_closed, path_d, resample, rotate, sub_curve
from toon.draw.kit import Pen
from toon.draw.rig import Bone, Rig, dir_angle, ik2, rot
from toon.draw.svg import Canvas
from toon.films.whale_test.palette import (COBALT, CREAM, DEEP, GOLD, INK, LILAC, SKIN, SKIN_LIGHT,
                                           SKIN_SHADE)

HEAD_SCALE = 6.0
BODY_SCALE = 3.0
HEAD_BOX = (-250, -360, 330, 450)
NECK_PIVOT = (40.0, 215.0)  # where the head sits on the neck, head-local units

# line weights (head units)
W_CONTOUR = 2.3
W_FEATURE = 1.9
W_WRINKLE = 1.7
W_TICK = 1.45
W_FINE = 0.95


def A(*pts) -> np.ndarray:
    return np.asarray(pts, float)


# ============================================================================ expressions

@dataclass
class Expr:
    name: str
    open: float = 0.68         # upper lid opening
    look: tuple = (-0.35, 0.1)  # gaze, -x = screen left
    closed: bool = False
    disc: bool = False         # shock eyes
    lower_lift: float = 0.0    # lower lid pushed up (squint / smile)
    brow_near: tuple = (0.0, 0.0)  # (lift, tilt deg) for the near (screen-right) brow; lift + = up
    brow_far: tuple = (0.0, 0.0)
    brow_knit: float = 0.0
    mouth: str = "closed"      # closed | smirk | grin | shock
    drop: float = 0.0          # jaw drop in units
    pinch: float = 0.0
    chin_fwd: float = 0.0      # chin pushed toward screen left (+) and up (chin_up)
    chin_up: float = 0.0
    cheek: float = 0.0         # cheeks bunched up (smile)
    rot: float = 0.0           # whole-head cock, degrees clockwise
    furrow_lift: float = 0.0   # forehead skin pushed up (raised brows)
    hair_up: float = 0.0       # hair standing on end (shock)
    eye_scale: float = 1.0


EXPRS = {
    "neutral": Expr("neutral"),
    "blink": Expr("blink", closed=True),
    "half_lid": Expr("half_lid", open=0.4, look=(-0.3, 0.2)),
    "smug": Expr("smug", open=0.56, lower_lift=0.3, look=(-0.7, 0.35), brow_near=(30, -16), brow_far=(-9, 10),
                 mouth="smirk", chin_fwd=18, chin_up=10, cheek=0.5, rot=11.0, furrow_lift=0.5),
    "grin": Expr("grin", open=0.32, lower_lift=0.55, look=(-0.2, 0.1), brow_near=(6, -4), brow_far=(5, 3),
                 mouth="grin", drop=26, pinch=0.0, cheek=1.0, furrow_lift=0.3),
    "shock": Expr("shock", disc=True, look=(0.0, 0.0), brow_near=(52, 14), brow_far=(48, -14), mouth="shock",
                  drop=88, pinch=0.13, furrow_lift=1.0, hair_up=1.0, eye_scale=1.0),
}

EXPRS["shock_q1"] = replace(EXPRS["shock"], name="shock_q1", drop=81.0, pinch=0.15)
EXPRS["shock_q2"] = replace(EXPRS["shock"], name="shock_q2", drop=95.0, pinch=0.11)

MOUTH_Y = 172.0


def lower_warp(e: Expr):
    """Warp for everything below the mouth line: jaw drop, chin jut, thinning."""
    band = 70.0
    cx = -45.0

    def fn(P):
        P = np.array(P, float, copy=True)
        t = np.clip((P[:, 1] - (MOUTH_Y - band * 0.35)) / band, 0, 1)
        t = t * t * (3 - 2 * t)
        P[:, 1] += (e.drop - e.chin_up) * t
        P[:, 0] -= e.chin_fwd * t
        if e.pinch:
            P[:, 0] = cx + (P[:, 0] - cx) * (1 - e.pinch * t)
        return P
    return fn


# ============================================================================ head geometry

SKULL = A((-30, -214), (20, -220), (60, -212), (108, -198), (148, -164), (168, -128), (180, -100), (176, -52),
          (170, -10), (176, 40), (168, 98), (150, 150), (118, 190), (70, 218), (10, 232), (-50, 222), (-100, 196),
          (-132, 160), (-148, 118), (-152, 75), (-168, 40), (-178, 2), (-166, -24), (-170, -56), (-182, -86),
          (-172, -124), (-150, -166), (-110, -196), (-70, -206))

HAIR = A((-150, -100), (-188, -128), (-196, -170), (-172, -222), (-120, -262), (-50, -284), (25, -290),
         (95, -278), (160, -250), (212, -208), (240, -160), (236, -112), (214, -70), (196, -40),
         (178, -28), (168, -80), (150, -140), (105, -168), (40, -178), (-20, -176), (-80, -168), (-125, -140))

BEARD = A((158, 18), (172, 68), (176, 128), (190, 186), (165, 238), (118, 282), (55, 318), (0, 326),
          (-52, 300), (-104, 262), (-148, 212), (-172, 170), (-162, 146), (-138, 150), (-120, 168), (-85, 176),
          (-40, 172), (5, 162), (48, 146), (92, 110), (130, 64))

MUSTACHE = A((-178, 168), (-162, 152), (-138, 146), (-105, 142), (-70, 134), (-35, 130), (5, 134), (40, 146),
             (62, 164), (72, 190), (46, 178), (10, 174), (-30, 180), (-70, 184), (-115, 184), (-152, 182))

NOSE_PROFILE = A((-60, -26), (-70, 4), (-90, 36), (-120, 68), (-150, 94), (-172, 114), (-178, 132), (-168, 146),
                 (-148, 148))
NOSE_UNDER = A((-148, 148), (-126, 140), (-104, 140), (-80, 140), (-56, 130))
NOSE_ALA = A((-56, 130), (-40, 124), (-34, 108), (-42, 94), (-56, 88))
NOSE_BRIDGE = A((-68, 92), (-60, 62), (-48, 30), (-40, 0), (-42, -22))

EAR = A((158, -18), (182, -32), (204, -18), (210, 14), (202, 44), (186, 66), (166, 72), (160, 50))

NEAR_EYE = (12.0, -6.0)
FAR_EYE = (-112.0, 2.0)


def _avoid(*polys):
    """Scatter weight that keeps texture off features (eyes, nose, brows)."""
    from toon.draw.ink import inside

    def wfn(P):
        ok = np.ones(len(P), bool)
        for q in polys:
            ok &= ~inside(q, P)
        return ok.astype(float)
    return wfn


def _eye_zone(c, rx, ry):
    return arc(c[0], c[1], rx, ry, 0, 360, 16)[:-1]


def _nose_poly():
    return np.vstack([NOSE_PROFILE, NOSE_UNDER[1:], NOSE_ALA[1:], NOSE_BRIDGE[1:], A((-55, -28))])


# ============================================================================ head drawing

def draw_head(expr: str | Expr, scale: float = HEAD_SCALE, with_hair: bool = True, k: float = 1.0,
              eyes_only: str | None = None) -> Canvas:
    """One fully drawn head. k scales every line width (k ~ 1.8 gives a 'wide shot' head whose lines
    stay 3 px or more when the camera is pulled out to a full figure)."""
    e = EXPRS[expr] if isinstance(expr, str) else expr
    cv = Canvas(HEAD_BOX, scale=scale, pad=6)
    pen = Pen(cv, "captain", "head", k=k)
    jw = lower_warp(e)
    with cv.group(f"rotate({e.rot:.2f} 30 120)" if e.rot else ""):
        if eyes_only:
            # just the eyeballs (used as the scalable shock-eyes part), reseeded exactly as in the head
            _eyes(pen, e, balls_only=eyes_only)
            return cv
        if with_hair:
            _hair(pen, e)
        _ear(pen, e)
        skull = _skull(pen, e, jw)
        pen.guard = kit.Guard()  # from here on, wrinkles are trimmed where they would cross earlier lines
        eyes = _eyes(pen, e)
        _forehead(pen, e, skull)
        _cheeks(pen, e, jw, skull)
        pen.guard = None
        _brows(pen, e)
        _beard(pen, e, jw)
        _mouth(pen, e, jw)
        _mustache(pen, e, jw)
        _nose(pen, e)
        if with_hair:
            _forelocks(pen, e)
        if e.disc:
            _shock_extras(pen, e, jw)
        _ = eyes
    return cv


def lock(pen: Pen, root, tip, width: float, bend: float = 0.25, fill: str = GOLD, w: float = W_FEATURE,
         strands_n: int = 2, fork: bool = False) -> np.ndarray:
    """One lock of wild hair: a curved flame shape from root to a pointed (or forked) tip."""
    root, tip = np.asarray(root, float), np.asarray(tip, float)
    t = tip - root
    L = float(np.linalg.norm(t))
    t = t / max(L, 1e-6)
    n = np.array([-t[1], t[0]])
    spine = [root + t * L * u + n * bend * L * math.sin(math.pi * u) * (0.6 + 0.4 * u) for u in np.linspace(0, 1, 6)]
    spine = np.asarray(spine)
    wid = width * np.array([1.0, 0.95, 0.8, 0.55, 0.3, 0.0])
    left = spine + n * wid[:, None] / 2
    right = spine - n * wid[:, None] / 2
    pts = [*left[:-1], spine[-1]]
    if fork:
        pts += [spine[-2] - n * width * 0.05 + t * width * 0.1, spine[-1] - n * width * 0.35 - t * width * 0.15]
    pts += [*right[:-1][::-1]]
    C = blob(np.asarray(pts), pen.rng, 0.4, 0.8, 14)
    pen.flat(C, fill)
    pen.outline(C, w, pieces=2, gap_p=0.15)
    for k in range(strands_n):
        off = (k - (strands_n - 1) / 2) * width * 0.28
        s = spine[1:-1] + n * off
        pen.line(s + pen.rng.uniform(-1, 1, s.shape), W_TICK * pen.rng.uniform(0.8, 1.1), taper=(0.3, 0.7))
    return C


def _hair(pen: Pen, e: Expr) -> None:
    """Wild sun-bleached hair: one soft mass whose edge breaks into six or seven big wind-swept clumps
    of irregular length, long curved strand lines inside, a few flyaways. The bald dome sits in front."""
    pen.reseed("hair")
    up = e.hair_up
    crown = A(20, -150)
    H = HAIR.copy()
    if up:
        v = H - crown
        k = np.clip(-(H[:, 1] + 100) / 150, 0, 1)
        H = H + v * (0.18 * up * k)[:, None]
    base = blob(H, pen.rng, 2.0, 1.5, 45)

    def flow(p):
        if up:  # standing on end: radiate from the crown
            return math.degrees(math.atan2(p[1] - crown[1], p[0] - crown[0]))
        # swept to screen right by the wind; the far side lifts up and over
        return -12 - 48 * float(np.clip((60 - p[0]) / 220, 0, 1)) + 22 * float(np.clip((p[1] + 120) / 100, 0, 1))
    # (a cocked head turns the clumps toward the canvas edge, so they are kept a little shorter)
    C, valleys = kit.lobed(base, pen.rng, size=(28, 100) if not e.rot else (24, 66), width=(60, 115), start=0.0,
                           end=0.66, flow=flow,
                           hook=0.55)
    pen.flat(C, GOLD)
    # a few bleached streaks (flat cream) running with the clumps
    for v in valleys[1::2]:
        v = np.asarray(v)
        a = math.radians(flow(v))
        d = np.array([math.cos(a), math.sin(a)])
        streak = A(v - d * 50 + [0, -3], v + d * 10 + [0, -4], v + d * 14 + [0, 3], v - d * 50 + [0, 3])
        pen.split(C, blob(streak, pen.rng, 0.6, 1.0), CREAM)
    pen.outline(C, W_CONTOUR, pieces=10, gap_p=0.1)
    # clump separations: long curved strokes from each valley back into the mass
    with pen.cv.clipped(path_d(C)):
        for v in valleys:
            v = np.asarray(v)
            pts = kit._trace(v, lambda p: flow(p) + 180, pen.rng.uniform(60, 120), 6, 6, pen.rng.uniform(0, 6),
                             both=False)
            pen.line(pts, W_FEATURE * 1.25, taper=(0.15, 0.7))
    inner = offset_closed(base, 10)
    with pen.cv.clipped(path_d(C)):
        kit.strand_groups(pen, inner, 70, lambda p: flow(p) + 180, (50, 110), (3, 5), 5.5, W_TICK * 0.95, wave=8,
                          min_dist=13)
        kit.strand_groups(pen, inner, 40, lambda p: flow(p) + 180, (20, 45), (2, 3), 4.5, W_FINE * 1.2, wave=6,
                          min_dist=10)
    kit.strays(pen, C, 6, lambda p: flow(p) + pen.rng.uniform(-15, 15), (30, 60), W_FINE * 1.15, 0.3, 0.62, wave=10)


def _ear(pen: Pen, e: Expr) -> None:
    pen.reseed("ear")
    C = pen.shape(EAR, SKIN, W_CONTOUR * 0.95, jitter=0.6, pieces=2, gap_p=0)
    pen.split(C, A((150, -40), (186, 0), (186, 60), (150, 80)), SKIN_SHADE)
    pen.line(A((172, -14), (190, -12), (196, 10), (188, 34), (176, 44)), W_FEATURE * 0.9, taper=(0.3, 0.4))
    pen.line(A((178, 4), (184, 18), (178, 30)), W_TICK, taper=(0.3, 0.3))
    kit.dots(pen, A((170, 20), (176, 20), (176, 26), (170, 26)), 1, r=(2.0, 2.4), color=INK, opacity=1, min_dist=0)
    for p in A((198, -14), (205, 20), (190, 55), (200, 36)):
        kit.tick_at(pen, p, pen.rng.uniform(40, 130), 5, W_FINE * 1.2)

def _skull(pen: Pen, e: Expr, jw) -> np.ndarray:
    """The big lumpy head mass: flat skin, one restrained shade (under the jaw), broken contour."""
    pen.reseed("skull")
    S = jw(SKULL)
    C = blob(S, pen.rng, 3.2, 1.5, 70)
    pen.flat(C, SKIN)
    pen.split(C, jw(A((-140, 165), (180, 120), (200, 400), (-200, 400))), SKIN_SHADE)
    pen.outline(C, W_CONTOUR, pieces=9, gap_p=0.08)
    for pts in (A((-150, -140), (-138, -120), (-140, -98)), A((150, -120), (160, -95), (158, -70)),
                A((-95, -190), (-70, -196), (-45, -194))):
        pen.line(pts, W_TICK, taper=(0.5, 0.5))
    return C

def _brow_ridge(pen: Pen, e: Expr) -> None:
    """A heavier ledge above each brow; when the brows are flung up, stretch arcs stacked above them."""
    pen.reseed("browridge")
    for c, side, (lift_b, tilt), ln in (((14, -36), 1, e.brow_near, 72), ((-100, -30), -1, e.brow_far, 50)):
        P = _brow_path(c, side, lift_b, tilt, e.brow_knit, ln * 1.15) + [0, -14]
        pen.broken(P, W_FEATURE * 1.05, pieces=2, gap=0.12, guard=True, taper=(0.3, 0.4))
        if e.disc:
            # brows flung up stretch the forehead: arcs stacked above them
            for k in (1, 2, 3):
                Q = _brow_path(c, side, lift_b, tilt, e.brow_knit, ln * (1.1 + 0.12 * k)) + [0, -14 - 9 * k]
                pen.broken(Q, W_WRINKLE * 0.85, pieces=2, gap=0.15, guard=True)


def _forehead(pen: Pen, e: Expr, skull) -> None:
    _brow_ridge(pen, e)  # first, so the furrows give way to it
    pen.reseed("forehead")
    lift = e.furrow_lift
    rows = 9
    rows_c = []
    clip = pen.cv.clipped(path_d(offset_closed(skull, 3)))
    clip.__enter__()
    for i in range(rows):
        # rows follow the skull: they arch over the dome and droop down into the temples at both sides
        y = -186 + i * 15.5 - lift * (10 + 3 * i)
        arch = 7 + 10 * lift + i * 0.8
        xs = np.linspace(-182, 182, 18)
        u = (xs + 10) / 175.0
        ys = y + arch * np.cos((xs + 10) / 160.0) * -1 + 0.04 * (xs + 50) + (22 - i * 1.5) * u ** 4
        ys = ys + pen.rng.normal(0, 2.2, len(xs))
        pts = np.stack([xs, ys], 1)
        C = catmull_rom(pts, False, 1.0)
        rows_c.append(C)
        cuts = np.sort(pen.rng.uniform(0.05, 0.95, 4))
        bounds = np.r_[0, cuts, 1]
        for a, b in zip(bounds[:-1], bounds[1:]):
            if pen.rng.uniform() < 0.18 or b - a < 0.04:
                continue
            seg = sub_curve(C, a + 0.012, b - 0.012)
            pen.line(seg, W_WRINKLE * pen.rng.uniform(0.75, 1.15), smooth=False, taper=(0.3, 0.35), guard=True)
        # small ticks riding the furrow
        for _ in range(3):
            u = pen.rng.uniform(0.1, 0.9)
            p = sub_curve(C, u, u + 0.01)[0]
            kit.tick_at(pen, p + [0, pen.rng.uniform(4, 8)], pen.rng.uniform(-10, 10), pen.rng.uniform(4, 9),
                        W_FINE * 1.2)
    clip.__exit__(None, None, None)
    # frown lines between the brows, deeper when knit or shocked
    for k, (x, ln, bow) in enumerate(((-68, 30, -3), (-55, 20, 2), (-42, 26, 4))):
        top = -34 - ln - lift * 18 + k * 3
        pen.line(A((x + 2, top), (x + bow, top + ln * 0.5), (x - bow * 0.5, -28 - lift * 6 + k * 2)),
                 W_WRINKLE * (1.0 if k != 1 else 0.75), taper=(0.45, 0.4), guard=True)
    # temple veins / ticks
    kit.ticks(pen, A((120, -110), (165, -110), (165, -40), (120, -40)), 8, (4, 8), 100, W_FINE * 1.3, spread=30)
    kit.ticks(pen, A((-165, -110), (-130, -110), (-130, -40), (-165, -40)), 6, (4, 8), 80, W_FINE * 1.3, spread=30)
    # links between neighbouring furrows turn the rows into cells; temples wrap round the skull
    pen.reseed("foreheadlinks")
    for r in range(len(rows_c) - 1):
        for _ in range(3):
            x = pen.rng.uniform(-130, 120)
            y1 = float(np.interp(x, rows_c[r][:, 0], rows_c[r][:, 1]))
            y2 = float(np.interp(x + pen.rng.uniform(-8, 8), rows_c[r + 1][:, 0], rows_c[r + 1][:, 1]))
            x2 = x + pen.rng.uniform(8, 18) * pen.rng.choice([-1, 1])
            pen.line(A((x, y1 + 1), ((x + x2) / 2 + pen.rng.uniform(-3, 3), (y1 + y2) / 2), (x2, y2 - 1)),
                     W_WRINKLE * 0.75, taper=(0.35, 0.35), guard=True, min_len=4)
    kit.wrap_network(pen, (150, -80), 26, 55, 100, 250, rings=3, step=9, w=W_WRINKLE * 0.8, links=2)
    kit.wrap_network(pen, (-150, -80), 22, 50, -70, 70, rings=3, step=9, w=W_WRINKLE * 0.8, links=2)
    # the brow masses: arcs riding above each brow
    for c, rx, lift in (((14, -40), 46, e.brow_near[0]), ((-104, -34), 34, e.brow_far[0])):
        kit.wrap_network(pen, (c[0], c[1] - lift), rx, 16, 205, 335, rings=3, first=1, step=8, w=W_WRINKLE * 0.8,
                         links=3)
    kit.pores(pen, A((-120, -200), (110, -200), (130, -80), (-130, -80)), 44)
    # sun spots
    kit.dots(pen, A((-60, -200), (80, -200), (90, -150), (-70, -150)), 7, r=(0.9, 1.8), color=SKIN_SHADE,
             min_dist=12, opacity=1.0)


def _eyes(pen: Pen, e: Expr, balls_only: str | None = None) -> dict:
    out = {}
    for name, c, w, h, side in (("near", NEAR_EYE, 68.0, 31.0, 1), ("far", FAR_EYE, 50.0, 26.0, -1)):
        if balls_only and balls_only != name:
            continue
        pen.reseed("eye", name)
        cc = np.asarray(c, float) + [0, -e.cheek * 3]
        look = (e.look[0] * side, e.look[1])
        if e.disc:
            R = 25 if name == "near" else 20
            info = kit.eye(pen, cc + [0, -4], w, R * 2, disc=True, look=look, side=side, w=W_FEATURE,
                           white=LILAC, pupil_r=1.6, lid=SKIN, lid_shade=SKIN_SHADE)
        else:
            info = kit.eye(pen, cc, w, h, open_=e.open, look=look, closed=e.closed, side=side, w=W_FEATURE,
                           white=LILAC, lid=SKIN, lid_shade=SKIN_SHADE, lower_lift=e.lower_lift,
                           tilt=-4 * side, iris_r=h * 0.54, highlight=CREAM)
        out[name] = info
        if balls_only:
            continue
        # stacked bags under the eye
        pen.reseed("bags", name)
        if e.disc:
            lo = arc(cc[0], cc[1] + 14, 22 if name == "near" else 17, 10, 20, 160, 14)
            kit.bags(pen, lo, 3, step=6.0, w=W_WRINKLE, droop=0.3)
        else:
            lo = info["lower"]
            kit.bags(pen, lo, 3 if name == "near" else 2, step=5.0 - 2 * e.cheek, w=W_WRINKLE, droop=0.4)
        # crow's feet at the outer corner
        pen.reseed("crow", name)
        corner = info["outer"]
        kit.crow_feet(pen, corner, side, n=4 + int(e.cheek * 2), length=(7, 13), spread=60 + e.cheek * 15,
                      w=W_WRINKLE * 0.85, base_angle=8, squint=e.cheek)
        # wrinkles that wrap the socket: linked arcs forming cells below and outside the eye
        pen.reseed("eyewrinkles", name)
        lo_a, hi_a = (5, 150) if side > 0 else (30, 175)
        kit.wrap_network(pen, cc + [0, 4 - e.cheek * 3], w * 0.6, h * 0.9, lo_a, hi_a, rings=4, first=2, step=7.5,
                         w=W_WRINKLE * 0.85, links=4, squash=0.9)
        uo = (-75, -10) if side > 0 else (-170, -105)
        kit.wrap_network(pen, cc + [0, 2], w * 0.62, h * 1.1, uo[0], uo[1], rings=2, first=2, step=7,
                         w=W_WRINKLE * 0.8, links=2)
        # inner corner fold
        inner = info["inner"]
        pen.line(A(inner + [side * -3, -4], inner + [side * -7, 2], inner + [side * -5, 9]), W_TICK, taper=(0.4, 0.4))
    return out


def _brow_path(c, side, lift, tilt, knit, length):
    cx, cy = c
    pts = A((-0.55, 0.15), (-0.2, -0.25), (0.25, -0.32), (0.55, -0.05))
    pts = pts * [length * side, length * 0.55]
    pts = rotate(pts, tilt * side) + [cx + knit * -side, cy - lift]
    return pts


def _brows(pen: Pen, e: Expr) -> None:
    """Bushy sun-bleached brows as rows of individual hairs: pale gold hairs under dark ink hairs."""
    from toon.draw.ink import normals
    for name, c, side, (lift, tilt), ln in (("near", (14, -36), 1, e.brow_near, 72),
                                             ("far", (-100, -30), -1, e.brow_far, 50)):
        pen.reseed("brow", name)
        P = _brow_path(c, side, lift, tilt, e.brow_knit, ln)
        C = catmull_rom(P, False, 1.0)
        N = normals(C)
        slant = -30 if side > 0 else 30
        for off in (-4.0, 0.0, 4.0, 8.0):
            kit.dash_row(pen, C - N * off, int(ln / 3.2), (8.0, 15.0), slant, 2.6, jitter=1.5, spread=10,
                         along=0.3, color=GOLD, opacity=1.0)
        for row, off in enumerate((-3.0, 1.5, 6.0)):
            kit.dash_row(pen, C - N * off, int(ln / (4.0 + row)), (5.0, 13.0), slant, W_TICK * (1.0 - 0.1 * row),
                         jitter=1.5, spread=12, along=0.3)
        for _ in range(4):  # strays
            u = pen.rng.uniform(0.2, 0.95)
            p = sub_curve(C, u, u + 0.01)[0]
            ang = (-70 if side > 0 else -110) + pen.rng.uniform(-25, 25)
            kit.tick_at(pen, p, ang, pen.rng.uniform(9, 15), W_FINE * 1.2, 0.25)

def _cheeks(pen: Pen, e: Expr, jw, skull) -> None:
    pen.reseed("cheeks")
    ch = e.cheek
    # cheek blush first, so every line sits on top of it
    pen.reseed("blush")
    for c, rx, ry in (((86, 64 - ch * 8), 38, 20),):
        bl = blob(arc(c[0], c[1], rx, ry, 0, 360, 14)[:-1], pen.rng, 1.5, 1.2, 25)
        pen.split(skull, bl, SKIN_SHADE, opacity=0.35)
    pen.reseed("cheeks")
    # nose-to-jowl fold (near): deep, from the nose wing around the moustache
    nl = A((-36, 92), (-14, 104 - ch * 4), (12, 118 - ch * 6), (36, 132))
    nl = jw(nl) if e.drop else nl
    pen.line(nl, W_FEATURE * 1.05, taper=(0.25, 0.5))
    pen.line(A((-24, 92), (-4, 99 - ch * 3), (18, 108 - ch * 4)), W_TICK, taper=(0.4, 0.5), guard=True)
    if ch > 0.2:
        # smile creases bracket the grin
        pen.line(jw(A((40, 120), (58, 140), (62, 160))), W_WRINKLE, taper=(0.4, 0.4), guard=True)
    # far cheek fold behind the nose
    pen.broken(A((-150, 60), (-142, 80), (-138, 100)), W_WRINKLE, pieces=2, gap=0.1, guard=True)
    for k in range(7):
        y = 10 + k * 13 + pen.rng.uniform(-3, 3)
        x = -30 + k * 1.5
        a = math.radians(pen.rng.uniform(60, 110))
        ln = pen.rng.uniform(5, 10)
        d = np.array([math.cos(a), math.sin(a)]) * ln / 2
        p0 = np.array([x + pen.rng.uniform(-4, 6), y])
        pen.line(np.stack([p0 - d, p0, p0 + d]), W_FINE * 1.5, taper=(0.35, 0.5), guard=True, min_len=3)
    # wrinkle networks: the cheek ball, the nose wing, the far cheek, linked into cells
    pen.reseed("facenet")
    kit.wrap_network(pen, jw(A((104, 86 - ch * 10)))[0], 30, 24, 170, 320, rings=3, step=11, w=W_WRINKLE * 0.85,
                     links=3)
    kit.wrap_network(pen, (-44, 108), 18, 20, -80, 95, rings=3, step=9, w=W_WRINKLE * 0.85, links=3)
    kit.wrap_network(pen, (-128, 78), 24, 40, 120, 240, rings=2, first=1, step=10, w=W_WRINKLE * 0.8, links=2)
    kit.wrap_network(pen, jw(A((120, 110)))[0], 30, 26, 180, 300, rings=3, step=9, w=W_WRINKLE * 0.8, links=2)
    # sun-reddened cheek patch dots and pores
    cheek_poly = A((30, 30), (140, 20), (155, 90), (100, 110), (40, 96))
    kit.pores(pen, cheek_poly, 34)
    kit.dots(pen, cheek_poly, 9, r=(1.0, 1.8), color=SKIN_SHADE, min_dist=9, opacity=1.0)
    kit.pores(pen, A((-160, 40), (-125, 40), (-130, 110), (-160, 110)), 10)
    # stubble above the beard line
    band = jw(A((130, 50), (100, 92), (60, 116), (40, 112), (70, 90), (110, 56), (140, 10), (160, 10)))
    kit.stubble(pen, band, 50, angle=110)


def _nose(pen: Pen, e: Expr) -> None:
    """The long beaky sunburnt nose: his across-the-room feature. Flat skin, a flat burn on the bulb,
    peeling skin drawn as marks, lines along the bridge."""
    pen.reseed("nose")
    lift = e.chin_up * 0.5

    def T(P):
        P = np.asarray(P, float)
        if not lift:
            return P
        t = np.clip((P[:, 1] + 20) / 160, 0, 1)
        return P + np.stack([t * 2, -t * lift * 1.6], 1)
    poly = T(_nose_poly())
    C = blob(poly, pen.rng, 0.5, 1.0, 25)
    pen.flat(C, SKIN)
    # sunburn: one flat patch on the hanging bulb, the same see-through shade family as the cheek blush
    pen.split(C, T(blob(A((-180, 96), (-140, 78), (-96, 100), (-84, 140), (-130, 150), (-180, 140)), pen.rng, 2)),
              SKIN_SHADE, opacity=0.4)
    prof = catmull_rom(T(NOSE_PROFILE), False, 1.0)
    for a0, b0, wk in ((0.13, 0.36, 0.85), (0.32, 0.62, 1.0), (0.58, 1.0, 1.1)):
        seg = sub_curve(prof, a0, b0)
        pen.line(seg + pen.rng.uniform(-1, 1, 2), W_CONTOUR * wk, smooth=False, taper=(0.25, 0.2))
    pen.line(T(NOSE_UNDER), W_FEATURE, taper=(0.15, 0.3))
    pen.line(T(NOSE_ALA), W_FEATURE * 1.1, taper=(0.2, 0.5))
    pen.broken(T(NOSE_BRIDGE[1:]), W_WRINKLE, pieces=2, gap=0.15)
    nos = T(A((-128, 140), (-114, 134), (-100, 136), (-106, 141), (-120, 143)))
    pen.flat(blob(nos, pen.rng, 0.3, 0.5, 8), INK)
    pen.line(T(A((-60, 84), (-68, 98), (-66, 112))), W_TICK, taper=(0.4, 0.4))
    for y in (-26, -19, -12):
        pen.line(A((-74, y), (-62, y - 2 + 4 * e.furrow_lift), (-50, y + 1)), W_FINE * 1.3, taper=(0.4, 0.4))
    # lines along the bridge and the sides of the beak
    for a0, b0, off in ((0.15, 0.45, 8), (0.35, 0.7, 12), (0.55, 0.85, 7)):
        seg = sub_curve(catmull_rom(T(NOSE_BRIDGE[::-1]), False, 1.0), a0, b0) + [-off, 0]
        pen.line(seg, W_TICK, taper=(0.4, 0.4))
    # peeling skin: lifted edges drawn as curled marks, a tiny pale chip under a few
    for (x, y, sz) in ((-62, 30, 4.5), (-80, 58, 4), (-104, 92, 5), (-124, 116, 4), (-90, 78, 3)):
        x, y = T(A((x, y)))[0]
        ang = pen.rng.uniform(-30, 30) + 35
        th = np.linspace(0, 2 * np.pi, 6, endpoint=False) + math.radians(ang)
        rr = sz * pen.rng.uniform(0.6, 1.1, 6)
        fl = np.stack([x + rr * np.cos(th), y + rr * 0.5 * np.sin(th)], 1)
        F = blob(fl, pen.rng, 0.15, 0.3, 5)
        if pen.rng.uniform() < 0.35:
            pen.flat(F, SKIN_LIGHT, 0.9)
        pen.line(F[: len(F) // 2 + 2], W_FINE * 1.2, taper=(0.3, 0.3))
        kit.tick_at(pen, (x - sz * 0.3, y + sz * 0.9), ang + 10, sz * 1.2, W_FINE)
    kit.dots(pen, T(A((-160, 90), (-90, 50), (-70, 120), (-150, 130))), 18, r=(0.5, 0.9), min_dist=5)

def _beard(pen: Pen, e: Expr, jw) -> None:
    """Scruffy salt-crusted beard: a soft cream mass of grouped long wavy strands, sun-bleached gold at
    the tips, an irregular broken edge with stray hairs."""
    pen.reseed("beard")
    B = jw(BEARD)
    wind = np.clip((B[:, 1] - 150) / 170, 0, 1)
    B = B + np.stack([wind * 18, np.zeros(len(B))], 1)
    base = blob(B, pen.rng, 2.5, 1.4, 40)
    cx = -20

    def flow(p):
        return 92 - (p[0] - cx) * 0.18 - 14 * np.clip((p[1] - 150) / 150, 0, 1)
    C, valleys = kit.lobed(base, pen.rng, size=(10, 42), width=(60, 120), start=0.03, end=0.58, flow=flow,
                           hook=0.6, skip=0.5)
    pen.flat(C, CREAM)
    with pen.cv.clipped(path_d(C)):
        # gold-tinged tips (sun-bleached), and the shadow the moustache throws (restrained, lilac)
        pass
    pen.outline(C, W_CONTOUR, pieces=14, gap_p=0.3)
    for v in valleys:
        v = np.asarray(v)
        a = math.radians(flow(v) + 180)
        dv = np.array([math.cos(a), math.sin(a)])
        pen.line(A(v - dv * 1, v + dv * 14 + pen.rng.uniform(-3, 3, 2), v + dv * pen.rng.uniform(24, 40)),
                 W_TICK, taper=(0.1, 0.7))
    inner = offset_closed(base, 8)
    kit.strand_groups(pen, inner, 58, flow, (32, 70), (2, 4), 5.0, W_TICK, wave=8, min_dist=15)
    kit.form_lines(pen, inner, 30, flow, (10, 20), W_TICK * 0.9, min_dist=12, wave=6)
    kit.strays(pen, C, 18, lambda p: flow(p) + pen.rng.uniform(-30, 30), (16, 34), W_FINE * 1.15, 0.05, 0.58)
    # a uniform fine wispy fringe along the whole lower edge, a few strands sun-bleached gold
    kit.strays(pen, C, 170, lambda p: flow(p) + pen.rng.uniform(-30, 30), (8, 30), W_FINE, 0.03, 0.6, wave=9)
    kit.strays(pen, C, 30, lambda p: flow(p) + pen.rng.uniform(-25, 25), (10, 26), 1.6, 0.03, 0.6, wave=8,
               color=GOLD)
    kit.dots(pen, inner, 24, r=(0.8, 1.5), color="#fbf3df", min_dist=10, opacity=1.0)

def _mustache(pen: Pen, e: Expr, jw) -> None:
    """Salt-white moustache drooping over the lip: wavy strand groups, gold tips, a ragged edge.
    It lifts and spreads to clear a grin."""
    pen.reseed("mustache")
    M = MUSTACHE.copy()
    if e.mouth == "grin":
        M = M + np.stack([np.zeros(len(M)), -20 - 6 * np.cos((M[:, 0] + 50) / 60)], 1)
        M[:, 1] = np.where(M[:, 1] > 170, M[:, 1] - 6, M[:, 1])
        M[:, 0] = -50 + (M[:, 0] + 50) * 1.1
    elif e.mouth == "shock":
        M = M + [0, -26]
        M[:, 1] = np.where(M[:, 1] > 172, M[:, 1] - 6, M[:, 1])
        M[:, 0] = -50 + (M[:, 0] + 50) * 0.9
    elif e.mouth == "smirk":
        M = M + np.stack([np.zeros(len(M)), -np.clip((M[:, 0] + 20) / 80, 0, 1) * 9], 1)
    if e.chin_up:
        M = M + [0, -e.chin_up * 0.6]
    base = blob(M, pen.rng, 0.8, 1.0, 20)

    def flow(p):
        return 90 + (p[0] + 55) * -0.45
    C, _ = kit.lobed(base, pen.rng, size=(5, 16), width=(30, 60), start=0.6, end=0.97, flow=flow, hook=0.6,
                     skip=0.5)
    pen.flat(C, CREAM)
    pen.outline(C, W_FEATURE, pieces=5, gap_p=0.15)
    inner = offset_closed(base, 3)
    kit.strand_groups(pen, inner, 14, flow, (16, 32), (2, 3), 4.0, W_TICK, wave=6, min_dist=11)
    kit.strays(pen, C, 50, lambda p: flow(p) + pen.rng.uniform(-20, 20), (6, 18), W_FINE, 0.6, 0.97, wave=7)
    kit.strays(pen, C, 8, lambda p: flow(p) + 10, (8, 16), 1.5, 0.6, 0.97, color=GOLD)

def _open_mouth(pen: Pen, top, bot, rim_out=(5.0, 9.0)):
    """Lip rim (skin shade) and dark interior for an open mouth; returns the interior outline."""
    T = catmull_rom(top, False, 1.0)
    B = catmull_rom(bot, False, 1.0)
    mouth = np.vstack([T, B[::-1]])
    from toon.draw.ink import normals
    nb = normals(B)
    nb = nb if nb[len(nb) // 2, 1] > 0 else -nb
    prof = np.sin(np.linspace(0, math.pi, len(B))) * rim_out[1] + 1
    rim = np.vstack([T + [0, -rim_out[0]], (B + nb * prof[:, None])[::-1]])
    Cr = blob(rim, pen.rng, 0.4, 1.0, 15)
    pen.flat(Cr, SKIN_SHADE)
    Cm = blob(mouth, pen.rng, 0.3, 1.0, 15)
    pen.flat(Cm, DEEP)
    # lower lip: a lighter band and its under-crease
    lipline = B + nb * (prof * 0.55)[:, None]
    pen.line(lipline[len(B) // 5: -len(B) // 5], W_FINE * 1.3, taper=(0.4, 0.4))
    pen.line((B + nb * (prof + 3)[:, None])[len(B) // 4: -len(B) // 4], W_TICK, taper=(0.4, 0.4))
    return Cm, T, B


def _row_from(curve, depth: float, inset: float, sign: int):
    """Root and biting-edge curves for a tooth row hugging a mouth edge (sign +1 upper, -1 lower)."""
    C = np.asarray(curve, float)
    n = len(C)
    k = int(n * inset)
    C = C[k:n - k]
    prof = 0.55 + 0.45 * np.sin(np.linspace(0, math.pi, len(C)))
    root = C + np.stack([np.zeros(len(C)), -sign * 4.0 * np.ones(len(C))], 1)
    bite = C + np.stack([np.zeros(len(C)), sign * depth * prof], 1)
    return root, bite


def _mouth(pen: Pen, e: Expr, jw) -> None:
    pen.reseed("mouth")
    if e.mouth in ("closed", "smirk"):
        sm = 1.0 if e.mouth == "smirk" else 0.0
        lip = A((-100, 182), (-70, 184), (-40, 182 - sm * 6), (-12, 176 - sm * 14), (-30, 194), (-62, 200), (-94, 194))
        C = pen.shape(jw(lip), SKIN_SHADE, W_FEATURE * 0.9, jitter=0.4, pieces=2, gap_p=0.3)
        pen.split(C, jw(A((-90, 188), (-50, 186), (-46, 194), (-86, 196))), SKIN, jitter=0.4)
        pen.line(jw(A((-106, 182), (-70, 185), (-38, 182 - sm * 6), (-6, 172 - sm * 16))), W_FEATURE * 1.1,
                 taper=(0.3, 0.3))
        pen.line(jw(A((-82, 208), (-62, 211), (-44, 208))), W_TICK, taper=(0.4, 0.4))
        if sm:
            # the near corner hooks up out from under the mustache into the cheek
            pen.line(A((52, 168), (70, 156), (80, 138)), W_FEATURE, taper=(0.2, 0.6))
            pen.line(A((70, 172), (86, 160), (92, 142)), W_WRINKLE * 0.9, taper=(0.4, 0.5))
            pen.line(A((60, 112), (76, 126), (90, 132)), W_WRINKLE, taper=(0.4, 0.5))
        return
    if e.mouth == "grin":
        # wide open grin: corners pulled past the mustache, every tooth drawn, gums, gap, gold tooth
        L, R = A(-174, 164), A(76, 146)
        top = A(L, (-128, 166), (-60, 162), (10, 158), R)
        bot = jw(A(L, (-128, 200), (-60, 218), (10, 204), R))
        Cm, Tm, Bm = _open_mouth(pen, top, bot)
        with pen.cv.clipped(path_d(Cm)):
            pen.cv.fill(path_d(blob(jw(A((-110, 214), (-80, 200), (-30, 198), (10, 210), (-40, 222))), pen.rng, 0.3)),
                        SKIN_SHADE)
            ut, ub = _row_from(Tm, 24, 0.03, 1)
            kit.teeth_row(pen, ut, ub, 11, CREAM, W_TICK, gap_at=(6,), gold_at=(4,), gold=GOLD, gum=SKIN_SHADE,
                          gum_depth=0.25, shade=LILAC)
            lt, lb = _row_from(Bm, 17, 0.1, -1)
            lt, lb = lt + [0, 0], lb
            kit.teeth_row(pen, lt, lb, 10, CREAM, W_TICK, gap_at=(3,), shade=LILAC)
        pen.outline(Cm, W_FEATURE * 1.1, pieces=3, gap_p=0.0)
        # cheeks bunch at the corners
        pen.line(A((-182, 150), (-186, 166), (-178, 182)), W_WRINKLE, taper=(0.4, 0.4))
        pen.line(A((80, 138), (88, 152), (84, 168)), W_WRINKLE, taper=(0.4, 0.4))
        _glint(pen, A(-74, 162), 6.0)
        return
    if e.mouth == "shock":
        L, R = A(-122, 184), A(14, 180)
        top = A(L, (-92, 174), (-54, 171), (-18, 175), R)
        bot = jw(A(L, (-108, 196), (-60, 214), (-12, 198), R))
        Cm, Tm, Bm = _open_mouth(pen, top, bot, (4, 10))
        with pen.cv.clipped(path_d(Cm)):
            ut, ub = _row_from(Tm, 15, 0.06, 1)
            kit.teeth_row(pen, ut, ub, 8, CREAM, W_TICK, gap_at=(5,), gold_at=(3,), gold=GOLD, gum=SKIN_SHADE,
                          gum_depth=0.2, shade=LILAC)
            tg = jw(A((-108, 214), (-88, 192), (-56, 186), (-22, 192), (-6, 212), (-56, 226)))
            T = blob(tg, pen.rng, 0.4, 1.0, 12)
            pen.flat(T, SKIN)
            pen.split(T, jw(A((-120, 170), (10, 170), (10, 196), (-120, 198))), SKIN_SHADE)
            pen.outline(T, W_TICK, pieces=2, gap_p=0.3)
            pen.line(jw(A((-56, 196), (-54, 206), (-56, 216))), W_TICK, taper=(0.4, 0.5))
            lt, lb = _row_from(Bm, 14, 0.12, -1)
            kit.teeth_row(pen, lt, lb, 8, CREAM, W_TICK, gap_at=(2,), shade=LILAC)
        pen.outline(Cm, W_FEATURE * 1.15, pieces=3, gap_p=0.0)
        return


def _glint(pen: Pen, c, r: float) -> None:
    c = np.asarray(c, float)
    star = []
    for k in range(8):
        a = k * math.pi / 4
        rr = r if k % 2 == 0 else r * 0.28
        star.append(c + rr * np.array([math.cos(a), math.sin(a)]))
    pen.cv.fill(path_d(np.asarray(star)), "#fff6ea")


def _shock_extras(pen: Pen, e: Expr, jw) -> None:
    """Shock only: cheeks stretched from the mouth corners, and sweat / spray beads flying off."""
    pen.reseed("shockextras")
    for pts in (A((24, 150), (52, 118), (84, 92), (108, 74)), A((40, 164), (72, 136), (104, 114)),
                A((-150, 150), (-160, 118), (-166, 90))):
        pen.broken(pts, W_WRINKLE, pieces=2, gap=0.12, taper=(0.3, 0.45))
    for (x, y, r, ang) in ((292, -128, 7, -30), (306, -70, 5.5, -10), (262, 10, 6, 20), (-212, -60, 6.5, 200),
                           (-226, -6, 5, 175), (-232, -110, 4.5, 215), (300, -180, 4, -50)):
        a = math.radians(ang)
        d = np.array([math.cos(a), math.sin(a)])
        n = np.array([-d[1], d[0]])
        c = A(x, y)
        # a teardrop pointing back where it came from, a pale highlight, two motion ticks behind it
        drop = [c + d * r * 1.1 * math.cos(t) + n * r * math.sin(t) for t in np.linspace(-math.pi / 2, math.pi / 2, 7)]
        drop = np.vstack([drop, [c - d * r * 2.4]])
        C = blob(drop, pen.rng, 0.1, 0.3, 4)
        pen.flat(C, LILAC)
        pen.outline(C, W_TICK * 0.9, pieces=1, gap_p=0)
        pen.flat(blob(np.array([c + d * r * 0.3 + n * r * 0.35 + r * 0.25 * np.array([math.cos(t), math.sin(t)])
                                for t in np.linspace(0, 6.28, 6, endpoint=False)]), pen.rng, 0, 0.3), "#fff6ea")
        for k in (-1, 1):
            base = c - d * r * (3.4 + pen.rng.uniform(0, 1)) + n * k * r * 0.6
            pen.line(A(base, base - d * r * pen.rng.uniform(1.6, 2.6)), W_FINE * 1.2, taper=(0.3, 0.5))


def _forelocks(pen: Pen, e: Expr) -> None:
    """A few stray wisps lying across the sunburnt dome."""
    pen.reseed("forelocks")
    up = e.hair_up
    for root, tip in ((A(-40, -182), A(-8, -168)), (A(30, -184), A(66, -176)), (A(-100, -170), A(-82, -150)),
                      (A(90, -176), A(118, -160))):
        tip = tip + [0, -26 * up]
        mid = lerp(root, tip, 0.5) + [0, -5 - 6 * up]
        pen.line(A(root, mid, tip), W_TICK, taper=(0.2, 0.8))
        pen.line(A(root + [3, 1], mid + [4, 3], tip + [6, 4]), W_FINE, taper=(0.2, 0.8))


# ============================================================================ body

HAND_SCALE = 3.0
B_CONTOUR = 3.0
B_FEATURE = 2.2
B_TICK = 1.4
B_FINE = 0.75

UPPER_ARM = 330.0
FOREARM = 315.0
NECK_BASE = (14.0, -760.0)       # torso-local: where the head's NECK_PIVOT sits
SHOULDER_NEAR = (205.0, -665.0)  # torso-local
SHOULDER_FAR = (-175.0, -655.0)
HIP_NEAR = (95.0, 40.0)          # torso-local
HIP_FAR = (-75.0, 34.0)
GRIP_Y = 118.0                   # hand-local: where the oar crosses a gripping fist


def _stripes(pen: Pen, base, xs, y0, y1, color=COBALT, w=3.0, sway=6.0, gaps=0.15):
    """Faded pinstripes on cloth, wavy with the folds and broken where the cloth creases."""
    with pen.cv.clipped(path_d(base)):
        for x in xs:
            ys = np.linspace(y0, y1, 9)
            pts = np.stack([x + sway * np.sin(ys / 90 + x) + pen.rng.normal(0, 1.2, len(ys)), ys], 1)
            C = catmull_rom(pts, False, 2.0)
            n = int(pen.rng.integers(2, 4))
            cuts = np.r_[0, np.sort(pen.rng.uniform(0.1, 0.9, n - 1)), 1]
            for a, b in zip(cuts[:-1], cuts[1:]):
                if b - a > gaps:
                    seg = sub_curve(C, a + gaps * 0.3, b - gaps * 0.3)
                    from toon.draw.ink import stroke as _st
                    pen.cv.fill(_st(seg, w, pen.rng, taper=(0.1, 0.1), swell=0.3, wobble=0.6), color, 0.85)


def _plaid(pen: Pen, base, box, step: float = 64.0, sway: float = 5.0) -> None:
    """Cloth plaid drawn as marks: broken cobalt bands both ways, thin cream lines between, a weave tick
    here and there. Clipped to the cloth shape."""
    from toon.draw.ink import stroke as _st
    x0, y0, x1, y1 = box
    with pen.cv.clipped(path_d(base)):
        for x in np.arange(x0, x1, step):
            for off, w, col, op in ((0, 6.0, COBALT, 0.8), (step * 0.5, 1.8, CREAM, 0.9)):
                ys = np.linspace(y0, y1, 10)
                pts = np.stack([x + off + sway * np.sin(ys / 80 + x) + pen.rng.normal(0, 1.0, len(ys)), ys], 1)
                Cc = catmull_rom(pts, False, 3.0)
                cuts = np.r_[0, np.sort(pen.rng.uniform(0.05, 0.95, 4)), 1]
                for a, b in zip(cuts[:-1], cuts[1:]):
                    if b - a > 0.06:
                        pen.cv.fill(_st(sub_curve(Cc, a + 0.012, b - 0.012), w, pen.rng, taper=(0.05, 0.05),
                                        swell=0.15, wobble=0.6), col, op)
        for y in np.arange(y0, y1, step):
            for off, w, col, op in ((0, 6.0, COBALT, 0.8), (step * 0.5, 1.8, CREAM, 0.9)):
                xs = np.linspace(x0, x1, 10)
                pts = np.stack([xs, y + off + sway * np.sin(xs / 90 + y) + pen.rng.normal(0, 1.0, len(xs))], 1)
                Cc = catmull_rom(pts, False, 3.0)
                cuts = np.r_[0, np.sort(pen.rng.uniform(0.05, 0.95, 4)), 1]
                for a, b in zip(cuts[:-1], cuts[1:]):
                    if b - a > 0.06:
                        pen.cv.fill(_st(sub_curve(Cc, a + 0.012, b - 0.012), w, pen.rng, taper=(0.05, 0.05),
                                        swell=0.15, wobble=0.6), col, op)


def draw_torso(scale: float = BODY_SCALE, back: bool = False) -> Canvas:
    """Open, wind-blown striped shirt over a lanky chest, neck, rope belt and the top of the trousers.
    Pivot: the waist (0, 0); the shirt goes up to the shoulders at y ~ -700."""
    cv = Canvas((-300, -860, 420, 120), scale=scale, pad=8)
    pen = Pen(cv, "captain", "torso_back" if back else "torso")
    # trouser seat (cobalt) under the belt
    pen.reseed("seat")
    seat = pen.shape(A((-175, -30), (240, -40), (250, 60), (120, 100), (-20, 95), (-170, 70)), COBALT, B_CONTOUR)
    pen.split(seat, A((-200, -40), (-60, -40), (-30, 120), (-200, 120)), DEEP, opacity=0.8)
    pen.line(A((40, 0), (46, 50), (40, 95)), B_FEATURE, taper=(0.3, 0.4))
    # neck: a scrawny sunburnt column with tendons and wrinkle ticks
    pen.reseed("neck")
    neck = pen.shape(A((-48, -840), (78, -842), (88, -760), (70, -700), (-30, -700), (-58, -770)), SKIN, B_CONTOUR)
    pen.split(neck, A((-80, -860), (0, -860), (-10, -690), (-80, -690)), SKIN_SHADE)
    if not back:
        for x in (-10, 30):
            pen.line(A((x, -830), (x + 8, -780), (x + 18, -720)), B_TICK, taper=(0.4, 0.4))
        for y in (-780, -760, -742):
            pen.broken(A((-40, y), (10, y + 6), (70, y)), B_TICK * 0.8, pieces=2, gap=0.2)
    # shirt body, flaring to screen right in the wind
    pen.reseed("shirt")
    if not back:
        # front, 3/4 to screen left: the wind from the left presses the shirt to the chest and billows the
        # back out to screen right, with the tail flapping
        S = A((-185, -688), (-115, -735), (-40, -748), (62, -748), (150, -728), (238, -684), (285, -610),
              (318, -500), (330, -380), (318, -260), (300, -150), (330, -80), (372, -40), (300, -14), (150, -6),
              (0, -10), (-140, -14), (-176, -48), (-160, -160), (-172, -300), (-196, -450), (-222, -580))
    else:
        # back: sloping shoulders, the shirt ballooning on the lee side
        S = A((-60, -770), (60, -772), (140, -742), (236, -690), (290, -620), (318, -500), (326, -380),
              (312, -250), (300, -150), (330, -80), (360, -40), (300, -14), (150, -6), (0, -10), (-140, -14),
              (-180, -48), (-170, -160), (-190, -300), (-212, -450), (-236, -600), (-180, -700), (-120, -744))
    base = blob(S, pen.rng, 2.0, 2.0, 60)
    C, valleys = kit.lobed(base, pen.rng, size=(24, 70), width=(50, 90), start=0.38, end=0.56,
                           flow=lambda p: 30, hook=0.5)
    pen.flat(C, LILAC)
    _plaid(pen, C, (-260, -800, 400, 40))
    # one restrained shade: cobalt, see-through, on the far side and under the blousing
    pen.split(C, A((-260, -720), (-125, -720), (-100, -420), (-135, -200), (-100, 0), (-260, 0)), COBALT, jitter=3,
              opacity=0.35)
    pen.split(C, A((-200, -60), (400, -70), (400, 10), (-200, 10)), COBALT, jitter=3, opacity=0.35)
    if not back:
        # open collar: a sunburnt, hairy chest
        chest = A((-50, -748), (80, -752), (78, -640), (46, -500), (20, -440), (-4, -500), (-34, -640))
        Ch = blob(chest, pen.rng, 1.0, 1.5, 25)
        pen.flat(Ch, SKIN)
        pen.split(Ch, A((-60, -760), (100, -760), (100, -712), (-60, -712)), SKIN_SHADE, opacity=0.7)  # beard shadow
        kit.strand_groups(pen, offset_closed(Ch, 6), 16, lambda p: 70 + (p[0] - 15) * 0.9, (16, 28), (2, 3), 4.0,
                          B_FINE * 1.3, wave=14, min_dist=14)
        kit.ticks(pen, Ch, 20, (5, 9), lambda p: 80 + (p[0] - 15), B_FINE * 1.2, spread=25, min_dist=8)
        pen.line(A((16, -700), (14, -620), (20, -540)), B_TICK, taper=(0.4, 0.4))  # breastbone
        pen.line(A((-30, -690), (0, -676), (40, -682)), B_TICK, taper=(0.4, 0.4))
        # collar flaps folded open and lifting in the wind
        for name, pts in (("near", A((76, -752), (170, -772), (226, -730), (140, -640), (44, -500), (76, -640))),
                          ("far", A((-50, -748), (-132, -746), (-160, -700), (-96, -640), (14, -496), (-34, -640)))):
            pen.reseed("collar", name)
            Cc = pen.shape(pts, LILAC, B_CONTOUR, jitter=1.0, pieces=3)
            _plaid(pen, Cc, (-200, -800, 260, -480), step=50)
            pen.split(Cc, A((-200, -700), (260, -700), (260, -480), (-200, -480)), COBALT, opacity=0.35)
            pen.line(lerp(pts[1], pts[3], np.linspace(0.1, 0.9, 4)[:, None]) + pen.rng.uniform(-2, 2, (4, 2)),
                     B_TICK, taper=(0.3, 0.3))
        pen.reseed("buttons")
        for y in (-400, -290, -180):
            c = A(56, y)
            ring = np.array([c + 9 * np.array([math.cos(t), math.sin(t) * 0.8]) for t in np.linspace(0, 6.28, 12)])
            pen.shape(ring, CREAM, B_TICK, jitter=0.3, pieces=1, gap_p=0)
            kit.dots(pen, A(c + [-3, -1], c + [-1, -1], c + [-1, 1], c + [-3, 1]), 1, r=(1.0, 1.3), color=INK,
                     min_dist=0, opacity=1)
        pen.broken(A((26, -470), (40, -360), (46, -240), (36, -40)), B_FEATURE, pieces=3, gap=0.05)  # placket
    else:
        pen.broken(A((-190, -640), (0, -660), (250, -640)), B_FEATURE, pieces=3, gap=0.05)  # yoke seam
        Cb = pen.shape(A((-70, -780), (80, -782), (120, -730), (-110, -726)), LILAC, B_CONTOUR, jitter=0.8)
        pen.split(Cb, A((-200, -750), (200, -750), (200, -700), (-200, -700)), COBALT, opacity=0.35)
    pen.outline(C, B_CONTOUR, pieces=10, gap_p=0.08)
    # tension folds: short curved marks pulled from the pressed front toward the billowing back
    pen.reseed("folds")
    kit.form_lines(pen, offset_closed(base, 20), 26, lambda p: -8 + (p[1] + 380) * 0.04, (22, 46), B_FEATURE * 0.85,
                   min_dist=40, wave=6, break_p=0.4)
    for v in valleys:
        v = np.asarray(v)
        pen.line(A(v, v + [-18, -22], v + [-40, -56]), B_TICK, taper=(0.1, 0.8))
    # a patch with running stitches on the flank
    pen.reseed("patch")
    P = pen.shape(A((170, -360), (235, -372), (242, -296), (176, -286)), CREAM, B_FEATURE, jitter=0.8)
    kit.dash_row(pen, offset_closed(P, -6)[::4], 16, (5, 7), 90, B_TICK, jitter=0.3, spread=8)
    # rope belt with a knot and dangling ends
    pen.reseed("belt")
    belt = A((-180, -30), (-60, -14), (60, -18), (170, -32), (250, -46))
    kit.rope_turns(pen, belt, width=26, pitch=14, w=B_TICK, fill=GOLD)
    with pen.cv.clipped(path_d(np.vstack([belt + [0, -13], (belt + [0, 13])[::-1]]))):
        pen.cv.fill(path_d(A((-200, -10), (260, -40), (260, 20), (-200, 20))), SKIN_SHADE, 0.6)
    if not back:
        knot = pen.shape(A((40, -44), (78, -48), (86, -10), (46, 2)), GOLD, B_FEATURE, jitter=0.8)
        kit.rope_turns(pen, A((52, -4), (40, 40), (48, 90)), width=18, pitch=11, w=B_TICK, fill=GOLD)
        kit.rope_turns(pen, A((74, -4), (96, 34), (120, 70)), width=18, pitch=11, w=B_TICK, fill=GOLD)
        for end in (A(48, 92), A(120, 72)):
            kit.fur_edge(pen, np.array([end + [-8, -3], end + [8, -3], end + [8, 6], end + [-8, 6]]), 5, (6, 10), B_FINE)
        _ = knot
    return cv


def draw_yoke(scale: float = BODY_SCALE) -> Canvas:
    """The shirt over the near shoulder, as its own part so a shrug lifts the cloth with the arm.
    Pivot: the near shoulder joint (0, 0), drawn in torso orientation; it sits over the sleeve top and
    fades into the shirt below (no ink along its lower edge)."""
    cv = Canvas((-70, -110, 120, 110), scale=scale, pad=8)
    pen = Pen(cv, "captain", "yoke")
    Y = A((-40, -80), (10, -82), (48, -62), (84, -24), (100, 24), (96, 70), (60, 92), (0, 86), (-40, 60), (-56, 0))
    C = blob(Y, pen.rng, 1.2, 1.5, 40)
    pen.flat(C, LILAC)
    _plaid(pen, C, (-120, -120, 140, 120), step=64)
    # ink only along the shoulder line and the outer edge (top-left round to the armhole)
    pen.line(sub_curve(np.vstack([C, C[:1]]), 0.0, 0.48), B_CONTOUR, taper=(0.15, 0.25))
    # the armhole seam and a couple of pull folds
    pen.broken(A((60, -46), (82, 6), (78, 60)), B_FEATURE * 0.85, pieces=2, gap=0.1)
    pen.line(A((10, -50), (30, -20), (40, 10)), B_TICK, taper=(0.4, 0.5))
    pen.line(A((-20, -40), (-6, -10), (0, 20)), B_TICK, taper=(0.4, 0.5))
    return cv


def draw_upper_arm(near: bool, scale: float = BODY_SCALE) -> Canvas:
    """Sleeve from the shoulder (pivot 0,0) down to a rolled cuff at the elbow (0, UPPER_ARM)."""
    cv = Canvas((-90, -60, 90, UPPER_ARM + 50), scale=scale, pad=8)
    pen = Pen(cv, "captain", "upper_arm", "near" if near else "far")
    L = UPPER_ARM
    S = A((-62, -40), (0, -58), (64, -36), (70, 60), (60, 180), (54, L - 40), (-50, L - 40), (-58, 180), (-66, 60))
    C = pen.shape(S, LILAC, B_CONTOUR, jitter=1.4, pieces=3)
    _plaid(pen, C, (-100, -70, 100, L), step=52)
    pen.split(C, A((-90, -70), (-10, -70), (-30, L), (-90, L)) if near else A((-90, -70), (40, -70), (30, L), (-90, L)),
              COBALT, jitter=2, opacity=0.35)
    for pts in (A((-20, 60), (-10, 130), (-24, 200)), A((30, 150), (40, 210), (34, 250)), A((-40, 230), (-20, 260), (-30, L - 44))):
        pen.line(pts, B_FEATURE * 0.9, taper=(0.4, 0.5))
    # rolled cuff: a fat band with its own folds and stitch dashes
    # rolled cuff: two fat turns of cloth, each with its own top edge, so the roll has thickness
    for k, (y0, y1) in enumerate(((L - 58, L - 8), (L - 14, L + 34))):
        cuff = A((-68, y0 + 6), (0, y0), (70, y0 + 6), (76, (y0 + y1) / 2), (66, y1), (0, y1 + 6), (-66, y1),
                 (-76, (y0 + y1) / 2))
        Cc = pen.shape(cuff, LILAC, B_CONTOUR, jitter=1.0, pieces=3)
        _plaid(pen, Cc, (-100, y0 - 10, 100, y1 + 10), step=40)
        pen.split(Cc, A((-90, (y0 + y1) / 2 + 6), (90, (y0 + y1) / 2 + 6), (90, y1 + 20), (-90, y1 + 20)), COBALT,
                  opacity=0.4)
        pen.line(A((-64, y0 + 14), (0, y0 + 9), (66, y0 + 14)), B_TICK, taper=(0.2, 0.2))
    for x in (-30, 10, 44):
        pen.line(A((x, L - 50), (x + 4, L - 34), (x - 2, L - 16)), B_TICK, taper=(0.4, 0.4))
    return cv


def draw_forearm(near: bool, scale: float = BODY_SCALE) -> Canvas:
    """Bare sunburnt forearm from the elbow (pivot 0,0) to the wrist (0, FOREARM), with hair ticks."""
    cv = Canvas((-70, -30, 70, FOREARM + 30), scale=scale, pad=8)
    pen = Pen(cv, "captain", "forearm", "near" if near else "far")
    L = FOREARM
    fill, shade = (SKIN, SKIN_SHADE)
    S = A((-46, -20), (10, -26), (50, -10), (54, 60), (40, 160), (30, L - 20), (28, L + 10), (-28, L + 10),
          (-30, L - 30), (-44, 140), (-54, 50))
    C = blob(S, pen.rng, 1.2, 1.5, 40)
    pen.flat(C, fill if near else shade)
    if near:
        pen.split(C, A((-80, -40), (-14, -40), (-22, 160), (-14, L + 20), (-80, L + 20)), SKIN_SHADE, jitter=1.5)
        pen.split(C, A((26, 10), (50, 20), (46, 120), (30, 140)), SKIN_LIGHT, jitter=1.0)
    else:
        pen.split(C, A((20, -40), (80, -40), (80, L + 20), (24, L + 20)), SKIN, jitter=1.5)
    pen.outline(C, B_CONTOUR, pieces=3, gap_p=0.1)
    # muscle line, wrist creases, a vein, then arm hair as short ticks running toward the wrist
    pen.line(A((-20, 30), (-6, 90), (-14, 150)), B_FEATURE * 0.85, taper=(0.4, 0.5))
    pen.line(A((14, 160), (6, 220), (12, 270)), B_TICK, taper=(0.4, 0.5))
    for y in (L - 12, L - 2):
        pen.broken(A((-24, y), (0, y + 3), (24, y)), B_TICK, pieces=2, gap=0.2)
    kit.strands(pen, offset_closed(C, 6), 46, lambda p: 92 + p[0] * 0.3, (8, 14), B_FINE * 1.3, curl=0.3, min_dist=10)
    kit.dots(pen, offset_closed(C, 8), 14, r=(1.0, 2.0), color=SKIN_SHADE if near else SKIN, min_dist=14, opacity=1)
    return cv


def _palm_back(pen: Pen, pts, fill, lit: bool):
    C = pen.shape(pts, fill, B_CONTOUR * 0.9, jitter=0.8, pieces=3, gap_p=0.05)
    return C


def _hand_back(pen: Pen, sgn: int, knuckles, ky: float, fill: str, light: str, near: bool) -> np.ndarray:
    """Back of a big hand with structure: a narrow wrist with the wrist-bone bump on the little-finger
    side, flaring to a slanted knuckle line with one bump per finger, tendons fanning to each knuckle,
    a vein, hair ticks."""
    xs = sorted(knuckles)
    pts = [(-30, 2), (30, -2), (44, 12), (42, 24), (60, 50)]  # little-finger side carries the wrist bone
    for k, x in enumerate(reversed(xs)):
        y = ky + (x + 50) * -0.06  # the knuckle line slants: index knuckle higher than the little finger's
        pts += [(x + 14, y - 2), (x, y + 7), (x - 14, y - 2)]
    pts += [(-66, ky - 18), (-56, 40), (-40, 14)]
    P = A(*pts) * [sgn, 1]
    C = pen.shape(P, fill, B_CONTOUR * 0.9, jitter=0.5, pieces=3, gap_p=0.05)
    pen.split(C, A((14, -10), (80, -10), (80, ky + 20), (34, ky + 20)) * [sgn, 1], light, jitter=1.0)
    # tendons fan from the wrist to each knuckle
    for x in xs:
        y = ky + (x + 50) * -0.06
        pen.line(A((x * 0.25 * sgn, 16), (x * 0.65 * sgn, ky * 0.55), (x * sgn, y - 6)), B_FINE * 1.35,
                 taper=(0.5, 0.5))
    # knuckle bumps: a short arc over each, with crease ticks
    for x in xs:
        y = ky + (x + 50) * -0.06
        pen.line(A(((x - 11) * sgn, y - 4), (x * sgn, y - 10), ((x + 11) * sgn, y - 4)), B_TICK, taper=(0.35, 0.35))
    pen.line(A((44 * sgn, 10), (50 * sgn, 18), (44 * sgn, 26)), B_TICK, taper=(0.4, 0.4))  # wrist bone
    pen.line(A((-20 * sgn, 30), (-10 * sgn, 48), (-22 * sgn, 64), (-14 * sgn, 76)), B_FINE * 1.2, taper=(0.4, 0.5))
    kit.strands(pen, offset_closed(C, 10), 12, 95, (6, 10), B_FINE * 1.2, curl=0.3, min_dist=10)
    return C


def draw_hand(near: bool, pose: str, scale: float = HAND_SCALE) -> Canvas:
    """A big knuckly hand. Pivot: the wrist (0, 0); the hand points down +y.

    pose 'grip': a fist round the oar, seen from the back; the oar crosses at y = GRIP_Y along x.
    pose 'open': flung open, fingers splayed, seen from the back (nails, knuckle bumps).
    near=True is the lit hand (skin with light), near=False the shaded one."""
    cv = Canvas((-150, -30, 150, 250), scale=scale, pad=8)
    pen = Pen(cv, "captain", "hand", pose, "near" if near else "far")
    fill = SKIN if near else SKIN_SHADE
    light = SKIN_LIGHT if near else SKIN
    nailc = SKIN_SHADE if near else "#9e3d37"
    sgn = 1 if near else -1  # thumb side: the near (right) hand has its thumb on the left in back view
    if pose == "grip":
        # thumb behind first (wraps around the near side of the pole)
        pen.reseed("thumb")
        kit.finger(pen, A((-54 * sgn, 50), (-70 * sgn, 92), (-64 * sgn, GRIP_Y + 8), (-44 * sgn, GRIP_Y + 22)),
                   [40, 34, 30, 26], fill, B_CONTOUR * 0.85, nail=True, nail_color=nailc)
        C = _hand_back(pen, sgn, [-46, -16, 14, 44], 92, fill, light, near)
        # four fingers wrapped over the pole: knuckle bumps, padded middle segments, nails curling under
        xs = [-46, -16, 14, 44]
        wds = [30, 32, 31, 27]
        for i, (x, wd) in enumerate(zip(xs, wds)):
            pen.reseed("finger", i)
            x = x * sgn
            top = 84 + abs(i - 1.3) * 3
            kit.finger(pen, A((x, top), (x + 2 * sgn, GRIP_Y - 6), (x + 3 * sgn, GRIP_Y + 26), (x + 1 * sgn, GRIP_Y + 40)),
                       [wd, wd * 0.98, wd * 0.9, wd * 0.82], fill, B_CONTOUR * 0.85, nail=True, nail_color=nailc,
                       shade=SKIN_SHADE if near else None, shade_side=-sgn)
            kit.knuckle_ticks(pen, A(x, top + 8), A(0, 1), wd, B_FINE * 1.3, n=2)
        # ring on the third finger
        pen.reseed("ring")
        x = xs[2] * sgn
        band = A((x - 15, GRIP_Y - 30), (x + 15, GRIP_Y - 30), (x + 15, GRIP_Y - 21), (x - 15, GRIP_Y - 21))
        pen.shape(band, GOLD, B_TICK, jitter=0.2, pieces=1, gap_p=0)
        _glint(pen, A(x + 8, GRIP_Y - 26), 3.5)
    else:
        # flung open: fingers fan out from the knuckle line and bend back a little (hyperextended)
        fingers = [(-44, -34, 96, 36), (-14, -11, 110, 38), (17, 11, 105, 37), (47, 33, 86, 32)]
        for i, (x0, a0, ln, wd) in enumerate(fingers):
            pen.reseed("ofinger", i)
            a = math.radians(a0 * sgn)
            d = np.array([math.sin(a), math.cos(a)])
            base = A(x0 * sgn, 96)
            j1 = base + d * ln * 0.42
            d2 = rot(-7 * sgn * np.sign(a0 or 1)) @ d
            j2 = j1 + d2 * ln * 0.32
            d3 = rot(-6 * sgn * np.sign(a0 or 1)) @ d2
            j3 = j2 + d3 * ln * 0.26
            kit.finger(pen, np.vstack([base, j1, j2, j3]), [wd, wd * 0.96, wd * 0.9, wd * 0.84], fill,
                       B_CONTOUR * 0.85, nail=True, nail_color=nailc, shade=SKIN_SHADE if near else None,
                       shade_side=-sgn)
        pen.reseed("othumb")
        kit.finger(pen, A((-46 * sgn, 50), (-84 * sgn, 70), (-108 * sgn, 82), (-124 * sgn, 90)), [46, 40, 36, 32], fill,
                   B_CONTOUR * 0.85, nail=True, nail_color=nailc)
        pen.reseed("oback")
        C = _hand_back(pen, sgn, [f[0] for f in fingers], 100, fill, light, near)
        pen.reseed("ring")
        x = 16 * sgn
        a = math.radians(7 * sgn)
        rc = A(x, 96) + np.array([math.sin(a), math.cos(a)]) * 40
        ring = np.array([rc + rot(7 * sgn) @ np.array([dx, dy]) for dx, dy in ((-17, -5), (17, -5), (17, 5), (-17, 5))])
        pen.shape(ring, GOLD, B_TICK, jitter=0.2, pieces=1, gap_p=0)
    # wrist crease where the forearm joins
    pen.reseed("wrist")
    pen.broken(A((-36, 10), (0, 16), (34, 8)), B_TICK, pieces=2, gap=0.2)
    return cv


def draw_leg(near: bool, scale: float = BODY_SCALE) -> Canvas:
    """Trouser leg rolled to mid-shin, bare shin and a bare foot pointing screen-left.
    Pivot: the hip joint (0, 0); the sole is at y ~ 880."""
    cv = Canvas((-260, -20, 120, 920), scale=scale, pad=8)
    pen = Pen(cv, "captain", "leg", "near" if near else "far")
    # foot first, the shin sits on top of it
    pen.reseed("foot")
    foot = A((-30, 800), (30, 806), (44, 860), (30, 892), (-80, 896), (-190, 892), (-236, 880), (-240, 858),
             (-200, 842), (-120, 830), (-60, 810))
    Cf = pen.shape(foot, SKIN if near else SKIN_SHADE, B_CONTOUR, jitter=1.0, pieces=3)
    pen.split(Cf, A((-260, 876), (60, 870), (60, 920), (-260, 920)), SKIN_SHADE if near else "#9e3d37")
    if near:
        pen.split(Cf, A((-140, 826), (-60, 806), (-40, 830), (-120, 846)), SKIN_LIGHT, jitter=0.6)
    # toes as small padded bumps along the front, each with a short nail
    for i, (x, y, r) in enumerate(((-226, 866, 17), (-198, 860, 13), (-176, 858, 12), (-156, 858, 11), (-138, 860, 10))):
        pen.reseed("toe", i)
        ring = np.array([[x + r * 1.1 * math.cos(t), y + r * 0.9 * math.sin(t)] for t in np.linspace(math.pi, 2 * math.pi, 7)])
        pen.line(ring, B_TICK, taper=(0.3, 0.3))
        nail = np.array([[x - 3 + r * 0.45 * math.cos(t), y - r * 0.25 + r * 0.3 * math.sin(t)] for t in np.linspace(0, 6.28, 9)])
        pen.flat(catmull_rom(nail, True, 0.5), SKIN_SHADE if near else "#9e3d37")
        pen.line(nail[:5], B_FINE, taper=(0.3, 0.3))
    pen.line(A((-20, 840), (-6, 850), (8, 842)), B_TICK, taper=(0.4, 0.4))  # ankle bone
    kit.ticks(pen, A((-180, 830), (-40, 812), (-40, 860), (-180, 860)), 10, (4, 8), 10, B_FINE * 1.2)
    # shin
    pen.reseed("shin")
    shin = A((-36, 540), (36, 540), (34, 700), (26, 812), (-30, 816), (-40, 700))
    Cs = pen.shape(shin, SKIN if near else SKIN_SHADE, B_CONTOUR, jitter=1.0, pieces=2)
    pen.split(Cs, A((-60, 520), (-4, 520), (-10, 830), (-60, 830)), SKIN_SHADE if near else "#9e3d37")
    kit.strands(pen, Cs, 20, 95, (8, 13), B_FINE * 1.3, curl=0.3, min_dist=12)
    # trouser leg, cobalt, with a patch and a fat rolled cuff
    pen.reseed("trouser")
    T = A((-80, -10), (80, -10), (90, 150), (70, 350), (62, 520), (-62, 524), (-70, 350), (-86, 150))
    C = blob(T, pen.rng, 1.5, 2.0, 60)
    pen.flat(C, COBALT)
    pen.split(C, A((-120, -20), (-50, -20), (-44, 300), (-52, 560), (-120, 560)) if near else
              A((-120, -20), (-10, -20), (-20, 560), (-120, 560)), DEEP, jitter=2.0, opacity=0.55)
    pen.outline(C, B_CONTOUR, pieces=4, gap_p=0.08)
    for pts in (A((20, 60), (30, 160), (22, 240)), A((-30, 300), (-20, 380), (-30, 460)), A((40, 380), (48, 440), (40, 500))):
        pen.line(pts, B_FEATURE * 0.9, taper=(0.4, 0.5))
    kit.weave(pen, C, step=20, w=B_FINE, length=4.0, keep=0.3, angle=20)
    if near:
        P = pen.shape(A((10, 200), (64, 196), (66, 262), (14, 266)), LILAC, B_FEATURE, jitter=0.8)
        kit.dash_row(pen, offset_closed(P, -6)[::4], 14, (5, 7), 90, B_TICK, jitter=0.3, spread=8)
        _ = P
    cuff = A((-68, 500), (68, 496), (74, 560), (-72, 566))
    Cc = pen.shape(cuff, COBALT, B_CONTOUR, jitter=1.0, pieces=2)
    pen.split(Cc, A((-90, 530), (90, 526), (90, 600), (-90, 600)), DEEP, opacity=0.85)
    pen.line(A((-66, 530), (0, 532), (70, 528)), B_FEATURE, taper=(0.2, 0.2))
    kit.fur_edge(pen, Cc, 10, (5, 9), B_FINE * 1.2, start=0.45, end=0.95)
    return cv


def draw_oar(scale: float = BODY_SCALE) -> Canvas:
    """The long steering oar. Pivot (0, 0) is where the near hand grips; the pole runs along +y down
    to the blade, and up (-y) to the handle end. Grain ticks, a lashed grip, a worn blade."""
    top, bot = -230.0, 1700.0
    cv = Canvas((-80, top - 20, 80, bot + 30), scale=scale, pad=8)
    pen = Pen(cv, "oar")
    pen.reseed("pole")
    r = 17.0
    pole = A((-r, top + 10), (0, top - 4), (r, top + 10), (r * 1.05, 600), (r * 0.95, bot - 300), (-r * 0.95, bot - 300),
             (-r * 1.05, 600))
    C = pen.shape(pole, "#c98a4a" if False else GOLD, B_CONTOUR, jitter=0.6, pieces=8)
    pen.split(C, A((-40, top - 30), (-4, top - 30), (-6, bot), (-40, bot)), SKIN_SHADE, opacity=0.9)
    pen.split(C, A((8, top), (14, top), (14, bot), (8, bot)), CREAM, opacity=0.8)
    kit.wood_grain(pen, offset_closed(C, 3), 90, 90, (14, 40), B_TICK, knots=3)
    # blade
    pen.reseed("blade")
    bl = A((-r, bot - 320), (r, bot - 320), (60, bot - 200), (64, bot), (0, bot + 20), (-60, bot), (-58, bot - 200))
    Cb = pen.shape(bl, GOLD, B_CONTOUR, jitter=1.2, pieces=4)
    pen.split(Cb, A((-80, bot - 340), (-2, bot - 340), (-6, bot + 40), (-80, bot + 40)), SKIN_SHADE, opacity=0.9)
    kit.wood_grain(pen, offset_closed(Cb, 6), 92, 40, (14, 40), B_TICK, knots=1)
    pen.line(A((0, bot - 300), (0, bot - 120), (2, bot)), B_FEATURE, taper=(0.3, 0.3))
    for y in (bot - 120, bot - 40):
        kit.cracks(pen, A(40, y), 200, 60, B_TICK, branches=1)
    # rope lashing where the oar sits in its crutch, and a wrapped grip near the handle end
    pen.reseed("lash")
    for y0, n in ((520, 7), (-200, 3)):
        for k in range(n):
            y = y0 + k * 13
            kit.rope_turns(pen, A((-r - 4, y), (r + 4, y + 6)), width=11, pitch=8, w=B_TICK, fill=CREAM)
    return cv


def draw_head_back(scale: float = BODY_SCALE * 1.5) -> Canvas:
    """Back of the head from above-behind (clause C5): sunburnt crown, wild hair ring, both ears,
    beard tufts poking out on each side, wrinkled neck. Pivot: NECK_PIVOT like the front heads."""
    cv = Canvas((-260, -320, 280, 300), scale=scale, pad=8)
    pen = Pen(cv, "captain", "head_back")
    pen.reseed("beardtufts")
    for side in (-1, 1):
        base = blob(A((side * 120, 120), (side * 190, 140), (side * 200, 230), (side * 150, 280), (side * 90, 230)), pen.rng, 1.5)
        C, _ = kit.lobed(base, pen.rng, size=(6, 24), width=(12, 26), start=0.1, end=0.7,
                         flow=lambda p: 90 + 30 * np.sign(p[0]), hook=0.4)
        pen.flat(C, LILAC)
        pen.outline(C, W_CONTOUR, pieces=3)
        kit.strands(pen, C, 18, lambda p: 90 + 25 * np.sign(p[0]), (8, 16), W_TICK, min_dist=8)
    pen.reseed("neckback")
    nk = pen.shape(A((-70, 110), (80, 110), (96, 200), (130, 290), (-120, 290), (-86, 200)), SKIN, W_CONTOUR, jitter=1.0)
    pen.split(nk, A((-120, 100), (-20, 100), (-30, 300), (-120, 300)), SKIN_SHADE)
    for y in (170, 196, 222, 250):
        pen.broken(A((-80, y), (0, y + 8), (86, y)), W_WRINKLE, pieces=3, gap=0.08)
    kit.dash_row(pen, A((-80, 130), (0, 140), (85, 130)), 30, (5, 9), 80, W_TICK, jitter=2)  # nape hair
    pen.reseed("crown")
    skull = blob(A((-160, -170), (-60, -240), (60, -240), (160, -170), (186, -40), (170, 80), (110, 150), (0, 170),
                   (-110, 150), (-172, 80), (-186, -40)), pen.rng, 3.0, 1.5, 70)
    pen.flat(skull, SKIN)
    pen.split(skull, A((-260, -300), (-150, -300), (-120, -120), (-140, 60), (-80, 300), (-260, 300)), SKIN_SHADE, jitter=2)
    pen.split(skull, A((20, -238), (110, -220), (140, -170), (60, -190)), SKIN_LIGHT, jitter=1)
    pen.outline(skull, W_CONTOUR, pieces=6)
    kit.pores(pen, offset_closed(skull, 20), 40)
    kit.dots(pen, offset_closed(skull, 30), 10, r=(1.5, 3.0), color=SKIN_LIGHT, min_dist=20, opacity=1)  # peeling
    pen.reseed("hairring")
    ring = blob(A((-196, -110), (-150, -150), (0, -120), (160, -150), (212, -110), (230, -40), (205, 100), (150, 180),
                  (60, 205), (0, 210), (-70, 205), (-150, 180), (-205, 100), (-222, -40)), pen.rng, 2, 1.5)
    hole = blob(A((-125, -175), (0, -215), (125, -175), (150, -70), (100, 20), (0, 40), (-95, 20), (-150, -70)), pen.rng, 3)
    C, valleys = kit.lobed(ring, pen.rng, size=(14, 50), width=(20, 40), start=0.0, end=1.0,
                           flow=lambda p: math.degrees(math.atan2(p[1] + 40, p[0])) * 0.6 + 8, hook=0.45)
    # seen from behind and above, the hair is a horseshoe round the sides and back; the bald dome is on top
    hole = blob(A((-240, -420), (240, -420), (190, -150), (150, -70), (100, 20), (0, 40), (-95, 20), (-150, -70),
                  (-190, -150)), pen.rng, 3)
    big = path_d(A((-400, -500), (400, -500), (400, 400), (-400, 400)))
    with pen.cv.clipped(big + path_d(hole[::-1]), rule="evenodd"):
        pen.cv.fill(path_d(C), GOLD)
        with pen.cv.clipped(path_d(C)):
            pen.cv.fill(path_d(A((-300, -300), (-120, -300), (-150, 300), (-300, 300))), SKIN_SHADE, 0.45)
        pen.outline(C, W_CONTOUR, pieces=10)
    with pen.cv.clipped(path_d(C)):
        pen.outline(hole, W_FEATURE, pieces=6, gap_p=0.2)
    kit.strands(pen, ring, 50, lambda p: math.degrees(math.atan2(p[1] + 40, p[0])) * 0.6 + 8, (10, 20), W_TICK,
                min_dist=9, weight=lambda P: (~kit.inside(hole, P)).astype(float))
    pen.reseed("ears")
    for side in (-1, 1):
        E = A((side * 190, -40), (side * 226, -50), (side * 240, -6), (side * 226, 46), (side * 196, 54))
        Ce = pen.shape(E, SKIN, W_CONTOUR, jitter=0.6, pieces=2)
        pen.split(Ce, A((side * 150, 20), (side * 230, 20), (side * 230, 90), (side * 150, 90)), SKIN_SHADE)
        pen.line(A((side * 204, -30), (side * 222, -8), (side * 212, 34)), W_FEATURE, taper=(0.3, 0.4))
    return cv


def draw_wisps(scale: float = HEAD_SCALE * 0.5) -> Canvas:
    """Loose hair locks that sway in the wind on their own layer, behind the head.
    Pivot: the crown, at head-local (10, -175) (the head's NECK_PIVOT is mapped by the rig)."""
    cv = Canvas((-40, -330, 330, -60), scale=scale, pad=8)
    pen = Pen(cv, "captain", "wisps")
    for i, (root, tip, wd) in enumerate(((A(120, -230), A(300, -200), 26), (A(150, -150), A(310, -110), 22),
                                          (A(60, -270), A(240, -300), 20))):
        pen.reseed("wisp", i)
        lock(pen, root, tip, wd, bend=0.18 * (-1) ** i, strands_n=2, fork=i == 0)
    return cv


WISP_PIVOT = (10.0, -175.0)
HEAD_SIZE = 1.3   # caricature: the head is drawn at 1.3x on the body
HAND_SIZE = 1.3   # big knuckly hands

# ============================================================================ rig

HEAD_NAMES = ["neutral", "blink", "half_lid", "smug", "grin", "shock"]
SHOCK_EYE_PIVOTS = {"near": (12.0, -10.0), "far": (-112.0, -2.0)}  # head-local centres of the shock discs
_SPRITES: dict[str, dict[str, Sprite]] = {}


def _kit_hash() -> str:
    """Hash of the drawing kit and palette sources: part of the sprite-cache key, so editing the ink
    function or a texture maker (not only this file) rebuilds the cast."""
    import hashlib
    from pathlib import Path
    here = Path(__file__).resolve()
    files = [here.parents[2] / "draw" / n for n in ("ink.py", "kit.py", "svg.py", "rig.py")] + [here.parent / "palette.py"]
    h = hashlib.sha1()
    for f in files:
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def build_sprites(lod: str = "close") -> dict[str, Sprite]:
    """Every part of the captain as Sprites, loaded from the stage's sprite cache when warm.

    lod 'close' draws the heads with their close-up line weights; 'wide' thickens the head lines
    (k = 1.5) so they hold up when the camera pulls out to a full figure."""
    if lod not in _SPRITES:
        _SPRITES[lod] = _build_sprites(lod, _kit_hash())
    return _SPRITES[lod]


def _cached(fn):
    try:
        from toon.stage.spritecache import cached_sprite
    except ImportError:  # staging not present: fall back to the SVG raster cache only
        return fn
    return cached_sprite(fn)


@_cached
def _build_sprites(lod: str, kit_hash: str) -> dict[str, Sprite]:
    k = 1.0 if lod == "close" else 1.5
    sp: dict[str, Sprite] = {}
    for h in HEAD_NAMES:
        sp[f"head_{h}"] = draw_head(h, k=k).sprite(f"head_{h}", NECK_PIVOT)
    for side, piv in SHOCK_EYE_PIVOTS.items():
        sp[f"eye_shock_{side}"] = draw_head("shock", k=k, eyes_only=side).sprite(f"eye_shock_{side}", piv)
    sp["head_back"] = draw_head_back().sprite("head_back", NECK_PIVOT)
    sp["wisps"] = draw_wisps().sprite("wisps", WISP_PIVOT)
    sp["torso"] = draw_torso().sprite("torso", (0, 0))
    sp["torso_back"] = draw_torso(back=True).sprite("torso_back", (0, 0))
    for side, near in (("near", True), ("far", False)):
        sp[f"upper_arm_{side}"] = draw_upper_arm(near).sprite(f"upper_arm_{side}", (0, 0))
        sp[f"forearm_{side}"] = draw_forearm(near).sprite(f"forearm_{side}", (0, 0))
        for pose_ in ("grip", "open"):
            sp[f"hand_{side}_{pose_}"] = draw_hand(near, pose_).sprite(f"hand_{side}_{pose_}", (0, 0))
        sp[f"leg_{side}"] = draw_leg(near).sprite(f"leg_{side}", (0, 0))
    sp["oar"] = draw_oar().sprite("oar", (0, 0))
    sp["yoke_near"] = draw_yoke().sprite("yoke_near", (0, 0))
    for q in ("shock_q1", "shock_q2"):
        sp[f"head_{q}"] = draw_head(q, k=k).sprite(f"head_{q}", NECK_PIVOT)
    return sp


BONES = [
    Bone("hips", None, (0, 0), None, 0),
    Bone("leg_far", "hips", HIP_FAR, "leg_far", 1),
    Bone("arm_far_up", "torso", SHOULDER_FAR, "upper_arm_far", 2),
    Bone("leg_near", "hips", HIP_NEAR, "leg_near", 3),
    Bone("torso", "hips", (0, 0), "torso", 5),
    Bone("head", "torso", NECK_BASE, "head_neutral", 7, scale=HEAD_SIZE),
    Bone("eye_near", "head", (SHOCK_EYE_PIVOTS["near"][0] - NECK_PIVOT[0], SHOCK_EYE_PIVOTS["near"][1] - NECK_PIVOT[1]),
         "eye_shock_near", 7.5),
    Bone("eye_far", "head", (SHOCK_EYE_PIVOTS["far"][0] - NECK_PIVOT[0], SHOCK_EYE_PIVOTS["far"][1] - NECK_PIVOT[1]),
         "eye_shock_far", 7.5),
    Bone("wisps", "head", (WISP_PIVOT[0] - NECK_PIVOT[0], WISP_PIVOT[1] - NECK_PIVOT[1]), "wisps", 6),
    Bone("arm_far_fore", "arm_far_up", (0, UPPER_ARM), "forearm_far", 8),
    Bone("hand_far", "arm_far_fore", (0, FOREARM), "hand_far_grip", 10, scale=HAND_SIZE),
    Bone("arm_near_up", "torso", SHOULDER_NEAR, "upper_arm_near", 11),
    Bone("yoke_near", "torso", SHOULDER_NEAR, "yoke_near", 11.5),
    Bone("arm_near_fore", "arm_near_up", (0, UPPER_ARM), "forearm_near", 12),
    Bone("hand_near", "arm_near_fore", (0, FOREARM), "hand_near_grip", 13, scale=HAND_SIZE),
]
OAR_ORDER = 9


@dataclass
class OarPose:
    grip: tuple = (-330.0, -540.0)  # world (relative to the rig root) of the near-hand grip point
    angle: float = 24.0            # rotation of the oar sprite (its +y axis runs down to the blade)
    spacing: float = 250.0         # distance along the pole from near grip to far grip
    swing: float = 0.0             # degrees the oar has swung about its oarlock (after the hands let go)
    lock: float = 560.0            # distance along the pole from the near grip down to the oarlock


def captain_rig(lod: str = "close") -> Rig:
    return Rig(BONES, build_sprites(lod))


def pose(head: str = "neutral", lean: float = 0.0, head_tilt: float = 0.0, breath: float = 0.0, wind: float = 0.0,
         hands: tuple[str, str] = ("grip", "grip"), hand_targets: dict | None = None, oar: OarPose | None = None,
         show_oar: bool = True, shrug: float = 0.0, chuckle: float = 0.0, root=(0.0, 0.0), z: float = 0.0,
         back: bool = False, rise: float = 0.0, angles: dict | None = None, lod: str = "close",
         eye_grow: float = 1.0, reach: dict | None = None, shrug_lift: float = 34.0,
         chuckle_amp: float = 3.0) -> list[Placed]:
    """Pose the captain and return the flat Placed list (world units, z = rig depth).

    head        expression name (neutral, blink, smug, grin, shock); ignored when back=True
    lean        torso lean in degrees (+ = top of body to screen right, away from where he faces)
    head_tilt   extra head rotation in degrees
    breath      breathing phase 0..1 (chest rises, shoulders lift a little)
    wind        wind phase 0..1 (loose hair locks sway)
    hands       ('grip'|'open', 'grip'|'open') for (near, far)
    hand_targets {'near': (x, y), 'far': (x, y)} wrist targets for open hands (world, rig-relative)
    oar         OarPose; gripping hands are solved onto it (IK) so the fists sit on the pole
    shrug       0..1 lifts the near shoulder
    chuckle     0..1 phase of a silent chuckle (small chest shake)
    back        draw the back view (torso_back + head_back, no legs); rise 0..1 hunches the shoulders
    reach       {'near': (angle_deg, frac), 'far': (...)}: open-hand targets in shoulder space. The angle is
                relative to the torso (0 = screen right, -90 = straight up when he stands upright), frac is
                the reach as a fraction of the full arm length (0.95+ = arm thrown out straight). Overrides
                hand_targets for that side.
    shrug_lift  units the near shoulder rises at shrug = 1 (the far one rises 40% as much)
    chuckle_amp size of the chuckle bounce in units (chest, head and beard bob together)
    """
    rig = captain_rig(lod)
    oar = oar or OarPose()
    angles = dict(angles or {})
    b = math.sin(2 * math.pi * breath)
    ch = math.sin(2 * math.pi * chuckle * 3) * (1 - abs(2 * chuckle - 1)) if chuckle else 0.0
    angles["torso"] = angles.get("torso", 0.0) + lean + 0.4 * b
    angles["head"] = angles.get("head", 0.0) + head_tilt - lean * 0.35 + 0.2 * chuckle_amp * ch
    angles["wisps"] = 7.0 * math.sin(2 * math.pi * wind) - 3.0
    offsets = {
        "torso": (0.0, -3.0 * b - chuckle_amp * ch),
        "head": (0.0, -2.0 * b - 0.6 * chuckle_amp * ch + (40.0 * rise if back else 0.0)),
        "arm_near_up": (0.0, -shrug_lift * shrug - 2.5 * b - (26.0 * rise if back else 0.0)),
        "yoke_near": (0.0, -shrug_lift * shrug - 2.5 * b),
        "arm_far_up": (0.0, -0.4 * shrug_lift * shrug - 2.5 * b - (26.0 * rise if back else 0.0)),
    }
    sol = rig.solve(angles, root, offsets=offsets)
    root = np.asarray(root, float)
    world: dict[str, float] = {}
    extra = []
    s_oar = rig.sprites["oar"]
    u = np.array([-math.sin(math.radians(oar.angle)), math.cos(math.radians(oar.angle))])
    grips = {"near": root + np.asarray(oar.grip, float), "far": root + np.asarray(oar.grip, float) + u * oar.spacing}
    hand_theta = oar.angle - 90.0 + 180.0  # fist's local x axis along the pole, fingers toward the body side
    if not back:
        for side, hp in (("near", hands[0]), ("far", hands[1])):
            bend = -1 if (hp == "grip" or side == "far") else 1
            sh_pos = sol[f"arm_{side}_up"][0]
            if hp == "grip":
                th = hand_theta
                d = rot(th) @ np.array([0.0, GRIP_Y * HAND_SIZE])
                wrist = grips[side] - d
            elif reach and side in reach:
                ang, frac = reach[side]
                a = math.radians(ang + sol["torso"][1])
                wrist = sh_pos + np.array([math.cos(a), math.sin(a)]) * frac * (UPPER_ARM + FOREARM)
                th = None
            else:
                tgt = (hand_targets or {}).get(side)
                wrist = root + np.asarray(tgt if tgt is not None else (300.0, -900.0), float)
                th = None
            a1, a2, _ = ik2(sh_pos, wrist, UPPER_ARM, FOREARM, bend=bend)
            world[f"arm_{side}_up"] = a1
            world[f"arm_{side}_fore"] = a2
            world[f"hand_{side}"] = th if th is not None else a2 + (-25 if side == "near" else 25)
        sol = rig.solve(angles, root, world=world, offsets=offsets)
        if show_oar:
            g = grips["near"]
            if oar.swing:
                lock = g + u * oar.lock
                g = lock + rot(oar.swing) @ (g - lock)
            extra.append((OAR_ORDER, Placed(s_oar, float(g[0]), float(g[1]), z, rotation=oar.angle + oar.swing,
                                            tag="prop")))
        swap = {"head": f"head_{head}", "hand_near": f"hand_near_{hands[0]}", "hand_far": f"hand_far_{hands[1]}"}
        hide = set() if head.startswith("shock") else {"eye_near", "eye_far"}
        g = {"eye_near": eye_grow, "eye_far": eye_grow}
        return rig.place(sol, z, swap=swap, extra=extra, hide=hide, sx=g, sy=g)
    # back view: torso_back and head_back, arms hanging at the sides, legs hidden
    world = {"arm_near_up": -6.0 + lean, "arm_far_up": 8.0 + lean, "arm_near_fore": -2.0 + lean, "arm_far_fore": 6.0 + lean}
    sol = rig.solve(angles, root, world=world, offsets=offsets)
    swap = {"torso": "torso_back", "head": "head_back"}
    return rig.place(sol, z, swap=swap, hide={"leg_far", "leg_near", "hand_far", "hand_near", "wisps", "eye_near", "eye_far",
                                                "yoke_near"},
                     sy={"torso": 1.0 + 0.04 * rise})


# ============================================================================ presets (film.json clauses)

def smug_idle(t: float = 0.0, root=(0.0, 0.0), z: float = 0.0, lod: str = "close") -> list[Placed]:
    """C1: chin up, head cocked, eyes half shut; slow breath, a blink, hair whipping."""
    blink = (t % 3.2) < 0.12
    return pose("blink" if blink else "smug", lean=2.0, head_tilt=-4.0, breath=t / 4.0, wind=t * 1.3, root=root,
                z=z, lod=lod)


def _spring(tau: float, freq: float = 16.0, damp: float = 7.0) -> float:
    """0 -> 1 with an overshoot: the snap-and-settle used for pose changes."""
    if tau <= 0:
        return 0.0
    return 1.0 - math.exp(-damp * tau) * math.cos(freq * tau)


def lean_on_oar_shrug(t: float = 0.0, root=(0.0, 0.0), z: float = 0.0, lod: str = "close") -> list[Placed]:
    """C3: leans on the oar; at 0.5 s one shoulder jumps up in a shrug (snap with overshoot) and the head
    cocks; from 0.7 s a silent chuckle bounces the chest, head and beard."""
    head = "neutral" if t < 0.5 else "smug"
    sh = _spring(t - 0.5)
    return pose(head, lean=-9.0, head_tilt=-10.0 * sh, shrug=sh, chuckle=(t % 1.0) if t > 0.7 else 0.0,
                breath=t / 4.0, wind=t * 1.3, oar=OarPose(grip=(-360.0, -470.0), angle=32.0, spacing=240.0),
                root=root, z=z, lod=lod, shrug_lift=80.0, chuckle_amp=14.0)


def grin(t: float = 0.0, root=(0.0, 0.0), z: float = 0.0, lod: str = "close") -> list[Placed]:
    """C4: the grin, head tipped back a touch."""
    return pose("grin", lean=1.0, head_tilt=4.0, breath=t / 4.0, wind=t * 1.3, root=root, z=z, lod=lod)


def back_view_shoulders_rising(t: float = 0.0, root=(0.0, 0.0), z: float = 0.0, lod: str = "close") -> list[Placed]:
    """C5: seen from behind; the shoulders creep up over about a second."""
    rise = min(1.0, max(0.0, t / 1.2)) ** 1.5
    return pose(back=True, rise=rise, breath=t / 4.0, root=root, z=z, lod=lod)


def shock_recoil(t: float = 1.0, root=(0.0, 0.0), z: float = 0.0, lod: str = "close", fps: float = 24.0,
                 overshoot: float = 1.0, fear_tremble: bool = False) -> list[Placed]:
    """C6: blink set-up (2 frames shut, 2 half-lid), then the snap: head back, body recoils, both arms are
    thrown up and out straight (shoulder-space targets, well clear of the head), the disc eyes grow ~10%
    over 3 frames, and the released oar swings away about its oarlock; then a tremble. t in seconds.

    overshoot     1.0 (default) = the spring overshoot used so far; 0 = a clean one-frame snap that settles
                  without overshooting, as measured in the reference; values in between blend the two.
    fear_tremble  during the freeze the jaw quivers: the head cycles shock / shock_q1 / shock / shock_q2
                  (three slightly different jaw drops) every 2 frames.
    """
    f = t * fps
    if f < 2:
        return pose("blink", breath=t / 4.0, root=root, z=z, lod=lod)
    if f < 4:
        return pose("half_lid", breath=t / 4.0, root=root, z=z, lod=lod)
    ts = t - 4 / fps
    tau = ts + 2.5 / fps
    k_spring = _spring(tau, freq=14.0, damp=6.0)  # a one-frame snap that lands near the pose, then overshoots
    k_clean = 1.0 - math.exp(-14.0 * tau) * (1.0 + 14.0 * tau)  # critically damped: no overshoot
    k = k_clean + overshoot * (k_spring - k_clean)
    tremble = 0.8 * math.sin(t * 2 * math.pi * 9) if ts > 0.5 else 0.0
    grow = 1.0 + 0.1 * min(1.0, ts * fps / 3.0)
    lean = 12.0 * k + tremble * 0.5
    # arms: thrown from the oar toward up-and-out, reaching nearly straight
    # each arm swings up on its own side, so neither hand ever crosses the face
    near = (-10.0 - 38.0 * k + tremble, 0.97)    # ends ~48 deg up and out to screen right
    far = (-170.0 + 38.0 * k - tremble, 0.97)    # ends ~48 deg up and out to screen left
    # the oar, let go, swings away from him about the oarlock and settles
    u = min(1.0, ts / 0.55)
    swing = -58.0 * (1 - (1 - u) ** 3) - 4.0 * math.exp(-4 * ts) * math.sin(12 * ts)
    head = "shock"
    if fear_tremble and ts > 0.5:
        head = ("shock", "shock_q1", "shock", "shock_q2")[int(f / 2) % 4]
    return pose(head, lean=lean, head_tilt=10.0 * k + tremble, hands=("open", "open"),
                reach={"near": near, "far": far}, oar=OarPose(swing=swing), root=root, z=z, lod=lod,
                eye_grow=grow)


PRESETS = {
    "smug_idle": smug_idle,
    "lean_on_oar_shrug": lean_on_oar_shrug,
    "grin": grin,
    "back_view_shoulders_rising": back_view_shoulders_rising,
    "shock_recoil": shock_recoil,
}
