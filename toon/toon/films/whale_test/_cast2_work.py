"""The captain, redesigned to the drawing grammar and the art-director review (critique/captain_review_1.md).

Drop-in for cast.py: the same pose() signature, presets, sprite names and rig. Switch the film with
    from toon.films.whale_test import cast2 as cast

How it is built
* cast.py is re-executed in this module's namespace, so the rig, pose(), presets, oar and back view come
  from there; this module then overrides the colours, the heads (seven expressions, three-quarter and
  frontal), the hands, the plaid, the trousers, the shock recoil (oar flies out of the hand) and the rim
  variants, and rebuilds the bone table.
* Heads are designed once in FRONT coordinates (crown y=-220, chin y=230, 1 head height HH = 450 units;
  x to the captain's left = screen right) on a knobbly shell with per-height half-widths and depth. A view
  (yaw) projects every point through the shell, so one design gives both the frontal and the three-quarter
  head (near eye wider, beaky nose inside the cheek line, far ear hidden).
* Identity: salmon skin, warm cream spade beard with a nicotine stain, a drooping walrus moustache, a
  wind-blown yellow fringe attached at the ears, a gold hoop earring, a gold tooth, a knobbly skull and a
  drooping bulbous nose.
* Grammar: every feature fully built (eye = lid wedge + tail, lilac white, iris disc cut by the lid,
  lower lid short of the corners, crease, lash ticks hanging off the lid, two bags, crow's feet); marks
  clustered where the form is (eye sockets, nose, mouth, beard flow), cheeks and crown quiet; round caps;
  wrinkles guarded so nothing crosses; widths from 2 px ticks to 7-9 px accents (lids, nose wings,
  moustache underside).
"""
from __future__ import annotations

import inspect as _inspect
import math
from pathlib import Path

import numpy as np

from toon.films.whale_test import cast as _base

exec(compile(Path(_base.__file__).read_text(), _base.__file__, "exec"), globals())  # noqa: S102

from toon.draw import kit  # noqa: E402
from toon.draw.ink import blob, catmull_rom, lerp, normals, path_d, sub_curve  # noqa: E402
from toon.draw.kit import Guard, Pen  # noqa: E402
from toon.draw.svg import Canvas  # noqa: E402
from toon.draw.character import flow_brush, flow_dir, lock_tips, parse_strokes  # noqa: E402  (shared framework)
from toon.draw.character import seg_dist as _seg_dist  # noqa: E402

# ============================================================================ colour

SKIN = "#f08a74"           # salmon, saturation <= 0.5
SKIN_SHADE = "#e0645a"     # second tone: darker, MORE saturated, toward orange
SKIN_LIGHT = "#fca490"
BLUSH = "#e3675a"
NOSE_RED = "#e57a66"
LIP = "#cf5c56"
BEARD = "#efe3c4"          # warm cream (CREAM family)
BEARD_SHADE = "#d9c69a"
STAIN = "#d8b257"          # nicotine stain under the moustache
WHITE = "#d9d2ee"          # lilac-grey eye white
MOUTH_IN = "#3a1412"
RIM = "#f0a070"
TROUSER = "#b48a5c"        # canvas brown: reads against the cobalt sea
TROUSER_SHADE = "#8c6642"

# ============================================================================ line weights
# In a close-up the head height (450 units) is ~1050 px at 1080 wide, so 1 unit ~ 2.35 px.
W_CONT = 1.8    # ~4.2 px contour: contour ~1.15x interior
W_STD = 1.75    # ~4 px standard
W_TICK = 0.9    # ~2 px ticks, lashes, crow's feet
W_ACC = 3.4     # ~8 px accents: upper lids, nose wings, moustache underside
W_HAIR = 1.4


def ln(pen: Pen, pts, w=W_STD, pointed=False, color=None, opacity=None, guard=False):
    """A blunt, round-capped stroke; pointed (tapered) only where asked (hair ends, crow's feet)."""
    kw = dict(taper=(0.3, 0.55), tip=0.2, swell=0.3) if pointed else dict(taper=(0.1, 0.1), tip=0.85, swell=0.28,
                                                                         max_taper=2.0)
    pen.line(pts, w, color=color, opacity=opacity, wobble=0.25, guard=guard, min_len=4.0, **kw)


def A(*p):
    return np.asarray(p, float)


# ============================================================================ the head shell

CROWN, CHIN = -220.0, 230.0
HH = CHIN - CROWN
EYE_Y = -31.0       # 0.42 HH
NOSE_Y = 78.0       # nose base 0.66
MOUTH = 150.0       # just under the walrus moustache
_WR = np.array([(-220, 0), (-217, 52), (-205, 100), (-182, 138), (-140, 162), (-90, 166), (-60, 162), (-40, 160),
                (-10, 156), (15, 172), (40, 176), (90, 172), (130, 162), (170, 140), (205, 100), (224, 50),
                (230, 0)], float)
_WL = np.array([(-220, 0), (-212, 66), (-196, 116), (-170, 150), (-136, 168), (-100, 166), (-60, 160), (-40, 158),
                (-10, 154), (15, 170), (40, 174), (90, 170), (130, 162), (170, 140), (205, 100), (224, 50),
                (230, 0)], float)


def half_w(y, side):
    """Knobbly, asymmetric skull: the crown flattened and tilted (higher and flatter on one side), a knob on
    the other, a brow bump at the temple ~15 px proud, a cheekbone notch where the beard begins and a jowl
    bulge just above the beard edge."""
    y = np.asarray(y, float)
    K = _WR if side > 0 else _WL
    w = np.interp(y, K[:, 0], K[:, 1])
    if side > 0:
        w = w + 14 * np.exp(-((y + 196) / 16) ** 2)    # flattened, tilted crown: wide high shoulder
        w = w + 7 * np.exp(-((y + 120) / 16) ** 2)
    else:
        w = w - 10 * np.exp(-((y + 200) / 14) ** 2)
        w = w + 11 * np.exp(-((y + 150) / 18) ** 2)    # a knob on the far side of the skull
    w = w + 18 * np.exp(-((y + 58) / 10) ** 2)         # brow bump at the temple
    w = w - 11 * np.exp(-((y - 14) / 9) ** 2)          # cheekbone notch where the beard begins
    w = w + 22 * np.exp(-((y - 44) / 14) ** 2)         # jowl bulge above the beard edge
    return np.maximum(w, 0.0)


def depth(y):
    return 0.86 * np.interp(y, _WR[:, 0], _WR[:, 1])


def relief(x, y):
    r = 7 * np.exp(-((y + 50) / 12) ** 2) * (np.abs(x) < 125)
    for s in (1, -1):
        r = r + 9 * np.exp(-(((x - s * 96) / 30) ** 2 + ((y - 14) / 22) ** 2))
        r = r - 7 * np.exp(-(((x - s * 67) / 26) ** 2 + ((y - EYE_Y) / 12) ** 2))
    return r


def zsurf(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    w = np.where(x >= 0, half_w(y, 1), half_w(y, -1))
    u = np.clip(np.abs(x) / np.maximum(w, 1e-3), 0, 1)
    return depth(y) * (1 - u ** 2.4) ** (1 / 2.4) + relief(x, y)


class View:
    """Projection of front-coordinate points through the shell at a yaw (deg; negative faces screen left)."""

    def __init__(self, yaw: float = 0.0, drop: float = 0.0, pinch: float = 0.0):
        self.yaw = yaw
        self.c = math.cos(math.radians(yaw))
        self.s = math.sin(math.radians(yaw))
        self.drop = drop
        self.pinch = pinch

    def jaw(self, P):
        P = np.array(P, float, copy=True)
        if self.drop:
            t = np.clip((P[:, 1] - (MOUTH - 14)) / 50, 0, 1)
            t = t * t * (3 - 2 * t)
            P[:, 0] = P[:, 0] * (1 - self.pinch * t)
            P[:, 1] = P[:, 1] + self.drop * t
        return P

    def __call__(self, P, dz=0.0, z=None):
        P = np.atleast_2d(np.asarray(P, float))
        zz = zsurf(P[:, 0], P[:, 1]) + dz if z is None else np.broadcast_to(np.asarray(z, float), (len(P),))
        Q = self.jaw(P)
        return np.stack([Q[:, 0] * self.c + zz * self.s, Q[:, 1]], 1)

    def facing(self, x, y, h=0.5):
        a = (x - h) * self.c + zsurf(x - h, y) * self.s
        b = (x + h) * self.c + zsurf(x + h, y) * self.s
        return float((b - a) / (2 * h))

    def edge(self, y, side):
        wl, wr = float(half_w(y, -1)), float(half_w(y, 1))
        xs = np.linspace(-wl, wr, 90)
        zf = zsurf(xs, np.full_like(xs, y))
        xp = xs * self.c + zf * self.s
        if abs(self.yaw) > 60:  # profile / back: the back of the skull matters too
            zb = -1.05 * zf.max() * np.sqrt(np.clip(1 - (xs / max(np.abs(xs).max(), 1e-3)) ** 2, 0, 1))
            xp = np.r_[xp, xs * self.c + zb * self.s]
        return float(xp.max() if side > 0 else xp.min())

    def silhouette(self, y0=CROWN, y1=CHIN, n=120):
        ys = np.linspace(y0, y1, n)
        R = np.array([(self.edge(y, 1), y) for y in ys])
        L = np.array([(self.edge(y, -1), y) for y in ys])
        P = np.vstack([R, L[::-1]])
        if self.drop:
            t = np.clip((P[:, 1] - (MOUTH - 14)) / 50, 0, 1)
            t = t * t * (3 - 2 * t)
            P[:, 0] = P[:, 0] * (1 - self.pinch * t)
            P[:, 1] = P[:, 1] + self.drop * t
        return P


# ============================================================================ expressions

class E2:
    def __init__(self, name, open=1.0, closed=False, disc=False, lower_lift=0.0, look=(-0.15, 0.0),
                 brow=(0.0, 4.5), brow_tilt=(0.0, 0.0), brow_in=0.0, mouth="closed", drop=0.0, pinch=0.0,
                 cheek=0.0, mus_lift=0.0, rot=0.0, hair_up=0.0, squint_far=0.85, iris=1.0, flare=0.0,
                 furrow=1.0, smirk=0.0):
        self.__dict__.update(locals())
        del self.__dict__["self"]


E2S = {
    "neutral": E2("neutral", brow=(0.0, 6.0)),
    "blink": E2("blink", closed=True, brow=(0.0, 6.0)),
    "half_lid": E2("half_lid", open=0.5, brow=(0.0, 6.0)),
    "smug": E2("smug", open=0.62, squint_far=0.45, lower_lift=0.35, look=(-0.7, 0.0), brow=(-8.0, 16.0),
               brow_tilt=(6.0, -6.0), mouth="smirk", smirk=1.4, cheek=0.5, rot=7.5),
    "grin": E2("grin", open=0.42, lower_lift=0.75, look=(-0.1, 0.0), brow=(6.0, 9.0), mouth="grin", drop=18.0,
               cheek=1.0, mus_lift=18.0),
    "shock": E2("shock", disc=True, brow=(34.0, 36.0), brow_tilt=(-8.0, -8.0), mouth="shock", drop=72.0, pinch=0.12,
                mus_lift=8.0, hair_up=1.0, furrow=0.7),
    "anger": E2("anger", open=0.62, squint_far=0.95, look=(0.0, 0.0), brow=(-4.0, -4.0), brow_tilt=(30.0, 30.0),
                brow_in=8.0, mouth="anger", drop=6.0, iris=0.78, flare=1.0, mus_lift=6.0, furrow=0.0),
}
E2S["grief"] = E2("grief", open=0.45, look=(0.0, 0.6), brow=(0.0, 0.0), mouth="closed", rot=-4.0, furrow=1.0)
E2S["relief"] = E2("relief", closed=True, brow=(0.0, 2.0), mouth="closed")
E2S["wonder"] = E2("wonder", open=1.0, look=(-0.1, -0.1), brow=(14.0, 16.0), mouth="shock", drop=20.0, pinch=0.05,
                   mus_lift=4.0)
E2S["shock_q1"] = E2("shock_q1", disc=True, brow=(34.0, 36.0), brow_tilt=(-8.0, -8.0), mouth="shock", drop=64.0,
                     pinch=0.13, mus_lift=8.0, hair_up=1.0, furrow=0.7)
E2S["shock_q2"] = E2("shock_q2", disc=True, brow=(34.0, 36.0), brow_tilt=(-8.0, -8.0), mouth="shock", drop=80.0,
                     pinch=0.11, mus_lift=8.0, hair_up=1.0, furrow=0.7)

HEAD_BOX = (-300, -330, 360, 470)
HEAD_SCALE2 = 3.5
YAW_34 = -36.0
YAW_PROFILE = -80.0
HEAD_BOX_PROFILE = (-360, -330, 360, 470)


# ============================================================================ head

def draw_head(expr: str = "neutral", scale: float = 3.5, with_hair: bool = True, k: float = 1.0,
              eyes_only: str | None = None, view: str = "34", rim: bool = False) -> Canvas:
    """One head: the authored master (with this expression's edits) projected into the view; hair, beard
    and moustache by the flow brush; open mouths by the mouth builder; shock disc eyes generated."""
    e = E2S[expr]
    V = View({"34": YAW_34, "profile": YAW_PROFILE}.get(view, 0.0), e.drop, e.pinch)
    V.vname = view
    cv = Canvas(HEAD_BOX if view != "profile" else HEAD_BOX_PROFILE, scale=scale, pad=6)
    pen = Pen(cv, "captain2d", "head", k=k)
    with cv.group(f"rotate({e.rot:.2f} 0 60)" if e.rot else ""):
        if eyes_only:
            _eye(pen, V, e, 1 if eyes_only == "near" else -1, balls_only=True)
            return cv
        if with_hair:
            _hair(pen, V, e, layer="back")
        sil = V.silhouette()
        pen.reseed("skin")
        pen.flat(sil, SKIN)
        _tones(pen, V, e, sil)
        _contour(pen, sil, rim)
        _ears(pen, V, e)
        pen.reseed("authored")
        pen.guard = Guard(cell=2.0, clearance=1.2)
        draw_authored(pen, V, e, skip=("n.", "m.chin"))
        pen.guard = None
        for side in (1, -1):
            _eye(pen, V, e, side)
        if view == "profile":
            _profile_lower(pen, V, e)
        else:
            _nose(pen, V, e)
            _beard(pen, V, e)
            _mouth(pen, V, e)
            _mustache(pen, V, e)
            _nose(pen, V, e)
        if e.disc:
            _sweat(pen, V)
    return cv


def _profile_lower(pen, V, e):
    """Profile only: nose, moustache, mouth and beard authored directly in screen space against the face's
    front line (the one view where the nose breaks the contour)."""
    pen.reseed("profile")

    def fx(y):
        return V.edge(y, -1)
    dr = e.drop
    # beard: a mass from the sideburn in front of the ear, round the jaw, hanging to a squared point
    ear_x = float(V(A(-half_w(0, -1) * 0.15, 0.0), z=0)[0][0]) + 40
    back = [(ear_x - 18, 30), (ear_x - 14, 110), (ear_x - 22, 200), (ear_x - 40, 280 + dr * 0.6), (ear_x - 80, 336 + dr)]
    front = [(fx(min(y, 214)) - 10 + 0.10 * max(0.0, y - 214), y + dr * max(0.0, (y - 150) / 80))
             for y in np.linspace(330, 150, 8)]
    poly = A(*back, (fx(214) - 4, 344 + dr), *front, (fx(150) + 40, 140), (fx(90) + 70, 80), (ear_x - 50, 34))
    Cb = blob(poly, pen.rng, 0.6, 1.5, 30)
    pen.flat(Cb, BEARD)
    with pen.cv.clipped(path_d(Cb)):
        pen.flat(np.vstack([poly[1:4], poly[1:4][::-1] + A(-18, 0)]), BEARD_SHADE)
        flows = [A((ear_x - 20, 60), (ear_x - 40, 180), (ear_x - 80, 280 + dr)),
                 A((fx(150) + 40, 160), (fx(200) + 10, 250 + dr * 0.6), (fx(230), 330 + dr))]
        g = pen.guard
        pen.guard = Guard(cell=2.0, clearance=0.9)
        flow_brush(pen, lambda P, dz=0: np.asarray(P, float), poly, flows, lambda p: 1.0, 160, 0, lock=(3, 5),
                   length=(15.0, 24.0), width=(1.05, 1.4), spacing=7.0, seed_spacing=11.0)
        pen.guard = g
    # mouth: closed line, or the dropped jaw's open wedge at the front
    if e.mouth == "shock" or dr > 30:
        m = A((fx(150) - 2, 150), (fx(150) + 30, 156), (fx(150) + 22, 176 + dr * 0.7), (fx(160) - 6, 190 + dr * 0.8))
        pen.flat(m, MOUTH_IN)
        pen.line(np.vstack([m, m[:1]]), 1.8, taper=(0.1, 0.1), tip=0.85, swell=0.25, wobble=0.15)
        pen.flat(A((fx(150) + 2, 152), (fx(150) + 14, 154), (fx(150) + 12, 163), (fx(150) + 2, 162)), CREAM)
    else:
        pen.line(A((fx(150) - 2, 152), (fx(150) + 16, 154), (fx(150) + 30, 150)), 1.9, taper=(0.1, 0.1), tip=0.85)
    # moustache: a drooping walrus mass hanging from under the nose, forward of the lip
    mus = A((fx(84) + 6, 92), (fx(84) - 14, 100), (fx(120) - 22, 126), (fx(150) - 20, 160), (fx(150) - 6, 168),
            (fx(140) + 14, 150), (fx(110) + 26, 118), (fx(90) + 30, 100))
    Cm = blob(mus, pen.rng, 0.5, 1.0, 14)
    pen.flat(Cm, BEARD)
    with pen.cv.clipped(path_d(Cm)):
        for k in range(9):
            u = k / 8
            a0 = lerp(mus[0], mus[7], u)
            pen.line(np.stack([a0, a0 + A(-10 - 6 * u, 22 + 10 * u), a0 + A(-16 - 10 * u, 44 + 16 * u)]), 1.3,
                     taper=(0.2, 0.6), tip=0.3, swell=0.2, wobble=0.15)
    pen.line(np.vstack([Cm, Cm[:2]]), 1.9, taper=(0.1, 0.1), tip=0.85, swell=0.25, wobble=0.2)
    # the beaky drooping nose in profile: bridge from between the brows, bulb hanging forward and down
    r = fx(-30)
    nose = A((r + 2, -30), (r - 14, 4), (r - 34, 40), (r - 54, 70), (r - 62, 96), (r - 52, 112), (r - 34, 112),
             (r - 20, 102), (fx(84) + 8, 92), (fx(60) + 6, 60), (fx(20) + 4, 20))
    Cn = blob(nose, pen.rng, 0.4, 1.0, 16)
    pen.flat(Cn, NOSE_RED)
    with pen.cv.clipped(path_d(Cn)):
        pen.flat(A((r - 70, 92), (r - 20, 92), (r - 20, 120), (r - 70, 120)), NOSE_SHADE)
    pen.line(np.vstack([nose[1:9]]), 2.1, taper=(0.1, 0.15), tip=0.85, swell=0.25, wobble=0.15)
    hook = A((r - 40, 82), (r - 28, 78), (r - 20, 90), (r - 26, 100))
    Ch = catmull_rom(hook, False, 1.0)
    Nn = normals(Ch)
    prof = 1.8 * np.sin(np.linspace(0.12, math.pi * 0.72, len(Ch))) ** 0.7 + 0.35
    pen.flat(np.vstack([Ch + Nn * prof[:, None], (Ch - Nn * prof[:, None])[::-1]]), INK)
    pen.flat(np.array([A(r - 36, 104) + A(7 * math.cos(t), 3.5 * math.sin(t)) for t in np.linspace(0, 6.28, 12)]), INK)
    for (x, y) in ((r - 40, 66), (r - 48, 80), (r - 30, 58)):
        pen.flat(np.array([A(x, y) + 1.5 * A(math.cos(t), math.sin(t)) for t in np.linspace(0, 6.28, 7)[:-1]]), SKIN_SHADE)
    if e.disc:
        _sweat(pen, V)


def _contour(pen, sil, rim):
    pen.reseed("contour")
    C = np.vstack([sil, sil[:1]])
    cuts = np.sort(pen.rng.uniform(0, 1, 7))
    b = np.r_[0, cuts, 1]
    cx = float(np.mean(sil[:, 0]))
    for a0, a1 in zip(b[:-1], b[1:]):
        seg = sub_curve(C, a0 + 0.004, max(a0 + 0.01, a1 - 0.004))
        mid = seg[len(seg) // 2]
        if rim and mid[0] > cx + 30 and mid[1] < 140:
            ln(pen, seg, 2.2, color=RIM, opacity=1.0)
        else:
            ln(pen, seg, W_CONT)


def _tones(pen, V, e, sil):
    """Second tone only where something throws shade: a thin side-plane band on the shadow cheek; the
    stippled blush ovals with pore dots inside."""
    pen.reseed("tones")
    with pen.cv.clipped(path_d(sil)):
        s = 1
        ys_ = np.linspace(-60, 60, 14)
        outer = np.array([(V.edge(y, s) + s * 4, y) for y in ys_])
        inner = outer - np.stack([s * (3 + 7 * np.sin(np.linspace(0, math.pi, 14))), np.zeros(14)], 1)
        pen.flat(blob(np.vstack([outer, inner[::-1]]), pen.rng, 0.8, 1.5, 20), SKIN_SHADE)
    for side in (1, -1):
        c = A(side * 100, 32 - e.cheek * 10)
        f = V.facing(c[0], c[1])
        if f < 0.35:
            continue
        cp = V(c[None])[0]
        n = 150
        r = np.sqrt(pen.rng.uniform(0, 1, n))
        t = pen.rng.uniform(0, 2 * math.pi, n)
        keep = pen.rng.uniform(0, 1, n) > r ** 2 * 0.85
        for rr, tt in zip(r[keep], t[keep]):
            p = cp + np.array([math.cos(tt) * 34 * rr * f, math.sin(tt) * 24 * rr])
            sz = pen.rng.uniform(1.0, 2.1)
            pen.flat(np.array([p + [sz * math.cos(a), sz * 0.9 * math.sin(a)] for a in np.linspace(0, 6.28, 7)[:-1]]),
                     BLUSH, 0.9)
        for _ in range(7):  # coloured pore dots inside the blush
            p = cp + np.array([pen.rng.uniform(-24, 24) * f, pen.rng.uniform(-14, 14)])
            pen.flat(np.array([p + 1.3 * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(0, 6.28, 7)[:-1]]),
                     SKIN_SHADE)


def _ears(pen, V, e):
    """A real ear: a rounded C from brow level to the lobe, the second tone inside, an inner curl with a Y,
    a lobe crease and a small gold hoop."""
    for side in (1, -1):
        if side * V.s > 0.05:
            continue
        pen.reseed("ear", side)
        ys = np.linspace(-58, 36, 12)
        if abs(V.yaw) > 60:
            if side < 0:
                continue
            edge = np.array([float(V(A(-half_w(y, -1) * 0.15, y), z=0)[0][0]) + 40 for y in ys])
            side = 1
        else:
            edge = np.array([V.edge(y, side) for y in ys])
        u = np.linspace(0, 1, 12)
        bulge = 30 * np.sin(np.pi * np.clip(u * 1.05, 0, 1)) ** 0.6 * (1 - 0.35 * u)
        outer = np.stack([edge + side * (bulge - 3), ys], 1)
        inner = np.stack([edge - side * 10, ys], 1)
        C = blob(np.vstack([outer, inner[::-1]]), pen.rng, 0.3, 1.0, 12)
        pen.flat(C, SKIN)
        cup = np.stack([edge + side * bulge * 0.62, ys], 1)[2:9]
        inn = np.stack([edge[2:9] + side * 3, ys[2:9]], 1)
        pen.flat(blob(np.vstack([cup, inn[::-1]]), pen.rng, 0.3, 1.0, 10), SKIN_SHADE)
        ln(pen, outer, W_CONT)
        ln(pen, cup[:5], W_STD)
        fork = cup[3]
        canal = cup[4] + A(-side * 3, 2)
        pen.flat(np.array([canal + A(3.2 * math.cos(t), 4.2 * math.sin(t)) for t in np.linspace(0, 6.28, 10)[:-1]]), INK)
        ln(pen, A(fork, fork + [side * 8, 9]), W_STD * 0.8)
        ln(pen, A(fork, fork + [-side * 3, 11]), W_STD * 0.8)
        lb = outer[-3] + [-side * 6, 0]
        ln(pen, A(lb, lb + [-side * 5, 6]), W_TICK * 1.4)  # lobe crease
        lobe = outer[-2] + [-side * 4, 4]
        c = lobe + [0, 10]
        ring = np.array([c + 9 * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(-1.3, 4.6, 28)])
        pen.line(ring, 3.6, color=INK, opacity=1.0, taper=(0.02, 0.02), tip=0.9, swell=0.1, wobble=0.0)
        pen.line(ring, 2.0, color=GOLD, opacity=1.0, taper=(0.02, 0.02), tip=0.9, swell=0.1, wobble=0.0)


def _forehead(pen, V, e):
    return


def _eye(pen, V, e, side, balls_only=False):
    """Only the shock disc eyes are generated now; every other eye is authored stroke data."""
    if not e.disc:
        return
    pen.reseed("eye4", side)
    cx, cy = side * 67.0, EYE_Y
    if V.facing(cx, cy) < 0.15:
        return
    R = 45.0
    ring = np.array([(cx + R * 1.02 * math.cos(t), cy - 8 + R * math.sin(t)) for t in np.linspace(0, 6.283, 44)])
    Cr = V(ring)
    pen.flat(Cr, WHITE)
    ln(pen, np.vstack([Cr, Cr[:3]]), W_STD * 1.1)
    pc = V(A((cx + side * 2, cy - 8)))[0]
    pen.flat(np.array([pc + 2.6 * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(0, 6.28, 9)[:-1]]), INK)
    top = np.array([(cx + R * 1.06 * math.cos(t), cy - 8 + R * 1.06 * math.sin(t)) for t in
                    np.linspace(math.radians(-155), math.radians(-25), 14)])
    ln(pen, V(top), 2.8)
    if balls_only:
        return
    bag = np.array([(cx + (R - 6) * math.cos(t), cy - 8 + (R + 9) * math.sin(t)) for t in
                    np.linspace(math.radians(40), math.radians(140), 10)])
    ln(pen, V(bag), W_STD * 0.9)


def _wedge(pen, C, w_mid, outer_gain=1.3):
    C = catmull_rom(C, False, 1.0)
    N = normals(C)
    s = np.linspace(0, 1, len(C))
    hw = 0.5 * w_mid * (0.45 + (outer_gain - 0.45) * np.sin(np.pi * np.clip(s * 0.85, 0, 1)) ** 0.6)
    k = max(2, len(C) // 7)
    hw[-k:] *= np.linspace(1, 0.35, k)
    hw[:2] *= 0.6
    poly = np.vstack([C + N * hw[:, None], (C - N * hw[:, None])[::-1]])
    pen.flat(blob(poly, pen.rng, 0.15, 0.5, 8), INK)
    if pen.guard is not None:
        pen.guard.mark(C, w_mid * outer_gain)


def _brow(pen, V, e, side):
    return


def _nose(pen, V, e):
    """The pear nose from the authored master (drawn twice: before and after the moustache)."""
    pen.reseed("nose5")
    draw_authored(pen, V, e, only=("n.",))


def _face_lines(pen, V, e):
    return


# ---------------------------------------------------------------- beard

BEARD_OUT = A((-154, 32), (-168, 92), (-166, 160), (-152, 226), (-128, 276), (-104, 306), (-82, 318), (-60, 324),
              (-40, 316), (-20, 324), (0, 330), (20, 324), (40, 316), (60, 324), (82, 318), (104, 306), (128, 276),
              (152, 226), (166, 160), (168, 92), (156, 32))
BEARD_IN = A((146, 36), (140, 76), (124, 110), (104, 138), (78, 156), (44, 166), (0, 168), (-44, 166), (-78, 156),
             (-104, 138), (-124, 110), (-140, 76), (-148, 36))


def _beard_shades(pen, V, lift=0.0):
    """Two hard-edged second-tone shapes: a crescent under the moustache following its lower edge, and a
    band down the far side following the jaw curve (~10% of the beard)."""
    xs = np.linspace(-100, 100, 21)
    top = np.stack([xs, 150 + 26 * (np.abs(xs) / 100) ** 2.2 - lift * 0.5], 1)
    bot = np.stack([xs[::-1], (150 + 26 * (np.abs(xs[::-1]) / 100) ** 2.2) + 16 - 10 * (np.abs(xs[::-1]) / 100) - lift * 0.5], 1)
    pen.flat(V(np.vstack([top, bot]), dz=14), BEARD_SHADE)
    R = np.asarray(BEARD_OUT[len(BEARD_OUT) // 2 + 2:], float)
    R = R[R[:, 1] > 60]
    inner = R - np.stack([np.full(len(R), 20.0) * np.sin(np.linspace(0.3, math.pi - 0.3, len(R))) + 4, np.zeros(len(R))], 1)
    pen.flat(V(np.vstack([R + [8, 0], inner[::-1]]), dz=14), BEARD_SHADE)


def _beard(pen, V, e):
    """Cream spade beard drawn with the flow brush: ~300 short C/S marks in locks along authored flow lines,
    an authored density map, 24 irregular lock tips at the edge, second-tone shapes, nothing outside."""
    pen.reseed("beard5")
    P = _beard_poly()
    Cv = blob(V(P, dz=14), pen.rng, 0.6, 1.5, 40)
    out_edge = BEARD_OUT[2:-2]
    lock_tips(pen, V, out_edge, BEARD_FLOWS, 24, 14, size=(6.5, 21.0))
    pen.flat(Cv, BEARD)
    with pen.cv.clipped(path_d(Cv)):
        _beard_shades(pen, V)
    g = pen.guard
    pen.guard = Guard(cell=2.0, clearance=0.9)
    with pen.cv.clipped(path_d(Cv)):
        flow_brush(pen, V, P, BEARD_FLOWS, beard_density, 300, 14, lock=(3, 5), length=(15.0, 24.0),
                   width=(1.05, 1.4), spacing=7.0, seed_spacing=12.0)
    pen.guard = g
    ln(pen, V(A((-16, 186), (0, 190), (16, 186)), dz=14), W_STD * 0.85)
    # a few long wisps escaping the bottom and the far edge (authored)
    for pts in (A((-58, 318), (-62, 330), (-60, 342)), A((60, 318), (64, 332), (62, 342))):
        pen.line(V(pts, dz=14), 1.2, taper=(0.15, 0.7), tip=0.25, swell=0.2, wobble=0.15)


# ---------------------------------------------------------------- moustache and mouth

MUS = A((-22, 80), (0, 79), (22, 80), (52, 86), (78, 100), (94, 122), (100, 150), (92, 166), (80, 152), (62, 138),
        (34, 132), (0, 130), (-34, 132), (-62, 138), (-80, 152), (-92, 166), (-100, 150), (-94, 122), (-78, 100),
        (-52, 86))


def _mus_shape(e):
    M = MUS.copy()
    if e.mouth in ("grin", "shock", "anger"):
        lift = e.mus_lift
        M[:, 1] -= lift * (0.6 + 0.4 * (M[:, 1] > 110))
        M[:, 0] *= 1.08 if e.mouth == "grin" else (0.95 if e.mouth == "shock" else 1.0)
    if e.smirk:
        M[:, 1] -= np.clip(M[:, 0] / 90, 0, 1) * 9 * e.smirk
    return M


def _mustache(pen, V, e):
    """Walrus moustache: a 4-5 px outline whose lower edge breaks into irregular soft tufts (no zigzag);
    two authored fans of curved hairs from a centre parting, sweeping out and down to the drooping ends;
    a tapered nicotine band following the lower curve, ending ~0.06 HH before each tip; second-tone
    crescents under the drooping ends."""
    pen.reseed("mus6")
    M = _mus_shape(e)
    lift = e.mus_lift if e.mouth in ("grin", "shock", "anger") else 0.0
    C = blob(V(M, dz=24), pen.rng, 0.3, 1.2, 20)
    tufted = C
    lowc = catmull_rom(np.vstack([M[7:16]]), False, 1.0)  # the lower edge, right tip -> left tip
    # a 2-4 px black core just under the lower edge on the shade (screen-right) half
    core = sub_curve(lowc, 0.08, 0.45)
    prof = 0.9 * np.sin(np.linspace(0, math.pi, len(core)))[:, None] + 0.25
    pen.flat(V(np.vstack([core + A(0, 1.0) + prof * A(0, 1), (core + A(0, 0.6))[::-1]]), dz=23), INK)
    pen.flat(tufted, BEARD)
    half = len(M) // 2
    for side in (1, -1):
        # top edge from the parting to the tip, and the lower edge from the parting to the tip
        if side > 0:
            top = M[1:8]
            bot = M[11:7:-1][::-1]
            bot = np.vstack([M[11], M[10], M[9], M[8], M[7]])
        else:
            top = np.vstack([M[1], M[0], M[19], M[18], M[17], M[16], M[15]])
            bot = np.vstack([M[11], M[12], M[13], M[14], M[15]])
        top = np.vstack([A(0, M[1][1]), top[1:]]) if side > 0 else top
        Tc = catmull_rom(top, False, 2.0)
        Bc = catmull_rom(bot, False, 2.0)
        with pen.cv.clipped(path_d(tufted)):
            if side > 0:
                xs = np.linspace(0, 62, 9)
            else:
                xs = np.linspace(-62, 0, 9)
            for (u, reach, d0, bow) in MUS_HAIRS:
                a_ = sub_curve(Tc, u, min(1.0, u + 0.01))[0]
                b_ = sub_curve(Bc, min(1.0, u * 1.02 + 0.06), min(1.0, u * 1.02 + 0.07))[0]
                p0 = a_ + (b_ - a_) * d0
                p1 = a_ + (b_ - a_) * reach
                mid = (p0 + p1) / 2 + A(side * bow * 2.0, -bow)
                ln(pen, V(np.stack([p0, mid, p1]), dz=24), W_HAIR * 0.95, pointed=True)
    with pen.cv.clipped(path_d(tufted)):
        # the nicotine stain: a soft-ended crescent following the lower edge, ~0.03 HH deep at the middle
        st = sub_curve(lowc, 0.2, 0.8)
        th = 13.5 * np.sin(np.linspace(0, math.pi, len(st))) ** 0.8
        pen.flat(V(np.vstack([st + A(0, 1), (st - np.stack([np.zeros(len(st)), th], 1))[::-1]]), dz=24), STAIN, 0.9)
        for side in (1, -1):
            cr = A((side * 70, 142), (side * 94, 140), (side * 98, 166), (side * 84, 160))
            cr[:, 1] -= lift * 0.85
            pen.flat(V(cr, dz=24), BEARD_SHADE)
    top = sub_curve(np.vstack([C, C[:1]]), 0.0, 0.5)
    ln(pen, top, 1.9)
    ln(pen, V(lowc, dz=24), 2.05)  # the lower edge, 4-5 px
    for u in (0.12, 0.2, 0.27, 0.35, 0.43, 0.5, 0.58, 0.66, 0.74, 0.82, 0.9):  # short barbs hanging off it
        p0 = sub_curve(lowc, u, u + 0.005)[0]
        L = 4.5 + 3.5 * abs(math.sin(u * 23))
        tip = p0 + A(0.35 * math.copysign(1, p0[0]) * (abs(p0[0]) / 90), 1.0) * L
        pen.line(V(np.stack([p0 - A(0, 1), (p0 + tip) / 2 + A(math.copysign(0.8, p0[0]), 0), tip]), dz=24), 1.0,
                 taper=(0.1, 0.7), tip=0.25, swell=0.2, wobble=0.1)


def _mouth(pen, V, e):
    pen.reseed("mouth3")
    if e.mouth in ("closed", "smirk"):
        return  # closed mouths are authored stroke data
    if False:
        sm = e.smirk
        lip = A((-34, MOUTH + 3), (0, MOUTH), (34, MOUTH + 2 - sm * 6), (14, MOUTH + 15), (-18, MOUTH + 14))
        pen.flat(blob(V(lip, dz=10), pen.rng, 0.3, 1.0, 10), LIP)
        line = A((-54, MOUTH - 2), (-20, MOUTH + 1), (18, MOUTH - 1 - sm * 5), (54, MOUTH - 6 - sm * 12))
        ln(pen, V(line, dz=10), 2.0)
        end = line[-1]
        ln(pen, V(A(end + [-3, -3], end + [4, 5]), dz=10), W_TICK * 1.4)
        return
    kind = e.mouth
    w = {"grin": 80.0, "shock": 44.0, "anger": 56.0}[kind]
    top_y = MOUTH - {"grin": 16, "shock": 8, "anger": 6}[kind]
    dep = {"grin": 52.0, "shock": 40.0, "anger": 24.0}[kind]
    top = A((-w, top_y + 4), (-w * 0.5, top_y - 3), (0, top_y - 4), (w * 0.5, top_y - 3), (w, top_y + 3))
    if kind == "anger":  # corners pulled down, a squared shout of clenched teeth
        bot = A((-w, top_y + 6), (-w * 0.6, top_y + dep), (0, top_y + dep + 2), (w * 0.6, top_y + dep), (w, top_y + 6))
    else:
        bot = A((-w, top_y + 4), (-w * 0.55, top_y + dep * 0.85), (0, top_y + dep), (w * 0.55, top_y + dep * 0.85),
                (w, top_y + 3))
    T = V(catmull_rom(top, False, 1.0), dz=10)
    B = V(catmull_rom(bot, False, 1.0), dz=10)
    Cm = np.vstack([T, B[::-1]])
    # pink lip rim ~7 px around the interior, smooth (no cut-paper edge)
    Nn = normals(np.vstack([Cm, Cm[:1]]))[:-1]
    cen = Cm.mean(0)
    sgn = np.sign(((Cm - cen) * Nn).sum(1, keepdims=True))
    rim = Cm + Nn * sgn * 3.4
    pen.flat(rim, LIP)
    ln(pen, np.vstack([rim, rim[:2]]), 1.0)
    pen.flat(Cm, MOUTH_IN)
    with pen.cv.clipped(path_d(Cm)):
        if kind != "anger":
            tg = V(A((-w * 0.5, top_y + dep + 6), (-w * 0.3, top_y + dep * 0.55), (0, top_y + dep * 0.5),
                     (w * 0.3, top_y + dep * 0.55), (w * 0.5, top_y + dep + 6)), dz=10)
            pen.flat(blob(tg, pen.rng, 0.2, 1.0, 10), SKIN_SHADE)
        nup = 7 if kind != "shock" else 6
        k = max(1, len(T) // 12)
        ut = T[k:-k] + [0, -4]
        depth_up = 16 if kind != "anger" else dep * 0.55
        ub = T[k:-k] + np.stack([np.zeros(len(T) - 2 * k), depth_up * (0.6 + 0.4 * np.sin(np.linspace(0, math.pi, len(T) - 2 * k)))], 1)
        kit.teeth_row(pen, ut, ub, nup, CREAM, W_TICK * 1.3, gap_at=(nup // 2 + 1,), gold_at=(nup // 2 - 1,),
                      gold=GOLD, gum=SKIN_SHADE if kind == "grin" else None, gum_depth=0.3, shade=WHITE)
        if kind == "shock":
            k2 = len(B) // 3
            lt = B[k2:-k2] + [0, 4]
            lb = B[k2:-k2] - np.stack([np.zeros(len(B) - 2 * k2), 11 * np.ones(len(B) - 2 * k2)], 1)
            kit.teeth_row(pen, lt, lb, 3, CREAM, W_TICK * 1.3, shade=WHITE)
        if kind == "anger":  # lower teeth meeting the upper: a clenched bite
            k2 = max(1, len(B) // 12)
            lt = B[k2:-k2] + [0, 4]
            meet = T[k:-k] + np.stack([np.zeros(len(T) - 2 * k), depth_up * (0.6 + 0.4 * np.sin(np.linspace(0, math.pi, len(T) - 2 * k)))], 1)
            lb = np.stack([np.interp(np.linspace(0, 1, len(lt)), np.linspace(0, 1, len(meet)), meet[:, i]) for i in (0, 1)], 1)
            kit.teeth_row(pen, lt, lb, 6, CREAM, W_TICK * 1.3, shade=WHITE)
    ln(pen, np.vstack([Cm, Cm[:2]]), W_STD * 1.1)
    for side in (1, -1):
        c = V(A((side * (w + 4), top_y + 4)), dz=10)[0]
        d = [side * 6, -7] if kind != "anger" else [side * 6, 7]
        ln(pen, A(c, c + d), W_TICK * 1.5)


def _sweat(pen, V):
    pen.reseed("sweat3")
    for (x, y, r, ang) in ((205, -150, 7, -35), (225, -90, 5.5, -10), (-215, -100, 6.5, 200), (-228, -40, 5, 175)):
        a = math.radians(ang)
        d = np.array([math.cos(a), math.sin(a)])
        nrm = np.array([-d[1], d[0]])
        c = V(A((x * 0.8, y)), z=0)[0] + d * 34
        drop = [c + d * r * math.cos(t) + nrm * r * math.sin(t) for t in np.linspace(-math.pi / 2, math.pi / 2, 7)]
        drop = np.vstack([drop, [c - d * r * 2.3]])
        pen.flat(drop, WHITE)
        ln(pen, np.vstack([drop, drop[:1]]), W_TICK * 1.4)
        ln(pen, A(c - d * r * 3.4, c - d * r * 5.6), W_TICK * 1.2, pointed=True)


# ---------------------------------------------------------------- hair

def _clump(pen, root, direction, L, wd, bend, highlight=False):
    """A wind-swept clump: curved flame from the band to a ragged tip, outlined on its outer edges, 6-10
    slightly curved strands of varied length inside, 2-3 strands escaping past the tip and sides."""
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    us = np.linspace(0, 1, 12)
    spine = np.array([root + d * L * u + n * bend * L * math.sin(math.pi * u * 0.9) * u for u in us])
    width = wd * (1 - us ** 1.7) + 1.0
    left = spine + n * width[:, None] / 2
    right = spine - n * width[:, None] / 2
    C = blob(np.vstack([left, right[::-1]]), pen.rng, 0.6, 1.0, 14)
    C, _ = kit.lobed(C, pen.rng, size=(4, 12), width=(10, 20), start=0.25, end=0.75, flow=lambda p: math.degrees(
        math.atan2(d[1], d[0])), hook=0.4, skip=0.3)
    pen.flat(C, GOLD)
    ln(pen, left[2:], W_CONT)
    ln(pen, right[2:], W_CONT)
    for j in range(int(pen.rng.integers(6, 11))):
        off = pen.rng.uniform(-0.38, 0.38) * wd
        a0, a1 = pen.rng.uniform(0.05, 0.35), pen.rng.uniform(0.5, 0.92)
        seg = np.array([spine[int(u * 11)] + n * off * (1 - u ** 1.5) for u in np.linspace(a0, a1, 7)])
        seg = seg + n * np.sin(np.linspace(0, math.pi, 7))[:, None] * pen.rng.uniform(-4, 4)
        ln(pen, seg, W_HAIR * 0.95, pointed=pen.rng.uniform() < 0.4)
    for _ in range(int(pen.rng.integers(2, 4))):
        u = pen.rng.uniform(0.6, 0.95)
        p = spine[int(u * 11)] + n * pen.rng.uniform(-0.4, 0.4) * wd * (1 - u)
        tip = p + d * pen.rng.uniform(20, 36) + n * pen.rng.uniform(-10, 10)
        ln(pen, A(p, (p + tip) / 2 + n * pen.rng.uniform(-4, 4), tip), W_TICK * 1.1, pointed=True)


# Hair, authored. Front-coordinate flow lines for the band (hairline to edge, round the back of the skull)
# and for three wind-swept clumps on the screen-right side; strands are laid along them one by one.
HAIR_CLUMPS = [  # (root y on the skull edge, length, width, bend, lift)
    (-168, 150, 58, 0.14, -0.10), (-118, 182, 70, 0.08, -0.02), (-66, 128, 50, -0.08, 0.10)]
# per clump: (offset across the clump -0.5..0.5, start 0..1, end 0..1, wave amplitude) - written by hand
HAIR_STRANDS = [(-0.36, 0.05, 0.78, 3.0), (-0.22, 0.02, 0.96, 4.0), (-0.08, 0.10, 0.70, 2.5), (0.04, 0.0, 1.06, 4.5),
                (0.16, 0.16, 0.86, 3.0), (0.28, 0.04, 0.62, 2.0), (0.38, 0.20, 0.90, 3.5)]


def _hair(pen, V, e, layer="front"):
    """Sun-bleached hair as authored strands. A band wraps the back of the skull ear to ear (the skull
    contour meets it in T-junctions), with short strands growing from the hairline; three wind-swept
    clumps on screen right, each built from 7 hand-placed wavy strands of 60-200 px, 1-2 strands escaping
    past the edge, and one hard darker-yellow shadow under the streamer. In shock the clumps flare
    backward and split into separate locks."""
    if layer != "back":
        return
    pen.reseed("hair7")
    up = e.hair_up
    ys = np.linspace(-200, 10, 24)
    for side in ((1,) if abs(V.yaw) > 60 else (1, -1)):
        ed = np.array([V.edge(y, side) for y in ys])
        u = np.linspace(0, 1, 24)
        thick = (20 + 10 * np.sin(np.pi * u)) * (1.0 if side > 0 else 0.8)
        thick *= np.clip(u * 6, 0, 1) * np.clip((1 - u) * 5, 0, 1) + 0.15
        if side < 0 and V.s < 0:
            thick *= 0.7
        outer = np.stack([ed + side * thick, ys], 1)
        inner = np.stack([ed - side * 12, ys], 1)
        band = np.vstack([outer, inner[::-1]])
        Bb = blob(band, pen.rng, 1.0, 1.2, 22)
        Bt, _ = kit.lobed(Bb, pen.rng, size=(3, 9), width=(14, 26), start=0.0, end=0.45,
                          flow=lambda p, s_=side: math.degrees(math.atan2(-0.3, s_)), hook=0.6, skip=0.45)
        pen.flat(Bt, GOLD)
        ln(pen, outer[1:-1], W_CONT)
        # strands growing out from the hairline, following the band
        with pen.cv.clipped(path_d(Bt)):
            for k_, (y0, L) in enumerate(((-188, 34), (-170, 46), (-150, 30), (-132, 52), (-112, 40), (-92, 48),
                                         (-72, 34), (-52, 42), (-34, 30), (-16, 26))):
                x0 = V.edge(y0, side) - side * 6
                d = A(side * 0.75, 0.5 - k_ * 0.02)
                d = d / np.linalg.norm(d)
                nrm = A(-d[1], d[0])
                pts = np.stack([A(x0, y0) + d * L * t + nrm * 2.5 * math.sin(t * 5 + k_) for t in np.linspace(0, 1, 6)])
                ln(pen, pts, 1.25, pointed=True)
            # a hard darker-yellow shadow where the band meets the skull
            sh_in = np.stack([ed - side * 12, ys], 1)
            sh_out = np.stack([ed + side * 6, ys], 1)
            pen.flat(np.vstack([sh_in, sh_out[::-1]]), "#c9952a")
            # long strands running along the band (gaps varied about 2:1), written per side
            for (a0, a1, off, amp) in ((0.04, 0.30, 0.55, 2.5), (0.12, 0.44, 0.3, 3.0), (0.20, 0.40, 0.75, 2.0),
                                       (0.30, 0.62, 0.45, 3.5), (0.36, 0.52, 0.85, 2.0), (0.46, 0.80, 0.35, 3.0),
                                       (0.58, 0.74, 0.65, 2.0), (0.66, 0.94, 0.5, 3.0), (0.78, 0.92, 0.8, 2.0),
                                       (0.84, 0.98, 0.3, 2.5), (0.08, 0.20, 0.9, 1.5), (0.50, 0.66, 0.15, 1.5),
                                       (0.24, 0.34, 0.2, 1.5), (0.70, 0.86, 0.2, 2.0)):
                seg = sub_curve(catmull_rom(outer, False, 2.0), a0, a1)
                tq = np.interp(np.linspace(a0, a1, len(seg)), np.linspace(0, 1, len(thick)), thick)
                w_ = np.sin(np.linspace(0, math.pi * 3, len(seg))) * amp
                seg = seg - np.stack([side * (tq * off - w_ * 0.3), w_ * 0.2], 1)
                ln(pen, seg, 1.2, pointed=True)
        for u in (0.18, 0.37, 0.55, 0.71, 0.88):  # tips breaking the outer edge
            p0 = sub_curve(catmull_rom(outer, False, 2.0), u, u + 0.01)[0]
            tip = p0 + A(side * 10, -6 + 4 * math.sin(u * 17))
            ln(pen, np.stack([p0 - A(side * 4, 0), (p0 + tip) / 2 + A(0, -2), tip]), 1.15, pointed=True)
    wind = A(1.0, -0.12) if not up else A(0.98, -0.05)
    for i, (y, L, wd, bend, lift) in enumerate(HAIR_CLUMPS):
        x = V.edge(y, 1)
        root = A(x - 6, y)
        d = wind + A(0, lift)
        if up:
            d = A(0.95, -0.15 + 0.12 * i)
            L = L * 1.12
        d = d / np.linalg.norm(d)
        n = A(-d[1], d[0])
        us = np.linspace(0, 1, 14)
        spine = np.array([root + d * L * uu + n * bend * L * math.sin(math.pi * uu * 0.9) * uu for uu in us])
        width = wd * (1 - us ** 1.6) + 1.0
        if up:  # split into separate locks: three narrow sub-locks fanning slightly
            parts = [(-0.3, 0.45, -0.08), (0.0, 0.45, 0.0), (0.3, 0.4, 0.09)]
        else:
            parts = [(0.0, 1.0, 0.0)]
        for (off, wf, fan) in parts:
            dd = d + n * fan
            sp = np.array([root + n * off * wd + dd * L * uu + n * bend * L * math.sin(math.pi * uu * 0.9) * uu
                           for uu in us])
            wdt = width * wf
            left = sp + n * wdt[:, None] / 2
            right = sp - n * wdt[:, None] / 2
            Cc = blob(np.vstack([left, right[::-1]]), pen.rng, 0.4, 1.0, 14)
            pen.flat(Cc, GOLD)
            with pen.cv.clipped(path_d(Cc)):
                pen.flat(np.vstack([right[1:], (right[1:] + n * wdt[1:, None] * 0.32)[::-1]]), "#c9952a")
                for (o, a0, a1, amp) in HAIR_STRANDS[: 7 if wf == 1.0 else 3]:
                    if a0 >= 1.0:
                        continue
                    us2 = np.linspace(a0, min(a1, 1.0), 8)
                    pts = np.array([sp[0] + dd * L * uu + n * (o * wd * wf * (1 - uu ** 1.5) + bend * L *
                                    math.sin(math.pi * uu * 0.9) * uu + amp * math.sin(uu * 9 + o * 7))
                                    for uu in us2])
                    ln(pen, pts, 1.3, pointed=True)
            ln(pen, left[1:], W_CONT * 0.95)
            ln(pen, right[1:], W_CONT * 0.95)
            for (o, a0, a1, amp) in HAIR_STRANDS[3:5]:  # strands escaping past the tip
                if a1 > 1.0 or o == 0.04:
                    tip = sp[-1]
                    pts = np.array([tip + dd * 30 * t + n * (amp * 2 * math.sin(t * 4 + o * 5) + o * 20 * t)
                                    for t in np.linspace(0, 1, 6)])
                    ln(pen, pts, 1.1, pointed=True)


NOSE_SHADE = "#c94b44"


MASTER = """
# ---- right eye (near in three-quarter)
eR.white  F WHITE s : 33 -28, 42 -38, 54 -45, 68 -47, 82 -45, 94 -39, 101 -34, 99 -31, 92 -24, 78 -19, 62 -18, 48 -21, 37 -26
eR.iris   I eR.white s : 64 -31 16
eR.lid    L 8 s : 32 -29, 42 -38, 54 -45, 68 -47.5, 82 -45.5, 94 -40, 102 -34, 116 -29
eR.lo1    L 3 s : 39 -25, 50 -20.5, 61 -18.5
eR.lo2    L 3 s : 67 -18.5, 80 -19.5, 93 -25
eR.la1    L 2.2 s : 47 -20.5, 46 -15.5
eR.la2    L 2.2 s : 57 -18.5, 57 -13.5
eR.la3    L 2.2 s : 71 -18.5, 72 -13.5
eR.la4    L 2.2 s : 83 -21, 85 -16
eR.crease L 4 s : 38 -47, 52 -56, 70 -58, 88 -54, 100 -45
eR.bag1a  L 4 s : 42 -12, 52 -8.5, 62 -7
eR.bag1b  L 4 s : 67 -7, 80 -8, 91 -13
eR.bag2   L 3.5 s : 55 0, 67 3, 80 1.5
eR.cf1    P 2.6 s : 116 -40, 128 -46
eR.cf2    P 2.6 s : 117 -31, 131 -31
eR.cf3    P 2.6 s : 116 -23, 128 -16
eR.sock   L 3.4 s : 104 -53, 114 -45, 120 -33
eR.inner  L 3 s : 30 -37, 26 -29, 29 -20
# ---- left eye (far in three-quarter), placed by hand, not mirrored
eL.white  F WHITE s : -33 -28, -43 -39, -55 -46, -69 -47, -83 -44, -95 -38, -101 -33, -99 -30, -91 -25, -78 -20, -63 -19, -49 -21, -37 -26
eL.iris   I eL.white s : -66 -31 16
eL.lid    L 8 s : -32 -29, -43 -39, -55 -46.5, -69 -47.5, -83 -44.5, -95 -38.5, -102 -33, -117 -28
eL.lo1    L 3 s : -38 -25, -50 -20.5, -63 -19.5
eL.lo2    L 3 s : -68 -19.5, -81 -20.5, -92 -25
eL.la1    L 2.2 s : -47 -21, -47 -16
eL.la2    L 2.2 s : -58 -19.5, -59 -14.5
eL.la3    L 2.2 s : -71 -19.5, -72 -14.5
eL.la4    L 2.2 s : -84 -21.5, -86 -16.5
eL.crease L 4 s : -37 -46, -51 -55, -69 -57, -87 -53, -99 -44
eL.bag1a  L 4 s : -43 -12, -55 -8, -66 -7
eL.bag1b  L 4 s : -71 -7, -83 -9, -93 -14
eL.bag2   L 3.5 s : -58 1, -70 4, -82 1.5, -90 -3
eL.cf1    P 2.6 s : -115 -39, -127 -44
eL.cf2    P 2.6 s : -116 -30, -129 -29
eL.cf3    P 2.6 s : -115 -22, -125 -15
eL.sock   L 3.4 s : -104 -51, -115 -42, -121 -31
eL.inner  L 3 s : -30 -36, -26 -27, -29 -19
# ---- brows: solid black wedges with hair spikes on the top edge
bR F INK s : 32 -62, 50 -65, 72 -66, 94 -63, 112 -59, 126 -54, 120 -66, 114 -74, 108 -77, 104 -84, 96 -86, 88 -90, 82 -89, 74 -93, 64 -92, 58 -97, 52 -91, 42 -87, 36 -82, 30 -74
bL F INK s : -32 -60, -52 -62, -74 -63, -95 -61, -112 -57, -124 -51, -118 -63, -112 -70, -104 -76, -100 -81, -92 -83, -84 -87, -76 -86, -68 -90, -60 -88, -52 -92, -46 -86, -38 -82, -32 -76
# ---- forehead: four broken furrows ~0.045 HH apart following the skull, two frown lines, temple ticks
fh1a L 4 s : -96 -100, -70 -106, -44 -108
fh1b L 4 s : -34 -109, -6 -110.5, 22 -109.5
fh1c L 4 s : 34 -108, 64 -106, 92 -100
fh2a L 4 s : -104 -121, -78 -128, -50 -131, -28 -131.5
fh2b L 4 s : -16 -132, 14 -132.5, 46 -130.5
fh2c L 4 s : 58 -129, 86 -125, 102 -119
fh3a L 4 s : -92 -146, -62 -152, -30 -154
fh3b L 4 s : -18 -154.5, 16 -154.5, 52 -151.5, 84 -146
fh4a L 3.6 s : -60 -169, -30 -173, 0 -174
fh4b L 3.6 s : 10 -174, 40 -172, 66 -167
frR  L 4 s : 8 -88, 10 -76, 7 -64
frL  L 4 s : -9 -90, -11 -76, -8 -62
tR1  L 2.6 s : 138 -104, 142 -94
tR2  L 2.6 s : 142 -86, 146 -76
tR3  L 2.6 s : 139 -70, 143 -62
tL1  L 2.6 s : -136 -100, -140 -90
tL2  L 2.6 s : -140 -82, -144 -72
# ---- nose: a pear hanging from a narrow bridge, the tip ~0.033 HH below the nostrils, lumpier on the right
n.skin   F SKIN n : -10 -18, -13 0, -16 18, -24 30, -34 42, -40 58, -38 76, -30 92, -16 101, 0 104, 14 101, 28 93, 37 78, 42 62, 45 50, 37 40, 26 28, 16 16, 12 0, 9 -18
n.bulb   F NOSE_RED n : -30 48, -38 60, -38 76, -30 92, -16 101, 0 104, 14 101, 28 93, 37 78, 41 62, 38 50, 26 42, 8 40, -14 42
n.cres   F NOSE_SHADE n : -38 76, -30 92, -16 101, 0 104, 14 101, 28 93, 37 78, 30 85, 16 91, 0 93, -16 90, -30 84
n.out    L 5 n : -40 60, -38 76, -30 92, -16 101, 0 104, 14 101, 28 93, 37 78, 42 62, 45 50, 38 40, 26 29
n.bridge L 4 n : 12 -16, 13 2, 17 18, 23 26
n.hookR  H 10 n : 30 62, 42 71, 41 84, 30 90, 20 88
n.hookL  H 10 n : -30 62, -42 71, -41 84, -30 90, -20 88
n.nosR   E INK n : 17 85 13.5 7.5
n.nosL   E INK n : -17 85 13.5 7.5
n.pores  D 3s n : -12 48, 6 56, 18 44, -24 62, 2 70, -6 38, 24 64, 30 40, 34 50, 20 34
n.shR    L 2.6 n : 24 34, 28 42
n.shL    L 2.6 n : -26 36, -30 44
n.root1  L 3 s : -12 -14, 0 -17, 12 -14
n.root2  L 2.6 s : -10 -6, 0 -8.5, 10 -6
# ---- nose-to-jowl folds
nlR L 4 s : 44 80, 60 98, 76 122, 86 146
nlL L 4 s : -44 80, -62 100, -78 124, -88 148
# ---- right cheek: two fold arcs, seven short vertical creases, pores beside the blush, stubble at the beard edge, jowl
cR.f1 L 3.6 s : 52 10, 72 16, 94 14, 114 4
cR.f2 L 3.4 s : 60 24, 82 30, 106 26, 126 14
cR.v1 L 2.6 s : 114 32, 116 42
cR.v2 L 2.6 s : 122 28, 124 40
cR.v3 L 2.6 s : 130 36, 131 48
cR.v4 L 2.6 s : 138 24, 140 36
cR.v5 L 2.6 s : 144 40, 145 52
cR.v6 L 2.6 s : 134 52, 135 62
cR.v7 L 2.6 s : 120 48, 121 58
cR.pores D 3k s : 66 40, 70 52, 140 8, 146 20, 128 66, 112 68, 60 58, 76 64, 150 30
cR.st1 P 2.4 s : 118 100, 119 106
cR.st2 P 2.4 s : 132 82, 133 88
cR.st3 P 2.4 s : 98 126, 99 132
cR.st4 P 2.4 s : 142 58, 143 64
cR.jowl L 3.6 s : 128 66, 138 80, 142 96
# ---- left cheek, placed by hand
cL.f1 L 3.6 s : -54 10, -74 15, -96 12, -116 3
cL.f2 L 3.4 s : -62 25, -84 31, -108 27, -128 16
cL.v1 L 2.6 s : -116 30, -118 41
cL.v2 L 2.6 s : -124 26, -125 38
cL.v3 L 2.6 s : -132 34, -134 46
cL.v4 L 2.6 s : -140 22, -141 33
cL.v5 L 2.6 s : -146 38, -148 50
cL.v6 L 2.6 s : -136 52, -137 63
cL.v7 L 2.6 s : -122 46, -124 57
cL.pores D 3k s : -64 42, -72 54, -142 6, -148 18, -130 62, -114 66, -58 58, -78 66, -152 32
cL.st1 P 2.4 s : -118 98, -120 104
cL.st2 P 2.4 s : -133 80, -134 86
cL.st3 P 2.4 s : -100 124, -101 130
cL.st4 P 2.4 s : -143 56, -144 62
cL.jowl L 3.6 s : -128 64, -140 78, -145 94
# ---- closed mouth (under the moustache) and the chin arc in the beard parting
m.lower F LIP s : -30 152, 0 149, 30 151, 14 164, -16 163
m.line  L 4.5 s : -50 148, -20 151, 18 150, 50 145
m.cR    L 2.6 s : 50 145, 56 152
m.cL    L 2.6 s : -50 148, -56 155
m.chin  L 3.4 b : -16 184, 0 188, 16 184
m.dark  F INK s : -46 147.5, -16 150, 16 149, 44 143.5, 16 152.5, -16 153.5
eR.tail H 8 s : 98 -37, 107 -33, 117 -28
eL.tail H 8 s : -98 -36, -108 -32, -118 -27
uR.f1 L 3.2 s : 40 -2, 58 4, 80 5, 100 0
uR.f2 L 2.8 s : 96 -12, 108 -6, 116 4
uR.f3 L 2.8 s : 30 -6, 34 4, 40 14
uL.f1 L 3.2 s : -40 -2, -58 4, -80 5, -100 -1
uL.f2 L 2.8 s : -96 -12, -108 -5, -117 5
uL.f3 L 2.8 s : -30 -6, -34 4, -41 14
tR.a L 3.2 s : 130 -120, 144 -104, 150 -84
tR.b L 2.6 s : 152 -60, 156 -46
tR.c L 2.6 s : 146 -36, 150 -24
tL.a L 3.2 s : -128 -118, -142 -102, -148 -82
tL.b L 2.6 s : -150 -58, -154 -44
tL.c L 2.6 s : -144 -34, -148 -22
cR.v8 L 2.6 s : 104 46, 105 56
cR.v9 L 2.6 s : 96 58, 97 70
cR.v10 L 2.6 s : 110 76, 111 86
cR.v11 L 2.6 s : 152 64, 153 74
cR.v12 L 2.6 s : 126 88, 127 98
cR.f3 L 3.2 s : 66 44, 84 50, 102 50
cR.f4 L 3 s : 78 72, 96 80, 112 80
cR.b1 L 2.8 s : 140 100, 146 112, 148 126
cR.pores2 D 3k s : 82 84, 94 92, 58 74, 150 82, 116 88, 104 104
cR.st5 P 2.4 s : 106 116, 107 122
cR.st6 P 2.4 s : 124 112, 125 118
cR.st7 P 2.4 s : 150 76, 151 82
cR.st8 P 2.4 s : 86 132, 87 138
cL.v8 L 2.6 s : -106 46, -107 56
cL.v9 L 2.6 s : -98 58, -99 70
cL.v10 L 2.6 s : -112 76, -113 86
cL.v11 L 2.6 s : -154 62, -155 72
cL.v12 L 2.6 s : -128 86, -129 96
cL.f3 L 3.2 s : -68 44, -86 50, -104 50
cL.f4 L 3 s : -80 72, -98 80, -114 80
cL.b1 L 2.8 s : -142 98, -148 110, -150 124
cL.pores2 D 3k s : -84 84, -96 92, -60 74, -152 80, -118 88, -106 104
cL.st5 P 2.4 s : -108 114, -109 120
cL.st6 P 2.4 s : -126 110, -127 116
cL.st7 P 2.4 s : -152 74, -153 80
cL.st8 P 2.4 s : -88 130, -89 136
nb.R L 3 s : 22 -20, 24 -8, 26 4
nb.L L 3 s : -22 -20, -24 -8, -26 4
ch.R L 2.8 s : 150 6, 158 18, 160 30
ch.L L 2.8 s : -150 6, -158 18, -160 30
"""


_COLOURS = None


def _colour(name):
    return globals()[name] if name in globals() else name




MASTER_S, MASTER_ORDER = parse_strokes(MASTER)


def _sh(pts, dx, dy):
    P = pts.copy()
    P[0::2] += dx
    P[1::2] += dy
    return P


EDIT_TEXT = {
    "blink": """
eR.lid  L 8 s : 32 -29, 46 -27.5, 66 -25.5, 86 -27, 102 -33, 112 -30
eL.lid  L 8 s : -32 -29, -46 -27.5, -66 -26, -86 -27.5, -102 -32, -113 -29
eR.bl1  L 2.4 s : 56 -26.5, 55 -20.5
eR.bl2  L 2.4 s : 72 -25.5, 73 -19.5
eR.bl3  L 2.4 s : 88 -28, 90 -22.5
eL.bl1  L 2.4 s : -56 -26.5, -55 -20.5
eL.bl2  L 2.4 s : -72 -26, -73 -20
eL.bl3  L 2.4 s : -88 -28.5, -90 -23
""",
    "half_lid": """
eR.white F WHITE s : 33 -28, 44 -33, 58 -37, 72 -38, 86 -36, 97 -34, 101 -33, 99 -31, 92 -24, 78 -19, 62 -18, 48 -21, 37 -26
eR.lid   L 8 s : 32 -29, 44 -33.5, 58 -37.5, 72 -38.5, 86 -36.5, 98 -34, 112 -30
eL.white F WHITE s : -33 -28, -45 -33, -59 -36.5, -73 -37.5, -87 -35.5, -97 -33, -101 -32, -99 -30, -91 -25, -78 -20, -63 -19, -49 -21, -37 -26
eL.lid   L 8 s : -32 -29, -45 -33.5, -59 -37, -73 -38, -87 -36, -98 -33, -113 -29
""",
    "smug": """
eR.white F WHITE s : 33 -28, 44 -34, 58 -39, 72 -40, 86 -38, 97 -35, 101 -33, 99 -30, 92 -25, 78 -21, 62 -20, 48 -22, 37 -26
eR.iris  I eR.white s : 56 -28 15
eR.lid   L 8 s : 32 -29, 44 -34.5, 58 -39.5, 72 -40.5, 86 -38.5, 98 -35, 112 -31
eL.white F WHITE s : -33 -27, -47 -31, -62 -33, -76 -33, -90 -31, -101 -31, -99 -29, -91 -26, -78 -23, -63 -22, -49 -23, -37 -26
eL.iris  I eL.white s : -74 -28 15
eL.lid   L 8 s : -32 -28, -47 -31.5, -62 -33.5, -76 -33.5, -90 -31.5, -102 -31, -113 -28
m.line   L 4.5 s : -50 149, -18 151, 18 146, 46 136, 56 128
m.cR     L 2.6 s : 56 128, 62 132
m.lower  F LIP s : -30 153, 0 150, 30 148, 16 162, -16 163
cR.f1    L 3.6 s : 52 4, 72 10, 94 8, 114 -2
cR.f2    L 3.4 s : 60 18, 82 24, 106 20, 126 8
cR.dimple L 3.4 s : 62 124, 70 132, 72 142
""",
    "grin": """
eR.white F WHITE s : 33 -29, 44 -36, 58 -41, 72 -42, 86 -40, 97 -36, 101 -35, 98 -33, 90 -30, 76 -28, 62 -27, 48 -28, 37 -29
eR.iris  I eR.white s : 66 -32 15
eR.lid   L 8 s : 32 -29, 44 -36.5, 58 -41.5, 72 -42.5, 86 -40.5, 98 -36, 112 -32
eR.lo1   L 3 s : 40 -28.5, 52 -27.5, 63 -27
eR.lo2   L 3 s : 69 -27, 82 -28.5, 94 -31
eL.white F WHITE s : -33 -29, -45 -36, -59 -41, -73 -42, -87 -40, -97 -36, -101 -34, -98 -32, -90 -29.5, -76 -28, -62 -27, -48 -28, -37 -29
eL.iris  I eL.white s : -64 -32 15
eL.lid   L 8 s : -32 -29, -45 -36.5, -59 -41.5, -73 -42.5, -87 -40.5, -98 -35, -113 -31
eL.lo1   L 3 s : -40 -28.5, -52 -27.5, -63 -27
eL.lo2   L 3 s : -69 -27, -82 -28.5, -94 -31
cR.f1    L 3.6 s : 52 -2, 72 4, 94 2, 114 -8
cR.f2    L 3.4 s : 60 10, 82 16, 106 12, 126 2
cL.f1    L 3.6 s : -54 -2, -74 3, -96 0, -116 -9
cL.f2    L 3.4 s : -62 11, -84 17, -108 13, -128 2
cR.smile L 4 s : 96 104, 108 124, 106 144
cL.smile L 4 s : -96 104, -108 124, -106 144
""",
    "anger": """
bR F INK s : 30 -50, 48 -56, 70 -64, 92 -68, 112 -66, 124 -62, 120 -70, 112 -76, 104 -82, 96 -84, 86 -86, 78 -86, 68 -84, 58 -82, 50 -78, 40 -72, 32 -66, 26 -58
bL F INK s : -30 -50, -48 -56, -70 -64, -92 -68, -112 -66, -124 -62, -120 -70, -112 -76, -104 -82, -96 -84, -86 -86, -78 -86, -68 -84, -58 -82, -50 -78, -40 -72, -32 -66, -26 -58
eR.white F WHITE s : 33 -32, 42 -37, 54 -41, 68 -43, 82 -42, 94 -38, 101 -34, 99 -31, 92 -24, 78 -19, 62 -18, 48 -21, 37 -26
eR.iris  I eR.white s : 64 -28 12
eR.lid   L 7 s : 31 -33, 42 -37.5, 54 -41.5, 68 -43.5, 82 -42.5, 94 -38.5, 102 -34, 112 -30
eL.white F WHITE s : -33 -32, -43 -37, -55 -41, -69 -43, -83 -42, -95 -38, -101 -33, -99 -30, -91 -25, -78 -20, -63 -19, -49 -21, -37 -26
eL.iris  I eL.white s : -66 -28 12
eL.lid   L 7 s : -31 -33, -43 -37.5, -55 -41.5, -69 -43.5, -83 -42.5, -95 -38.5, -102 -33, -113 -29
frR  L 5 s : 9 -92, 12 -74, 8 -56
frL  L 5 s : -10 -94, -13 -74, -9 -56
frM  L 4 s : 0 -84, -1 -70
n.hookR  H 9 n : 33 62, 46 72, 45 84, 32 90, 21 87
n.hookL  H 9 n : -33 62, -46 72, -45 84, -32 90, -21 87
n.nosR   E INK n : 18 85 11 5.4
n.nosL   E INK n : -18 85 11 5.4
nlR L 4.6 s : 48 78, 64 98, 78 122, 86 148
nlL L 4.6 s : -48 78, -66 100, -80 124, -88 150
""",
}


EDIT_DROP = {
    "blink": ["eR.white", "eR.iris", "eR.lo1", "eR.lo2", "eR.la1", "eR.la2", "eR.la3", "eR.la4",
              "eL.white", "eL.iris", "eL.lo1", "eL.lo2", "eL.la1", "eL.la2", "eL.la3", "eL.la4"],
    "smug": ["eL.la1", "eL.la4", "eL.bag2", "m.cR"],
    "grin": ["eR.bag2", "eL.bag2", "eR.la1", "eR.la2", "eR.la3", "eR.la4", "eL.la1", "eL.la2", "eL.la3", "eL.la4",
             "m.line", "m.lower", "m.cR", "m.cL"],
    "anger": ["eR.crease", "eL.crease", "m.line", "m.lower", "m.cR", "m.cL"],
    "shock": ["eR.white", "eR.iris", "eR.lid", "eR.lo1", "eR.lo2", "eR.la1", "eR.la2", "eR.la3", "eR.la4", "eR.crease",
              "eR.bag1a", "eR.bag1b", "eR.bag2", "eL.white", "eL.iris", "eL.lid", "eL.lo1", "eL.lo2", "eL.la1", "eL.la2",
              "eL.la3", "eL.la4", "eL.crease", "eL.bag1a", "eL.bag1b", "eL.bag2", "m.line", "m.lower", "m.cR", "m.cL",
              "fh4a", "fh4b"],
}


EDIT_SHIFT = {
    "smug": {"bR": (2, -16), "bL": (0, 6)},
    "grin": {"bR": (0, -6), "bL": (0, -6)},
    "shock": {"bR": (0, -36), "bL": (0, -34), "fh1a": (0, -26), "fh1b": (0, -26), "fh1c": (0, -26),
              "fh2a": (0, -30), "fh2b": (0, -30), "fh2c": (0, -30), "fh3a": (0, -32), "fh3b": (0, -32),
              "frR": (0, -14), "frL": (0, -14)},
    "neutral": {},
}


# ---- round 6 expressions for the full film, as edits of the master
EDIT_TEXT["grief"] = """
bR F INK s : 30 -86, 48 -84, 70 -76, 92 -68, 112 -60, 124 -55, 118 -63, 100 -71, 80 -80, 60 -89, 44 -95, 32 -94
bL F INK s : -30 -84, -48 -82, -70 -74, -92 -66, -112 -58, -124 -53, -118 -61, -100 -69, -80 -78, -60 -87, -44 -93, -32 -92
eR.white F WHITE s : 33 -27, 44 -32, 58 -35, 72 -36, 86 -34, 97 -31, 101 -30, 99 -28, 92 -23, 78 -18, 62 -17, 48 -20, 37 -25
eR.iris  I eR.white s : 62 -22 15
eR.lid   L 8 s : 32 -28, 44 -32.5, 58 -35.5, 72 -36.5, 86 -34.5, 98 -31.5, 112 -28
eL.white F WHITE s : -33 -27, -45 -32, -59 -35, -73 -36, -87 -34, -97 -31, -101 -30, -99 -28, -91 -23, -78 -19, -63 -18, -49 -20, -37 -25
eL.iris  I eL.white s : -64 -22 15
eL.lid   L 8 s : -32 -28, -45 -32.5, -59 -35.5, -73 -36.5, -87 -34.5, -98 -31.5, -113 -28
frR  L 4 s : 6 -98, 10 -86, 8 -74
frL  L 4 s : -7 -98, -11 -86, -8 -74
gr.fh L 3.6 s : -34 -96, -14 -102, 14 -102, 34 -96
m.line   L 4.5 s : -50 153, -20 147, 18 147, 50 153
m.dark   F INK s : -46 152, -18 148, 18 148, 46 152, 18 151, -18 151
m.cR     L 2.6 s : 50 153, 54 160
m.cL     L 2.6 s : -50 153, -54 160
"""
EDIT_DROP["grief"] = ["eR.crease", "eL.crease"]
EDIT_TEXT["relief"] = """
eR.lid  L 8 s : 32 -27, 46 -23.5, 66 -22, 86 -24, 102 -30, 112 -28
eL.lid  L 8 s : -32 -27, -46 -23.5, -66 -22, -86 -24.5, -102 -30, -113 -27
eR.bl1  L 2.4 s : 56 -23, 55 -17
eR.bl2  L 2.4 s : 72 -22, 73 -16
eL.bl1  L 2.4 s : -56 -23, -55 -17
eL.bl2  L 2.4 s : -72 -22.5, -73 -16.5
m.o     E MOUTH_IN s : 4 151 8 5.5
m.orim  L 3.4 s : -6 149, 0 145, 8 145, 14 150, 10 156, 0 157, -5 153
"""
EDIT_DROP["relief"] = ["eR.white", "eR.iris", "eR.lo1", "eR.lo2", "eR.la1", "eR.la2", "eR.la3", "eR.la4",
                       "eL.white", "eL.iris", "eL.lo1", "eL.lo2", "eL.la1", "eL.la2", "eL.la3", "eL.la4",
                       "m.line", "m.lower", "m.dark", "m.cR", "m.cL", "frR", "frL"]
EDIT_SHIFT["relief"] = {"bR": (0, 5), "bL": (0, 5)}
EDIT_TEXT["wonder"] = """
eR.white F WHITE s : 33 -29, 42 -42, 54 -50, 68 -52, 82 -50, 94 -43, 101 -35, 99 -31, 92 -22, 78 -16, 62 -15, 48 -18, 37 -24
eR.iris  I eR.white s : 66 -32 16
eR.lid   L 7 s : 32 -30, 42 -42.5, 54 -50.5, 68 -52.5, 82 -50.5, 94 -43.5, 102 -35, 112 -31
eL.white F WHITE s : -33 -29, -43 -42, -55 -50, -69 -52, -83 -49, -95 -42, -101 -34, -99 -30, -91 -23, -78 -17, -63 -16, -49 -18, -37 -24
eL.iris  I eL.white s : -66 -32 16
eL.lid   L 7 s : -32 -30, -43 -42.5, -55 -50.5, -69 -52.5, -83 -49.5, -95 -42.5, -102 -34, -113 -30
"""
EDIT_DROP["wonder"] = ["m.line", "m.lower", "m.dark", "m.cR", "m.cL", "frR", "frL"]
EDIT_SHIFT["wonder"] = {"bR": (0, -14), "bL": (0, -14), "eR.crease": (0, -6), "eL.crease": (0, -6)}
for _k in ("grin", "anger", "shock"):
    EDIT_DROP[_k] = list(EDIT_DROP.get(_k, [])) + ["m.dark"]
for _k in ("shock",):
    EDIT_DROP[_k] = list(EDIT_DROP[_k]) + ["eR.tail", "eL.tail"]
EDIT_DROP["blink"] = list(EDIT_DROP.get("blink", []))

MASTER_34 = """
# near eye larger, far eye narrower and tucked behind the nose bridge
eR.white  F WHITE s : 30 -28, 40 -40, 54 -48, 70 -50, 86 -47, 98 -40, 106 -33, 103 -30, 94 -22, 78 -17, 60 -16, 44 -19, 34 -25
eR.iris   I eR.white s : 62 -32 17.5
eR.lid    L 8 s : 29 -29, 40 -40, 54 -48.5, 70 -51, 86 -48, 98 -41, 107 -34, 118 -30
eR.lo1    L 3 s : 37 -23, 49 -18, 61 -16.5
eR.lo2    L 3 s : 67 -16.5, 81 -17.5, 96 -23
eL.white  F WHITE s : -38 -28, -46 -36, -56 -41, -68 -42, -80 -39, -90 -34, -94 -31, -91 -28, -82 -24, -70 -21, -58 -21, -47 -23, -40 -26
eL.iris   I eL.white s : -60 -31 13
eL.lid    L 8 s : -37 -29, -46 -36.5, -56 -41.5, -68 -42.5, -80 -39.5, -90 -34, -96 -31, -104 -28
eL.lo1    L 3 s : -42 -24, -52 -21.5, -61 -21
eL.lo2    L 3 s : -66 -21, -77 -22, -88 -26
# the nose: a one-sided wedge, bridge on the far side, kept inside the cheek line
n.bridge  L 4.5 n : -12 -18, -14 4, -18 22, -26 36
n.shL     L 2.6 n : -30 40, -36 52
# far cheek foreshortened: fewer, shorter marks
cL.f2     L 3 s : -62 25, -80 30, -98 27
cL.v4     L 2.4 s : -122 24, -123 32
"""
MASTER_34 += """
cR.t1 L 3.2 s : 104 -8, 122 0, 136 14, 144 30
cR.t2 L 3 s : 112 20, 128 30, 140 44, 146 60
cR.tv1 L 2.6 s : 132 48, 133 60
cR.tv2 L 2.6 s : 140 58, 141 70
cR.tv3 L 2.6 s : 124 64, 125 76
cR.tv4 L 2.6 s : 146 40, 147 52
cR.tv5 L 2.6 s : 116 44, 117 54
cR.tv6 L 2.6 s : 136 78, 137 88
cR.tjowl L 3.4 s : 130 92, 142 106, 148 124
tR.t1 L 2.6 s : 150 -110, 154 -98
tR.t2 L 2.6 s : 156 -92, 160 -80
tR.t3 L 2.6 s : 158 -72, 161 -60
"""
MASTER_34_DROP = ["cL.v5", "cL.v6", "cL.v11", "cL.v12", "cL.st7", "cL.b1", "tL.b", "tL.c", "eL.cf3", "cL.pores2", "nb.L"]
MASTER34_S, MASTER34_ORDER = parse_strokes(MASTER_34)


# profile: only the near (screen-left-facing) side is drawn; the far side's features are dropped and
# the nose breaks the contour (profile is the one view where it may)
PROFILE_DROP_PREFIX = ("eL.", "bL", "cL.", "uL.", "tL", "nlL", "nb.L", "ch.L", "n.hookL", "n.nosL", "n.shL")
PROFILE_DROP = ["n.bridge"]


def strokes_for(expr, view="front"):
    S = {k: dict(v) for k, v in MASTER_S.items()}
    order = list(MASTER_ORDER)
    if view == "profile":
        for sid in [k for k in S if k.startswith(PROFILE_DROP_PREFIX)] + PROFILE_DROP:
            S.pop(sid, None)
    if view == "34":
        for sid in MASTER_34_DROP:
            S.pop(sid, None)
        for sid in MASTER34_ORDER:
            if sid not in S:
                order.append(sid)
            S[sid] = dict(MASTER34_S[sid])
    base = expr.replace("_q1", "").replace("_q2", "")
    for sid in EDIT_DROP.get(base, []):
        S.pop(sid, None)
    for sid, (dx, dy) in EDIT_SHIFT.get(base, {}).items():
        if sid in S:
            S[sid]["pts"] = _sh(S[sid]["pts"], dx, dy)
    if base in EDIT_TEXT:
        E, eorder = parse_strokes(EDIT_TEXT[base])
        for sid in eorder:
            if sid not in S:
                order.append(sid)
            S[sid] = E[sid]
    return [(sid, S[sid]) for sid in order if sid in S]


def _proj(V, surf, P, nz):
    if surf == "n":
        return V(P, dz=nz(P[:, 1]))
    if surf == "m":
        return V(P, dz=24)
    if surf == "b":
        return V(P, dz=14)
    return V(P)


def _nz(y):
    return np.interp(np.asarray(y, float), [-45, -10, 22, 48, 74, 104], [0, 24, 52, 74, 64, 34])


def draw_authored(pen, V, e, only=None, skip=()):
    """Draw the authored strokes of this expression. only / skip: sets of id prefixes."""
    whites = {}
    n_drawn = 0
    for sid, st in strokes_for(e.name, getattr(V, "vname", "34" if V.yaw else "front")):
        if only and not any(sid.startswith(p) for p in only):
            continue
        if any(sid.startswith(p) for p in skip):
            continue
        k, w, surf, nums = st["kind"], st["w"], st["surf"], st["pts"]
        if k in ("E", "I"):
            if k == "E":
                cx, cy, rx, ry = nums
            else:
                cx, cy, rx = nums
                ry = rx
            a = np.linspace(0, 2 * math.pi, 28, endpoint=False)
            P = np.stack([cx + rx * np.cos(a), cy + ry * np.sin(a)], 1)
        else:
            P = nums.reshape(-1, 2)
        mid = P[len(P) // 2]
        if surf == "s" and V.facing(float(mid[0]), float(mid[1])) < 0.18:
            continue
        Q = _proj(V, surf, P, _nz)
        if k == "F":
            Qb = blob(Q, pen.rng, 0.15, 0.6, 10) if len(Q) > 3 else Q
            pen.flat(Qb, _colour(w))
            if sid.endswith(".white"):
                whites[sid] = Qb
        elif k == "E":
            pen.flat(Q, _colour(w))
        elif k == "I":
            wq = whites.get(w)
            if wq is not None:
                with pen.cv.clipped(path_d(wq)):
                    pen.flat(Q, INK)
        elif k == "H":
            C = catmull_rom(Q, False, 1.0)
            Nn = normals(C)
            hw = float(w) / 2.35 / 2
            prof = hw * np.sin(np.linspace(0.12, math.pi * 0.72, len(C))) ** 0.7 + 0.35
            pen.flat(np.vstack([C + Nn * prof[:, None], (C - Nn * prof[:, None])[::-1]]), INK)
        elif k == "D":
            r = float(w[:-1]) / 2.35 / 2
            col = INK if w[-1] == "k" else SKIN_SHADE
            for p in Q:
                pen.flat(np.array([p + r * np.array([math.cos(t), 0.9 * math.sin(t)]) for t in
                                   np.linspace(0, 6.28, 8)[:-1]]), col)
        else:
            wu = float(w) / 2.35
            g_ = pen.guard is not None and not sid.endswith(".lid") and not sid.startswith("n.out")
            if k == "P":
                pen.line(Q, wu, taper=(0.25, 0.6), tip=0.25, swell=0.25, wobble=0.15, guard=g_, min_len=3)
            else:
                pen.line(Q, wu, taper=(0.1, 0.1), tip=0.85, swell=0.28, wobble=0.15, max_taper=2.0, guard=g_, min_len=3)
        n_drawn += 1
    return n_drawn








BEARD_FLOWS = [
    A((92, 168), (130, 200), (120, 262), (70, 312)), A((132, 110), (162, 170), (140, 250), (96, 306)),
    A((150, 48), (168, 120), (160, 210), (124, 286)), A((56, 176), (78, 220), (60, 280), (26, 322)),
    A((20, 182), (24, 240), (10, 326)),
    A((-92, 168), (-128, 204), (-118, 262), (-70, 312)), A((-132, 112), (-160, 172), (-140, 252), (-96, 306)),
    A((-150, 50), (-168, 122), (-160, 212), (-124, 286)), A((-56, 176), (-78, 222), (-60, 282), (-26, 322)),
    A((-20, 182), (-24, 240), (-10, 326)),
]




def beard_density(p):
    """x3 along the outer edge, under the moustache corners and along the second-tone boundary; x1/3 on the
    centre of the front plane."""
    d_edge = _seg_dist(p, catmull_rom(BEARD_OUT, False, 4.0))
    d_corner = min(np.linalg.norm(p - A(92, 172)), np.linalg.norm(p - A(-92, 172)))
    d_tone = _seg_dist(p, A((-100, 176), (-50, 192), (0, 194), (50, 192), (100, 176)))
    d_tone = min(d_tone, _seg_dist(p, A((116, 120), (126, 180), (118, 250), (100, 300))))
    w = 1.0
    if d_edge < 18 or d_corner < 34 or d_tone < 10:
        w = 3.0
    if abs(p[0]) < 48 and 200 < p[1] < 290:
        w = 0.33
    return w


def _beard_poly():
    return np.vstack([BEARD_OUT, BEARD_IN])


MUS_FLOWS = [A((4, 88), (40, 98), (76, 120), (94, 156)), A((4, 104), (36, 116), (66, 138), (86, 160)),
             A((-4, 88), (-40, 98), (-76, 120), (-94, 156)), A((-4, 104), (-36, 116), (-66, 138), (-86, 160))]


HAIR_FLOWS_R = [A((150, -190), (200, -200), (260, -210), (320, -214)), A((168, -120), (220, -126), (280, -130), (330, -128)),
                A((172, -60), (214, -54), (260, -44), (300, -30))]


MUS_HAIRS = [(0.03, 0.80, 0.05, 1.5), (0.09, 0.62, 0.10, 1.2), (0.14, 0.86, 0.04, 1.8), (0.20, 0.55, 0.30, 1.0),
             (0.25, 0.90, 0.06, 2.0), (0.31, 0.70, 0.18, 1.4), (0.37, 0.92, 0.05, 2.2), (0.42, 0.60, 0.34, 1.2),
             (0.48, 0.88, 0.08, 2.0), (0.54, 0.74, 0.20, 1.6), (0.60, 0.94, 0.06, 2.2), (0.66, 0.58, 0.36, 1.2),
             (0.72, 0.90, 0.10, 2.0), (0.78, 0.70, 0.22, 1.6), (0.84, 0.92, 0.08, 1.8), (0.90, 0.64, 0.30, 1.2),
             (0.95, 0.80, 0.12, 1.4)]


def closeup(expr: str, view: str = "34", rim: bool = False, frac: float = 0.56, bg: str = "#1f4fb8"):
    """A 1080 x 1920 frame of the head alone, head height = frac of the frame height."""
    from PIL import Image
    s = 1920 * frac / HH
    W, H = 1080 / s, 1920 / s
    cx = -40.0 if view == "34" else 0.0
    cy = (CROWN + CHIN) / 2 + 40
    cv = draw_head(expr, scale=s, view=view, rim=rim)
    rgba = Image.fromarray(cv.render())
    im = Image.new("RGBA", (1080, 1920), bg)
    ox = int(round((cv.x0 - (cx - W / 2)) * s))
    oy = int(round((cv.y0 - (cy - H / 2)) * s))
    src = rgba.crop((max(-ox, 0), max(-oy, 0), max(-ox, 0) + 1080, max(-oy, 0) + 1920))
    im.alpha_composite(src, (max(ox, 0), max(oy, 0)))
    return im.convert("RGB"), dict(s=s, x0=cx - W / 2, y0=cy - H / 2)


# ============================================================================ hands

def draw_hand(near: bool, pose: str, scale: float = HAND_SCALE) -> Canvas:
    """The captain's hands from the shared framework (toon.draw.character.draw_hand): wedge palm with an
    angular knuckle line, fingers tapering to ~70%, one continuous outline, doubled crease ticks, pale nails.
    Poses: grip (round the oar at y = GRIP_Y), fist, open, point, pat."""
    from toon.draw import character as _ch
    pal = {"SKIN": SKIN, "SKIN_FAR": "#e47a66", "SKIN_SHADE": SKIN_SHADE, "SKIN_LIGHT": SKIN_LIGHT}
    return _ch.draw_hand(pal, near, pose, scale, GRIP_Y)


# ============================================================================ costume

def _plaid(pen, base, box, step: float = 47.0, sway: float = 4.0) -> None:
    """Blue plaid on lilac that follows the form: verticals spaced as on a cylinder (crowding toward the
    edges) and bowing over the chest; horizontals sagging as arcs round the body. 2-3 px cobalt lines,
    grid ~0.08 HH."""
    x0, y0, x1, y1 = box
    cxm = (x0 + x1) / 2
    R = (x1 - x0) / 2
    with pen.cv.clipped(path_d(base)):
        n = max(3, int((x1 - x0) / step))
        for th in np.linspace(-1.35, 1.35, n):
            x = cxm + R * math.sin(th)
            ys = np.linspace(y0, y1, 14)
            bow = R * 0.10 * math.sin(th) * np.sin(np.linspace(0, math.pi, 14))
            pts = np.stack([x + bow + sway * np.sin(ys / 80 + x), ys], 1)
            pen.line(pts, 1.25, color=COBALT, opacity=0.95, tip=0.85, taper=(0.03, 0.03), swell=0.15, wobble=0.5)
        for y in np.arange(y0, y1, step):
            xs = np.linspace(x0, x1, 16)
            u = (xs - cxm) / max(R, 1)
            sag = R * 0.22 * (1 - np.sqrt(np.clip(1 - u * u, 0, 1)))
            pts = np.stack([xs, y + R * 0.10 - sag * -1 + 14 * u * u + sway * np.sin(xs / 90 + y)], 1)
            pen.line(pts, 1.25, color=COBALT, opacity=0.95, tip=0.85, taper=(0.03, 0.03), swell=0.15, wobble=0.5)


for _fn in ("draw_torso",):
    _src = _inspect.getsource(getattr(_base, _fn))
    _src = _src.replace("26, lambda p: -8 + (p[1] + 380) * 0.04, (22, 46), B_FEATURE * 0.85,\n                   min_dist=40",
                        "4, lambda p: -8 + (p[1] + 380) * 0.04, (90, 170), B_FEATURE * 0.85,\n                   min_dist=120")
    exec(compile(_src, f"cast2:{_fn}", "exec"), globals())  # noqa: S102
_src = _inspect.getsource(_base.draw_leg).replace("COBALT", "TROUSER").replace("DEEP", "TROUSER_SHADE")
exec(compile(_src, "cast2:draw_leg", "exec"), globals())  # noqa: S102


# ============================================================================ rim light

def rim_variant(sp: Sprite, side: int = 1, frac: float = 0.45, width_units: float = 6.0) -> Sprite:
    """Backlit variant: every flat colour is swapped for its own second tone (skin -> skin shade, cream beard
    -> cool lilac-grey, gold -> dark gold, lilac shirt -> deeper lilac, brown -> dark brown), and on the lit
    side (top and screen right) a 4-6 px #f0a070 line REPLACES the ink contour over ~30-50% of the
    silhouette (crown, back of skull, beard edge, shoulder)."""
    import cv2
    pairs = [(SKIN, SKIN_SHADE), ("#e47a66", "#c4503f"), (SKIN_LIGHT, SKIN), (BLUSH, "#c4503f"), (NOSE_RED, "#c94b44"),
             (BEARD, "#b9b6cf"), (BEARD_SHADE, "#9c98b8"), (STAIN, "#a98a45"), (GOLD, "#b9852a"), (LILAC, "#a493c6"),
             (COBALT, "#173c8c"), (TROUSER, TROUSER_SHADE), (WHITE, "#b7add6"), (CREAM, "#c9b98f"),
             (SKIN_SHADE, "#c4503f")]
    rgba = sp.rgba.copy()
    a = rgba[..., 3] > 128
    if not a.any():
        return sp
    rgb = rgba[..., :3].astype(np.int32)
    src = np.array([_rgb(p[0]) for p in pairs])
    dst = np.array([_rgb(p[1]) for p in pairs])
    flat = rgb[a]
    d = ((flat[:, None, :] - src[None]) ** 2).sum(-1)
    j = d.argmin(1)
    close = d[np.arange(len(j)), j] < 45 ** 2
    out = flat.copy()
    out[close] = dst[j[close]]
    rgb2 = rgb.copy()
    rgb2[a] = out
    rgba[..., :3] = rgb2.astype(np.uint8)
    wpx = max(3, int(round(width_units * sp.px_per_unit)))
    er = cv2.erode(a.astype(np.uint8), np.ones((2 * wpx + 1, 2 * wpx + 1), np.uint8)).astype(bool)
    band = a & ~er
    ys, xs = np.nonzero(a)
    cx = np.percentile(xs, 50)
    wid = xs.max() - xs.min()
    hgt = ys.max() - ys.min()
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    # lit side only: the screen-right half above the lower third (crown, back of skull, far beard, shoulder);
    # the shaded side keeps its ink contour
    lit = ((xx - cx) * side > 0.12 * wid) & (yy < ys.min() + (0.35 + frac) * hgt)
    sel = band & lit
    r, g, b = _rgb(RIM)
    rgba[sel, 0], rgba[sel, 1], rgba[sel, 2] = r, g, b
    return Sprite(sp.name + "_rim", rgba, sp.pivot, sp.px_per_unit)


# ============================================================================ rig wiring

_V34 = View(YAW_34)
PROFILE_NECK = (float(np.mean(View(YAW_PROFILE).silhouette(205, 215, 2)[:, 0])), 215.0)
NECK_PIVOT = (float(np.mean(_V34.silhouette(205, 215, 2)[:, 0])), 215.0)
SHOCK_EYE_PIVOTS = {"near": tuple(View(YAW_34, 72, 0.12)(A((67.0, EYE_Y - 8)))[0]),
                    "far": tuple(View(YAW_34, 72, 0.12)(A((-67.0, EYE_Y - 8)))[0])}
WISP_PIVOT = (_V34.edge(-150, 1) - 10, -150.0)
HEAD_NAMES = ["neutral", "blink", "half_lid", "smug", "grin", "shock", "anger", "grief", "relief", "wonder"]
PROFILE_HEADS = ["neutral", "shock"]
HAND_POSES = ("grip", "open", "fist", "point", "pat")


def draw_wisps(scale: float = 3.0) -> Canvas:
    """Two loose strands that sway with the wind off the near fringe clump (own layer)."""
    cv = Canvas((WISP_PIVOT[0] - 20, WISP_PIVOT[1] - 60, WISP_PIVOT[0] + 160, WISP_PIVOT[1] + 30), scale=scale, pad=6)
    pen = Pen(cv, "captain2b", "wisps")
    p = A(*WISP_PIVOT)
    for k, (dx, dy) in enumerate(((120, -30), (100, 10))):
        tip = p + A(dx, dy)
        ln(pen, A(p, (p + tip) / 2 + [0, -10 + 12 * k], tip), W_TICK * 1.3, pointed=True)
    return cv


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
    Bone("wisps", "head", (WISP_PIVOT[0] - NECK_PIVOT[0], WISP_PIVOT[1] - NECK_PIVOT[1]), "wisps", 7.6),
    Bone("arm_far_fore", "arm_far_up", (0, UPPER_ARM), "forearm_far", 8),
    Bone("hand_far", "arm_far_fore", (0, FOREARM), "hand_far_grip", 10, scale=HAND_SIZE),
    Bone("arm_near_up", "torso", SHOULDER_NEAR, "upper_arm_near", 11),
    Bone("yoke_near", "torso", SHOULDER_NEAR, "yoke_near", 11.5),
    Bone("arm_near_fore", "arm_near_up", (0, UPPER_ARM), "forearm_near", 12),
    Bone("hand_near", "arm_near_fore", (0, FOREARM), "hand_near_grip", 13, scale=HAND_SIZE),
]
_SPRITES = {}
_RIM_PARTS = ("torso", "upper_arm_near", "upper_arm_far", "forearm_near", "forearm_far", "hand_near_grip",
              "hand_far_grip", "hand_near_open", "hand_far_open", "leg_near", "leg_far", "yoke_near", "wisps")


def _cached2(fn):
    try:
        from toon.stage.spritecache import cached_sprite
    except ImportError:
        return fn
    return cached_sprite(fn)


@_cached2
def _build_sprites(lod: str, kit_hash: str) -> dict[str, Sprite]:
    k = 1.0 if lod == "close" else 1.5
    sp: dict[str, Sprite] = {}
    for h in HEAD_NAMES + ["shock_q1", "shock_q2"]:
        sp[f"head_{h}"] = draw_head(h, k=k, scale=HEAD_SCALE2).sprite(f"head_{h}", NECK_PIVOT)
        sp[f"head_front_{h}"] = draw_head(h, k=k, view="front", scale=HEAD_SCALE2).sprite(f"head_front_{h}", (0.0, 215.0))
    for side, piv in SHOCK_EYE_PIVOTS.items():
        sp[f"eye_shock_{side}"] = draw_head("shock", k=k, eyes_only=side, scale=HEAD_SCALE2).sprite(f"eye_shock_{side}", piv)
    sp["head_back"] = draw_head_back2().sprite("head_back", (0.0, 215.0))
    for h in PROFILE_HEADS:
        sp[f"head_profile_{h}"] = draw_head(h, k=k, view="profile", scale=HEAD_SCALE2).sprite(f"head_profile_{h}",
                                                                                              PROFILE_NECK)
    for name, fn, piv in PROPS:
        sp[name] = fn().sprite(name, piv)
    sp["wisps"] = draw_wisps().sprite("wisps", WISP_PIVOT)
    sp["torso"] = draw_torso().sprite("torso", (0, 0))
    sp["torso_back"] = draw_torso(back=True).sprite("torso_back", (0, 0))
    for side, near in (("near", True), ("far", False)):
        sp[f"upper_arm_{side}"] = draw_upper_arm(near).sprite(f"upper_arm_{side}", (0, 0))
        sp[f"forearm_{side}"] = draw_forearm(near).sprite(f"forearm_{side}", (0, 0))
        for pose_ in HAND_POSES:
            sp[f"hand_{side}_{pose_}"] = draw_hand(near, pose_).sprite(f"hand_{side}_{pose_}", (0, 0))
        sp[f"leg_{side}"] = draw_leg(near).sprite(f"leg_{side}", (0, 0))
    sp["oar"] = draw_oar().sprite("oar", (0, 0))
    sp["yoke_near"] = draw_yoke().sprite("yoke_near", (0, 0))
    for name in list(sp):
        if name in [f"head_{h}" for h in HEAD_NAMES] or name in _RIM_PARTS or name.startswith("head_profile_"):
            sp[name + "_rim"] = rim_variant(sp[name], side=1)
    return sp


def build_sprites(lod: str = "close") -> dict[str, Sprite]:
    if lod not in _SPRITES:
        _SPRITES[lod] = _build_sprites(lod, _kit_hash() + "|cast2c")
    return _SPRITES[lod]


def captain_rig(lod: str = "close") -> Rig:
    return Rig(BONES, build_sprites(lod))


_pose_base = pose


def pose(*args, rim: bool = False, front: bool = False, profile: bool = False, props=(), **kw) -> list[Placed]:
    """cast.pose with two optional extras: rim=True swaps in the lit-side rim variants (backlit shots),
    front=True uses the frontal head drawings (for straight-on close-ups)."""
    pl = _pose_base(*args, **kw)
    pl = pl + [p for p in props]
    if not (rim or front or profile):
        return pl
    sp = build_sprites(kw.get("lod", "close"))
    out = []
    for p in pl:
        name = p.sprite.name
        if front and name.startswith("head_") and not name.startswith("head_back"):
            name = name.replace("head_", "head_front_", 1)
        if profile and name.startswith("head_") and not name.startswith("head_back"):
            cand = name.replace("head_", "head_profile_", 1)
            name = cand if cand in sp else name
        if rim and name + "_rim" in sp:
            name = name + "_rim"
        if name != p.sprite.name and name in sp:
            p = replace(p, sprite=sp[name])
        out.append(p)
    return out


def shock_recoil(t: float = 1.0, root=(0.0, 0.0), z: float = 0.0, lod: str = "close", fps: float = 24.0,
                 overshoot: float = 1.0, fear_tremble: bool = False) -> list[Placed]:
    """C6: blink set-up (2 frames shut, 2 half-lid), then the snap: head back, torso tilted back ~14 deg,
    both arms thrown up and out, disc eyes growing ~10% over 3 frames, and the oar FLYING out of his hand
    (up and away, spinning); then a tremble. Same signature as cast.shock_recoil."""
    f = t * fps
    if f < 2:
        return pose("blink", breath=t / 4.0, root=root, z=z, lod=lod)
    if f < 4:
        return pose("half_lid", breath=t / 4.0, root=root, z=z, lod=lod)
    ts = t - 4 / fps
    tau = ts + 2.5 / fps
    k_spring = _spring(tau, freq=14.0, damp=6.0)
    k_clean = 1.0 - math.exp(-14.0 * tau) * (1.0 + 14.0 * tau)
    k = k_clean + overshoot * (k_spring - k_clean)
    tremble = 0.8 * math.sin(t * 2 * math.pi * 9) if ts > 0.5 else 0.0
    grow = 1.0 + 0.1 * min(1.0, ts * fps / 3.0)
    lean = 15.0 * k + tremble * 0.5
    near = (-10.0 - 38.0 * k + tremble, 0.97)
    far = (-170.0 + 38.0 * k - tremble, 0.97)
    # the oar leaves the hand: thrown up and to screen left on an arc, spinning, falling back by ~0.8 s
    u = min(1.0, ts / 0.8)
    g = A(-330.0, -540.0) + A(-420.0 * u, -560.0 * u + 760.0 * u * u)
    oar = OarPose(grip=(float(g[0]), float(g[1])), angle=24.0 - 150.0 * u, swing=0.0)
    head = "shock"
    if fear_tremble and ts > 0.5:
        head = ("shock", "shock_q1", "shock", "shock_q2")[int(f / 2) % 4]
    return pose(head, lean=lean, head_tilt=10.0 * k + tremble, hands=("open", "open"),
                reach={"near": near, "far": far}, oar=oar, root=root, z=z, lod=lod, eye_grow=grow)


# ============================================================================ back of head, props, story poses

def draw_head_back2(scale: float = 3.0) -> Canvas:
    """The back of the head for the new design (C5 / over-the-shoulder): the knobbly skull from behind,
    the sun-bleached band wrapping it ear to ear with strands and the wind-swept clumps on screen left (the
    mirror of the front view), both ears with the hoop, the cream beard showing either side of the neck,
    neck creases. Pivot: the neck (0, 215)."""
    V = View(0.0)
    cv = Canvas((-300, -330, 360, 470), scale=scale, pad=6)
    pen = Pen(cv, "captain2d", "head_back")
    # beard tufts showing past the jaw on both sides, behind the head
    for side in (1, -1):
        tuft = A((side * 120, 110), (side * 176, 140), (side * 188, 230), (side * 150, 300), (side * 112, 250))
        C = blob(tuft, pen.rng, 1.2, 1.4, 20)
        pen.flat(C, BEARD)
        with pen.cv.clipped(path_d(C)):
            pen.flat(np.vstack([tuft[1:4], tuft[1:4][::-1] + A(-side * 14, 0)]), BEARD_SHADE)
        for k in range(9):
            a0 = tuft[0] + (tuft[3] - tuft[0]) * (k / 9) + A(side * 18, 0)
            pen.line(np.stack([a0, a0 + A(side * 6, 14), a0 + A(side * 4, 28)]), 1.2, taper=(0.2, 0.6), tip=0.3)
        pen.line(np.vstack([C, C[:2]]), 1.8, taper=(0.1, 0.1), tip=0.85, swell=0.25, wobble=0.2)
    # the skull from behind (mirror of the front shell) and the neck
    # from behind: the skull down to the nape (y ~ 110), then a thick neck into the collar
    sil = V.silhouette(y1=110)
    sil[:, 0] *= -1
    neck = blob(A((-104, 70), (104, 70), (112, 200), (130, 300), (-130, 300), (-112, 200)), pen.rng, 1.0, 1.5, 30)
    pen.flat(neck, SKIN)
    with pen.cv.clipped(path_d(neck)):
        pen.flat(A((60, 60), (200, 60), (200, 320), (80, 320)), SKIN_SHADE)
    pen.line(neck[neck[:, 1] > 100], 1.8, taper=(0.1, 0.1), tip=0.85, swell=0.28, wobble=0.25)
    pen.flat(sil, SKIN)
    with pen.cv.clipped(path_d(sil)):  # shade on the turned side of the dome, following its curve
        arcp = np.array([(60 + 40 * math.sin(math.pi * u), -240 + 360 * u) for u in np.linspace(0, 1, 12)])
        pen.flat(np.vstack([arcp, A((260, 120), (260, -240))]), SKIN_SHADE)
    pen.line(np.vstack([sil, sil[:2]]), 1.8, taper=(0.1, 0.1), tip=0.85, swell=0.28, wobble=0.25)
    for y in (150, 178, 206, 236):  # neck creases, broken, bowing with the neck
        pen.line(A((-80, y - 4), (-36, y + 4), (-4, y + 5)), 1.6, taper=(0.1, 0.1), tip=0.85)
        pen.line(A((14, y + 5), (52, y + 2), (88, y - 6)), 1.6, taper=(0.1, 0.1), tip=0.85)
    for (x, y) in ((-60, -170), (30, -190), (80, -150), (-20, -120)):  # sun spots / peeling on the crown
        pen.flat(np.array([A(x, y) + A(4 * math.cos(t), 3 * math.sin(t)) for t in np.linspace(0, 6.28, 8)[:-1]]), SKIN_LIGHT)
    # the band of hair round the back, ear to ear, strands growing down and out
    band_y = np.linspace(-120, 30, 20)
    for side in (1, -1):
        ed = np.array([float(half_w(y, -side)) * side for y in band_y])
    # a horseshoe band at ear height: arched top edge, ragged lower edge hanging over the nape
    band_y = np.linspace(-90, 96, 20)
    band = np.vstack([np.array([(float(half_w(min(y, 60), 1)) + 12, y) for y in band_y]),
                      np.array([(x, 118 + 8 * math.sin(x / 30)) for x in np.linspace(150, -150, 16)]),
                      np.array([(-float(half_w(min(y, 60), -1)) - 12, y) for y in band_y[::-1]]),
                      np.array([(x, -40 - 50 * math.cos(x / 110)) for x in np.linspace(-150, 150, 16)])])
    Bb = blob(band, pen.rng, 1.5, 1.4, 30)
    Bt, _ = kit.lobed(Bb, pen.rng, size=(3, 9), width=(14, 26), start=0.0, end=1.0, flow=lambda q: 90.0, hook=0.5,
                      skip=0.5)
    pen.flat(Bt, GOLD)
    with pen.cv.clipped(path_d(Bt)):
        pen.flat(np.array([(x, -40 - 50 * math.cos(x / 110) + 14) for x in np.linspace(-160, 160, 16)] +
                          [(x, -40 - 50 * math.cos(x / 110) - 4) for x in np.linspace(160, -160, 16)]), "#c9952a")
        for x0 in np.linspace(-140, 140, 22):
            L = 40 + 40 * abs(math.sin(x0 * 0.7))
            top = -36 - 50 * math.cos(x0 / 110)
            pen.line(np.stack([A(x0, top), A(x0 + 4, top + L * 0.5), A(x0 - 2, top + L)]), 1.2, taper=(0.2, 0.6),
                     tip=0.25, swell=0.25, wobble=0.2)
    pen.line(np.vstack([Bt, Bt[:2]]), 1.9, taper=(0.1, 0.1), tip=0.85, swell=0.25, wobble=0.2)
    # the wind-swept clumps (screen left from behind)
    for i, (y, L, wd) in enumerate(((-150, 150, 56), (-100, 176, 66), (-50, 120, 46))):
        x = -float(half_w(y, 1)) - 4
        d = A(-1.0, -0.12 + 0.1 * i)
        d = d / np.linalg.norm(d)
        n = A(-d[1], d[0])
        us = np.linspace(0, 1, 14)
        sp_ = np.array([A(x, y) + d * L * u for u in us])
        wdt = wd * (1 - us ** 1.6) + 1
        left, right = sp_ + n * wdt[:, None] / 2, sp_ - n * wdt[:, None] / 2
        Cc = blob(np.vstack([left, right[::-1]]), pen.rng, 0.4, 1.0, 14)
        pen.flat(Cc, GOLD)
        with pen.cv.clipped(path_d(Cc)):
            for (o, a0, a1, amp) in HAIR_STRANDS:
                us2 = np.linspace(a0, min(a1, 1.0), 8)
                pts = np.array([A(x, y) + d * L * u + n * (o * wd * (1 - u ** 1.5) + amp * math.sin(u * 9 + o * 7))
                                for u in us2])
                pen.line(pts, 1.25, taper=(0.25, 0.55), tip=0.2, swell=0.3, wobble=0.2)
        pen.line(left[1:], 1.9, taper=(0.1, 0.4), tip=0.6)
        pen.line(right[1:], 1.9, taper=(0.1, 0.4), tip=0.6)
    # both ears from behind with the hoop on one
    for side in (1, -1):
        ys = np.linspace(-58, 36, 10)
        ex = np.array([float(half_w(y, -side)) for y in ys]) * side
        bul = 26 * np.sin(np.linspace(0.15, math.pi - 0.05, 10)) ** 0.6
        outer = np.stack([ex + side * bul, ys], 1)
        C = blob(np.vstack([outer, np.stack([ex - side * 6, ys], 1)[::-1]]), pen.rng, 0.3, 1.0, 10)
        pen.flat(C, SKIN)
        pen.flat(np.vstack([outer[2:8] - A(side * 6, 0), np.stack([ex[2:8] + side * 2, ys[2:8]], 1)[::-1]]), SKIN_SHADE)
        pen.line(outer, 1.9, taper=(0.1, 0.1), tip=0.85)
    c = A(-float(half_w(30, 1)) - 8, 52)
    ring = np.array([c + 9 * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(-1.3, 4.6, 28)])
    pen.line(ring, 3.6, color=INK, opacity=1.0, taper=(0.02, 0.02), tip=0.9, swell=0.1, wobble=0.0)
    pen.line(ring, 2.0, color=GOLD, opacity=1.0, taper=(0.02, 0.02), tip=0.9, swell=0.1, wobble=0.0)
    return cv


def _prop_raft(scale=3.0):
    """A small model of the raft: nine lashed logs, a mast and a cream sail."""
    cv = Canvas((-70, -110, 70, 40), scale=scale, pad=6)
    pen = Pen(cv, "prop", "raft")
    for i in range(9):
        x = -54 + i * 13.5
        C = pen.shape(A((x - 6, 0), (x + 6, -2), (x + 7, 28), (x - 6, 30)), GOLD, 1.6, jitter=0.4, pieces=1)
        pen.line(A((x, 6), (x + 1, 22)), 0.9, taper=(0.3, 0.3))
    for y in (6, 22):
        pen.line(A((-60, y), (60, y - 1)), 1.4, taper=(0.1, 0.1), tip=0.85)
    pen.line(A((0, 0), (1, -100)), 2.2, taper=(0.05, 0.05), tip=0.85)
    S = pen.shape(A((3, -94), (44, -84), (40, -22), (3, -16)), CREAM, 1.7, jitter=0.6, pieces=2)
    pen.split(S, A((24, -100), (60, -100), (60, 0), (20, 0)), LILAC)
    return cv


def _prop_rope(scale=3.0):
    cv = Canvas((-300, -16, 300, 16), scale=scale, pad=6)
    pen = Pen(cv, "prop", "rope")
    kit.rope_turns(pen, A((-300, 0), (-100, 4), (100, -2), (300, 3)), width=12, pitch=9, w=1.2, fill=GOLD)
    return cv


def _prop_knife(scale=3.0):
    cv = Canvas((-14, -110, 14, 60), scale=scale, pad=6)
    pen = Pen(cv, "prop", "knife")
    pen.shape(A((-6, 0), (6, 0), (7, 56), (-7, 56)), "#8c6642", 1.7, jitter=0.3, pieces=1)
    B = pen.shape(A((-7, 0), (7, 0), (5, -70), (0, -104), (-6, -70)), "#d9d2ee", 1.7, jitter=0.2, pieces=1)
    pen.split(B, A((0, 10), (20, 10), (20, -120), (0, -120)), "#a8a2c4")
    pen.flat(np.array([A(-2, -84) + A(4 * math.cos(t), 4 * math.sin(t)) * (1 if k % 2 == 0 else 0.3)
                       for k, t in enumerate(np.linspace(0, 6.28, 9)[:-1])]), "#fff6ea")
    return cv


def _prop_log(scale=3.0):
    cv = Canvas((-220, -40, 220, 40), scale=scale, pad=6)
    pen = Pen(cv, "prop", "log")
    C = pen.shape(A((-210, -30), (200, -34), (214, 0), (200, 32), (-210, 30)), GOLD, 2.0, jitter=1.0, pieces=3)
    pen.split(C, A((-230, 10), (230, 10), (230, 50), (-230, 50)), "#b9852a")
    kit.wood_grain(pen, C, 0, 30, (16, 50), 1.0, knots=2)
    E = pen.shape(A((-214, -28), (-200, -30), (-196, 0), (-200, 28), (-214, 26)), "#c9952a", 1.8, jitter=0.4, pieces=1)
    for r in (8, 16):
        pen.line(np.array([A(-205, 0) + A(r * 0.4 * math.cos(t), r * math.sin(t)) for t in np.linspace(0.3, 5.9, 12)]),
                 0.9, taper=(0.2, 0.2))
    return cv


PROPS = [("prop_model_raft", _prop_raft, (0.0, 30.0)), ("prop_rope", _prop_rope, (0.0, 0.0)),
         ("prop_knife", _prop_knife, (0.0, 30.0)), ("prop_log", _prop_log, (0.0, 0.0))]
_ = PROFILE_NECK if "PROFILE_NECK" in globals() else None


def _hand_pos(pl, which):
    for p in pl:
        if p.sprite.name.startswith(f"hand_{which}"):
            return p
    return None


def _with_prop(pl, prop, at, dx=0.0, dy=0.0, rotation=0.0, scale=1.0, behind=False, lod="close"):
    sp = build_sprites(lod)[prop]
    hp = _hand_pos(pl, at) if isinstance(at, str) else None
    x, y = (hp.x, hp.y) if hp is not None else at
    item = Placed(sp, float(x + dx), float(y + dy), pl[0].z if pl else 0.0, rotation=rotation, scale_x=scale,
                  scale_y=scale, tag="prop")
    return ([item] + pl) if behind else (pl + [item])


def model_raft_finger(t: float = 0.0, root=(0.0, 0.0), z: float = 0.0, lod: str = "close") -> list[Placed]:
    """S7: smug, one brow up; the far hand holds the model raft at chest height, the near hand raised with
    one finger up, tapping the model on the beat."""
    tap = max(0.0, math.sin(t * 2 * math.pi * 1.2)) ** 6
    pl = pose("smug", lean=-2.0, head_tilt=-5.0, breath=t / 4.0, wind=t * 1.3, hands=("point", "open"),
              reach={"near": (-70.0 + 40 * tap, 0.80), "far": (150.0, 0.62)}, show_oar=False, root=root, z=z, lod=lod)
    return _with_prop(pl, "prop_model_raft", "far", dx=-20, dy=60, rotation=-8 + 4 * tap, scale=2.2, lod=lod)


def haul_rope(t: float = 0.0, root=(0.0, 0.0), z: float = 0.0, lod: str = "close") -> list[Placed]:
    """S15: straining, determined; leaning back, both fists on a rope running off to screen left."""
    heave = 0.5 + 0.5 * math.sin(t * 2 * math.pi * 0.8)
    pl = pose("anger", lean=12.0 + 6 * heave, head_tilt=4.0, breath=t / 3.0, wind=t * 1.3, hands=("fist", "fist"),
              reach={"near": (150.0, 0.80), "far": (158.0, 0.84)}, show_oar=False, root=root, z=z, lod=lod)
    return _with_prop(pl, "prop_rope", "far", dx=-200, dy=120, rotation=-8, lod=lod)


def point_horizon(t: float = 0.0, root=(0.0, 0.0), z: float = 0.0, lod: str = "close") -> list[Placed]:
    """S40: wonder; the near arm thrown out straight, pointing at the horizon (screen left), the far hand on
    the oar."""
    return pose("wonder", lean=-6.0, head_tilt=-3.0, breath=t / 4.0, wind=t * 1.3, hands=("grip", "point"),
                reach={"far": (196.0, 0.98)}, root=root, z=z, lod=lod)


def crawl_surf(t: float = 0.0, root=(0.0, 0.0), z: float = 0.0, lod: str = "close") -> list[Placed]:
    """S43: exhausted, crawling out of the surf on hands and knees, body near horizontal heading screen left,
    head hanging, one hand reaching forward on the sand."""
    step = math.sin(t * 2 * math.pi * 0.6)
    r = (root[0], root[1] - 460.0)
    return pose("grief", lean=0.0, head_tilt=18.0, breath=t / 2.0, wind=t * 1.3, hands=("pat", "pat"),
                reach={"near": (160.0 + 8 * step, 0.82), "far": (150.0 - 8 * step, 0.80)}, show_oar=False,
                angles={"hips": -72.0, "leg_near": 128.0, "leg_far": 118.0}, root=r, z=z, lod=lod)


def face_down_lift_head(t: float = 0.0, root=(0.0, 0.0), z: float = 0.0, lod: str = "close") -> list[Placed]:
    """S44: lying face down in the sand, lifting his head (spits sand, then the gold-tooth grin), forearms
    flat in front."""
    head = "grief" if t < 0.6 else "grin"
    r = (root[0], root[1] - 150.0)
    return pose(head, lean=0.0, head_tilt=-28.0, breath=t / 2.0, wind=t * 1.3, hands=("pat", "pat"),
                reach={"near": (95.0, 0.62), "far": (100.0, 0.55)}, show_oar=False,
                angles={"hips": -88.0, "leg_near": 2.0, "leg_far": 6.0}, root=r, z=z, lod=lod)


def sit_pat_log(t: float = 0.0, root=(0.0, 0.0), z: float = 0.0, lod: str = "close") -> list[Placed]:
    """S46: content, sitting on a log with his legs forward, patting the log twice with the near hand."""
    pat = max(0.0, math.sin(min(t, 1.0) * 2 * math.pi * 2)) * (1 if t < 1.0 else 0)
    r = (root[0], root[1] - 230.0)
    pl = pose("smug", lean=-4.0, head_tilt=-4.0, breath=t / 4.0, wind=t * 1.3, hands=("pat", "open"),
              reach={"near": (118.0 - 8 * pat, 0.70), "far": (100.0, 0.55)}, show_oar=False,
              angles={"leg_near": 78.0, "leg_far": 72.0}, root=r, z=z, lod=lod)
    return _with_prop(pl, "prop_log", (root[0] + 40, root[1] - 120.0), behind=True, scale=1.3, lod=lod)


def knife_cut(t: float = 0.0, root=(0.0, 0.0), z: float = 0.0, lod: str = "close") -> list[Placed]:
    """S23 (hands insert): both hands forward, the near fist driving the knife down into the log, the far
    hand steadying it."""
    cut = 0.5 + 0.5 * math.sin(t * 2 * math.pi * 0.9)
    pl = pose("anger", lean=-14.0, head_tilt=10.0, breath=t / 3.0, hands=("fist", "pat"),
              reach={"near": (150.0 - 20 * cut, 0.72), "far": (130.0, 0.70)}, show_oar=False, root=root, z=z, lod=lod)
    pl = _with_prop(pl, "prop_log", (root[0] - 300, root[1] - 380.0), behind=False, scale=1.2, lod=lod)
    return _with_prop(pl, "prop_knife", "near", dx=0, dy=60, rotation=200, scale=2.0, lod=lod)


PRESETS = dict(PRESETS)
PRESETS["shock_recoil"] = shock_recoil
PRESETS.update({"model_raft_finger": model_raft_finger, "haul_rope": haul_rope, "point_horizon": point_horizon,
                "crawl_surf": crawl_surf, "face_down_lift_head": face_down_lift_head, "sit_pat_log": sit_pat_log,
                "knife_cut": knife_cut})


# ============================================================================ BODY, POSES AND VIEWS (round 2)
#
# Everything below replaces the single-piece legs, the hands, the costume marks, the profile and back heads,
# the props and the story poses. What is new:
#   * legs in three parts (thigh, shin, foot) hung on hip, knee and ankle joints and solved with two-bone IK
#     to an ankle target (pose(feet=...)), like the arms; rolled canvas cuffs, a knee patch, knee folds and
#     bare feet with a heel, an arch and toes. A bent-knee thigh and a bent-elbow sleeve are swapped in
#     automatically when the joint closes past ~45 deg (tension folds on the inside of the bend).
#   * a hand builder (hand2) on the framework's grammar (wedge palm, angular knuckle line, tapering jointed
#     tubes, wrapping thumb, one outline) with the poses the film needs: grip, fist, open, point, pat, flat,
#     palm_up, relaxed.
#   * bespoke drawings for every pose that changes the outline: torso_crawl, torso_prone, torso_sit,
#     torso_front, torso_side, plus the props that act with him (model raft, knife, log, rope, deck).
#   * plaid that follows the body (crowding to the sides, sagging round the belly) and authored folds.
#   * a hand-drawn profile head (neutral and shock) and a hand-drawn back of the head.

import hashlib as _hashlib  # noqa: E402


def _rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


SKIN_FAR = "#e47a66"        # far limbs: the same skin a step darker (as the far hand)
SKIN_FAR_SHADE = "#c4503f"
TROUSER_DARK = "#6f4f32"
PATCH = LILAC
PLAID_W = 1.15

THIGH = 430.0               # hip -> knee
SHIN = 420.0                # knee -> ankle
FOOT_SOLE = 66.0            # ankle -> sole
GROUND_Y = HIP_NEAR[1] + THIGH + SHIN + FOOT_SOLE   # standing: the ground line below the rig root


# ---------------------------------------------------------------------------- small helpers

def _edges_at(C, y):
    """(xmin, xmax) of a closed polygon on the horizontal line y (None if it misses)."""
    P = np.asarray(C, float)
    Q = np.roll(P, -1, 0)
    xs = []
    for (x0, y0), (x1, y1) in zip(P, Q):
        if (y0 - y) * (y1 - y) <= 0 and y0 != y1:
            xs.append(x0 + (y - y0) / (y1 - y0) * (x1 - x0))
    if len(xs) < 2:
        return None
    return min(xs), max(xs)


def _plaid_form(pen, C, step=46.0, sag=10.0, belly=None, w=PLAID_W, crowd=1.25, y_range=None, tilt=0.0,
                breaks=0.18):
    """Plaid that follows the body: at every height the verticals are spaced as on a cylinder between the
    cloth's own left and right edges (so they crowd toward the sides and follow the silhouette), and the
    horizontals sag as arcs round the form, more where `belly(y)` says the cloth wraps a belly. Lines break
    here and there where cloth folds. Clipped to C."""
    C = np.asarray(C, float)
    y0, y1 = (C[:, 1].min(), C[:, 1].max()) if y_range is None else y_range
    ys = np.linspace(y0 - 4, y1 + 4, 40)
    E = [(_edges_at(C, y), y) for y in ys]
    E = [(e, y) for e, y in E if e is not None]
    if len(E) < 3:
        return
    yy = np.array([y for _, y in E])
    lo = np.array([e[0] for e, _ in E])
    hi = np.array([e[1] for e, _ in E])
    cx = (lo + hi) / 2 + tilt * (yy - yy.mean())
    hw = (hi - lo) / 2
    bel = np.array([belly(y) if belly else 0.0 for y in yy])
    wmax = float(hw.max())
    n = max(3, int(2 * wmax / step))
    with pen.cv.clipped(path_d(C)):
        for th in np.linspace(-crowd, crowd, n):
            k = math.sin(th) / math.sin(crowd)
            x = cx + hw * k * 1.04 + bel * 8 * k
            pts = np.stack([x, yy], 1)
            for seg in _broken_runs(pen, pts, breaks):
                pen.line(seg, w, color=COBALT, opacity=0.95, tip=0.85, taper=(0.03, 0.03), swell=0.15, wobble=0.22)
        for yh in np.arange(y0 + step * 0.4, y1, step):
            e = _edges_at(C, yh)
            if e is None:
                continue
            u = np.linspace(-1.08, 1.08, 18)
            b = belly(yh) if belly else 0.0
            xm, hwm = (e[0] + e[1]) / 2, (e[1] - e[0]) / 2
            xs = xm + hwm * np.sin(u * crowd) / math.sin(crowd)
            ys_ = yh + (sag + b * 26) * np.cos(u * math.pi / 2) - (sag * 0.3)
            pts = np.stack([xs, ys_], 1)
            for seg in _broken_runs(pen, pts, breaks):
                pen.line(seg, w, color=COBALT, opacity=0.95, tip=0.85, taper=(0.03, 0.03), swell=0.15, wobble=0.22)


def _broken_runs(pen, pts, p_break):
    C = catmull_rom(np.asarray(pts, float), False, 3.0)
    if len(C) < 4 or pen.rng.uniform() > p_break * 3:
        return [C]
    a = pen.rng.uniform(0.2, 0.8)
    g = pen.rng.uniform(0.03, 0.07)
    return [sub_curve(C, 0.0, a - g), sub_curve(C, a + g, 1.0)]


def fold(pen, pts, w=B_FEATURE * 0.9, end_taper=0.75):
    """A long cloth fold: blunt where it starts in a seam or a bend, tapering to nothing where it fades."""
    pen.line(np.asarray(pts, float), w, taper=(0.12, end_taper), tip=0.15, swell=0.35, wobble=0.35, max_taper=12.0)


def zig(pen, a, b, n=3, amp=10.0, w=B_FEATURE * 0.85):
    """Compression folds on the inside of a bend: a short zigzag of 2-4 curved ticks between a and b."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = b - a
    nrm = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-6)
    for i in range(n):
        u0, u1 = i / n, (i + 0.85) / n
        p0 = a + d * u0 + nrm * amp * (1 if i % 2 else -1)
        p1 = a + d * u1 + nrm * amp * (-1 if i % 2 else 1)
        mid = (p0 + p1) / 2 + d * 0.04
        pen.line(np.stack([p0, mid, p1]), w, taper=(0.25, 0.45), tip=0.3, swell=0.3, wobble=0.3)


def stitches(pen, C, n=14, inset=6.0):
    Ci = offset_closed(np.asarray(C, float), -inset)
    L = len(Ci)
    for i in range(n):
        a = Ci[int(i / n * L) % L]
        b = Ci[int((i + 0.45) / n * L) % L]
        pen.line(np.stack([a, b]), B_TICK * 0.8, taper=(0.2, 0.2), tip=0.6, wobble=0.1)


def ellipse(c, rx, ry, n=16, rot_deg=0.0):
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    P = np.stack([rx * np.cos(t), ry * np.sin(t)], 1)
    if rot_deg:
        P = P @ rot(rot_deg).T
    return P + np.asarray(c, float)


# ============================================================================ hands

HAND_W = 2.2          # contour and interior the same weight (REPORT section 6)

_G = GRIP_Y
# Authored hand poses, near (lit) hand, wrist at (0, 0), hand pointing +y, thumb on -x. Each finger is a
# joint chain (knuckle, middle, end joint, tip) with widths tapering to ~70%; `nail` marks a nail cell on the
# visible back of the tip; layer 'b' is drawn behind the palm, 'f' in front of it.
HAND_POSES2 = {
    "open": dict(
        palm=[(-30, 4), (0, -5), (30, 4), (52, 40), (58, 84), (46, 94), (22, 102), (-6, 105), (-32, 99), (-50, 84),
              (-47, 40)],
        fingers=[([(-32, 96), (-44, 134), (-52, 163), (-57, 187)], [30, 27, 24, 21], True, "b"),
                 ([(-6, 101), (-10, 144), (-13, 178), (-15, 203)], [31, 28, 25, 22], True, "b"),
                 ([(22, 99), (28, 139), (32, 170), (34, 192)], [30, 27, 24, 21], True, "b"),
                 ([(46, 90), (60, 122), (68, 146), (73, 164)], [26, 23, 21, 18], True, "b")],
        thumb=([(-44, 44), (-74, 64), (-98, 84), (-114, 102)], [40, 34, 29, 25], True, "b"),
        knuckles=[(-32, 96), (-6, 101), (22, 99)], tendons=True),
    "pat": dict(
        palm=[(-30, 4), (0, -5), (30, 4), (50, 40), (54, 84), (44, 94), (20, 101), (-6, 104), (-30, 99), (-46, 84),
              (-44, 40)],
        fingers=[([(-30, 96), (-33, 138), (-35, 171), (-36, 195)], [28, 26, 23, 20], True, "b"),
                 ([(-5, 101), (-5, 145), (-5, 181), (-5, 206)], [29, 27, 24, 21], True, "b"),
                 ([(19, 99), (21, 140), (22, 173), (23, 196)], [28, 26, 23, 20], True, "b"),
                 ([(42, 91), (48, 125), (51, 151), (53, 169)], [25, 23, 20, 18], True, "b")],
        thumb=([(-42, 44), (-62, 72), (-70, 98), (-72, 122)], [38, 33, 28, 24], True, "b"),
        knuckles=[(-30, 96), (-5, 101), (19, 99)], tendons=True),
    "relaxed": dict(
        palm=[(-30, 4), (0, -5), (30, 4), (52, 40), (56, 82), (46, 92), (22, 100), (-6, 103), (-32, 97), (-48, 82),
              (-46, 40)],
        fingers=[([(46, 90), (54, 118), (57, 138), (56, 152)], [26, 23, 21, 18], False, "b"),
                 ([(22, 99), (25, 132), (28, 156), (30, 170)], [30, 27, 24, 21], True, "b"),
                 ([(-6, 101), (-8, 138), (-5, 165), (2, 180)], [31, 28, 25, 22], True, "b"),
                 ([(-32, 95), (-38, 128), (-36, 153), (-28, 168)], [30, 27, 24, 21], True, "b")],
        thumb=([(-44, 44), (-62, 74), (-66, 100), (-58, 120)], [38, 33, 28, 24], True, "b"),
        knuckles=[(-32, 95), (-6, 101), (22, 99)], tendons=True),
    "point": dict(
        palm=[(-30, 4), (0, -5), (30, 4), (52, 40), (56, 82), (46, 92), (22, 100), (-6, 103), (-32, 97), (-48, 82),
              (-46, 40)],
        fingers=[([(46, 88), (51, 110), (55, 122), (52, 128)], [27, 26, 25, 24], False, "f"),
                 ([(22, 97), (24, 122), (28, 134), (24, 140)], [30, 29, 28, 27], False, "f"),
                 ([(-4, 100), (-4, 126), (0, 140), (-4, 146)], [31, 30, 29, 28], False, "f"),
                 ([(-32, 95), (-37, 140), (-40, 175), (-42, 202)], [30, 27, 24, 21], True, "b")],
        thumb=([(-46, 46), (-58, 82), (-46, 112), (-24, 128)], [38, 33, 28, 24], True, "f"),
        knuckles=[(-32, 95), (-4, 100), (22, 97)], tendons=False),
    "fist": dict(
        palm=[(-30, 4), (0, -5), (30, 4), (52, 40), (58, 82), (48, 92), (22, 100), (-6, 103), (-32, 97), (-48, 82),
              (-46, 40)],
        fingers=[([(46, 88), (50, 112), (52, 124), (48, 130)], [28, 27, 26, 25], False, "f"),
                 ([(22, 96), (24, 122), (26, 136), (22, 142)], [31, 30, 29, 28], False, "f"),
                 ([(-4, 99), (-4, 126), (-2, 140), (-6, 146)], [32, 31, 30, 29], False, "f"),
                 ([(-32, 94), (-34, 120), (-34, 134), (-38, 140)], [31, 30, 29, 28], False, "f")],
        thumb=([(-48, 48), (-62, 92), (-44, 130), (-12, 138)], [38, 34, 29, 25], True, "f"),
        knuckles=[(-32, 94), (-4, 99), (22, 96), (46, 88)], tendons=True),
    "grip": dict(
        palm=[(-30, 4), (0, -5), (30, 4), (54, 44), (60, 86), (48, 94), (22, 102), (-6, 104), (-32, 98), (-50, 86),
              (-46, 40)],
        fingers=[([(46, 90), (46, _G - 4), (42, _G + 18), (34, _G + 28)], [27, 26, 24, 22], False, "f"),
                 ([(22, 98), (21, _G - 2), (16, _G + 21), (8, _G + 31)], [30, 29, 27, 24], False, "f"),
                 ([(-5, 101), (-6, _G - 1), (-11, _G + 22), (-19, _G + 32)], [31, 30, 28, 25], False, "f"),
                 ([(-32, 96), (-34, _G - 2), (-39, _G + 20), (-46, _G + 29)], [30, 29, 27, 24], False, "f")],
        thumb=([(-46, 46), (-64, 84), (-52, _G + 6), (-24, _G + 14)], [38, 34, 29, 25], True, "f"),
        knuckles=[(-32, 96), (-5, 101), (22, 98), (46, 90)], tendons=True),
    # side views (thumb side to camera): palm (contact) side on +x for 'flat', facing -x for 'palm_up'
    "flat": dict(
        palm=[(-26, 2), (0, -6), (24, 2), (32, 40), (36, 80), (30, 106), (-12, 106), (-30, 96), (-32, 50)],
        fingers=[([(10, 100), (14, 142), (16, 176), (17, 204)], [24, 22, 20, 17], False, "b"),
                 ([(2, 102), (4, 146), (6, 182), (6, 210)], [26, 24, 21, 18], False, "b"),
                 ([(-10, 100), (-14, 142), (-15, 176), (-14, 202)], [28, 25, 22, 19], True, "f")],
        thumb=([(-22, 40), (-34, 78), (-34, 108), (-28, 128)], [32, 28, 25, 22], True, "f"),
        knuckles=[(-24, 96)], tendons=False, side=True),
    "palm_up": dict(
        palm=[(-24, 2), (2, -6), (26, 2), (34, 46), (34, 98), (16, 110), (-20, 106), (-32, 70), (-30, 30)],
        fingers=[([(20, 104), (20, 140), (12, 166), (0, 182)], [24, 22, 20, 17], False, "b"),
                 ([(10, 106), (10, 146), (2, 176), (-12, 192)], [27, 25, 22, 19], False, "b"),
                 ([(-4, 104), (-4, 142), (-12, 170), (-26, 186)], [28, 25, 22, 19], True, "f")],
        thumb=([(-26, 40), (-44, 70), (-56, 96), (-62, 118)], [32, 28, 25, 22], True, "f"),
        knuckles=[], tendons=False, side=True),
}


def hand2(near: bool, pose: str, scale: float = HAND_SCALE) -> Canvas:
    """A hand on the grammar: wedge palm with an angular knuckle line, jointed tube fingers tapering to ~70%,
    doubled crease ticks at each joint, pale outlined nails short of the tip, knuckle arcs and tendons on
    the back, a wrapping thumb, age stipple and ONE continuous outline round the whole hand (fingers in
    front of the palm keep their own edges, fingers behind are overlapped by it). Pivot: the wrist (0, 0),
    the hand points +y. The far hand is the mirror, one value darker."""
    import cv2
    spec = HAND_POSES2[pose]
    s = 1 if near else -1
    skin = SKIN if near else SKIN_FAR
    shade = SKIN_SHADE if near else SKIN_FAR_SHADE
    nail_c = SKIN_LIGHT
    cv = Canvas((-170, -40, 170, 280), scale=scale, pad=8)
    pen = Pen(cv, "hand2", pose, "near" if near else "far")
    M = np.array([s, 1.0])

    def lnh(pts, w=HAND_W, taper=(0.1, 0.1), tip=0.85):
        pen.line(np.asarray(pts, float), w, taper=taper, tip=tip, swell=0.25, wobble=0.1, max_taper=2.0)

    def tube(J, widths):
        C = catmull_rom(J, False, 2.0)
        Nn = normals(C)
        wd = np.interp(np.linspace(0, 1, len(C)), np.linspace(0, 1, len(widths)), widths)
        tj = np.linspace(0, 1, len(C)) * (len(J) - 1)
        wd = wd * (1 - 0.07 * np.cos(2 * math.pi * tj) ** 8)   # slight waist between knuckles
        left, right = C + Nn * wd[:, None] / 2, C - Nn * wd[:, None] / 2
        t = (C[-1] - C[-2]) / np.linalg.norm(C[-1] - C[-2])
        n = np.array([-t[1], t[0]])
        r = wd[-1] / 2
        cap = np.array([C[-1] + t * r * math.sin(a) + n * r * math.cos(a) for a in np.linspace(0.15, math.pi - 0.15, 9)])
        return np.vstack([left, cap, right[::-1]]), left, right, cap, C, t, n, wd

    parts = []
    for J, wds, nail, layer in spec["fingers"]:
        parts.append((np.asarray(J, float) * M, wds, nail, layer, False))
    J, wds, nail, layer = spec["thumb"]
    parts.append((np.asarray(J, float) * M, wds, nail, layer, True))
    palm = np.asarray(spec["palm"], float) * M
    palm_c = blob(palm, pen.rng, 0.3, 1.0, 20)

    def draw_part(J, wds, nail, thumb):
        P, left, right, cap, C, t, n, wd = tube(J, wds)
        pen.flat(P, skin)
        if thumb or spec.get("side"):  # a shade strip along the under side of the thumb / the far fingers
            k = max(3, len(C) // 3)
            pen.flat(np.vstack([right[k:], (right[k:] + (C[k:] - right[k:]) * 0.45)[::-1]]), shade, 0.55)
        # own edges, open at the base so the finger grows out of the palm
        k0 = max(2, int(len(left) * 0.16))
        lnh(np.vstack([left[k0:], cap, right[::-1][: len(right) - k0]]))
        # doubled crease ticks at the two finger joints, across the finger
        for jj in range(1, len(J) - 1):
            d = J[jj + 1] - J[jj - 1]
            d = d / np.linalg.norm(d)
            nn = np.array([-d[1], d[0]])
            wj = float(np.interp(jj / (len(J) - 1), np.linspace(0, 1, len(wds)), wds))
            for kk in ((-1, 1) if jj == 1 else (0,)):
                c = J[jj] + d * kk * 3.0
                lnh(np.stack([c - nn * wj * 0.22, c + d * 1.4, c + nn * wj * 0.22]), HAND_W * 0.55, taper=(0.3, 0.3),
                    tip=0.5)
        if nail:
            tip = C[-1]
            base = tip - t * wd[-1] * 0.95
            end = tip - t * wd[-1] * 0.25
            hw = wd[-1] * 0.25
            nl = np.array([base + n * hw, end + n * hw * 0.92, end + t * 1.5, end - n * hw * 0.92, base - n * hw])
            Cn = blob(catmull_rom(nl, True, 0.6), pen.rng, 0.1, 0.4, 5)
            pen.flat(Cn, nail_c)
            lnh(np.vstack([Cn, Cn[:2]]), HAND_W * 0.55)
        return P

    polys = [palm_c]
    for J, wds, nail, layer, thumb in parts:
        if layer == "b":
            pen.reseed("part", float(J[0, 0]), float(J[0, 1]))
            polys.append(draw_part(J, wds, nail, thumb))
    pen.reseed("palm")
    pen.flat(palm_c, skin)
    with pen.cv.clipped(path_d(palm_c)):
        if not spec.get("side"):
            # one hard second-tone shape down the little-finger side of the back of the hand
            pen.flat(np.array([(46 * s, 0), (80 * s, 0), (80 * s, 110), (40 * s, 104), (50 * s, 60)]), shade, 0.7)
        else:
            pen.flat(np.array([(30 * s, 0), (60 * s, 0), (60 * s, 120), (24 * s, 112), (30 * s, 50)]), shade, 0.7)
    for _ in range(12):  # age stipple
        p = A(pen.rng.uniform(-30, 40) * s, pen.rng.uniform(22, 82))
        pen.flat(ellipse(p, 1.6, 1.4, 6), shade)
    if spec.get("tendons"):
        for kx, ky in spec["knuckles"][:3]:
            lnh(A((kx * 0.25 * s, 22), (kx * 0.6 * s, ky * 0.55), (kx * s, ky - 14)), HAND_W * 0.45, taper=(0.5, 0.5),
                tip=0.3)
    for J, wds, nail, layer, thumb in parts:
        if layer == "f":
            pen.reseed("part", float(J[0, 0]), float(J[0, 1]))
            polys.append(draw_part(J, wds, nail, thumb))
    pen.reseed("knuckles")
    for kx, ky in spec["knuckles"]:  # angular knuckle arcs over the joints
        c = A(kx * s, ky)
        lnh(np.stack([c + A(-11, 2), c + A(0, -7), c + A(11, 2)]), HAND_W * 0.8, taper=(0.3, 0.3), tip=0.5)
    if pose in ("grip", "fist"):  # the second knuckle row: a broken line across the rolled fingers
        lnh(A((-40 * s, _G if pose == "grip" else 122), (0, _G + 4 if pose == "grip" else 126),
              (42 * s, _G - 2 if pose == "grip" else 118)), HAND_W * 0.55, taper=(0.4, 0.4), tip=0.4)
    # the one outline: the union of palm, fingers and thumb, traced as a single smooth line
    k = 3.0
    x0, y0 = -180.0, -50.0
    m = np.zeros((int(340 * k), int(370 * k)), np.uint8)
    for Pp in polys:
        cv2.fillPoly(m, [np.round((np.asarray(Pp) - [x0, y0]) * k).astype(np.int32)], 255)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)[:, 0, :].astype(float) / k + [x0, y0]
    c = c[::3]
    kk = np.ones(5) / 5
    c = np.stack([np.convolve(np.r_[c[-2:, i], c[:, i], c[:2, i]], kk, "same")[2:-2] for i in (0, 1)], 1)
    # leave the wrist open (the forearm covers it): drop the outline where it crosses the wrist
    keep = ~((c[:, 1] < 10) & (np.abs(c[:, 0]) < 34))
    runs, cur = [], []
    for p, kp in zip(c, keep):
        if kp:
            cur.append(p)
        elif len(cur) > 2:
            runs.append(np.array(cur))
            cur = []
        else:
            cur = []
    if len(cur) > 2:
        runs.append(np.array(cur))
    if len(runs) > 1 and keep[0] and keep[-1]:
        runs = [np.vstack([runs[-1], runs[0]])] + runs[1:-1]
    for r in runs:
        lnh(r, HAND_W * 1.05)
    if not spec.get("side") and pose not in ("grip", "fist", "point"):  # gold ring on the third finger
        J = parts[2][0] if pose not in ("relaxed",) else parts[1][0]
        d = J[1] - J[0]
        d = d / np.linalg.norm(d)
        nn = np.array([-d[1], d[0]])
        c0 = J[0] + d * 22
        ring = np.array([c0 - nn * 15 - d * 4, c0 + nn * 15 - d * 4, c0 + nn * 15 + d * 4, c0 - nn * 15 + d * 4])
        pen.shape(ring, GOLD, HAND_W * 0.7, jitter=0.2, pieces=1, gap_p=0)
    lnh(A((-22 * s, 14), (0, 18), (22 * s, 12)), HAND_W * 0.55, taper=(0.4, 0.4), tip=0.4)  # wrist crease
    return cv


def draw_hand(near: bool, pose: str, scale: float = HAND_SCALE) -> Canvas:  # noqa: F811  (keeps the old name)
    return hand2(near, pose, scale)


HAND_POSES = ("grip", "open", "fist", "point", "pat", "flat", "palm_up", "relaxed")


# ============================================================================ legs

def _thigh_shape(bent=False):
    T = A((-84, -24), (0, -34), (84, -24), (86, 60), (76, 200), (64, 330), (58, 400))
    knee = np.array([(58 * math.cos(a), THIGH + 56 * math.sin(a)) for a in np.linspace(0, math.pi, 11)])
    F = A((-60, 400), (-70, 330), (-80, 200), (-90, 60))
    return np.vstack([T, knee, F])


def draw_thigh(near: bool, bent: bool = False, scale: float = BODY_SCALE) -> Canvas:
    """Canvas trouser over the thigh, hip (0, 0) to knee (0, THIGH), ending in a round knee so the shin can
    turn under it. Front (-x) carries the knee patch; long pull folds from the hip; at the knee 2-3 creases
    (bent=True: compression zigzags on the back of the knee and pull lines over the front)."""
    cv = Canvas((-120, -50, 120, THIGH + 80), scale=scale, pad=8)
    pen = Pen(cv, "leg2", "thigh", near, bent)
    C = blob(_thigh_shape(bent), pen.rng, 1.2, 1.5, 50)
    pen.flat(C, TROUSER)
    with pen.cv.clipped(path_d(C)):
        if near:
            pen.flat(A((40, -40), (120, -40), (120, THIGH + 80), (30, THIGH + 70), (52, 240)), TROUSER_SHADE, 0.9)
        else:
            pen.flat(A((-10, -40), (120, -40), (120, THIGH + 80), (-20, THIGH + 70), (6, 240)), TROUSER_SHADE, 0.9)
        kit.weave(pen, C, step=22, w=B_FINE, length=4.0, keep=0.25, angle=15)
    pen.outline(C, B_CONTOUR, pieces=4, gap_p=0.06)
    pen.reseed("folds")
    fold(pen, A((-60, 30), (-40, 140), (-36, 250)))            # pull from the hip front
    fold(pen, A((44, 60), (34, 170), (40, 270)), end_taper=0.8)
    pen.line(A((10, 0), (14, 120), (12, 250), (4, 330)), B_TICK, taper=(0.1, 0.6), tip=0.3)  # side seam
    if bent:
        zig(pen, (66, THIGH - 70), (52, THIGH + 20), n=3, amp=9)
        fold(pen, A((-70, THIGH - 30), (-30, THIGH - 70), (10, THIGH - 90)), end_taper=0.85)
        fold(pen, A((-62, THIGH + 4), (-20, THIGH - 30), (26, THIGH - 46)), end_taper=0.85)
    else:
        pen.line(A((-56, THIGH - 52), (-30, THIGH - 44), (-6, THIGH - 50)), B_FEATURE * 0.85, taper=(0.3, 0.5), tip=0.3)
        pen.line(A((30, THIGH - 30), (50, THIGH - 18), (62, THIGH - 30)), B_TICK, taper=(0.4, 0.4))
        pen.line(A((36, THIGH + 4), (52, THIGH + 14)), B_TICK, taper=(0.4, 0.4))
    if near:  # the knee patch with running stitches
        pen.reseed("patch")
        P = pen.shape(A((-58, THIGH - 70), (-6, THIGH - 76), (0, THIGH - 16), (-50, THIGH - 6)), PATCH, B_FEATURE,
                      jitter=0.8)
        with pen.cv.clipped(path_d(P)):
            for y in (THIGH - 52, THIGH - 30):
                pen.line(A((-70, y), (10, y - 4)), 0.9, color=COBALT, opacity=0.9, taper=(0.05, 0.05), tip=0.9)
            pen.line(A((-30, THIGH - 80), (-28, THIGH)), 0.9, color=COBALT, opacity=0.9, taper=(0.05, 0.05), tip=0.9)
        stitches(pen, P, 12, 6)
    return cv


def draw_shin(near: bool, scale: float = BODY_SCALE) -> Canvas:
    """Knee (0, 0) to ankle (0, SHIN): the trouser leg rolled up to mid-shin in two fat canvas turns (frayed
    lower edge), then the bare, hairy, sunburnt shin with a calf bulge and an ankle bone."""
    cv = Canvas((-110, -80, 110, SHIN + 40), scale=scale, pad=8)
    pen = Pen(cv, "leg2", "shin", near)
    skin, shade = (SKIN, SKIN_SHADE) if near else (SKIN_FAR, SKIN_FAR_SHADE)
    # bare shin first (the cuff overlaps it)
    pen.reseed("shin")
    S = A((-36, 150), (34, 150), (44, 230), (36, 320), (28, SHIN - 10), (30, SHIN + 24), (-26, SHIN + 26),
          (-28, SHIN - 10), (-34, 300), (-38, 220))
    Cs = blob(S, pen.rng, 0.8, 1.5, 40)
    pen.flat(Cs, skin)
    with pen.cv.clipped(path_d(Cs)):
        pen.flat(A((12, 140), (80, 140), (80, SHIN + 40), (14, SHIN + 40), (24, 300)), shade, 0.85)
    pen.outline(Cs, B_CONTOUR, pieces=3, gap_p=0.1)
    kit.strands(pen, offset_closed(Cs, 7), 16, 96, (7, 12), B_FINE * 1.3, curl=0.3, min_dist=12)
    pen.line(A((-24, SHIN - 18), (-30, SHIN - 4), (-22, SHIN + 8)), B_TICK, taper=(0.4, 0.4))  # ankle bone
    pen.line(A((-10, 210), (-16, 270), (-12, 330)), B_TICK, taper=(0.4, 0.6), tip=0.3)            # shin bone
    # trouser from the knee to the roll
    pen.reseed("trouser")
    top = np.array([(62 * math.cos(a), 60 * math.sin(a)) for a in np.linspace(math.pi, 2 * math.pi, 11)])
    T = np.vstack([top, A((64, 40), (62, 120), (-62, 122), (-64, 40))])
    C = blob(T, pen.rng, 1.0, 1.5, 40)
    pen.flat(C, TROUSER)
    with pen.cv.clipped(path_d(C)):
        pen.flat(A((22, -70), (90, -70), (90, 140), (18, 140)), TROUSER_SHADE, 0.9)
        kit.weave(pen, C, step=22, w=B_FINE, length=4.0, keep=0.25, angle=15)
    pen.outline(C, B_CONTOUR, pieces=3, gap_p=0.06)
    fold(pen, A((-30, 20), (-24, 70), (-30, 112)), end_taper=0.7)
    fold(pen, A((36, 30), (30, 80), (34, 110)), end_taper=0.7)
    # the roll: two fat turns, each with its own top edge and stitch line, frayed bottom
    for k, (y0, y1) in enumerate(((102, 142), (136, 186))):
        cuff = A((-68, y0 + 10), (0, y0 + 2), (68, y0 - 2), (75, (y0 + y1) / 2), (66, y1 - 2), (0, y1 + 6), (-66, y1 + 4),
                 (-76, (y0 + y1) / 2 + 4))
        pen.reseed("cuff", k)
        Cc = pen.shape(cuff, TROUSER, B_CONTOUR, jitter=1.0, pieces=3)
        pen.split(Cc, A((-90, (y0 + y1) / 2 + 8), (90, (y0 + y1) / 2 + 4), (90, y1 + 20), (-90, y1 + 20)),
                  TROUSER_SHADE, opacity=0.95)
        pen.split(Cc, A((30, y0 - 10), (90, y0 - 10), (90, y1 + 20), (36, y1 + 20)), TROUSER_DARK, opacity=0.5)
        pen.line(A((-64, y0 + 14), (0, y0 + 10), (66, y0 + 13)), B_TICK, taper=(0.2, 0.2))
        for x in (-44, -6, 30):
            pen.line(A((x, y0 + 4), (x + 3, y0 + 18)), B_TICK * 0.9, taper=(0.4, 0.4))
    kit.fur_edge(pen, A((-66, 182), (68, 182), (68, 192), (-66, 192)), 9, (5, 9), B_FINE * 1.2, start=0.5, end=0.98)
    return cv


FOOT_PTS = A((-26, -40), (-30, 0), (-60, 12), (-100, 22), (-136, 28), (-158, 28), (-180, 36), (-196, 44),
             (-206, 52), (-208, 62), (-198, 70), (-160, 71), (-134, 70), (-104, 62), (-76, 56), (-40, 58), (-6, 66),
             (26, 70), (50, 64), (58, 40), (46, 8), (30, -40))
FOOT_TOES = A((-26, -40), (-30, 0), (-62, 14), (-108, 28), (-130, 38), (-146, 28), (-156, 8), (-160, -4), (-172, -6),
              (-180, 4), (-178, 24), (-168, 50), (-156, 68), (-140, 72), (-110, 63), (-80, 57), (-40, 59), (-6, 67),
              (26, 70), (50, 64), (58, 40), (46, 8), (30, -40))


def draw_foot(near: bool, kind: str = "flat", scale: float = BODY_SCALE) -> Canvas:
    """Bare foot seen from the side, toes to screen left. Pivot: the ankle (0, 0); the sole is at
    y = FOOT_SOLE. It is drawn OVER the shin (open at the top, no ink across the ankle). A round heel, an
    arch lifting off the ground between heel and ball (second tone under it), the big toe with its nail and
    the creases of the toes behind it, an ankle bone, the Achilles, a tendon and hair ticks.
    kind 'toes': the toes bent up at the ball (kneeling, pushing off)."""
    cv = Canvas((-250, -70, 90, 100), scale=scale, pad=8)
    pen = Pen(cv, "leg2", "foot", near, kind)
    skin, shade = (SKIN, SKIN_SHADE) if near else (SKIN_FAR, SKIN_FAR_SHADE)
    if kind == "front":
        return _foot_front(cv, pen, near, skin, shade)
    P = FOOT_TOES if kind == "toes" else FOOT_PTS
    C = blob(P, pen.rng, 0.5, 1.2, 30)
    pen.flat(C, skin)
    with pen.cv.clipped(path_d(C)):
        if kind == "toes":
            pen.flat(A((-150, 64), (-80, 50), (-40, 52), (20, 62), (80, 54), (80, 100), (-150, 100)), shade)
            pen.flat(A((-176, -10), (-168, -10), (-160, 40), (-150, 66), (-170, 66)), shade, 0.8)
        else:
            pen.flat(A((-240, 64), (-140, 64), (-80, 50), (-40, 52), (20, 62), (80, 54), (80, 100), (-240, 100)), shade)
        pen.flat(A((-120, 24), (-60, 10), (-40, 26), (-100, 36)), SKIN_LIGHT if near else skin, 0.8)
    # outline, open across the top of the ankle (the foot is drawn over the shin)
    O = C[C[:, 1] > -26]
    pen.outline(O, B_CONTOUR, pieces=3, gap_p=0.05, closed=False)
    pen.line(A((-140, 64), (-100, 56), (-40, 56), (-4, 64)), B_FEATURE * 0.75, taper=(0.4, 0.4), tip=0.4)  # arch
    pen.line(A((36, -26), (46, 8), (52, 32)), B_TICK, taper=(0.3, 0.6), tip=0.3)          # Achilles
    pen.line(A((-4, 8), (8, 0), (20, 10)), B_TICK, taper=(0.4, 0.4))                       # ankle bone
    pen.line(A((-44, 12), (-80, 22), (-116, 30)), B_TICK * 0.9, taper=(0.4, 0.6), tip=0.3)  # tendon
    if kind == "toes":
        nail = ellipse((-167, 4), 6, 8, 10, 15)
        creases = [A((-148, 22), (-156, 30)), A((-142, 40), (-150, 46))]
    else:
        nail = ellipse((-196, 48), 9, 5, 10, -18)
        creases = [A((-176, 38), (-176, 52), (-182, 66)), A((-162, 42), (-162, 58)), A((-150, 46), (-149, 62)),
                   A((-156, 30), (-150, 36))]
    pen.flat(nail, SKIN_LIGHT)
    pen.line(np.vstack([nail, nail[:2]]), B_FINE * 1.2, taper=(0.2, 0.2), tip=0.8)
    for cr in creases:
        pen.line(cr, B_TICK, taper=(0.3, 0.5), tip=0.4)
    kit.strands(pen, A((-140, 34), (-50, 14), (-40, 30), (-130, 46)), 5, 20, (5, 9), B_FINE * 1.2, curl=0.3,
                min_dist=10)
    return cv


def _foot_front(cv, pen, near, skin, shade):
    """The foot seen from the front (full-figure front view): foreshortened, the five toes facing us."""
    s = 1 if near else -1
    P = A((-28, -40), (-32, 0), (-50, 26), (-62, 52), (-58, 70), (48, 72), (60, 56), (52, 28), (34, 0), (28, -40)) * [s, 1]
    C = blob(P, pen.rng, 0.4, 1.2, 30)
    pen.flat(C, skin)
    with pen.cv.clipped(path_d(C)):
        pen.flat(A((20, -50), (80, -50), (80, 90), (30, 90)) * [s, 1], shade, 0.8)
    O = C[C[:, 1] > -26]
    pen.outline(O, B_CONTOUR, pieces=2, gap_p=0.05, closed=False)
    pen.line(A((-20, 10), (-8, 2), (4, 10)) * [s, 1], B_TICK, taper=(0.4, 0.4))
    for i, (x, r) in enumerate(((-42, 13), (-18, 10), (2, 9), (21, 8), (38, 7))):
        c = A(x * s, 64 - r * 0.2)
        T = ellipse(c, r, r * 1.05, 14)
        pen.flat(T, skin)
        pen.line(np.vstack([T[7:], T[:2]]) if s > 0 else np.vstack([T[7:], T[:2]]), B_TICK, taper=(0.3, 0.3))
        nail = ellipse(c + A(0, -r * 0.2), r * 0.5, r * 0.4, 10)
        pen.flat(nail, SKIN_LIGHT)
        pen.line(np.vstack([nail, nail[:2]]), B_FINE, taper=(0.2, 0.2), tip=0.8)
    return cv


def draw_leg(near: bool, scale: float = BODY_SCALE) -> Canvas:  # noqa: F811  (the old one-piece sprite, kept)
    """The straight standing leg as one sprite (alias for code that still places leg_near / leg_far): the
    thigh, shin and foot drawn into one canvas. Pivot: the hip (0, 0); the sole at THIGH + SHIN + FOOT_SOLE."""
    cv = Canvas((-260, -50, 130, THIGH + SHIN + FOOT_SOLE + 30), scale=scale, pad=8)
    for fn, dy in ((lambda: draw_shin(near), THIGH), (lambda: draw_foot(near), THIGH + SHIN), (lambda: draw_thigh(near), 0)):
        sub = fn()
        with cv.group(f"translate(0 {dy:.1f})"):
            cv._out().append("".join(sub._body))
        cv._defs += sub._defs
    return cv


# ============================================================================ costume: torso variants

def _belly(y0=-150.0, r=130.0, k=1.0):
    return lambda y: k * math.exp(-((y - y0) / r) ** 2)


# Shirt outlines, torso-local (waist pivot (0, 0), neck base at NECK_BASE, shoulders at SHOULDER_*). Every
# variant keeps the joints where the rig hangs head, arms and legs; only the drawing changes.
TORSO_DATA = {
    "std": dict(
        S=A((-185, -688), (-115, -735), (-40, -748), (62, -748), (150, -728), (238, -684), (285, -610), (318, -500),
            (330, -380), (318, -260), (300, -150), (330, -80), (372, -40), (300, -14), (150, -6), (0, -10),
            (-140, -14), (-176, -48), (-168, -160), (-176, -300), (-196, -450), (-222, -580)),
        lobe=(0.38, 0.56, 30), belly=_belly(-150, 140, 1.0),
        shades=[A((-260, -720), (-125, -720), (-100, -420), (-135, -200), (-100, 0), (-260, 0)),
                A((-200, -60), (400, -70), (400, 10), (-200, 10))],
        chest=A((-50, -748), (80, -752), (78, -640), (46, -500), (20, -440), (-4, -500), (-34, -640)),
        collars=[A((76, -752), (170, -772), (226, -730), (140, -640), (44, -500), (76, -640)),
                 A((-50, -748), (-132, -746), (-160, -700), (-96, -640), (14, -496), (-34, -640))],
        buttons=[(56, -400), (56, -290), (56, -180)], placket=A((26, -470), (40, -360), (46, -240), (36, -40)),
        folds=[A((150, -650), (118, -560), (104, -470)), A((236, -600), (214, -500), (208, -400)),
               A((-118, -610), (-104, -520), (-112, -430)), A((-150, -330), (-120, -250), (-128, -170)),
               A((70, -150), (150, -120), (250, -110)), A((-150, -110), (-70, -70), (20, -60))],
        patch=A((170, -360), (235, -372), (242, -296), (176, -286)),
        belt=A((-180, -30), (-60, -14), (60, -18), (170, -32), (250, -46)), knot=(40, -44),
        ends=[A((52, -4), (40, 40), (48, 90)), A((74, -4), (96, 34), (120, 70))],
        seat=A((-175, -30), (240, -40), (250, 60), (120, 100), (-20, 95), (-170, 70)),
        neck=A((-48, -840), (78, -842), (88, -760), (70, -700), (-30, -700), (-58, -770))),
    "sit": dict(
        S=A((-185, -688), (-115, -735), (-40, -748), (62, -748), (150, -728), (238, -684), (285, -610), (318, -500),
            (326, -380), (312, -250), (300, -140), (330, -60), (400, 40), (330, 70), (190, 64), (60, 50), (-60, 30),
            (-170, 14), (-262, 6), (-268, -30), (-226, -100), (-196, -190), (-180, -300), (-196, -450), (-222, -580)),
        lobe=(0.40, 0.55, 40), belly=_belly(-110, 120, 1.4),
        shades=[A((-260, -720), (-125, -720), (-100, -420), (-150, -230), (-140, -100), (-300, -100)),
                A((-300, -20), (420, -40), (420, 120), (-300, 120))],
        chest=A((-50, -748), (80, -752), (78, -640), (46, -500), (20, -440), (-4, -500), (-34, -640)),
        collars=[A((76, -752), (170, -772), (226, -730), (140, -640), (44, -500), (76, -640)),
                 A((-50, -748), (-132, -746), (-160, -700), (-96, -640), (14, -496), (-34, -640))],
        buttons=[(56, -400), (50, -290), (30, -175)], placket=A((26, -470), (40, -360), (40, -240), (10, -100)),
        folds=[A((150, -650), (118, -560), (104, -470)), A((-118, -610), (-104, -520), (-112, -430)),
               A((-196, -180), (-120, -140), (-40, -140)), A((-230, -60), (-150, -50), (-60, -64)),
               A((-60, 10), (20, -20), (120, -40)), A((240, -20), (300, 20), (360, 40)),
               A((230, -560), (210, -460), (204, -360))],
        patch=A((170, -360), (235, -372), (242, -296), (176, -286)),
        belt=A((-150, -46), (-60, -30), (60, -32), (170, -44), (250, -56)), knot=(40, -58),
        ends=[A((52, -18), (20, 10), (-20, 30)), A((74, -18), (60, 20), (40, 50))], belt_over=True,
        seat=A((-175, -40), (240, -50), (262, 80), (120, 96), (-20, 92), (-170, 70)),
        neck=A((-48, -840), (78, -842), (88, -760), (70, -700), (-30, -700), (-58, -770))),
    # crawl / prone: drawn for a body tipped onto its front (gravity = torso-local -x); the cloth hangs
    # from the back toward the belly, the hem dripping in points
    "down": dict(
        S=A((-160, -700), (-100, -740), (-30, -752), (62, -752), (150, -734), (232, -690), (262, -610), (276, -500),
            (282, -380), (276, -260), (262, -150), (250, -60), (230, -14), (150, -6), (0, -10), (-140, -18),
            (-220, -40), (-268, -120), (-286, -230), (-288, -350), (-272, -470), (-240, -580)),
        lobe=(0.72, 0.96, 30), lobe_flow=180, lobe_size=((30, 54), (90, 140)), belly=_belly(-260, 200, 0.6),
        shades=[A((-320, -700), (-200, -700), (-200, -100), (-300, -60)),
                A((-320, -600), (-150, -560), (-120, -300), (-170, -40), (-320, -40))],
        chest=A((-50, -748), (60, -752), (40, -660), (-10, -600), (-46, -660)),
        collars=[A((60, -752), (140, -772), (190, -730), (120, -660), (10, -600), (40, -680)),
                 A((-50, -748), (-140, -740), (-190, -700), (-120, -650), (-14, -600), (-34, -660))],
        buttons=[(-40, -420), (-60, -300), (-70, -180)], placket=A((-20, -560), (-40, -400), (-64, -240), (-80, -40)),
        folds=[A((200, -560), (40, -520), (-180, -500)), A((230, -380), (40, -360), (-220, -360)),
               A((200, -230), (20, -220), (-240, -230)), A((150, -110), (-40, -100), (-230, -120)),
               A((120, -680), (0, -650), (-140, -640))],
        patch=A((130, -360), (195, -372), (202, -296), (136, -286)),
        belt=A((-200, -40), (-60, -18), (60, -18), (170, -30), (240, -40)), knot=(-60, -44),
        ends=[A((-70, -20), (-130, -10), (-190, 0)), A((-50, -20), (-120, 20), (-170, 34))],
        seat=A((-200, -30), (240, -40), (250, 60), (120, 100), (-20, 95), (-200, 70)),
        neck=A((-48, -840), (78, -842), (88, -760), (70, -700), (-30, -700), (-58, -770))),
    "front": dict(
        S=A((-150, -742), (-60, -762), (60, -762), (150, -742), (238, -692), (268, -600), (262, -450), (252, -300),
            (262, -150), (296, -60), (330, -20), (200, -6), (0, -10), (-200, -14), (-246, -40), (-244, -160),
            (-252, -300), (-262, -450), (-268, -600), (-238, -692)),
        lobe=(0.10, 0.22, 24), belly=_belly(-150, 140, 1.0),
        shades=[A((-300, -720), (-190, -720), (-180, -420), (-200, -100), (-300, -60)),
                A((-300, -60), (400, -70), (400, 10), (-300, 10))],
        chest=A((-66, -756), (66, -756), (40, -600), (0, -470), (-40, -600)),
        collars=[A((60, -758), (150, -776), (200, -736), (120, -650), (6, -470), (44, -640)),
                 A((-60, -758), (-150, -776), (-200, -736), (-120, -650), (-6, -470), (-44, -640))],
        buttons=[(14, -400), (14, -290), (14, -180)], placket=A((0, -470), (6, -360), (8, -240), (2, -40)),
        folds=[A((150, -660), (120, -560), (110, -470)), A((-150, -660), (-120, -560), (-112, -470)),
               A((210, -520), (190, -420), (196, -320)), A((-210, -520), (-196, -420), (-200, -320)),
               A((60, -140), (140, -110), (240, -100)), A((-60, -140), (-140, -110), (-220, -96))],
        patch=A((140, -360), (205, -372), (212, -296), (146, -286)),
        belt=A((-230, -30), (-80, -16), (80, -16), (230, -34)), knot=(-20, -44),
        ends=[A((-8, -4), (-20, 40), (-12, 90)), A((14, -4), (36, 34), (60, 70))],
        seat=A((-220, -30), (220, -40), (226, 80), (0, 96), (-226, 80)),
        neck=A((-66, -846), (66, -846), (76, -700), (-76, -700))),
    "side": dict(
        S=A((-70, -762), (-130, -720), (-160, -620), (-162, -480), (-176, -330), (-196, -210), (-186, -90),
            (-150, -20), (0, -8), (150, -10), (280, -24), (232, -110), (196, -250), (176, -420), (166, -560),
            (130, -690), (50, -770)),
        lobe=(0.56, 0.68, 30), belly=_belly(-200, 140, 1.2),
        shades=[A((60, -800), (240, -800), (240, 20), (100, 20), (120, -400))],
        chest=A((-70, -762), (-10, -770), (-50, -680), (-110, -560), (-130, -650)),
        collars=[A((-10, -770), (40, -790), (30, -700), (-90, -540), (-60, -660))],
        buttons=[(-150, -440), (-162, -320), (-170, -200)], placket=A((-130, -540), (-148, -420), (-170, -250), (-160, -40)),
        folds=[A((40, -680), (10, -580), (0, -480)), A((140, -500), (120, -400), (120, -300)),
               A((-150, -170), (-60, -140), (40, -150)), A((60, -560), (60, -440), (40, -340))],
        patch=None,
        belt=A((-170, -40), (-60, -20), (60, -22), (170, -34)), knot=(-150, -44),
        ends=[A((-140, -4), (-150, 40), (-140, 90)), A((-124, -4), (-110, 34), (-100, 70))],
        seat=A((-160, -30), (180, -40), (190, 80), (0, 96), (-150, 80)),
        neck=A((-80, -850), (50, -846), (50, -700), (-70, -700))),
}
TORSO_DATA["back"] = dict(
    TORSO_DATA["std"],
    S=A((-60, -770), (60, -772), (140, -742), (236, -690), (290, -620), (318, -500), (326, -380), (312, -250),
        (300, -150), (330, -80), (360, -40), (300, -14), (150, -6), (0, -10), (-140, -14), (-180, -48),
        (-170, -160), (-190, -300), (-212, -450), (-236, -600), (-180, -700), (-120, -744)),
    chest=None, collars=[], buttons=[], placket=None, knot=None, ends=[],
    folds=[A((-190, -640), (0, -660), (250, -640)), A((-120, -560), (-110, -460), (-120, -360)),
           A((160, -560), (150, -440), (160, -340)), A((-60, -200), (40, -160), (180, -150)),
           A((20, -600), (30, -500), (20, -420))])


def draw_torso(scale: float = BODY_SCALE, back: bool = False, variant: str | None = None) -> Canvas:  # noqa: F811
    """The shirt, chest, neck, rope belt and trouser top for one view or pose (variant: std, back, sit, down,
    front, side). Plaid follows the body: verticals crowd toward the sides and follow the silhouette,
    horizontals sag round the belly. 3-6 long tapered folds on the chest, the wind-blown tail, the patch."""
    v = variant or ("back" if back else "std")
    D = TORSO_DATA[v]
    cv = Canvas((-320, -880, 440, 130), scale=scale, pad=8)
    pen = Pen(cv, "torso2", v)
    pen.reseed("seat")
    seat = pen.shape(D["seat"], TROUSER, B_CONTOUR)
    pen.split(seat, A((-260, -40), (-60, -40), (-30, 140), (-260, 140)) if v != "side" else
              A((60, -60), (300, -60), (300, 140), (60, 140)), TROUSER_SHADE, opacity=0.9)
    pen.line(A((40, 0), (46, 50), (40, 95)) if v not in ("front", "side") else A((0, 10), (2, 50), (0, 90)), B_FEATURE,
             taper=(0.3, 0.4))
    pen.reseed("neck")
    neck = pen.shape(D["neck"], SKIN, B_CONTOUR)
    pen.split(neck, A((-90, -860), (0, -860), (-10, -690), (-90, -690)) if v != "front" else
              A((-90, -860), (-30, -860), (-40, -690), (-90, -690)), SKIN_SHADE)
    if v != "back":
        for x in ((-10, 30) if v != "front" else (-24, 24)):
            pen.line(A((x, -830), (x + 6, -780), (x + 14, -722)), B_TICK, taper=(0.4, 0.4))
    else:
        for y in (-800, -776, -752):
            pen.broken(A((-40, y), (10, y + 5), (70, y)), B_TICK * 0.9, pieces=2, gap=0.2)
    pen.reseed("shirt")
    base = blob(D["S"], pen.rng, 2.0, 2.0, 60)
    a0, a1, n = D["lobe"]
    flow = D.get("lobe_flow", 30)
    ls, lw = D.get("lobe_size", ((24, 66), (46, 84)))
    C, valleys = kit.lobed(base, pen.rng, size=ls, width=lw, start=a0, end=a1, flow=lambda p: flow, hook=0.5)
    pen.flat(C, LILAC)
    _plaid_form(pen, C, step=46.0, sag=12.0, belly=D["belly"], crowd=1.25, tilt=0.0)
    for sh in D["shades"]:
        pen.split(C, sh, COBALT, jitter=3, opacity=0.33)
    if D.get("chest") is not None:
        Ch = blob(D["chest"], pen.rng, 1.0, 1.5, 25)
        pen.flat(Ch, SKIN)
        pen.split(Ch, A((-90, -770), (100, -770), (100, -712), (-90, -712)), SKIN_SHADE, opacity=0.8)
        kit.strand_groups(pen, offset_closed(Ch, 6), 12, lambda p: 70 + (p[0] - 15) * 0.9, (16, 26), (2, 3), 4.0,
                          B_FINE * 1.3, wave=14, min_dist=14)
        pen.line(A((8, -700), (6, -640), (10, -580)), B_TICK, taper=(0.4, 0.4))
        for i, pts in enumerate(D["collars"]):
            pen.reseed("collar", i)
            Cc = pen.shape(pts, LILAC, B_CONTOUR, jitter=1.0, pieces=3)
            _plaid_form(pen, Cc, step=40.0, sag=6.0, crowd=1.0, breaks=0.0)
            pen.split(Cc, A((-260, -700), (300, -700), (300, -440), (-260, -440)), COBALT, opacity=0.33)
            pen.line(lerp(pts[1], pts[3], np.linspace(0.15, 0.85, 4)[:, None]), B_TICK, taper=(0.3, 0.3))
    pen.reseed("buttons")
    for (x, y) in D["buttons"]:
        ring = ellipse((x, y), 9, 7.5, 12)
        pen.shape(ring, CREAM, B_TICK, jitter=0.3, pieces=1, gap_p=0)
        for dx in (-2.5, 2.5):
            pen.flat(ellipse((x + dx, y), 1.4, 1.4, 6), INK)
    if D.get("placket") is not None:
        pen.broken(D["placket"], B_FEATURE, pieces=3, gap=0.05)
    pen.outline(C, B_CONTOUR, pieces=10, gap_p=0.06)
    pen.reseed("folds")
    for f in D["folds"]:
        fold(pen, f)
    for vv in valleys:
        vv = np.asarray(vv)
        d = A(-0.6, -0.8) if flow == 30 else A(0.9, 0.0)
        pen.line(np.stack([vv, vv + d * 26, vv + d * 60]), B_TICK, taper=(0.1, 0.8))
    if D.get("patch") is not None:
        pen.reseed("patch")
        P = pen.shape(D["patch"], CREAM, B_FEATURE, jitter=0.8)
        stitches(pen, P, 14, 6)
    pen.reseed("belt")
    kit.rope_turns(pen, D["belt"], width=26, pitch=14, w=B_TICK, fill=GOLD)
    with pen.cv.clipped(path_d(np.vstack([D["belt"] + [0, -13], (D["belt"] + [0, 13])[::-1]]))):
        pen.cv.fill(path_d(A((-300, -20), (300, -50), (300, 20), (-300, 20))), "#c9952a", 0.7)
    if D.get("knot") is not None:
        kx, ky = D["knot"]
        pen.shape(A((kx, ky), (kx + 38, ky - 4), (kx + 46, ky + 34), (kx + 6, ky + 46)), GOLD, B_FEATURE, jitter=0.8)
        for e in D["ends"]:
            kit.rope_turns(pen, e, width=18, pitch=11, w=B_TICK, fill=GOLD)
            end = e[-1]
            kit.fur_edge(pen, np.array([end + [-8, -3], end + [8, -3], end + [8, 6], end + [-8, 6]]), 5, (6, 10), B_FINE)
    if D.get("belt_over"):  # the belly folds over the belt at the front
        pen.reseed("over")
        O = pen.shape(A((-262, -40), (-200, -100), (-120, -70), (-90, -30), (-150, -14), (-250, -6)), LILAC,
                      B_CONTOUR, jitter=1.0, pieces=2)
        _plaid_form(pen, O, step=46.0, sag=8.0, crowd=1.0, breaks=0.0)
        pen.split(O, A((-300, -40), (-60, -40), (-60, 0), (-300, 0)), COBALT, opacity=0.33)
    return cv


# ---------------------------------------------------------------------------- sleeves

def draw_upper_arm(near: bool, scale: float = BODY_SCALE, bent: bool = False) -> Canvas:  # noqa: F811
    """Sleeve from the shoulder (pivot 0, 0) to a rolled cuff at the elbow (0, UPPER_ARM). Plaid wraps the
    sleeve (verticals crowd at its edges, horizontals bow round it), 2-4 long tapered folds; bent=True adds
    the tension folds of a closed elbow (a fan of pull lines from the inside of the bend, compression
    zigzags on it)."""
    cv = Canvas((-90, -60, 90, UPPER_ARM + 50), scale=scale, pad=8)
    pen = Pen(cv, "arm2", "upper", "near" if near else "far", bent)
    L = UPPER_ARM
    S = A((-62, -40), (0, -58), (64, -36), (70, 60), (62, 180), (56, L - 40), (-52, L - 40), (-60, 180), (-66, 60))
    C = blob(S, pen.rng, 1.4, 1.5, 40)
    pen.flat(C, LILAC)
    _plaid_form(pen, C, step=40.0, sag=8.0, crowd=1.2, breaks=0.25)
    pen.split(C, A((-90, -70), (-14, -70), (-30, L), (-90, L)) if near else A((-90, -70), (40, -70), (30, L), (-90, L)),
              COBALT, jitter=2, opacity=0.33)
    pen.outline(C, B_CONTOUR, pieces=3, gap_p=0.06)
    pen.reseed("folds")
    if bent:  # the elbow closes toward -x: pull lines fan from the inside of the bend, zigzags on it
        for pts in (A((-56, L - 60), (-20, L - 120), (20, L - 190)), A((-52, L - 46), (-6, L - 80), (40, L - 120)),
                    A((-48, L - 90), (-30, L - 180), (-14, L - 250))):
            fold(pen, pts, end_taper=0.85)
        zig(pen, (-58, L - 70), (-52, L - 30), n=3, amp=7)
    else:
        for pts in (A((-22, 40), (-10, 130), (-22, 210)), A((30, 120), (40, 190), (32, 250)),
                    A((-40, 210), (-22, 250), (-30, L - 44))):
            fold(pen, pts)
    for k, (y0, y1) in enumerate(((L - 58, L - 8), (L - 14, L + 34))):
        cuff = A((-68, y0 + 6), (0, y0), (70, y0 + 6), (76, (y0 + y1) / 2), (66, y1), (0, y1 + 6), (-66, y1),
                 (-76, (y0 + y1) / 2))
        pen.reseed("cuff", k)
        Cc = pen.shape(cuff, LILAC, B_CONTOUR, jitter=1.0, pieces=3)
        _plaid_form(pen, Cc, step=36.0, sag=5.0, crowd=1.1, breaks=0.0)
        pen.split(Cc, A((-90, (y0 + y1) / 2 + 6), (90, (y0 + y1) / 2 + 6), (90, y1 + 20), (-90, y1 + 20)), COBALT,
                  opacity=0.4)
        pen.line(A((-64, y0 + 14), (0, y0 + 9), (66, y0 + 14)), B_TICK, taper=(0.2, 0.2))
    return cv


def draw_yoke(scale: float = BODY_SCALE) -> Canvas:  # noqa: F811
    cv = Canvas((-70, -110, 120, 110), scale=scale, pad=8)
    pen = Pen(cv, "yoke2")
    Y = A((-40, -80), (10, -82), (48, -62), (84, -24), (100, 24), (96, 70), (60, 92), (0, 86), (-40, 60), (-56, 0))
    C = blob(Y, pen.rng, 1.2, 1.5, 40)
    pen.flat(C, LILAC)
    _plaid_form(pen, C, step=42.0, sag=8.0, crowd=1.1, breaks=0.0)
    pen.line(sub_curve(np.vstack([C, C[:1]]), 0.0, 0.48), B_CONTOUR, taper=(0.15, 0.25))
    pen.broken(A((60, -46), (82, 6), (78, 60)), B_FEATURE * 0.85, pieces=2, gap=0.1)
    fold(pen, A((10, -50), (30, -20), (40, 10)))
    fold(pen, A((-20, -40), (-6, -10), (0, 20)))
    return cv


# ============================================================================ rig

LEG_PARTS = ("thigh_far", "shin_far", "foot_far", "thigh_near", "shin_near", "foot_near")
BONES = [
    Bone("hips", None, (0, 0), None, 0),
    Bone("thigh_far", "hips", HIP_FAR, "thigh_far", 1),
    Bone("shin_far", "thigh_far", (0, THIGH), "shin_far", 0.6),
    Bone("foot_far", "shin_far", (0, SHIN), "foot_far_flat", 0.8),
    Bone("arm_far_up", "torso", SHOULDER_FAR, "upper_arm_far", 2),
    Bone("thigh_near", "hips", HIP_NEAR, "thigh_near", 3),
    Bone("shin_near", "thigh_near", (0, THIGH), "shin_near", 2.6),
    Bone("foot_near", "shin_near", (0, SHIN), "foot_near_flat", 2.8),
    Bone("torso", "hips", (0, 0), "torso", 5),
    Bone("head", "torso", NECK_BASE, "head_neutral", 7, scale=HEAD_SIZE),
    Bone("eye_near", "head", (SHOCK_EYE_PIVOTS["near"][0] - NECK_PIVOT[0], SHOCK_EYE_PIVOTS["near"][1] - NECK_PIVOT[1]),
         "eye_shock_near", 7.5),
    Bone("eye_far", "head", (SHOCK_EYE_PIVOTS["far"][0] - NECK_PIVOT[0], SHOCK_EYE_PIVOTS["far"][1] - NECK_PIVOT[1]),
         "eye_shock_far", 7.5),
    Bone("wisps", "head", (WISP_PIVOT[0] - NECK_PIVOT[0], WISP_PIVOT[1] - NECK_PIVOT[1]), "wisps", 7.6),
    Bone("arm_far_fore", "arm_far_up", (0, UPPER_ARM), "forearm_far", 8),
    Bone("hand_far", "arm_far_fore", (0, FOREARM), "hand_far_grip", 10, scale=HAND_SIZE),
    Bone("arm_near_up", "torso", SHOULDER_NEAR, "upper_arm_near", 11),
    Bone("yoke_near", "torso", SHOULDER_NEAR, "yoke_near", 11.5),
    Bone("arm_near_fore", "arm_near_up", (0, UPPER_ARM), "forearm_near", 12),
    Bone("hand_near", "arm_near_fore", (0, FOREARM), "hand_near_grip", 13, scale=HAND_SIZE),
]

# joint offsets (added to the bone offsets) for the full-figure front and side views
_VIEW_OFFSETS = {
    "front": {"arm_near_up": (10.0, 0.0), "yoke_near": (10.0, 0.0), "arm_far_up": (-40.0, -10.0),
              "thigh_near": (-15.0, 0.0), "thigh_far": (-5.0, 6.0), "head": (-14.0, 0.0)},
    "side": {"arm_near_up": (-175.0, 0.0), "yoke_near": (-175.0, 0.0), "arm_far_up": (185.0, -10.0),
             "thigh_near": (-80.0, 0.0), "thigh_far": (70.0, 6.0), "head": (-16.0, 46.0)},
}
TORSO_VARIANTS = ("std", "sit", "down", "front", "side")


def _pose_full(head="neutral", lean=0.0, head_tilt=0.0, breath=0.0, wind=0.0, hands=("grip", "grip"),
               hand_targets=None, oar=None, show_oar=True, shrug=0.0, chuckle=0.0, root=(0.0, 0.0), z=0.0,
               back=False, rise=0.0, angles=None, lod="close", eye_grow=1.0, reach=None, shrug_lift=34.0,
               chuckle_amp=3.0, feet=None, knees=None, foot_kinds=None, foot_angles=None, hand_angles=None,
               hand_flip=None, body="std", view="34", hips=0.0):
    rig = captain_rig(lod)
    oar = oar or OarPose()
    angles = dict(angles or {})
    for side in ("near", "far"):  # the old one-piece leg angles still work: they swing the straight leg
        if f"leg_{side}" in angles:
            angles[f"thigh_{side}"] = angles.pop(f"leg_{side}")
    b = math.sin(2 * math.pi * breath)
    ch = math.sin(2 * math.pi * chuckle * 3) * (1 - abs(2 * chuckle - 1)) if chuckle else 0.0
    angles["hips"] = angles.get("hips", 0.0) + hips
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
    for k_, (dx, dy) in _VIEW_OFFSETS.get(view, {}).items():
        ox, oy = offsets.get(k_, (0.0, 0.0))
        offsets[k_] = (ox + dx, oy + dy)
    sol = rig.solve(angles, root, offsets=offsets)
    root = np.asarray(root, float)
    world: dict[str, float] = {}
    swap: dict[str, str] = {}
    sxs: dict[str, float] = {}
    # ---- legs: two-bone IK to an ankle target, knee forward (screen left) unless knees says otherwise
    for side in ("near", "far"):
        fk = (foot_kinds or {}).get(side, "front" if view == "front" else "flat")
        swap[f"foot_{side}"] = f"foot_{side}_{fk}"
        if feet and side in feet:
            hip = sol[f"thigh_{side}"][0]
            tgt = root + np.asarray(feet[side], float)
            a1, a2, _ = ik2(hip, tgt, THIGH, SHIN, bend=int((knees or {}).get(side, 1)))
            world[f"thigh_{side}"] = a1
            world[f"shin_{side}"] = a2
            world[f"foot_{side}"] = float((foot_angles or {}).get(side, 0.0))
            if abs(((a2 - a1 + 180) % 360) - 180) > 40:
                swap[f"thigh_{side}"] = f"thigh_{side}_bent"
        elif foot_angles and side in foot_angles:
            world[f"foot_{side}"] = float(foot_angles[side])
    extra = []
    if back:
        world.update({"arm_near_up": -6.0 + lean, "arm_far_up": 8.0 + lean, "arm_near_fore": -2.0 + lean,
                      "arm_far_fore": 6.0 + lean})
        sol = rig.solve(angles, root, world=world, offsets=offsets)
        swap.update({"torso": "torso_back", "head": "head_back"})
        return rig.place(sol, z, swap=swap, hide={*LEG_PARTS, "hand_far", "hand_near", "wisps", "eye_near", "eye_far",
                                                  "yoke_near"}, sy={"torso": 1.0 + 0.04 * rise})
    sol = rig.solve(angles, root, world=world, offsets=offsets)
    s_oar = rig.sprites["oar"]
    u = np.array([-math.sin(math.radians(oar.angle)), math.cos(math.radians(oar.angle))])
    grips = {"near": root + np.asarray(oar.grip, float), "far": root + np.asarray(oar.grip, float) + u * oar.spacing}
    hand_theta = oar.angle - 90.0 + 180.0
    for side, hp in (("near", hands[0]), ("far", hands[1])):
        bend = -1 if (hp == "grip" or side == "far") else 1
        sh_pos = sol[f"arm_{side}_up"][0]
        if hp == "grip":
            th = hand_theta
            d = rot(th) @ np.array([0.0, GRIP_Y * HAND_SIZE])
            wrist = grips[side] - d
        elif reach and side in reach:
            ang, frac = reach[side][:2]
            if len(reach[side]) > 2:
                bend = int(reach[side][2])
            a = math.radians(ang + sol["torso"][1])
            wrist = sh_pos + np.array([math.cos(a), math.sin(a)]) * frac * (UPPER_ARM + FOREARM)
            th = None
        else:
            tgt = (hand_targets or {}).get(side)
            if tgt is not None and len(tgt) > 2:
                bend = int(tgt[2])
            wrist = root + np.asarray(tgt[:2] if tgt is not None else (300.0, -900.0), float)
            th = None
        a1, a2, _ = ik2(sh_pos, wrist, UPPER_ARM, FOREARM, bend=bend)
        world[f"arm_{side}_up"] = a1
        world[f"arm_{side}_fore"] = a2
        if hand_angles and side in hand_angles:
            th = float(hand_angles[side])
        world[f"hand_{side}"] = th if th is not None else a2 + (-25 if side == "near" else 25)
        if abs(((a2 - a1 + 180) % 360) - 180) > 50:
            swap[f"arm_{side}_up"] = f"upper_arm_{side}_bent"
        if hand_flip and hand_flip.get(side):
            sxs[f"hand_{side}"] = -1.0
    sol = rig.solve(angles, root, world=world, offsets=offsets)
    if show_oar:
        g = grips["near"]
        if oar.swing:
            lock = g + u * oar.lock
            g = lock + rot(oar.swing) @ (g - lock)
        extra.append((OAR_ORDER, Placed(s_oar, float(g[0]), float(g[1]), z, rotation=oar.angle + oar.swing, tag="prop")))
    hv = {"front": "head_front_", "side": "head_profile_"}.get(view, "head_")
    hname = hv + head
    if hname not in rig.sprites:
        hname = hv + ("shock" if head.startswith("shock") else "neutral")
    swap.update({"head": hname, "hand_near": f"hand_near_{hands[0]}", "hand_far": f"hand_far_{hands[1]}"})
    tv = {"front": "torso_front", "side": "torso_side"}.get(view, "torso" if body == "std" else f"torso_{body}")
    swap["torso"] = tv
    hide = set() if (head.startswith("shock") and view == "34") else {"eye_near", "eye_far"}
    if view != "34" or body in ("down",):
        hide |= {"yoke_near", "wisps"} if view != "34" else {"yoke_near"}
    g = {"eye_near": eye_grow, "eye_far": eye_grow}
    sx = dict(g)
    sx.update(sxs)
    return rig.place(sol, z, swap=swap, extra=extra, hide=hide, sx=sx, sy=g)


def pose(head: str = "neutral", lean: float = 0.0, head_tilt: float = 0.0, breath: float = 0.0, wind: float = 0.0,  # noqa: F811
         hands=("grip", "grip"), hand_targets=None, oar=None, show_oar: bool = True, shrug: float = 0.0,
         chuckle: float = 0.0, root=(0.0, 0.0), z: float = 0.0, back: bool = False, rise: float = 0.0, angles=None,
         lod: str = "close", eye_grow: float = 1.0, reach=None, shrug_lift: float = 34.0, chuckle_amp: float = 3.0,
         *, rim: bool = False, front: bool = False, profile: bool = False, props=(), feet=None, knees=None,
         foot_kinds=None, foot_angles=None, hand_angles=None, hand_flip=None, body: str = "std", view: str = "34",
         hips: float = 0.0) -> list[Placed]:
    """Pose the captain; returns the flat Placed list (world units, rig-root relative). Same positional
    signature as cast.pose. Arguments added in this round (all optional):

    feet        {'near': (x, y), 'far': (x, y)} ankle targets, rig-root relative; the legs solve by two-bone IK
                (hip -> knee -> ankle). The ground of a standing pose is at y = GROUND_Y; an ankle standing on
                it sits at GROUND_Y - FOOT_SOLE. Without feet the legs hang straight (angles 'thigh_*' or the
                old 'leg_*' swing them).
    knees       {'near': +1 | -1}: +1 (default) puts the knee forward, toward screen left.
    foot_kinds  {'near': 'flat' | 'toes' | 'front'} which foot drawing (toes = bent up at the ball).
    foot_angles {'near': deg} world rotation of the foot (0 = sole flat on the ground).
    hand_angles {'near': deg} world rotation of the hand (overrides the automatic wrist angle).
    hand_flip   {'near': True} mirror that hand (side views facing the other way).
    hands       poses now: grip, fist, open, point, pat, flat, palm_up, relaxed.
    reach       {'near': (angle, frac[, elbow_bend])} as before; a third value picks the elbow side.
    hand_targets {'near': (x, y[, elbow_bend])} as before.
    body        torso drawing: 'std', 'sit' (belly over the belt, shirt on the lap), 'down' (tipped onto the
                front: crawling, lying propped).
    hips        rotation of the whole upper body about the waist (deg; -80 tips him forward onto all fours).
    view        '34' (default), 'front' or 'side': full-figure turnaround views (own torso, head and feet).
    rim / front / profile / props as before (backlit variants, frontal heads, profile heads, extra Placed)."""
    pl = _pose_full(head, lean, head_tilt, breath, wind, tuple(hands), hand_targets, oar, show_oar, shrug, chuckle,
                    root, z, back, rise, angles, lod, eye_grow, reach, shrug_lift, chuckle_amp, feet, knees,
                    foot_kinds, foot_angles, hand_angles, hand_flip, body, view, hips)
    pl = pl + [p for p in props]
    if not (rim or front or profile):
        return pl
    sp = build_sprites(lod)
    out = []
    for p in pl:
        name = p.sprite.name
        if front and name.startswith("head_") and not name.startswith(("head_back", "head_front_", "head_profile_")):
            name = name.replace("head_", "head_front_", 1)
        if profile and name.startswith("head_") and not name.startswith(("head_back", "head_profile_")):
            cand = name.replace("head_front_", "head_").replace("head_", "head_profile_", 1)
            name = cand if cand in sp else "head_profile_" + ("shock" if "shock" in name else "neutral")
        if rim and name + "_rim" in sp:
            name = name + "_rim"
        if name != p.sprite.name and name in sp:
            p = replace(p, sprite=sp[name])
        out.append(p)
    return out


_pose_base = _pose_full


# ============================================================================ sprites

_RIM_PARTS = _RIM_PARTS + tuple(f"{p}_{s}" for s in ("near", "far") for p in ("thigh", "shin", "foot")) + (
    "thigh_near_bent", "thigh_far_bent", "upper_arm_near_bent", "upper_arm_far_bent", "foot_near_flat",
    "foot_far_flat", "foot_near_toes", "foot_far_toes") + tuple(f"hand_{s}_{p}" for s in ("near", "far")
                                                                for p in HAND_POSES) + tuple(
    f"torso_{v}" for v in TORSO_VARIANTS if v != "std")
_FILE_HASH = _hashlib.sha1(Path(__file__).read_bytes()).hexdigest()[:12]


def _sprite_registry(lod: str) -> dict:
    """name -> thunk that draws and rasterises that sprite (the full build runs them all; CAPTAIN_LAZY=1 builds
    on first use, for quick iteration)."""
    k = 1.0 if lod == "close" else 1.5
    R = {}
    for h in HEAD_NAMES + ["shock_q1", "shock_q2"]:
        R[f"head_{h}"] = lambda h=h: draw_head(h, k=k, scale=HEAD_SCALE2).sprite(f"head_{h}", NECK_PIVOT)
        R[f"head_front_{h}"] = lambda h=h: draw_head(h, k=k, view="front", scale=HEAD_SCALE2).sprite(f"head_front_{h}",
                                                                                                    (0.0, 215.0))
    for side, piv in SHOCK_EYE_PIVOTS.items():
        R[f"eye_shock_{side}"] = lambda side=side, piv=piv: draw_head("shock", k=k, eyes_only=side, scale=HEAD_SCALE2
                                                                      ).sprite(f"eye_shock_{side}", piv)
    R["head_back"] = lambda: draw_head_back2().sprite("head_back", (0.0, 215.0))
    for h in PROFILE_HEADS:
        R[f"head_profile_{h}"] = lambda h=h: draw_head_profile2(h, k=k, scale=HEAD_SCALE2).sprite(f"head_profile_{h}",
                                                                                                  PROFILE_NECK)
    for name, fn, piv in PROPS:
        R[name] = lambda name=name, fn=fn, piv=piv: fn().sprite(name, piv)
    R["wisps"] = lambda: draw_wisps().sprite("wisps", WISP_PIVOT)
    R["torso"] = lambda: draw_torso().sprite("torso", (0, 0))
    R["torso_back"] = lambda: draw_torso(back=True).sprite("torso_back", (0, 0))
    for v in TORSO_VARIANTS:
        if v != "std":
            R[f"torso_{v}"] = lambda v=v: draw_torso(variant=v).sprite(f"torso_{v}", (0, 0))
    for side, near in (("near", True), ("far", False)):
        R[f"upper_arm_{side}"] = lambda side=side, near=near: draw_upper_arm(near).sprite(f"upper_arm_{side}", (0, 0))
        R[f"upper_arm_{side}_bent"] = lambda side=side, near=near: draw_upper_arm(near, bent=True).sprite(
            f"upper_arm_{side}_bent", (0, 0))
        R[f"forearm_{side}"] = lambda side=side, near=near: draw_forearm(near).sprite(f"forearm_{side}", (0, 0))
        for pose_ in HAND_POSES:
            R[f"hand_{side}_{pose_}"] = lambda side=side, near=near, pose_=pose_: hand2(near, pose_).sprite(
                f"hand_{side}_{pose_}", (0, 0))
        R[f"leg_{side}"] = lambda side=side, near=near: draw_leg(near).sprite(f"leg_{side}", (0, 0))
        R[f"thigh_{side}"] = lambda side=side, near=near: draw_thigh(near).sprite(f"thigh_{side}", (0, 0))
        R[f"thigh_{side}_bent"] = lambda side=side, near=near: draw_thigh(near, bent=True).sprite(f"thigh_{side}_bent",
                                                                                                  (0, 0))
        R[f"shin_{side}"] = lambda side=side, near=near: draw_shin(near).sprite(f"shin_{side}", (0, 0))
        for kind in ("flat", "toes", "front"):
            R[f"foot_{side}_{kind}"] = lambda side=side, near=near, kind=kind: draw_foot(near, kind).sprite(
                f"foot_{side}_{kind}", (0, 0))
        R[f"foot_{side}"] = lambda side=side, near=near: draw_foot(near, "flat").sprite(f"foot_{side}", (0, 0))
    R["oar"] = lambda: draw_oar().sprite("oar", (0, 0))
    R["yoke_near"] = lambda: draw_yoke().sprite("yoke_near", (0, 0))
    for name in list(R):
        if name in [f"head_{h}" for h in HEAD_NAMES] or name in _RIM_PARTS or name.startswith("head_profile_"):
            R[name + "_rim"] = lambda name=name: _rim_of(lod, name)
    return R


def _rim_of(lod, name):
    return rim_variant(build_sprites(lod)[name], side=1)


class _LazySprites(dict):
    def __init__(self, lod):
        super().__init__()
        self._reg = _sprite_registry(lod)

    def __missing__(self, key):
        if key not in self._reg:
            raise KeyError(key)
        self[key] = self._reg[key]()
        return self[key]

    def __contains__(self, key):
        return key in self._reg or dict.__contains__(self, key)


@_cached2
def _build_sprites(lod: str, kit_hash: str) -> dict[str, Sprite]:  # noqa: F811
    reg = _sprite_registry(lod)
    sp: dict[str, Sprite] = {}
    for name, fn in reg.items():
        if not name.endswith("_rim"):
            sp[name] = fn()
    for name in reg:
        if name.endswith("_rim"):
            sp[name] = rim_variant(sp[name[:-4]], side=1)
    return sp


def build_sprites(lod: str = "close") -> dict[str, Sprite]:  # noqa: F811
    if lod not in _SPRITES:
        import os
        if os.environ.get("CAPTAIN_LAZY"):
            _SPRITES[lod] = _LazySprites(lod)
        else:
            _SPRITES[lod] = _build_sprites(lod, _kit_hash() + "|cast2-body2|" + _FILE_HASH)
    return _SPRITES[lod]


def captain_rig(lod: str = "close") -> Rig:  # noqa: F811
    return Rig(BONES, build_sprites(lod))


# ============================================================================ profile head, drawn for the view

HEAD_BOX_PROFILE = (-330, -330, 480, 470)

PROF_SKULL = A((-150, 205), (-192, 160), (-206, 122), (-206, 96), (-196, 62), (-188, 24), (-182, -8), (-192, -38),
               (-206, -62), (-198, -88), (-184, -114), (-170, -146), (-146, -176), (-118, -196), (-92, -214), (-62, -220),
               (-20, -230), (24, -224), (56, -236), (90, -238), (124, -220), (158, -194), (190, -160), (206, -138), (226, -100), (234, -54),
               (226, -6), (206, 38), (172, 76), (124, 104), (92, 132), (78, 170), (74, 214), (66, 244), (-40, 244),
               (-60, 220))
PROF_EAR = A((24, -60), (54, -70), (80, -56), (92, -30), (88, 4), (76, 30), (58, 48), (40, 56), (28, 46), (30, 20),
             (22, -10))
PROF_NOSE = A((-184, -12), (-198, 10), (-220, 38), (-244, 64), (-260, 86), (-266, 104), (-258, 120), (-240, 127),
              (-222, 123), (-210, 115), (-200, 100), (-196, 80), (-190, 50), (-186, 20))
PROF_MUS = A((-200, 102), (-216, 122), (-232, 148), (-242, 174), (-238, 200), (-222, 208), (-204, 196), (-184, 190),
             (-160, 186), (-134, 170), (-120, 146), (-138, 124), (-166, 112), (-186, 104))
PROF_BEARD = A((-26, -18), (2, 0), (10, 60), (22, 112), (14, 190), (-12, 268), (-46, 322), (-90, 352), (-140, 360),
               (-170, 352), (-198, 318), (-214, 268), (-218, 214), (-208, 190), (-186, 182), (-150, 166), (-120, 122),
               (-90, 74), (-62, 28), (-40, -2))
PROF_BEARD_FLOWS = [A((-14, 0), (0, 100), (-20, 200), (-60, 300)), A((-60, 40), (-64, 140), (-84, 240), (-112, 330)),
                    A((-120, 140), (-140, 220), (-150, 300), (-150, 350)), A((-196, 200), (-204, 260), (-184, 340)),
                    A((14, 90), (4, 180), (-30, 280)), A((-170, 176), (-178, 250), (-170, 340))]
PROF_CLUMPS = [(-176, 150, 54, 0.12, -0.20), (-120, 176, 64, 0.06, -0.08), (-64, 132, 46, -0.08, 0.06)]


def _prof_jaw(P, dr):
    P = np.array(P, float, copy=True)
    if dr:
        t = np.clip((P[:, 1] - 140) / 60, 0, 1)
        P[:, 1] += dr * t * t * (3 - 2 * t)
    return P


def _skull_x(y, side):
    """x of the profile skull contour at height y (front: side=-1, back: side=+1)."""
    e = _edges_at(PROF_SKULL, y)
    return e[0] if side < 0 else e[1]


def draw_head_profile2(expr: str = "neutral", scale: float = HEAD_SCALE2, k: float = 1.0, rim: bool = False) -> Canvas:
    """The profile, drawn by hand for this view (faces screen left). Same man: the knobbly skull with a brow
    ridge and a tilted crown knob; the drooping nose breaking the contour with a black wing hook and nostril;
    the walrus moustache seen from the side, hanging over the lip; the spade beard as one mass laid with the
    flow brush, lock tips on its edge; one ear with the gold hoop; the fringe band above the ear wrapping the
    back of the skull and three wind-swept clumps streaming behind. expr: neutral or shock (disc eye, brow
    up, jaw dropped with the beard dragged down, clumps flared, sweat)."""
    shock = expr.startswith("shock")
    dr = {"shock": 62.0, "shock_q1": 54.0, "shock_q2": 70.0}.get(expr, 0.0)
    brow_up = 30.0 if shock else 0.0
    cv = Canvas(HEAD_BOX_PROFILE, scale=scale, pad=6)
    pen = Pen(cv, "captain2p", "head_profile", k=k)
    ident = lambda P, dz=0.0, z=None: np.atleast_2d(np.asarray(P, float))  # noqa: E731
    # ---- clumps streaming behind the skull (drawn first: they grow from under the band)
    pen.reseed("clumps")
    for i, (y, L, wd, bend, lift) in enumerate(PROF_CLUMPS):
        root = A(_skull_x(y, 1) - 14, y)
        d = A(1.0, -0.10 + lift) if not shock else A(0.96, -0.30 + 0.16 * i)
        if shock:
            L *= 1.12
        d = d / np.linalg.norm(d)
        n = A(-d[1], d[0])
        us = np.linspace(0, 1, 14)
        sp_ = np.array([root + d * L * u + n * bend * L * math.sin(math.pi * u * 0.9) * u for u in us])
        wdt = wd * (1 - us ** 1.6) + 1.0
        left, right = sp_ + n * wdt[:, None] / 2, sp_ - n * wdt[:, None] / 2
        Cc = blob(np.vstack([left, right[::-1]]), pen.rng, 0.4, 1.0, 14)
        pen.flat(Cc, GOLD)
        with pen.cv.clipped(path_d(Cc)):
            pen.flat(np.vstack([right[1:], (right[1:] + n * wdt[1:, None] * 0.32)[::-1]]), "#c9952a")
            for (o, a0, a1, amp) in HAIR_STRANDS:
                us2 = np.linspace(a0, min(a1, 1.0), 8)
                pts = np.array([root + d * L * u + n * (o * wd * (1 - u ** 1.5) + bend * L * math.sin(math.pi * u * 0.9) * u
                                                         + amp * math.sin(u * 9 + o * 7)) for u in us2])
                ln(pen, pts, 1.3, pointed=True)
        ln(pen, left[1:], W_CONT * 0.95)
        ln(pen, right[1:], W_CONT * 0.95)
        tip = sp_[-1]
        ln(pen, np.array([tip + d * 30 * t + n * (5 * math.sin(t * 4 + i)) for t in np.linspace(0, 1, 6)]), 1.1,
           pointed=True)
    # ---- skull, neck and face skin
    pen.reseed("skin")
    sk = _prof_jaw(PROF_SKULL, dr * 0.5)
    S = blob(sk, pen.rng, 0.5, 1.2, 30)
    pen.flat(S, SKIN)
    with pen.cv.clipped(path_d(S)):
        # second tone: the turned plane behind the ear and down the nape, the eye socket under the brow ridge
        bk = np.array([(_skull_x(y, 1), y) for y in np.linspace(-150, 240, 30)])
        wd_ = 18 + 30 * np.sin(np.linspace(0, math.pi, 30))
        pen.flat(np.vstack([bk + A(20, 0), (bk - np.stack([wd_, np.zeros(30)], 1))[::-1]]), SKIN_SHADE)
        pen.flat(A((-190, -50), (-150, -54), (-124, -46), (-150, -40), (-182, -40)), SKIN_SHADE, 0.85)
        c = A(-118, 40)
        for _ in range(110):  # stippled blush
            r_ = math.sqrt(pen.rng.uniform()) * 1.0
            t_ = pen.rng.uniform(0, 2 * math.pi)
            p = c + A(math.cos(t_) * 34 * r_, math.sin(t_) * 22 * r_)
            pen.flat(ellipse(p, pen.rng.uniform(1.0, 2.0), 1.6, 6), BLUSH, 0.9)
        for (x, y) in ((-40, -196), (30, -204), (90, -200), (0, -170), (130, -180)):
            pen.flat(ellipse((x, y), 5, 3.5, 8), SKIN_LIGHT)
        ln(pen, A((60, -210), (74, -222), (94, -222)), W_TICK * 1.2)   # the crown knob
    # contour, in broken pieces; the throat and chin are under the beard
    C = np.vstack([S, S[:1]])
    cuts = np.r_[0, np.sort(pen.rng.uniform(0, 1, 7)), 1]
    for a0, a1 in zip(cuts[:-1], cuts[1:]):
        seg = sub_curve(C, a0 + 0.004, max(a0 + 0.01, a1 - 0.004))
        seg = seg[seg[:, 1] < 285]
        if len(seg) > 3:
            ln(pen, seg, W_CONT)
    # ---- ear: C with an inner curl, Y, canal, lobe crease and the gold hoop
    pen.reseed("ear")
    E = blob(PROF_EAR, pen.rng, 0.3, 1.0, 12)
    pen.flat(E, SKIN)
    with pen.cv.clipped(path_d(E)):
        pen.flat(A((40, -50), (78, -48), (82, 0), (66, 24), (44, 30), (52, 0), (50, -30)), SKIN_SHADE)
    ln(pen, np.vstack([E, E[:2]])[: int(len(E) * 0.85)], W_CONT)
    ln(pen, A((40, -52), (68, -50), (78, -24), (72, 6), (58, 22)), W_STD)
    ln(pen, A((58, -26), (50, -10), (46, 6)), W_STD * 0.8)
    ln(pen, A((58, -26), (66, -36)), W_STD * 0.8)
    pen.flat(ellipse((44, 10), 4.2, 5.0, 10), INK)
    ln(pen, A((40, 40), (50, 46)), W_TICK * 1.4)
    ring = np.array([A(42, 64) + 9 * A(math.cos(a), math.sin(a)) for a in np.linspace(-1.3, 4.6, 28)])
    pen.line(ring, 3.6, color=INK, opacity=1.0, taper=(0.02, 0.02), tip=0.9, swell=0.1, wobble=0.0)
    pen.line(ring, 2.0, color=GOLD, opacity=1.0, taper=(0.02, 0.02), tip=0.9, swell=0.1, wobble=0.0)
    # ---- the fringe band: above the ear, round the back of the skull to the nape (horseshoe seen side on)
    pen.reseed("band")
    cen = catmull_rom(A((12, -86), (56, -112), (118, -126), (180, -114), (222, -82), (238, -34), (230, 16),
                        (204, 58), (164, 88)), False, 2.0)
    u = np.linspace(0, 1, len(cen))
    thick = 16 + 50 * np.sin(np.pi * np.clip(u * 1.15, 0, 1)) ** 0.7
    Nn_ = normals(cen)
    if Nn_[len(Nn_) // 2, 0] < 0:
        Nn_ = -Nn_
    outer = cen + Nn_ * (thick * 0.5)[:, None]
    inner = cen - Nn_ * (thick * 0.5)[:, None]
    band = np.vstack([outer, inner[::-1]])
    Bb = blob(band, pen.rng, 1.0, 1.2, 22)
    Bt, _ = kit.lobed(Bb, pen.rng, size=(4, 11), width=(14, 26), start=0.04, end=0.46, flow=lambda p: 10.0, hook=0.6,
                      skip=0.45)
    pen.flat(Bt, GOLD)
    with pen.cv.clipped(path_d(Bt)):
        pen.flat(np.vstack([inner, (inner + Nn_ * 12)[::-1]]), "#c9952a")
        for (a0, a1, off, amp) in ((0.02, 0.34, 0.3, 2.5), (0.10, 0.48, 0.55, 3.0), (0.22, 0.44, 0.8, 2.0),
                                   (0.30, 0.66, 0.4, 3.5), (0.40, 0.58, 0.85, 2.0), (0.50, 0.84, 0.3, 3.0),
                                   (0.60, 0.78, 0.65, 2.0), (0.68, 0.96, 0.5, 3.0), (0.80, 0.94, 0.8, 2.0),
                                   (0.05, 0.18, 0.9, 1.5), (0.52, 0.68, 0.15, 1.5), (0.84, 0.99, 0.3, 2.0)):
            i0, i1 = int(a0 * (len(cen) - 1)), int(a1 * (len(cen) - 1))
            seg = cen[i0:i1 + 1] + Nn_[i0:i1 + 1] * ((0.5 - off) * thick[i0:i1 + 1])[:, None]
            w_ = np.sin(np.linspace(0, math.pi * 3, len(seg))) * amp
            seg = seg + Nn_[i0:i1 + 1] * w_[:, None] * 0.3
            if len(seg) > 2:
                ln(pen, seg, 1.2, pointed=True)
    ln(pen, outer[3:-2], W_CONT)
    for uu in (0.16, 0.34, 0.52, 0.70, 0.86):
        j = int(uu * (len(outer) - 1))
        p0 = outer[j]
        tip = p0 + Nn_[j] * 12 + A(4, 0)
        ln(pen, np.stack([p0 - A(4, 0), (p0 + tip) / 2 + A(0, -2), tip]), 1.15, pointed=True)
    # ---- forehead (quiet), temple, cheek
    pen.reseed("lines")
    for pts in (A((-186, -104), (-160, -110), (-134, -108)), A((-174, -130), (-148, -138), (-118, -136)),
                A((-158, -156), (-128, -164), (-100, -160))):
        ln(pen, pts - A(0, brow_up * 0.8), W_STD * 0.9)
    for pts in (A((-100, -96), (-96, -84)), A((-92, -70), (-88, -58))):
        ln(pen, pts, W_TICK * 1.2)
    for pts in (A((-152, 18), (-126, 10), (-100, 18)), A((-150, 64), (-160, 90), (-150, 120)),
                A((-108, 60), (-106, 72)), A((-96, 52), (-94, 64)), A((-86, 74), (-84, 86)), A((-120, 84), (-118, 96)),
                A((-70, 30), (-68, 42))):
        ln(pen, pts, W_STD * 0.85 if len(pts) > 2 else W_TICK * 1.2)
    # ---- eye
    pen.reseed("eye")
    by = -brow_up
    if not shock:
        white = A((-176, -33), (-162, -42), (-144, -40), (-130, -32), (-140, -25), (-160, -22), (-172, -26))
        Wc = blob(white, pen.rng, 0.15, 0.5, 8)
        pen.flat(Wc, WHITE)
        with pen.cv.clipped(path_d(Wc)):
            pen.flat(ellipse((-165, -30), 9.0, 12.0, 20), INK)
        Cl = catmull_rom(A((-180, -34), (-164, -44), (-146, -42), (-130, -34), (-116, -30)), False, 1.0)
        Nn = normals(Cl)
        prof = 3.6 * np.sin(np.linspace(0.15, math.pi * 0.85, len(Cl))) ** 0.6 + 0.6
        pen.flat(np.vstack([Cl + Nn * prof[:, None], (Cl - Nn * prof[:, None])[::-1]]), INK)
        ln(pen, A((-170, -21), (-156, -20), (-144, -24)), W_STD * 0.8)
        for (x, y) in ((-170, -44), (-160, -46), (-150, -45)):
            ln(pen, A((x, y), (x - 3, y - 6)), W_TICK)
        ln(pen, A((-172, -54), (-152, -58), (-132, -50)), W_STD * 0.95)
        ln(pen, A((-166, -10), (-150, -7), (-136, -12)), W_STD * 0.9)
        ln(pen, A((-156, 2), (-140, 1), (-128, -4)), W_STD * 0.8)
    else:
        c = A(-156, -38)
        D = ellipse(c, 21, 23, 36)
        pen.flat(D, WHITE)
        ln(pen, np.vstack([D, D[:3]]), W_STD * 1.1)
        pen.flat(ellipse(c + A(-12, 0), 3.0, 3.0, 9), INK)
        ln(pen, np.array([c + 26 * A(math.cos(a), math.sin(a)) for a in np.linspace(math.radians(-170), math.radians(-30), 12)]), 2.8)
        ln(pen, np.array([c + 27 * A(math.cos(a), math.sin(a)) for a in np.linspace(math.radians(40), math.radians(130), 10)]), W_STD * 0.9)
    for (a_, L) in ((-30, 14), (0, 15), (28, 13)):  # crow's feet
        p0 = A(-118, -32 + by * 0.2)
        d_ = A(math.cos(math.radians(a_)), math.sin(math.radians(a_)))
        ln(pen, np.stack([p0, p0 + d_ * L]), W_TICK * 1.1, pointed=True)
    # brow: a black wedge with hair spikes on its top edge
    brow = A((-206, -58), (-180, -60), (-150, -64), (-124, -64), (-110, -68), (-122, -78), (-138, -82), (-148, -90),
             (-160, -86), (-174, -92), (-186, -84), (-202, -78))
    if shock:
        brow = brow @ rot(-8).T
    brow = brow + A(0, by)
    pen.flat(blob(brow, pen.rng, 0.3, 0.8, 10), INK)
    # ---- beard (a mass: flow-brushed locks, lock tips on its edge, second tone under the moustache and back)
    pen.reseed("beard")
    BP = PROF_BEARD.copy()
    BP = _prof_jaw(BP, dr)
    flows = [_prof_jaw(f, dr) for f in PROF_BEARD_FLOWS]
    edge = BP[5:14]
    lock_tips(pen, ident, edge, flows, 16, 0, size=(6.5, 19.0))
    Cb = blob(BP, pen.rng, 0.6, 1.5, 30)
    pen.flat(Cb, BEARD)
    with pen.cv.clipped(path_d(Cb)):
        pen.flat(_prof_jaw(A((-220, 176), (-150, 160), (-110, 130), (-110, 180), (-160, 214), (-220, 222)), dr * 0.7),
                 BEARD_SHADE)
        pen.flat(np.vstack([BP[1:6], (BP[1:6] + A(-26, 0))[::-1]]), BEARD_SHADE)
    g = pen.guard
    pen.guard = Guard(cell=2.0, clearance=0.9)
    with pen.cv.clipped(path_d(Cb)):
        flow_brush(pen, ident, BP, flows, lambda p: 3.0 if _seg_dist(p, catmull_rom(BP, True, 4.0)) < 16 else 1.0,
                   230, 0, lock=(3, 5), length=(15.0, 24.0), width=(1.05, 1.4), spacing=7.0, seed_spacing=11.0)
    pen.guard = g
    for pts in (A((-110, 352), (-112, 366), (-108, 378)), A((-160, 356), (-164, 370), (-160, 382))):
        pen.line(_prof_jaw(pts, dr), 1.2, taper=(0.15, 0.7), tip=0.25, swell=0.2, wobble=0.15)
    # ---- mouth (under the moustache): closed - the lower lip and a corner; shock - the open wedge
    pen.reseed("mouth")
    if dr:
        m = A((-212, 186), (-186, 180), (-170, 184), (-172, 186 + dr * 0.7), (-192, 192 + dr * 0.95),
              (-214, 196 + dr * 0.9))
        pen.flat(m, MOUTH_IN)
        pen.flat(A((-208, 186), (-196, 186), (-196, 198), (-207, 199)), CREAM)
        pen.flat(A((-194, 185), (-184, 184), (-185, 196), (-194, 197)), GOLD)
        pen.flat(A((-210, 196 + dr * 0.75), (-190, 192 + dr * 0.78), (-188, 200 + dr * 0.95),
                   (-210, 205 + dr * 0.9)), SKIN_SHADE)
        ln(pen, np.vstack([m, m[:1]]), W_STD * 1.05)
        pen.flat(A((-216, 196 + dr * 0.9), (-190, 192 + dr * 0.95), (-184, 202 + dr), (-212, 210 + dr)), LIP)
    else:
        pen.flat(A((-206, 196), (-190, 194), (-180, 198), (-188, 206), (-204, 206)), LIP)
        ln(pen, A((-206, 194), (-190, 192), (-172, 188)), W_STD)
        ln(pen, A((-172, 188), (-164, 194)), W_TICK * 1.3)
    # ---- moustache from the side: a curtain hanging forward of the lip from under the nose
    pen.reseed("mus")
    Mp = PROF_MUS.copy()
    if dr:
        Mp[:, 1] -= 8 * (Mp[:, 1] > 150)
    Cm = blob(Mp, pen.rng, 0.5, 1.0, 14)
    lower = catmull_rom(Mp[3:10], False, 1.0)
    pen.flat(np.vstack([lower + A(0, 1.5), (lower + A(0, 4.5))[::-1]]), INK)
    pen.flat(Cm, BEARD)
    with pen.cv.clipped(path_d(Cm)):
        st = sub_curve(lower, 0.1, 0.7)
        th = 11 * np.sin(np.linspace(0, math.pi, len(st))) ** 0.8
        pen.flat(np.vstack([st + A(0, 1), (st - np.stack([np.zeros(len(st)), th], 1))[::-1]]), STAIN, 0.9)
        pen.flat(A((-170, 150), (-146, 150), (-150, 176), (-176, 178)), BEARD_SHADE)
        for kk in range(11):
            uu = kk / 10
            a0 = lerp(A(-198, 104), A(-160, 124), uu)
            reach = 0.75 + 0.25 * abs(math.sin(kk * 2.3))
            pts = np.stack([a0, a0 + A(-14 - 4 * uu, 30) * reach, a0 + A(-22 - 8 * uu, 64 - 10 * uu) * reach])
            ln(pen, pts, W_HAIR * 0.95, pointed=True)
    ln(pen, sub_curve(np.vstack([Cm, Cm[:1]]), 0.0, 0.3), 1.9)
    ln(pen, lower, 2.05)
    for uu in np.linspace(0.08, 0.92, 9):
        p0 = sub_curve(lower, uu, uu + 0.005)[0]
        L = 4.5 + 3.5 * abs(math.sin(uu * 23))
        pen.line(np.stack([p0 - A(0, 1), p0 + A(-1.5, L * 0.5), p0 + A(-2.5, L)]), 1.0, taper=(0.1, 0.7), tip=0.25,
                 swell=0.2, wobble=0.1)
    # ---- the nose over everything: breaks the face contour, bulb hanging forward and down
    pen.reseed("nose")
    Cn = blob(PROF_NOSE, pen.rng, 0.4, 1.0, 16)
    pen.flat(Cn, NOSE_RED)
    with pen.cv.clipped(path_d(Cn)):
        pen.flat(A((-272, 104), (-250, 112), (-226, 112), (-214, 106), (-214, 140), (-272, 140)), NOSE_SHADE)
        pen.flat(A((-196, -20), (-180, -20), (-184, 60), (-196, 60)), SKIN, 0.9)
    no = catmull_rom(np.vstack([Cn, Cn[:1]]), False, 1.0)
    L_ = len(no)
    ln(pen, no[int(L_ * 0.18): int(L_ * 0.86)], W_STD * 1.15)     # broken on the lit upper bridge
    ln(pen, no[int(L_ * 0.04): int(L_ * 0.12)], W_STD)
    hook = catmull_rom(A((-196, 70), (-214, 80), (-220, 98), (-210, 112)), False, 1.0)
    Nn = normals(hook)
    prof = 2.2 * np.sin(np.linspace(0.12, math.pi * 0.75, len(hook))) ** 0.7 + 0.4
    pen.flat(np.vstack([hook + Nn * prof[:, None], (hook - Nn * prof[:, None])[::-1]]), INK)
    pen.flat(ellipse((-232, 117), 11, 5.2, 14, -12), INK)
    for (x, y) in ((-238, 70), (-246, 84), (-228, 58), (-250, 96), (-234, 88), (-222, 46)):
        pen.flat(ellipse((x, y), 1.6, 1.5, 6), NOSE_SHADE)
    if shock:
        for (x, y, r, ang) in ((250, -150, 7, -30), (238, -40, 5.5, -10), (-120, -210, 6, -110)):
            a = math.radians(ang)
            d_ = A(math.cos(a), math.sin(a))
            nrm = A(-d_[1], d_[0])
            cc = A(x, y)
            drop = np.vstack([[cc + d_ * r * math.cos(t) + nrm * r * math.sin(t) for t in np.linspace(-math.pi / 2, math.pi / 2, 7)],
                              [cc - d_ * r * 2.3]])
            pen.flat(drop, WHITE)
            ln(pen, np.vstack([drop, drop[:1]]), W_TICK * 1.4)
            ln(pen, np.stack([cc - d_ * r * 3.4, cc - d_ * r * 5.6]), W_TICK * 1.2, pointed=True)
    return cv


# ============================================================================ back of the head, drawn for the view

BACK_SKULL = A((-60, -222), (-8, -230), (40, -226), (84, -232), (126, -214), (166, -184), (196, -140), (214, -90),
               (218, -40), (212, 10), (198, 56), (176, 94), (148, 120), (126, 150), (116, 190), (118, 240),
               (132, 290), (150, 320), (-150, 320), (-128, 290), (-114, 240), (-112, 190), (-122, 150), (-144, 120),
               (-172, 96), (-196, 58), (-212, 12), (-218, -38), (-214, -88), (-200, -132), (-180, -168),
               (-150, -196), (-110, -214))
# the fringe, authored strand by strand: (x at the top edge, length, sideways drift, wave)
BACK_STRANDS = [(-196, 70, -10, 3), (-182, 96, -12, 4), (-166, 80, -8, 3), (-150, 108, -10, 4), (-134, 74, -6, 2),
                (-118, 100, -8, 3), (-100, 86, -4, 4), (-84, 112, -6, 3), (-66, 78, -2, 2), (-50, 102, -4, 4),
                (-32, 90, 0, 3), (-16, 116, -2, 4), (2, 84, 2, 2), (18, 106, 2, 3), (34, 94, 4, 4), (52, 118, 6, 3),
                (68, 80, 4, 2), (86, 104, 8, 4), (102, 90, 6, 3), (120, 110, 10, 4), (136, 76, 8, 2),
                (152, 98, 10, 3), (168, 84, 12, 4), (184, 100, 12, 3), (198, 72, 10, 2)]


def _back_top(x):
    """y of the fringe's top edge at x (a U: lower at the back, rising toward the ears)."""
    u = min(1.0, abs(x) / 224)
    return -64 + 50 * (1 - u ** 2) - 12 + 46 * u ** 6


def draw_head_back2(scale: float = 3.0) -> Canvas:  # noqa: F811
    """The back of the head (C5, over-the-shoulder), drawn for the view: the bald knobbly crown with sun spots
    and a turned-plane second tone; the fringe as a horseshoe band of authored strands from ear to ear with a
    ragged lower edge over the nape; both ears from behind (rim and the back of the cup, the hoop on one);
    a neck narrowing into the collar with three broken creases; the beard's edges just showing beyond the
    jaw; the three wind-swept clumps streaming to screen left. Pivot: the neck (0, 215)."""
    cv = Canvas((-420, -330, 330, 470), scale=scale, pad=6)
    pen = Pen(cv, "captain2d", "head_back2")
    # beard edges, just beyond the jaw (behind everything)
    for side in (1, -1):
        pen.reseed("beard", side)
        tuft = A((side * 160, 30), (side * 200, 56), (side * 210, 110), (side * 196, 160), (side * 168, 196),
                 (side * 132, 196), (side * 116, 150), (side * 130, 80))
        Cb = blob(tuft, pen.rng, 1.0, 1.4, 16)
        Cb, _ = kit.lobed(Cb, pen.rng, size=(6, 14), width=(12, 22), start=0.25, end=0.7, flow=lambda p, s_=side: 90 - s_ * 30,
                          hook=0.5, skip=0.3)
        pen.flat(Cb, BEARD)
        with pen.cv.clipped(path_d(Cb)):
            pen.flat(A((side * 100, 40), (side * 160, 40), (side * 150, 280), (side * 100, 280)), BEARD_SHADE)
            for kk in range(9):
                a0 = A(side * (186 - (kk % 3) * 12), 70 + 12 * kk)
                ln(pen, np.stack([a0, a0 + A(side * 6, 12), a0 + A(side * 4, 26)]), W_HAIR * 0.9, pointed=True)
        ln(pen, np.vstack([Cb, Cb[:2]])[int(len(Cb) * 0.1): int(len(Cb) * 0.8)], W_CONT * 0.9)
    # wind-swept clumps on screen left, rooted under the fringe
    pen.reseed("clumps")
    for i, (y, L, wd, bend) in enumerate(((-120, 150, 54, -0.10), (-70, 176, 64, -0.05), (-20, 124, 46, 0.08))):
        root = A(-float(_edges_at(BACK_SKULL, y)[1]) + 20, y)
        d = A(-1.0, -0.14 + 0.08 * i)
        d = d / np.linalg.norm(d)
        n = A(-d[1], d[0])
        us = np.linspace(0, 1, 14)
        sp_ = np.array([root + d * L * u + n * bend * L * math.sin(math.pi * u * 0.9) * u for u in us])
        wdt = wd * (1 - us ** 1.6) + 1
        left, right = sp_ + n * wdt[:, None] / 2, sp_ - n * wdt[:, None] / 2
        Cc = blob(np.vstack([left, right[::-1]]), pen.rng, 0.4, 1.0, 14)
        pen.flat(Cc, GOLD)
        with pen.cv.clipped(path_d(Cc)):
            pen.flat(np.vstack([left[1:], (left[1:] - n * wdt[1:, None] * 0.3)[::-1]]), "#c9952a")
            for (o, a0, a1, amp) in HAIR_STRANDS:
                us2 = np.linspace(a0, min(a1, 1.0), 8)
                pts = np.array([root + d * L * u + n * (o * wd * (1 - u ** 1.5) + bend * L * math.sin(math.pi * u * 0.9) * u
                                                         + amp * math.sin(u * 9 + o * 7)) for u in us2])
                ln(pen, pts, 1.3, pointed=True)
        ln(pen, left[1:], W_CONT * 0.95)
        ln(pen, right[1:], W_CONT * 0.95)
        ln(pen, np.array([sp_[-1] + d * 28 * t + n * 5 * math.sin(t * 4 + i) for t in np.linspace(0, 1, 6)]), 1.1,
           pointed=True)
    # skull and neck
    pen.reseed("skull")
    S = blob(BACK_SKULL, pen.rng, 0.6, 1.2, 30)
    pen.flat(S, SKIN)
    with pen.cv.clipped(path_d(S)):
        bk = np.array([(_edges_at(BACK_SKULL, y)[1], y) for y in np.linspace(-200, 316, 36)])
        wd_ = 16 + 40 * np.sin(np.linspace(0.2, math.pi - 0.2, 36))
        pen.flat(np.vstack([bk + A(20, 0), (bk - np.stack([wd_, np.zeros(36)], 1))[::-1]]), SKIN_SHADE)
        pen.flat(A((-60, 150), (60, 150), (40, 330), (-40, 330)), SKIN_SHADE, 0.35)   # the hollow of the nape
        for (x, y, r) in ((-60, -180, 6), (20, -196, 4.5), (90, -170, 5), (-120, -130, 4), (40, -140, 3.5)):
            pen.flat(ellipse((x, y), r, r * 0.75, 8), SKIN_LIGHT)
    C = np.vstack([S, S[:1]])
    keep = C[:, 1] < 300
    runs, cur = [], []
    for p_, k_ in zip(C, keep):
        if k_:
            cur.append(p_)
        else:
            if len(cur) > 3:
                runs.append(np.array(cur))
            cur = []
    if len(cur) > 3:
        runs.append(np.array(cur))
    for r in runs:
        cuts = np.r_[0, np.sort(pen.rng.uniform(0, 1, 3)), 1]
        Cr = catmull_rom(r, False, 2.0)
        for a0, a1 in zip(cuts[:-1], cuts[1:]):
            if a1 - a0 > 0.03:
                ln(pen, sub_curve(Cr, a0 + 0.006, a1 - 0.006), W_CONT)
    ln(pen, A((40, -212), (66, -220), (90, -214)), W_TICK * 1.3)      # crown knobs
    ln(pen, A((-150, -150), (-138, -170), (-116, -180)), W_TICK * 1.3)
    for (y, w_) in ((164, 70), (192, 64), (222, 66)):                   # neck creases, broken
        ln(pen, A((-w_, y - 2), (-w_ * 0.45, y + 5), (-6, y + 6)), W_STD * 0.9)
        ln(pen, A((10, y + 6), (w_ * 0.5, y + 3), (w_ * 0.95, y - 4)), W_STD * 0.9)
    ln(pen, A((-6, 240), (0, 280), (4, 316)), W_TICK * 1.4)              # the spine groove
    # ears from behind: the rim and the back of the cup, standing off the skull
    for side in (1, -1):
        pen.reseed("ear", side)
        ex = float(_edges_at(BACK_SKULL, -10)[1 if side > 0 else 0])
        E = A((ex - side * 8, -60), (ex + side * 18, -70), (ex + side * 36, -48), (ex + side * 40, -10),
              (ex + side * 32, 26), (ex + side * 16, 46), (ex - side * 6, 40))
        Ce = blob(E, pen.rng, 0.3, 1.0, 10)
        pen.flat(Ce, SKIN)
        with pen.cv.clipped(path_d(Ce)):
            pen.flat(A((ex - side * 10, -64), (ex + side * 14, -64), (ex + side * 18, 40), (ex - side * 10, 40)),
                     SKIN_SHADE)
        ln(pen, np.vstack([Ce, Ce[:2]])[2: int(len(Ce) * 0.9)], W_CONT)
        ln(pen, A((ex + side * 10, -52), (ex + side * 24, -30), (ex + side * 22, 10)), W_STD * 0.85)
        if side < 0:
            c = A(ex + side * 14, 58)
            ring = np.array([c + 9 * A(math.cos(a), math.sin(a)) for a in np.linspace(-1.3, 4.6, 28)])
            pen.line(ring, 3.6, color=INK, opacity=1.0, taper=(0.02, 0.02), tip=0.9, swell=0.1, wobble=0.0)
            pen.line(ring, 2.0, color=GOLD, opacity=1.0, taper=(0.02, 0.02), tip=0.9, swell=0.1, wobble=0.0)
    # the fringe: a horseshoe from ear to ear, strands growing down over the nape in locks
    pen.reseed("fringe")
    xs = np.linspace(-224, 224, 30)
    top = np.array([(x, _back_top(x)) for x in xs])

    def depth(x):
        u_ = abs(x) / 224
        return (74 + 16 * math.sin(x * 0.045 + 1.0) + 30 * u_ ** 2) * (1 - 0.75 * u_ ** 6)
    bot = np.array([(x * (1.0 + 0.04 * (abs(x) / 224) ** 4), _back_top(x) + depth(x)) for x in xs[::-1]])
    band = np.vstack([top, bot])
    Bb = blob(band, pen.rng, 1.2, 1.2, 26)
    Bt, valleys = kit.lobed(Bb, pen.rng, size=(5, 11), width=(26, 44), start=0.52, end=0.98, flow=lambda p: 95.0,
                            hook=0.5, skip=0.35)
    pen.flat(Bt, GOLD)
    with pen.cv.clipped(path_d(Bt)):
        pen.flat(np.vstack([top + A(0, -4), (top + A(0, 14))[::-1]]), "#c9952a")
        pen.flat(A((150, -100), (260, -100), (260, 200), (160, 200), (150, 60)), "#c9952a", 0.85)
        # locks of 3-4 strands converging to a tip, gaps varied
        for (x0, L, drift, wave) in BACK_STRANDS:
            y0 = _back_top(x0) + 3
            tipx = x0 + drift * 1.6 + 6 * math.sin(x0)
            L = depth(x0) * (0.75 + 0.25 * abs(math.sin(x0 * 0.31)))
            for j, dx in enumerate((-6, 0, 5)[: 2 + int(abs(x0) % 2)]):
                t = np.linspace(0, 1, 8)
                xs_ = x0 + dx + (tipx - x0 - dx) * t ** 1.4 + wave * 0.6 * np.sin(t * 5 + x0 + j)
                ys_ = y0 + (L - 6 * j) * t
                ln(pen, np.stack([xs_, ys_], 1), 1.2 if j else 1.35, pointed=True)
    ln(pen, top[1:-1], W_CONT)
    ln(pen, np.vstack([Bt, Bt[:1]])[int(len(Bt) * 0.5):], W_CONT * 0.85)
    for x0 in (-178, -104, -30, 48, 120, 186):  # strays breaking the lower edge
        y0 = _back_top(x0) + depth(x0) - 6
        ln(pen, A((x0, y0), (x0 + 3, y0 + 12), (x0 + 1, y0 + 22)), 1.1, pointed=True)
    return cv


# ============================================================================ props that act with him

def _prop_raft(scale=3.0):  # noqa: F811
    """The model raft, a real tiny raft: seven balsa logs seen three-quarter from above (log ends with growth
    rings on the near end, the middle logs longest), two cross-beams lashed on, a bamboo cabin with a thatch
    roof, the A-frame mast with a square sail carrying a rust sun-face, and the steering oar at the stern.
    Pivot: the middle of the underside (0, 30), where it sits on a palm."""
    cv = Canvas((-110, -170, 120, 50), scale=scale, pad=6)
    pen = Pen(cv, "prop", "raft2")
    # logs, back to front (back ones higher and a touch shorter)
    for i in range(7):
        k = 6 - i
        y = -14 + i * 6.5 - k * 0.5
        x0 = -86 + abs(i - 3) * 5 + k * 2
        x1 = 84 - abs(i - 3) * 6 - k * 2
        r = 6.0
        P = A((x0, y - r), (x1, y - r), (x1 + 3, y), (x1, y + r), (x0, y + r))
        pen.reseed("log", i)
        C = pen.shape(P, GOLD, 1.3, jitter=0.25, pieces=2, gap_p=0.05)
        pen.split(C, A((x0 - 10, y + 1.5), (x1 + 10, y + 1.5), (x1 + 10, y + 10), (x0 - 10, y + 10)), "#c9952a")
        e = ellipse((x0, y), 3.2, r, 12)
        pen.flat(e, "#f1cf7a")
        pen.line(np.vstack([e, e[:2]]), 1.0, taper=(0.1, 0.1), tip=0.8)
        pen.flat(ellipse((x0, y), 1.2, 2.2, 8), "#b9852a")
    for x in (-50, 46):  # cross-beams with rope lashings
        pen.reseed("beam", x)
        B = pen.shape(A((x - 5, -26), (x + 5, -26), (x + 9, 30), (x - 1, 30)), "#d9a441", 1.2, jitter=0.2, pieces=1)
        for yy in (-12, 4, 18):
            pen.line(A((x - 6, yy - 2), (x + 10, yy + 2)), 0.8, taper=(0.2, 0.2), tip=0.7)
    # cabin
    pen.reseed("cabin")
    H = pen.shape(A((6, -20), (56, -24), (58, 4), (8, 8)), "#d9a441", 1.3, jitter=0.2, pieces=1)
    for xx in (16, 26, 36, 46):
        pen.line(A((xx, -20), (xx + 1, 5)), 0.7, taper=(0.1, 0.1), tip=0.9)
    pen.flat(A((24, -6), (34, -7), (34, 6), (24, 7)), "#3a1412")
    pen.shape(A((0, -18), (30, -42), (64, -24), (58, -16), (30, -34), (6, -12)), "#c9952a", 1.3, jitter=0.3, pieces=1)
    for xx in (14, 28, 44):
        pen.line(A((xx, -28 + (xx - 28) * 0.1), (xx - 2, -18)), 0.7, taper=(0.2, 0.2))
    # A-frame mast
    pen.reseed("mast")
    for x in (-30, -6):
        pen.line(A((x, -4), (-17, -130)), 2.0, taper=(0.05, 0.05), tip=0.85)
    pen.line(A((-26, -60), (-9, -60)), 1.2, taper=(0.1, 0.1), tip=0.8)
    # square sail with the sun-face
    S = pen.shape(A((-62, -124), (32, -122), (28, -54), (-58, -50)), CREAM, 1.5, jitter=0.4, pieces=2)
    pen.split(S, A((-70, -84), (40, -80), (40, -40), (-70, -40)), "#e7d6ad")
    pen.line(A((-66, -126), (36, -124)), 2.0, taper=(0.05, 0.05), tip=0.85)    # yard
    face = ellipse((-15, -90), 17, 16, 18)
    pen.flat(face, "#c4503f")
    pen.line(np.vstack([face, face[:2]]), 0.9, taper=(0.1, 0.1), tip=0.8)
    for dx in (-6, 6):
        pen.flat(ellipse((-15 + dx, -93), 2.6, 3.2, 8), CREAM)
    pen.line(A((-23, -82), (-15, -78), (-7, -82)), 0.9, taper=(0.2, 0.2))
    for a in np.linspace(0, 2 * math.pi, 9)[:-1]:
        p0 = A(-15, -90) + 20 * A(math.cos(a), math.sin(a))
        pen.line(np.stack([p0, p0 + 6 * A(math.cos(a), math.sin(a))]), 0.9, color="#c4503f", opacity=1.0,
                 taper=(0.2, 0.2))
    # steering oar at the stern
    pen.line(A((70, -8), (96, 22), (110, 40)), 1.8, taper=(0.05, 0.1), tip=0.8)
    pen.shape(A((104, 32), (116, 34), (118, 48), (106, 46)), GOLD, 1.0, jitter=0.1, pieces=1)
    return cv


def _prop_rope_taut(scale=3.0):
    """A taut rope running from its pivot (0, 0) off to screen left (1400 units)."""
    cv = Canvas((-1400, -14, 10, 14), scale=scale, pad=6)
    pen = Pen(cv, "prop", "rope_taut")
    kit.rope_turns(pen, A((-1400, 0), (-700, 1), (0, 0)), width=18, pitch=11, w=1.4, fill=GOLD)
    return cv


def _prop_rope_tail(scale=3.0):
    """The slack tail of a hauled rope from a fist (pivot 0, 0) sagging down to the deck behind and lying in
    a loose coil there (drawn for the haul: pivot to the deck is ~ (300, 460))."""
    cv = Canvas((-30, -30, 560, 520), scale=scale, pad=6)
    pen = Pen(cv, "prop", "rope_tail")
    kit.rope_turns(pen, A((0, 0), (90, 40), (200, 220), (270, 440), (330, 480), (430, 486), (520, 470)), width=13,
                   pitch=9, w=1.2, fill=GOLD)
    kit.rope_turns(pen, A((330, 482), (380, 462), (470, 466), (500, 488), (420, 500), (350, 496)), width=13, pitch=9,
                   w=1.2, fill=GOLD)
    return cv


def _prop_deck(scale=2.0):
    """A strip of raft deck (log tops with lashings) for the body to stand or kneel on; pivot top middle."""
    cv = Canvas((-900, -10, 900, 130), scale=scale, pad=6)
    pen = Pen(cv, "prop", "deck")
    C = pen.shape(A((-900, 0), (900, 0), (900, 120), (-900, 120)), "#d9a441", 2.0, jitter=0.6, pieces=6)
    for y in (30, 66, 98):
        pen.line(A((-900, y), (0, y + 2), (900, y - 1)), 1.6, taper=(0.02, 0.02), tip=0.9)
    pen.split(C, A((-900, 66), (900, 66), (900, 130), (-900, 130)), "#c9952a")
    kit.wood_grain(pen, C, 0, 40, (20, 60), 0.9, knots=3)
    for x in (-600, -100, 420):
        for k in range(4):
            pen.line(A((x + k * 9, 0), (x + k * 9 + 5, 120)), 1.0, taper=(0.1, 0.1), tip=0.8)
    return cv


def _prop_sand(scale=2.0):
    """A strip of wet beach for the beach poses: a foam edge on one side; pivot top middle."""
    cv = Canvas((-900, -24, 900, 130), scale=scale, pad=6)
    pen = Pen(cv, "prop", "sand")
    pen.flat(A((-900, 0), (900, 0), (900, 130), (-900, 130)), "#e8c98a")
    pen.flat(A((300, -2), (900, -6), (900, 130), (380, 130), (330, 60)), "#c9a56a")
    for x in np.linspace(320, 880, 9):
        pen.line(A((x, -4), (x + 30, -12), (x + 60, -4)), 1.4, color=CREAM, opacity=1.0, taper=(0.3, 0.3))
    for i in range(40):
        x = float(pen.rng.uniform(-880, 880))
        y = float(pen.rng.uniform(16, 110))
        pen.line(A((x, y), (x + 8, y)), 1.0, color="#b9852a", opacity=1.0, taper=(0.3, 0.3))
    pen.line(A((-900, 0), (0, 2), (900, -2)), 1.6, color="#b9852a", opacity=1.0, taper=(0.02, 0.02), tip=0.9)
    return cv


PROPS = [("prop_model_raft", _prop_raft, (0.0, 30.0)), ("prop_rope", _prop_rope, (0.0, 0.0)),
         ("prop_knife", _prop_knife, (0.0, 30.0)), ("prop_log", _prop_log, (0.0, 0.0)),
         ("prop_rope_taut", _prop_rope_taut, (0.0, 0.0)), ("prop_rope_tail", _prop_rope_tail, (0.0, 0.0)),
         ("prop_deck", _prop_deck, (0.0, 0.0)), ("prop_sand", _prop_sand, (0.0, 0.0)),
         ("prop_chock", lambda: _prop_chock(), (0.0, 0.0))]


def _prop(lod, name, x, y, z, rotation=0.0, scale=1.0, sx=None):
    sp_ = build_sprites(lod)[name]
    return Placed(sp_, float(x), float(y), z, rotation=rotation, scale_x=scale if sx is None else sx, scale_y=scale,
                  tag="prop")


def _find(pl, prefix):
    for p in pl:
        if p.sprite.name.startswith(prefix):
            return p
    return None


def _local_to_world(p, q):
    """World position of the design point q (relative to the sprite's pivot) on Placed p."""
    return A(p.x, p.y) + rot(p.rotation) @ (np.asarray(q, float) * A(p.scale_x, p.scale_y))


# ============================================================================ story poses
# Every preset keeps cast's signature (t, root, z, lod) and the root convention of the standing poses: the
# ground (deck or sand) is at root.y + GROUND_Y, so a figure can be dropped on the same ground line in any pose.

_BODY_OFFSETS = {  # where the rig hangs the limbs on the bespoke torso drawings (added to the bone offsets)
    "down": {"arm_near_up": (-145.0, -15.0), "arm_far_up": (115.0, -15.0), "thigh_near": (-65.0, 0.0),
             "thigh_far": (75.0, 0.0)},
}


def _joints(pl):
    """World positions of the joints in a posed list: shoulders, hips, wrists, knees (by sprite pivots)."""
    J = {}
    for p in pl:
        n = p.sprite.name
        for key, pre in (("sh_near", "upper_arm_near"), ("sh_far", "upper_arm_far"), ("hip_near", "thigh_near"),
                         ("hip_far", "thigh_far"), ("wr_near", "hand_near"), ("wr_far", "hand_far"),
                         ("knee_near", "shin_near"), ("knee_far", "shin_far"), ("neck", "head")):
            if n.startswith(pre) and key not in J:
                J[key] = A(p.x, p.y)
    return J


def _posed(head, root, z, lod, body="std", **kw):
    """pose() with the bespoke torso's joint offsets applied (via the angles/offset hooks of the rig)."""
    if body in _BODY_OFFSETS:
        global _VIEW_OFFSETS
        saved = _VIEW_OFFSETS
        _VIEW_OFFSETS = dict(saved)
        _VIEW_OFFSETS["34"] = _BODY_OFFSETS[body]
        try:
            return pose(head, root=root, z=z, lod=lod, body=body, **kw)
        finally:
            _VIEW_OFFSETS = saved
    return pose(head, root=root, z=z, lod=lod, body=body, **kw)


def crawl_surf(t: float = 0.0, root=(0.0, 0.0), z: float = 0.0, lod: str = "close") -> list[Placed]:  # noqa: F811
    """S43: exhausted, crawling out of the surf on hands and knees toward screen left. Bespoke 'down' torso
    (shirt hanging from the back), the body tipped -78 deg, knees on the sand under the hips, shins and feet
    trailing behind, both hands planted flat ahead under the shoulders, the head hanging. The crawl cycle
    (0.6 Hz) swaps which hand is ahead and rocks the hips."""
    ph = 2 * math.pi * 0.6 * t
    step = math.sin(ph)
    lift = max(0.0, math.sin(ph)) * 26
    tip = -78.0 + 2.0 * step
    G = GROUND_Y
    r = A(root[0], root[1] + G - 470.0 + 6 * math.cos(2 * ph))
    knee_n = A(-40.0 + 30 * step, -50.0)
    knee_f = A(-10.0 - 30 * step, -50.0)
    pl0 = _posed("grief", tuple(r), z, lod, body="down", hips=tip, show_oar=False, hands=("flat", "flat"),
                 hand_targets={"near": (-600.0, 300.0), "far": (-600.0, 300.0)})
    J = _joints(pl0)
    rel = lambda w: tuple(w - r)  # noqa: E731
    feet, wr = {}, {}
    for side, kn in (("near", knee_n), ("far", knee_f)):
        hip = J[f"hip_{side}"]
        kw_ = A(hip[0] + kn[0], root[1] + G + kn[1])
        ankle = kw_ + A(SHIN * 0.995, -SHIN * 0.10)
        feet[side] = rel(ankle)
    sh_n, sh_f = J["sh_near"], J["sh_far"]
    wr["near"] = rel(A(sh_n[0] - 70 - 60 * step, root[1] + G - 40 - lift * (step > 0)))
    wr["far"] = rel(A(sh_f[0] - 150 + 60 * step, root[1] + G - 40 - lift * (step < 0)))
    return _posed("grief", tuple(r), z, lod, body="down", hips=tip, lean=0.0, angles={"head": 58.0 + 3 * step},
                  breath=t / 2.0, wind=t * 1.3, show_oar=False, hands=("flat", "flat"),
                  hand_targets={"near": (*wr["near"], -1), "far": (*wr["far"], -1)},
                  hand_angles={"near": 84.0, "far": 88.0}, feet=feet, foot_angles={"near": 196.0, "far": 192.0})


def face_down_lift_head(t: float = 0.0, root=(0.0, 0.0), z: float = 0.0, lod: str = "close") -> list[Placed]:  # noqa: F811
    """S44: lying face down on the sand, propped on his forearms (elbows under the shoulders, forearms flat
    ahead, hands flat), legs straight out behind with the toes dug in, lifting his head: spits sand
    (grief), then from 0.6 s the gold-tooth grin, the head coming up as he smiles."""
    head = "grief" if t < 0.6 else "grin"
    up = min(1.0, max(0.0, (t - 0.4) / 0.4))
    G = GROUND_Y
    tip = -76.0
    r = A(root[0], root[1] + G - 215.0)
    pl0 = _posed(head, tuple(r), z, lod, body="down", hips=tip, show_oar=False, hands=("flat", "flat"),
                 hand_targets={"near": (-600.0, 300.0), "far": (-600.0, 300.0)})
    J = _joints(pl0)
    rel = lambda w: tuple(w - r)  # noqa: E731
    feet = {}
    for side, dx in (("near", 0.0), ("far", 40.0)):
        hip = J[f"hip_{side}"]
        feet[side] = rel(A(hip[0] + THIGH + SHIN - 40 + dx, root[1] + G - 46))
    wr = {"near": rel(A(J["sh_near"][0] - 280, root[1] + G - 36)), "far": rel(A(J["sh_far"][0] - 330, root[1] + G - 34))}
    return _posed(head, tuple(r), z, lod, body="down", hips=tip, angles={"head": 62.0 + 10.0 * up},
                  breath=t / 2.0, wind=t * 1.3, show_oar=False, hands=("flat", "flat"),
                  hand_targets={"near": (*wr["near"], -1), "far": (*wr["far"], -1)},
                  hand_angles={"near": 90.0, "far": 92.0}, feet=feet, knees={"near": -1, "far": -1},
                  foot_kinds={"near": "toes", "far": "toes"}, foot_angles={"near": 104.0, "far": 100.0})


def sit_pat_log(t: float = 0.0, root=(0.0, 0.0), z: float = 0.0, lod: str = "close") -> list[Placed]:  # noqa: F811
    """S46: content, sitting on the sand beside a log; the far knee up with the far forearm resting across
    it (relaxed hand hanging), the near leg out along the sand, the near hand reaching back to pat the log
    lying beside him, twice in the first second (flat palm, fingers together)."""
    pat = max(0.0, math.sin(min(t, 1.0) * 2 * math.pi * 2)) * (1 if t < 1.0 else 0)
    G = GROUND_Y
    r = A(root[0], root[1] + G - 92.0)
    lean = 5.0
    pl0 = _posed("smug", tuple(r), z, lod, body="sit", lean=lean, show_oar=False, hands=("flat", "relaxed"),
                 hand_targets={"near": (300.0, 0.0), "far": (-300.0, 0.0)})
    J = _joints(pl0)
    rel = lambda w: tuple(w - r)  # noqa: E731
    feet = {"near": rel(A(J["hip_near"][0] - 760, root[1] + G - 44)),
            "far": rel(A(J["hip_far"][0] - 400, root[1] + G - FOOT_SOLE))}
    log_c = A(r[0] + 470, root[1] + G - 62)
    wr_n = A(log_c[0] - 40, log_c[1] - 64 - 46 - 50 * pat)
    pl1 = _posed("smug", tuple(r), z, lod, body="sit", lean=lean, show_oar=False, hands=("flat", "relaxed"),
                 feet=feet, foot_angles={"near": 22.0, "far": 0.0},
                 hand_targets={"near": (*rel(wr_n), 1), "far": (-300.0, 0.0)})
    J1 = _joints(pl1)
    kn = J1["knee_far"]
    wr_f = kn + A(-150, -20)
    pl = _posed("smug", tuple(r), z, lod, body="sit", lean=lean, head_tilt=-4.0, breath=t / 4.0, wind=t * 1.3,
                show_oar=False, hands=("flat", "relaxed"), feet=feet, foot_angles={"near": 22.0, "far": 0.0},
                hand_targets={"near": (*rel(wr_n), 1), "far": (*rel(wr_f), -1)},
                hand_angles={"near": -84.0 + 10 * pat, "far": 24.0}, hand_flip={"near": True})
    log = _prop(lod, "prop_log", log_c[0], log_c[1], z + 0.5, rotation=0.0, scale=1.8)
    return [log] + pl


def haul_rope(t: float = 0.0, root=(0.0, 0.0), z: float = 0.0, lod: str = "close") -> list[Placed]:  # noqa: F811
    """S15: straining, determined: hauling a rope that runs off to screen left, leaning back (line of action
    a long diagonal from the braced front foot up through the back to the head), knees bent, front leg
    braced out, back foot under the hips; both fists on the rope, the tail sagging to the deck behind. One
    heave per 1.25 s: the body sinks back and the hands come in."""
    heave = 0.5 - 0.5 * math.cos(t * 2 * math.pi * 0.8)
    G = GROUND_Y
    lean = 28.0 + 6.0 * heave
    r = A(root[0] + 20 * heave, root[1] + 120.0 + 20 * heave)
    pl0 = _posed("anger", tuple(r), z, lod, lean=lean, show_oar=False, hands=("grip", "grip"))
    J = _joints(pl0)
    rel = lambda w: tuple(w - r)  # noqa: E731
    feet = {"far": rel(A(J["hip_far"][0] - 470, root[1] + G - FOOT_SOLE)),
            "near": rel(A(J["hip_near"][0] + 60, root[1] + G - FOOT_SOLE))}
    u = A(-0.97, -0.22)
    u = u / np.linalg.norm(u)
    g = J["sh_near"] + A(-470 + 30 * heave, 250)
    oar = OarPose(grip=rel(g), angle=dir_angle(u), spacing=190.0)
    pl = _posed("anger", tuple(r), z, lod, lean=lean, head_tilt=-16.0, breath=t / 3.0, wind=t * 1.3, show_oar=False,
                hands=("grip", "grip"), oar=oar, feet=feet, foot_angles={"near": 0.0, "far": -6.0},
                foot_kinds={"near": "toes"})
    gf = g + u * 190.0
    taut = _prop(lod, "prop_rope_taut", gf[0], gf[1], z + 0.2, rotation=math.degrees(math.atan2(-u[1], -u[0])) * -1)
    tail = _prop(lod, "prop_rope_tail", g[0], g[1], z + 0.3, rotation=0.0, scale=1.0)
    tail = replace(tail, scale_y=max(0.4, (root[1] + G - 10 - g[1]) / 486.0))
    # the rope passes behind the far fist and in front of the body
    return [tail] + pl[:] + [taut] if False else _insert_before(pl, "hand_far", [taut, tail])


def _insert_before(pl, prefix, items):
    out = []
    done = False
    for p in pl:
        if not done and p.sprite.name.startswith(prefix):
            out += items
            done = True
        out.append(p)
    return out if done else pl + items


def knife_cut(t: float = 0.0, root=(0.0, 0.0), z: float = 0.0, lod: str = "close") -> list[Placed]:  # noqa: F811
    """S23: kneeling on the deck, sitting back on his heels, bent forward over a soggy log that rests across
    a round chock on the deck; a two-handed cut: the near fist on the knife handle, the far hand flat on the
    back of the blade pressing it down into the log. Each stroke (0.9 Hz) rocks the shoulders forward and
    sinks the blade."""
    cut = 0.5 - 0.5 * math.cos(t * 2 * math.pi * 0.9)
    G = GROUND_Y
    lean = -44.0 - 6.0 * cut
    r = A(root[0], root[1] + G - 250.0)
    pl0 = _posed("anger", tuple(r), z, lod, lean=lean, show_oar=False, hands=("grip", "flat"))
    J = _joints(pl0)
    rel = lambda w: tuple(w - r)  # noqa: E731
    feet = {}
    for side, dx in (("near", 0.0), ("far", -30.0)):
        hip = J[f"hip_{side}"]
        feet[side] = rel(A(hip[0] + 30 + dx, root[1] + G - 44))
    chock_c = A(r[0] - 760, root[1] + G - 88)
    log_c = A(r[0] - 800, root[1] + G - 176 - 44)
    u = A(-0.90, 0.44)                                      # knife: handle -> tip, edge down into the log
    u = u / np.linalg.norm(u)
    g = A(r[0] - 500 - 24 * cut, log_c[1] - 120 + 26 * cut)
    oar = OarPose(grip=rel(g), angle=dir_angle(u), spacing=200.0)
    tipp = g + u * 200
    v = A(-0.96, 0.30)
    rr = dir_angle(v)
    wr_f = tipp + A(40, -20) - rot(rr) @ (A(30, 100) * HAND_SIZE)
    pl = _posed("anger", tuple(r), z, lod, lean=lean, head_tilt=22.0, breath=t / 3.0, show_oar=False,
                hands=("grip", "flat"), oar=oar, feet=feet, knees={"near": 1, "far": 1},
                foot_angles={"near": 186.0, "far": 182.0},
                hand_targets={"far": (*rel(wr_f), -1)}, hand_angles={"far": rr})
    chock = _prop(lod, "prop_chock", chock_c[0], chock_c[1], z + 0.6, scale=1.25)
    log = _prop(lod, "prop_log", log_c[0], log_c[1], z + 0.5, scale=1.5)
    knife = _prop(lod, "prop_knife", g[0], g[1], z, rotation=math.degrees(math.atan2(u[0], -u[1])), scale=2.0)
    deck = _prop(lod, "prop_deck", r[0] - 300, root[1] + G, z + 1.0, scale=1.0)
    return [deck, chock, log] + _insert_before(pl, "hand_near", [knife])


def _prop_chock(scale=3.0):
    """A short round of log standing on the deck, end grain to camera (what the cut log rests on)."""
    cv = Canvas((-90, -90, 90, 90), scale=scale, pad=6)
    pen = Pen(cv, "prop", "chock")
    C = pen.shape(ellipse((0, 0), 74, 70, 40), "#c9952a", 2.0, jitter=0.8, pieces=3)
    pen.flat(ellipse((2, 2), 60, 56, 36), "#f1cf7a")
    for rr_ in (14, 28, 44):
        pen.line(np.vstack([ellipse((3, 3), rr_, rr_ * 0.94, 30)] * 1)[:27], 1.0, taper=(0.2, 0.2), tip=0.6)
    kit.cracks(pen, A(3, 3), -40, 50, 1.0, branches=1)
    _ = C
    return cv


def model_raft_finger(t: float = 0.0, root=(0.0, 0.0), z: float = 0.0, lod: str = "close") -> list[Placed]:  # noqa: F811
    """S7: smug, one brow up; weight on the back leg, the far hand palm-up at chest height holding the model
    raft out in front, the near hand raised beside the beard with the index finger up; on the beat the finger
    comes down and taps the model, which wobbles."""
    tap = max(0.0, math.sin(t * 2 * math.pi * 0.8 - 1.2)) ** 24
    G = GROUND_Y
    r = A(root[0], root[1] + 10.0)
    pl0 = _posed("smug", tuple(r), z, lod, lean=-3.0, show_oar=False, hands=("point", "palm_up"),
                 hand_targets={"near": (0.0, -600.0), "far": (-400.0, -500.0)})
    J = _joints(pl0)
    rel = lambda w: tuple(w - r)  # noqa: E731
    feet = {"far": rel(A(J["hip_far"][0] - 150, root[1] + G - FOOT_SOLE)),
            "near": rel(A(J["hip_near"][0] + 40, root[1] + G - FOOT_SOLE))}
    wr_f = J["sh_far"] + A(-330, 330)
    palm = wr_f + rot(90.0) @ (A(-30, 98) * HAND_SIZE)
    up = J["sh_near"] + A(70, -90)
    down = palm + A(70, -200)
    wr_n = up + (down - up) * tap
    pl = _posed("smug", tuple(r), z, lod, lean=-3.0, head_tilt=-6.0, breath=t / 4.0, wind=t * 1.3, show_oar=False,
                hands=("point", "palm_up"), feet=feet,
                hand_targets={"near": (*rel(wr_n), 1), "far": (*rel(wr_f), -1)},
                hand_angles={"near": 180.0 + 6.0 + 30 * tap, "far": 90.0})
    wob = 6.0 * math.sin(t * 2 * math.pi * 3.0) * math.exp(-3.0 * ((t * 0.8) % 1.0)) if tap > 0.01 or t > 0.3 else 0.0
    raft = _prop(lod, "prop_model_raft", palm[0], palm[1], z, rotation=-4.0 + wob, scale=2.5)
    return _insert_before(pl, "hand_far", [raft]) if False else pl + [raft]


def point_horizon(t: float = 0.0, root=(0.0, 0.0), z: float = 0.0, lod: str = "close") -> list[Placed]:  # noqa: F811
    """S40: wonder; a lunge toward the horizon: front (far) foot forward with the knee bent, back leg long
    with the heel lifted, body leaning into it, the far arm thrown out dead straight with the index finger
    pointing at the horizon (screen left, a touch up); the near arm swung back for balance, hand relaxed.
    Line of action: one diagonal from the back heel through the back and the arm to the fingertip."""
    G = GROUND_Y
    lean = -12.0
    r = A(root[0], root[1] + 60.0)
    pl0 = _posed("wonder", tuple(r), z, lod, lean=lean, show_oar=False, hands=("relaxed", "point"))
    J = _joints(pl0)
    rel = lambda w: tuple(w - r)  # noqa: E731
    feet = {"far": rel(A(J["hip_far"][0] - 420, root[1] + G - FOOT_SOLE)),
            "near": rel(A(J["hip_near"][0] + 330, root[1] + G - FOOT_SOLE - 34))}
    sway = 2.0 * math.sin(t * 2 * math.pi * 0.4)
    ang = -168.0 + sway - lean
    v = A(math.cos(math.radians(ang + lean)), math.sin(math.radians(ang + lean)))
    return _posed("wonder", tuple(r), z, lod, lean=lean, head_tilt=-8.0, breath=t / 4.0, wind=t * 1.3,
                  show_oar=False, hands=("relaxed", "point"), feet=feet, foot_kinds={"near": "toes"},
                  foot_angles={"near": -28.0, "far": 0.0},
                  reach={"far": (ang, 0.995, -1), "near": (66.0, 0.93, 1)},
                  hand_angles={"far": dir_angle(v) + 6.0})


PRESETS = dict(PRESETS)
PRESETS.update({"model_raft_finger": model_raft_finger, "haul_rope": haul_rope, "point_horizon": point_horizon,
                "crawl_surf": crawl_surf, "face_down_lift_head": face_down_lift_head, "sit_pat_log": sit_pat_log,
                "knife_cut": knife_cut})


# ============================================================================ turnaround figures

def stand_front(t: float = 0.0, root=(0.0, 0.0), z: float = 0.0, lod: str = "close") -> list[Placed]:
    """Full figure, frontal (turnaround): frontal head and torso, arms hanging, feet toward camera."""
    G = GROUND_Y
    feet = {"near": (140.0, G - FOOT_SOLE), "far": (-110.0, G - FOOT_SOLE)}
    return pose("neutral", breath=t / 4.0, wind=t * 1.3, show_oar=False, hands=("relaxed", "relaxed"), view="front",
                reach={"near": (78.0, 0.96, 1), "far": (102.0, 0.96, -1)}, feet=feet, root=root, z=z, lod=lod,
                hand_angles={"near": -8.0, "far": 8.0})


def stand_side(t: float = 0.0, root=(0.0, 0.0), z: float = 0.0, lod: str = "close") -> list[Placed]:
    """Full figure in profile facing screen left (turnaround): profile head, side torso, arms hanging."""
    G = GROUND_Y
    feet = {"near": (-60.0, G - FOOT_SOLE), "far": (40.0, G - FOOT_SOLE)}
    return pose("neutral", breath=t / 4.0, wind=t * 1.3, show_oar=False, hands=("flat", "flat"), view="side",
                reach={"near": (94.0, 0.96, 1), "far": (86.0, 0.96, 1)}, feet=feet, root=root, z=z, lod=lod,
                hand_angles={"near": 6.0, "far": 2.0})


def stand_34(t: float = 0.0, root=(0.0, 0.0), z: float = 0.0, lod: str = "close") -> list[Placed]:
    G = GROUND_Y
    feet = {"near": (60.0, G - FOOT_SOLE), "far": (-170.0, G - FOOT_SOLE - 20)}
    return pose("neutral", breath=t / 4.0, wind=t * 1.3, show_oar=False, hands=("relaxed", "relaxed"),
                reach={"near": (84.0, 0.96, 1), "far": (100.0, 0.96, -1)}, feet=feet, root=root, z=z, lod=lod)


PRESETS.update({"stand_front": stand_front, "stand_side": stand_side, "stand_34": stand_34})


# ============================================================================ sheets

def _bbox(pl):
    xs, ys = [], []
    for p in pl:
        s_ = p.sprite
        h, w = s_.rgba.shape[:2]
        k = 1.0 / s_.px_per_unit
        Rm = rot(p.rotation) @ np.diag([p.scale_x * k, p.scale_y * k])
        for cx, cy in ((0, 0), (w, 0), (0, h), (w, h)):
            q = Rm @ (A(cx, cy) - np.asarray(s_.pivot)) + A(p.x, p.y)
            xs.append(q[0])
            ys.append(q[1])
    return min(xs), min(ys), max(xs), max(ys)


def _alpha_bbox(pl, zoom=0.1):
    from toon.draw.rig import preview
    x0, y0, x1, y1 = _bbox(pl)
    c = ((x0 + x1) / 2, (y0 + y1) / 2)
    W, H = int((x1 - x0) * zoom) + 8, int((y1 - y0) * zoom) + 8
    a = preview(pl, (W, H), c, zoom, (0, 0, 0)).astype(float)
    b = preview(pl, (W, H), c, zoom, (255, 255, 255)).astype(float)
    m = (1 - (b - a).mean(-1) / 255) > 0.1
    ys_, xs_ = np.nonzero(m)
    return (c[0] + (xs_.min() - W / 2) / zoom, c[1] + (ys_.min() - H / 2) / zoom,
            c[0] + (xs_.max() - W / 2) / zoom, c[1] + (ys_.max() - H / 2) / zoom)


def render_fit(pl, size, bg, margin=0.06, ground=None, ground_col=None, zoom=None, center=None):
    """Render a posed list into a size (W, H) image, fitted to its inked extent. Returns (rgb, zoom, centre)."""
    from toon.draw.rig import preview
    W, H = size
    if zoom is None or center is None:
        x0, y0, x1, y1 = _alpha_bbox(pl)
        if ground is not None:
            y1 = max(y1, ground + 30)
        zoom = min(W * (1 - 2 * margin) / (x1 - x0), H * (1 - 2 * margin) / (y1 - y0))
        center = ((x0 + x1) / 2, (y0 + y1) / 2)
    k_ = preview(pl, (W, H), center, zoom, (0, 0, 0)).astype(float)
    w_ = preview(pl, (W, H), center, zoom, (255, 255, 255)).astype(float)
    alpha = np.clip(1 - (w_ - k_).mean(-1, keepdims=True) / 255, 0, 1)
    base = np.empty((H, W, 3), float)
    base[:] = bg
    if ground is not None and ground_col is not None:
        gy = int(H / 2 + (ground - center[1]) * zoom)
        base[max(0, gy):, :] = ground_col
        base[max(0, gy - 2):max(0, gy + 2), :] = (90, 60, 30)
    im = (k_ + base * (1 - alpha)).clip(0, 255).astype(np.uint8)
    return im, zoom, center


def silhouette(pl, size, zoom, center, ink=(23, 11, 8), paper=(244, 231, 198)):
    from toon.draw.rig import preview
    a = preview(pl, size, center, zoom, (0, 0, 0)).astype(float)
    b = preview(pl, size, center, zoom, (255, 255, 255)).astype(float)
    m = (1 - (b - a).mean(-1) / 255) > 0.5
    out = np.empty(a.shape, np.uint8)
    out[:] = paper
    out[m] = ink
    return out


def _font(n):
    from PIL import ImageFont
    try:
        return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf", n)
    except OSError:
        return ImageFont.load_default()


STORY_POSES = [("S7  model raft, finger up", "model_raft_finger", 0.0, "deck"),
               ("S15  hauling the rope", "haul_rope", 0.6, "deck"),
               ("S23  two-handed cut over the log", "knife_cut", 0.4, None),
               ("S40  pointing at the horizon", "point_horizon", 0.2, "deck"),
               ("S43  crawling out of the surf", "crawl_surf", 0.3, "sand"),
               ("S44  face down, lifting his head", "face_down_lift_head", 1.0, "sand"),
               ("S46  sitting, patting the log", "sit_pat_log", 0.12, "sand")]
_GROUNDS = {"deck": (217, 164, 65), "sand": (232, 201, 138)}


def sheet_poses(out):
    from PIL import Image, ImageDraw
    from toon.films.whale_test.palette import COBALT as _COB
    font, small = _font(40), _font(30)
    cells = []
    for label, name, t, ground in STORY_POSES:
        pl = PRESETS[name](t)
        G = GROUND_Y
        im, zoom, cen = render_fit(pl, (980, 1040), _rgb(_COB), ground=G, ground_col=_GROUNDS.get(ground or "deck"))
        sw, sh_ = 300, 320
        sil = silhouette(pl, (sw, sh_), zoom * sw / 980, cen)
        cell = Image.new("RGB", (1300, 1120), _rgb(CREAM))
        cell.paste(Image.fromarray(im), (0, 70))
        cell.paste(Image.fromarray(sil), (990, 790))
        d = ImageDraw.Draw(cell)
        d.text((10, 14), label, font=font, fill=_rgb(INK))
        d.text((995, 750), "silhouette", font=small, fill=_rgb(INK))
        cells.append(cell)
    cols = 4
    rows = (len(cells) + cols - 1) // cols
    sheet = Image.new("RGB", (1300 * cols, 1120 * rows), _rgb(CREAM))
    for i, c in enumerate(cells):
        sheet.paste(c, ((i % cols) * 1300, (i // cols) * 1120))
    # the eighth cell: the rig notes (joints)
    d = ImageDraw.Draw(sheet)
    x0, y0 = 3 * 1300 + 40, 1120 + 80
    for k, line in enumerate(["legs: thigh / shin / foot", "hip, knee, ankle joints", "two-bone IK to an ankle target",
                              "(pose(feet=...)), knees forward", "bent-knee and bent-elbow parts",
                              "swap in past 40-50 deg", "", "bespoke drawings:", "torso_sit, torso_down,",
                              "torso_front, torso_side,", "8 hand poses, model raft,", "rope, chock, deck, sand"]):
        d.text((x0, y0 + k * 56), line, font=small, fill=_rgb(INK))
    sheet.save(out / "captain2_poses.png")


def sheet_turnaround(out, sp):
    from PIL import Image, ImageDraw
    from toon.films.whale_test.palette import COBALT as _COB
    small = _font(34)

    def crop(name, h):
        im = Image.fromarray(sp[name].rgba)
        im = im.crop(im.getbbox())
        return im.resize((int(im.width * h / im.height), h), Image.LANCZOS)
    heads = [("front", "head_front_neutral"), ("three-quarter", "head_neutral"), ("profile", "head_profile_neutral"),
             ("back", "head_back")]
    ims = [(lab, crop(n, 640)) for lab, n in heads]
    W1 = sum(i.width for _, i in ims) + 60 * (len(ims) + 1)
    figs = [("full figure: front", stand_front(0.0)), ("three-quarter", stand_34(0.0)), ("side", stand_side(0.0)),
            ("back (C5, shoulders)", back_view_shoulders_rising(0.0))]
    G = GROUND_Y
    zoom = 1180 / (G + 1700)
    fims = []
    for lab, pl in figs:
        im, _, _ = render_fit(pl, (720, 1300), _rgb(_COB), ground=G if not lab.startswith("back") else None,
                              ground_col=_GROUNDS["deck"], zoom=zoom, center=(-40.0, G / 2 - 700))
        fims.append((lab, Image.fromarray(im)))
    W = max(W1, sum(i.width for _, i in fims) + 40 * 5)
    sheet = Image.new("RGB", (W, 640 + 140 + 1300 + 100), _rgb(_COB))
    d = ImageDraw.Draw(sheet)
    x = 60
    for lab, im in ims:
        sheet.paste(im, (x, 40), im)
        d.text((x, 700), lab, font=small, fill=_rgb(CREAM))
        x += im.width + 60
    x = 40
    for lab, im in fims:
        sheet.paste(im, (x, 780))
        d.text((x + 10, 780 + 1300 + 20), lab, font=small, fill=_rgb(CREAM))
        x += im.width + 40
    sheet.save(out / "captain2_turnaround.png")


def sheet_hands(out, sp):
    from PIL import Image, ImageDraw
    font, small = _font(44), _font(30)
    notes = {"grip": "grip (oar, rope, knife)", "fist": "fist", "open": "open, splayed", "point": "point / finger up",
             "pat": "flat from above", "flat": "flat, side (pat, press, plant)", "palm_up": "palm up (holding)",
             "relaxed": "relaxed, hanging"}
    cw, ch = 560, 640
    sheet = Image.new("RGB", (cw * len(HAND_POSES) + 80, ch * 2 + 260), _rgb(LILAC))
    d = ImageDraw.Draw(sheet)
    d.text((40, 30), "HANDS: wedge palm, angular knuckle line, jointed tapering fingers, wrapping thumb, one outline",
           font=font, fill=_rgb(INK))
    for r_, side in enumerate(("near", "far")):
        for i, p in enumerate(HAND_POSES):
            im = Image.fromarray(sp[f"hand_{side}_{p}"].rgba)
            im = im.crop(im.getbbox())
            k = min((cw - 60) / im.width, (ch - 120) / im.height, 0.62)
            im = im.resize((int(im.width * k), int(im.height * k)), Image.LANCZOS)
            x = 40 + i * cw + (cw - im.width) // 2
            y = 130 + r_ * ch + (ch - 100 - im.height) // 2
            sheet.paste(im, (x, y), im)
            if r_ == 0:
                d.text((40 + i * cw + 10, 130 + 2 * ch + 10), notes[p], font=small, fill=_rgb(INK))
        d.text((40, 130 + r_ * ch + 10), f"{side} hand", font=small, fill=_rgb(INK))
    sheet.save(out / "captain2_hands.png")


def sheet_main(out, sp):
    from PIL import Image, ImageDraw
    from toon.draw.rig import preview
    from toon.films.whale_test.palette import COBALT as _COB
    font, small = _font(44), _font(34)
    card = Image.new("RGB", (4300, 2900), _rgb(CREAM))
    d = ImageDraw.Draw(card)
    d.text((70, 40), "THE CAPTAIN (cast2)", font=font, fill=_rgb(INK))
    G = GROUND_Y
    zoom = 1230 / (G + 1700)
    cen = (-60.0, G / 2 - 700)
    x = 70
    for label, pl, bg in (("smug_idle (C1)", smug_idle(1.0), _COB), ("lean_on_oar_shrug (C3)", lean_on_oar_shrug(1.0), _COB),
                          ("shock_recoil (C6)", shock_recoil(0.45), _COB),
                          ("rim light (backlit)", pose("neutral", rim=True), "#1a2a5a")):
        im, _, _ = render_fit(pl, (700, 1300), _rgb(bg), ground=G, ground_col=_GROUNDS["deck"], zoom=zoom, center=cen)
        card.paste(Image.fromarray(im), (x, 130))
        d.text((x, 1450), label, font=small, fill=_rgb(INK))
        x += 740
    im = Image.fromarray(preview(back_view_shoulders_rising(1.2), (560, 1300), (0.0, -620.0), 0.47, _rgb(_COB)))
    card.paste(im, (x, 130))
    d.text((x, 1450), "back view (C5)", font=small, fill=_rgb(INK))
    x += 600
    sil = silhouette(smug_idle(1.0), (560, 1300), zoom, cen)
    card.paste(Image.fromarray(sil), (x, 130))
    d.text((x, 1450), "silhouette", font=small, fill=_rgb(INK))
    panel = Image.new("RGB", (2300, 1180), _rgb(LILAC))
    hx, hy = 40, 60
    for key in ("hand_near_grip", "hand_near_fist", "hand_near_open", "hand_near_point", "hand_far_relaxed",
                "hand_far_palm_up", "hand_near_flat", "hand_near_pat"):
        im = Image.fromarray(sp[key].rgba)
        im = im.crop(im.getbbox())
        im = im.resize((int(im.width * 0.5), int(im.height * 0.5)), Image.LANCZOS)
        if hx + im.width > 2280:
            hx, hy = 40, hy + 560
        panel.paste(im, (hx, hy), im)
        hx += im.width + 60
    card.paste(panel, (70, 1560))
    d.text((70, 1515), "hands (full set: captain2_hands.png)", font=small, fill=_rgb(INK))
    pal = {"ink": INK, "skin": SKIN, "skin 2nd tone": SKIN_SHADE, "blush": BLUSH, "nose": NOSE_RED, "beard": BEARD,
           "stain": STAIN, "eye white": WHITE, "hair": GOLD, "shirt": LILAC, "plaid": COBALT, "trousers": TROUSER,
           "mouth": MOUTH_IN, "rim": RIM}
    for i, (k_, v) in enumerate(pal.items()):
        cx = 2450 + (i % 2) * 900
        cy = 1560 + (i // 2) * 160
        d.rectangle([cx, cy, cx + 150, cy + 130], fill=_rgb(v), outline=_rgb(INK), width=4)
        d.text((cx + 180, cy + 20), k_, font=small, fill=_rgb(INK))
        d.text((cx + 180, cy + 66), v, font=small, fill=_rgb(INK))
    card.save(out / "captain2_sheet.png")


def sheet_expressions(out, sp):
    from PIL import Image, ImageDraw
    from toon.films.whale_test.palette import COBALT as _COB
    small = _font(34)

    def crop(name, h):
        im = Image.fromarray(sp[name].rgba)
        im = im.crop(im.getbbox())
        return im.resize((int(im.width * h / im.height), h), Image.LANCZOS)

    def row(items, h=460):
        ims = [(lab, crop(n, h)) for lab, n in items]
        W = sum(i.width for _, i in ims) + 50 * (len(ims) + 1)
        r = Image.new("RGB", (W, h + 150), _rgb(_COB))
        dd = ImageDraw.Draw(r)
        x = 50
        for lab, im in ims:
            r.paste(im, (x, 30), im)
            dd.text((x, h + 50), lab, font=small, fill=_rgb(CREAM))
            x += im.width + 50
        return r
    r1 = row([(n, "head_" + n) for n in HEAD_NAMES])
    r2 = row([(n, "head_front_" + n) for n in HEAD_NAMES])
    r3 = row([("profile neutral", "head_profile_neutral"), ("profile shock", "head_profile_shock"), ("back", "head_back")])
    W = max(r.width for r in (r1, r2, r3))
    sh = Image.new("RGB", (W, r1.height + r2.height + r3.height), _rgb(_COB))
    sh.paste(r1, (0, 0))
    sh.paste(r2, (0, r1.height))
    sh.paste(r3, (0, r1.height + r2.height))
    sh.save(out / "captain2_expressions.png")


def main():
    from PIL import Image, ImageDraw
    from toon.films.whale_test.palette import COBALT as _COB
    out = Path(__file__).resolve().parents[4] / "films" / "whale-test" / "out" / "sheets"
    out.mkdir(parents=True, exist_ok=True)
    font = _font(44)
    sp = build_sprites()

    def crop(name, scale=0.3):
        im = Image.fromarray(sp[name].rgba)
        im = im.crop(im.getbbox())
        return im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
    rows = []
    for pre in ("head_", "head_front_"):
        ims = [crop(pre + n) for n in HEAD_NAMES]
        hmax = max(i.height for i in ims)
        W = sum(i.width for i in ims) + 40 * (len(ims) + 1)
        row = Image.new("RGB", (W, hmax + 130), _rgb(_COB))
        d = ImageDraw.Draw(row)
        x = 40
        for n, im in zip(HEAD_NAMES, ims):
            row.paste(im, (x, 30 + hmax - im.height), im)
            d.text((x + im.width // 2 - 60, hmax + 60), n, font=font, fill=_rgb(CREAM))
            x += im.width + 40
        rows.append(row)
    W = max(r.width for r in rows)
    sheet = Image.new("RGB", (W, sum(r.height for r in rows)), _rgb(_COB))
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    sheet.save(out / "captain2_heads.png")
    closeup("smug", "front")[0].save(out / "captain2_closeup_front.png")
    closeup("neutral", "34")[0].save(out / "captain2_closeup_34.png")
    closeup("shock", "34", frac=0.5)[0].save(out / "captain2_closeup_shock.png")
    sheet_main(out, sp)
    sheet_turnaround(out, sp)
    sheet_expressions(out, sp)
    sheet_poses(out)
    sheet_hands(out, sp)
    print("wrote captain2 sheets to", out)


if __name__ == "__main__":
    main()
