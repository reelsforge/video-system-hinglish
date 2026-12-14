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


# ============================================================================ sheets

def _rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def main():
    from PIL import Image, ImageDraw, ImageFont
    from toon.draw.rig import preview
    from toon.films.whale_test.palette import COBALT as _COB
    out = Path(__file__).resolve().parents[4] / "films" / "whale-test" / "out" / "sheets"
    out.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf", 44)
        small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf", 34)
    except OSError:
        font = small = ImageFont.load_default()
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
    card = Image.new("RGB", (4300, 2900), _rgb(CREAM))
    d = ImageDraw.Draw(card)
    d.text((70, 40), "THE CAPTAIN (cast2)", font=font, fill=_rgb(INK))
    x = 70
    for label, pl, bg in (("smug_idle (C1)", smug_idle(1.0), _COB), ("lean_on_oar_shrug (C3)", lean_on_oar_shrug(1.0), _COB),
                          ("shock_recoil (C6)", shock_recoil(0.45), _COB),
                          ("rim light (backlit)", pose("neutral", rim=True), "#1a2a5a")):
        im = Image.fromarray(preview(pl, (700, 1300), (-20.0, -400.0), 0.45, _rgb(bg)))
        card.paste(im, (x, 130))
        d.text((x, 1450), label, font=small, fill=_rgb(INK))
        x += 740
    im = Image.fromarray(preview(back_view_shoulders_rising(1.2), (560, 1300), (0.0, -620.0), 0.47, _rgb(_COB)))
    card.paste(im, (x, 130))
    d.text((x, 1450), "back view (C5)", font=small, fill=_rgb(INK))
    x += 600
    pl = smug_idle(1.0)
    a = preview(pl, (560, 1300), (0.0, -380.0), 0.47, (0, 0, 0)).astype(np.float32)
    b = preview(pl, (560, 1300), (0.0, -380.0), 0.47, (255, 255, 255)).astype(np.float32)
    sil = np.empty(a.shape, np.uint8)
    sil[:] = _rgb(CREAM)
    sil[(1 - (b - a).mean(-1) / 255) > 0.5] = _rgb(INK)
    card.paste(Image.fromarray(sil), (x, 130))
    d.text((x, 1450), "silhouette", font=small, fill=_rgb(INK))
    panel = Image.new("RGB", (2300, 1180), _rgb(LILAC))
    hx = 60
    for key in ("hand_near_grip", "hand_far_grip", "hand_near_open", "hand_far_open"):
        im = crop(key, 0.62)
        panel.paste(im, (hx, 260 if "grip" in key else 120), im)
        hx += im.width + 50
    card.paste(panel, (70, 1560))
    d.text((70, 1515), "hands: three-quarter, overlapping fingers, wrapping thumb, crease ticks, pale nails", font=small,
           fill=_rgb(INK))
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
    old = Image.open(out / "captain_closeup_smug.png").convert("RGB")
    new = closeup("smug", "34")[0]
    ov = Image.new("RGB", (2180, 1990), (255, 255, 255))
    ov.paste(old, (0, 70))
    ov.paste(new, (1100, 70))
    dd = ImageDraw.Draw(ov)
    dd.text((20, 10), "old (cast.py)", font=font, fill=(0, 0, 0))
    dd.text((1120, 10), "new (cast2.py)", font=font, fill=(0, 0, 0))
    ov.save(out / "captain_old_vs_new.png")
    _extra_sheets(out, sp, font, small)
    print("wrote captain2 sheets to", out)


def _extra_sheets(out, sp, font, small):
    """captain2_turnaround.png, captain2_expressions.png, captain2_poses.png."""
    from PIL import Image, ImageDraw
    from toon.draw.rig import preview
    from toon.films.whale_test.palette import COBALT as _COB

    def crop(name, h=620):
        im = Image.fromarray(sp[name].rgba)
        im = im.crop(im.getbbox())
        return im.resize((int(im.width * h / im.height), h), Image.LANCZOS)

    def row(items, h=620, bg=_COB, label_h=90):
        ims = [(lab, crop(n, h)) for lab, n in items]
        W = sum(i.width for _, i in ims) + 50 * (len(ims) + 1)
        r = Image.new("RGB", (W, h + 60 + label_h), _rgb(bg))
        d = ImageDraw.Draw(r)
        x = 50
        for lab, im in ims:
            r.paste(im, (x, 30), im)
            d.text((x, h + 50), lab, font=small, fill=_rgb(CREAM))
            x += im.width + 50
        return r
    row([("front", "head_front_neutral"), ("three-quarter", "head_neutral"), ("profile", "head_profile_neutral"),
         ("back", "head_back")]).save(out / "captain2_turnaround.png")
    names = HEAD_NAMES
    r1 = row([(n, "head_" + n) for n in names], 460)
    r2 = row([(n, "head_front_" + n) for n in names], 460)
    r3 = row([("profile neutral", "head_profile_neutral"), ("profile shock", "head_profile_shock")], 460)
    W = max(r.width for r in (r1, r2, r3))
    sh = Image.new("RGB", (W, r1.height + r2.height + r3.height), _rgb(_COB))
    sh.paste(r1, (0, 0))
    sh.paste(r2, (0, r1.height))
    sh.paste(r3, (0, r1.height + r2.height))
    sh.save(out / "captain2_expressions.png")
    poses = [("S7 model raft", model_raft_finger(0.2), (-60, -420)), ("S15 haul rope", haul_rope(0.3), (-120, -420)),
             ("S23 knife cut", knife_cut(0.3), (-120, -420)), ("S40 point", point_horizon(0.2), (-150, -420)),
             ("S43 crawl", crawl_surf(0.3), (-200, -300)), ("S44 face down", face_down_lift_head(1.0), (-250, -250)),
             ("S46 pat log", sit_pat_log(0.1), (-40, -380))]
    ims = []
    for lab, pl, c in poses:
        im = Image.fromarray(preview(pl, (760, 1100), c, 0.42, _rgb(_COB)))
        ImageDraw.Draw(im).text((20, 20), lab, font=small, fill=_rgb(CREAM))
        ims.append(im)
    W = sum(i.width for i in ims[:4])
    sh = Image.new("RGB", (W, 2200), _rgb(CREAM))
    for i, im in enumerate(ims):
        sh.paste(im, ((i % 4) * 760, (i // 4) * 1100))
    sh.save(out / "captain2_poses.png")


if __name__ == "__main__":
    main()
