"""Pet Rock props and graphics: every object the film needs, as code-drawn sprites placed in the world.

    from toon.films.pet_rock import props as P
    placed += P.rock(0, 300, roll=90, glint=0.6)               # the star (base centre at x, y)
    placed += P.box_open(0, 400, scale=0.5, flaps=k, rock_lift=0)
    placed += P.year_card("1975", t)                            # screen-fixed title card

Every function takes x, y (world units, toon.core: 1 unit = 1 output px at zoom 1 on z = 0), z, scale, rot
(degrees clockwise) and t (seconds, for idle motion) and returns list[Placed]. Pivots and natural sizes are
in each docstring (and in NATURAL). Fitted props (section A) are our own drawings
films/pet-rock/refs/props_rock.png and props_pets.png turned into code data by props_fit (flat fills, solid
blacks, ink strokes with width profiles, dots), split into named parts, hidden areas completed, and redrawn
here by rsvg at a high px_per_unit. Graphics (section B, props_gfx) are drawn by code in the same look.

Detail: fitted props take `detail` (1 = default px_per_unit, 2 = double, for camera zooms past ~2x; the rock
is always drawn at 5 px per unit, crisp at a 4x close-up).

A. rock, box_closed, box_open, booklet, dog, cat, bowl, slipper
B. year_card, price_sign, price_tag, command_card, tick, gold_star, flower, order_form, stamp, newspaper,
   tv_frame, counter, banknote, banknotes, coin, wrapping_paper, cardboard_flat, air_hole_pop, end_card
C. prewarm()
"""
from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np

from toon.core import Placed, Sprite
from toon.draw import fit as F
from toon.draw.svg import Canvas
from toon.films.gen_test import sets_fit as sf
from toon.films.pet_rock import props_fit as PF
from toon.films.pet_rock.props_kit import (Xf, cached, clamp01, ease_out, put, soft_ellipse, svg_path)
from toon.stage import light

# ============================================================================================ palette

INK = "#331709"                  # the fitted sepia-black outline of props_rock (pets: #3a1f11)
CARD, CARD_D, CARD_IN = "#dd9462", "#bb7246", "#a35d36"
STRAW, PAGE = "#f9d281", "#fbddb9"
ROCK_L, ROCK_D = "#b0a3a2", "#7b6e6e"
CAT_GREY, DOG_FUR, WATER = "#947a75", "#b85b2d", "#82a5c4"


def _ppu(base: float, detail: int) -> float:
    return base * {0: 0.5, 1: 1.0, 2: 2.0, 3: 3.0}.get(int(detail), 1.0)


def _bbox(f: F.Fitted):
    recs = sf.all_records(f)
    bb = np.array([sf.rec_bbox(r) for r in recs])
    return float(bb[:, 0].min()), float(bb[:, 1].min()), float(bb[:, 2].max()), float(bb[:, 3].max())


def _fills_bbox(f: F.Fitted):
    P = np.vstack([np.asarray(q, float) for fl in f.fills for q in fl.rings])
    return float(P[:, 0].min()), float(P[:, 1].min()), float(P[:, 0].max()), float(P[:, 1].max())


def _canvas(boxes_px, piv, K, ppu, pad=6.0):
    """A canvas in local units (pivot at 0, 0) covering the given source-px boxes."""
    B = np.array(boxes_px, float).reshape(-1, 4)
    x0, y0 = (B[:, 0].min() - piv[0]) * K, (B[:, 1].min() - piv[1]) * K
    x1, y1 = (B[:, 2].max() - piv[0]) * K, (B[:, 3].max() - piv[1]) * K
    return Canvas((x0, y0, x1, y1), scale=ppu, pad=pad)


def _draw(cv, f: F.Fitted, piv, K):
    F.draw(cv, f, dx=-piv[0] * K, dy=-piv[1] * K, k=K)


def _sel(f: F.Fitted, pred) -> F.Fitted:
    return sf.from_records(f, [r for r in sf.all_records(f) if pred(r)])


def _ring_d(R) -> str:
    return F._rings_d([R])


# ============================================================================================ A1. the rock

ROCK_W = 420.0
@lru_cache(maxsize=1)
def _rock_f():
    """The fitted rock without the fit's specks (dots under 3 px, ink crumbs under 15 px), which read as dirt
    at a 4x zoom."""
    def keep(r):
        if isinstance(r, F.Dot):
            return r.r >= 3.0
        if isinstance(r, F.Stroke):
            return float(np.linalg.norm(np.diff(np.asarray(r.pts, float), axis=0), axis=1).sum()) >= 15.0
        return True
    import dataclasses
    f = _sel(PF.part("rock", "rock"), keep)
    fills = [dataclasses.replace(r, rings=[_smooth_ring(q, 6.0) for q in r.rings]) for r in f.fills]
    blacks = [dataclasses.replace(r, rings=[_smooth_ring(q, 2.5) for q in r.rings]) for r in f.blacks]
    return dataclasses.replace(f, fills=fills, blacks=blacks)


def _smooth_ring(q, sigma: float, step: float = 1.5):
    """Resample a closed ring to `step` px and smooth it with a circular Gaussian (sigma px): removes the
    fit's stair-steps on long plane boundaries without moving the shape."""
    P = np.asarray(q, float)
    if len(P) < 6:
        return q
    Q = np.vstack([P, P[:1]])
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    L = np.r_[0, np.cumsum(seg)]
    if L[-1] < 8 * sigma:
        return q
    n = max(12, int(L[-1] / step))
    s = np.linspace(0, L[-1], n, endpoint=False)
    R = np.c_[np.interp(s, L, Q[:, 0]), np.interp(s, L, Q[:, 1])]
    k = int(3 * sigma / step) + 1
    w = np.exp(-0.5 * (np.arange(-k, k + 1) * step / sigma) ** 2)
    w /= w.sum()
    out = np.zeros_like(R)
    for j, wj in enumerate(w):
        out += wj * np.roll(R, j - k, axis=0)
    return out.tolist()


@lru_cache(maxsize=1)
def _rock_geo():
    f = _rock_f()
    x0, y0, x1, y1 = _bbox(f)
    K = ROCK_W / (x1 - x0)
    c = ((x0 + x1) / 2, (y0 + y1) / 2)
    # outline points (ink edge) relative to the centre, in units, for the rolling contact
    big = max(f.fills, key=lambda r: r.area)
    pts = np.vstack([np.asarray(q, float) for fl in f.fills for q in fl.rings])
    hw = float(np.median([np.mean(s.widths) for s in f.strokes])) / 2
    pts = (pts - c) * K
    r = np.hypot(pts[:, 0], pts[:, 1])
    pts = pts * ((r + hw * K) / np.maximum(r, 1e-6))[:, None]
    deg = np.arange(0, 361)
    low = []
    for d in deg:
        a = math.radians(d)
        low.append(float((pts[:, 0] * math.sin(a) + pts[:, 1] * math.cos(a)).max()))
    low = np.array(low)
    travel = np.concatenate([[0.0], np.cumsum((low[1:] + low[:-1]) / 2 * math.radians(1.0))])
    return {"K": K, "c": c, "box": (x0, y0, x1, y1), "low": low, "travel": travel, "H0": float(low[0]),
            "big": big, "h": (y1 - y0) * K}


def rock_size() -> tuple[float, float]:
    """Natural (width, height) of the rock in units."""
    g = _rock_geo()
    return ROCK_W, g["h"]


def rock_roll_travel(roll: float) -> float:
    """How far (units, at scale 1) the rock's centre travels while rolling `roll` degrees without slipping."""
    g = _rock_geo()
    turns, rem = divmod(roll, 360.0)
    T = g["travel"]
    return float(turns * T[-1] + np.interp(rem, np.arange(361), T))


def _rock_low(roll: float) -> float:
    g = _rock_geo()
    return float(np.interp(roll % 360.0, np.arange(361), g["low"]))


@cached
def rock_sprite(ppu: float = 5.0) -> Sprite:
    """The fitted rock, pivot at its centre (the roll axis)."""
    g = _rock_geo()
    cv = _canvas([g["box"]], g["c"], g["K"], ppu)
    _draw(cv, _rock_f(), g["c"], g["K"])
    return cv.sprite("pr_rock", (0.0, 0.0))


@lru_cache(maxsize=4)
def _shadow_sprite(w: float = 470.0, h: float = 70.0) -> Sprite:
    return soft_ellipse("pr_rock_shadow", w, h, color=(70, 44, 34), alpha=0.62, ppu=1.0, power=1.3)


GLINT_AT = (-118.0, -78.0)   # the highlight on the rock's upper left, units from its centre


def rock(x: float, y: float, z: float = 0.0, scale: float = 1.0, rot: float = 0.0, t: float = 0.0,
         shadow: bool = True, roll: float = 0.0, glint: float = 0.0, lift: float = 0.0, travel: bool = True,
         detail: int = 2) -> list[Placed]:
    """The star: a smooth grey beach stone. It never gets a face.
    Pivot: the base centre, on the ground line (x, y). Natural size 420 x 279 units.
    roll   degrees clockwise about its own centre; the lowest point stays on the ground line and (travel=True)
           the rock moves right by the rolling distance (rock_roll_travel), so a roll of 360 is one full turn.
    glint  0..1 a small highlight pop on its upper left (star flare, add blend).
    shadow a soft contact shadow (multiply) that shrinks and fades as the rock is lifted by `lift` units.
    rot    tilts the whole set-up (the ground line) about the pivot."""
    g = _rock_geo()
    X = Xf(x, y, z, scale, rot)
    dx = rock_roll_travel(roll) if travel else 0.0
    cy = -_rock_low(roll) - lift
    out = []
    if shadow:
        k = 1.0 / (1.0 + max(0.0, lift) / 260.0)
        sh = _shadow_sprite()
        out.append(put(sh, X, dx, -4.0, sx=k, sy=k, opacity=min(1.0, 0.95 * k), blend="multiply", tag="prop:rock_shadow"))
    out.append(put(rock_sprite(5.0 if detail >= 1 else 2.5), X, dx, cy, rot=roll, tag="prop:rock"))
    if glint > 0:
        a = math.radians(roll)
        gx = GLINT_AT[0] * math.cos(a) - GLINT_AT[1] * math.sin(a)
        gy = GLINT_AT[0] * math.sin(a) + GLINT_AT[1] * math.cos(a)
        fl = light.star_flare(60.0)
        s = 0.25 + 0.85 * math.sin(min(1.0, glint) * math.pi / 2)
        out.append(put(fl, X, dx + gx, cy + gy, rot=20 * glint, sx=s, sy=s, opacity=min(1.0, 1.6 * glint),
                       blend="add", tag="prop:glint"))
    return out


# ============================================================================================ A2. the boxes

OB_FRONT_W_PX = 554.0    # the open box's front wall width (px) ...
CB_FRONT_W_PX = 568.0    # ... and the closed box's: both boxes get the same world size


@lru_cache(maxsize=1)
def _ob_geo():
    f = PF.fitted("rock")
    r = f.select({"ob_rock"})
    rx0, ry0, rx1, ry1 = _fills_bbox(r)
    K = ROCK_W / (rx1 - rx0) * 0.96          # the fitted rock sits in the box at the rock's own size
    allb = _bbox(f.select({"ob_back", "ob_front", "ob_lflap", "ob_rflap", "ob_straw"}))
    fr = _bbox(f.select({"ob_front"}))
    piv = ((fr[0] + fr[2]) / 2, fr[3] - 4.0)
    seat = ((rx0 + rx1) / 2, ry1 - 6.0)
    return {"K": K, "piv": piv, "box": allb, "seat": ((seat[0] - piv[0]) * K, (seat[1] - piv[1]) * K)}


@lru_cache(maxsize=1)
def _cb_geo():
    f = PF.part("rock", "cbox")
    K = _ob_geo()["K"] * OB_FRONT_W_PX / CB_FRONT_W_PX
    b = _bbox(f)
    piv = ((b[0] + b[2]) / 2, b[3] - 4.0)
    holes = []
    for bl in f.blacks:
        P = np.asarray(bl.rings[0], float)
        c = P.mean(0)
        Q = np.roll(P, -1, 0)
        r = float(np.sqrt(abs((P[:, 0] * Q[:, 1] - P[:, 1] * Q[:, 0]).sum()) / 2 / math.pi))
        holes.append(((c[0] - piv[0]) * K, (c[1] - piv[1]) * K, r * K))
    holes.sort()
    return {"K": K, "piv": piv, "box": b, "holes": holes}


def box_holes() -> list[tuple[float, float, float]]:
    """The closed box's air holes: (x, y, radius) in units from its pivot at scale 1 (front four, then side)."""
    return list(_cb_geo()["holes"])


@cached
def box_closed_sprite(ppu: float) -> Sprite:
    g = _cb_geo()
    cv = _canvas([g["box"]], g["piv"], g["K"], ppu)
    _draw(cv, PF.part("rock", "cbox"), g["piv"], g["K"])
    return cv.sprite("pr_box_closed", (0.0, 0.0))


def box_closed(x: float, y: float, z: float = 0.0, scale: float = 1.0, rot: float = 0.0, t: float = 0.0,
               shadow: bool = True, detail: int = 1) -> list[Placed]:
    """The closed carry box with its handle and round air holes.
    Pivot: base centre (the bottom of the front wall, on the ground). Natural size about 830 x 760 units
    (front face 576 wide); the same world size as box_open, which holds the rock at scale 1."""
    X = Xf(x, y, z, scale, rot)
    out = []
    if shadow:
        sh = _box_shadow()
        out.append(put(sh, X, 120.0, -30.0, opacity=0.85, blend="multiply", tag="prop:box_shadow"))
    out.append(put(box_closed_sprite(_ppu(2.0, detail)), X, tag="prop:box_closed"))
    return out


@lru_cache(maxsize=1)
def _box_shadow() -> Sprite:
    return soft_ellipse("pr_box_shadow", 1050.0, 170.0, color=(70, 44, 34), alpha=0.5, ppu=0.5, power=1.2)


# ---- the open box: parts, completion behind the rock, flaps, springing shavings

LFLAP_H = ((160.0, 1428.0), (370.0, 1212.0))
RFLAP_H = ((704.0, 1560.0), (948.0, 1400.0))
OPEN_CENTRE = (520.0, 1392.0)


def _in_ellipse(P, e, shrink=0.0):
    cx, cy, rx, ry = e
    P = np.asarray(P, float)
    return ((P[:, 0] - cx) / (rx - shrink)) ** 2 + ((P[:, 1] - cy) / (ry - shrink)) ** 2 < 1.0


def _ob_canvas(ppu, boxes=None):
    g = _ob_geo()
    return _canvas([boxes or g["box"]], g["piv"], g["K"], ppu), g


@cached
def box_open_layer(name: str, ppu: float) -> Sprite:
    """One layer of the open box (pivot = the box's base centre): back, front, straw_back, straw_front."""
    f = PF.fitted("rock")
    g = _ob_geo()
    part = f.select({{"back": "ob_back", "front": "ob_front", "straw_front": "ob_straw_front",
                      "straw_back": "ob_straw"}[name]})
    if name == "back":
        part = _sel(part, lambda r: not (isinstance(r, (F.Stroke, F.Dot, F.Fill)) and _in_flaps(r)))
    cv = _canvas([_bbox(part)], g["piv"], g["K"], ppu)
    if name == "straw_back":
        # completion: where the fitted rock lay, the box's shaded inside and a nest of shavings drawn
        # like the fitted ones (straw ribbons with the same ink outline), so the rock can be lifted out
        cx, cy, rx, ry = PF.OB_ROCK
        K = g["K"]
        tr = f"translate({-g['piv'][0] * K:.3f},{-g['piv'][1] * K:.3f}) scale({K:.6f})"
        hole = F._rings_d([[[cx + (rx + 8) * math.cos(a), cy + (ry + 8) * math.sin(a)]
                            for a in np.linspace(0, 2 * math.pi, 72, endpoint=False)]])
        ink_w = 2 * PF.half_width("rock")
        with cv.group(tr):
            cv.fill(hole, CARD_IN)
            with cv.clipped(hole):
                for P, w in _nest_strands():
                    cv.fill(F.ink_profile(P, [w + 2 * ink_w] * len(P)), INK)
                    cv.fill(F.ink_profile(P, [w] * len(P)), STRAW)
    _draw(cv, part, g["piv"], g["K"])
    return cv.sprite(f"pr_ob_{name}", (0.0, 0.0))


FLAP_STATES = 12


@lru_cache(maxsize=1)
def _straw_mask():
    """Where the drawing has straw-coloured shavings (source px), grown 9 px to take in their ink outlines."""
    A = PF.target("rock")
    lab = F._lab(A[..., :3].astype(np.float32))
    d = np.linalg.norm(lab - F._lab(F._rgb(STRAW)[None, None])[0, 0], axis=2)
    m = ((d < 12) & (A[..., 3] > 128)).astype(np.uint8)
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))


@lru_cache(maxsize=2)
def _flap_mask(which: str):
    """The flap's area (source px): its fitted fills, closed, grown to the outside of its ink line."""
    part = PF.part("rock", "ob_lflap" if which == "l" else "ob_rflap")
    m = np.zeros((2048, 2048), np.uint8)
    for fl in part.fills:
        for q in fl.rings:
            cv2.fillPoly(m, [np.round(np.asarray(q)).astype(np.int32)], 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    return m


@lru_cache(maxsize=2)
def _flap_ring(which: str):
    m = _flap_mask(which)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = cv2.convexHull(max(cs, key=cv2.contourArea))   # a flap is a flat convex panel: no bites from shavings
    return cv2.approxPolyDP(c, 1.2, True)[:, 0, :].astype(float)


def _in_flaps(r) -> bool:
    """True if a fitted record lies (mostly) on a flap's outline: the back layer drops those."""
    try:
        pts = np.asarray(sf.rec_points(r), float)
    except Exception:
        return False
    if len(pts) == 0:
        return False
    hit = 0
    for w in ("l", "r"):
        m = cv2.dilate(_flap_mask(w), np.ones((15, 15), np.uint8))
        xi = np.clip(np.round(pts[:, 0]).astype(int), 0, 2047)
        yi = np.clip(np.round(pts[:, 1]).astype(int), 0, 2047)
        hit = max(hit, m[yi, xi].mean())
    return hit > 0.6


@lru_cache(maxsize=1)
def _nest_strands():
    """Code-drawn shavings for the hollow under the rock: curved ribbons (source px), back to front."""
    rng = np.random.default_rng(16)
    cx, cy, rx, ry = PF.OB_ROCK
    out = []
    for i in range(70):
        a, r = rng.uniform(0, 2 * math.pi), math.sqrt(rng.uniform(0, 1.0))
        x, y = cx + 1.05 * rx * r * math.cos(a), cy + 1.05 * ry * r * math.sin(a)
        ang = rng.uniform(-0.6, 0.6) + (0 if rng.random() < 0.6 else math.pi / 2)
        L = rng.uniform(60, 130)
        bend = rng.uniform(-0.9, 0.9)
        n = 6
        pts = []
        for k in range(n):
            u = k / (n - 1) - 0.5
            th = ang + bend * u
            pts.append((x + L * u * math.cos(th), y + L * u * math.sin(th) * 0.6))
        out.append((np.asarray(pts), rng.uniform(9.0, 13.0)))
    out.sort(key=lambda q: q[0][:, 1].mean())
    return out


def _flap_affine(which: str, k: float):
    """k = 1 open (as drawn) ... 0 shut. Maps a flap point (source px) to its folded position (source px)."""
    A, B = map(np.asarray, LFLAP_H if which == "l" else RFLAP_H)
    poly = np.asarray(PF.OB_LFLAP if which == "l" else PF.OB_RFLAP, float)
    u = B - A
    mid = (A + B) / 2
    # far edge = the flap vertices farthest from the hinge line
    n = np.array([-u[1], u[0]]) / np.linalg.norm(u)
    dist = (poly - A) @ n
    far = poly[np.argsort(-np.abs(dist))[:2]].mean(0)
    v_open = far - mid
    v_closed = (np.asarray(OPEN_CENTRE) - mid) * (1.06 if which == "l" else 1.0)
    phi = (1.0 - k) * math.pi / 2
    v = v_open * math.cos(phi) + v_closed * math.sin(phi)
    M = np.linalg.inv(np.stack([u, v_open], 1))      # P - A = a u + b v_open

    def fn(P):
        P = np.asarray(P, float)
        ab = (P - A) @ M.T
        return A + np.outer(ab[:, 0], u) + np.outer(ab[:, 1], v)
    flipped = (u[0] * v[1] - u[1] * v[0]) * (u[0] * v_open[1] - u[1] * v_open[0]) < 0
    return fn, flipped


@cached
def flap_sprite(which: str, state: int, ppu: float) -> Sprite:
    """A flap of the open box folded to state/FLAP_STATES (FLAP_STATES = open as drawn, 0 = shut)."""
    g = _ob_geo()
    part = PF.part("rock", "ob_lflap" if which == "l" else "ob_rflap")
    poly = _flap_ring(which)
    straw_lab = F._lab(F._rgb(STRAW)[None, None])[0, 0]
    keep = lambda r: (not isinstance(r, F.Fill)) or np.linalg.norm(F._lab(F._rgb(r.color)[None, None])[0, 0] - straw_lab) > 18  # noqa: E731
    part = _sel(part, keep)
    sm = _straw_mask()

    def clean(r):   # ink fragments of shavings that crossed the flap in the drawing
        if isinstance(r, F.Fill):
            return r.area > 20000 or sm[int(np.clip(np.mean(np.asarray(r.rings[0])[:, 1]), 0, sm.shape[0] - 1)),
                                       int(np.clip(np.mean(np.asarray(r.rings[0])[:, 0]), 0, sm.shape[1] - 1))] == 0
        pts = np.asarray(sf.rec_points(r), float)
        xi = np.clip(np.round(pts[:, 0]).astype(int), 0, sm.shape[1] - 1)
        yi = np.clip(np.round(pts[:, 1]).astype(int), 0, sm.shape[0] - 1)
        return sm[yi, xi].mean() < 0.3
    part = _sel(part, clean)
    fn, flipped = _flap_affine(which, state / FLAP_STATES)
    w = sf.xform(part, fn)
    wp = fn(poly)
    cv = _canvas([_bbox(w), (*wp.min(0), *wp.max(0))], g["piv"], g["K"], ppu)
    K = g["K"]
    with cv.group(f"translate({-g['piv'][0] * K:.3f},{-g['piv'][1] * K:.3f}) scale({K:.6f})"):
        cv.fill(F._rings_d([wp]), CARD)
    _draw(cv, w, g["piv"], g["K"])
    with cv.group(f"translate({-g['piv'][0] * K:.3f},{-g['piv'][1] * K:.3f}) scale({K:.6f})"):
        svg_path(cv, F._rings_d([wp]), stroke=INK, w=2 * PF.half_width("rock"))
    if flipped:   # the flap's inner face: the same cardboard, in shade
        K = g["K"]
        with cv.group(f"translate({-g['piv'][0] * K:.3f},{-g['piv'][1] * K:.3f}) scale({K:.6f})", opacity=0.38):
            for fl in w.fills:
                cv.fill(F._rings_d(fl.rings), "#6e3a1e")
    return cv.sprite(f"pr_flap_{which}{state}", (0.0, 0.0))


# three loose shavings that spring when the bedding settles: (root px, control points relative px)
SPRINGS = [((300.0, 1330.0), [(0, 0), (-10, -22), (-26, -40), (-50, -48), (-70, -44)]),
           ((790.0, 1345.0), [(0, 0), (8, -24), (24, -42), (48, -50), (66, -46)]),
           ((640.0, 1500.0), [(0, 0), (14, -18), (34, -30), (58, -32), (76, -26)])]


@cached
def spring_sprite(i: int, ppu: float) -> Sprite:
    g = _ob_geo()
    K = g["K"]
    root, pts = SPRINGS[i]
    P = np.asarray(pts, float) * K
    cv = Canvas((P[:, 0].min() - 14, P[:, 1].min() - 14, P[:, 0].max() + 14, P[:, 1].max() + 14), scale=ppu, pad=4)
    ink_w = 2 * PF.half_width("rock") * K
    w = 11.0 * K
    cv.fill(F.ink_profile(P, [w + 2 * ink_w] * len(P)), INK)
    cv.fill(F.ink_profile(P, [w] * len(P)), STRAW)
    return cv.sprite(f"pr_spring{i}", (0.0, 0.0))


def box_open(x: float, y: float, z: float = 0.0, scale: float = 1.0, rot: float = 0.0, t: float = 0.0,
             rock: bool = True, flaps: float = 1.0, settle: float = 1.0, rock_lift: float = 0.0,
             rock_roll: float = 0.0, glint: float = 0.0, shadow: bool = True, detail: int = 1) -> list[Placed]:
    """The open carry box with the rock on a bed of wood shavings.
    Pivot: base centre (bottom of the front wall). Natural size about 1030 x 940 units at scale 1; the rock in
    it is rock() at the same scale (420 units wide), so it can be lifted in or out (rock_lift, units up).
    Layers back to front: back wall + handle panel, flaps (while open), shavings behind the rock, the rock,
    front + side wall, shavings in front, flaps (once past half shut).
    flaps   1 = open as drawn ... 0 = shut (each fitted flap folds about its hinge, a projected 3D turn).
    settle  0..1: three loose shavings spring and settle (0 = at rest before, 1 = settled)."""
    X = Xf(x, y, z, scale, rot)
    ppu = _ppu(2.0, detail)
    g = _ob_geo()
    out = []
    if shadow:
        out.append(put(_box_shadow(), X, 100.0, -30.0, opacity=0.85, blend="multiply", tag="prop:box_shadow"))
    out.append(put(box_open_layer("back", ppu), X, tag="prop:box_back"))
    st = int(round(clamp01(flaps) * FLAP_STATES))
    flap_pl = [put(flap_sprite(w, st, ppu), X, tag=f"prop:flap_{w}") for w in ("l", "r")]
    if st > FLAP_STATES // 2:
        out += flap_pl
    out.append(put(box_open_layer("straw_back", ppu), X, tag="prop:straw"))
    if rock:
        sx, sy = g["seat"]
        out += _rock_in_box(X, sx, sy, rock_lift, rock_roll, glint)
    out.append(put(box_open_layer("front", ppu), X, tag="prop:box_front"))
    out.append(put(box_open_layer("straw_front", ppu), X, tag="prop:straw"))
    s = clamp01(settle)
    for i, (root, _) in enumerate(SPRINGS):
        amp = (26.0, -22.0, 30.0)[i]
        ph = (0.0, 0.7, 0.35)[i]
        ang = amp * math.exp(-4.0 * s) * math.sin(2 * math.pi * 2.6 * s + ph) if 0 < s < 1 else 0.0
        lx, ly = (root[0] - g["piv"][0]) * g["K"], (root[1] - g["piv"][1]) * g["K"]
        out.append(put(spring_sprite(i, ppu), X, lx, ly, rot=ang, sy=1.0 + 0.15 * abs(ang) / 30.0, tag="prop:straw"))
    if st <= FLAP_STATES // 2:
        out += flap_pl
    return out


def _rock_in_box(X: Xf, sx, sy, lift, roll, glint):
    x, y = X.at(sx, sy)
    pl = rock(x, y, X.z, X.s, X.rot, shadow=True, roll=roll, glint=glint, lift=lift, travel=False)
    for p in pl:
        if p.tag == "prop:rock_shadow":
            p.scale_x *= 0.7
            p.scale_y *= 0.5
            p.opacity *= 0.8
    return pl


# ============================================================================================ A3. the booklet

BOOK_W = 340.0


@lru_cache(maxsize=1)
def _book_geo():
    cov = PF.part("rock", "book_cover")
    x0, y0, x1, y1 = _fills_bbox(cov)
    K = BOOK_W / (x1 - x0)
    b = _bbox(PF.fitted("rock").select({"book_cover", "book_pages"}))
    piv = ((x0 + x1) / 2, y1)
    spine = (x0 + 4.0, y1)
    outline = max(cov.fills, key=lambda r: r.area).rings[0]
    return {"K": K, "piv": piv, "box": b, "spine": spine, "outline": outline, "cover_box": (x0, y0, x1, y1)}


TITLE_LINES = [("THE CARE", 1.0), ("AND TRAINING", 1.0), ("OF YOUR", 1.0), ("PET ROCK", 1.55)]


@cached
def book_sprite(kind: str, title: bool, ppu: float) -> Sprite:
    """kind: 'pages' (the fanned page edges behind), 'cover' (front, optional title), 'inside' (the cover's
    inner face), 'page' (a page with dummy grey text lines). Pivot: the spine's foot (cover, inside, page) or
    the booklet's base centre (pages)."""
    from toon.films.pet_rock import props_kit as KT
    g = _book_geo()
    K = g["K"]
    if kind == "pages":
        part = PF.part("rock", "book_pages")
        cv = _canvas([_bbox(part)], g["piv"], K, ppu)
        _draw(cv, part, g["piv"], K)
        return cv.sprite("pr_book_pages", (0.0, 0.0))
    sp = g["spine"]
    cov = PF.part("rock", "book_cover")
    cv = _canvas([_bbox(cov)], sp, K, ppu)
    ink_w = 2 * PF.half_width("rock") * K
    O = (np.asarray(g["outline"], float) - sp) * K
    d = KT.poly_d(O)
    if kind == "cover":
        _draw(cv, cov, sp, K)
        if title:
            x0, y0, x1, y1 = [(v - o) * K for v, o in zip(g["cover_box"], (sp[0], sp[1], sp[0], sp[1]))]
            # a 1970s print panel: a double rule frame and the title in Rockwell Bold
            fx0, fx1, fy0, fy1 = x0 + 34, x1 - 22, y0 + 44, y0 + 250
            KT.svg_path(cv, KT.rrect_d(fx0, fy0, fx1, fy1, 6), stroke="#8c3a22", w=2.4)
            KT.svg_path(cv, KT.rrect_d(fx0 + 6, fy0 + 6, fx1 - 6, fy1 - 6, 4), stroke="#8c3a22", w=1.0)
            maxw = (fx1 - fx0) - 34
            base = min(KT.fit_size(t, "rockwell_bold", maxw / m, 30.0) for t, m in TITLE_LINES)
            ys = [fy0 + 42, fy0 + 78, fy0 + 114, fy0 + 166]
            for (t, m), yy in zip(TITLE_LINES, ys):
                col = "#a8361f" if t == "PET ROCK" else INK
                dd, _ = KT.text_d(t, "rockwell_bold", base * m, (fx0 + fx1) / 2, yy)
                cv.fill(dd, col, rule="evenodd")
            # the rock itself, small, under the title
            gr = _rock_geo()
            kr = 120.0 / ROCK_W
            ry = fy1 + 70
            with cv.group(f"translate({(fx0 + fx1) / 2:.2f},{ry:.2f}) scale({kr:.4f})"):
                with cv.group(f"translate({-gr['c'][0] * gr['K']:.3f},{-gr['c'][1] * gr['K']:.3f}) scale({gr['K']:.6f})"):
                    F.draw(cv, _rock_f())
        return cv.sprite(f"pr_book_cover{int(title)}", (0.0, 0.0))
    fill = "#f3cfa6" if kind == "inside" else "#fde9cf"
    cv.fill(d, fill)
    if kind == "page":
        x0, y0, x1, y1 = O[:, 0].min(), O[:, 1].min(), O[:, 0].max(), O[:, 1].max()
        rng = np.random.default_rng(7)
        yy = y0 + 70
        KT.svg_path(cv, KT.rrect_d(x0 + 40, y0 + 40, x0 + 40 + 0.45 * (x1 - x0), y0 + 52, 3), fill="#8e7a6a")
        while yy < y1 - 40:
            L = (x1 - x0 - 80) * (rng.uniform(0.55, 1.0) if rng.random() < 0.8 else 0.4)
            KT.svg_path(cv, KT.rrect_d(x0 + 40, yy, x0 + 40 + L, yy + 5, 2.5), fill="#b4a596")
            yy += 15 if rng.random() < 0.85 else 30
    KT.svg_path(cv, d, stroke=INK, w=ink_w)
    return cv.sprite(f"pr_book_{kind}", (0.0, 0.0))


def booklet(x: float, y: float, z: float = 0.0, scale: float = 1.0, rot: float = 0.0, t: float = 0.0,
            open: float = 0.0, title: bool = True, pages: int = 6, detail: int = 1) -> list[Placed]:  # noqa: A002
    """The manual, THE CARE AND TRAINING OF YOUR PET ROCK (title=True: Rockwell Bold on a 1970s rule frame).
    Pivot: base centre of the closed booklet. Natural size 340 x 410 units (closed).
    open  0 = closed; 0..0.3 the cover turns over the spine; 0.3..1 `pages` pages riffle over one by one
          (each a turn about the spine, the turned ones piling on the left)."""
    X = Xf(x, y, z, scale, rot)
    ppu = _ppu(3.0, detail)
    g = _book_geo()
    K = g["K"]
    spx, spy = (g["spine"][0] - g["piv"][0]) * K, (g["spine"][1] - g["piv"][1]) * K
    o = clamp01(open)
    a = clamp01(o / 0.3)
    out = [put(book_sprite("pages", False, ppu), X, tag="prop:book")]
    cov = math.cos(math.pi * a)
    if o <= 0:
        return out + [put(book_sprite("cover", title, ppu), X, spx, spy, tag="prop:book")]
    page = book_sprite("page", False, ppu)
    out.append(put(page, X, spx, spy, tag="prop:book"))
    ps = [clamp01((o - 0.3 - j * 0.1) / 0.2) for j in range(pages)] if o > 0.3 else [0.0] * pages
    if cov < 0:
        out.append(put(book_sprite("inside", False, ppu), X, spx, spy, sx=cov, tag="prop:book"))
    for j, p in enumerate(ps):
        c = math.cos(math.pi * p)
        if c < 0:
            out.append(put(page, X, spx, spy, sx=c, sy=1.0 - 0.03 * math.sin(math.pi * p), tag="prop:book"))
    for j in reversed(range(pages)):
        p = ps[j]
        c = math.cos(math.pi * p)
        if 0 < p and c >= 0:
            out.append(put(page, X, spx, spy, sx=c, sy=1.0 - 0.03 * math.sin(math.pi * p), tag="prop:book"))
    if cov >= 0:
        out.append(put(book_sprite("cover", title, ppu), X, spx, spy, sx=cov, tag="prop:book"))
    return out


# ============================================================================================ A4. the dog

DOG_W = 760.0
DOG_STATES = 8
# hinge warps: (hinge px, tip px, region polygon px, amplitude deg, phase, cycles per run cycle)
DOG_WARPS = {
    "hind_far": ((330, 625), (120, 800), [(40, 640), (200, 600), (330, 585), (372, 650), (292, 722), (252, 890), (40, 890)], 11.0, 0.0, 1),
    "hind_near": ((452, 640), (360, 770), [(272, 690), (342, 640), (472, 618), (505, 690), (442, 822), (272, 822)], 11.0, 0.9, 1),
    "front_up": ((1330, 690), (1760, 790), [(1300, 622), (1520, 640), (1822, 690), (1832, 862), (1640, 852), (1380, 762)], 9.0, math.pi, 1),
    "front_low": ((1180, 745), (1560, 870), [(1080, 690), (1330, 740), (1500, 790), (1662, 822), (1662, 932), (1420, 932), (1220, 842), (1080, 802)], 9.0, math.pi + 0.9, 1),
    "tail": ((560, 340), (450, 60), [(300, 18), (690, 18), (690, 362), (520, 382), (300, 332)], 8.0, 0.4, 2),
    "ear_back": ((1265, 290), (1000, 200), [(948, 128), (1282, 118), (1302, 312), (1160, 342), (948, 302)], 12.0, 0.6, 2),
    "ear_top": ((1325, 240), (1250, 160), [(1198, 128), (1352, 128), (1362, 252), (1250, 262)], 10.0, 1.5, 2),
    "tongue": ((1440, 515), (1650, 560), [(1420, 462), (1722, 470), (1722, 632), (1420, 632)], 7.0, 2.2, 2),
}


def _leash_frame(P):
    A, B = np.asarray(PF.LEASH_A), np.asarray(PF.LEASH_B)
    u = (B - A) / np.linalg.norm(B - A)
    n = np.array([-u[1], u[0]])
    P = np.asarray(P, float)
    return (P - A) @ u, (P - A) @ n


@lru_cache(maxsize=1)
def _dog_data():
    f = PF.fitted("pets")
    dog = f.select({"dog"})
    L = float(np.linalg.norm(np.subtract(PF.LEASH_B, PF.LEASH_A)))

    def stray(r):  # leftover bits of the leash's own edge lines and red cloth
        P = sf.rec_points(r)
        s, d = _leash_frame(P)
        on = (np.abs(d) < 34) & (s < L)
        if not on.all():
            return False
        c = F._rgb(r.color)
        reddish = c[0] > 150 and c[1] < 90
        return bool(P[:, 0].mean() < 440 or reddish)
    dog = _sel(dog, lambda r: not stray(r))
    x0, y0, x1, y1 = _fills_bbox(dog)
    K = DOG_W / (x1 - x0)
    piv = ((x0 + x1) / 2, y1 - 6.0)
    return {"dog": dog, "K": K, "piv": piv, "box": _bbox(dog), "L": L}


@lru_cache(maxsize=1)
def _dog_weights():
    """Soft region masks (half resolution) of each warp."""
    H, W = 1024, 1024
    out = {}
    for name, (_, _, poly, *_r) in DOG_WARPS.items():
        m = PF._poly_mask([(x / 2, y / 2) for x, y in poly], H, W).astype(np.uint8)
        din = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        dout = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
        out[name] = np.clip(1.0 + (din - dout) / 12.0, 0, 1).astype(np.float32)
    return out


def _dog_warp_fn(state: int):
    ph = 2 * math.pi * state / DOG_STATES
    Wm = _dog_weights()

    def fn(P):
        P = np.asarray(P, float)
        out = P.copy()
        ix = np.clip((P[:, 0] / 2).astype(int), 0, 1023)
        iy = np.clip((P[:, 1] / 2).astype(int), 0, 1023)
        for name, (hinge, tip, _poly, amp, phase, cyc) in DOG_WARPS.items():
            c, tp = np.asarray(hinge, float), np.asarray(tip, float)
            ax = tp - c
            s = ((P - c) @ ax) / float(ax @ ax)
            wa = np.clip(s / 0.55, 0, 1)
            wa = wa * wa * (3 - 2 * wa)
            w = wa * Wm[name][iy, ix]
            th = np.radians(amp * math.sin(cyc * ph + phase)) * w
            d = P - c
            ct, st = np.cos(th), np.sin(th)
            rx = c[0] + ct * d[:, 0] - st * d[:, 1]
            ry = c[1] + st * d[:, 0] + ct * d[:, 1]
            out[:, 0] += rx - P[:, 0]
            out[:, 1] += ry - P[:, 1]
        return out
    return fn


@cached
def dog_sprite(state: int, ppu: float) -> Sprite:
    """The dog (no leash) in run-cycle state 0..7: legs scrabble, tail, ears and tongue flap (fitted parts
    warped about their hinges). Pivot: base centre."""
    D = _dog_data()
    K, piv = D["K"], D["piv"]
    dog = sf.xform(D["dog"], _dog_warp_fn(state))
    cv = _canvas([_bbox(dog)], piv, K, ppu)
    # completion of the strip the leash covered: the fur above it, moved down into the strip
    A, B = np.asarray(PF.LEASH_A), np.asarray(PF.LEASH_B)
    u = (B - A) / np.linalg.norm(B - A)
    n = np.array([-u[1], u[0]])
    strip = [A + u * 380 + n * 24, B - u * 6 + n * 22, B - u * 6 - n * 22, A + u * 380 - n * 24]
    strip = [_dog_warp_fn(state)(np.asarray(strip))[i] for i in range(4)]
    sil = "".join(F._rings_d(fl.rings) for fl in dog.fills)
    with cv.group(f"translate({-piv[0] * K:.3f},{-piv[1] * K:.3f}) scale({K:.6f})"):
        with cv.clipped(sil):
            with cv.clipped(F._rings_d([np.asarray(strip)])):
                cv.fill(F._rings_d([np.asarray(strip)]), DOG_FUR)
                F.draw(cv, sf.translate(dog, *(n * 46)))
    _draw(cv, dog, piv, K)
    return cv.sprite(f"pr_dog{state}", (0.0, 0.0))


@cached
def leash_sprite(kind: str, ppu: float) -> Sprite:
    """A straight piece of the fitted leash in its own frame (x along the strap): 'seg' (a 400 px run of
    strap, pivot at its right end) or 'end' (the stitched end at the clasp, pivot at the clasp ring)."""
    D = _dog_data()
    K, L = D["K"], D["L"]
    lf = PF.part("pets", "leash")
    loc = sf.xform(lf, lambda P: np.stack(_leash_frame(P), 1))
    s0, s1 = (380.0, 780.0) if kind == "seg" else (760.0, L + 30.0)
    cv = Canvas(((s0 - s1) * K, -34 * K, 0.0, 34 * K), scale=ppu, pad=2)
    with cv.clipped(f"M{(s0 - s1) * K:.2f},{-40 * K:.2f} H0 V{40 * K:.2f} H{(s0 - s1) * K:.2f} Z"):
        F.draw(cv, loc, dx=-s1 * K, dy=0.0, k=K)
    return cv.sprite(f"pr_leash_{kind}", (0.0, 0.0))


def dog(x: float, y: float, z: float = 0.0, scale: float = 1.0, rot: float = 0.0, t: float = 0.0,
        leash_to: tuple[float, float] | None = None, rate: float = 3.0, detail: int = 1) -> list[Placed]:
    """The scruffy dog straining on its taut red leash, running in place.
    Pivot: base centre (ground under its body). Natural size 760 x 410 units (facing right).
    t drives the straining run cycle (`rate` cycles per second, 8 warp states): legs scrabble, tail, ears and
    tongue flap, the body stretches and squashes and bobs. The leash is its own stroke of tiled fitted strap
    from the collar clasp to `leash_to` (a world point; default off-screen to the left, behind the dog)."""
    D = _dog_data()
    K, piv = D["K"], D["piv"]
    ppu = _ppu(2.5, detail)
    ph = t * rate
    st = int(math.floor(ph * DOG_STATES)) % DOG_STATES
    a = 2 * math.pi * ph
    sx = 1.0 + 0.035 * math.sin(2 * a)
    sy = 1.0 - 0.035 * math.sin(2 * a)
    bob = -6.0 * abs(math.sin(a))
    X = Xf(x, y, z, scale, rot)
    body = put(dog_sprite(st, ppu), X, 0.0, bob, sx=sx, sy=sy, tag="prop:dog")
    # the clasp ring, posed like the body
    bx, by = (PF.LEASH_B[0] - piv[0]) * K * sx, (PF.LEASH_B[1] - piv[1]) * K * sy + bob
    ax, ay = X.at(bx, by)
    if leash_to is None:
        leash_to = X.at(-1400.0, by - 260.0)
    vx, vy = leash_to[0] - ax, leash_to[1] - ay
    dist = math.hypot(vx, vy)
    ang = math.degrees(math.atan2(vy, vx)) + 180.0      # the strap sprites run along -x from their pivot
    ux, uy = vx / max(dist, 1e-6), vy / max(dist, 1e-6)
    out = [body]
    end = leash_sprite("end", ppu)
    out.append(Placed(end, ax, ay, z, rotation=ang, scale_x=scale, scale_y=scale, tag="prop:leash"))
    seg = leash_sprite("seg", ppu)
    seg_len = 400.0 * K * scale
    pos = (D["L"] + 30.0 - 760.0) * K * scale - 4.0
    while pos < dist + seg_len:
        out.append(Placed(seg, ax + ux * pos, ay + uy * pos, z, rotation=ang, scale_x=scale, scale_y=scale,
                          tag="prop:leash"))
        pos += seg_len - 3.0
    return out


# ============================================================================================ A5. the cat, its bowl

CAT_H = 600.0
CAT_TAIL = ((300.0, 1935.0), (400.0, 1935.0), [(278, 1858), (397, 1858), (397, 2008), (278, 2008)])
CAT_TAIL_STATES = 6
CAT_FLICK = [0.0, 0.55, 1.0, 0.65, 0.25, -0.15]
CAT_EYES = [(358, 1188, 505, 1246), (538, 1176, 655, 1242)]
CAT_HIDDEN = [(588, 1760), (724, 1752), (716, 1862), (694, 1946), (588, 1950)]


@lru_cache(maxsize=1)
def _cat_data():
    f = PF.fitted("pets")
    cat, bowl = f.select({"cat"}), f.select({"bowl"})
    moved = [r for r in sf.all_records(cat) if sf.rec_centroid(r)[0] > 740 and sf.rec_centroid(r)[1] > 1930]
    ids = {id(r) for r in moved}
    cat = _sel(cat, lambda r: id(r) not in ids)
    bowl = sf.merge(bowl, sf.from_records(bowl, moved))
    x0, y0, x1, y1 = _fills_bbox(cat)
    K = CAT_H / (y1 - y0)
    piv = ((x0 + 740) / 2, y1 - 4.0)
    bx0, by0, bx1, by1 = _fills_bbox(bowl)
    eyes = []
    for (ex0, ey0, ex1, ey1) in CAT_EYES:
        recs = []
        for fl in cat.fills:
            c = F._rgb(fl.color)
            P = np.vstack([np.asarray(q, float) for q in fl.rings])
            cx, cy = P.mean(0)
            if ex0 < cx < ex1 and ey0 < cy < ey1 and c[0] > 190 and c[2] < 130 and c[1] > 110:
                recs.append(fl)
        eyes.append(recs)
    return {"cat": cat, "bowl": bowl, "K": K, "piv": piv, "bowl_piv": ((bx0 + bx1) / 2, by1 - 3.0), "eyes": eyes}


def _cat_tail_fn(state: int):
    (hx, hy), (tx, ty), poly = CAT_TAIL
    m = PF._poly_mask(poly, 2048, 2048).astype(np.uint8)
    din = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    dout = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    Wm = np.clip(1.0 + (din - dout) / 10.0, 0, 1)
    th0 = math.radians(-18.0 * CAT_FLICK[state % CAT_TAIL_STATES])

    def fn(P):
        P = np.asarray(P, float)
        ix = np.clip(P[:, 0].astype(int), 0, 2047)
        iy = np.clip(P[:, 1].astype(int), 0, 2047)
        s = np.clip((P[:, 0] - hx) / (tx - hx), 0, 1)
        w = s * s * (3 - 2 * s) * Wm[iy, ix]
        th = th0 * w
        d = P - [hx, hy]
        return np.stack([hx + np.cos(th) * d[:, 0] - np.sin(th) * d[:, 1],
                         hy + np.sin(th) * d[:, 0] + np.cos(th) * d[:, 1]], 1)
    return fn


@cached
def cat_sprite(state: int, ppu: float) -> Sprite:
    """The cat (no bowl), tail-tip state 0..5. The flank the bowl hid is completed (fur fill + contour).
    Pivot: base centre."""
    C = _cat_data()
    K, piv = C["K"], C["piv"]
    cat = sf.xform(C["cat"], _cat_tail_fn(state)) if state else C["cat"]
    cv = _canvas([_bbox(cat), (588, 1750, 730, 1955)], piv, K, ppu)
    ink_w = 2 * PF.half_width("pets")
    with cv.group(f"translate({-piv[0] * K:.3f},{-piv[1] * K:.3f}) scale({K:.6f})"):
        hid = np.asarray(CAT_HIDDEN, float)
        cv.fill(F._rings_d([hid]), CAT_GREY)
        edge = np.array([(722, 1748), (726, 1800), (718, 1870), (700, 1944), (640, 1953), (596, 1952)], float)
        cv.fill(F.ink_profile(edge, [ink_w * 1.4] * len(edge)), INK)
        for a, b in (((690, 1800), (708, 1838)), ((672, 1872), (690, 1910)), ((650, 1830), (664, 1862))):
            P = np.array([a, b], float)
            cv.fill(F.ink_profile(P, [ink_w * 0.9, ink_w * 0.3]), INK)
    _draw(cv, cat, piv, K)
    return cv.sprite(f"pr_cat{state}", (0.0, 0.0))


CAT_LID_STATES = 6


@cached
def cat_lids_sprite(state: int, ppu: float) -> Sprite:
    """Lids lowered over both eyes by state/CAT_LID_STATES of the way (fur fill clipped to the fitted eye
    shapes, a new ink lid line along the lid's edge). Pivot: the cat's base centre."""
    C = _cat_data()
    K, piv = C["K"], C["piv"]
    n = state / (CAT_LID_STATES - 1) * 0.72
    cv = _canvas([(350, 1150, 665, 1255)], piv, K, ppu)
    ink_w = 2 * PF.half_width("pets")
    with cv.group(f"translate({-piv[0] * K:.3f},{-piv[1] * K:.3f}) scale({K:.6f})"):
        for recs in C["eyes"]:
            if not recs or n <= 0:
                continue
            d = "".join(F._rings_d(fl.rings) for fl in recs)
            m = np.zeros((2048, 2048), np.uint8)
            for fl in recs:
                for q in fl.rings:
                    cv2.fillPoly(m, [np.round(np.asarray(q)).astype(np.int32)], 1)
            ys, xs = np.nonzero(m)
            cols = range(xs.min(), xs.max() + 1)
            top = np.array([ys[xs == c].min() if (xs == c).any() else np.nan for c in cols], float)
            bot = np.array([ys[xs == c].max() if (xs == c).any() else np.nan for c in cols], float)
            ok = ~np.isnan(top)
            xc = np.array(list(cols), float)[ok]
            lid = top[ok] + n * (bot[ok] - top[ok])
            k = max(1, len(xc) // 24)
            xc, lid = xc[::k], lid[::k]
            poly = np.vstack([[[xc[0] - 6, lid[0] - 60]], np.stack([xc, lid], 1)[::1], [[xc[-1] + 6, lid[-1] - 60]]])
            with cv.clipped(d):
                cv.fill(F._rings_d([poly]), CAT_GREY)
            line = np.stack([xc, lid], 1)
            w = np.full(len(line), ink_w * 1.6)
            w[0] = w[-1] = ink_w * 0.6
            cv.fill(F.ink_profile(line, w), INK)
    return cv.sprite(f"pr_catlid{state}", (0.0, 0.0))


@cached
def bowl_sprite(ppu: float) -> Sprite:
    C = _cat_data()
    K, piv = C["K"], C["bowl_piv"]
    cv = _canvas([_bbox(C["bowl"])], piv, K, ppu)
    _draw(cv, C["bowl"], piv, K)
    return cv.sprite("pr_bowl", (0.0, 0.0))


def bowl_offset() -> tuple[float, float]:
    """Where the bowl sits relative to the cat's pivot in the drawing (units at scale 1)."""
    C = _cat_data()
    K = C["K"]
    return ((C["bowl_piv"][0] - C["piv"][0]) * K, (C["bowl_piv"][1] - C["piv"][1]) * K)


def cat(x: float, y: float, z: float = 0.0, scale: float = 1.0, rot: float = 0.0, t: float = 0.0,
        narrow: float | None = None, flick: bool = True, with_bowl: bool = False, detail: int = 1) -> list[Placed]:
    """The fat grey cat, glaring. Pivot: base centre (ground under it). Natural size 450 x 600 units.
    t     drives the tail tip's flicks (bursts every ~1.6 s) and, when narrow is None, a slow narrowing of
          the eyes (glare, narrow, hold, ease back).
    narrow 0..1 lids lowered over the eyes (fur and a new ink lid line over the fitted eyes).
    with_bowl also places the empty bowl where it was drawn (else use bowl())."""
    C = _cat_data()
    ppu = _ppu(3.0, detail)
    X = Xf(x, y, z, scale, rot)
    st = 0
    if flick:
        c = (t % 1.6) / 1.6
        k = int(c * 1.6 * 24 / 2)       # on twos
        st = k + 1 if k < CAT_TAIL_STATES - 1 else 0
    if narrow is None:
        c = (t % 4.0) / 4.0
        narrow = 0.0 if c < 0.2 else (min(1.0, (c - 0.2) / 0.15) if c < 0.75 else max(0.0, 1 - (c - 0.75) / 0.15))
    out = [put(cat_sprite(st, ppu), X, tag="prop:cat")]
    ls = int(round(clamp01(narrow) * (CAT_LID_STATES - 1)))
    if ls:
        out.append(put(cat_lids_sprite(ls, ppu), X, tag="prop:cat"))
    if with_bowl:
        bx, by = bowl_offset()
        out += bowl(*X.at(bx, by), z=z, scale=scale, rot=rot, detail=detail)
    return out


def bowl(x: float, y: float, z: float = 0.0, scale: float = 1.0, rot: float = 0.0, t: float = 0.0,
         detail: int = 1) -> list[Placed]:
    """The cat's empty blue bowl. Pivot: base centre. Natural size 260 x 140 units (at the cat's scale)."""
    return [put(bowl_sprite(_ppu(3.0, detail)), Xf(x, y, z, scale, rot), tag="prop:bowl")]


# ============================================================================================ A6. the slipper

SLIP_W = 520.0
DRIP_FROM = (1146.0, 1797.0)
DRIP_TO = (1146.0, 1846.0)


@lru_cache(maxsize=1)
def _slip_data():
    s = PF.part("pets", "slipper")
    x0, y0, x1, y1 = _fills_bbox(s)
    K = SLIP_W / (x1 - x0)
    return {"f": s, "K": K, "piv": ((x0 + x1) / 2, 1872.0)}


@cached
def slipper_sprite(ppu: float) -> Sprite:
    S = _slip_data()
    cv = _canvas([_bbox(S["f"])], S["piv"], S["K"], ppu)
    _draw(cv, S["f"], S["piv"], S["K"])
    return cv.sprite("pr_slipper", (0.0, 0.0))


@cached
def drop_sprite(kind: str, ppu: float) -> Sprite:
    """'drop' (a falling water drop, pivot at its centre) or 'ring' (a ripple ellipse, pivot centre)."""
    from toon.films.pet_rock import props_kit as KT
    ink_w = 2 * PF.half_width("pets") * _slip_data()["K"]
    if kind == "drop":
        cv = Canvas((-12, -18, 12, 12), scale=ppu, pad=3)
        d = "M0,-16 C4,-8 9,-2 9,3 A9,9 0 0 1 -9,3 C-9,-2 -4,-8 0,-16 Z"
        KT.outlined(cv, d, WATER, INK, ink_w)
        KT.svg_path(cv, KT.ellipse_d(-3, 2, 2.2, 3.2), fill="#e8f2f8")
        return cv.sprite("pr_drop", (0.0, 0.0))
    cv = Canvas((-40, -12, 40, 12), scale=ppu, pad=3)
    KT.svg_path(cv, KT.ellipse_d(0, 0, 34, 8), stroke="#e8f2f8", w=2.6)
    KT.svg_path(cv, KT.ellipse_d(0, 0, 34, 8), stroke=INK, w=1.0, opacity=0.6)
    return cv.sprite("pr_ripple", (0.0, 0.0))


def slipper(x: float, y: float, z: float = 0.0, scale: float = 1.0, rot: float = 0.0, t: float = 0.0,
            drip: bool = True, period: float = 1.5, detail: int = 1) -> list[Placed]:
    """The chewed tartan slipper in its puddle, stuffing spilling. Pivot: base centre (the puddle's surface
    under the sole). Natural size 520 x 270 units. One drip (t-driven, every `period` s): a drop swells at
    the toe, falls, and rings the puddle."""
    S = _slip_data()
    K, piv = S["K"], S["piv"]
    ppu = _ppu(3.0, detail)
    X = Xf(x, y, z, scale, rot)
    out = [put(slipper_sprite(ppu), X, tag="prop:slipper")]
    if drip:
        c = (t % period) / period
        x0, y0 = (DRIP_FROM[0] - piv[0]) * K, (DRIP_FROM[1] - piv[1]) * K
        x1, y1 = (DRIP_TO[0] - piv[0]) * K, (DRIP_TO[1] - piv[1]) * K
        if c < 0.55:      # swelling under the toe
            s = 0.25 + 0.75 * (c / 0.55) ** 1.5
            out.append(put(drop_sprite("drop", 6.0), X, x0, y0 + 8 * s, sx=s * 0.9, sy=s, tag="prop:drip"))
        elif c < 0.68:    # falling
            u = (c - 0.55) / 0.13
            out.append(put(drop_sprite("drop", 6.0), X, x0, y0 + 8 + (y1 - y0) * u * u, sx=0.85, sy=1.15,
                           tag="prop:drip"))
        else:             # the ripple
            u = (c - 0.68) / 0.32
            out.append(put(drop_sprite("ring", 6.0), X, x1, y1, sx=0.3 + 0.9 * u, sy=0.3 + 0.9 * u,
                           opacity=1 - u, tag="prop:drip"))
    return out


NATURAL = {
    "rock": "420 x 279, pivot base centre", "box_closed": "~830 x 760, pivot base centre",
    "box_open": "~1030 x 940, pivot base centre", "booklet": "340 x 410, pivot base centre",
    "dog": "760 x 410, pivot base centre", "cat": "450 x 600, pivot base centre",
    "bowl": "260 x 140, pivot base centre", "slipper": "520 x 270, pivot base centre",
}

from toon.films.pet_rock.props_gfx import *  # noqa: E402,F401,F403  (section B)
from toon.films.pet_rock.props_gfx import prewarm_gfx  # noqa: E402


def prewarm(detail: int = 1) -> None:
    """Build every sprite once (disk cache under films/pet-rock/fit/props/cache, written atomically), so the
    renderer's forked workers only memory-map them."""
    ppu = _ppu(2.0, detail)
    rock_sprite(5.0)
    _shadow_sprite()
    box_closed_sprite(ppu)
    for n in ("back", "front", "straw_back", "straw_front"):
        box_open_layer(n, ppu)
    for s in range(FLAP_STATES + 1):
        flap_sprite("l", s, ppu)
        flap_sprite("r", s, ppu)
    for i in range(len(SPRINGS)):
        spring_sprite(i, ppu)
    bp = _ppu(3.0, detail)
    for k in ("pages", "inside", "page"):
        book_sprite(k, False, bp)
    book_sprite("cover", True, bp)
    book_sprite("cover", False, bp)
    for s in range(DOG_STATES):
        dog_sprite(s, _ppu(2.5, detail))
    leash_sprite("seg", _ppu(2.5, detail))
    leash_sprite("end", _ppu(2.5, detail))
    cp = _ppu(3.0, detail)
    for s in range(CAT_TAIL_STATES):
        cat_sprite(s, cp)
    for s in range(1, CAT_LID_STATES):
        cat_lids_sprite(s, cp)
    bowl_sprite(cp)
    slipper_sprite(cp)
    drop_sprite("drop", 6.0)
    drop_sprite("ring", 6.0)
    prewarm_gfx()
