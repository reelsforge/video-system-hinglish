"""The ink function and the shape primitives every drawing is built from.

Everything here works in design units (world units; 1 unit = 1 output pixel at zoom 1).
Nothing uses SVG stroke: a line is a filled, variable-width polygon.

    stroke(points, w)          -> SVG path data of one hand-inked line
    blob(points)               -> hand-cut closed outline (point array) for a flat fill
    path_d(points)             -> SVG path data for a polygon
    seeded(*names)             -> numpy Generator reseeded from a stable name (per body part)

A part that is reseeded with the same name redraws identically on every frame, so only what a
pose or expression changes ever moves.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

INK = "#170b08"
INK_FINE = "#4d140a"
FINE_WIDTH = 0.95  # strokes at or below this width (units) go dark red and see-through
FINE_OPACITY = 0.82


# ---------------------------------------------------------------- randomness

def seeded(*names: object) -> np.random.Generator:
    """A generator whose stream depends only on the given names (stable across runs)."""
    key = "/".join(str(n) for n in names).encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha1(key).digest()[:8], "little"))


class Noise1D:
    """Smooth band-limited 1D noise in [-1, 1] (sum of random sines)."""

    def __init__(self, rng: np.random.Generator, octaves: int = 3):
        self.f = rng.uniform(0.7, 1.3, octaves) * (2.1 ** np.arange(octaves))
        self.p = rng.uniform(0, 2 * math.pi, octaves)
        self.a = 0.55 ** np.arange(octaves)
        self.a = self.a / self.a.sum()

    def __call__(self, x):
        x = np.asarray(x, float)[..., None]
        return (np.sin(2 * math.pi * self.f * x + self.p) * self.a).sum(-1)


# ---------------------------------------------------------------- curves

def _arr(pts) -> np.ndarray:
    a = np.asarray(pts, float)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError("expected an (N, 2) point list")
    return a


def catmull_rom(pts, closed: bool = False, spacing: float = 1.0) -> np.ndarray:
    """Centripetal Catmull-Rom through pts, sampled about every `spacing` units."""
    P = _arr(pts)
    if len(P) < 2:
        return P.copy()
    if closed:
        P = np.vstack([P[-1], P, P[0], P[1]])
    else:
        P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(len(P) - 3):
        p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
        seg = float(np.linalg.norm(p2 - p1))
        n = max(2, int(math.ceil(seg / max(spacing, 1e-3))))

        def nxt(t, a, b):
            return t + max(float(np.linalg.norm(b - a)), 1e-4) ** 0.5

        t0 = 0.0
        t1 = nxt(t0, p0, p1)
        t2 = nxt(t1, p1, p2)
        t3 = nxt(t2, p2, p3)
        t = np.linspace(t1, t2, n, endpoint=False)[:, None]
        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    C = np.vstack(out)
    if not closed:
        C = np.vstack([C, P[-2]])
    return C


def arclen(C: np.ndarray) -> np.ndarray:
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]


def normals(C: np.ndarray, closed: bool = False) -> np.ndarray:
    if closed:
        T = np.roll(C, -1, 0) - np.roll(C, 1, 0)
    else:
        T = np.gradient(C, axis=0)
    T = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    return np.stack([-T[:, 1], T[:, 0]], 1)


def resample(C: np.ndarray, spacing: float) -> np.ndarray:
    d = arclen(C)
    if d[-1] < 1e-6:
        return C[:1].copy()
    n = max(2, int(d[-1] / spacing) + 1)
    s = np.linspace(0, d[-1], n)
    return np.stack([np.interp(s, d, C[:, 0]), np.interp(s, d, C[:, 1])], 1)


def sub_curve(C: np.ndarray, a: float, b: float) -> np.ndarray:
    """The part of a sampled curve between arc-length fractions a and b."""
    d = arclen(C)
    L = d[-1]
    s = np.linspace(a * L, b * L, max(2, int((b - a) * len(C)) + 2))
    return np.stack([np.interp(s, d, C[:, 0]), np.interp(s, d, C[:, 1])], 1)


# ---------------------------------------------------------------- svg path text

def _fmt(v: float) -> str:
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return s if s not in ("-0", "") else "0"


def path_d(poly, closed: bool = True) -> str:
    P = _arr(poly)
    if len(P) == 0:
        return ""
    parts = ["M" + _fmt(P[0, 0]) + "," + _fmt(P[0, 1])]
    parts += ["L" + _fmt(x) + "," + _fmt(y) for x, y in P[1:]]
    if closed:
        parts.append("Z")
    return "".join(parts)


# ---------------------------------------------------------------- the ink function

def stroke(
    pts,
    w: float = 1.6,
    rng: np.random.Generator | None = None,
    taper: tuple[float, float] = (0.3, 0.3),
    swell: float = 0.22,
    wobble: float = 0.35,
    tip: float = 0.32,
    closed: bool = False,
    spacing: float | None = None,
    smooth: bool = True,
    max_taper: float = 4.5,
) -> str:
    """One hand-inked line through `pts` as SVG path data (a filled polygon).

    w        nominal width in units at full pressure
    taper    fraction of the length over which the start / end narrows to a point
             (capped at `max_taper` * w so long contours keep their body)
    swell    how much pressure swells and thins the line along its length (0 = even)
    wobble   sideways hand tremor in units
    tip      width left at the very tips, as a fraction of w (0 = needle point)
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    P = _arr(pts)
    if len(P) < 2:
        return ""
    sp = spacing if spacing is not None else max(0.25, min(1.2, w * 0.45))
    C = catmull_rom(P, closed, sp) if smooth else resample(P, sp)
    if closed:
        C = C[:-1] if np.allclose(C[0], C[-1]) else C
    d = arclen(C)
    L = d[-1]
    if L < 1e-3:
        return ""
    N = normals(C, closed)
    # hand tremor: slow sideways drift of the centre line
    wob = Noise1D(rng, 3)
    C = C + N * (wobble * wob(d / 38.0))[:, None]
    N = normals(C, closed)
    # pressure: a swell through the middle plus slow random pressure change
    s = d / L
    pr = Noise1D(rng, 2)
    belly = rng.uniform(0.35, 0.65)
    bump = np.exp(-((s - belly) ** 2) / 0.09)
    prof = 1.0 + swell * (0.7 * bump - 0.3 + 0.5 * pr(d / 18.0))
    prof = np.maximum(prof, 0.25)
    if not closed:
        ta = max(1e-3, min(taper[0] * L, max_taper * w))
        tb = max(1e-3, min(taper[1] * L, max_taper * w))
        # rounded, slightly blunt tapers (a dip pen lifting off), not needle points
        fa = np.sin(0.5 * np.pi * np.clip(d / ta, 0, 1)) ** 0.8
        fb = np.sin(0.5 * np.pi * np.clip((L - d) / tb, 0, 1)) ** 0.8
        prof = prof * (tip + (1 - tip) * fa) * (tip + (1 - tip) * fb)
    hw = 0.5 * w * prof
    left = C + N * hw[:, None]
    right = C - N * hw[:, None]
    if closed:
        return path_d(left) + path_d(right[::-1])

    def cap(i, sgn):
        # half-round cap at an end, so a blunt tip reads as a pen mark, not a cut
        t = (C[min(i + 1, len(C) - 1)] - C[max(i - 1, 0)])
        t = t / max(np.linalg.norm(t), 1e-9) * sgn
        n = np.array([-t[1], t[0]])
        r = hw[i]
        a = np.linspace(0, np.pi, 7)[1:-1]
        return C[i] + np.outer(np.cos(a), n) * r + np.outer(np.sin(a), t) * r
    end = cap(len(C) - 1, 1.0)
    start = cap(0, -1.0)
    return path_d(np.vstack([left, end, right[::-1], start]))


# ---------------------------------------------------------------- hand-cut shapes

def blob(pts, rng: np.random.Generator | None = None, jitter: float = 0.8, spacing: float = 1.5,
         wavelength: float = 30.0) -> np.ndarray:
    """A closed, smoothed outline through pts with a hand-cut jittered edge."""
    rng = rng if rng is not None else np.random.default_rng(0)
    C = catmull_rom(_arr(pts), True, spacing)[:-1]
    if jitter > 0:
        d = arclen(C)
        N = normals(C, True)
        nz = Noise1D(rng, 3)
        C = C + N * (jitter * nz(d / wavelength))[:, None]
    return C


def offset_closed(C: np.ndarray, amount: float) -> np.ndarray:
    """Push a closed outline out (positive) or in along its normals (sign depends on winding)."""
    N = normals(C, True)
    sign = 1.0 if polygon_area(C) > 0 else -1.0
    return C - N * amount * sign


def polygon_area(C: np.ndarray) -> float:
    x, y = C[:, 0], C[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def inside(poly: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Even-odd point-in-polygon for many points."""
    poly = _arr(poly)
    pts = np.atleast_2d(pts)
    x, y = pts[:, 0][:, None], pts[:, 1][:, None]
    x1, y1 = poly[:, 0][None], poly[:, 1][None]
    x2, y2 = np.roll(poly[:, 0], -1)[None], np.roll(poly[:, 1], -1)[None]
    cond = (y1 > y) != (y2 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xin = (x2 - x1) * (y - y1) / (y2 - y1) + x1
    return (cond & (x < xin)).sum(1) % 2 == 1


def scatter(poly, n: int, rng: np.random.Generator, min_dist: float = 0.0,
            weight=None, tries: int = 30) -> np.ndarray:
    """Up to n points inside poly, kept at least min_dist apart (cheap dart throwing).

    weight: optional f(points)->[0,1] acceptance probability, for density gradients."""
    poly = _arr(poly)
    lo, hi = poly.min(0), poly.max(0)
    got: list[np.ndarray] = []
    for _ in range(tries):
        if len(got) >= n:
            break
        cand = rng.uniform(lo, hi, size=(n * 3, 2))
        cand = cand[inside(poly, cand)]
        if weight is not None and len(cand):
            cand = cand[rng.uniform(size=len(cand)) < weight(cand)]
        for c in cand:
            if len(got) >= n:
                break
            if min_dist > 0 and got:
                g = np.asarray(got)
                if np.min(np.sum((g - c) ** 2, 1)) < min_dist ** 2:
                    continue
            got.append(c)
    return np.asarray(got).reshape(-1, 2)


def warp(pts, fn) -> np.ndarray:
    """Apply a point warp fn((N,2))->(N,2) to a point list."""
    return fn(_arr(pts))


def jaw_drop(mouth_y: float, drop: float, band: float = 40.0, pinch: float = 0.0,
             cx: float = 0.0):
    """Warp that drags everything below the mouth line down by `drop`, fading in over `band`.

    pinch narrows the dragged part toward cx (a dropped jaw gets longer and thinner)."""
    def fn(P: np.ndarray) -> np.ndarray:
        P = P.copy()
        t = np.clip((P[:, 1] - (mouth_y - band * 0.5)) / band, 0, 1)
        t = t * t * (3 - 2 * t)
        P[:, 1] += drop * t
        if pinch:
            P[:, 0] = cx + (P[:, 0] - cx) * (1 - pinch * t)
        return P
    return fn


def rotate(pts, deg: float, about=(0.0, 0.0)) -> np.ndarray:
    P = _arr(pts) - about
    a = math.radians(deg)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return P @ R.T + about


def lerp(a, b, t):
    return np.asarray(a, float) * (1 - t) + np.asarray(b, float) * t


def arc(cx, cy, rx, ry, a0, a1, n=12, rot=0.0) -> np.ndarray:
    """Points on an ellipse arc, angles in degrees (0 = +x, 90 = +y/down)."""
    t = np.radians(np.linspace(a0, a1, n))
    P = np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], 1)
    return rotate(P, rot, (cx, cy)) if rot else P
