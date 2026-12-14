"""The drawing kit: a Pen that inks onto a Canvas, plus the texture and feature makers.

All sizes are design units. Every maker draws through Pen.line, so every mark is the same ink.

Pen
    pen.reseed(*names)                  restart the random stream for one body part / feature
    pen.line(pts, w, **stroke_kw)       one ink stroke
    pen.broken(pts, w, pieces, gap)     one line drawn as a few separate strokes with small gaps
    pen.shape(pts, fill, w, ...)        hand-cut flat shape with a broken ink outline; returns its outline
    pen.flat(poly, color)               fill only (no outline)
    pen.split(base, region, color)      a second tone clipped inside a base shape (hard-edged shade / light)
    pen.outline(C, w)                   broken ink outline around a closed curve

Texture (short marks only, never long hatching)
    ticks, dots, dash_row, stubble, strands, barbed, fur_edge, wood_grain, plank_seam,
    rope_turns, cracks, weave, pores
Features
    finger, knuckle_ticks, nail, teeth_row, eye, crow_feet, bags
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np

from toon.draw.ink import (INK, arclen, blob, catmull_rom, inside, lerp, normals, path_d, resample,
                           scatter, seeded, stroke, sub_curve)
from toon.draw.svg import Canvas


class Guard:
    """Occupancy grid of strokes already drawn. A guarded stroke is trimmed wherever it would cross or
    touch an earlier one, so wrinkle networks stay evenly spaced and never cross."""

    def __init__(self, cell: float = 2.5, clearance: float = 1.2):
        self.cell = cell
        self.clear = clearance
        self.occ: set[tuple[int, int]] = set()

    def _keys(self, P):
        return [tuple(k) for k in np.floor(P / self.cell).astype(int)]

    def free_runs(self, C: np.ndarray, min_len: float) -> list[np.ndarray]:
        R = resample(C, self.cell * 0.5)
        free = np.array([k not in self.occ for k in self._keys(R)])
        runs, cur = [], []
        for p, f in zip(R, free):
            if f:
                cur.append(p)
            else:
                if len(cur) > 1:
                    runs.append(np.asarray(cur))
                cur = []
        if len(cur) > 1:
            runs.append(np.asarray(cur))
        return [r for r in runs if arclen(r)[-1] >= min_len]

    def mark(self, C: np.ndarray, w: float) -> None:
        R = resample(C, self.cell * 0.5)
        r = int(math.ceil((w / 2 + self.clear) / self.cell))
        for kx, ky in self._keys(R):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    self.occ.add((kx + dx, ky + dy))


class Pen:
    def __init__(self, cv: Canvas, *seed: object, k: float = 1.0):
        self.cv = cv
        self.k = k  # global width multiplier
        self.seed_base = seed
        self.rng = seeded(*seed)
        self.guard: Guard | None = None  # set a Guard to make guarded strokes avoid earlier ones

    def reseed(self, *names: object) -> "Pen":
        self.rng = seeded(*self.seed_base, *names)
        return self

    # ---------------------------------------------------------- strokes
    def line(self, pts, w: float = 1.4, color: str | None = None, opacity: float | None = None,
             guard: bool = False, min_len: float = 6.0, **kw) -> None:
        """One ink stroke. With a Guard on the pen every stroke is recorded; a `guard=True` stroke is
        first trimmed to the parts that do not cross or touch earlier strokes (pieces under min_len go)."""
        P = np.asarray(pts, float)
        if len(P) < 2:
            return
        ww = w * self.k
        if self.guard is not None and guard:
            C = catmull_rom(P, False, 1.0) if kw.get("smooth", True) else P
            kw2 = dict(kw)
            kw2["smooth"] = False
            runs = self.guard.free_runs(C, min_len)
            for r in runs:
                self.cv.ink(stroke(r, ww, self.rng, **kw2), ww, color, opacity)
            for r in runs:
                self.guard.mark(r, ww)
            return
        d = stroke(P, ww, self.rng, **kw)
        self.cv.ink(d, ww, color, opacity)
        if self.guard is not None:
            self.guard.mark(catmull_rom(P, False, 2.0) if kw.get("smooth", True) else P, ww)

    def broken(self, pts, w: float = 1.3, pieces: int = 3, gap: float = 0.06, overlap: bool = False,
               **kw) -> None:
        """A long line drawn as `pieces` separate tapered strokes with small gaps between them."""
        C = catmull_rom(np.asarray(pts, float), False, 1.0)
        if pieces <= 1:
            self.line(C, w, smooth=False, **kw)
            return
        cuts = np.sort(self.rng.uniform(0.15, 0.85, pieces - 1))
        cuts = np.r_[0.0, cuts, 1.0]
        for a, b in zip(cuts[:-1], cuts[1:]):
            g = gap * self.rng.uniform(0.4, 1.2)
            a2 = a + (g * 0.5 if a > 0 else 0) - (0.02 if overlap and a > 0 else 0)
            b2 = b - (g * 0.5 if b < 1 else 0) + (0.02 if overlap and b < 1 else 0)
            if b2 - a2 < 0.03:
                continue
            seg = sub_curve(C, max(0, a2), min(1, b2))
            self.line(seg, w * self.rng.uniform(0.85, 1.12), smooth=False, **kw)

    # ---------------------------------------------------------- shapes
    def flat(self, poly, color: str, opacity: float = 1.0) -> None:
        self.cv.fill(path_d(poly), color, opacity)

    def shape(self, pts, fill: str | None, w: float = 1.6, jitter: float = 0.6, wavelength: float = 30.0,
              outline: bool = True, pieces: int | None = None, gap_p: float = 0.12,
              spacing: float = 1.2) -> np.ndarray:
        C = blob(pts, self.rng, jitter, spacing, wavelength)
        if fill:
            self.flat(C, fill)
        if outline:
            self.outline(C, w, pieces=pieces, gap_p=gap_p)
        return C

    def outline(self, C, w: float = 1.6, pieces: int | None = None, gap_p: float = 0.12,
                closed: bool = True, **kw) -> None:
        """Ink around a curve as several overlapping strokes so it never reads as a sticker edge."""
        C = np.asarray(C, float)
        if closed:
            C = np.vstack([C, C[:1]])
        L = arclen(C)[-1]
        if pieces is None:
            pieces = int(np.clip(L / 70.0, 1, 9))
        start = self.rng.uniform(0, 1) if closed else 0.0
        cuts = np.sort(self.rng.uniform(0, 1, pieces - 1)) if pieces > 1 else np.array([])
        cuts = np.r_[0.0, cuts, 1.0]
        if closed:
            # rotate the closed curve so a stroke does not always start at point 0
            i = int(start * (len(C) - 1))
            C = np.vstack([C[i:-1], C[:i + 1]])
        for a, b in zip(cuts[:-1], cuts[1:]):
            gap = self.rng.uniform() < gap_p
            ov = 0.0 if gap else 6.0 / max(L, 1)
            a2 = max(0.0, a - ov) + (4.0 / max(L, 1) if gap else 0)
            b2 = min(1.0, b + ov)
            if b2 - a2 <= 0.004:
                continue
            seg = sub_curve(C, a2, b2)
            kw2 = dict(taper=(0.12, 0.12), max_taper=3.0, swell=0.25)
            kw2.update(kw)
            self.line(seg, w * self.rng.uniform(0.85, 1.15), smooth=False, **kw2)

    def split(self, base: np.ndarray, region, color: str, jitter: float = 0.0, opacity: float = 1.0) -> None:
        """Fill `region` (a polygon) with `color`, clipped to `base`: a hard-edged tone split."""
        R = np.asarray(region, float)
        if jitter:
            R = blob(R, self.rng, jitter, 1.5)
        with self.cv.clipped(path_d(base)):
            self.cv.fill(path_d(R), color, opacity)


# ====================================================================== texture

AngleFn = float | Callable[[np.ndarray], float]


def _ang(a: AngleFn, p: np.ndarray) -> float:
    return float(a(p)) if callable(a) else float(a)


def tick_at(pen: Pen, p, ang_deg: float, length: float, w: float, curve: float = 0.08, **kw) -> None:
    """One short mark centred at p, pointing along ang_deg, slightly bowed."""
    a = math.radians(ang_deg)
    t = np.array([math.cos(a), math.sin(a)])
    n = np.array([-t[1], t[0]])
    bow = curve * length * pen.rng.uniform(-1, 1)
    p = np.asarray(p, float)
    pts = [p - t * length / 2, p + n * bow, p + t * length / 2]
    kw.setdefault("taper", (0.35, 0.5))
    kw.setdefault("wobble", 0.1)
    pen.line(pts, w, **kw)


def ticks(pen: Pen, poly, n: int, length=(3.0, 7.0), angle: AngleFn = 0.0, w: float = 0.9,
          spread: float = 15.0, min_dist: float = 0.0, curve: float = 0.08, weight=None, **kw) -> np.ndarray:
    """Scatter n short tapered ticks inside poly. Returns their centres."""
    P = scatter(poly, n, pen.rng, min_dist or (length[0] * 0.8), weight)
    for p in P:
        ln = pen.rng.uniform(*length)
        a = _ang(angle, p) + pen.rng.uniform(-spread, spread)
        tick_at(pen, p, a, ln, w * pen.rng.uniform(0.8, 1.15), curve, **kw)
    return P


def dots(pen: Pen, poly, n: int, r=(0.35, 0.8), color: str | None = None, min_dist: float = 2.0,
         weight=None, opacity: float | None = None) -> np.ndarray:
    """Pores, freckles, salt specks: small irregular dots."""
    P = scatter(poly, n, pen.rng, min_dist, weight)
    for p in P:
        rr = pen.rng.uniform(*r)
        k = pen.rng.integers(5, 8)
        th = np.linspace(0, 2 * math.pi, k, endpoint=False) + pen.rng.uniform(0, 1)
        rad = rr * pen.rng.uniform(0.7, 1.25, k)
        pts = np.stack([p[0] + rad * np.cos(th) * 1.25, p[1] + rad * np.sin(th) * 0.85], 1)
        c = color or "#4d140a"
        pen.cv.fill(path_d(catmull_rom(pts, True, 0.3)), c, opacity if opacity is not None else 0.85)
    return P


def dash_row(pen: Pen, path, n: int, length=(3.0, 6.0), angle_off: float = 35.0, w: float = 0.9,
             jitter: float = 1.0, spread: float = 10.0, curve: float = 0.25, along: float = 0.5,
             **kw) -> None:
    """A row of short dashes along a path (brow hairs, fur, knit, stubble rows).

    angle_off: angle of each dash relative to the path tangent. along: where on the dash the path
    point sits (0 = dash starts on the path, 0.5 = centred)."""
    C = catmull_rom(np.asarray(path, float), False, 0.5)
    C = resample(C, max(arclen(C)[-1] / max(n, 1), 0.3))
    N = normals(C)
    T = np.stack([N[:, 1], -N[:, 0]], 1)
    for i in range(len(C)):
        ang = math.degrees(math.atan2(T[i, 1], T[i, 0])) + angle_off + pen.rng.uniform(-spread, spread)
        ln = pen.rng.uniform(*length)
        a = math.radians(ang)
        t = np.array([math.cos(a), math.sin(a)])
        c = C[i] + N[i] * pen.rng.uniform(-jitter, jitter) + t * ln * (0.5 - along)
        tick_at(pen, c, ang, ln, w * pen.rng.uniform(0.8, 1.2), curve, **kw)


def stubble(pen: Pen, poly, n: int, angle: AngleFn = 100.0, w: float = 0.55, length=(1.0, 2.4),
            weight=None) -> None:
    """Bristles: tiny ticks and dots, mostly pointing down the face."""
    P = scatter(poly, n, pen.rng, 2.2, weight)
    for p in P:
        if pen.rng.uniform() < 0.35:
            dots(pen, np.array([p - 0.6, p + [0.6, -0.6], p + 0.6, p + [-0.6, 0.6]]), 1, r=(0.3, 0.5), min_dist=0)
        else:
            tick_at(pen, p, _ang(angle, p) + pen.rng.uniform(-20, 20), pen.rng.uniform(*length), w, 0.1,
                    taper=(0.5, 0.5))


def strands(pen: Pen, poly, n: int, flow: AngleFn, length=(6.0, 14.0), w: float = 0.9, curl: float = 0.25,
            min_dist: float = 3.0, weight=None, **kw) -> np.ndarray:
    """Hair / beard strand ticks: short curved strokes that follow a flow field."""
    P = scatter(poly, n, pen.rng, min_dist, weight)
    for p in P:
        a0 = math.radians(_ang(flow, p) + pen.rng.uniform(-12, 12))
        ln = pen.rng.uniform(*length)
        k = curl * pen.rng.uniform(-1, 1)
        pts = [p]
        a = a0
        for _ in range(3):
            a += k
            pts.append(pts[-1] + np.array([math.cos(a), math.sin(a)]) * ln / 3)
        kw2 = dict(taper=(0.25, 0.6), wobble=0.15)
        kw2.update(kw)
        pen.line(pts, w * pen.rng.uniform(0.75, 1.2), **kw2)
    return P


def barbed(C, rng: np.random.Generator, spike=(3.0, 8.0), spacing=(4.0, 9.0), lean: float = 0.0,
           start: float = 0.0, end: float = 1.0, outward: float = 1.0, clump: float = 0.5) -> np.ndarray:
    """Turn part of a closed outline into a barbed, strand-tipped edge (beards, hair, fur).

    Returns a new closed outline. lean tilts each barb along the tangent (+ = forward)."""
    C = np.asarray(C, float)
    closed = np.vstack([C, C[:1]])
    d = arclen(closed)
    L = d[-1]
    N = normals(C, True)
    if (N * (C - C.mean(0))).sum() < 0:
        N = -N
    out = []
    s = 0.0
    j = 0
    while s < L:
        idx = min(int(np.searchsorted(d, s)), len(C) - 1)
        p = C[idx]
        f = s / L
        if start <= f <= end:
            step = rng.uniform(*spacing)
            sp = rng.uniform(*spike) * outward * (1.0 + clump * math.sin(j * 1.7 + rng.uniform(0, 1)))
            n = N[idx]
            t = np.array([n[1], -n[0]])
            base_a = p
            tip = p + n * sp + t * (lean * sp + rng.uniform(-1, 1) * sp * 0.25)
            out.extend([base_a, tip])
            s += step
            j += 1
        else:
            out.append(p)
            s += 1.5
    return np.asarray(out)


def lobed(C, rng: np.random.Generator, size=(14.0, 34.0), width=(14.0, 30.0), lean: float = 0.6,
          start: float = 0.0, end: float = 1.0, flow: AngleFn | None = None, hook: float = 0.25,
          skip: float = 0.0, round_tip: float = 0.0) -> tuple[np.ndarray, list[np.ndarray]]:
    """Turn part of a closed outline into pointed, curved clumps (wild hair, a scruffy beard edge).

    Each clump is a flame-shaped lobe whose tip leans along the outline (lean) or toward a flow
    angle, with curved sides. Returns (new closed outline, list of valley points between lobes)."""
    C = np.asarray(C, float)
    closed = np.vstack([C, C[:1]])
    d = arclen(closed)
    L = d[-1]
    N = normals(C, True)
    if (N * (C - C.mean(0))).sum() < 0:
        N = -N

    def at(s):
        s = s % L
        x = np.interp(s, d, closed[:, 0])
        y = np.interp(s, d, closed[:, 1])
        i = min(int(np.searchsorted(d, s)), len(C) - 1)
        return np.array([x, y]), N[i]

    out: list[np.ndarray] = []
    valleys: list[np.ndarray] = []
    s = 0.0
    while s < L:
        f = s / L
        if not (start <= f <= end):
            p, _ = at(s)
            out.append(p)
            s += 2.0
            continue
        wd = rng.uniform(*width)
        sz = rng.uniform(*size)
        if skip and rng.uniform() < skip:
            # a stretch with no clump: just the (slightly ragged) base edge
            for u in np.linspace(0, wd, max(2, int(wd / 3)), endpoint=False):
                p, nn = at(s + u)
                out.append(p + nn * rng.uniform(-1.0, 2.0))
            valleys.append(at(s + wd)[0])
            s += wd
            continue
        a, na = at(s)
        b, nb = at(s + wd)
        n = (na + nb) / np.linalg.norm(na + nb)
        t = np.array([n[1], -n[0]])
        base_mid = (a + b) / 2
        if flow is not None:
            ang = math.radians(_ang(flow, base_mid))
            dirv = np.array([math.cos(ang), math.sin(ang)])
            if np.dot(dirv, n) < 0.2:
                dirv = dirv + n * (0.2 - np.dot(dirv, n)) * 2
                dirv /= np.linalg.norm(dirv)
        else:
            dirv = n + t * lean
            dirv /= np.linalg.norm(dirv)
        tip = base_mid + dirv * sz
        side = np.array([-dirv[1], dirv[0]])
        # left side bows out, right side bows in: a curved flame with a slight hook
        for u in np.linspace(0, 1, 6)[:-1]:
            p = (1 - u) ** 2 * a + 2 * (1 - u) * u * (lerp(a, tip, 0.55) + side * wd * hook * 0.5) + u ** 2 * tip
            out.append(p)
        if round_tip:
            r = wd * round_tip
            for th in np.linspace(0.5, -0.5, 4) * math.pi * 0.8:
                out.append(tip - dirv * r * (1 - math.cos(th)) + side * r * math.sin(th))
        for u in np.linspace(0, 1, 6)[:-1]:
            p = (1 - u) ** 2 * tip + 2 * (1 - u) * u * (lerp(tip, b, 0.45) + side * wd * hook * 0.3) + u ** 2 * b
            out.append(p)
        valleys.append(b)
        s += wd
    return np.asarray(out), valleys


def fur_edge(pen: Pen, C, n: int, length=(4.0, 9.0), w: float = 0.9, flow: AngleFn | None = None,
             inward: float = 1.0, start: float = 0.0, end: float = 1.0) -> None:
    """Strand ticks hanging off / tucked into an edge, roots just inside it."""
    C = np.asarray(C, float)
    seg = sub_curve(np.vstack([C, C[:1]]), start, end)
    seg = resample(seg, max(arclen(seg)[-1] / max(n, 1), 0.5))
    N = normals(seg)
    cen = C.mean(0)
    for i, p in enumerate(seg):
        nn = N[i] if np.dot(N[i], p - cen) > 0 else -N[i]
        ln = pen.rng.uniform(*length)
        root = p - nn * ln * 0.6 * inward
        a = math.degrees(math.atan2(nn[1], nn[0])) if flow is None else _ang(flow, p)
        a += pen.rng.uniform(-15, 15)
        tip = root + np.array([math.cos(math.radians(a)), math.sin(math.radians(a))]) * ln
        mid = lerp(root, tip, 0.5) + nn * pen.rng.uniform(-1, 1)
        pen.line([root, mid, tip], w * pen.rng.uniform(0.7, 1.2), taper=(0.3, 0.6))


def wood_grain(pen: Pen, poly, axis_deg: float, n: int, length=(6.0, 18.0), w: float = 0.8,
               knots: int = 0) -> None:
    """Grain ticks running along a board's axis, with an optional knot or two."""
    P = ticks(pen, poly, n, length, axis_deg, w, spread=4, curve=0.08, min_dist=3.0)
    poly = np.asarray(poly, float)
    for p in scatter(poly, knots, pen.rng, 20):
        a = math.radians(axis_deg)
        t = np.array([math.cos(a), math.sin(a)])
        nrm = np.array([-t[1], t[0]])
        r = pen.rng.uniform(2.0, 3.5)
        pts = [p + t * r * 1.8 * math.cos(th) + nrm * r * math.sin(th) for th in np.linspace(0, 5.6, 9)]
        pen.line(pts, w * 1.1, taper=(0.2, 0.4))
        for sgn in (-1, 1):
            pen.line([p + nrm * sgn * (r + 1.5) - t * 7, p + nrm * sgn * (r + 2.4), p + nrm * sgn * (r + 1.5) + t * 7],
                     w * 0.8, taper=(0.5, 0.5))
    _ = P


def plank_seam(pen: Pen, a, b, w: float = 1.4) -> None:
    pen.broken([a, lerp(a, b, 0.5) + pen.rng.uniform(-0.6, 0.6, 2), b], w, pieces=2, gap=0.03)


def rope_turns(pen: Pen, path, width: float = 6.0, pitch: float = 4.0, w: float = 1.0,
               fill: str | None = None, outline: bool = True) -> None:
    """A rope along a path: flat body plus diagonal twist marks, one per turn."""
    C = catmull_rom(np.asarray(path, float), False, 1.0)
    N = normals(C)
    a = C + N * width / 2
    b = C - N * width / 2
    if fill:
        pen.flat(np.vstack([a, b[::-1]]), fill)
    if outline:
        pen.line(a, w, taper=(0.05, 0.05))
        pen.line(b, w, taper=(0.05, 0.05))
    R = resample(C, pitch)
    NR = normals(R)
    T = np.stack([NR[:, 1], -NR[:, 0]], 1)
    for i in range(len(R)):
        p, nn, t = R[i], NR[i], T[i]
        pts = [p + nn * width * 0.48 - t * pitch * 0.35, p + t * pitch * 0.05, p - nn * width * 0.48 + t * pitch * 0.45]
        pen.line(pts, w * pen.rng.uniform(0.8, 1.1), taper=(0.3, 0.3))


def cracks(pen: Pen, start, direction_deg: float, length: float, w: float = 1.0, branches: int = 2,
           depth: int = 0) -> None:
    """A jagged crack that forks."""
    p = np.asarray(start, float)
    pts = [p]
    a = direction_deg
    seg = length / 5
    for _ in range(5):
        a += pen.rng.uniform(-35, 35)
        p = p + np.array([math.cos(math.radians(a)), math.sin(math.radians(a))]) * seg * pen.rng.uniform(0.6, 1.3)
        pts.append(p)
    pen.line(pts, w, taper=(0.1, 0.7), smooth=False, wobble=0.1)
    if depth < 2:
        for _ in range(branches):
            i = int(pen.rng.integers(1, len(pts) - 1))
            cracks(pen, pts[i], a + pen.rng.choice([-1, 1]) * pen.rng.uniform(30, 60), length * 0.45,
                   w * 0.75, 1, depth + 1)


def weave(pen: Pen, poly, step: float = 7.0, angle: float = 0.0, w: float = 0.6, length: float = 2.6,
          keep: float = 0.75) -> None:
    """Cloth weave ticks: a loose grid of tiny alternating dashes."""
    poly = np.asarray(poly, float)
    lo, hi = poly.min(0), poly.max(0)
    a = math.radians(angle)
    t = np.array([math.cos(a), math.sin(a)])
    nrm = np.array([-t[1], t[0]])
    cen = (lo + hi) / 2
    R = np.linalg.norm(hi - lo)
    grid = []
    for i in np.arange(-R, R, step):
        for j in np.arange(-R, R, step):
            grid.append(cen + t * i + nrm * j)
    grid = np.asarray(grid)
    grid = grid[inside(poly, grid)]
    for k, p in enumerate(grid):
        if pen.rng.uniform() > keep:
            continue
        ang = angle if (k % 2) == 0 else angle + 90
        tick_at(pen, p + pen.rng.uniform(-1, 1, 2), ang + pen.rng.uniform(-8, 8), length, w, 0.1)


def pores(pen: Pen, poly, n: int, weight=None) -> None:
    """Skin texture: a mix of fine dots and tiny curved ticks."""
    dots(pen, poly, n // 2, r=(0.45, 0.9), min_dist=4.0, weight=weight)
    ticks(pen, poly, n - n // 2, (2.0, 4.5), lambda p: pen.rng.uniform(0, 180), 0.7, spread=0, curve=0.5,
          min_dist=4.0, weight=weight)


# ====================================================================== features

def finger(pen: Pen, joints: Sequence, widths: Sequence[float], fill: str, w: float = 1.4,
           nail: bool = True, nail_color: str | None = None, crease: bool = True,
           shade: str | None = None, shade_side: int = 1) -> np.ndarray:
    """A finger along a joint chain (knuckle, mid, tip joints..., tip) with padded segments.

    widths: finger width at each joint. Each segment bulges slightly between joints (the pads)
    and pinches at the joints. The nail is short and dark and stops before the tip.
    Returns the outline."""
    J = np.asarray(joints, float)
    Wd = np.asarray(widths, float)
    left, right = [], []
    for i in range(len(J) - 1):
        a, b = J[i], J[i + 1]
        t = (b - a) / max(np.linalg.norm(b - a), 1e-6)
        nrm = np.array([-t[1], t[0]])
        for u in np.linspace(0, 1, 6, endpoint=(i == len(J) - 2)):
            wid = lerp(Wd[i], Wd[i + 1], u) * (1 + 0.12 * math.sin(math.pi * u))  # pad bulge
            p = lerp(a, b, u)
            left.append(p + nrm * wid / 2)
            right.append(p - nrm * wid / 2)
    tip = J[-1]
    t = (J[-1] - J[-2]) / max(np.linalg.norm(J[-1] - J[-2]), 1e-6)
    nrm = np.array([-t[1], t[0]])
    r = Wd[-1] / 2
    cap = [tip + t * r * math.sin(th) + nrm * r * math.cos(th) for th in np.linspace(0.3, math.pi - 0.3, 6)]
    poly = np.vstack([left, cap, right[::-1]])
    C = blob(poly, pen.rng, 0.25, 0.8, 12)
    pen.flat(C, fill)
    if shade:
        sh = []
        for i in range(len(J) - 1):
            a, b = J[i], J[i + 1]
            tt = (b - a) / max(np.linalg.norm(b - a), 1e-6)
            nn = np.array([-tt[1], tt[0]]) * shade_side
            sh += [a + nn * Wd[i] * 0.1, b + nn * Wd[i + 1] * 0.1]
        sh += [J[-1] + nn * Wd[-1] * 1.5 + t * Wd[-1], J[0] + nn * Wd[0] * 1.5]
        pen.split(C, np.asarray(sh), shade)
    pen.outline(C, w, pieces=2, gap_p=0.0)
    if crease:
        for i in range(1, len(J) - 1):
            knuckle_ticks(pen, J[i], J[i + 1] - J[i - 1], Wd[i], w * 0.6)
    if nail:
        _nail(pen, J[-2], J[-1], Wd[-1], nail_color, w)
    return C


def knuckle_ticks(pen: Pen, p, direction, width: float, w: float = 0.8, n: int | None = None) -> None:
    """Crease ticks across a finger joint: two or three short curved lines."""
    d = np.asarray(direction, float)
    t = d / max(np.linalg.norm(d), 1e-6)
    nrm = np.array([-t[1], t[0]])
    n = n or int(pen.rng.integers(2, 4))
    for k in range(n):
        off = (k - (n - 1) / 2) * width * 0.12
        c = np.asarray(p) + t * off
        half = width * pen.rng.uniform(0.18, 0.3)
        sh = pen.rng.uniform(-0.15, 0.15) * width
        pts = [c - nrm * half + nrm * sh, c + t * width * 0.05 + nrm * sh, c + nrm * half + nrm * sh]
        pen.line(pts, w * pen.rng.uniform(0.8, 1.1), taper=(0.45, 0.45))


def _nail(pen: Pen, a, b, width: float, color: str | None, w: float) -> None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = (b - a) / max(np.linalg.norm(b - a), 1e-6)
    nrm = np.array([-t[1], t[0]])
    L = np.linalg.norm(b - a)
    base = b - t * min(L * 0.55, width * 0.9)
    end = b - t * width * 0.12  # stops short of the fingertip, never past it
    hw = width * 0.3
    pts = [base + nrm * hw, end + nrm * hw * 0.85, end + t * width * 0.05, end - nrm * hw * 0.85, base - nrm * hw]
    C = catmull_rom(np.asarray(pts), True, 0.4)
    if color:
        pen.flat(C, color)
    pen.outline(C[:-1], w * 0.6, pieces=1, gap_p=0)


def teeth_row(pen: Pen, top_curve, bot_curve, n: int, fill: str, w: float = 1.0, gap_at: Sequence[int] = (),
              gold_at: Sequence[int] = (), gold: str = "#e8b630", gum: str | None = None,
              gum_depth: float = 0.0, upper: bool = True, shade: str | None = None) -> list[np.ndarray]:
    """A row of teeth drawn one by one between two curves (root edge and biting edge).

    gap_at: indices left as gaps (dark interior shows). gold_at: gold teeth.
    gum: if given, a gum band is drawn along the root edge with scalloped tooth tops."""
    A = resample(catmull_rom(np.asarray(top_curve, float), False, 0.5), 0.5)
    B = resample(catmull_rom(np.asarray(bot_curve, float), False, 0.5), 0.5)
    m = 200
    A = np.stack([np.interp(np.linspace(0, 1, m), np.linspace(0, 1, len(A)), A[:, i]) for i in (0, 1)], 1)
    B = np.stack([np.interp(np.linspace(0, 1, m), np.linspace(0, 1, len(B)), B[:, i]) for i in (0, 1)], 1)
    # teeth are wider at the front (middle) and narrower toward the corners
    wts = 0.55 + 0.45 * np.sin(np.linspace(0.15, math.pi - 0.15, n))
    wts = wts * pen.rng.uniform(0.85, 1.15, n)
    edges = np.r_[0, np.cumsum(wts)] / wts.sum()
    outs = []
    if gum:
        ga = A
        gb = lerp(A, B, gum_depth)
        pen.flat(np.vstack([ga, gb[::-1]]), gum)
    for i in range(n):
        if i in gap_at:
            continue
        u0, u1 = edges[i] + 0.004, edges[i + 1] - 0.004
        k0, k1 = int(u0 * (m - 1)), int(u1 * (m - 1))
        rootA = A[k0:k1 + 1]
        bite = B[k0:k1 + 1]
        if gum:
            rootA = lerp(A[k0:k1 + 1], B[k0:k1 + 1], gum_depth * 0.6)
        L = pen.rng.uniform(0.82, 1.0)
        bite = lerp(rootA, bite, L)
        # rounded biting corners
        pts = np.vstack([rootA, bite[::-1]])
        C = blob(pts[:: max(1, len(pts) // 14)], pen.rng, 0.15, 0.4, 8)
        col = gold if i in gold_at else fill
        pen.flat(C, col)
        if shade and i not in gold_at:
            # shade the side of each tooth turned away from the front
            mid = 0.5 * (u0 + u1)
            side = 1 if mid < 0.5 else -1
            k = int((u1 if side == 1 else u0) * (m - 1))
            sh = np.vstack([A[k], B[k], lerp(B[k], B[int(mid * (m - 1))], 0.35),
                            lerp(A[k], A[int(mid * (m - 1))], 0.35)])
            pen.split(C, sh, shade)
        pen.outline(C, w * pen.rng.uniform(0.8, 1.1), pieces=1, gap_p=0.0)
        outs.append(C)
        if i in gold_at:
            c = C.mean(0)
            pen.line([c + [-1.2, -2.5], c + [0.5, 0], c + [-0.6, 2.5]], w * 0.6, taper=(0.4, 0.4))
    return outs


def eye(pen: Pen, c, width: float, height: float, open_: float = 0.55, look=(0.0, 0.0), tilt: float = 0.0,
        iris_r: float | None = None, white: str = "#dccbe8", iris: str = "#170b08", lid: str = "#f0806e",
        lid_shade: str = "#c9564f", highlight: str = "#fff6ea", side: int = 1, w: float = 1.6,
        disc: bool = False, pupil_r: float = 1.0, closed: bool = False, hood: float = 1.0,
        lower_lift: float = 0.0, squint: float = 0.0) -> dict:
    """A small hooded eye: lilac white, dark iris under a heavy lash line, hood fold above.

    side: +1 if the outer corner is on the right, -1 if on the left.
    open_: fraction of the eye height the upper lid leaves uncovered.
    disc: shock eye (round lilac disc, pinprick pupil, lids flung open).
    closed: blink (lid shut, lashes down).
    Returns key points (outer corner, inner corner, lid line, crease) for wrinkles around it."""
    c = np.asarray(c, float)
    a = math.radians(tilt)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])

    def X(p):
        p = np.asarray(p, float)
        p = p * np.array([side, 1.0])
        return p @ rot.T + c

    hw, hh = width / 2, height / 2
    out = {}
    if disc:
        R = hh
        ring = np.array([[R * 1.05 * math.cos(t), R * math.sin(t)] for t in np.linspace(0, 2 * math.pi, 40, endpoint=False)])
        C = blob(X(ring), pen.rng, 0.3, 0.6, 15)
        pen.flat(C, white)
        pen.outline(C, w * 1.05, pieces=3, gap_p=0.0)
        pc = X(np.asarray(look) * R * 0.25)
        dots(pen, np.array([pc + [-pupil_r, -pupil_r], pc + [pupil_r, -pupil_r], pc + [pupil_r, pupil_r],
                            pc + [-pupil_r, pupil_r]]), 1, r=(pupil_r, pupil_r * 1.1), color=iris, min_dist=0,
             opacity=1.0)
        # lid edge as a short heavy arc on top (lid flung up but still there)
        pen.line(X(np.array([[-R * 0.9, -R * 0.45], [-R * 0.3, -R * 1.0], [R * 0.4, -R * 1.02], [R * 0.95, -R * 0.4]])),
                 w * 1.5, taper=(0.3, 0.25))
        pen.line(X(np.array([[-R * 0.95, -R * 1.25], [0, -R * 1.55], [R * 1.0, -R * 1.3]])), w * 0.75,
                 taper=(0.4, 0.4))
        out.update(outer=X([R, 0]), inner=X([-R, 0]), top=X([0, -R * 1.5]), bottom=X([0, R]))
        return out

    # almond: inner corner (-hw, +.15hh), outer corner (+hw, 0)
    inner = np.array([-hw, hh * 0.18])
    outer = np.array([hw, -hh * 0.05 - lower_lift * hh * 0.2])
    upper = np.array([inner, [-hw * 0.45, -hh * 0.95], [hw * 0.2, -hh * 1.05], [hw * 0.75, -hh * 0.6], outer])
    lower = np.array([inner, [-hw * 0.35, hh * (0.85 - lower_lift)], [hw * 0.35, hh * (0.75 - lower_lift)], outer])
    U = catmull_rom(upper, False, 0.4)
    Lo = catmull_rom(lower, False, 0.4)
    m = 60
    U = np.stack([np.interp(np.linspace(0, 1, m), np.linspace(0, 1, len(U)), U[:, i]) for i in (0, 1)], 1)
    Lo = np.stack([np.interp(np.linspace(0, 1, m), np.linspace(0, 1, len(Lo)), Lo[:, i]) for i in (0, 1)], 1)
    op = 0.0 if closed else open_
    lidline = lerp(Lo, U, op)  # where the upper lid edge sits
    if not closed:
        # the hooded lid edge droops: flatter than the eyeball top, heavier at the outer side
        sag = np.sin(np.linspace(0, math.pi, m)) * hh * 0.12 * (1 - op)
        lidline = lidline + np.stack([np.zeros(m), sag], 1)
        vis = np.vstack([lidline, Lo[::-1]])
        Cv = X(vis)
        pen.flat(Cv, white)
        # iris, clipped to the visible white
        ir = iris_r if iris_r is not None else hh * 0.95
        ic = np.array([look[0] * hw * 0.45, look[1] * hh * 0.3 + hh * 0.1])
        circ = np.array([[ic[0] + ir * math.cos(t), ic[1] + ir * math.sin(t)] for t in np.linspace(0, 2 * math.pi, 28)])
        with pen.cv.clipped(path_d(Cv)):
            pen.cv.fill(path_d(X(circ)), iris)
            hl = ic + np.array([ir * 0.38, ir * 0.05])
            hc = np.array([[hl[0] + ir * 0.18 * math.cos(t), hl[1] + ir * 0.16 * math.sin(t)] for t in np.linspace(0, 2 * math.pi, 10)])
            pen.cv.fill(path_d(X(hc)), highlight)
            # lid shadow across the top of the white
            sh = np.vstack([lidline, lidline[::-1] + [0, hh * 0.28]])
            _ = sh  # (no lid shadow band: flat lilac white reads better from across a room)
    # hood: skin above the lid line, up to the crease, overhanging the outer corner
    crease = lerp(U, U + np.array([0, -hh * 0.9]), 1.0)
    crease[:, 0] = crease[:, 0] * 1.05 + hw * 0.08
    crease[:, 1] += np.sin(np.linspace(0, math.pi, m)) * hh * 0.25 * hood
    lid_poly = np.vstack([lidline, crease[::-1]])
    Cl = X(lid_poly)
    pen.flat(Cl, lid)
    # lash line: the heaviest stroke of the eye, flicking past the outer corner
    lash = np.vstack([lidline[::6], [lidline[-1] + np.array([hw * 0.22, hh * 0.05])]])
    if closed:
        lash = np.vstack([lidline[::6], [lidline[-1] + np.array([hw * 0.15, hh * 0.25])]])
    pen.line(X(lash), w * 2.1, taper=(0.15, 0.25), swell=0.3)
    if closed:
        for u in np.linspace(0.3, 0.95, 5):
            p = lidline[int(u * (m - 1))]
            pen.line(X(np.array([p, p + [hw * 0.08, hh * 0.45]])), w * 0.6, taper=(0.1, 0.9))
    else:
        # lower lid: thin and broken
        # lower lid: a visible rim (the lid's thickness), a solid line with one break
        pen.broken(X(Lo[4:-2:3]), w * 1.05, pieces=2, gap=0.06)
        pen.line(X(Lo[12:-10:4] + np.array([0, hh * 0.28])), w * 0.6, taper=(0.4, 0.4))
    # crease / hood fold, overhanging
    hood_line = crease[int(m * 0.15):]
    hood_line = np.vstack([hood_line[::4], [hood_line[-1] + np.array([hw * 0.12, hh * 0.55])]])
    pen.line(X(hood_line), w * 0.95, taper=(0.4, 0.3))
    out.update(outer=X(outer), inner=X(inner), lid=X(lidline), lower=X(Lo), crease=X(crease), side=side,
               rot=rot, c=c)
    return out


def crow_feet(pen: Pen, corner, side: int, n: int = 4, length=(6.0, 12.0), spread: float = 55.0,
              w: float = 0.85, base_angle: float = 0.0, squint: float = 0.0) -> None:
    """Fan of short wrinkles from an outer eye corner (side +1 = fanning right)."""
    corner = np.asarray(corner, float)
    angs = np.linspace(-spread / 2, spread / 2, n) + base_angle
    for a in angs:
        a2 = a + pen.rng.uniform(-6, 6)
        r0 = pen.rng.uniform(2.5, 5.0)
        ln = pen.rng.uniform(*length) * (1 + 0.4 * squint)
        dirv = np.array([math.cos(math.radians(a2)) * side, math.sin(math.radians(a2))])
        p0 = corner + dirv * r0
        bend = np.array([-dirv[1], dirv[0]]) * pen.rng.uniform(-1.5, 1.5)
        pts = [p0, p0 + dirv * ln * 0.5 + bend, p0 + dirv * ln]
        pen.line(pts, w * pen.rng.uniform(0.8, 1.15), taper=(0.35, 0.6), guard=True)


def bags(pen: Pen, lower_curve, n: int = 3, step: float = 4.5, w: float = 1.0, droop: float = 1.0,
         shade_fill: str | None = None, base: np.ndarray | None = None) -> None:
    """Stacked arcs under an eye, each one a little wider, lower and more broken."""
    Lo = np.asarray(lower_curve, float)
    c = Lo.mean(0)
    for k in range(1, n + 1):
        s = 1.0 + 0.16 * k
        arcp = (Lo - c) * np.array([s, 1.0 + 0.5 * k * droop]) + c + np.array([2.0 * k, step * k])
        arcp = arcp[int(len(arcp) * 0.12): int(len(arcp) * (0.92 - 0.06 * k))]
        if len(arcp) < 3:
            continue
        pen.broken(arcp[::3], w * (1.05 - 0.12 * k), pieces=1 + (k > 1), gap=0.1, guard=True)


def _trace(p, flow: AngleFn, length: float, steps: int = 6, wave: float = 0.0, phase: float = 0.0,
           both: bool = True) -> np.ndarray:
    """Follow an angle field from p for `length` units (both ways if `both`), with an optional wave."""
    def run(sign):
        pts = [np.asarray(p, float)]
        seg = length / steps / (2 if both else 1)
        for k in range(steps // (2 if both else 1)):
            a = math.radians(_ang(flow, pts[-1]) + wave * math.sin(phase + k * 1.3))
            pts.append(pts[-1] + sign * seg * np.array([math.cos(a), math.sin(a)]))
        return pts
    if both:
        back = run(-1.0)[::-1]
        fwd = run(1.0)
        return np.asarray(back[:-1] + fwd)
    return np.asarray(run(1.0))


def form_lines(pen: Pen, poly, n: int, flow: AngleFn, length=(10.0, 28.0), w: float = 1.3,
               min_dist: float = 9.0, weight=None, break_p: float = 0.35, wave: float = 4.0, **kw) -> int:
    """Short broken lines that follow the form (wrinkles wrapping a cheek, folds along a nose).

    Each line is traced through a flow field from a scattered centre, so neighbouring lines run
    alongside each other the way skin creases do. Returns the number of lines drawn."""
    P = scatter(poly, n, pen.rng, min_dist, weight)
    kw.setdefault("taper", (0.3, 0.35))
    for p in P:
        ln = pen.rng.uniform(*length)
        pts = _trace(p, flow, ln, 6, wave, pen.rng.uniform(0, 6.28))
        ww = w * pen.rng.uniform(0.8, 1.12)
        if pen.rng.uniform() < break_p and ln > 14:
            pen.broken(pts, ww, pieces=2, gap=0.12, **kw)
        else:
            pen.line(pts, ww, **kw)
    return len(P)


def strand_groups(pen: Pen, poly, n_groups: int, flow: AngleFn, length=(30.0, 60.0), per=(2, 4),
                  spacing: float = 4.5, w: float = 1.2, wave: float = 9.0, min_dist: float = 16.0,
                  weight=None, **kw) -> None:
    """Hair or beard drawn as groups of long wavy strands running side by side (a lock), each strand
    a little shorter or offset, some broken: the soft mass of the reference beards."""
    P = scatter(poly, n_groups, pen.rng, min_dist, weight)
    kw.setdefault("taper", (0.25, 0.5))
    for p in P:
        ln = pen.rng.uniform(*length)
        ph = pen.rng.uniform(0, 6.28)
        spine = _trace(p, flow, ln, 8, wave, ph, both=False)
        N = normals(catmull_rom(spine, False, 2.0))
        C = catmull_rom(spine, False, 2.0)
        k = int(pen.rng.integers(per[0], per[1] + 1))
        for j in range(k):
            off = (j - (k - 1) / 2) * spacing + pen.rng.uniform(-1, 1)
            S = C + N * off
            a = pen.rng.uniform(0, 0.2)
            b = pen.rng.uniform(0.7, 1.0)
            seg = sub_curve(S, a, b)
            if pen.rng.uniform() < 0.3:
                pen.broken(seg, w * pen.rng.uniform(0.85, 1.1), pieces=2, gap=0.08, **kw)
            else:
                pen.line(seg, w * pen.rng.uniform(0.85, 1.1), smooth=False, **kw)


def strays(pen: Pen, C, n: int, flow: AngleFn, length=(12.0, 30.0), w: float = 0.95, start: float = 0.0,
           end: float = 1.0, wave: float = 12.0, color: str | None = None) -> None:
    """Stray hairs escaping an edge: thin wavy lines rooted just inside the outline."""
    C = np.asarray(C, float)
    seg = sub_curve(np.vstack([C, C[:1]]), start, end)
    idx = pen.rng.choice(len(seg), size=min(n, len(seg)), replace=False)
    cen = C.mean(0)
    for i in idx:
        p = seg[i]
        p = p + (cen - p) / max(np.linalg.norm(cen - p), 1e-6) * 3
        pts = _trace(p, flow, pen.rng.uniform(*length), 6, wave, pen.rng.uniform(0, 6.28), both=False)
        pen.line(pts, w * pen.rng.uniform(0.8, 1.1), taper=(0.15, 0.7), color=color,
                 opacity=1.0 if color else None)


def wrap_network(pen: Pen, center, rx: float, ry: float, a0: float, a1: float, rings: int = 4,
                 step: float = 7.0, w: float = 1.4, first: int = 0, rot_deg: float = 0.0,
                 links: int = 3, wave: float = 1.6, gap: float = 0.1, squash: float = 1.0) -> list[np.ndarray]:
    """Wrinkles that wrap a mass (an eye socket, a cheek, a nose wing, a brow): concentric broken arcs
    around it, joined by short links between neighbouring arcs so they form cells, the way creased skin
    does. Angles in degrees (0 = +x, 90 = down). Returns the arcs."""
    c = np.asarray(center, float)
    arcs = []
    for k in range(first, first + rings):
        R = np.array([rx + k * step, ry + k * step * squash])
        lo = a0 + pen.rng.uniform(0, 12)
        hi = a1 - pen.rng.uniform(0, 12)
        if hi - lo < 10:
            continue
        t = np.radians(np.linspace(lo, hi, 14))
        nz = 1 + wave / max(R.min(), 1) * np.sin(t * pen.rng.uniform(3, 6) + pen.rng.uniform(0, 6))
        P = np.stack([R[0] * np.cos(t) * nz, R[1] * np.sin(t) * nz], 1)
        if rot_deg:
            a = math.radians(rot_deg)
            P = P @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
        P = P + c
        arcs.append((k, R, lo, hi, P))
        pieces = int(pen.rng.integers(1, 4))
        pen.broken(P, w * pen.rng.uniform(0.8, 1.05), pieces=pieces, gap=gap, guard=True)
    # links between neighbouring arcs make the cells
    for (k1, R1, lo1, hi1, _), (k2, R2, lo2, hi2, _) in zip(arcs[:-1], arcs[1:]):
        for _ in range(links):
            ang = pen.rng.uniform(max(lo1, lo2) + 5, max(max(lo1, lo2) + 6, min(hi1, hi2) - 5))
            a2 = ang + pen.rng.uniform(-10, 10)
            p1 = np.array([R1[0] * math.cos(math.radians(ang)), R1[1] * math.sin(math.radians(ang))])
            p2 = np.array([R2[0] * math.cos(math.radians(a2)), R2[1] * math.sin(math.radians(a2))])
            if rot_deg:
                a = math.radians(rot_deg)
                M = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
                p1, p2 = p1 @ M, p2 @ M
            mid = (p1 + p2) / 2 + pen.rng.uniform(-1.5, 1.5, 2)
            pen.line(np.stack([p1, mid, p2]) + c, w * 0.8, taper=(0.35, 0.35), guard=True, min_len=4.0)
    return [a[-1] for a in arcs]
