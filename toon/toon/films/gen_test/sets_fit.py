"""Layered, animated sets made from our three fitted set paintings (deck, wide sea, top-down shadow).

    from toon.films.gen_test import sets_fit as sf
    placed = sf.deck(t, cam)                     # the raft deck seen from on board
    placed = sf.wide(t, cam)                     # a small raft on a vast sea
    placed = sf.topdown(t, cam, shadow=0.4)      # from above: the whale-shark shadow passing (0..1)
    sf.ANCHORS["deck"]["captain_feet"]           # world (x, y, z) + scale for figure_oar.png
    sf.safe_bounds("deck", zoom)                 # camera-centre limits per layer at a zoom
    sf.FOCUS["deck"]                             # named focus targets -> z

How a set is made
-----------------
1. Fit.  `toon.draw.fit.fit_image` turns the painting into code data (flat fills, solid blacks, ink strokes
   with per-point widths, dots). We fit twice: once plain (to read the flat-colour label of every pixel), then
   with a PART MAP built from the layer regions below, so every fill is cut exactly at layer borders and
   every stroke / dot is labelled with its layer. Strokes that run along the border between two layers (an
   occluding contour) are given to the NEARER layer, so an object keeps its outline when it slides.
2. Regions.  Each layer has an ownership region (hand-drawn polygons over the painting, optionally limited
   to some palette colours) and an EXTENT: the area the layer must cover once separated (what it shows +
   what nearer layers hide + overlap margins + travel beyond the painting's edges).
3. Completion, inside the extent, under the layer's own records:
   * flat colour regions are carried into the hidden area by nearest-region growth and re-traced into fills;
   * ink lines that run into a hidden area are continued along their tangent and joined to the matching
     line on the far side (sail seams behind the mast, plank seams under the crate);
   * textured layers (sea bands, water) are completed by cloning the fitted marks themselves (swell shapes,
     foam streaks, ripple ticks), row by row so perspective size and spacing match the fitted area;
   * travel beyond the painting edges: sky = flat colour, sea = cloned marks, structures = shift / mirror
     copies of their own fitted records (log ends, the side log, the rail, the cabin wall).
4. Life (deterministic in t): sea bands drift at depth-dependent speeds with foam groups forming and fading,
   clouds drift, the sail breathes (a warp of its fitted fills and seams), the lantern swings, gulls flap
   (wing states warped from the fitted gulls) and cross, sparkles twinkle, the wide raft bobs with a wake,
   the shark shadow slides along a path with a tail sway and darkens the water, a surge between the log ends.

Units are toon.core's: 1 world unit = 1 output px at zoom 1 on the subject plane (z = 0). Each painting
(1520 x 2688 px) maps to the 1080 x 1920 frame at rest: world = (painting_px - centre) * K, K = 1920/2688.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

from toon.core import HEIGHT, WIDTH, Camera, Placed, Sprite
from toon.draw import fit as F
from toon.draw import ink
from toon.draw.svg import Canvas
from toon.stage import lens

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ASSETS = ROOT / "films" / "gen-test" / "assets"
OUT = ROOT / "films" / "gen-test" / "out" / "sets"
DATA = OUT / "data"

PW, PH = 1520, 2688
K = 1920.0 / 2688.0          # world units per painting px
PCX, PCY = PW / 2.0, PH / 2.0

SEA_COLS: tuple = ()


def to_world(X, Y):
    return (np.asarray(X, float) - PCX) * K, (np.asarray(Y, float) - PCY) * K


def to_paint(x, y):
    return np.asarray(x, float) / K + PCX, np.asarray(y, float) / K + PCY


# ============================================================================ geometry helpers

def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def ellipse(cx, cy, rx, ry, n=64):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return list(zip(cx + rx * np.cos(a), cy + ry * np.sin(a)))


def band(pts, w0, w1=None):
    """Polygon around a polyline, half-width w0 at the start, w1 at the end."""
    P = np.asarray(pts, float)
    w1 = w0 if w1 is None else w1
    C = ink.catmull_rom(P, False, 4.0) if len(P) > 2 else np.vstack([np.linspace(P[0], P[1], 20)])
    s = ink.arclen(C)
    s = s / max(s[-1], 1e-9)
    N = ink.normals(C, False)
    w = (w0 + (w1 - w0) * s)[:, None]
    return [tuple(p) for p in np.vstack([C + N * w, (C - N * w)[::-1]])]


def strip(top, bot, x_left=None, x_right=1600.0):
    """Polygon between two polylines (each given left -> right), clamped on the left by x >= x_left(y)."""
    T = [(float(x), float(y)) for x, y in top]
    B = [(float(x), float(y)) for x, y in bot]
    if x_left is not None:
        T = [(max(x, x_left(y)), y) for x, y in T]
        B = [(max(x, x_left(y)), y) for x, y in B]
    T = [p for p in T if p[0] <= x_right] + [(x_right, T[-1][1])]
    B = [p for p in B if p[0] <= x_right] + [(x_right, B[-1][1])]
    return T + B[::-1]


def shift_line(line, dy):
    return [(x, y + dy) for x, y in line]


def poly_mask(polys, shape=(PH, PW), ox=0.0, oy=0.0, scale=1.0) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    if not polys:
        return m.astype(bool)
    pts = [np.round((np.asarray(p, float) - [ox, oy]) * scale * 16 - 8).astype(np.int32) for p in polys]
    for p in pts:  # union (each polygon separately: nonzero)
        cv2.fillPoly(m, [p], 1, lineType=cv2.LINE_8, shift=4)
    return m.astype(bool)


def polys_bbox(polys):
    P = np.vstack([np.asarray(p, float) for p in polys])
    return float(P[:, 0].min()), float(P[:, 1].min()), float(P[:, 0].max()), float(P[:, 1].max())


def polys_d(polys) -> str:
    """Union of polygons as one path (all rings wound the same way so the nonzero rule unions them)."""
    out = []
    for p in polys:
        P = np.asarray(p, float)
        if ink.polygon_area(P) < 0:
            P = P[::-1]
        out.append(ink.path_d(P))
    return "".join(out)


# ============================================================================ record helpers

def empty_like(f: F.Fitted) -> F.Fitted:
    return F.Fitted(f.width, f.height, [], [], [], [], f.palette, dict(f.meta))


def merge(*fs: F.Fitted) -> F.Fitted:
    out = empty_like(fs[0])
    for f in fs:
        out.fills += f.fills
        out.blacks += f.blacks
        out.strokes += f.strokes
        out.dots += f.dots
    return out


def rec_points(r) -> np.ndarray:
    if isinstance(r, (F.Fill, F.Black)):
        return np.asarray(r.rings[0], float)
    if isinstance(r, F.Stroke):
        return np.asarray(r.pts, float)
    return np.array([[r.x, r.y]])


def rec_centroid(r):
    P = rec_points(r)
    return float(P[:, 0].mean()), float(P[:, 1].mean())


def rec_bbox(r):
    if isinstance(r, (F.Fill, F.Black)):
        P = np.vstack([np.asarray(q, float) for q in r.rings])
    elif isinstance(r, F.Stroke):
        P = np.asarray(r.pts, float)
        w = max(r.widths) / 2
        return P[:, 0].min() - w, P[:, 1].min() - w, P[:, 0].max() + w, P[:, 1].max() + w
    else:
        return r.x - r.r, r.y - r.r, r.x + r.r, r.y + r.r
    return P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max()


def all_records(f: F.Fitted):
    return [*f.fills, *f.blacks, *f.strokes, *f.dots]


def from_records(f: F.Fitted, recs) -> F.Fitted:
    out = empty_like(f)
    for r in recs:
        if isinstance(r, F.Fill):
            out.fills.append(r)
        elif isinstance(r, F.Black):
            out.blacks.append(r)
        elif isinstance(r, F.Stroke):
            out.strokes.append(r)
        else:
            out.dots.append(r)
    return out


def xform(f: F.Fitted, fn, wk: float = 1.0) -> F.Fitted:
    """Map every coordinate through fn(P: N x 2) -> N x 2; stroke widths and dot radii times wk."""
    def ring(q):
        return np.asarray(fn(np.asarray(q, float)), float).round(2).tolist()
    out = empty_like(f)
    out.fills = [replace(r, rings=[ring(q) for q in r.rings]) for r in f.fills]
    out.blacks = [replace(r, rings=[ring(q) for q in r.rings]) for r in f.blacks]
    out.strokes = [replace(s, pts=ring(s.pts), widths=[w * wk for w in s.widths]) for s in f.strokes]
    dd = []
    for d in f.dots:
        x, y = np.asarray(fn(np.array([[d.x, d.y]], float)))[0]
        dd.append(replace(d, x=float(x), y=float(y), r=d.r * wk))
    out.dots = dd
    return out


def affine_fn(A):
    A = np.asarray(A, float)
    return lambda P: P @ A[:, :2].T + A[:, 2]


def translate(f, dx, dy):
    return xform(f, lambda P: P + [dx, dy])


def records_in(f: F.Fitted, polys) -> F.Fitted:
    """Records whose bbox meets the bbox of polys and whose centroid or any point lies inside polys."""
    if not polys:
        return empty_like(f)
    x0, y0, x1, y1 = polys_bbox(polys)
    paths = [cv2.convexHull(np.asarray(p, np.float32)) if False else np.asarray(p, np.float32) for p in polys]
    keep = []
    for r in all_records(f):
        bx0, by0, bx1, by1 = rec_bbox(r)
        if bx1 < x0 or bx0 > x1 or by1 < y0 or by0 > y1:
            continue
        P = rec_points(r)
        sel = P[:: max(1, len(P) // 12)]
        hit = False
        for poly in paths:
            for p in sel:
                if cv2.pointPolygonTest(poly, (float(p[0]), float(p[1])), False) >= 0:
                    hit = True
                    break
            if hit:
                break
        if hit:
            keep.append(r)
    return from_records(f, keep)


def rasterise_fills(fills, shape, ox=0, oy=0, ids=None, out=None):
    """Label raster of fills in painter's order: value = ids[colour] (or index), -1 = empty."""
    lbl = np.full(shape, -1, np.int16) if out is None else out
    for fl in sorted(fills, key=lambda r: r.order):
        v = ids[fl.color] if ids is not None else 0
        pts = [np.round((np.asarray(q, float) - [ox, oy]) * 16 - 8).astype(np.int32) for q in fl.rings]
        tmp = np.zeros(shape, np.uint8)
        cv2.fillPoly(tmp, pts, 1, lineType=cv2.LINE_8, shift=4)
        lbl[tmp.astype(bool)] = v
    return lbl


def rasterise_ink(f: F.Fitted, shape, ox=0, oy=0) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    for s in f.strokes:
        P = np.round((np.asarray(s.pts, float) - [ox, oy]) * 16 - 8).astype(np.int32)
        cv2.polylines(m, [P], s.closed, 1, thickness=max(1, int(round(np.mean(s.widths)))), lineType=cv2.LINE_8, shift=4)
    for b in f.blacks:
        pts = [np.round((np.asarray(q, float) - [ox, oy]) * 16 - 8).astype(np.int32) for q in b.rings]
        cv2.fillPoly(m, pts, 1, shift=4)
    return m.astype(bool)


# ============================================================================ set description

@dataclass
class Own:
    polys: list
    excl: tuple = ()      # palette colours this region never takes
    incl: tuple = ()      # if given, only these colours
    fill_holes: bool = False   # also take what the kept pixels enclose (a hut drawn in line colours over "sea")
    excl_px: tuple = ()   # colours tested on the PAINTING's own pixels (where the fit's flat label is unreliable)


@dataclass
class LayerSpec:
    name: str
    z: float
    draw: tuple = ()               # owner parts drawn by this layer (default: (name,))
    extent: list | None = None     # polygons: clip + completion area (default: the ownership polygons)
    complete: str = "flat"         # "flat" | "none" | "sky" | "sea"
    lines: bool = False            # continue ink lines across hidden areas
    ops: list = field(default_factory=list)   # extension ops (see _apply_ops)
    scale: float = 1.0             # render px per painting px
    band: tuple | None = None      # (y0, y1): take whole records by centroid (sea bands)
    tag: str = "set"
    special: tuple = ()            # sea: ((group_prefix, polys, predicate(record), n_groups, clone?), ...)
    horizon: bool = True           # sea: perspective-scale clones by row (False for the top-down water)
    seed: int = 0
    open_edges: str = ""           # sides where the layer is CUT (must stay off screen): any of "lrtb"
    drop: tuple = ()               # record colours this layer never draws (a neighbour's stray lines)
    max_src_area: float = 1e9      # sea: largest fill that may be cloned


@dataclass
class SetSpec:
    name: str
    image: str
    owners: list                   # [(part_name, z, Own | [Own, ...])] nearest occluder first
    layers: list                   # [LayerSpec]
    horizon: float | None = None   # painting y of the horizon (ground-plane perspective for clones)


# ============================================================================ fitting with layer parts

def _fit_cached(path: Path, tag: str, part_map=None, names=None, rank=None) -> F.Fitted:
    DATA.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha1(path.read_bytes()).hexdigest()[:12]
    if part_map is not None:
        h += "_" + hashlib.sha1(part_map.tobytes() + json.dumps([names, rank], sort_keys=True).encode()).hexdigest()[:12]
    p = DATA / f"{path.stem}.{tag}.{h}.fit.json"
    if p.exists():
        return F.load(p)
    f = F.fit_image(path, part_map=part_map, part_names=names, part_rank=rank, verbose=False)
    F.save(f, p)
    return F.load(p)


def colour_ids(f: F.Fitted) -> dict:
    cols = sorted({r.color for r in f.fills})
    return {c: i for i, c in enumerate(cols)}


@lru_cache(maxsize=None)
def plain_fit(set_name: str) -> F.Fitted:
    S = SPECS[set_name]
    return _fit_cached(ASSETS / S.image, "plain")


@lru_cache(maxsize=None)
def label_raster(set_name: str):
    """Per-pixel flat colour (index into colour_ids) of the plain fit: ink pixels carry the nearest flat colour."""
    f = plain_fit(set_name)
    ids = colour_ids(f)
    lbl = rasterise_fills(f.fills, (PH, PW), ids=ids)
    if (lbl < 0).any():
        lbl = F._fill_from_nearest(lbl, lbl < 0)
    return lbl, ids


@lru_cache(maxsize=None)
def _painting_lab(set_name: str):
    from PIL import Image
    a = np.asarray(Image.open(ASSETS / SPECS[set_name].image).convert("RGB"))
    a = cv2.medianBlur(a, 5)
    return F._lab(a.astype(np.float32))


def _painting_near(set_name: str, cols, de: float = 16.0) -> np.ndarray:
    lab = _painting_lab(set_name)
    out = np.zeros(lab.shape[:2], bool)
    for c in cols:
        cl = F._lab(F._rgb(c)[None, None, :].astype(np.float32))[0, 0]
        out |= np.linalg.norm(lab - cl, axis=-1) < de
    return out


@lru_cache(maxsize=None)
def owner_map(set_name: str):
    S = SPECS[set_name]
    lbl, ids = label_raster(set_name)
    pm = np.zeros((PH, PW), np.int32)
    names = {}
    zs = {}
    inkm = rasterise_ink(plain_fit(set_name), (PH, PW))
    for k, (pname, z, owns) in enumerate(S.owners):
        pid = k + 1
        names[pid] = pname
        zs[pname] = z
        for o in (owns if isinstance(owns, list) else [owns]):
            poly = poly_mask(o.polys) & (pm == 0)
            m = poly.copy()
            if o.excl:
                m &= ~np.isin(lbl, [ids[c] for c in o.excl if c in ids])
            if o.incl:
                m &= np.isin(lbl, [ids[c] for c in o.incl if c in ids])
            if o.excl_px:
                near = _painting_near(set_name, o.excl_px)
                m &= ~near
            if o.excl or o.incl or o.excl_px:
                # ink (outlines, solid blacks like wingtips) next to what this part owns is this part's ink, whatever
                # flat colour the fit filled in under it
                grow = m.copy()
                for _ in range(4):
                    grow = ndi.binary_dilation(grow, iterations=2) & poly & (inkm | grow)
                m |= grow
            if o.fill_holes:
                # excluded colours only where they connect to the outside of the polygon (the open sea around the
                # raft); the same colours enclosed by the object (a hut drawn in line colours) stay with it
                ex = poly & ~m
                reg = ex | ~poly_mask(o.polys)
                lab_, n_ = ndi.label(reg)
                outside_ids = np.unique(lab_[~poly_mask(o.polys)])
                connected = np.isin(lab_, outside_ids[outside_ids > 0])
                m = poly & ~connected
            pm[m] = pid
    # anything left over goes to its nearest owned neighbour
    if (pm == 0).any():
        pm = F._fill_from_nearest(pm, pm == 0)
    return pm, names, zs


@lru_cache(maxsize=None)
def part_fit(set_name: str) -> F.Fitted:
    S = SPECS[set_name]
    pm, names, zs = owner_map(set_name)
    order = sorted(zs, key=lambda n: -zs[n])          # farther parts draw first
    rank = {n: i for i, n in enumerate(order)}
    f = _fit_cached(ASSETS / S.image, "parts", pm, {int(k): v for k, v in names.items()}, rank)
    _reassign_contours(f, pm, names, zs)
    return f


def _reassign_contours(f: F.Fitted, pm, names, zs):
    """A stroke that runs along the border between two parts is the NEARER part's outline."""
    H, W = pm.shape
    pid_of = {v: k for k, v in names.items()}
    for s in f.strokes:
        P = np.asarray(s.pts, float)
        if len(P) < 2:
            continue
        C = ink.resample(ink.catmull_rom(P, s.closed, 2.0), 3.0) if len(P) > 1 else P
        if len(C) < 2:
            continue
        N = ink.normals(C, False)
        r = float(np.mean(s.widths)) / 2 + 3.0
        pa, pb = C + N * r, C - N * r

        def at(Q):
            xi = np.clip(Q[:, 0].astype(int), 0, W - 1)
            yi = np.clip(Q[:, 1].astype(int), 0, H - 1)
            return pm[yi, xi]
        a, b = at(pa), at(pb)
        diff = a != b
        if diff.mean() < 0.5:
            continue
        pairs = {}
        for u, v in zip(a[diff], b[diff]):
            key = tuple(sorted((int(u), int(v))))
            pairs[key] = pairs.get(key, 0) + 1
        (u, v), n = max(pairs.items(), key=lambda kv: kv[1])
        if n < 0.4 * len(C):
            continue
        nu, nv = names[u], names[v]
        near = nu if zs[nu] <= zs[nv] else nv
        if s.part in (nu, nv):
            s.part = near
    return f


# ============================================================================ completion

def _sea_like_clone(recs, R, src_ok, rng, yh, density, spacing, ox, oy, period=None, avoid=None,
                    scale_rows=True, max_dy=None):
    """Clone marks (list of records) into the boolean region R (grid offset ox, oy). Each clone keeps a source
    mark's shape, moved to a target point; with a horizon yh the clone is scaled by the perspective ratio
    of its new row. Occupancy keeps clones apart and off existing marks. Returns new records."""
    H, W = R.shape
    if not recs or not R.any():
        return []
    src = [r for r in recs if src_ok(r)]
    if not src:
        return []
    cy = np.array([rec_centroid(r)[1] for r in src])
    cx = np.array([rec_centroid(r)[0] for r in src])
    occ = np.zeros((H, W), bool) if avoid is None else avoid.copy()
    out = []
    ys, xs = np.nonzero(R)
    n_target = int(density * R.sum())
    if n_target <= 0:
        return []
    order = rng.permutation(len(xs))
    tries = 0
    for idx in order:
        if len(out) >= n_target or tries > n_target * 40:
            break
        tries += 1
        tx, ty = xs[idx] + ox, ys[idx] + oy
        if occ[ys[idx], xs[idx]]:
            continue
        # a source from a nearby row
        cand = rng.choice(len(src), size=min(12, len(src)), replace=False)
        j = cand[np.argmin(np.abs(cy[cand] - ty))]
        if max_dy is not None and abs(cy[j] - ty) > max_dy:
            continue
        s = 1.0
        if yh is not None and scale_rows and cy[j] - yh > 4 and ty - yh > 4:
            s = float(np.clip((ty - yh) / (cy[j] - yh), 0.5, 2.0))
        r = src[j]
        sx_, sy_ = cx[j], cy[j]
        g = from_records(empty_like(_EMPTY), [r])
        g = xform(g, lambda P, s=s, sx_=sx_, sy_=sy_, tx=tx, ty=ty: (P - [sx_, sy_]) * s + [tx, ty], wk=math.sqrt(s))
        rr = all_records(g)[0]
        bx0, by0, bx1, by1 = rec_bbox(rr)
        gx0, gy0 = int(bx0 - ox) - 2, int(by0 - oy) - 2
        gx1, gy1 = int(bx1 - ox) + 3, int(by1 - oy) + 3
        if gy0 < 0 or gy1 > H:
            continue
        if period is not None:
            xs_idx = np.arange(gx0, gx1) % W
        else:
            if gx0 < 0 or gx1 > W:
                continue
            xs_idx = np.arange(gx0, gx1)
        win = occ[gy0:gy1][:, xs_idx]
        if win.mean() > 0.04:
            continue
        pad = max(2, int(spacing * s * 0.5))
        yy0, yy1 = max(0, gy0 - pad), min(H, gy1 + pad)
        xx = np.arange(gx0 - pad, gx1 + pad)
        xx = xx % W if period is not None else xx[(xx >= 0) & (xx < W)]
        occ[yy0:yy1][:, xx] = True
        out.append(rr)
    return out


_EMPTY = F.Fitted(PW, PH)


def _flat_complete(fills, R, D_lbl, cols, ox, oy):
    """Grow the layer's flat colours (label raster D_lbl, -1 = none) into region R; trace to Fill rings."""
    if not R.any() or (D_lbl >= 0).sum() == 0:
        return []
    lbl = F._fill_from_nearest(D_lbl, D_lbl < 0)
    Rd = ndi.binary_dilation(R, iterations=2)
    out = []
    for ci in np.unique(lbl[Rd]):
        m = Rd & (lbl == ci)
        if m.sum() < 8:
            continue
        sl = ndi.find_objects(m.astype(np.int32))[0]
        y0, y1 = max(0, sl[0].start - 2), min(m.shape[0], sl[0].stop + 2)
        x0, x1 = max(0, sl[1].start - 2), min(m.shape[1], sl[1].stop + 2)
        rings = F._rings_from_mask(m[y0:y1, x0:x1], x0 + ox, y0 + oy, sigma=1.2, tol=0.6)
        if rings:
            out.append(F.Fill(cols[ci], rings, -1, "completion", float(m.sum())))
    return out


def _line_complete(f: F.Fitted, R, D, ox, oy, max_len=420.0):
    """Continue strokes whose ends run into hidden region R; join to a matching end on the far side."""
    H, W = R.shape
    ends = []
    for si, s in enumerate(f.strokes):
        if s.closed or len(s.pts) < 2:
            continue
        P = np.asarray(s.pts, float)
        for e in (0, 1):
            if e == 0:
                p, q = P[0], P[min(2, len(P) - 1)]
            else:
                p, q = P[-1], P[max(-3, -len(P))]
            t = p - q
            n = np.linalg.norm(t)
            if n < 1e-6:
                continue
            ends.append((si, e, p, t / n, s.widths[0 if e == 0 else -1]))
    if not ends:
        return []
    E = np.array([e[2] for e in ends])
    T = np.array([e[3] for e in ends])
    used = set()
    new = []

    def inR(x, y):
        xi, yi = int(x - ox), int(y - oy)
        return 0 <= xi < W and 0 <= yi < H and R[yi, xi]

    for k, (si, e, p, t, w) in enumerate(ends):
        if k in used:
            continue
        probe = p + t * (w / 2 + 2.5)
        if not inR(*probe):
            continue
        # march through the hidden region
        L = 0.0
        q = probe.copy()
        while L < max_len and inR(*q):
            q = q + t * 2.0
            L += 2.0
        if L >= max_len:
            continue
        # partner: an end near the exit, pointing back at us
        d = np.linalg.norm(E - q, axis=1)
        best, bscore = None, 1e9
        for j in np.nonzero(d < 26.0)[0]:
            if j == k or ends[j][0] == si or j in used:
                continue
            v = E[j] - p
            vl = np.linalg.norm(v)
            if vl < 1e-6:
                continue
            ang = np.dot(T[j], -t)
            lat = abs(t[0] * v[1] - t[1] * v[0])  # lateral offset of partner from our ray
            if ang < math.cos(math.radians(22)) or lat > 9.0:
                continue
            sc = lat + d[j] * 0.2
            if sc < bscore:
                best, bscore = j, sc
        s = f.strokes[si]
        if best is not None:
            used.add(best)
            used.add(k)
            p2 = E[best]
            mid = (p + p2) / 2
            new.append(F.Stroke(s.color, [p.tolist(), mid.tolist(), p2.tolist()], [w, (w + ends[best][4]) / 2, ends[best][4]],
                                False, "completion"))
        else:
            # no partner: continue to the edge of the hidden area only if we re-enter our own drawing
            xi, yi = int(q[0] - ox), int(q[1] - oy)
            if 0 <= xi < W and 0 <= yi < H and D[yi, xi]:
                new.append(F.Stroke(s.color, [p.tolist(), (q - t * 2).tolist()], [w, w * 0.8], False, "completion"))
    return new


# ============================================================================ building a layer

@dataclass
class Built:
    spec: LayerSpec
    chunks: list          # [(Fitted, clip polys | None)] in draw order
    box: tuple            # painting-px canvas box
    info: dict
    groups: dict | None = None   # sea bands: {group: chunks}
    boxes: dict | None = None


def _layer_box(L: LayerSpec, chunks):
    ext = L.extent
    bx = polys_bbox(ext) if ext else None
    xs0, ys0, xs1, ys1 = [], [], [], []
    for f, clip in chunks:
        for r in all_records(f):
            b = rec_bbox(r)
            xs0.append(b[0]); ys0.append(b[1]); xs1.append(b[2]); ys1.append(b[3])
    if not xs0:
        return bx or (0, 0, 1, 1)
    cb = (min(xs0), min(ys0), max(xs1), max(ys1))
    if bx is None:
        return cb
    return (max(bx[0], cb[0]), max(bx[1], cb[1]), min(bx[2], cb[2]), min(bx[3], cb[3]))


def _clip_list(c):
    if c is None:
        return []
    if c and isinstance(c[0], list) and c[0] and isinstance(c[0][0], (list, tuple)) and len(c[0][0]) == 2 \
            and isinstance(c[0][0][0], (list, tuple)):
        return c  # already a list of clips
    return [c]


def _apply_ops(chunks, ops, palette_f):
    """Extension ops on a layer's chunks [(Fitted, [clip polys, ...])] -> extra chunks (drawn under the layer).
       ("shift", src, (dx, dy), n, dst):  n successive translated copies of what meets src, clipped to dst
       ("affine", src, A 2x3, dst):       an affine copy
       ("mirror_y", src, axis_y, dst) / ("mirror_x", src, axis_x, dst)
       ("fill", polys, colour):           a flat fill
       Ops see the chunks produced by earlier ops, so they chain (mirror a log end, then shift it)."""
    out = []
    pool = list(chunks)
    for op in ops:
        kind = op[0]
        new = []
        if kind == "fill":
            _, polys, col = op
            cf = empty_like(palette_f)
            cf.fills = [F.Fill(col, [list(map(list, p)) for p in polys], -2, "ext", 0.0)]
            new.append((cf, []))
        else:
            keep = kind == "shift_keep"   # the copy keeps the layer's own clip (not moved with it)
            if kind in ("shift", "shift_keep"):
                _, src, (dx, dy), n, dst = op
                fns = [(lambda P, i=i: P + [dx * i, dy * i]) for i in range(1, n + 1)]
            elif kind == "affine":
                _, src, A, dst = op
                fns = [affine_fn(A)]
            elif kind == "mirror_y":
                _, src, ay, dst = op
                fns = [lambda P, ay=ay: np.c_[P[:, 0], 2 * ay - P[:, 1]]]
            elif kind == "mirror_x":
                _, src, ax, dst = op
                fns = [lambda P, ax=ax: np.c_[2 * ax - P[:, 0], P[:, 1]]]
            else:
                raise KeyError(kind)
            for f, clips in pool:
                sub = records_in(f, src)
                if not all_records(sub):
                    continue
                for fn in fns:
                    tc = clips if keep else [[np.asarray(fn(np.asarray(p, float))).tolist() for p in c] for c in clips]
                    moved_src = [np.asarray(fn(np.asarray(p, float))).tolist() for p in src]   # only what was in src
                    new.append((xform(sub, fn), tc + [moved_src, dst]))
        out += new
        pool += new
    return out


def build_layer(set_name: str, L: LayerSpec) -> Built:
    S = SPECS[set_name]
    f = part_fit(set_name)
    pm, names, zs = owner_map(set_name)
    t0 = time.perf_counter()
    draw = L.draw or (L.name,)
    sub = f.select(set(draw))
    if L.drop:
        sub = from_records(sub, [r for r in all_records(sub) if getattr(r, "color", "") not in L.drop])
    ext = L.extent
    if L.band is not None:
        y0b, y1b = L.band
        sub = from_records(sub, [r for r in all_records(sub) if y0b <= rec_centroid(r)[1] < y1b])
    info = {}
    chunks = []
    ids = colour_ids(f)
    cols = {v: k for k, v in ids.items()}
    nearer = np.isin(pm, [k for k, v in names.items() if zs[v] < L.z and v not in draw])
    Eext = poly_mask(ext) if ext else np.ones((PH, PW), bool)
    if L.complete == "flat":
        lbl = rasterise_fills(sub.fills, (PH, PW), ids=ids)
        lbl[~Eext] = -1
        D = lbl >= 0
        R = Eext & nearer & ~D
        comp = _flat_complete(sub.fills, R, lbl, cols, 0, 0)
        info["completed_px"] = int(R.sum())
        extra = []
        if L.lines:
            extra = _line_complete(sub, R | (Eext & nearer), D | rasterise_ink(sub, (PH, PW)), 0, 0)
        info["lines_added"] = len(extra)
        cf = empty_like(f)
        cf.fills = comp
        body = replace(sub, strokes=sub.strokes + extra)
        clip = [ext] if ext else []
        ext_chunks = _apply_ops([(cf, clip), (body, clip)], L.ops, f)
        chunks = [(cf, clip)] + ext_chunks + [(body, clip)]   # pattern copies sit over the flat completion
    elif L.complete in ("sky", "none"):
        if L.complete == "sky":   # stray bits of rope / yard ties that fell into the sky region would float off
            base, _ = _water_colours(sub)
            sub = replace(empty_like(f), fills=[r for r in sub.fills if r.color == base])
        clip = [ext] if ext else []
        chunks = _apply_ops([(sub, clip)], L.ops, f) + [(sub, clip)]
    elif L.complete == "sea":
        groups, sinfo = sea_chunks(set_name, L, sub)
        info.update(sinfo)
        x0, y0, x1, y1 = polys_bbox(L.extent)
        boxes = {}
        for g, ch in groups.items():
            bb = _layer_box(replace(L, extent=None), ch)
            boxes[g] = (x0, math.floor(bb[1]) - 2, x1, math.ceil(bb[3]) + 2)
        built = Built(L, [], (x0, y0, x1, y1), info)
        built.groups = groups
        built.boxes = boxes
        built.info["build_s"] = round(time.perf_counter() - t0, 2)
        return built
    built = Built(L, chunks, _layer_box(L, chunks), info)
    built.info["build_s"] = round(time.perf_counter() - t0, 2)
    return built


SEA_GROUPS = ("swell", "foam0", "foam1", "foam2")


def _water_colours(sub: F.Fitted):
    """(base colour, foam colours) of a water part: base = largest total fill area, foam = near-white fills."""
    area = {}
    for r in sub.fills:
        area[r.color] = area.get(r.color, 0.0) + r.area
    base = max(area, key=area.get)
    foam = tuple(c for c in area if sum(int(c[i:i + 2], 16) for i in (1, 3, 5)) > 3 * 225)
    return base, foam


def sea_chunks(set_name, L, sub, base_col=None, n_foam=3, seed=0, density_k=1.0):
    """Marks of one sea band, completed by cloning, split into drifting groups (swell, foam0..2).
    Returns ({group: [(Fitted, clips)]}, info). The band strip is horizontally periodic over its extent."""
    S = SPECS[set_name]
    f = part_fit(set_name)
    pm, names, zs = owner_map(set_name)
    water_parts = [k for k, v in names.items() if v in (L.draw or ())]
    whole = f.select(set(L.draw))
    base, foam = _water_colours(whole)
    base = base_col or base
    x0, y0, x1, y1 = (int(round(v)) for v in polys_bbox(L.extent))
    W, H = x1 - x0, y1 - y0
    def watery(c):  # blue, or near-white foam
        r_, g_, b_ = (int(c[i:i + 2], 16) for i in (1, 3, 5))
        return (b_ >= r_ and max(r_, g_, b_) > 90) or min(r_, g_, b_) > 212
    by0, by1 = L.band if L.band is not None else (-1e9, 1e9)
    tall = max(110.0, 1.6 * min(by1 - by0, 400.0))

    def is_big(r):   # a broad glow region spanning many rows: cut at the band rows instead of moving whole
        if not isinstance(r, F.Fill) or r.color == base:
            return False
        b_ = rec_bbox(r)
        return (b_[3] - b_[1]) > tall
    marks = [r for r in all_records(sub) if not (isinstance(r, F.Fill) and r.color == base and r.area > 1500)
             and watery(getattr(r, "color", "#000000")) and not is_big(r)
             and (S.horizon is None or rec_centroid(r)[1] > S.horizon)]
    bigs = [r for r in whole.fills if is_big(r) and watery(r.color)
            and rec_bbox(r)[1] < by1 and rec_bbox(r)[3] > by0]
    # special families (sparkles, wake): kept out of the general cloning
    fam = {}
    for sp in L.special:
        prefix, polys, pred = sp[0], sp[1], sp[2]
        inside = records_in(from_records(f, marks), polys)
        ids_in = {id(r) for r in all_records(inside)}
        fam[prefix] = [r for r in marks if id(r) in ids_in and pred(r)]
    special_ids = {id(r) for v in fam.values() for r in v}
    general = [r for r in marks if id(r) not in special_ids]
    # visible own area of this band inside the painting
    vis = np.zeros((H, W), bool)
    ia0, ia1 = max(0, x0), min(PW, x1)
    ja0, ja1 = max(0, y0), min(PH, y1)
    if ia1 > ia0 and ja1 > ja0:
        vis[ja0 - y0:ja1 - y0, ia0 - x0:ia1 - x0] = np.isin(pm[ja0:ja1, ia0:ia1], water_parts)
    R = ~vis
    # never complete where a FARTHER part shows through (the shark under the top-down water)
    farther = [k for k, v in names.items() if zs[v] > L.z and k not in water_parts]
    if farther and ia1 > ia0 and ja1 > ja0:
        R[ja0 - y0:ja1 - y0, ia0 - x0:ia1 - x0] &= ~np.isin(pm[ja0:ja1, ia0:ia1], farther)
    occ = np.zeros((H, W), bool)
    for r in marks:
        bx0, by0, bx1, by1 = rec_bbox(r)
        gx0, gy0, gx1, gy1 = int(bx0 - x0) - 2, int(by0 - y0) - 2, int(bx1 - x0) + 3, int(by1 - y0) + 3
        occ[max(0, gy0):max(0, gy1), max(0, gx0):max(0, gx1)] = True
    n_vis = max(1, int(vis.sum()))
    yh = S.horizon if L.horizon else None
    rng = np.random.default_rng(abs(seed + L.seed + int(y0)))
    ok = lambda r: True  # noqa: E731

    area = {}
    for r in whole.fills:
        area[r.color] = area.get(r.color, 0.0) + r.area
    tot = sum(area.values()) or 1.0
    water_cols = {c for c, a in area.items() if a / tot > 0.004 and watery(c)}

    def is_src(r):   # marks that may be cloned: the water's own flat shapes and dots, never stray ink / rope bits
        return (getattr(r, "color", "") in water_cols and isinstance(r, (F.Fill, F.Dot)) and r.color != base
                and getattr(r, "area", 0.0) <= L.max_src_area)
    src = [r for r in general if is_src(r)]
    # density measured on the visible area outside the special regions
    spec_mask = np.zeros((H, W), bool)
    for sp in L.special:
        spec_mask |= poly_mask(sp[1], (H, W), x0, y0)
    n_vis_gen = max(1, int((vis & ~spec_mask).sum()))
    dens = density_k * len(src) / n_vis_gen
    spacing = 1.0 / math.sqrt(max(dens, 1e-9))
    clones = _sea_like_clone(src, R & ~spec_mask, ok, rng, yh, dens, spacing * 0.35, x0, y0, period=W, avoid=occ)
    # special families: cloned only inside their own region (sparkles stay in the sun path)
    fam_clones = {}
    for sp in L.special:
        prefix, polys, pred, n_g, do_clone = sp
        fm = poly_mask(polys, (H, W), x0, y0)
        fs = [r for r in fam.get(prefix, []) if is_src(r)]
        nv = max(1, int((vis & fm).sum()))
        d2 = len(fs) / nv
        fam_clones[prefix] = (_sea_like_clone(fs, R & fm, ok, rng, yh, d2, 1.0 / math.sqrt(max(d2, 1e-9)) * 0.3, x0, y0,
                                              period=W, avoid=occ) if do_clone and fs else [])
    allm = general + clones
    for prefix in fam:
        allm = allm + fam[prefix] + fam_clones.get(prefix, [])
    fam_of = {}
    for prefix in fam:
        for r in fam[prefix] + fam_clones.get(prefix, []):
            fam_of[id(r)] = prefix
    # wrap: a mark crossing the strip's right / left edge is also drawn shifted by one period
    wrapped = []
    for r in allm:
        bx0, _, bx1, _ = rec_bbox(r)
        g = from_records(empty_like(f), [r])
        for cond, dx in ((bx1 > x1, -W), (bx0 < x0, W)):
            if cond:
                rr = all_records(translate(g, dx, 0))[0]
                if id(r) in fam_of:
                    fam_of[id(rr)] = fam_of[id(r)]
                wrapped.append(rr)
    allm += wrapped
    groups = {g: [] for g in SEA_GROUPS}
    nspec = {sp[0]: sp[3] for sp in L.special}
    for r in allm:
        col = getattr(r, "color", "")
        cx, cy = rec_centroid(r)
        hsh = int(hashlib.md5(f"{round(cx) % W}:{round(cy)}".encode()).hexdigest(), 16)
        if id(r) in fam_of:
            pre = fam_of[id(r)]
            if pre == "wake":   # wake segments by distance along the trail
                k = min(nspec[pre] - 1, int(max(0.0, cx - WAKE_X0) / WAKE_SEG))
            else:
                k = hsh % nspec[pre]
            groups.setdefault(f"{pre}{k}", []).append(r)
        elif col in foam:
            groups[f"foam{hsh % n_foam}"].append(r)
        else:
            groups["swell"].append(r)
    out = {g: [(from_records(f, v), [])] for g, v in groups.items() if v}
    if bigs and L.band is not None:   # static: the glow belongs to the light, not to the moving water
        out["glow"] = [(from_records(f, bigs), [[rect(x0, max(by0, y0), x1, min(by1, y1))]])]
    return out, {"marks": len(marks), "clones": len(clones), "density_per_100px2": round(dens * 1e4, 3),
                 "base": base, "foam": foam, "period": W,
                 "special": {k: (len(v), len(fam_clones.get(k, []))) for k, v in fam.items()}}


WAKE_X0, WAKE_SEG = 900.0, 110.0


def _draw_clipped(cv, f, clips):
    if not clips:
        F.draw(cv, f)
        return
    with cv.clipped(polys_d(clips[0])):
        _draw_clipped(cv, f, clips[1:])


def render_built(b: Built, name: str | None = None, scale: float | None = None, warp=None,
                 pivot=(PCX, PCY), box=None, chunks=None, pad=4.0) -> Sprite:
    s = b.spec.scale if scale is None else scale
    bx = box or b.box
    if pad > 0:   # whole painting px, so a scale-1 sprite lands pixel-aligned on the composite
        bx = (math.floor(bx[0]), math.floor(bx[1]), math.ceil(bx[2]), math.ceil(bx[3]))
    cv = Canvas(bx, scale=s, pad=pad)
    for f, clips in (b.chunks if chunks is None else chunks):
        g = xform(f, warp) if warp is not None else f
        _draw_clipped(cv, g, [([np.asarray(warp(np.asarray(p, float))) for p in c] if warp is not None else c)
                              for c in clips])
    sp = cv.sprite(name or f"fit_{b.spec.name}", pivot)
    sp.px_per_unit = s / K
    return sp


# ============================================================================ SET 1: the deck (set_deck.png)
# palette of the fitted deck painting
D_SKY, D_SEA, D_SEAL, D_FOAM = "#78befd", "#0150b3", "#5aade3", "#fef1dc"
D_CREAM, D_LILAC, D_GOLD, D_ORANGE = "#fee5c1", "#8d8dba", "#fdc276", "#f5a55f"
D_VIO, D_VIO2, D_BROWN, D_ROPE, D_TAN = "#635c8f", "#806889", "#99706a", "#fbd494", "#e4c19a"
D_WATER = (D_SKY, D_SEA, D_SEAL, D_FOAM)

D_HORIZON = 1076.5
D_FEET_Y = 1900.0          # painting y of the subject plane on the deck (the crate's front foot)
REXT = 160.0               # travel beyond the right edge for deck / cabin / rail
LEXT = 420.0               # beyond the left edge (the side log runs out of frame bottom-left)


def deck_z(y: float) -> float:
    """Depth of a point on the deck plane at painting row y (camera eye on the horizon): 0 at D_FEET_Y."""
    return 1000.0 * ((D_FEET_Y - D_HORIZON) / max(y - D_HORIZON, 1.0) - 1.0)


def _log_edge(y):          # outer edge of the side log (the raft's left edge), painting px
    return 262.0 - 0.703 * (y - 1500.0) - 14.0


D_CUT0 = [(-600, 1466), (1700, 1466)]
D_CUT1 = [(-600, 1700), (170, 1700), (290, 1634), (1700, 1634)]
D_CUT2 = [(-600, 1880), (90, 1880), (200, 1830), (1700, 1830)]
D_CUT3 = [(-600, 2032), (1700, 2032)]
D_CUT4 = [(-600, 2476), (1700, 2476)]
D_RAIL_TOP = [(-600, 2366), (60, 2366), (65, 2340), (160, 2340), (165, 2366), (395, 2366), (400, 2340), (465, 2340),
              (470, 2366), (770, 2366), (775, 2338), (865, 2338), (870, 2368), (1180, 2372), (1185, 2340),
              (1275, 2340), (1280, 2374), (1700, 2374)]
D_LOG_C = [(172.0, 2650.0), (515.0, 2650.0), (905.0, 2660.0), (1335.0, 2655.0)]   # ring centres of the log ends
D_GAPS = [352.0, 742.0, 1158.0]                                                      # dark gaps between them
LOG_STEP = 392.0
LOG_STEP_L, LOG_STEP_R = 345.0, 410.0


def _lower(poly, y0):
    return [(x, max(y, y0)) for x, y in poly]


def _deck_strip(top, bot, right=PW + REXT):
    return strip(top, bot, _log_edge, right)


def _deck_spec() -> SetSpec:
    xr = PW + REXT
    lantern = [(946, 1310), (958, 1250), (998, 1214), (1040, 1214), (1064, 1250), (1072, 1310), (1070, 1466), (950, 1466)]
    rail_own = [strip(D_RAIL_TOP, [(-600, 2462), (1700, 2462)])]
    crate = [(858, 1597), (1102, 1592), (1217, 1645), (1218, 1918), (925, 1921), (858, 1882)]
    cabin = [(826, 1214), (868, 1150), (1000, 1058), (1200, 950), (1360, 862), (1520, 772), (1530, 772), (1530, 2122),
             (1214, 1897), (1213, 1650), (1140, 1600), (1030, 1600), (1028, 1240), (944, 1240), (936, 1196)]
    ropes = [band([(420, 392), (250, 880), (125, 1344), (75, 1650)], 15, 18),
             band([(338, 1004), (190, 1344), (100, 1650)], 15, 18),
             rect(22, 1626, 142, 1740), band([(70, 1720), (8, 1810)], 16),
             band([(718, 944), (650, 1250), (598, 1505), (586, 1590)], 13, 16), rect(538, 1556, 628, 1650),
             band([(1276, 688), (1378, 884)], 13),
             band([(800, 1566), (955, 1232)], 13)]
    poles = [band([(987, 6), (897, 400), (822, 800), (760, 1200), (735, 1400), (740, 1664)], 36, 56),
             band([(1038, 4), (1008, 400), (1012, 800), (1028, 1070)], 38, 38),
             [(922, 112), (1066, 112), (1066, 304), (900, 304)], band([(862, 262), (952, 186)], 14)]
    aframe = [[(556, 1378), (874, 1378), (874, 1600), (866, 1668), (548, 1668), (548, 1590)]]
    sail = [[(362, 362), (1500, 118), (1512, 158), (1450, 205), (1300, 600), (1282, 958), (1000, 952), (700, 950),
             (330, 1036), (322, 1000), (418, 418)]]
    owners = [
        ("lantern", 185.0, Own([lantern], excl=(D_SKY, D_SEA, D_SEAL, D_VIO, D_VIO2, D_LILAC))),
        ("log_ends", -430.0, Own([rect(-10, 2452, 1530, 2700)])),
        ("front_rail", -400.0, Own(rail_own)),
        ("crate", -12.0, Own([crate])),
        ("cabin", 200.0, Own([cabin], excl=D_WATER)),
        ("rigging", 380.0, Own(ropes, excl=D_WATER + (D_CREAM, D_LILAC))),
        ("mast", 420.0, [Own(poles, excl=D_WATER + (D_CREAM, D_LILAC)),
                         Own(aframe, excl=D_WATER + (D_GOLD, D_VIO))]),
        ("sail", 470.0, Own(sail, excl=D_WATER)),
        ("deck_n2", -250.0, Own([_deck_strip(D_CUT3, D_CUT4, PW + 10)], excl=D_WATER)),
        ("deck_n1", 15.0, Own([_deck_strip(D_CUT2, D_CUT3, PW + 10)], excl=D_WATER)),
        ("deck_mid", 250.0, Own([_deck_strip(D_CUT1, D_CUT2, PW + 10)], excl=D_WATER)),
        ("deck_far", 560.0, Own([_deck_strip(D_CUT0, D_CUT1, PW + 10)], excl=D_WATER)),
        ("cloud_1", 25000.0, Own([rect(-10, 150, 562, 336)], excl=(D_SKY,))),
        ("cloud_2", 20000.0, Own([rect(1288, 545, 1530, 640)], excl=(D_SKY,))),
        ("sky", 40000.0, Own([rect(-10, -10, 1530, 1082)], excl=(D_SEA, D_SEAL))),
        ("sea", 1e6, Own([rect(-10, 1060, 1530, 2700)])),
    ]
    deck_parts = ("deck_far", "deck_mid", "deck_n1", "deck_n2")
    m = 150.0
    # extension beyond the edges: right = shifted copies of the last 170 px; left = the side log continued along
    # its own axis (it runs out of frame bottom-left)
    right_copy = ("shift", [rect(PW - 170, 1400, PW, 2560)], (170, 0), 1, [rect(PW - 2, 1400, xr + 4, 2560)])
    log_axis = (-270.0, 384.0)    # one quad-height step along the side log's own axis (its outer edge slope)
    left_copy = ("shift_keep", [[(257, 1478), (517, 1478), (247, 1862), (-12, 1862)]], log_axis, 3,
                 [[(-700, 1700), (0, 1700), (0, 2600), (-700, 2600)]])
    deck_layers = []
    for nm, z, top, bot in (("deck_far", 560.0, D_CUT0, shift_line(D_CUT1, m)),
                            ("deck_mid", 250.0, D_CUT1, shift_line(D_CUT2, m)),
                            ("deck_n1", 15.0, D_CUT2, shift_line(D_CUT3, m)),
                            ("deck_n2", -250.0, D_CUT3, shift_line(D_CUT4, 40))):
        ext = [_deck_strip(shift_line(top, -5), bot, xr)]
        deck_layers.append(LayerSpec(nm, z, deck_parts, ext, "flat", True, [right_copy, left_copy], 1.0,
                                     open_edges="r" + ("l" if nm == "deck_n2" else "")))
    # log ends: columns between the dark gaps; each completed below the frame by mirroring about its ring
    # centre, plus one more log end cloned on each side
    cols_x = [-20.0] + D_GAPS + [PW + 20.0]
    log_ops = []
    for k, (cx, cy) in enumerate(D_LOG_C):
        xa, xb = cols_x[k], cols_x[k + 1]
        log_ops.append(("mirror_y", [rect(xa, 2 * cy - PH - 260, xb, PH)], cy, [rect(xa, PH - 3, xb, 2 * cy - 2440)]))
    log_ops += [("fill", [rect(-40, 2448, 16, 2900), rect(PW - 4, 2448, PW + 44, 2900)], "#2c2a44"),
                ("shift", [rect(-20, 2440, D_GAPS[0], 3000)], (-LOG_STEP_L, 0), 1, [rect(-LOG_STEP_L - 30, 2440, -14, 3000)]),
                ("shift", [rect(D_GAPS[-1], 2440, PW + 20, 3000)], (LOG_STEP_R, 0), 1, [rect(PW + 36, 2440, PW + LOG_STEP_R, 3000)])]
    log_ext = [rect(-LOG_STEP_L - 30, 2446, PW + LOG_STEP_R, 2900)]
    rail_ext = [strip(shift_line(D_RAIL_TOP, -8), [(-600, 2470), (2000, 2470)], None, 2000.0)]
    rail_ops = [("shift", [rect(0, 2320, LOG_STEP, 2480)], (-LOG_STEP, 0), 1, [rect(-LOG_STEP - 5, 2300, 0, 2490)]),
                ("shift", [rect(PW - LOG_STEP, 2320, PW, 2480)], (LOG_STEP, 0), 1, [rect(PW, 2300, PW + LOG_STEP + 5, 2490)])]
    cabin_ext = [[(826, 1214), (868, 1150), (1000, 1058), (1200, 950), (1360, 862), (1520, 772), (xr, 690),
                  (xr, 2240), (1520, 2160), (1214, 1940), (1213, 1650), (1140, 1612), (1028, 1612), (1028, 1240),
                  (944, 1240), (936, 1196)]]
    cabin_ops = []
    for i in (1, 2):   # the last 82 px of plain wall (no window) twice, taller toward the camera; the roof along its slope
        cabin_ops += [("affine", [rect(PW - 84, 700, PW, 1190)], [[1, 0, 82 * i], [0, 1, -44 * i]],
                       [rect(PW - 2 + 82 * (i - 1), 560, PW + 82 * i + 1, 1196)]),
                      ("affine", [rect(PW - 84, 1150, PW, 2200)], [[1, 0, 82 * i], [0, 1 + 0.07 * i, -0.07 * i * 1180]],
                       [rect(PW - 2 + 82 * (i - 1), 1170, PW + 82 * i + 1, 2280)])]
    sail_ext = sail
    mast_ext = poles + aframe
    sea_bands = [(1072, 1128, 12000.0), (1128, 1200, 7600.0), (1200, 1290, 3800.0), (1290, 1400, 2050.0),
                 (1400, 1530, 1120.0), (1530, 3000, 640.0)]
    # the sky runs on well below the horizon (behind the sea) so a high camera never opens a gap between them
    layers = [LayerSpec("sky", 40000.0, ("sky",), [rect(-2600, -2400, PW + 2600, 2000)], "sky", scale=0.25,
                        ops=[("fill", [rect(-2600, -2400, PW + 2600, 2000)], D_SKY)], open_edges="lrt"),
              LayerSpec("cloud_1", 25000.0, ("cloud_1",), [rect(-10, 150, 562, 336)], "none", scale=1.0),
              LayerSpec("cloud_2", 20000.0, ("cloud_2",), [rect(1288, 545, 1760, 640)], "none",
                        ops=[("mirror_x", [rect(1300, 540, PW, 645)], PW - 1, [rect(PW - 1, 540, 1760, 645)])], scale=1.0)]
    layers.append(LayerSpec("sea_base", 13000.0, ("sea_base",), [rect(-2600, D_HORIZON - 0.5, PW + 2600, 3400)], "none",
                            ops=[("fill", [rect(-2600, D_HORIZON - 0.5, PW + 2600, 3400)], D_SEA)], scale=0.25,
                            open_edges="lrb"))
    for i, (y0, y1, z) in enumerate(sea_bands):
        layers.append(LayerSpec(f"sea_{i + 1}", z, ("sea",), [rect(-1200, max(y0, D_HORIZON + 3), PW + 1200, y1)], "sea",
                                band=(y0 if i else 0, y1), scale=1.0, open_edges="lr"))
    layers += [LayerSpec("sail", 470.0, ("sail",), sail_ext, "flat", True, scale=1.0),
               LayerSpec("mast", 420.0, ("mast",), mast_ext, "flat", False, scale=1.0),
               LayerSpec("rigging", 380.0, ("rigging",), ropes, "flat", False, scale=1.0),
               *deck_layers[:2],
               LayerSpec("cabin", 200.0, ("cabin",), cabin_ext, "flat", True, cabin_ops, 1.0, open_edges="r"),
               LayerSpec("lantern", 185.0, ("lantern",), [lantern], "none", scale=1.5),
               *deck_layers[2:3],
               LayerSpec("crate", -12.0, ("crate",), [crate], "none", scale=1.0),
               deck_layers[3],
               LayerSpec("front_rail", -400.0, ("front_rail",), rail_ext, "flat", False, rail_ops, 1.0, open_edges="lr"),
               LayerSpec("log_ends", -430.0, ("log_ends",), log_ext, "flat", False, log_ops, 1.0, open_edges="lrb")]
    return SetSpec("deck", "set_deck.png", owners, layers, D_HORIZON)


SPECS: dict[str, SetSpec] = {}
SPECS["deck"] = _deck_spec()


# ============================================================================ runtime: built layers, sprites, placing

@lru_cache(maxsize=None)
def built(set_name: str) -> dict:
    return {L.name: build_layer(set_name, L) for L in SPECS[set_name].layers}


def spec_of(set_name: str, layer: str) -> LayerSpec:
    return next(L for L in SPECS[set_name].layers if L.name == layer)


@lru_cache(maxsize=None)
def sprite(set_name: str, layer: str, group: str | None = None, state: int = 0) -> Sprite:
    """The rest sprite of a layer (or of one drift group of a sea band; or a warp state for animated layers)."""
    b = built(set_name)[layer]
    warp, pivot = None, (PCX, PCY)
    hook = ANIM.get((set_name, layer))
    if hook is not None and "warp" in hook and state:
        warp = hook["warp"](state)
    if hook is not None and "pivot" in hook:
        pivot = hook["pivot"]
    if group is not None:
        return render_built(b, f"{set_name}_{layer}_{group}", box=b.boxes[group], chunks=b.groups[group], pad=0.0)
    box = b.box
    if hook is not None and "box_pad" in hook:
        p = hook["box_pad"]
        box = (box[0] - p, box[1] - p, box[2] + p, box[3] + p)
    return render_built(b, f"{set_name}_{layer}_{state}", warp=warp, pivot=pivot, box=box)


ANIM: dict = {}   # (set, layer) -> {"warp": fn(state) -> point map, "pivot": painting px, "states": n}


def wpos(X, Y):
    x, y = to_world(X, Y)
    return float(x), float(y)


def _visible(p: Placed, cam: Camera | None, margin=40.0) -> bool:
    if cam is None or p.fixed:
        return True
    from toon.stage.compose import screen_box
    b = screen_box(p, cam)
    if b is None:
        return False
    return b[2] > -margin and b[0] < WIDTH + margin and b[3] > -margin and b[1] < HEIGHT + margin


def cull(placed, cam):
    return [p for p in placed if _visible(p, cam)]


def _place(set_name, layer, t=0.0, dx=0.0, dy=0.0, state=0, tag=None, **kw) -> Placed:
    L = spec_of(set_name, layer)
    hook = ANIM.get((set_name, layer), {})
    sp = sprite(set_name, layer, None, state)
    px, py = hook.get("pivot", (PCX, PCY))
    x, y = wpos(px, py)
    return Placed(sp, x + dx, y + dy, L.z, tag=tag or f"set:{layer}", **kw)


def sea_band_placed(set_name, layer, t, cam, speed_px, foam_period=3.4, phase=0.0, bob_px=1.0, rest=False,
                    foam_speed_k=1.25):
    """Drifting, wrapping copies of each group of a sea band. speed_px: painting px per second (+ = right)."""
    L = spec_of(set_name, layer)
    b = built(set_name)[layer]
    x0, _, x1, _ = polys_bbox(L.extent)
    period_w = (x1 - x0) * K
    out = []
    for g in b.groups:
        sp = sprite(set_name, layer, g)
        if g == "glow":
            out.append(Placed(sp, 0.0, 0.0, L.z, tag=f"set:{layer}:{g}"))
            continue
        if rest:
            off, op, by = 0.0, 1.0, 0.0
        else:
            v = speed_px * (foam_speed_k if g.startswith("foam") else 1.0)
            off = (v * t * K) % period_w
            by = bob_px * K * math.sin(2 * math.pi * (t / 4.1 + phase))
            op = 1.0
            if g.startswith("foam"):
                k = int(g[-1])
                u = 0.5 + 0.5 * math.cos(2 * math.pi * (t / foam_period + k / 3.0 + phase))
                op = 0.12 + 0.88 * u ** 0.8
        for k in (-1, 0, 1):   # sprite pivot = painting centre, so the rest copy sits at world (0, 0)
            p = Placed(sp, off + k * period_w, by, L.z, opacity=op, tag=f"set:{layer}:{g}")
            out.append(p)
    return out


# ============================================================================ deck: life

SAIL_STATES = 8
SAIL_PERIOD = 3.2
LANTERN_PIVOT = (1020.0, 1214.0)


def _sail_uv(P):
    x, y = P[:, 0], P[:, 1]
    yard = 385.0 + (x - 370.0) * (135.0 - 385.0) / (1505.0 - 370.0)
    foot = 1010.0 + (x - 340.0) * (950.0 - 1010.0) / (1250.0 - 340.0)
    u = np.clip((x - 340.0) / (1440.0 - 340.0), 0.0, 1.0)
    v = np.clip((y - yard) / np.maximum(foot - yard, 1.0), 0.0, 1.0)
    return u, v


def sail_warp(state: int):
    """Breathing: the cloth fills and eases (a bulge growing toward the foot, zero along the yard and at the
    tack), with a small travelling flutter along the foot. state 0 = the fitted shape."""
    ph = 2 * math.pi * state / SAIL_STATES

    def fn(P):
        P = np.asarray(P, float)
        u, v = _sail_uv(P)
        bulge = np.sin(np.pi * np.clip(u * 1.1, 0, 1)) * v ** 1.3
        a = math.sin(ph)
        flutter = np.sin(2 * np.pi * (2.0 * u) - 2 * ph) * v ** 4 * np.sin(np.pi * u)
        dx = 9.0 * a * bulge + 1.5 * flutter
        dy = 5.0 * a * bulge - 3.0 * flutter
        return P + np.c_[dx, dy]
    return fn


ANIM[("deck", "sail")] = {"warp": sail_warp, "states": SAIL_STATES, "box_pad": 14.0}
ANIM[("deck", "lantern")] = {"pivot": LANTERN_PIVOT}

DECK_SEA_SPEED = 26.0     # painting px / s of the swell at the subject plane's row (farther rows slower)


def deck(t: float, cam: Camera | None = None, rest: bool = False, surge_t0: float | None = 4.0,
         wind: float = 1.0) -> list[Placed]:
    """Every deck layer posed at time t (s). rest=True gives the painting's own arrangement (no motion).
    surge_t0: start time of the water surge between the log ends (None = no surge)."""
    S = "deck"
    out: list[Placed] = []
    out.append(_place(S, "sky"))
    for nm, v in (("cloud_1", 7.0), ("cloud_2", 10.0)):
        out.append(_place(S, nm, dx=0.0 if rest else v * t))
    out.append(_place(S, "sea_base"))
    for i in range(1, 7):
        L = spec_of(S, f"sea_{i}")
        b = L.band
        yc = 0.5 * (max(b[0], D_HORIZON) + min(b[1], 1700))
        sp = DECK_SEA_SPEED * wind * (yc - D_HORIZON) / (D_FEET_Y - D_HORIZON)
        out += sea_band_placed(S, f"sea_{i}", t, cam, sp, foam_period=3.0 + 0.37 * i, phase=0.21 * i,
                               bob_px=0.4 + 0.5 * i, rest=rest)
    st = 0 if rest else int(round((t * 12.0) / (SAIL_PERIOD * 12.0) * SAIL_STATES)) % SAIL_STATES  # on twos
    out.append(_place(S, "sail", state=st))
    for nm in ("mast", "rigging", "deck_far", "deck_mid", "cabin"):
        out.append(_place(S, nm))
    rot = 0.0 if rest else 5.5 * math.sin(2 * math.pi * t / 2.4) + 1.2 * math.sin(2 * math.pi * t / 0.95 + 1.3)
    out.append(_place(S, "lantern", rotation=rot, tag="prop:lantern"))
    for nm in ("deck_n1", "crate", "deck_n2", "front_rail", "log_ends"):
        out.append(_place(S, nm))
    if surge_t0 is not None and not rest:
        out += surge_placed(t - surge_t0)
    return cull(out, cam)


# ---------------------------------------------------------------------------- the surge between the log ends

SURGE_DUR = 1.9
SURGE_STATES = 20
D_LOG_E = [(172, 2650, 165, 198), (533, 2655, 178, 200), (942, 2662, 208, 205), (1350, 2660, 170, 205)]
SURGE_LINE = "#0a3584"      # the sea's own line colour (the fitted cobalt darkened ~35 %)


def _surge_shape(state: int, front: bool) -> Sprite:
    """One drawing of the surge (painting px, drawn with the ink kit): water climbing the wedge between two log
    ends, a foam crown bursting over the rail, spray, then foam left on the rail top and running back."""
    u = state / (SURGE_STATES - 1)
    rise = min(1.0, u / 0.28) ** 0.7 if u < 0.62 else max(0.0, 1.0 - (u - 0.62) / 0.38) ** 1.4
    cv = Canvas((-80, 2000, PW + 80, PH + 260), scale=1.0, pad=0)
    rng = np.random.default_rng(7)
    for gi, gx in enumerate(D_GAPS):
        g_rng = np.random.default_rng(100 + gi)
        k = 1.0 - 0.18 * gi
        if not front:
            # water body squeezing up the dark slit between two log ends (clipped to the fitted slit shape)
            top = 2700 - (2700 - 2440) * rise
            if rise > 0.02:
                clip = polys_d(_gap_wedges()[gi])
                xs = np.linspace(gx - 90, gx + 90, 14)
                crest = top + 10 * np.sin(xs / 17.0 + 6 * u + gi) * rise
                body = np.vstack([np.c_[xs, crest], [[gx + 90, PH + 200], [gx - 90, PH + 200]]])
                with cv.clipped(clip):
                    cv.fill(ink.path_d(body), D_SEA)
                    for xx in (gx - 9, gx + 7):
                        cv.fill(ink.stroke([(xx, PH), (xx + 2, crest.mean() + 30)], 4.0, g_rng, taper=(0.3, 0.5), wobble=0.6), D_SEAL)
                    foam = ink.blob(np.vstack([np.c_[xs, crest - 8], np.c_[xs[::-1], crest[::-1] + 22]]), g_rng, 3.0, 2.0, 14.0)
                    cv.fill(ink.path_d(foam), D_FOAM)
        else:
            # crown over the rail: a fan of foam tongues, spray drops, foam left lying on the rail
            if 0.08 < u < 0.75:
                cu = (u - 0.08) / 0.67
                h = 300 * k * math.sin(math.pi * min(1.0, cu * 1.25)) ** 0.8
                for j, ang in enumerate((-30, -11, 7, 27)):
                    a = math.radians(ang + 8 * math.sin(gi + j))
                    L_ = h * (0.75 + 0.35 * ((j * 7 + gi) % 3) / 2)
                    base = np.array([gx + 8 * (j - 1.5), 2452.0])
                    tip = base + L_ * np.array([math.sin(a), -math.cos(a)])
                    wdt = 30 * k * (1 - 0.45 * cu)
                    nrm = np.array([math.cos(a), math.sin(a)])
                    pts = [base - nrm * wdt * 0.7, base + (tip - base) * 0.5 - nrm * wdt, base + (tip - base) * 0.85 - nrm * wdt * 0.55,
                           tip, base + (tip - base) * 0.85 + nrm * wdt * 0.55, base + (tip - base) * 0.5 + nrm * wdt,
                           base + nrm * wdt * 0.7]
                    C = ink.blob(pts, g_rng, 1.6, 2.0, 34.0)
                    cv.fill(ink.path_d(C), D_SEAL if cu < 0.55 else D_FOAM)
                    # foam on the leading part of the tongue
                    fpts = [base + (tip - base) * 0.45 - nrm * wdt * 0.8, base + (tip - base) * 0.8 - nrm * wdt * 0.5, tip,
                            base + (tip - base) * 0.8 + nrm * wdt * 0.5, base + (tip - base) * 0.45 + nrm * wdt * 0.8,
                            base + (tip - base) * 0.6]
                    Cf = ink.blob(fpts, g_rng, 2.2, 2.0, 16.0)
                    cv.fill(ink.path_d(Cf), D_FOAM)
                    cv.ink(ink.stroke(np.vstack([C, C[:1]]), 2.2, g_rng, taper=(0, 0), wobble=0.3), 2.2, color=SURGE_LINE, opacity=1.0)
            # spray drops: ballistic from the crown, falling back
            if 0.12 < u < 0.95:
                tt = (u - 0.12) * SURGE_DUR
                for d in range(14):
                    dr = np.random.default_rng(1000 + gi * 50 + d)
                    vx = dr.uniform(-160, 160)
                    vy = -dr.uniform(380, 640) * k
                    x = gx + vx * tt
                    y = 2440 + vy * tt + 0.5 * 1500 * tt * tt
                    rr = dr.uniform(4, 10) * max(0.25, 1 - tt / 1.4)
                    if y < 2480:
                        cv.fill(ink.path_d(ink.arc(x, y, rr, rr * 1.15, 0, 360, 12)[:-1]), D_FOAM)
                        cv.ink(ink.stroke(ink.arc(x, y, rr, rr * 1.15, 0, 360, 12), 1.4, dr, taper=(0, 0), wobble=0),
                               1.4, color=SURGE_LINE, opacity=1.0)
            # foam left on the rail top, draining back
            if u > 0.3:
                fu = (u - 0.3) / 0.7
                for j in range(5):
                    dr = np.random.default_rng(3000 + gi * 20 + j)
                    cx = gx + dr.uniform(-130, 130)
                    cy = 2372 + dr.uniform(-6, 30) + 30 * fu
                    rx = dr.uniform(24, 46) * (1 - 0.6 * fu)
                    ry = rx * 0.32
                    C = ink.blob(ellipse(cx, cy, rx, ry, 12), dr, 2.0, 2.0, 12.0)
                    cv.fill(ink.path_d(C), D_FOAM, opacity=max(0.0, 1 - fu ** 1.5))
    sp = cv.sprite(f"surge_{'f' if front else 'b'}{state}", (PCX, PCY))
    sp.px_per_unit = 1.0 / K
    return sp


def _gap_wedges():
    """The dark slits between the log ends (hand-traced over the painting, painting px)."""
    return [[[(330, 2450), (376, 2450), (368, 2520), (360, 2600), (356, 2700), (338, 2700), (336, 2600), (333, 2520)]],
            [[(714, 2450), (770, 2450), (758, 2530), (750, 2700), (732, 2700), (727, 2530)]],
            [[(1126, 2450), (1188, 2450), (1174, 2540), (1162, 2700), (1144, 2700), (1138, 2540)]]]


@lru_cache(maxsize=None)
def surge_sprite(state: int, front: bool) -> Sprite:
    return _surge_shape(state, front)


def surge_placed(dt: float) -> list[Placed]:
    """The surge at dt seconds after it starts (nothing before 0 or after SURGE_DUR)."""
    if dt < 0 or dt > SURGE_DUR:
        return []
    st = min(SURGE_STATES - 1, int(dt / SURGE_DUR * (SURGE_STATES - 1) + 0.5))
    return [Placed(surge_sprite(st, False), 0.0, 0.0, -440.0, tag="fx:surge"),
            Placed(surge_sprite(st, True), 0.0, 0.0, -460.0, tag="fx:surge_spray")]


# ============================================================================ SET 2: the wide sea (wide_sea.png)
W_SKY, W_SEA, W_SWELL, W_LIGHT, W_WHITE = "#83bcfc", "#104ebe", "#2160ca", "#3a7ee1", "#fbeee7"
W_LILAC, W_CREAM = "#cebfed", "#feedc2"
W_WATER = (W_SEA, W_SWELL, W_LIGHT)
W_HORIZON = 731.0
W_RAFT_Y = 1548.0               # the raft's waterline: the subject plane of the wide
W_RAFT_PIVOT = (712.0, 1548.0)
W_SUN_PATH = [(676, W_HORIZON), (784, W_HORIZON), (1010, 1300), (1075, 2720), (405, 2720), (455, 1300)]
W_WAKE = [[(880, 1528), (1000, 1536), (1180, 1600), (1335, 1648), (1340, 1730), (1180, 1690), (990, 1630), (880, 1600)],
          [(515, 1532), (890, 1532), (890, 1610), (515, 1610)]]
W_CLOUDS = [("cloud_1", (-10, 14, 812, 376), 30000.0), ("cloud_2", (850, 322, 1530, 590), 26000.0),
            ("cloud_3", (-10, 558, 402, 660), 34000.0), ("cloud_4", (228, 645, 628, 706), 40000.0),
            ("cloud_5", (640, 618, 812, 660), 42000.0), ("cloud_6", (842, 675, 1004, 710), 46000.0),
            ("cloud_7", (1084, 612, 1512, 694), 38000.0)]
# gulls: box, body centre, wingtip -> wingtip axis, z, flight speed (world u/s, + = right)
W_GULLS = [("gull_1", (1170, 136, 1410, 282), (1290, 205), ((1185, 268), (1398, 150)), -150.0, -62.0),
           ("gull_2", (975, 336, 1104, 394), (1040, 366), ((984, 357), (1094, 384)), 700.0, -30.0),
           ("gull_3", (285, 420, 428, 500), (360, 468), ((296, 434), (421, 485)), 260.0, 40.0)]


def wide_z(y: float) -> float:
    return 1000.0 * ((W_RAFT_Y - W_HORIZON) / max(y - W_HORIZON, 1.0) - 1.0)


def _is_sparkle(r):
    if isinstance(r, F.Dot):
        return True
    return isinstance(r, F.Fill) and r.color == W_WHITE and r.area < 700


def _is_wake(r):
    return getattr(r, "color", "") in (W_WHITE, W_LIGHT)


def _wide_spec() -> SetSpec:
    raft_up = [(578, 1142), (726, 1122), (752, 1122), (890, 1140), (886, 1176), (862, 1180), (858, 1360), (872, 1372),
               (906, 1352), (912, 1372), (904, 1420), (884, 1452), (948, 1508), (972, 1556), (956, 1572), (928, 1566),
               (896, 1500), (884, 1500), (876, 1490), (548, 1490), (558, 1470), (604, 1458), (604, 1418), (540, 1418),
               (536, 1384), (570, 1366), (566, 1180), (580, 1176)]
    raft_low = [(542, 1486), (878, 1486), (880, 1552), (546, 1554)]
    owners = [(nm, z, Own([rect(*bx)], excl=(W_SKY,))) for nm, bx, c, ax, z, v in W_GULLS]
    owners += [("raft", 0.0, [Own([raft_up], excl_px=W_WATER, fill_holes=True),
                              Own([raft_low], excl_px=W_WATER + (W_WHITE,), fill_holes=True)])]
    owners += [(nm, z, Own([rect(*bx)], excl=(W_SKY,))) for nm, bx, z in W_CLOUDS]
    owners += [("sky", 60000.0, Own([rect(-10, -10, 1530, W_HORIZON + 1)], excl=W_WATER)),
               ("sea", 1e6, Own([rect(-10, W_HORIZON - 4, 1530, 2700)]))]
    layers = [LayerSpec("sky", 60000.0, ("sky",), [rect(-3000, -2600, PW + 3000, 1600)], "sky", scale=0.25,
                        ops=[("fill", [rect(-3000, -2600, PW + 3000, 1600)], W_SKY)], open_edges="lrt")]
    for nm, (x0, y0, x1, y1), z in W_CLOUDS:
        ops, ext = [], [rect(x0, y0, x1, y1)]
        if x0 < 0:      # cut by the left edge: continue it with a mirrored lobe
            ops = [("mirror_x", [rect(0, y0, 260, y1)], 1.0, [rect(-259, y0 - 5, 1.5, y1 + 5)])]
            ext = [rect(-260, y0 - 5, x1, y1 + 5)]
        if x1 > PW:
            ops = [("mirror_x", [rect(PW - 260, y0, PW, y1)], PW - 1.0, [rect(PW - 1.5, y0 - 5, PW + 259, y1 + 5)])]
            ext = [rect(x0, y0 - 5, PW + 260, y1 + 5)]
        layers.append(LayerSpec(nm, z, (nm,), ext, "none", ops=ops, scale=0.8))
    layers.append(LayerSpec("sea_base", 20000.0, ("sea_base",), [rect(-3000, W_HORIZON - 0.5, PW + 3000, 3800)], "none",
                            ops=[("fill", [rect(-3000, W_HORIZON - 0.5, PW + 3000, 3800)], W_SEA)], scale=0.25,
                            open_edges="lrb"))
    bands = [(0, 790, 14000.0), (790, 880, 6600.0), (880, 1000, 2830.0), (1000, 1150, 1340.0), (1150, 1350, 560.0),
             (1350, 1600, 90.0), (1600, 1900, -205.0), (1900, 2250, -397.0), (2250, 3000, -534.0)]
    for i, (y0, y1, z) in enumerate(bands):
        special = (("spark", [W_SUN_PATH], _is_sparkle, 4, True),)
        if y0 <= 1650 and y1 >= 1530:
            special = (("wake", W_WAKE, _is_wake, 4, False),) + special
        ext_y1 = y1 if i < len(bands) - 1 else 3500
        layers.append(LayerSpec(f"sea_{i + 1}", z, ("sea",), [rect(-1400, max(y0, W_HORIZON + 1), PW + 1400, ext_y1)],
                                "sea", band=(y0, y1), special=special, scale=1.0,
                                open_edges="lrb" if i == len(bands) - 1 else "lr"))
    layers.append(LayerSpec("raft", 0.0, ("raft",), [raft_up, raft_low], "flat", False, scale=2.0))
    for nm, bx, c, ax, z, v in W_GULLS:
        layers.append(LayerSpec(nm, z, (nm,), None, "none", scale=1.5))
    return SetSpec("wide", "wide_sea.png", owners, layers, W_HORIZON)


SPECS["wide"] = _wide_spec()


# ============================================================================ SET 3: from above (topdown_shadow.png)
T_SEA, T_SHARK, T_SPOT, T_WHITE = "#0150bf", "#1252ac", "#3e72b5", "#f3e6d8"
T_LOG, T_SHIRT, T_SKIN = "#fdcd79", "#e4a2d0", "#fb8366"
T_SHARK_AXIS = ((380.0, 230.0), (1290.0, 1790.0))      # head -> tail tip (painting px)
T_GULLS = [("gull_1", (1100, 40, 1460, 500), (1250, 280), ((1430, 59), (1130, 476)), -300.0),
           ("gull_2", (40, 1130, 380, 1500), (230, 1320), ((68, 1150), (360, 1480)), -260.0)]
T_GULL_POLY = {"gull_1": [(1440, 45), (1452, 90), (1362, 230), (1376, 250), (1382, 322), (1320, 334), (1252, 322),
                          (1182, 420), (1136, 492), (1108, 472), (1150, 332), (1160, 302), (1118, 292), (1150, 258),
                          (1220, 230), (1300, 150), (1400, 48)],
               "gull_2": [(55, 1140), (110, 1150), (200, 1230), (245, 1285), (300, 1266), (318, 1300), (282, 1332),
                          (332, 1390), (372, 1492), (340, 1494), (290, 1422), (230, 1388), (180, 1402), (128, 1382),
                          (160, 1340), (175, 1300), (130, 1232), (58, 1176)]}


def _topdown_spec() -> SetSpec:
    captain = [(400, 1960), (450, 1880), (560, 1852), (700, 1858), (800, 1886), (870, 1886), (990, 1916), (1100, 1990),
               (1066, 2050), (1046, 2150), (986, 2200), (900, 2226), (958, 2258), (984, 2318), (990, 2450), (985, 2600),
               (975, 2700), (236, 2700), (206, 2500), (220, 2420), (262, 2360), (340, 2300), (414, 2250), (404, 2150),
               (376, 2100)]
    raft = [(-10, 1690), (110, 1730), (226, 1814), (346, 1872), (476, 1952), (476, 2290), (1000, 2250), (1110, 2284),
            (1236, 2330), (1250, 2700), (-10, 2700)]
    foam = [[(-10, 1612), (130, 1650), (270, 1752), (410, 1822), (536, 1896), (476, 1996), (330, 1936), (196, 1880),
             (86, 1806), (-10, 1776)],
            [(930, 2150), (1110, 2196), (1262, 2286), (1304, 2450), (1294, 2700), (1196, 2700), (1206, 2410), (1100, 2310),
             (950, 2246)]]
    shark = [[(60, 60), (1400, 60), (1400, 1890), (60, 1890)]]
    water = (T_SEA, T_SHARK, T_SPOT)
    owners = [("captain", -420.0, Own([captain], excl=water + (T_WHITE,)))]
    def grown(poly, k=1.07):
        P = np.asarray(poly, float)
        c = P.mean(0)
        return [tuple(v) for v in c + (P - c) * k]
    owners += [(nm, z, Own([grown(T_GULL_POLY[nm])], excl=water)) for nm, bx, c, ax, z in T_GULLS]
    owners += [("raft", -200.0, Own([raft], excl=water + (T_WHITE, T_SHIRT, T_SKIN))),
               ("foam", -60.0, Own(foam, incl=(T_WHITE,))),
               ("shark", 300.0, Own(shark, incl=(T_SHARK, T_SPOT))),
               ("water", 1e6, Own([rect(-10, -10, 1530, 2700)]))]
    E = 1100.0
    layers = [LayerSpec("deep", 700.0, ("deep",), [rect(-E - 400, -E - 400, PW + E + 400, PH + E + 400)], "none",
                        ops=[("fill", [rect(-E - 400, -E - 400, PW + E + 400, PH + E + 400)], T_SEA)], scale=0.2,
                        open_edges="lrtb"),
              LayerSpec("shark", 300.0, ("shark",), shark, "none", scale=1.0),
              LayerSpec("water", 0.0, ("water",), [rect(-E, -E, PW + E, PH + E)], "sea", band=(-1e9, 1e9),
                        horizon=False, scale=1.0, seed=5, open_edges="lrtb", max_src_area=420.0),
              LayerSpec("foam", -60.0, ("foam",), foam, "none", scale=1.0),
              LayerSpec("raft", -200.0, ("raft",), [raft, rect(-260, 1500, 0, PH)], "flat",
                        True, [("shift", [rect(0, 1650, 250, PH)], (-124.0, -60.0), 2, [rect(-260, 1450, 0.5, PH)]),
                               # under the captain: the raft's own logs, repeated along the line of log ends
                               ("shift_keep", [rect(0, 1760, 300, PH)], (124.0, 60.0), 6, [captain])],
                        scale=1.0, open_edges="lb", drop=("#3546cd", T_SHIRT, T_SKIN, T_SEA)),
              LayerSpec("captain", -420.0, ("captain",), [captain], "none", scale=1.0, open_edges="b")]
    for nm, bx, c, ax, z in T_GULLS:   # no clip: the wing warp would bend a clip with the wings
        layers.append(LayerSpec(nm, z, (nm,), None, "none", scale=1.2))
    return SetSpec("topdown", "topdown_shadow.png", owners, layers, None)


SPECS["topdown"] = _topdown_spec()


# ============================================================================ gulls: wing states from the fitted gulls

GULL_STATES = {0: 0.0, 1: 0.62, 2: -0.48}     # wing hinge angle (rad): 0 = the fitted pose, 1 = up, 2 = down


def gull_warp(centre, tips, top_view=False):
    """Hinge both wings of a fitted gull about its shoulders. Seen from the side (wide) a wing rotates up/down
    in the picture plane; seen from above (top-down) it foreshortens toward the body and sweeps back a little."""
    c = np.asarray(centre, float)
    a, b = np.asarray(tips[0], float), np.asarray(tips[1], float)
    u = (b - a) / np.linalg.norm(b - a)
    n = np.array([u[1], -u[0]])
    if n[1] > 0:
        n = -n
    half = 0.5 * np.linalg.norm(b - a)
    rb = 0.16 * half

    def make(state):
        th = GULL_STATES[state]

        def fn(P):
            P = np.asarray(P, float)
            d = P - c
            sv = d @ u
            vv = d @ n
            ws = np.maximum(np.abs(sv) - rb, 0.0)
            sg = np.sign(sv)
            if not top_view:
                s2 = sg * (rb + ws * math.cos(th)) - 0.0
                v2 = vv + ws * math.sin(th)
            else:
                s2 = sg * (rb + ws * (1.0 - 0.38 * abs(math.sin(th))))
                v2 = vv - ws * 0.22 * math.sin(th)
            return c + np.outer(s2, u) + np.outer(v2, n)
        return fn
    return make


def flap_state(t: float, seed: float, flap_s=1.6, glide_s=1.1) -> int:
    """Bursts of flapping (mid, up, mid, down on twos) between glides on the fitted pose."""
    T = flap_s + glide_s
    ph = (t + seed * 0.731) % T
    if ph > flap_s:
        return 0
    k = int(ph * 12.0) % 4          # 12 drawings per second = on twos at 24 fps
    return (0, 1, 0, 2)[k]


def gull_placed(set_name, name, t, z, vx, vy=0.0, rest=False, wrap=(-1500.0, 3000.0), seed=0.0, bob=10.0):
    st = 0 if rest else flap_state(t, seed)
    sp = sprite(set_name, name, None, st)
    hook = ANIM[(set_name, name)]
    px, py = hook["pivot"]
    x0, y0 = wpos(px, py)
    if rest:
        return Placed(sp, x0, y0, z, tag=f"set:{name}")
    a, P = wrap
    x = (x0 + vx * t - a) % P + a
    y = y0 + vy * t + bob * math.sin(2 * math.pi * (t / 2.3 + seed))
    return Placed(sp, x, y, z, tag=f"set:{name}")


for _nm, _bx, _c, _ax, _z, _v in W_GULLS:
    ANIM[("wide", _nm)] = {"warp": gull_warp(_c, _ax), "pivot": _c, "states": 3, "box_pad": 40.0}
for _nm, _bx, _c, _ax, _z in T_GULLS:
    ANIM[("topdown", _nm)] = {"warp": gull_warp(_c, _ax, top_view=True), "pivot": _c, "states": 3, "box_pad": 30.0}


# ============================================================================ wide: life

WIDE_SEA_SPEED = 22.0


def wide(t: float, cam: Camera | None = None, rest: bool = False, wind: float = 1.0) -> list[Placed]:
    """The wide sea at time t: drifting swell bands, twinkling sun path, the raft bobbing with its wake,
    gulls flapping across, clouds drifting."""
    S = "wide"
    out: list[Placed] = [_place(S, "sky")]
    for k, (nm, bx, z) in enumerate(W_CLOUDS):
        out.append(_place(S, nm, dx=0.0 if rest else (2.5 + 1.1 * k) * t))
    out.append(_place(S, "sea_base"))
    bob = 0.0 if rest else math.sin(2 * math.pi * t / 3.1)
    for i in range(1, 10):
        L = spec_of(S, f"sea_{i}")
        y0, y1 = L.band
        yc = 0.5 * (max(y0, W_HORIZON) + min(y1, 2700))
        v = WIDE_SEA_SPEED * wind * (yc - W_HORIZON) / (W_RAFT_Y - W_HORIZON)
        out += wide_band_placed(S, f"sea_{i}", t, v, rest, phase=0.17 * i)
    rot = 0.0 if rest else 1.4 * bob
    dy = 0.0 if rest else 3.5 * K * math.sin(2 * math.pi * t / 3.1 + 0.9)
    out.append(_place(S, "raft", dy=dy, rotation=rot, tag="prop:raft"))
    for k, (nm, bx, c, ax, z, v) in enumerate(W_GULLS):
        out.append(gull_placed(S, nm, t, z, v, rest=rest, seed=0.37 * k + 0.1, bob=8.0))
    return cull(out, cam)


def wide_band_placed(S, layer, t, speed_px, rest, phase=0.0):
    L = spec_of(S, layer)
    b = built(S)[layer]
    x0, _, x1, _ = polys_bbox(L.extent)
    period_w = (x1 - x0) * K
    out = []
    for g in b.groups:
        sp = sprite(S, layer, g)
        op, off, by = 1.0, 0.0, 0.0
        if not rest and g != "glow":
            if g.startswith("spark"):
                k = int(g[-1])
                u = 0.5 + 0.5 * math.cos(2 * math.pi * (t / 0.85 + k / 4.0 + phase))
                op = 0.1 + 0.9 * u ** 2
            elif g.startswith("wake"):
                k = int(g[-1])
                u = 0.5 + 0.5 * math.cos(2 * math.pi * (t / 1.5 - k / 4.0))
                op = 0.3 + 0.7 * u
                by = 2.5 * K * math.sin(2 * math.pi * t / 3.1 + 0.9)
            else:
                v = speed_px * (1.25 if g.startswith("foam") else 1.0)
                off = (v * t * K) % period_w
                by = (0.5 + 0.004 * speed_px * 60) * K * math.sin(2 * math.pi * (t / 3.7 + phase))
                if g.startswith("foam"):
                    k = int(g[-1])
                    u = 0.5 + 0.5 * math.cos(2 * math.pi * (t / 3.3 + k / 3.0 + phase))
                    op = 0.12 + 0.88 * u ** 0.8
        ks = (0,) if (g.startswith("spark") or g.startswith("wake") or g == "glow") else (-1, 0, 1)
        for kk in ks:
            out.append(Placed(sp, off + kk * period_w, by, L.z, opacity=op, tag=f"set:{layer}:{g}"))
    return out


ANIM[("wide", "raft")] = {"pivot": W_RAFT_PIVOT}


# ============================================================================ top-down: life

T_STATES = 8


def shark_frame(p: float):
    """Where the shark is at progress p (0..1): painting-px offset of its body from the painted pose, and its
    rotation (deg). It swims head first along its own axis, on a gentle S-curve; p = 0.5 is the painted pose."""
    h, tl = np.asarray(T_SHARK_AXIS[0]), np.asarray(T_SHARK_AXIS[1])
    d = (h - tl) / np.linalg.norm(h - tl)
    nrm = np.array([-d[1], d[0]])
    L = 3600.0
    s = (p - 0.5) * L
    lat = 260.0 * (math.cos(math.pi * (p - 0.5)) - 1.0)              # a gentle arc, tangent to the body at p = 0.5
    off = d * s + nrm * lat
    ang = -math.degrees(math.atan2(260.0 * math.pi * math.sin(math.pi * (p - 0.5)), L))
    return off, ang


def shark_warp(state: int):
    """Tail sway: lateral bend growing toward the tail, a travelling wave (8 phases)."""
    h, tl = np.asarray(T_SHARK_AXIS[0], float), np.asarray(T_SHARK_AXIS[1], float)
    ax = tl - h
    Lx = np.linalg.norm(ax)
    u = ax / Lx
    n = np.array([-u[1], u[0]])
    ph = 2 * math.pi * state / T_STATES

    def fn(P):
        P = np.asarray(P, float)
        d = P - h
        sv = np.clip((d @ u) / Lx, 0.0, 1.2)
        w = np.clip((sv - 0.32) / 0.68, 0.0, None) ** 2
        lat = 46.0 * w * np.sin(ph - 2.2 * sv)
        # bend: rotate about the local spine a little as well as shift
        return P + np.outer(lat, n) - np.outer(0.15 * lat * np.abs(lat) / 46.0, u)
    return fn


ANIM[("topdown", "shark")] = {"warp": shark_warp, "states": T_STATES, "box_pad": 60.0}


@lru_cache(maxsize=None)
def _soft_sprite(name: str, w: float, h: float, sigma: float, alpha: float, color=(10, 30, 90), ppu=0.5) -> Sprite:
    """A soft dark ellipse (multiply), drawn procedurally: the water darkening under the passing shark."""
    W_, H_ = int(w * ppu * 1.6), int(h * ppu * 1.6)
    yy, xx = np.mgrid[0:H_, 0:W_].astype(np.float32)
    cx, cy = W_ / 2, H_ / 2
    r = np.sqrt(((xx - cx) / (w * ppu / 2)) ** 2 + ((yy - cy) / (h * ppu / 2)) ** 2)
    a = np.clip(1.0 - r, 0, 1) ** 1.6
    a = cv2.GaussianBlur(a, (0, 0), sigma * ppu)
    rgba = np.zeros((H_, W_, 4), np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = color
    rgba[..., 3] = np.clip(a / max(a.max(), 1e-6) * alpha * 255, 0, 255).astype(np.uint8)
    return Sprite(name, rgba, (cx, cy), ppu)


def topdown(t: float, cam: Camera | None = None, shadow: float = 0.5, rest: bool = False) -> list[Placed]:
    """From above at time t; `shadow` = the whale shark's progress along its path (0 = not yet arrived, below
    the raft; 0.5 = the painted pose; 1 = gone, off the top-left)."""
    S = "topdown"
    out: list[Placed] = [_place(S, "deep")]
    off, ang = shark_frame(0.5 if rest else shadow)
    st = 0 if rest else int(round(t / 1.9 * T_STATES)) % T_STATES
    pres = math.exp(-((shadow - 0.5) / 0.32) ** 2)
    hx, hy = T_SHARK_AXIS[0]
    sp = sprite(S, "shark", None, st)
    X0, Y0 = wpos(PCX + off[0], PCY + off[1])
    # rotate about the shark's mid-body: the sprite pivot is the painting centre, so rotate that point too
    pivot_w = np.array(wpos(*(np.asarray(T_SHARK_AXIS[0]) * 0.5 + np.asarray(T_SHARK_AXIS[1]) * 0.5)))
    r = math.radians(ang)
    R = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])
    base = np.array([X0, Y0])
    pos = pivot_w + np.asarray(off) * K + R @ (np.array([0.0, 0.0]) - pivot_w)
    out.append(Placed(sp, float(pos[0]), float(pos[1]), 300.0, rotation=ang, tag="set:shark"))
    if not rest:   # the water darkens around the body as it passes: a blurred copy of its own silhouette (multiply)
        out.append(Placed(shark_glow(), float(pos[0]), float(pos[1]), 310.0, rotation=ang,
                          opacity=0.35 + 0.65 * pres, blend="multiply", tag="fx:darken"))
    # water surface marks drift and shimmer
    L = spec_of(S, "water")
    b = built(S)["water"]
    x0, _, x1, _ = polys_bbox(L.extent)
    period_w = (x1 - x0) * K
    for g in b.groups:
        spg = sprite(S, "water", g)
        if rest:
            out.append(Placed(spg, 0.0, 0.0, 0.0, tag=f"set:water:{g}"))
            continue
        v = 9.0 * (1.3 if g.startswith("foam") else 1.0)
        o = (v * t * K) % period_w
        op = 1.0
        if g.startswith("foam"):
            k = int(g[-1])
            u = 0.5 + 0.5 * math.cos(2 * math.pi * (t / 2.6 + k / 3.0))
            op = 0.2 + 0.8 * u ** 0.7
        dy = -4.0 * t * K
        for kk in (-1, 0, 1):
            out.append(Placed(spg, o + kk * period_w, dy, 0.0, opacity=op, tag=f"set:water:{g}"))
    fo = 1.0 if rest else 0.88 + 0.12 * math.sin(2 * math.pi * t / 1.3)
    fdy = 0.0 if rest else 2.0 * K * math.sin(2 * math.pi * t / 1.3)
    out.append(_place(S, "foam", dy=fdy, opacity=fo))
    out.append(_place(S, "raft"))
    br = 1.0 if rest else 1.0 + 0.005 * math.sin(2 * math.pi * t / 3.4)
    out.append(_place(S, "captain", scale_x=br, scale_y=br, tag="prop:captain"))
    for k, (nm, bx, c, ax, z) in enumerate(T_GULLS):
        vx = (-48.0, 40.0)[k]
        vy = (14.0, -10.0)[k]
        out.append(gull_placed(S, nm, t, z, vx, vy, rest=rest, seed=0.5 * k, bob=6.0))
    return cull(out, cam)


ANIM[("topdown", "captain")] = {"pivot": (620.0, 2500.0)}


@lru_cache(maxsize=None)
def shark_glow(sigma_px: float = 55.0, strength: float = 0.5) -> Sprite:
    """The shark's own silhouette, grown and blurred: a soft darkening of the water around it (multiply)."""
    sp = sprite("topdown", "shark", None, 0)
    a = sp.rgba[..., 3].astype(np.float32) / 255.0
    k = 4
    pad = int(3 * sigma_px)
    a = np.pad(cv2.resize(a, (a.shape[1] // k, a.shape[0] // k), interpolation=cv2.INTER_AREA), pad // k)
    a = cv2.GaussianBlur(a, (0, 0), sigma_px / k)
    a = np.clip(a / max(a.max(), 1e-6) * 1.3, 0, 1)
    rgba = np.zeros(a.shape + (4,), np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = 8, 24, 70
    rgba[..., 3] = (a * strength * 255).astype(np.uint8)
    piv = ((sp.pivot[0] / k) + pad // k, (sp.pivot[1] / k) + pad // k)
    return Sprite("shark_glow", rgba, piv, sp.px_per_unit / k)


# ============================================================================ anchors, focus targets, safe camera bounds

FIG_PX_TALL = 2542.0        # figure_oar.png: crown (y 42) to soles (y 2584) of the 2688 px image
FIG_EYE_FRAC = 0.12         # his eyes sit 12 % of his height below the crown
FIG_PPU = 2688 / 2400.0     # gen_test/film.py draws figure_oar at this px per unit


def deck_figure(feet_x: float, feet_y: float) -> dict:
    """Where and how big the captain (figure_oar.png) stands with his soles at painting (feet_x, feet_y) on the
    deck: the camera eye is on the horizon, so a standing man's eyes sit on it at any depth on the deck."""
    Hp = (feet_y - D_HORIZON) / (1.0 - FIG_EYE_FRAC)        # his height in painting px
    x, y = wpos(feet_x, feet_y)
    return {"x": x, "y": y, "z": deck_z(feet_y), "height_painting_px": Hp, "height_units": Hp * K,
            "figure_px_to_painting_px": Hp / FIG_PX_TALL,
            "scale_at_fig_ppu": Hp * K * FIG_PPU / FIG_PX_TALL,   # Placed.scale for Sprite(figure_oar, ppu=FIG_PPU)
            "note": "pivot the figure at his soles; z must stay below every deck strip he stands in front of"}


ANCHORS = {
    "deck": {
        "captain_feet": deck_figure(600.0, D_FEET_Y),           # on the sunlit planks left of the crate (z = 0)
        "captain_feet_mid": deck_figure(470.0, 1800.0),         # farther up the deck, by the mast
        "crate_top": (*wpos(1030, 1600), -12.0),
        "lantern_hook": (*wpos(*LANTERN_PIVOT), 185.0),
        "mast_foot": (*wpos(740, 1650), 420.0),
        "log_ends_centre": (*wpos(905, 2600), -430.0),
        "horizon_y": wpos(0, D_HORIZON)[1],
    },
    "wide": {
        "raft_waterline": (*wpos(*W_RAFT_PIVOT), 0.0),
        "captain": (*wpos(858, 1420), 0.0),                     # the tiny captain at the oar (part of the raft)
        "sun_path_origin": (*wpos(730, W_HORIZON), 14000.0),
        "horizon_y": wpos(0, W_HORIZON)[1],
    },
    "topdown": {
        "captain_crown": (*wpos(620, 2050), -420.0),
        "shark_mid_rest": (*wpos(*(np.add(T_SHARK_AXIS[0], T_SHARK_AXIS[1]) / 2)), 300.0),
        "raft_corner": (*wpos(470, 1950), -200.0),
    },
}

FOCUS = {
    "deck": {"log_ends": -430.0, "front_rail": -400.0, "deck_near": -250.0, "captain": 0.0, "crate": -12.0,
             "lantern": 185.0, "cabin": 200.0, "rigging": 380.0, "mast": 420.0, "sail": 470.0, "deck_far": 560.0,
             "near_sea": 1120.0, "horizon": 12000.0},
    "wide": {"near_sea": -534.0, "raft": 0.0, "gull_1": -150.0, "gull_3": 260.0, "far_sea": 2830.0,
             "horizon": 14000.0, "clouds": 30000.0},
    "topdown": {"captain": -420.0, "gulls": -300.0, "raft": -200.0, "foam": -60.0, "surface": 0.0, "shark": 300.0,
                "deep": 700.0},
}


def layer_world_box(set_name: str, layer: str):
    b = built(set_name)[layer]
    x0, y0, x1, y1 = b.box
    if b.groups:
        L = b.spec
        x0, y0, x1, y1 = polys_bbox(L.extent)
    X0, Y0 = wpos(x0, y0)
    X1, Y1 = wpos(x1, y1)
    return X0, Y0, X1, Y1


def safe_bounds(set_name: str, zoom: float, margin: float = 30.0, roll: float = 0.0) -> dict:
    """Camera-centre limits (x0, x1, y0, y1; None = unbounded) per layer at a zoom so that no CUT edge of any
    layer enters the frame (drifting sea bands wrap, so only their outer extents count). 'camera' = all."""
    r = math.radians(roll)
    c, sn = abs(math.cos(r)), abs(math.sin(r))
    hw = (WIDTH * c + HEIGHT * sn) / 2 + margin
    hh = (WIDTH * sn + HEIGHT * c) / 2 + margin
    out = {}
    tot = [-1e9, 1e9, -1e9, 1e9]
    for L in SPECS[set_name].layers:
        if not L.open_edges:
            continue
        m = lens.layer_scale(L.z, zoom)
        pan = lens.pan_factor(L.z, zoom)
        if m is None:
            continue
        X0, Y0, X1, Y1 = layer_world_box(set_name, L.name)
        b = [None, None, None, None]
        if "l" in L.open_edges:
            b[0] = (m * X0 + hw - WIDTH / 2 + WIDTH / 2) / pan
        if "r" in L.open_edges:
            b[1] = (m * X1 - hw) / pan
        if "t" in L.open_edges:
            b[2] = (m * Y0 + hh) / pan
        if "b" in L.open_edges:
            b[3] = (m * Y1 - hh) / pan
        out[L.name] = tuple(None if v is None else round(v, 1) for v in b)
        for i, v in enumerate(b):
            if v is not None:
                tot[i] = max(tot[i], v) if i in (0, 2) else min(tot[i], v)
    out["camera"] = tuple(None if abs(v) >= 1e9 else round(v, 1) for v in tot)
    return out


def clamp(set_name: str, cam: Camera, margin: float = 30.0) -> Camera:
    """Move a camera's centre inside the set's safe bounds at its zoom (keeps the zoom)."""
    x0, x1, y0, y1 = safe_bounds(set_name, cam.zoom, margin, cam.roll)["camera"]
    x, y = cam.x, cam.y
    if x0 is not None and x1 is not None and x0 > x1:
        x = 0.5 * (x0 + x1)
    else:
        x = max(x, x0) if x0 is not None else x
        x = min(x, x1) if x1 is not None else x
    if y0 is not None and y1 is not None and y0 > y1:
        y = 0.5 * (y0 + y1)
    else:
        y = max(y, y0) if y0 is not None else y
        y = min(y, y1) if y1 is not None else y
    return replace(cam, x=x, y=y)


# ============================================================================ deliverables (python -m toon.films.gen_test.sets_fit ...)

SET_FN = {"deck": deck, "wide": wide, "topdown": topdown}
STAGE_BG = {"deck": (120, 190, 250), "wide": (130, 188, 252), "topdown": (1, 80, 191)}


def rest_composite(set_name: str, scale: float = 2688 / 1920) -> np.ndarray:
    from toon.core import FrameSpec
    from toon.stage.compose import compose_world
    pl = SET_FN[set_name](0.0, Camera(), rest=True)
    img = compose_world(FrameSpec(0, pl, Camera(), (255, 0, 255)), scale, use_lens=False)
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def _label(img, lines, org=(14, 40), size=1.0, color=(255, 255, 255)):
    for i, t in enumerate(lines):
        y = org[1] + int(i * 38 * size)
        cv2.putText(img, t, (org[0], y), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), int(5 * size) + 1, cv2.LINE_AA)
        cv2.putText(img, t, (org[0], y), cv2.FONT_HERSHEY_SIMPLEX, size, color, max(1, int(2 * size)), cv2.LINE_AA)


def target_vs_code(set_name: str) -> dict:
    from PIL import Image
    OUT.mkdir(parents=True, exist_ok=True)
    T = np.asarray(Image.open(ASSETS / SPECS[set_name].image).convert("RGBA"))
    R = rest_composite(set_name)                  # 1512 x 2688 (the 9:16 frame is 8 px narrower than the plate)
    x0 = (PW - R.shape[1]) // 2
    Tc = np.ascontiguousarray(T[:, x0:x0 + R.shape[1]])
    Rc = np.dstack([R, np.full(R.shape[:2], 255, np.uint8)])
    m = F.measure(Tc, Rc)
    # the plain fit (no layers) for reference
    plain = F.render(plain_fit(set_name), 1.0)[:, x0:x0 + R.shape[1]]
    mp = F.measure(Tc, np.ascontiguousarray(plain))
    dif = F.diff_image(m)
    panel = np.hstack([Tc[..., :3], np.full((PH, 12, 3), 255, np.uint8), R, np.full((PH, 12, 3), 255, np.uint8), dif])
    panel = cv2.resize(panel, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    bar = np.full((150, panel.shape[1], 3), 24, np.uint8)
    _label(bar, [f"{set_name}: painting | {len(SPECS[set_name].layers)} code-drawn layers reassembled at rest (stage compositor) | difference",
                 f"layers vs painting: SSIM {m['ssim']:.3f}  ink precision {m['ink_precision']:.3f}  ink recall {m['ink_recall']:.3f}  "
                 f"mean colour error {m['mae_rgb']:.1f}/255 (dE {m['dE']:.2f})",
                 f"single-plate fit for reference: SSIM {mp['ssim']:.3f}  precision {mp['ink_precision']:.3f}  recall {mp['ink_recall']:.3f}"],
           (16, 40), 0.85)
    out = np.vstack([bar, panel])
    Image.fromarray(out).save(OUT / f"{set_name}_target_vs_code.png", optimize=True)
    return {"layers": {k: round(v, 4) for k, v in m.items() if isinstance(v, float)},
            "plain": {k: round(v, 4) for k, v in mp.items() if isinstance(v, float)}}


def _paint_sprite(dst, sp: Sprite, scale, win, dx=0.0, dy=0.0):
    """Composite a rest sprite into a painting-coords window raster (win = x0, y0)."""
    s_sp = sp.px_per_unit * K          # sprite px per painting px
    A = np.array([[scale / s_sp, 0, (PCX - sp.pivot[0] / s_sp - win[0] + dx) * scale],
                  [0, scale / s_sp, (PCY - sp.pivot[1] / s_sp - win[1] + dy) * scale]], np.float32)
    H, W = dst.shape[:2]
    src = sp.rgba
    if scale / s_sp < 0.5:
        k = max(1, int(s_sp / scale / 2))
        src = cv2.resize(src, (max(1, src.shape[1] // k), max(1, src.shape[0] // k)), interpolation=cv2.INTER_AREA)
        A[:, :2] *= k
    wp = cv2.warpAffine(src, A, (W, H), flags=cv2.INTER_AREA if scale < s_sp else cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)).astype(np.float32) / 255.0
    a = wp[..., 3:4]
    dst[...] = dst * (1 - a) + wp[..., :3] * a


def layers_sheet(set_name: str, win=(-520, -260, 2040, 3060), scale=0.16, cols=6):
    from PIL import Image
    tiles = []
    for L in sorted(SPECS[set_name].layers, key=lambda L: -L.z):
        b = built(set_name)[L.name]
        W_, H_ = int((win[2] - win[0]) * scale), int((win[3] - win[1]) * scale)
        yy, xx = np.mgrid[0:H_, 0:W_]
        chk = ((xx // 10 + yy // 10) % 2).astype(np.float32)
        t = np.dstack([0.72 + 0.1 * chk] * 3).astype(np.float32)
        if b.groups:
            for g in b.groups:
                _paint_sprite(t, sprite(set_name, L.name, g), scale, win)
        else:
            hook = ANIM.get((set_name, L.name), {})
            sp = sprite(set_name, L.name)
            px, py = hook.get("pivot", (PCX, PCY))
            _paint_sprite(t, sp, scale, win, px - PCX, py - PCY)
        img = (t * 255).astype(np.uint8)
        # the painting's frame, so completions under other layers and extensions beyond the edges are visible
        cv2.rectangle(img, (int((0 - win[0]) * scale), int((0 - win[1]) * scale)),
                      (int((PW - win[0]) * scale), int((PH - win[1]) * scale)), (230, 30, 30), 1)
        info = b.info
        extra = ""
        if "clones" in info:
            extra = f"marks {info['marks']} + clones {info['clones']}"
        elif info.get("completed_px"):
            extra = f"completed {info['completed_px'] / 1000:.0f}k px, +{info.get('lines_added', 0)} lines"
        _label(img, [f"{L.name}", f"z {L.z:g}", extra], (6, 18), 0.48)
        tiles.append(img)
    rows = []
    for i in range(0, len(tiles), cols):
        r = tiles[i:i + cols]
        while len(r) < cols:
            r.append(np.full_like(tiles[0], 30))
        rows.append(np.hstack([np.pad(x, ((3, 3), (3, 3), (0, 0)), constant_values=30) for x in r]))
    sheet = np.vstack(rows)
    bar = np.full((70, sheet.shape[1], 3), 24, np.uint8)
    _label(bar, [f"{set_name}: every layer alone at rest, far to near (red = the painting's frame; content outside it is "
                 f"extension, content under where nearer layers sat is completion)"], (10, 42), 0.62)
    Image.fromarray(np.vstack([bar, sheet])).save(OUT / f"{set_name}_layers.png", optimize=True)


def stage_frame(set_name: str, t: float, cam: Camera, finish=True, **kw) -> np.ndarray:
    from toon.core import FrameSpec
    from toon.stage.compose import render_frame
    from toon.stage.finish import FinishParams
    fp = FinishParams(ink_soften_px=0.25, unsharp_amount=0.0, rim_amount=0.0, mottle_amount=0.006, mottle_size_px=40.0,
                      chroma_blur_px=0.0, saturation=1.0, warmth=0.0, black_lift=(0.0, 0.0, 0.0), bloom_threshold=0.92,
                      bloom_amount=0.06, vignette=0.08, grain_amount=0.008, grain_size_px=1.2) if finish else None
    pl = SET_FN[set_name](t, cam, **kw)
    return render_frame(FrameSpec(int(t * 24), pl, cam, STAGE_BG[set_name]), 1.0, fp, None)


STAGE_CAMS = {
    # (label, t, camera, kwargs)
    "deck": [("close: the captain's spot, set soft behind", 1.0, Camera(x=-60, y=170, zoom=1.65, focus_z=0.0, aperture=1.6), {}),
             ("rack focus: log ends sharp", 4.3, Camera(x=-20, y=30, zoom=1.12, focus_z=-430.0, aperture=2.2), {}),
             ("rack focus: sail sharp", 4.3, Camera(x=-20, y=30, zoom=1.12, focus_z=470.0, aperture=2.2), {}),
             ("widest", 2.0, Camera(x=-36, y=40, zoom=0.88, focus_z=0.0, aperture=0.3), {})],
    "wide": [("close: the raft, sea soft", 1.0, Camera(x=-20, y=180, zoom=2.4, focus_z=0.0, aperture=1.4), {}),
             ("rack focus: near swell sharp", 2.0, Camera(x=0, y=260, zoom=1.25, focus_z=-500.0, aperture=2.5), {}),
             ("rack focus: horizon sharp", 2.0, Camera(x=0, y=260, zoom=1.25, focus_z=8000.0, aperture=2.5), {}),
             ("widest", 3.0, Camera(x=0, y=-40, zoom=0.82, focus_z=0.0, aperture=0.0), {})],
    "topdown": [("close: the captain, the shadow soft beyond him", 1.0, Camera(x=60, y=300, zoom=1.55, focus_z=-420.0,
                                                                              aperture=1.4), {"shadow": 0.42}),
                ("rack focus: captain sharp", 2.0, Camera(x=200, y=120, zoom=1.25, focus_z=-420.0, aperture=2.2), {"shadow": 0.55}),
                ("rack focus: shark sharp", 2.0, Camera(x=200, y=120, zoom=1.25, focus_z=300.0, aperture=2.2), {"shadow": 0.55}),
                ("widest", 3.0, Camera(x=60, y=-60, zoom=1.0, focus_z=0.0, aperture=0.0), {"shadow": 0.45})],
}


def stage_frames(set_name: str):
    from PIL import Image
    cams = STAGE_CAMS[set_name]
    imgs = []
    for lab, t, cam, kw in cams:
        cam = clamp(set_name, cam, 8.0)
        img = stage_frame(set_name, t, cam, **kw)
        img = np.ascontiguousarray(img)
        _label(img, [lab, f"zoom {cam.zoom:.2f}  focus z {cam.focus_z:g}  aperture {cam.aperture:g}  t {t:g}s"], (20, 48), 1.0)
        imgs.append(img)
    Image.fromarray(imgs[0]).save(OUT / f"{set_name}_stage_1.png", optimize=True)
    Image.fromarray(np.hstack([imgs[1], np.full((HEIGHT, 16, 3), 255, np.uint8), imgs[2]])).save(
        OUT / f"{set_name}_stage_2.png", optimize=True)
    Image.fromarray(imgs[3]).save(OUT / f"{set_name}_stage_3.png", optimize=True)


# ---------------------------------------------------------------------------- the test clip

CLIP_FPS = 24
CLIP_SHOTS = [("deck", 0, 96), ("wide", 96, 156), ("topdown", 156, 216)]


@lru_cache(maxsize=None)
def _clip_rigs():
    from toon.stage.camera import CameraRig
    r1 = CameraRig(Camera(x=-70.0, y=70.0, zoom=1.04, focus_z=-430.0, aperture=2.0), idle_drift=0.6, seed=3)
    r1.push_in(0, 96, by=1.3, x=-30.0, y=-10.0, ease_name="linear", frame_ease="sine")
    r1.orbit(0, 96, amount=150.0, pivot_z=0.0, roll=0.7)
    r1.focus_pull(20, 66, to_z=470.0)
    r2 = CameraRig(Camera(x=10.0, y=-10.0, zoom=1.0, focus_z=0.0, aperture=0.5), idle_drift=0.6, seed=4)
    r2.drift(0, 60, dx=-30.0, dy=-18.0, by=1.06, ease_name="linear")
    r3 = CameraRig(Camera(x=140.0, y=-60.0, zoom=1.06, focus_z=0.0, aperture=0.9), idle_drift=0.6, seed=5)
    r3.drift(0, 60, dx=40.0, dy=-30.0, by=1.05, ease_name="linear")
    return {"deck": r1, "wide": r2, "topdown": r3}


def clip_frame_spec(i: int):
    from toon.core import FrameSpec
    for S, a, b in CLIP_SHOTS:
        if a <= i < b:
            k = i - a
            t = k / CLIP_FPS
            cam = clamp(S, _clip_rigs()[S].at(k), 40.0)
            if S == "deck":
                pl = deck(t, cam, surge_t0=0.45)
            elif S == "wide":
                pl = wide(t + 1.0, cam)
            else:
                pl = topdown(t, cam, shadow=0.26 + 0.48 * (k / (b - a - 1)))
            return FrameSpec(i, pl, cam, STAGE_BG[S])
    raise IndexError(i)


def _clip_render(i: int) -> bytes:
    from toon.stage.compose import render_frame
    from toon.stage.finish import FinishParams
    fp = FinishParams(ink_soften_px=0.25, unsharp_amount=0.0, rim_amount=0.0, mottle_amount=0.006, mottle_size_px=40.0,
                      chroma_blur_px=0.0, saturation=1.0, warmth=0.0, black_lift=(0.0, 0.0, 0.0), bloom_threshold=0.92,
                      bloom_amount=0.06, vignette=0.08, grain_amount=0.008, grain_size_px=1.2)
    return render_frame(clip_frame_spec(i), 1.0, fp, None).tobytes()


def prewarm_all():
    for S in SPECS:
        built(S)
    for st in range(SAIL_STATES):
        sprite("deck", "sail", None, st)
    for st in range(SURGE_STATES):
        surge_sprite(st, False)
        surge_sprite(st, True)
    for nm, *_ in W_GULLS:
        for st in GULL_STATES:
            sprite("wide", nm, None, st)
    for nm, *_ in T_GULLS:
        for st in GULL_STATES:
            sprite("topdown", nm, None, st)
    for st in range(T_STATES):
        sprite("topdown", "shark", None, st)
    shark_glow()
    for S in SPECS:
        SET_FN[S](0.0, None)
        SET_FN[S](0.0, None, rest=True)


def render_clip(path=None, workers: int = 8, frames=None):
    import multiprocessing as mp
    import subprocess
    path = path or OUT / "sets_test.mp4"
    t0 = time.perf_counter()
    prewarm_all()
    t1 = time.perf_counter()
    n = CLIP_SHOTS[-1][2]
    idx = list(range(n)) if frames is None else list(frames)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r",
           str(CLIP_FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(path)]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    if workers <= 1:
        for i in idx:
            ff.stdin.write(_clip_render(i))
    else:
        cv2.setNumThreads(1)
        ctx = mp.get_context("fork")
        with ctx.Pool(workers) as pool:
            for buf in pool.imap(_clip_render, idx, chunksize=2):
                ff.stdin.write(buf)
    ff.stdin.close()
    ff.wait()
    t2 = time.perf_counter()
    return {"prewarm_s": round(t1 - t0, 1), "render_s": round(t2 - t1, 1), "s_per_frame": round((t2 - t1) / len(idx), 2),
            "frames": len(idx)}


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "clip":
        print(render_clip(workers=int(sys.argv[2]) if len(sys.argv) > 2 else 1))
        raise SystemExit
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    sets = sys.argv[2].split(",") if len(sys.argv) > 2 else ["deck", "wide", "topdown"]
    for S in sets:
        t0 = time.perf_counter()
        if what in ("all", "target"):
            print(S, "target_vs_code", target_vs_code(S))
        if what in ("all", "layers"):
            layers_sheet(S)
        if what in ("all", "stage"):
            stage_frames(S)
        print(S, what, f"{time.perf_counter() - t0:.1f}s")
