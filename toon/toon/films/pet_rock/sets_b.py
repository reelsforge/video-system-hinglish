"""Pet Rock sets B: the Mexican beach, the department-store gift counter, the 1975 living room (three fitted
set paintings cut into animated depth layers) and a small code-drawn TV studio.

    from toon.films.pet_rock import sets_b as sb
    placed = sb.beach(t, cam)                                   # S12
    placed = sb.store(t, cam, drawer=0.7, keys=1.0, shelf_boxes={2, 8, 14})   # S3 S21 S24 S25
    placed = sb.xmas(t, cam)                                    # S1 S2 S29
    placed = sb.tv_studio(t, cam)                               # the TV insert
    sb.ANCHORS["store"]["register"]; sb.FOCUS["xmas"]["box_spot"]
    sb.safe_bounds("beach", zoom)["camera"]; sb.clamp("beach", cam); sb.cull(placed, cam)
    sb.shelf_box_slots()                                        # every shelf box: index, world x / y, w / h, z
    sb.prewarm()                                                # build every sprite once (before forking)

Method: the one of gen_test/sets_fit.py (read its docstring). Each painting is fitted to code data
(toon.draw.fit), cut into LAYERS by ownership regions (hand polygons, palette limits, and for the beach
masks computed from the fitted outlines: every stone is a closed region of ink, and a whole stone goes to the
ground strip of its contact row so strips never cut a stone), refitted with that part map so fills are cut
at layer borders, completed where nearer layers hide them (flat-colour growth, ink lines continued),
extended beyond the painting edges (copies of the layer's own records, edge smears, cloned stones with
their shadows, ellipse continuations of the edge-cut boulders) and given deterministic life in t.

The pipeline functions of sets_fit that use its module globals (paths, SPECS) are copied here so this
module never writes outside films/pet-rock/fit/sets_b and films/pet-rock/out/sets_b; pure helpers are
imported. Sprites are cached in memory (lru) and on disk (fit/sets_b/cache, atomic writes), keyed by a
hash of this file and of the painting, so a forked renderer only loads them.

Units are toon.core's: 1 world unit = 1 output px at zoom 1 on z = 0. Painting px (1520 x 2688) map to
the frame at rest by world = (painting_px - centre) * K, K = 1920 / 2688.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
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
from toon.films.gen_test import sets_fit as sf
from toon.films.gen_test.sets_fit import (K, PCX, PCY, PH, PW, Built, _apply_ops, _draw_clipped, _flat_complete,
                                          _layer_box, _line_complete, _reassign_contours, _sea_like_clone,
                                          _water_colours, all_records, band, colour_ids, ellipse, empty_like,
                                          from_records, poly_mask, polys_bbox, polys_d, rasterise_fills,
                                          rasterise_ink, rec_bbox, rec_centroid, records_in, rect, render_built,
                                          shift_line, strip, translate, xform)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FILM = ROOT / "films" / "pet-rock"
REFS = FILM / "refs"
FIT = FILM / "fit" / "sets_b"
CACHE = FIT / "cache"
OUT = FILM / "out" / "sets_b"
SRC_HASH = hashlib.sha1(Path(__file__).read_bytes()).hexdigest()[:10]


def wpos(X, Y):
    return float((X - PCX) * K), float((Y - PCY) * K)


def ppos(x, y):
    return float(x / K + PCX), float(y / K + PCY)


# ============================================================================ set description

@dataclass
class Own:
    polys: list
    excl: tuple = ()
    incl: tuple = ()
    fill_holes: bool = False
    excl_px: tuple = ()
    mask: object = None          # callable() -> bool (PH, PW), ANDed with the polygons (all image if no polys)


@dataclass
class Lay(sf.LayerSpec):
    pre: object = None           # callable(set_name, Lay, part_fit) -> [(Fitted, clips)] drawn under the body
    body: bool = True            # draw the layer's own records
    outside: str = ""            # edges ("lrtb") where the layer is continued beyond the painting by edge smears
    ell: tuple | None = None     # (cx, cy, rx, ry, deg): edge-cut boulder continued along this ellipse
    edge_lines: bool = True      # with `outside`: also run strokes that end on the edge straight on


@dataclass
class SetSpec:
    name: str
    image: str
    owners: list
    layers: list
    horizon: float | None = None


SPECS: dict[str, SetSpec] = {}


def img_path(set_name: str) -> Path:
    return REFS / SPECS[set_name].image


@lru_cache(maxsize=None)
def img_hash(set_name: str) -> str:
    return hashlib.sha1(img_path(set_name).read_bytes()).hexdigest()[:12]


# ============================================================================ fitting (copied from sets_fit, own paths)

def _fit_cached(path: Path, tag: str, part_map=None, names=None, rank=None) -> F.Fitted:
    FIT.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha1(path.read_bytes()).hexdigest()[:12]
    if part_map is not None:
        h += "_" + hashlib.sha1(part_map.tobytes() + json.dumps([names, rank], sort_keys=True).encode()).hexdigest()[:12]
    p = FIT / f"{path.stem}.{tag}.{h}.fit.json"
    if p.exists():
        return F.load(p)
    f = F.fit_image(path, part_map=part_map, part_names=names, part_rank=rank, verbose=False)
    tmp = FIT / f".{p.name}.tmp{os.getpid()}"
    F.save(f, tmp)
    os.replace(tmp, p)
    return F.load(p)


@lru_cache(maxsize=None)
def plain_fit(set_name: str) -> F.Fitted:
    return _fit_cached(img_path(set_name), "plain")


@lru_cache(maxsize=None)
def label_raster(set_name: str):
    f = plain_fit(set_name)
    ids = colour_ids(f)
    lbl = rasterise_fills(f.fills, (PH, PW), ids=ids)
    if (lbl < 0).any():
        lbl = F._fill_from_nearest(lbl, lbl < 0)
    return lbl, ids


def label_is(set_name: str, cols) -> np.ndarray:
    lbl, ids = label_raster(set_name)
    return np.isin(lbl, [ids[c] for c in cols if c in ids])


@lru_cache(maxsize=None)
def _painting_lab(set_name: str):
    from PIL import Image
    a = np.asarray(Image.open(img_path(set_name)).convert("RGB"))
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
    names, zs = {}, {}
    inkm = rasterise_ink(plain_fit(set_name), (PH, PW))
    for k, (pname, z, owns) in enumerate(S.owners):
        pid = k + 1
        names[pid] = pname
        zs[pname] = z
        for o in (owns if isinstance(owns, list) else [owns]):
            base = poly_mask(o.polys) if o.polys else np.ones((PH, PW), bool)
            if o.mask is not None:
                base &= o.mask()
            poly = base & (pm == 0)
            m = poly.copy()
            if o.excl:
                m &= ~np.isin(lbl, [ids[c] for c in o.excl if c in ids])
            if o.incl:
                m &= np.isin(lbl, [ids[c] for c in o.incl if c in ids])
            if o.excl_px:
                m &= ~_painting_near(set_name, o.excl_px)
            if o.excl or o.incl or o.excl_px:
                grow = m.copy()
                for _ in range(4):
                    grow = ndi.binary_dilation(grow, iterations=2) & poly & (inkm | grow)
                m |= grow
            if o.fill_holes:
                ex = poly & ~m
                reg = ex | ~base
                lab_, _ = ndi.label(reg)
                outside_ids = np.unique(lab_[~base])
                connected = np.isin(lab_, outside_ids[outside_ids > 0])
                m = poly & ~connected
            pm[m] = pid
    if (pm == 0).any():
        pm = F._fill_from_nearest(pm, pm == 0)
    return pm, names, zs


@lru_cache(maxsize=None)
def part_fit(set_name: str) -> F.Fitted:
    pm, names, zs = owner_map(set_name)
    order = sorted(zs, key=lambda n: -zs[n])
    rank = {n: i for i, n in enumerate(order)}
    f = _fit_cached(img_path(set_name), "parts", pm, {int(k): v for k, v in names.items()}, rank)
    _reassign_contours(f, pm, names, zs)
    return f


# ============================================================================ completion beyond the painting edges

def _edge_smear(set_name: str, L: Lay, sub: F.Fitted, ids, cols):
    """Continue a layer past the painting edges named in L.outside: each edge row / column of the layer's
    flat-colour raster is smeared straight out (rows first, then columns for the corners), inside L.extent;
    strokes that end on such an edge are continued straight to the extent."""
    x0, y0, x1, y1 = (int(math.floor(v)) for v in polys_bbox(L.extent))
    x0, y0 = min(x0, 0), min(y0, 0)
    x1, y1 = max(x1, PW), max(y1, PH)
    H, W = y1 - y0, x1 - x0
    lbl = rasterise_fills(sub.fills, (H, W), ox=x0, oy=y0, ids=ids)
    E = poly_mask(L.extent, (H, W), x0, y0)
    ix0, iy0 = -x0, -y0                       # painting origin in this grid
    inside = np.zeros((H, W), bool)
    inside[iy0:iy0 + PH, ix0:ix0 + PW] = True
    lbl[~inside] = -1
    out = lbl.copy()
    o = L.outside
    if "l" in o:
        col = lbl[:, ix0 + 1].copy()
        out[:, :ix0] = col[:, None]
    if "r" in o:
        col = lbl[:, ix0 + PW - 2].copy()
        out[:, ix0 + PW:] = col[:, None]
    if "t" in o:
        row = out[iy0 + 1].copy()
        out[:iy0] = row[None, :]
    if "b" in o:
        row = out[iy0 + PH - 2].copy()
        out[iy0 + PH:] = row[None, :]
    R = E & ~inside & (out >= 0)
    if not R.any():
        return [], []
    fills = []
    for ci in np.unique(out[R]):
        m = ndi.binary_dilation(R & (out == ci), iterations=1) & E & ~inside
        m |= R & (out == ci)
        if m.sum() < 8:
            continue
        sl = ndi.find_objects(m.astype(np.int32))[0]
        a0, a1 = max(0, sl[0].start - 2), min(H, sl[0].stop + 2)
        b0, b1 = max(0, sl[1].start - 2), min(W, sl[1].stop + 2)
        rings = F._rings_from_mask(m[a0:a1, b0:b1], b0 + x0, a0 + y0, sigma=1.0, tol=0.6)
        if rings:
            fills.append(F.Fill(cols[ci], rings, -1, "edge", float(m.sum())))
    # strokes ending on an open edge run on straight
    strokes = []
    bx = polys_bbox(L.extent)
    for s in (sub.strokes if L.edge_lines else []):
        if s.closed or len(s.pts) < 3:
            continue
        P = np.asarray(s.pts, float)
        for e in (0, 1):
            p = P[0] if e == 0 else P[-1]
            q = P[min(3, len(P) - 1)] if e == 0 else P[max(-4, -len(P))]
            t = p - q
            n = np.linalg.norm(t)
            if n < 1e-6:
                continue
            t = t / n
            hit = (("l" in o and p[0] < 3 and t[0] < -0.3) or ("r" in o and p[0] > PW - 3 and t[0] > 0.3)
                   or ("t" in o and p[1] < 3 and t[1] < -0.3) or ("b" in o and p[1] > PH - 3 and t[1] > 0.3))
            if not hit:
                continue
            lim = []
            for k, (lo, hi) in enumerate(((bx[0], bx[2]), (bx[1], bx[3]))):
                if t[k] > 1e-6:
                    lim.append((hi - p[k]) / t[k])
                elif t[k] < -1e-6:
                    lim.append((lo - p[k]) / t[k])
            Lm = max(0.0, min(lim) if lim else 0.0)
            if Lm < 2:
                continue
            w = s.widths[0 if e == 0 else -1]
            strokes.append(F.Stroke(s.color, [p.tolist(), (p + t * Lm).tolist()], [w, w], False, "edge"))
    return fills, strokes


def _ellipse_poly(cx, cy, rx, ry, deg, n=160):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    X, Y = rx * np.cos(a), ry * np.sin(a)
    return np.c_[cx + X * c - Y * s, cy + X * s + Y * c]


def _ell_chunks(set_name: str, L: Lay, sub: F.Fitted, ids, cols):
    """An edge-cut boulder continued beyond the painting: its own flat colours smeared outward inside its
    ellipse, and its outline continued along the ellipse."""
    cx, cy, rx, ry, deg = L.ell
    E = _ellipse_poly(cx, cy, rx, ry, deg)
    x0, y0 = int(min(E[:, 0].min(), 0)) - 4, int(min(E[:, 1].min(), 0)) - 4
    x1, y1 = int(max(E[:, 0].max(), PW)) + 4, int(max(E[:, 1].max(), PH)) + 4
    H, W = y1 - y0, x1 - x0
    lbl = rasterise_fills(sub.fills, (H, W), ox=x0, oy=y0, ids=ids)
    inside = np.zeros((H, W), bool)
    inside[-y0:-y0 + PH, -x0:-x0 + PW] = True
    lbl[~inside] = -1
    Em = poly_mask([E.tolist()], (H, W), x0, y0)
    R = Em & ~inside
    if not R.any():
        return []
    known = lbl >= 0
    full = F._fill_from_nearest(lbl, ~known) if known.any() else lbl
    out = []
    for ci in np.unique(full[R]):
        m = ndi.binary_dilation(R & (full == ci), iterations=2) & Em
        if m.sum() < 8:
            continue
        sl = ndi.find_objects(m.astype(np.int32))[0]
        a0, a1 = max(0, sl[0].start - 2), min(H, sl[0].stop + 2)
        b0, b1 = max(0, sl[1].start - 2), min(W, sl[1].stop + 2)
        rings = F._rings_from_mask(m[a0:a1, b0:b1], b0 + x0, a0 + y0, sigma=1.2, tol=0.6)
        if rings:
            out.append(F.Fill(cols[ci], rings, -1, "ell", float(m.sum())))
    cf = empty_like(sub)
    cf.fills = out
    # the outline: the stretch of the ellipse that lies outside the painting (+ a short lap inside)
    long_s = [s for s in sub.strokes if len(s.pts) > 4]
    w = float(np.median([np.mean(s.widths) for s in long_s])) if long_s else 3.0
    w = max(w, 2.6)
    col = sorted(long_s, key=lambda s: -len(s.pts))[0].color if long_s else "#2a1410"
    Ed = _ellipse_poly(cx, cy, rx, ry, deg, 720)
    outm = (Ed[:, 0] < 1) | (Ed[:, 0] > PW - 1) | (Ed[:, 1] > PH - 1) | (Ed[:, 1] < 1)
    runs, cur = [], []
    for i in range(len(Ed) * 2):
        j = i % len(Ed)
        if outm[j]:
            cur.append(Ed[j])
        elif cur:
            runs.append(cur)
            cur = []
        if i >= len(Ed) and not outm[j] and not cur:
            break
    strokes = []
    for r in runs:
        if len(r) < 3:
            continue
        P = np.asarray(r)
        strokes.append(F.Stroke(col, P[::3].round(2).tolist(), [w] * len(P[::3]), False, "ell"))
    cf.strokes = strokes
    return [(cf, [[E.tolist()]])]


# ============================================================================ building a layer (copied + extended)

def build_layer(set_name: str, L: Lay) -> Built:
    if L.ell == "auto":
        _resolve_ells()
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
    ids = colour_ids(f)
    cols = {v: k for k, v in ids.items()}
    nearer = np.isin(pm, [k for k, v in names.items() if zs[v] < L.z and v not in draw])
    Eext = poly_mask(ext) if ext else np.ones((PH, PW), bool)
    pre = L.pre(set_name, L, f) if L.pre is not None else []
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
        edge = []
        if L.outside and ext:
            ef, es = _edge_smear(set_name, L, sub, ids, cols)
            ce = empty_like(f)
            ce.fills, ce.strokes = ef, es
            edge = [(ce, [ext])]
            info["edge_fills"] = len(ef)
        ell = _ell_chunks(set_name, L, sub, ids, cols) if L.ell else []
        body = replace(sub, strokes=sub.strokes + extra)
        clip = [ext] if ext else []
        ext_chunks = _apply_ops([(cf, clip), (body, clip)], L.ops, f)
        chunks = edge + ell + [(cf, clip)] + pre + ext_chunks + ([(body, clip)] if L.body else [])
    elif L.complete in ("sky", "none"):
        if L.complete == "sky":
            base, _ = _water_colours(sub)
            sub = replace(empty_like(f), fills=[r for r in sub.fills if r.color == base])
        clip = [ext] if ext else []
        chunks = pre + _apply_ops([(sub, clip)], L.ops, f) + ([(sub, clip)] if L.body else [])
    elif L.complete == "sea":
        groups, sinfo = sea_chunks(set_name, L, sub)
        info.update(sinfo)
        x0, y0, x1, y1 = polys_bbox(L.extent)
        boxes = {}
        for g, ch in groups.items():
            bb = _layer_box(replace(L, extent=None), ch)
            boxes[g] = (x0, math.floor(bb[1]) - 2, x1, math.ceil(bb[3]) + 2)
        b = Built(L, [], (x0, y0, x1, y1), info)
        b.groups, b.boxes = groups, boxes
        b.info["build_s"] = round(time.perf_counter() - t0, 2)
        return b
    else:
        raise KeyError(L.complete)
    b = Built(L, chunks, _layer_box(L, chunks), info)
    b.info["build_s"] = round(time.perf_counter() - t0, 2)
    return b


SEA_GROUPS = ("swell", "foam0", "foam1", "foam2")


def sea_chunks(set_name, L, sub, n_foam=3, density_k=1.0):
    """sets_fit.sea_chunks with this module's SPECS (marks of one sea band, completed by cloning, split into
    drift groups; the strip is horizontally periodic over its extent)."""
    S = SPECS[set_name]
    f = part_fit(set_name)
    pm, names, zs = owner_map(set_name)
    water_parts = [k for k, v in names.items() if v in (L.draw or ())]
    whole = f.select(set(L.draw))
    base, foam = _water_colours(whole)
    x0, y0, x1, y1 = (int(round(v)) for v in polys_bbox(L.extent))
    W, H = x1 - x0, y1 - y0

    def watery(c):
        r_, g_, b_ = (int(c[i:i + 2], 16) for i in (1, 3, 5))
        return (b_ >= r_ and max(r_, g_, b_) > 90) or min(r_, g_, b_) > 212
    marks = [r for r in all_records(sub) if not (isinstance(r, F.Fill) and r.color == base and r.area > 1500)
             and watery(getattr(r, "color", "#000000")) and (S.horizon is None or rec_centroid(r)[1] > S.horizon)]
    vis = np.zeros((H, W), bool)
    ia0, ia1 = max(0, x0), min(PW, x1)
    ja0, ja1 = max(0, y0), min(PH, y1)
    if ia1 > ia0 and ja1 > ja0:
        vis[ja0 - y0:ja1 - y0, ia0 - x0:ia1 - x0] = np.isin(pm[ja0:ja1, ia0:ia1], water_parts)
    R = ~vis
    occ = np.zeros((H, W), bool)
    for r in marks:
        bx0, by0, bx1, by1 = rec_bbox(r)
        gx0, gy0, gx1, gy1 = int(bx0 - x0) - 2, int(by0 - y0) - 2, int(bx1 - x0) + 3, int(by1 - y0) + 3
        occ[max(0, gy0):max(0, gy1), max(0, gx0):max(0, gx1)] = True
    yh = S.horizon if L.horizon else None
    rng = np.random.default_rng(abs(L.seed + int(y0)))
    area = {}
    for r in whole.fills:
        area[r.color] = area.get(r.color, 0.0) + r.area
    tot = sum(area.values()) or 1.0
    water_cols = {c for c, a in area.items() if a / tot > 0.004 and watery(c)}

    def is_src(r):
        return (getattr(r, "color", "") in water_cols and isinstance(r, (F.Fill, F.Dot)) and r.color != base
                and getattr(r, "area", 0.0) <= L.max_src_area)
    src = [r for r in marks if is_src(r)]
    n_vis = max(1, int(vis.sum()))
    dens = density_k * len(src) / n_vis
    spacing = 1.0 / math.sqrt(max(dens, 1e-9))
    clones = _sea_like_clone(src, R, lambda r: True, rng, yh, dens, spacing * 0.35, x0, y0, period=W, avoid=occ,
                             max_dy=60.0)
    allm = marks + clones
    wrapped = []
    for r in allm:
        bx0, _, bx1, _ = rec_bbox(r)
        g = from_records(empty_like(f), [r])
        for cond, dx in ((bx1 > x1, -W), (bx0 < x0, W)):
            if cond:
                wrapped.append(all_records(translate(g, dx, 0))[0])
    allm += wrapped
    groups = {g: [] for g in SEA_GROUPS}
    for r in allm:
        col = getattr(r, "color", "")
        cx, cy = rec_centroid(r)
        hsh = int(hashlib.md5(f"{round(cx) % W}:{round(cy)}".encode()).hexdigest(), 16)
        if col in foam:
            groups[f"foam{hsh % n_foam}"].append(r)
        else:
            groups["swell"].append(r)
    out = {g: [(from_records(f, v), [])] for g, v in groups.items() if v}
    return out, {"marks": len(marks), "clones": len(clones), "density_per_100px2": round(dens * 1e4, 3),
                 "base": base, "foam": foam, "period": W}


# ============================================================================ disk cache (atomic) + built layers

def _ckey(*parts) -> str:
    return "_".join(str(p) for p in parts).replace("/", "-").replace(" ", "")


def _disk_sprite(key: str, make) -> Sprite:
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{SRC_HASH}_{key}.npz"
    if p.exists():
        try:
            z = np.load(p, allow_pickle=False)
            return Sprite(str(z["name"]), z["rgba"], tuple(float(v) for v in z["pivot"]), float(z["ppu"]))
        except Exception:   # a damaged file is rebuilt
            pass
    sp = make()
    tmp = CACHE / f".{p.stem}.tmp{os.getpid()}.npz"
    with open(tmp, "wb") as fh:
        np.savez(fh, name=np.array(sp.name), rgba=sp.rgba, pivot=np.array(sp.pivot, float), ppu=np.array(sp.px_per_unit))
    os.replace(tmp, p)
    return sp


def _disk_json(key: str, make) -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{SRC_HASH}_{key}.json"
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            pass
    d = make()
    tmp = CACHE / f".{p.stem}.tmp{os.getpid()}.json"
    tmp.write_text(json.dumps(d))
    os.replace(tmp, p)
    return d


@lru_cache(maxsize=None)
def built(set_name: str) -> dict:
    return {L.name: build_layer(set_name, L) for L in SPECS[set_name].layers}


@lru_cache(maxsize=None)
def built_layer(set_name: str, layer: str) -> Built:
    if set_name in _BUILT_ALL:
        return built(set_name)[layer]
    return build_layer(set_name, spec_of(set_name, layer))


_BUILT_ALL: set = set()


def spec_of(set_name: str, layer: str) -> Lay:
    return next(L for L in SPECS[set_name].layers if L.name == layer)


@lru_cache(maxsize=None)
def layer_meta(set_name: str) -> dict:
    """Per layer: canvas box, drift groups and their boxes (from the disk cache when present)."""
    def make():
        out = {}
        for L in SPECS[set_name].layers:
            b = built_layer(set_name, L.name)
            out[L.name] = {"box": list(b.box), "groups": list(b.groups) if b.groups else [],
                           "boxes": {g: list(v) for g, v in (b.boxes or {}).items()},
                           "info": {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in b.info.items()}}
        return out
    return _disk_json(_ckey(img_hash(set_name), set_name, "meta"), make)


ANIM: dict = {}   # (set, layer) -> {"warp": fn(state) -> point map, "pivot": painting px, "states": n, "box_pad": px}


@lru_cache(maxsize=None)
def sprite(set_name: str, layer: str, group: str | None = None, state: int = 0) -> Sprite:
    def make():
        b = built_layer(set_name, layer)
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
    return _disk_sprite(_ckey(img_hash(set_name), set_name, layer, group, state), make)


def _place(set_name, layer, dx=0.0, dy=0.0, state=0, tag=None, z=None, **kw) -> Placed:
    L = spec_of(set_name, layer)
    hook = ANIM.get((set_name, layer), {})
    sp = sprite(set_name, layer, None, state)
    px, py = hook.get("pivot", (PCX, PCY))
    x, y = wpos(px, py)
    return Placed(sp, x + dx, y + dy, L.z if z is None else z, tag=tag or f"set:{layer}", **kw)


def _states(t: float, n: int, fps: float = 12.0, seq=None) -> int:
    k = int(math.floor(t * fps + 1e-6))
    if seq is not None:
        return seq[k % len(seq)]
    return k % n


def _frac(x):
    return x - math.floor(x)


# ============================================================================ procedural light sprites

@lru_cache(maxsize=None)
def glow_sprite(name: str, r: float, color=(255, 200, 120), power: float = 1.6, ppu: float = 1.0, alpha=1.0) -> Sprite:
    """A soft round glow (for "add" blending): radius r world units, falloff (1 - d/r)^power."""
    R = max(2, int(math.ceil(r * ppu)))
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32)
    d = np.sqrt(xx * xx + yy * yy) / (r * ppu)
    a = np.clip(1.0 - d, 0, 1) ** power * alpha
    rgba = np.zeros(a.shape + (4,), np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = color
    rgba[..., 3] = np.clip(a * 255, 0, 255).astype(np.uint8)
    return Sprite(name, rgba, (float(R), float(R)), ppu)


@lru_cache(maxsize=None)
def star_sprite(name: str, r: float, color=(255, 250, 235), ppu: float = 2.0) -> Sprite:
    """A four-point glint: two thin crossed streaks and a round core (for "add")."""
    R = max(3, int(math.ceil(r * ppu)))
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32) / (r * ppu)
    core = np.exp(-(xx * xx + yy * yy) / 0.012)
    h = np.exp(-(yy * yy) / 0.0009) * np.clip(1 - np.abs(xx), 0, 1) ** 2
    v = np.exp(-(xx * xx) / 0.0009) * np.clip(1 - np.abs(yy), 0, 1) ** 2
    d1 = np.exp(-((xx - yy) ** 2) / 0.0012) * np.clip(1 - np.hypot(xx, yy) * 1.8, 0, 1) ** 2
    d2 = np.exp(-((xx + yy) ** 2) / 0.0012) * np.clip(1 - np.hypot(xx, yy) * 1.8, 0, 1) ** 2
    a = np.clip(core + h + v + 0.5 * (d1 + d2), 0, 1)
    rgba = np.zeros(a.shape + (4,), np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = color
    rgba[..., 3] = (a * 255).astype(np.uint8)
    return Sprite(name, rgba, (float(R), float(R)), ppu)


def _hex_rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


# ============================================================================ SET 1: the beach (set_beach.png)
B_SKY, B_SEA, B_SEA2, B_FOAM = "#7ec3fc", "#03b6c4", "#04a7c2", "#fdecdc"
B_SAND, B_SAND2 = "#fcc08d", "#eab591"
B_GREY, B_GREY2, B_SHADOW, B_SHADE = "#c3b0b0", "#debcac", "#6f647c", "#91777d"
B_WOOD = ("#cf753d", "#ae7d6a", "#915c3f")
B_GROUNDCOL = (B_SAND, B_SAND2, B_GREY, B_GREY2, B_SHADOW, B_SHADE)
B_H = 590.0                   # horizon (painting y)
B_YF = 2185.0                 # the hero stone's contact row: the subject plane (z = 0)


def beach_z(y: float) -> float:
    """Depth of the beach ground plane at painting row y (camera eye on the horizon)."""
    return 1000.0 * ((B_YF - B_H) / max(y - B_H, 1.0) - 1.0)


# ground strips: (name, first row, last row, z). Every stone goes WHOLE to the strip of its contact (bottom)
# row; a strip sits at the depth of its farthest row, so it is behind everything standing on it.
B_STRIPS = [("g1", 820.0, 1060.0, 4800.0), ("g2", 1060.0, 1400.0, round(beach_z(1060.0), 1)),
            ("g3", 1400.0, 1600.0, round(beach_z(1400.0), 1)), ("g4", 1600.0, 1900.0, round(beach_z(1600.0), 1)),
            ("g5", 1900.0, 2200.0, round(beach_z(1900.0), 1)), ("g6", 2200.0, 2688.0, round(beach_z(2200.0), 1))]
# the nearest boulders, each its own piece: (name, seed point, hint ellipse (cx, cy, rx, ry), z)
B_STONES = [("stone_C", (1250, 2610), (1235, 2650, 330, 195), -260.0),
            ("stone_A", (300, 2450), (300, 2500, 420, 305), -240.0),
            ("stone_B", (1000, 2250), (1002, 2290, 362, 212), round(beach_z(2500.0), 1)),
            ("stone_E", (600, 2010), (622, 2050, 256, 138), 0.0),
            ("stone_F", (1250, 1960), (1268, 2005, 268, 168), round(beach_z(2170.0), 1)),
            ("stone_D", (430, 1760), (432, 1825, 330, 186), round(beach_z(2010.0), 1))]
B_SHORE_T = [(-10, 832), (450, 812), (900, 792), (1530, 770)]
B_SHORE_B = [(-10, 880), (450, 856), (900, 836), (1530, 812)]
B_CART = [(680, 905), (690, 935), (800, 930), (800, 1000), (818, 1048), (842, 1044), (852, 962), (985, 942),
          (992, 1004), (1050, 1062), (1150, 1052), (1185, 1012), (1240, 1004), (1262, 1044), (1322, 1068),
          (1402, 1064), (1462, 1012), (1484, 900), (1484, 822), (1530, 800), (1530, 288), (1470, 278), (1428, 281),
          (1420, 330), (1210, 356), (1150, 366), (1020, 372), (1002, 352), (958, 356), (952, 450), (928, 460),
          (924, 830), (860, 855)]
B_CARGO = [(985, 655), (1200, 625), (1210, 768), (980, 778)]
B_SACK_F = [(1030, 1118), (1100, 1078), (1300, 1088), (1400, 1106), (1472, 1146), (1494, 1240), (1474, 1300),
            (1474, 1380), (1522, 1500), (1522, 1598), (1200, 1598), (1000, 1580), (936, 1548), (952, 1440),
            (972, 1300), (988, 1200)]
B_SACK_B = [(808, 1150), (838, 1078), (898, 1036), (1000, 1014), (1112, 1016), (1194, 1048), (1214, 1094),
            (1100, 1080), (1030, 1118), (988, 1200), (972, 1300), (958, 1410), (870, 1404), (798, 1392), (786, 1330),
            (810, 1250)]
B_HEADLAND = [(850, 596), (900, 576), (950, 558), (1000, 548), (1050, 520), (1100, 498), (1200, 466), (1268, 436),
              (1278, 392), (1336, 392), (1344, 452), (1396, 412), (1400, 336), (1448, 336), (1452, 416), (1530, 396),
              (1530, 596)]
B_CLOUD = rect(80, 105, 890, 365)
B_XE, B_YE = 440.0, 420.0     # travel beyond the left / right and bottom edges


@lru_cache(maxsize=None)
def _beach_outline_ink():
    """Ink of the OUTLINES only (long, closed or heavy strokes and solid blacks): the hatching inside a stone
    is left out, so every stone is one closed free region."""
    f = plain_fit("beach")
    m = np.zeros((PH, PW), np.uint8)
    for s in f.strokes:
        P = np.asarray(s.pts, float)
        L = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) if len(P) > 1 else 0.0
        w = float(np.mean(s.widths))
        if s.closed or L > 46 or w > 2.8:
            Q = np.round(P * 16 - 8).astype(np.int32)
            cv2.polylines(m, [Q], s.closed, 1, thickness=max(1, int(round(w))), lineType=cv2.LINE_8, shift=4)
    for b in f.blacks:
        pts = [np.round(np.asarray(q, float) * 16 - 8).astype(np.int32) for q in b.rings]
        cv2.fillPoly(m, pts, 1, shift=4)
    return m.astype(bool)


@lru_cache(maxsize=None)
def _beach_regions():
    """Free regions between outlines: labels, per-label bottom row and area."""
    inkm = _beach_outline_ink()
    free = ~ndi.binary_dilation(inkm, iterations=1)
    lab, n = ndi.label(free)
    idx = np.arange(1, n + 1)
    yy = np.broadcast_to(np.arange(PH)[:, None], (PH, PW))
    bottom = np.asarray(ndi.maximum(yy, lab, idx), float)
    top = np.asarray(ndi.minimum(yy, lab, idx), float)
    area = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    return lab, bottom, top, area


@lru_cache(maxsize=None)
def _stone_ell(name: str) -> np.ndarray:
    cx, cy, rx, ry = next(e for nm, s, e, z in B_STONES if nm == name)
    return poly_mask([ellipse(cx, cy, rx * 1.08, ry * 1.08)])


@lru_cache(maxsize=None)
def _stone_voronoi() -> np.ndarray:
    """Index of the boulder whose (normalised) hint ellipse is nearest, per pixel: splits regions that run
    from one boulder into its neighbour through a gap in the outline."""
    yy, xx = np.mgrid[0:PH, 0:PW].astype(np.float32)
    D = [((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 for nm, s, (cx, cy, rx, ry), z in B_STONES]
    return np.argmin(np.stack(D), axis=0)


@lru_cache(maxsize=None)
def _beach_stone_mask(name: str) -> np.ndarray:
    seed, (cx, cy, rx, ry), z = next((s, e, z) for nm, s, e, z in B_STONES if nm == name)
    lab, bottom, top, area = _beach_regions()
    E = poly_mask([ellipse(cx, cy, rx * 1.08, ry * 1.08)])
    ids = np.unique(lab[E])
    ids = ids[ids > 0]
    keep = []
    for i in ids:
        a = area[i - 1]
        if a > 4.0 * rx * ry * math.pi:
            continue
        frac = float((lab[E] == i).sum()) / a
        if frac >= 0.3:
            keep.append(i)
    m = np.isin(lab, keep) & (_stone_voronoi() == [nm for nm, *_ in B_STONES].index(name))
    if m.sum() < 0.3 * math.pi * rx * ry:
        m = poly_mask([ellipse(cx, cy, rx, ry)])
    m = ndi.binary_fill_holes(ndi.binary_closing(m, iterations=3))
    ink_all = rasterise_ink(plain_fit("beach"), (PH, PW))
    hm = m | (ndi.binary_dilation(m, iterations=6) & ink_all)
    hm = ndi.binary_fill_holes(hm)
    return hm


@lru_cache(maxsize=None)
def _beach_ground_map() -> np.ndarray:
    """Strip index (0..5) of every ground pixel below the shore; -1 elsewhere."""
    lab, bottom, top, area = _beach_regions()
    edges = np.array([s[2] for s in B_STRIPS[:-1]])   # strip k = [edges[k-1], edges[k])
    yy = np.broadcast_to(np.arange(PH)[:, None], (PH, PW)).astype(float)
    by_px = np.digitize(yy, edges)
    is_obj = (area < 60000) & ((bottom - top) < 520)
    lab_strip = np.digitize(bottom, edges)
    out = np.where((lab > 0) & np.r_[False, is_obj][lab], np.r_[0, lab_strip][lab], by_px).astype(np.int32)
    unknown = lab == 0
    out[unknown] = -1
    out = F._fill_from_nearest(out, unknown).astype(np.int32)
    below = ~poly_mask([strip([(-10, -10), (1530, -10)], B_SHORE_B, None, 1530)])
    out[~below] = -1
    return out


def _gmask(k):
    return lambda: _beach_ground_map() == k


@lru_cache(maxsize=None)
def _beach_sources():
    """Stones that may be cloned into the extensions: whole free regions inside one strip with their shadow."""
    lab, bottom, top, area = _beach_regions()
    gm = _beach_ground_map()
    pm, names, zs = owner_map("beach")
    gid = {v: k for k, v in names.items()}
    ground_ids = [gid[s[0]] for s in B_STRIPS]
    objs = ndi.find_objects(lab)
    out = {s[0]: [] for s in B_STRIPS}
    for i, sl in enumerate(objs):
        if sl is None:
            continue
        a = area[i]
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if a < 160 or a > 40000 or h > 300 or w > 520 or w < 10 or h < 6:
            continue
        if sl[0].start < 10 or sl[1].start < 10 or sl[1].stop > PW - 10 or sl[0].stop > PH - 10:
            continue
        y0, y1 = max(0, sl[0].start - 14), min(PH, sl[0].stop + int(0.35 * h) + 14)
        x0, x1 = max(0, sl[1].start - 14), min(PW, sl[1].stop + int(0.2 * w) + 14)
        m = lab[y0:y1, x0:x1] == i + 1
        if m.sum() < 0.45 * h * w:        # not a rounded stone
            continue
        sh = np.zeros_like(m)
        dy, dx = int(0.22 * h), int(0.1 * w)
        sh[dy:, dx:] = m[:m.shape[0] - dy, :m.shape[1] - dx]
        mm = ndi.binary_dilation(m | sh, iterations=4)
        if not np.isin(pm[y0:y1, x0:x1][mm], ground_ids).all():
            continue
        k = int(np.bincount(gm[y0:y1, x0:x1][m].clip(0)).argmax())
        ys, xs = np.nonzero(mm)
        hull = cv2.convexHull(np.c_[xs + x0, ys + y0].astype(np.int32)).reshape(-1, 2).astype(float)
        out[B_STRIPS[k][0]].append({"poly": hull.tolist(), "cx": float((sl[1].start + sl[1].stop) / 2),
                                    "bottom": float(sl[0].stop), "w": float(w), "h": float(h), "area": int(a)})
    return out


@lru_cache(maxsize=None)
def _strip_hole_polys(name: str):
    """Outline polygons (painting px) of the part of a ground strip hidden by nearer owners (boulders, sacks,
    cart), slightly grown, within the strip's rows."""
    pm, names, zs = owner_map("beach")
    k = [s[0] for s in B_STRIPS].index(name)
    ya, yb, z = B_STRIPS[k][1], B_STRIPS[k][2], B_STRIPS[k][3]
    nearer = [pid for pid, nm in names.items() if zs[nm] < z and not nm.startswith("g")]
    gm = _beach_ground_map()
    m = np.isin(pm, nearer)
    rows = np.zeros_like(m)
    rows[int(max(800, ya - 520)):int(min(PH, yb + 70))] = True
    m &= rows
    lab_, n_ = ndi.label(m)
    touch = np.unique(lab_[ndi.binary_dilation(gm == k, iterations=12) & m])
    m = np.isin(lab_, touch[touch > 0])
    m = ndi.binary_dilation(m, iterations=8)
    m = ndi.binary_opening(m, iterations=4)
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c.reshape(-1, 2).astype(float).tolist() for c in cs if cv2.contourArea(c) > 2500]


def _stamp_chunks(set_name, L, f):
    """Cloned stones (with their shadows) filling the strip's extension beyond the painting, row by row in
    perspective, over a sand-coloured base."""
    srcs_all = _beach_sources()
    name = L.name
    srcs = sorted(srcs_all.get(name, []), key=lambda s: -s["area"])[:60]
    if len(srcs) < 4:     # borrow from the neighbouring strips
        k = [s[0] for s in B_STRIPS].index(name)
        for j in (k - 1, k + 1):
            if 0 <= j < len(B_STRIPS):
                srcs += sorted(srcs_all[B_STRIPS[j][0]], key=lambda s: -s["area"])[:30]
    if not srcs:
        return []
    ground = f.select({s[0] for s in B_STRIPS})
    pools = {}
    ya, yb = next((a, b) for nm, a, b, z in B_STRIPS if nm == name)
    regions = [(-B_XE - 40, 0.0), (PW + 0.0, PW + B_XE + 40)]
    rng = np.random.default_rng(abs(hash(name)) % 2 ** 32 if False else sum(map(ord, name)) * 7919)
    base = empty_like(f)
    rows_y1 = yb + (B_YE if name == "g6" else 0.0)
    polys = [rect(-B_XE - 40, ya - 6, 0.5, rows_y1 + 4), rect(PW - 0.5, ya - 6, PW + B_XE + 40, rows_y1 + 4)]
    if name == "g6":
        polys.append(rect(-B_XE - 40, PH - 0.5, PW + B_XE + 40, PH + B_YE + 4))
    base.fills = [F.Fill(B_SAND, [list(map(list, p)) for p in polys], -3, "stamp_base", 0.0)]
    out = [(base, [])]
    placed = []
    spans = [(-B_XE - 40, 0.0, ya, yb), (PW + 0.0, PW + B_XE + 40, ya, yb)]
    if name == "g6":
        spans.append((-B_XE - 40, PW + B_XE + 40, PH - 10, PH + B_YE))
    for (x0, x1, r0, r1) in spans:
        y = r0 + 4
        while y < r1 + 30:
            s0 = srcs[int(rng.integers(len(srcs)))]
            sc = float(np.clip((y - B_H) / max(s0["bottom"] - B_H, 1.0), 0.55, 1.9))
            x = x0 - s0["w"] * sc * rng.uniform(0.1, 0.6)
            while x < x1 + 20:
                s = srcs[int(rng.integers(len(srcs)))]
                sc = float(np.clip((y - B_H) / max(s["bottom"] - B_H, 1.0), 0.55, 1.9))
                yy = y + rng.uniform(-0.12, 0.12) * s["h"] * sc
                placed.append((yy, s, sc, x + s["w"] * sc / 2))
                x += s["w"] * sc * rng.uniform(0.72, 1.0)
            y += float(np.mean([s["h"] for s in srcs])) * sc * rng.uniform(0.42, 0.6)
    # under the nearer boulders and sacks: the same stamped shingle (not a flat smear), clipped to the hole
    holes = _strip_hole_polys(name)
    if holes:
        hb = empty_like(f)
        hb.fills = [F.Fill(B_SAND, holes, -3, "stamp_base", 0.0)]
        out.append((hb, [holes]))
        hp = []
        hx0 = min(p[0] for P in holes for p in P)
        hx1 = max(p[0] for P in holes for p in P)
        hy0 = min(p[1] for P in holes for p in P)
        hy1 = max(p[1] for P in holes for p in P)
        y = hy0 - 20
        while y < hy1 + 40:
            s0 = srcs[int(rng.integers(len(srcs)))]
            sc = float(np.clip((y - B_H) / max(s0["bottom"] - B_H, 1.0), 0.55, 1.9))
            x = hx0 - s0["w"] * sc * rng.uniform(0.1, 0.6)
            while x < hx1 + 20:
                s = srcs[int(rng.integers(len(srcs)))]
                sc = float(np.clip((y - B_H) / max(s["bottom"] - B_H, 1.0), 0.55, 1.9))
                hp.append((y + rng.uniform(-0.12, 0.12) * s["h"] * sc, s, sc, x + s["w"] * sc / 2))
                x += s["w"] * sc * rng.uniform(0.72, 1.0)
            y += float(np.mean([s["h"] for s in srcs])) * sc * rng.uniform(0.42, 0.6)
        hp.sort(key=lambda p: p[0])
        for yy, s, sc, tx in hp:
            key = id(s)
            if key not in pools:
                pools[key] = records_in(ground, [s["poly"]])
            fn = (lambda P, s=s, sc=sc, tx=tx, yy=yy: (np.asarray(P, float) - [s["cx"], s["bottom"]]) * sc + [tx, yy])
            out.append((xform(pools[key], fn, wk=math.sqrt(sc)), [holes]))
    placed.sort(key=lambda p: p[0])
    for yy, s, sc, tx in placed:
        key = id(s)
        if key not in pools:
            pools[key] = records_in(ground, [s["poly"]])
        sub = pools[key]
        fn = (lambda P, s=s, sc=sc, tx=tx, yy=yy: (np.asarray(P, float) - [s["cx"], s["bottom"]]) * sc + [tx, yy])
        g = xform(sub, fn, wk=math.sqrt(sc))
        clip = np.asarray(fn(np.asarray(s["poly"], float))).tolist()
        out.append((g, [[clip]]))
    return out


def _beach_spec() -> SetSpec:
    sea_cols = (B_SEA, B_SEA2)
    owners = []
    for nm, seed, e, z in B_STONES:
        owners.append((nm, z, Own([], mask=(lambda nm=nm: _beach_stone_mask(nm)))))
    owners += [("sack_front", round(beach_z(1590.0), 1), Own([B_SACK_F])),
               ("sack_back", round(beach_z(1395.0), 1), Own([B_SACK_B])),
               ("cart", 2400.0, [Own([B_CARGO]), Own([B_CART], excl=(B_SKY,) + sea_cols + (B_FOAM,) + B_GROUNDCOL)])]
    for k, (nm, a, b, z) in reversed(list(enumerate(B_STRIPS))):
        owners.append((nm, z, Own([], mask=_gmask(k))))
    shore_poly = strip(B_SHORE_T, B_SHORE_B, None, 1530)
    owners += [("shore", 5600.0, Own([shore_poly])),
               ("sea", 7000.0, Own([strip([(-10, B_H - 4), (1530, B_H - 4)], B_SHORE_T, None, 1530)])),
               ("headland", 25000.0, Own([B_HEADLAND], excl=(B_SKY,))),
               ("cloud", 40000.0, Own([B_CLOUD], excl=(B_SKY,))),
               ("sky", 60000.0, Own([rect(-10, -10, 1530, B_H + 4)], excl=sea_cols))]
    XE = B_XE
    layers = [Lay("sky", 60000.0, ("sky",), [rect(-2600, -2400, PW + 2600, 1400)], "sky", scale=0.25,
                  ops=[("fill", [rect(-2600, -2400, PW + 2600, 1400)], B_SKY)], open_edges="lrt"),
              Lay("cloud", 40000.0, ("cloud",), [B_CLOUD], "none", scale=0.8),
              Lay("headland", 25000.0, ("headland",), [B_HEADLAND[:-1] + [(PW + 700, 380), (PW + 700, 600), (850, 600)]],
                  "flat", False, [("shift", [rect(1180, 330, PW, 600)], (330, 0), 2, [rect(PW - 1, 300, PW + 700, 600)])],
                  scale=0.8, open_edges="r"),
              Lay("sea_base", 30000.0, ("sea_base",), [rect(-2600, B_H - 0.5, PW + 2600, 1500)], "none",
                  ops=[("fill", [rect(-2600, B_H - 0.5, PW + 2600, 1500)], B_SEA)], scale=0.25, open_edges="lr")]
    for i, (y0, y1, z) in enumerate([(B_H, 650, 20000.0), (650, 720, 13000.0), (720, 790, 9000.0), (790, 900, 7000.0)]):
        layers.append(Lay(f"sea_{i + 1}", z, ("sea",), [rect(-1200, max(y0, B_H + 1.5), PW + 1200, y1)], "sea",
                          band=(y0 if i else 0, y1), scale=1.0, open_edges="lr", seed=11 * i + 3))
    layers.append(Lay("shore", 5600.0, ("shore",), [[(-XE - 40, 826), (450, 806), (900, 786), (PW + XE + 40, 750),
                                                         (PW + XE + 40, 840), (900, 864), (450, 884), (-XE - 40, 908)]],
                      "flat", False, outside="lr", scale=1.0, open_edges="lr"))
    for k, (nm, a, b, z) in enumerate(B_STRIPS):
        top = max(800.0, a - 520.0)
        bot = (b + 70.0) if nm != "g6" else PH + B_YE
        ext = [rect(-XE - 40, top, PW + XE + 40, bot)]
        layers.append(Lay(nm, z, (nm,), ext, "flat", False, scale=1.0 if k < 4 else 1.25, pre=_stamp_chunks,
                          open_edges="lr" + ("b" if nm == "g6" else "")))
    layers += [Lay("cart", 2400.0, ("cart",), [B_CART + [], rect(PW - 2, 270, PW + 160, 1070)], "flat", True,
                   outside="r", scale=1.0, open_edges="r"),
               Lay("sack_back", round(beach_z(1395.0), 1), ("sack_back",), [B_SACK_B], "flat", True, scale=1.25),
               Lay("sack_front", round(beach_z(1590.0), 1), ("sack_front",), [B_SACK_F, rect(PW - 2, 1440, PW + 120, 1600)],
                   "flat", True, outside="r", scale=1.25, open_edges="r")]
    for nm, seed, (cx, cy, rx, ry), z in reversed(B_STONES):
        ext = [ellipse(cx, cy, rx * 1.2, ry * 1.2)]
        ell = None
        if nm in ("stone_A", "stone_C", "stone_F"):
            ell = "auto"
        layers.append(Lay(nm, z, (nm,), ext, "none", scale=1.5, ell=ell))
    return SetSpec("beach", "set_beach.png", owners, layers, B_H)


SPECS["beach"] = _beach_spec()


@lru_cache(maxsize=None)
def _auto_ellipse(name: str):
    """Ellipse through the visible outline of an edge-cut boulder (its border pixels away from the frame)."""
    m = _beach_stone_mask(name).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea).reshape(-1, 2)
    keep = (c[:, 0] > 3) & (c[:, 0] < PW - 4) & (c[:, 1] > 3) & (c[:, 1] < PH - 4)
    (cx, cy), (a, b), ang = cv2.fitEllipse(c[keep].astype(np.float32))
    return float(cx), float(cy), float(a / 2 - 3), float(b / 2 - 3), float(ang)


def _resolve_ells():
    for L in SPECS["beach"].layers:
        if L.ell == "auto":
            L.ell = _auto_ellipse(L.name)
            cx, cy, rx, ry, deg = L.ell
            L.extent = [_ellipse_poly(cx, cy, rx + 8, ry + 8, deg).tolist()]


# ---------------------------------------------------------------------------- beach: life

B_SHIMMER = 6


def _shimmer_warp(y_top, y_bot, amp):
    def make(state):
        ph = 2 * math.pi * state / B_SHIMMER

        def fn(P):
            P = np.asarray(P, float)
            w = np.clip((y_bot - P[:, 1]) / max(y_bot - y_top, 1.0), 0, 1) ** 1.5
            dx = amp * w * np.sin(P[:, 1] / 7.0 + ph) * np.sin(P[:, 1] / 23.0 - 0.6 * ph)
            dy = 0.35 * amp * w * np.sin(P[:, 0] / 31.0 + ph)
            return P + np.c_[dx, dy]
        return fn
    return make


ANIM[("beach", "headland")] = {"warp": _shimmer_warp(330, 600, 2.6), "states": B_SHIMMER, "box_pad": 6.0}
ANIM[("beach", "g1")] = {"warp": _shimmer_warp(820, 1100, 1.6), "states": B_SHIMMER, "box_pad": 4.0}
B_GLINTS = [((1060, 2120), -170.0, 0.0), ((1180, 1880), 8.0, 0.37), ((515, 1690), 120.0, 0.71),
            ((300, 2265), -245.0, 0.19)]
B_SEA_SPARK = [((300, 700), 9000.0), ((760, 668), 13000.0), ((540, 760), 9000.0), ((140, 640), 20000.0),
               ((880, 735), 9000.0)]


def beach(t: float, cam: Camera | None = None, *, rest: bool = False, hero_gap: bool = True) -> list[Placed]:
    """The Mexican beach at time t. rest=True: the painting's own arrangement, no motion, all stones.
    hero_gap: leave out the boulder at ANCHORS["beach"]["hero_stone"] (the film places its own rock there;
    the sand under it is completed)."""
    S = "beach"
    out: list[Placed] = [_place(S, "sky"), _place(S, "cloud", dx=0.0 if rest else 4.5 * t)]
    sh = 0 if rest else _states(t, B_SHIMMER, 12.0)
    out.append(_place(S, "headland", state=sh))
    out.append(_place(S, "sea_base"))
    for i in range(1, 5):
        out += _surf_placed(S, f"sea_{i}", t, rest, i)
    out.append(_place(S, "shore", dy=0.0 if rest else 1.2 * K * math.sin(2 * math.pi * t / 3.2)))
    for nm, a, b, z in B_STRIPS:
        out.append(_place(S, nm, state=sh if nm == "g1" else 0))
        if nm == "g1":
            out.append(_place(S, "cart"))
        if nm == "g2":
            out.append(_place(S, "sack_back"))
        if nm == "g3":
            out.append(_place(S, "sack_front"))
    for nm, seed, e, z in reversed(B_STONES):
        if nm == "stone_E" and hero_gap and not rest:
            continue
        out.append(_place(S, nm, tag=f"set:{nm}"))
    if not rest:
        for k, ((X, Y), z, ph) in enumerate(B_GLINTS):
            u = _frac(t / 2.3 + ph)
            a = max(0.0, math.sin(math.pi * min(1.0, u / 0.22))) if u < 0.22 else 0.0
            if a > 0.02:
                x, y = wpos(X, Y)
                out.append(Placed(star_sprite("glint_b", 22.0), x, y, z - 1, opacity=0.9 * a, blend="add",
                                  scale_x=0.7 + 0.6 * a, scale_y=0.7 + 0.6 * a, tag="fx:glint"))
        for k, ((X, Y), z) in enumerate(B_SEA_SPARK):
            u = 0.5 + 0.5 * math.cos(2 * math.pi * (t / 0.9 + 0.31 * k))
            x, y = wpos(X, Y)
            m = lens.layer_scale(z, 1.0) or 1.0
            out.append(Placed(star_sprite("spark_b", 9.0), x, y, z - 1, opacity=0.85 * u ** 3, blend="add",
                              tag="fx:sea_spark"))
    return cull(out, cam)


def _surf_placed(S, layer, t, rest, i):
    """Sea band groups: the swell drifts slowly along the shore; foam lines roll in (down) and fade."""
    L = spec_of(S, layer)
    meta = layer_meta(S)[layer]
    x0, _, x1, _ = polys_bbox(L.extent)
    period_w = (x1 - x0) * K
    out = []
    for g in meta["groups"]:
        sp = sprite(S, layer, g)
        if rest:
            out.append(Placed(sp, 0.0, 0.0, L.z, tag=f"set:{layer}:{g}"))
            continue
        drift = (2.0 + 1.2 * i) * t * K
        off = drift % period_w
        dy, op = 0.0, 1.0
        if g.startswith("foam"):
            k = int(g[-1])
            u = _frac(t / (2.6 + 0.25 * i) + k / 3.0 + 0.17 * i)
            roll = (3.0 + 4.0 * i) * K
            dy = (u - 0.5) * roll
            op = 0.12 + 0.88 * math.sin(math.pi * u) ** 0.9
        else:
            dy = 0.6 * i * K * math.sin(2 * math.pi * (t / 3.4 + 0.2 * i))
        for kk in (-1, 0, 1):
            out.append(Placed(sp, off + kk * period_w, dy, L.z, opacity=op, tag=f"set:{layer}:{g}"))
    return out


# ============================================================================ SET 2: the gift counter (set_store.png)
S_CREAM, S_GOLDL, S_GOLD, S_BOX, S_BOXSIDE = "#fde2b4", "#fcd98c", "#f7b83c", "#eeaf6c", "#a26739"
S_BACK, S_BROWN, S_SHADOW, S_GREEN, S_RED = "#4f5373", "#966e69", "#767aa9", "#55772e", "#e9341e"
S_WALLCOLS = (S_CREAM, S_GOLDL, S_SHADOW)
S_BEHIND_REG = (S_BOX, S_BACK, S_CREAM, S_GOLDL, S_SHADOW)
S_SHELFCOLS = (S_CREAM, S_GOLDL, S_SHADOW, S_BROWN, S_BACK, S_BOX)
BOX_COLS_X = [528.0, 660.0, 795.0, 930.0, 1068.0, 1208.0, 1345.0]
BOX_ROWS_Y = [(860.0, 1028.0), (1048.0, 1212.0), (1236.0, 1398.0), (1428.0, 1582.0), (1618.0, 1772.0)]
BOX_Z = 325.0
# slots the register hides: drawn as copies of a visible box of the same row (dx in painting px)
BOX_COPY = {(3, 5): (3, 4), (4, 4): (4, 3), (4, 5): (4, 3)}
S_WINDOW = [(0, 368), (300, 540), (338, 556), (340, 1838), (0, 1846)]
S_SIGN = [(426, 470), (450, 452), (458, 400), (1108, 358), (1132, 382), (1210, 406), (1214, 604), (1192, 618),
          (1188, 668), (1142, 678), (502, 708), (486, 692), (466, 662), (426, 650)]
S_CHAINS = [band([(542, 18), (546, 404)], 24), band([(1084, 0), (1086, 368)], 22), rect(476, 12, 614, 88),
            rect(1030, -10, 1142, 48)]
SIGN_INNER = (492.0, 440.0, 1148.0, 650.0)      # the blank cream field inside the red frame (painting px)
S_GARLAND_T = [(-10, 58), (150, 88), (350, 165), (560, 185), (700, 105), (940, 105), (1100, 165), (1300, 95),
               (1450, 45), (1530, 25), (1530, 335), (1420, 292), (1300, 322), (1000, 332), (920, 382), (700, 382),
               (560, 352), (470, 402), (350, 422), (230, 392), (130, 372), (-10, 332)]
S_BAUBLES = [("bauble_1", rect(30, 215, 140, 404), (86, 222)), ("bauble_2", rect(208, 322, 324, 528), (266, 330)),
             ("bauble_3", rect(1360, 170, 1482, 386), (1420, 178))]
S_GARLAND_L = [(334, 738), (528, 738), (530, 905), (482, 962), (482, 1600), (366, 1600), (370, 950), (334, 905)]
S_GARLAND_R = [(1298, 650), (1530, 650), (1530, 885), (1494, 905), (1484, 1425), (1356, 1425), (1368, 905),
               (1298, 862)]
S_SHELF = [(384, 736), (1398, 736), (1398, 1884), (384, 1884)]
S_REG = [(998, 1838), (1088, 1832), (1098, 1700), (1188, 1620), (1236, 1614), (1458, 1614), (1462, 1600),
         (1520, 1596), (1520, 1806), (1464, 1806), (1452, 1904), (1340, 1966), (998, 1978)]
S_KEYS = [(1094, 1706), (1138, 1652), (1330, 1640), (1350, 1700), (1324, 1802), (1272, 1838), (1108, 1842),
          (1088, 1792)]
S_FLAG = rect(1236, 1530, 1456, 1616)
S_DRAWER = rect(1032, 1856, 1296, 1938)
S_CTOP = [(-10, 1874), (1004, 1874), (1004, 1984), (1340, 1964), (1530, 1938), (1530, 1994), (-10, 1994)]
S_CFRONT = [(-10, 1990), (1530, 1994), (1530, 2650), (-10, 2504)]
S_FLOOR = [(-10, 2500), (1530, 2646), (1530, 2700), (-10, 2700)]
S_GLASS_TOP = [(0, 1880), (1000, 1880), (1000, 1984), (0, 1988)]
S_GLASS_FRONT = [(16, 2006), (1428, 2010), (1428, 2166), (16, 2150)]
DRAWER_TRAVEL = (0.0, 64.0)     # painting px the drawer front moves at drawer = 1 (toward the camera = down)
DRAWER_GROW = 0.09
DRAWER_STATES = 12


def box_slot_poly(r: int, c: int):
    x0, x1 = BOX_COLS_X[c], BOX_COLS_X[c + 1]
    yt, yb = BOX_ROWS_Y[r]
    return [(x0 + 1, yb + 2), (x0 + 1, yt + 40), (x0 + 22, yt + 4), (x1 - 30, yt + 4), (x1 - 1, yt + 32), (x1 - 1, yb + 2)]


def _box_copy_hook(r, c):
    sr, sc = BOX_COPY[(r, c)]
    dx = BOX_COLS_X[c] - BOX_COLS_X[sc]

    def hook(set_name, L, f):
        sub = f.select({f"box_{sr}_{sc}"})
        clip = np.asarray(box_slot_poly(sr, sc), float) + [dx, 0]
        return [(translate(sub, dx, 0), [[clip.tolist()]])]
    return hook


def _store_spec() -> SetSpec:
    owners = [("floor", -300.0, Own([S_FLOOR])),
              ("counter_front", -20.0, Own([S_CFRONT])),
              ("drawer", 12.0, Own([S_DRAWER])),
              ("keys", 13.0, Own([S_KEYS], excl=S_BEHIND_REG, fill_holes=True)),
              ("register", 15.0, Own([S_REG], excl=S_BEHIND_REG, fill_holes=True)),
              ("flag", 17.0, Own([S_FLAG], excl=S_BEHIND_REG, fill_holes=True)),
              ("counter_top", 40.0, Own([S_CTOP])),
              ("sign", 200.0, Own([S_SIGN] + S_CHAINS))]
    owners += [(nm, 225.0, Own([poly], excl=S_WALLCOLS)) for nm, poly, piv in S_BAUBLES]
    owners += [("garland_top", 230.0, Own([S_GARLAND_T], excl=S_WALLCOLS)),
               ("window", 260.0, Own([S_WINDOW], incl=(S_CREAM, S_GOLDL, S_GOLD, S_BOX, S_SHADOW))),
               ("street", 3000.0, Own([S_WINDOW])),
               ("garland_l", 300.0, Own([S_GARLAND_L], excl=S_SHELFCOLS)),
               ("garland_r", 300.0, Own([S_GARLAND_R], excl=S_SHELFCOLS))]
    for r in range(5):
        for c in range(6):
            owners.append((f"box_{r}_{c}", BOX_Z, Own([box_slot_poly(r, c)], excl=(S_BACK, S_BROWN, S_GOLDL, S_CREAM,
                                                                                    S_SHADOW))))
    owners += [("shelf", 330.0, Own([S_SHELF])), ("wall", 420.0, Own([rect(-10, -10, 1530, 2700)]))]
    win_ext = [(-540, 40), (300, 528), (346, 546), (346, 1856), (-540, 1870)]
    layers = [Lay("street", 3000.0, ("street",), [win_ext], "flat", False,
                  [("shift", [rect(0, 360, 262, 1860)], (-262, 0), 2, [rect(-540, 290, 0.5, 1880)])], scale=0.75,
                  open_edges="l"),
              Lay("wall", 420.0, ("wall",), [rect(-560, -220, PW + 320, 2000)], "flat", True, outside="lrt",
                  scale=0.75, open_edges="lrt"),
              Lay("shelf", 330.0, ("shelf",), [S_SHELF], "flat", True, scale=1.25, pre=_shelf_backs)]
    for r in range(5):
        for c in range(6):
            nm = f"box_{r}_{c}"
            if (r, c) in BOX_COPY:
                layers.append(Lay(nm, BOX_Z, (nm,), None, "none", scale=1.25, pre=_box_copy_hook(r, c), body=False))
            else:
                layers.append(Lay(nm, BOX_Z, (nm,), None, "none", scale=1.25))
    layers += [Lay("garland_l", 300.0, ("garland_l",), None, "none", scale=1.0),
               Lay("garland_r", 300.0, ("garland_r",), [S_GARLAND_R, rect(PW - 2, 640, PW + 160, 1440)], "none",
                   scale=1.0, open_edges="r"),
               Lay("window", 260.0, ("window",), [win_ext], "flat", True,
                   [("shift", [rect(0, 350, 180, 1860)], (-178, 0), 3, [rect(-540, 290, 0.5, 1880)])], scale=0.9,
                   open_edges="l"),
               Lay("garland_top", 230.0, ("garland_top",), None, "none",
                   ops=[("shift", [rect(0, 20, 330, 440)], (-330, 0), 1, [rect(-332, 0, 0.5, 450)]),
                        ("shift", [rect(1190, 0, PW, 440)], (330, 0), 1, [rect(PW - 0.5, -20, PW + 332, 450)])],
                   scale=1.0, open_edges="lr")]
    layers += [Lay(nm, 225.0, (nm,), None, "none", scale=1.5) for nm, poly, piv in S_BAUBLES]
    layers += [Lay("sign", 200.0, ("sign",), None, "none", scale=1.5),
               Lay("counter_top", 40.0, ("counter_top",),
                   [[(-560, 1862), (1010, 1862), (1010, 1952), (1350, 1932), (PW + 320, 1928), (PW + 320, 2000),
                     (-560, 2000)]], "flat", True, outside="lr", scale=2.2, open_edges="lr"),
               Lay("flag", 17.0, ("flag",), [rect(1236, 1530, 1456, 1690)], "flat", False, scale=2.4),
               Lay("register", 15.0, ("register",), [S_REG], "flat", True, scale=2.4, pre=_register_cavity),
               Lay("keys", 13.0, ("keys",), None, "none", scale=2.4),
               Lay("drawer", 12.0, ("drawer",), None, "none", scale=2.4),
               Lay("counter_front", -20.0, ("counter_front",),
                   [[(-560, 1986), (PW + 320, 1990), (PW + 320, 2684), (-560, 2454)]], "flat", True,
                   [("shift", [rect(0, 1980, 452, 2520)], (-410, -38.5), 1, [[(-562, 1980), (0.5, 1980), (0.5, 2520), (-562, 2470)]])],
                   outside="r", scale=1.5, open_edges="lr"),
               Lay("floor", -300.0, ("floor",), [[(-560, 2450), (PW + 320, 2664), (PW + 320, 3150), (-560, 3150)]], "flat",
                   False, [("shift", [rect(0, 2500, 500, 2688)], (-500, -47), 1, [rect(-562, 2400, 0.5, 2700)]),
                           ("shift", [rect(1000, 2600, PW, 2688)], (300, 28), 1, [rect(PW - 0.5, 2600, PW + 322, 2720)])],
                   outside="b", edge_lines=False, scale=0.9, open_edges="lrb")]
    return SetSpec("store", "set_store.png", owners, layers, None)


def _shelf_backs(set_name, L, f):
    """Behind every box: the dark back board of its bay with the shelf's shadow at the top (what shows when a
    box is taken away), drawn over the flat completion and under the shelf's own visible marks."""
    cf = empty_like(f)
    fills = []
    for r in range(5):
        yt, yb = BOX_ROWS_Y[r]
        x0, x1 = BOX_COLS_X[0] - 6, BOX_COLS_X[-1] + 6
        fills.append(F.Fill(S_BACK, [rect(x0, yt - 6, x1, yb + 4)], -1, "shelf_back", 0.0))
        fills.append(F.Fill("#3c3f5c", [rect(x0, yt - 6, x1, yt + 26)], -1, "shelf_back", 0.0))
        fills.append(F.Fill("#5d6286", [rect(x0, yb - 14, x1, yb + 4)], -1, "shelf_back", 0.0))
    cf.fills = fills
    return [(cf, [])]


def _register_cavity(set_name, L, f):
    """The dark slot behind the drawer (seen when the drawer slides out)."""
    cf = empty_like(f)
    x0, y0, x1, y1 = 1036, 1859, 1292, 1936
    cf.fills = [F.Fill("#3a1d12", [rect(x0, y0, x1, y1)], -1, "cavity", 0.0),
                F.Fill("#5a3218", [rect(x0, y0, x1, y0 + 9)], -1, "cavity", 0.0)]
    return [(cf, [])]


SPECS["store"] = _store_spec()


def _sway_warp(y_top, y_bot, amp, n, x_pin=None, axis="x"):
    """Hanging greenery swaying: displacement grows with the distance below its fixings."""
    def make(state):
        ph = 2 * math.pi * state / n

        def fn(P):
            P = np.asarray(P, float)
            w = np.clip((P[:, 1] - y_top) / max(y_bot - y_top, 1.0), 0, 1) ** 1.3
            dx = amp * w * math.sin(ph) + 0.25 * amp * w * np.sin(P[:, 0] / 90.0 + 2 * ph)
            return P + np.c_[dx, 0.15 * amp * w * np.sin(P[:, 0] / 70.0 + ph)]
        return fn
    return make


S_SWAY = 8
ANIM[("store", "garland_top")] = {"warp": _sway_warp(80, 420, 3.2, S_SWAY), "states": S_SWAY, "box_pad": 8.0}
ANIM[("store", "garland_l")] = {"warp": _sway_warp(760, 1600, 4.0, S_SWAY), "states": S_SWAY, "box_pad": 8.0}
ANIM[("store", "garland_r")] = {"warp": _sway_warp(700, 1420, 4.0, S_SWAY), "states": S_SWAY, "box_pad": 8.0}
for _nm, _poly, _piv in S_BAUBLES:
    ANIM[("store", _nm)] = {"pivot": _piv}
ANIM[("store", "flag")] = {}
ANIM[("store", "keys")] = {}


@lru_cache(maxsize=None)
def drawer_sprite(state: int) -> Sprite:
    """The till drawer at state/(DRAWER_STATES-1) of its travel: the fitted drawer front moved toward the camera,
    and the cash tray (coins in cups, notes) revealed between the slot and the front."""
    def make():
        b = built_layer("store", "drawer")
        d = state / (DRAWER_STATES - 1)
        c = np.array([1164.0, 1858.0])
        g = 1.0 + DRAWER_GROW * d
        off = np.array(DRAWER_TRAVEL) * d

        def fn(P):
            return (np.asarray(P, float) - c) * g + c + off
        box = (1000.0, 1840.0, 1330.0, 1938.0 + DRAWER_TRAVEL[1] * 1.12 + 6)
        cv = Canvas(box, scale=2.4, pad=0.0)
        x0, x1 = 1036.0, 1292.0
        if d > 0.01:
            fx0, fx1 = fn(np.array([[x0, 1858.0], [x1, 1858.0]]))[:, 0]
            ty = 1858.0 + off[1]
            tray = [(x0 + 4, 1859.0), (x1 - 4, 1859.0), (fx1 - 2, ty + 2), (fx0 + 2, ty + 2)]
            with cv.clipped(polys_d([tray])):
                cv.fill(ink.path_d(np.asarray(tray)), "#2c140c")
                depth = 90.0
                for k in range(5):        # cups: coins, then two bill bays
                    u0, u1 = k / 5.0 + 0.012, (k + 1) / 5.0 - 0.012
                    for v0 in np.arange(0.0, depth, 30.0):
                        yy0 = ty - v0
                        yy1 = yy0 - 24.0
                        if yy0 < 1856:
                            continue
                        a = fx0 + (fx1 - fx0) * u0
                        bb = fx0 + (fx1 - fx0) * u1
                        col = "#55772e" if k >= 3 else "#c9a24a"
                        cv.fill(ink.path_d(np.array([(a, yy1), (bb, yy1), (bb, yy0), (a, yy0)])), col)
                        if k < 3:
                            for j in range(4):
                                cx = a + (bb - a) * (0.18 + 0.21 * j)
                                cv.fill(ink.path_d(np.asarray(ink.arc(cx, yy0 - 11, 7, 4.2, 0, 360, 18))),
                                        "#f3d27a" if k != 1 else "#d8d8d0")
                        cv.ink(ink.stroke([(a, yy0), (bb, yy0)], 1.6, None, taper=(0, 0), wobble=0), 1.6,
                               color="#170b08")
                    cv.ink(ink.stroke([(a, ty), (a, ty - depth)], 1.6, None, taper=(0, 0), wobble=0), 1.6,
                           color="#170b08")
        for f, clips in b.chunks:
            g_ = xform(f, fn, wk=g)
            _draw_clipped(cv, g_, [[np.asarray(fn(np.asarray(p, float))).tolist() for p in cc] for cc in clips])
        sp = cv.sprite(f"store_drawer_{state}", (PCX, PCY))
        sp.px_per_unit = 2.4 / K
        return sp
    return _disk_sprite(_ckey(img_hash("store"), "store", "drawer_state", state), make)


SNOW_STATES = 48
SNOW_PERIOD = 4.0


def _snow_state(name: str, clip_poly, box, n_flakes: int, state: int, cell: float, rmin: float, rmax: float,
                scale: float, color="#fbf8f8", seed=0) -> Sprite:
    """Falling snow behind a window, one drawing per state; periodic over SNOW_PERIOD. Each flake falls
    through its own cell and fades in and out at the cell ends, with a sideways sway."""
    t = state / SNOW_STATES * SNOW_PERIOD
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = box
    cv = Canvas(box, scale=scale, pad=0.0)
    with cv.clipped(polys_d([clip_poly])):
        for k in range(n_flakes):
            fx = rng.uniform(x0, x1)
            fy = rng.uniform(y0, y1 - cell)
            ph = rng.uniform(0, 1)
            r = rng.uniform(rmin, rmax)
            u = _frac(ph + t / SNOW_PERIOD)
            yy = fy + u * cell
            xx = fx + 6.0 * math.sin(2 * math.pi * (t / SNOW_PERIOD + ph) * 2) * (r / rmax)
            op = math.sin(math.pi * u) ** 0.6
            if op < 0.05:
                continue
            cv.fill(ink.path_d(np.asarray(ink.arc(xx, yy, r, r, 0, 360, 14))), color, opacity=0.92 * op)
    sp = cv.sprite(f"{name}_{state}", (PCX, PCY))
    sp.px_per_unit = scale / K
    return sp


@lru_cache(maxsize=None)
def store_snow(state: int) -> Sprite:
    box = (-540.0, 30.0, 346.0, 1870.0)
    clip = [(-540, 40), (300, 528), (346, 546), (346, 1856), (-540, 1870)]
    return _disk_sprite(_ckey("store", "snow", state),
                        lambda: _snow_state("store_snow", clip, box, 260, state, 300.0, 2.2, 6.5, 0.6, seed=5))


SWEEP_STATES = 20


@lru_cache(maxsize=None)
def glass_sweep(state: int, which: str) -> Sprite:
    """A soft diagonal light band crossing the counter glass (for "add")."""
    def make():
        poly = S_GLASS_TOP if which == "top" else S_GLASS_FRONT
        u = state / (SWEEP_STATES - 1)
        xc = -250 + 1900 * u
        box = polys_bbox([poly])
        cv = Canvas(box, scale=0.5, pad=0.0)
        with cv.clipped(polys_d([poly])):
            for wdt, op in ((150, 0.10), (90, 0.12), (40, 0.16)):
                sk = 0.9
                y0, y1 = box[1] - 10, box[3] + 10
                band_ = [(xc - wdt, y1), (xc + wdt, y1), (xc + wdt + sk * (y1 - y0), y0), (xc - wdt + sk * (y1 - y0), y0)]
                cv.fill(ink.path_d(np.asarray(band_)), "#ffffff", opacity=op)
        sp = cv.sprite(f"sweep_{which}_{state}", (PCX, PCY))
        sp.px_per_unit = 0.5 / K
        return sp
    return _disk_sprite(_ckey("store", "sweep", which, state), make)


def shelf_box_slots() -> list[dict]:
    """Every shelf box: index (row * 6 + col, rows top to bottom), row, col, world centre x / y, world w / h
    (the box's own drawing, side face included), z. Boxes 21, 28, 29 stand behind the register."""
    out = []
    for r in range(5):
        for c in range(6):
            x0, x1 = BOX_COLS_X[c], BOX_COLS_X[c + 1]
            yt, yb = BOX_ROWS_Y[r]
            cx, cy = wpos((x0 + x1) / 2, (yt + yb) / 2)
            out.append({"index": r * 6 + c, "row": r, "col": c, "x": cx, "y": cy, "w": (x1 - x0) * K,
                        "h": (yb - yt) * K, "z": BOX_Z, "bottom_y": wpos(0, yb)[1],
                        "behind_register": (r, c) in BOX_COPY})
    return out


def store(t: float, cam: Camera | None = None, *, drawer: float = 0.0, keys: float = 0.0, sign: bool = True,
          shelf_boxes=True, rest: bool = False) -> list[Placed]:
    """The gift counter at time t.
    drawer 0..1: the till drawer slides out (toward the camera); keys 0..1: the keyboard jolts and the price
    flag on top jumps up. sign: draw the (blank) hanging sign board. shelf_boxes: True = all, False = none,
    or a set / list of slot indices to HIDE (see shelf_box_slots())."""
    S = "store"
    out: list[Placed] = [_place(S, "street")]
    if not rest:
        out.append(Placed(store_snow(_states(t, SNOW_STATES, SNOW_STATES / SNOW_PERIOD)), 0.0, 0.0, 261.0,
                          tag="fx:snow"))
    out += [_place(S, "wall"), _place(S, "shelf")]
    if shelf_boxes is True:
        hidden = set()
    elif shelf_boxes is False or shelf_boxes is None:
        hidden = set(range(30))
    else:
        hidden = {int(i) for i in shelf_boxes}
    for r in range(5):
        for c in range(6):
            if r * 6 + c not in hidden:
                out.append(_place(S, f"box_{r}_{c}", tag=f"set:box:{r * 6 + c}"))
    st = 0 if rest else _states(t, S_SWAY, 6.0)
    out += [_place(S, "garland_l", state=st), _place(S, "garland_r", state=(st + 3) % S_SWAY),
            _place(S, "window")]
    out.append(_place(S, "garland_top", state=(st + 5) % S_SWAY))
    for k, (nm, poly, piv) in enumerate(S_BAUBLES):
        rot = 0.0 if rest else 2.2 * math.sin(2 * math.pi * (t / (1.9 + 0.23 * k) + 0.3 * k))
        out.append(_place(S, nm, rotation=rot, tag=f"set:{nm}"))
        if not rest:
            u = _frac(t / 2.7 + 0.37 * k)
            a = math.sin(math.pi * u / 0.25) if u < 0.25 else 0.0
            if a > 0.02:
                bx0, by0, bx1, by1 = polys_bbox([poly])
                gx, gy = wpos(bx0 + 0.36 * (bx1 - bx0), by1 - 0.62 * (by1 - by0) * 0.6)
                out.append(Placed(star_sprite("glint_s", 26.0), gx, gy, 224.0, opacity=a, blend="add", tag="fx:glint"))
    if sign:
        out.append(_place(S, "sign", tag="set:sign"))
    out.append(_place(S, "counter_top"))
    if not rest:
        k = int(t / 5.0)
        u = _frac(t / 5.0)
        if u < 0.5:
            stt = min(SWEEP_STATES - 1, int(u / 0.5 * SWEEP_STATES))
            out.append(Placed(glass_sweep(stt, "top"), 0.0, 0.0, 39.0, blend="add", tag="fx:sweep"))
    kv = 0.0 if rest else float(np.clip(keys, 0.0, 1.0))
    out.append(_place(S, "flag", dy=-40.0 * K * kv))
    out.append(_place(S, "register"))
    out.append(_place(S, "keys", dy=-5.0 * K * kv))
    dv = 0.0 if rest else float(np.clip(drawer, 0.0, 1.0))
    ds = int(round(dv * (DRAWER_STATES - 1)))
    if ds == 0:
        out.append(_place(S, "drawer"))
    else:
        out.append(Placed(drawer_sprite(ds), 0.0, 0.0, 12.0, tag="set:drawer"))
    if not rest and kv > 0.3:
        gx, gy = wpos(1350, 1556)
        out.append(Placed(star_sprite("glint_s", 26.0), gx, gy, 11.0, opacity=min(1.0, (kv - 0.3) / 0.4),
                          blend="add", tag="fx:glint"))
    out.append(_place(S, "counter_front"))
    if not rest:
        u = _frac(t / 5.0 + 0.5)
        if u < 0.5:
            stt = min(SWEEP_STATES - 1, int(u / 0.5 * SWEEP_STATES))
            out.append(Placed(glass_sweep(stt, "front"), 0.0, 0.0, -21.0, blend="add", tag="fx:sweep"))
    out.append(_place(S, "floor"))
    return cull(out, cam)


# ============================================================================ SET 3: Christmas morning (set_xmas.png)
X_GOLD, X_GOLD2, X_WALL, X_WALL2, X_BRICK = "#fd9925", "#fb8821", "#71467c", "#604393", "#a24447"
X_BROWN, X_PEACH, X_RED, X_BLUE, X_LILAC, X_YELLOW = "#9b3e1b", "#fbb879", "#e63a1c", "#2a4bd2", "#7d85ed", "#fcd84c"
X_H, X_YF = 800.0, 1900.0


def xmas_z(y: float) -> float:
    return 1000.0 * ((X_YF - X_H) / max(y - X_H, 1.0) - 1.0)


X_QUAD = [(674, 232), (1042, 184), (1038, 968), (666, 972)]
X_TREE = [(-10, -10), (382, -10), (392, 182), (432, 420), (522, 760), (602, 1000), (702, 1200), (708, 1310),
          (-10, 1340)]
X_PRESENTS = [(-10, 1252), (722, 1252), (722, 1546), (642, 1556), (602, 1622), (-10, 1642)]
X_PAPER = [[(-10, 1598), (140, 1608), (240, 1556), (302, 1550), (432, 1636), (562, 1686), (594, 1772), (432, 1800),
            (446, 1882), (382, 1912), (262, 1906), (258, 1978), (-10, 1984)]]
X_PAPER_FAR = [(560, 1480), (880, 1480), (880, 1662), (560, 1662)]
X_CHAIR = [(986, 1236), (1060, 1196), (1300, 1186), (1430, 1146), (1530, 1118), (1530, 1894), (1446, 1894),
           (1418, 1782), (1100, 1702), (1062, 1764), (1024, 1774), (1048, 1662), (1008, 1622), (982, 1400)]
X_FIREBOX = [(1272, 998), (1530, 998), (1530, 1262), (1272, 1262)]
X_FIREPLACE = [(1205, -10), (1530, -10), (1530, 1268), (1272, 1268), (1140, 1278), (1134, 812), (1058, 802),
               (1058, 640), (1138, 560), (1205, 540)]
X_STOCKINGS = [("stocking_1", [(1180, 676), (1300, 676), (1300, 1012), (1180, 1012)], (1250, 690)),
               ("stocking_2", [(1290, 668), (1402, 668), (1402, 990), (1290, 990)], (1352, 672)),
               ("stocking_3", [(1404, 660), (1530, 660), (1530, 960), (1404, 960)], (1468, 664))]
X_LAMP = [(480, 716), (722, 716), (722, 884), (690, 884), (696, 1098), (540, 1098), (556, 884), (480, 884)]
X_SIDEBOARD = [(586, 1076), (700, 1076), (700, 996), (856, 996), (850, 900), (1062, 880), (1070, 1080),
               (1108, 1080), (1108, 1402), (586, 1402)]
X_CURTAIN_L = [(436, 262), (704, 226), (704, 1104), (436, 1104)]
X_CURTAIN_R = [(1018, 28), (1212, 28), (1212, 540), (1140, 560), (1140, 1066), (1018, 1066)]
X_FIRECOLS = (X_YELLOW, X_GOLD, X_GOLD2, X_RED, "#c54d0e")
X_CARPETCOLS = (X_GOLD, X_GOLD2, X_WALL, X_WALL2)
X_STRIPS = [("c_far", 1368.0, 1640.0, round(xmas_z(1368.0), 1)), ("c_mid", 1640.0, 1900.0, round(xmas_z(1640.0), 1)),
            ("c_near1", 1900.0, 2200.0, 0.0), ("c_near2", 2200.0, 2688.0, round(xmas_z(2200.0), 1))]
X_XE = 262.0


def _xmas_spec() -> SetSpec:
    owners = [("paper", -50.0, Own(X_PAPER, excl=X_CARPETCOLS, fill_holes=True)),
              ("armchair", 10.0, Own([X_CHAIR], excl=X_CARPETCOLS + (X_BRICK,), fill_holes=True)),
              ("presents", 330.0, Own([X_PRESENTS], excl=X_CARPETCOLS, fill_holes=True)),
              ("paper_far", 290.0, Own([X_PAPER_FAR], excl=X_CARPETCOLS, fill_holes=True))]
    owners += [(nm, 640.0, Own([poly], excl=(X_BRICK, X_BROWN))) for nm, poly, piv in X_STOCKINGS]
    owners += [("fire", 660.0, Own([X_FIREBOX], incl=X_FIRECOLS)),
               ("fireplace", 650.0, Own([X_FIREPLACE])),
               ("tree", 800.0, Own([X_TREE], excl=(X_WALL, X_WALL2))),
               ("lamp", 860.0, Own([X_LAMP])),
               ("sideboard", 880.0, Own([X_SIDEBOARD])),
               ("curtain_l", 930.0, Own([X_CURTAIN_L])),
               ("curtain_r", 930.0, Own([X_CURTAIN_R])),
               ("window", 950.0, Own([X_QUAD], incl=(X_BRICK, X_BROWN))),
               ("outside", 6000.0, Own([X_QUAD]))]
    for nm, a, b, z in reversed(X_STRIPS):
        owners.append((nm, z, Own([rect(-10, a, 1530, b if nm != "c_near2" else 2700)])))
    owners.append(("wall", 960.0, Own([rect(-10, -10, 1530, 2700)])))
    XE = X_XE
    layers = [Lay("outside", 6000.0, ("outside",), [[(660, 176), (1050, 176), (1050, 980), (660, 980)]], "flat", False,
                  scale=0.7),
              Lay("wall", 960.0, ("wall",), [rect(-XE - 40, -260, PW + XE + 40, 1420)], "flat", True, outside="lrt",
                  scale=0.6, open_edges="lrt"),
              Lay("window", 950.0, ("window",), [X_QUAD], "flat", True, scale=0.8),
              Lay("curtain_l", 930.0, ("curtain_l",), [X_CURTAIN_L], "flat", True, scale=0.8),
              Lay("curtain_r", 930.0, ("curtain_r",), [X_CURTAIN_R], "flat", True, scale=0.8),
              Lay("sideboard", 880.0, ("sideboard",), [X_SIDEBOARD], "flat", True, scale=0.8),
              Lay("lamp", 860.0, ("lamp",), None, "none", scale=1.0)]
    for nm, a, b, z in X_STRIPS:
        top = a - 40 if nm != "c_far" else 1330.0
        bot = b + 60 if nm != "c_near2" else PH + 420
        sc = {"c_far": 0.75, "c_mid": 3.0, "c_near1": 3.0, "c_near2": 1.25}[nm]
        ops = [("shift", [rect(0, top, XE + 2, bot)], (-XE, 0), 1, [rect(-XE - 40, top, 0.5, bot)]),
               ("shift", [rect(PW - XE - 2, top, PW, bot)], (XE, 0), 1, [rect(PW - 0.5, top, PW + XE + 40, bot)])]
        if nm == "c_near2":
            ops.append(("shift", [rect(-XE - 40, PH - 420, PW + XE + 40, PH)], (0, 420), 1,
                        [rect(-XE - 40, PH - 0.5, PW + XE + 40, PH + 420)]))
        layers.append(Lay(nm, z, (nm,), [rect(-XE - 40, top, PW + XE + 40, bot)], "flat", False, ops, scale=sc,
                          open_edges="lr" + ("b" if nm == "c_near2" else "")))
    layers += [Lay("tree", 800.0, ("tree",), [[(-XE - 40, -260), (392, -260), (440, 420), (530, 760), (610, 1000),
                                              (712, 1200), (716, 1400), (-XE - 40, 1400)]], "flat", False, outside="lt",
                   edge_lines=False, scale=1.0, open_edges="lt"),
               Lay("fireplace", 650.0, ("fireplace",), [X_FIREPLACE[:2] + [(PW + XE + 40, -260), (PW + XE + 40, 1300)]
                                                        + X_FIREPLACE[2:]], "flat", True, outside="rt", scale=0.8,
                   open_edges="rt"),
               Lay("fire", 660.0, ("fire",), [X_FIREBOX], "none", scale=1.0)]
    layers += [Lay(nm, 640.0, (nm,), None, "none", scale=1.0) for nm, poly, piv in X_STOCKINGS]
    layers += [Lay("paper_far", 290.0, ("paper_far",), None, "none", scale=1.5),
               Lay("presents", 330.0, ("presents",), [X_PRESENTS], "flat", True, outside="l", edge_lines=False,
                   scale=2.0, open_edges="l"),
               Lay("armchair", 10.0, ("armchair",), [X_CHAIR + [], rect(PW - 2, 1100, PW + 200, 1900)], "flat", True,
                   outside="r", edge_lines=False, scale=1.0, open_edges="r"),
               Lay("paper", -50.0, ("paper",), X_PAPER, "flat", False, outside="l", edge_lines=False, scale=2.0,
                   open_edges="l")]
    return SetSpec("xmas", "set_xmas.png", owners, layers, X_H)


SPECS["xmas"] = _xmas_spec()

X_FIRE_STATES = 4


def _fire_warp(state: int):
    """Flames licking up: a travelling vertical wave, stronger toward the tips, different per state."""
    if state == 0:
        return lambda P: np.asarray(P, float)
    ph = 2 * math.pi * state / X_FIRE_STATES
    rng = np.random.default_rng(state)
    k1, k2 = rng.uniform(18, 26), rng.uniform(9, 14)

    def fn(P):
        P = np.asarray(P, float)
        w = np.clip((1262 - P[:, 1]) / 220.0, 0, 1) ** 1.4
        dx = 5.0 * w * np.sin(P[:, 1] / k2 + ph) + 2.0 * w * np.sin(P[:, 0] / 17.0 - ph)
        dy = -7.0 * w * (0.5 + 0.5 * np.sin(P[:, 0] / k1 + 1.7 * ph))
        return P + np.c_[dx, dy]
    return fn


ANIM[("xmas", "fire")] = {"warp": _fire_warp, "states": X_FIRE_STATES, "box_pad": 14.0}
for _nm, _poly, _piv in X_STOCKINGS:
    ANIM[("xmas", _nm)] = {"pivot": _piv}
X_FIRE_SEQ = (0, 2, 1, 3, 2, 0, 3, 1, 2, 3, 0, 1)


@lru_cache(maxsize=None)
def xmas_derived() -> dict:
    """Bulbs on the tree (fitted fills of the light colours, bulb sized), points on the tinsel for glints."""
    def make():
        f = part_fit("xmas").select({"tree"})
        bulbs = []
        for r in f.fills:
            if r.color not in (X_RED, X_YELLOW, X_BLUE, X_GOLD2, "#e38956") or not (180 <= r.area <= 2600):
                continue
            x0, y0, x1, y1 = rec_bbox(r)
            w, h = x1 - x0, y1 - y0
            if max(w, h) > 80 or min(w, h) < 10 or max(w, h) / max(min(w, h), 1) > 2.6:
                continue
            cx, cy = rec_centroid(r)
            bulbs.append({"x": cx, "y": cy, "r": 0.5 * (w + h) / 2, "color": r.color})
        # one glow per bulb even if its fill came in two pieces
        bulbs.sort(key=lambda b: (b["y"], b["x"]))
        merged = []
        for b in bulbs:
            if any(math.hypot(b["x"] - m["x"], b["y"] - m["y"]) < 26 for m in merged):
                continue
            merged.append(b)
        tins = [r for r in f.fills if r.color == X_PEACH and r.area > 1500]
        rng = np.random.default_rng(3)
        glints = []
        for r in sorted(tins, key=lambda r: -r.area)[:12]:
            P = np.asarray(r.rings[0], float)
            for _ in range(2):
                p = P[int(rng.integers(len(P)))]
                glints.append([float(p[0]), float(p[1])])
        return {"bulbs": merged, "tinsel": glints[:18]}
    return _disk_json(_ckey(img_hash("xmas"), "xmas", "derived"), make)


X_GLOW_COL = {X_RED: (255, 110, 70), X_YELLOW: (255, 225, 120), X_BLUE: (110, 150, 255), X_GOLD2: (255, 170, 80),
              "#e38956": (255, 160, 110)}
X_FG = [("fg_bauble", [ellipse(82, 516, 118, 104)], -380.0, (120.0, 260.0), 0.42),
        ("fg_branch", [ellipse(250, 660, 175, 120)], -300.0, (1010.0, 1720.0), 0.42),
        ("fg_bauble2", [ellipse(372, 610, 82, 78)], -420.0, (990.0, 170.0), 0.36)]
X_FG_ZOOM = 3.2       # fg pieces are placed for the box-spot close-up at about this zoom


@lru_cache(maxsize=None)
def fg_sprite(name: str) -> Sprite:
    """A piece of the tree (a bauble on its branch, a branch with lights) cut out of the fitted tree, to hang
    in front of the lens."""
    def make():
        polys = next(p for nm, p, z, s, k in X_FG if nm == name)
        f = part_fit("xmas").select({"tree"})
        sub = records_in(f, polys)
        bx = polys_bbox(polys)
        cv = Canvas(bx, scale=1.0, pad=2.0)
        _draw_clipped(cv, sub, [polys])
        cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
        sp = cv.sprite(f"xmas_{name}", (cx, cy))
        sp.px_per_unit = 1.0 / K
        # feather the cut so the piece reads as foliage, not an oval cut-out, even half in focus
        rgba = np.array(sp.rgba, copy=True)
        h, w = rgba.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        d = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2))
        fe = np.clip((1.0 - d) / 0.35, 0, 1) ** 1.5
        rgba[..., 3] = (rgba[..., 3].astype(np.float32) * fe).astype(np.uint8)
        return Sprite(sp.name, rgba, sp.pivot, sp.px_per_unit)
    return _disk_sprite(_ckey(img_hash("xmas"), "xmas", "fg", name), make)


@lru_cache(maxsize=None)
def xmas_snow(state: int) -> Sprite:
    box = (660.0, 176.0, 1050.0, 980.0)
    return _disk_sprite(_ckey("xmas", "snow", state),
                        lambda: _snow_state("xmas_snow", X_QUAD, box, 120, state, 220.0, 1.6, 4.2, 0.7,
                                            color="#e8ecff", seed=9))


def fg_positions(zoom: float = X_FG_ZOOM, at=None) -> list[tuple]:
    """World (x, y) of each foreground piece so that, with the camera centred on `at` (world x, y; default
    120 units above the box spot) at `zoom`, it sits at its intended screen corner."""
    bx, by = at if at is not None else (ANCHORS["xmas"]["box_spot"]["x"], ANCHORS["xmas"]["box_spot"]["y"] - 120.0)
    out = []
    for nm, polys, z, (sx, sy), k in X_FG:
        m = lens.layer_scale(z, zoom)
        pan = lens.pan_factor(z, zoom)
        out.append((nm, (sx - WIDTH / 2 + pan * bx) / m, (sy - HEIGHT / 2 + pan * by) / m, z, k))
    return out


def xmas(t: float, cam: Camera | None = None, *, rest: bool = False, fg: bool = True,
         fg_zoom: float = X_FG_ZOOM, fg_at=None) -> list[Placed]:
    """Christmas morning at time t: snow outside, the fire flickering with its glow on the hearth and carpet,
    every tree light pulsing on its own phase, tinsel glints, stockings swaying.
    fg: hang foreground tree pieces (a bauble, a branch with lights) in front of the lens, placed for the
    box-spot close-ups (S1, S2) at zoom fg_zoom (they sit at the frame corners when the camera is centred
    on fg_at, default 120 units above the box spot, at that zoom: pass the shot's key camera); pass fg=False for wider shots. rest=True: the painting, no fg, no light."""
    S = "xmas"
    out: list[Placed] = [_place(S, "outside")]
    if not rest:
        out.append(Placed(xmas_snow(_states(t, SNOW_STATES, SNOW_STATES / SNOW_PERIOD)), 0.0, 0.0, 951.0,
                          tag="fx:snow"))
    out += [_place(S, nm) for nm in ("wall", "window", "curtain_l", "curtain_r", "sideboard", "lamp")]
    if not rest:
        lx, ly = wpos(600, 800)
        out.append(Placed(glow_sprite("lamp_glow", 190.0, (255, 190, 110), 2.2), lx, ly, 859.0,
                          opacity=0.45 + 0.03 * math.sin(2 * math.pi * t / 2.9), blend="add", tag="fx:lamp"))
    fs = 0 if rest else _states(t, X_FIRE_STATES, 12.0, X_FIRE_SEQ)
    out.append(_place(S, "fire", state=fs))
    out.append(_place(S, "fireplace"))
    if not rest:
        fl = 0.75 + 0.15 * math.sin(2 * math.pi * t / 0.53) + 0.1 * math.sin(2 * math.pi * t / 0.21 + 1.3)
        hx, hy = wpos(1400, 1150)
        out.append(Placed(glow_sprite("fire_glow", 260.0, (255, 150, 60), 1.8), hx, hy, 645.0, opacity=0.55 * fl,
                          scale_y=0.7, blend="add", tag="fx:fire_glow"))
        cx, cy = wpos(1180, 1640)
        out.append(Placed(glow_sprite("fire_glow_c", 330.0, (255, 140, 60), 2.4), cx, cy, 300.0, opacity=0.32 * fl,
                          scale_y=0.45, blend="add", tag="fx:fire_glow"))
    for k, (nm, poly, piv) in enumerate(X_STOCKINGS):
        rot = 0.0 if rest else 1.3 * math.sin(2 * math.pi * (t / (2.6 + 0.3 * k) + 0.27 * k))
        out.append(_place(S, nm, rotation=rot))
    for nm, a, b, z in X_STRIPS:
        out.append(_place(S, nm))
    out.append(_place(S, "tree"))
    if not rest:
        d = xmas_derived()
        for i, bl in enumerate(d["bulbs"]):
            rng = np.random.default_rng(1000 + i)
            per, ph = rng.uniform(1.1, 2.6), rng.uniform(0, 1)
            u = 0.5 + 0.5 * math.sin(2 * math.pi * (t / per + ph))
            op = 0.25 + 0.75 * u ** 1.6
            x, y = wpos(bl["x"], bl["y"])
            col = X_GLOW_COL.get(bl["color"], (255, 200, 120))
            out.append(Placed(glow_sprite(f"bulb_{bl['color']}", 34.0, col, 1.7), x, y, 795.0,
                              scale_x=max(0.6, bl["r"] / 16.0), scale_y=max(0.6, bl["r"] / 16.0), opacity=op,
                              blend="add", tag="fx:bulb"))
        for i, (gx, gy) in enumerate(d["tinsel"]):
            u = _frac(t / (1.4 + 0.13 * (i % 5)) + 0.61 * i)
            a = math.sin(math.pi * u / 0.18) if u < 0.18 else 0.0
            if a > 0.03:
                x, y = wpos(gx, gy)
                out.append(Placed(star_sprite("tinsel_glint", 16.0), x, y, 794.0, opacity=0.9 * a, blend="add",
                                  tag="fx:glint"))
    out += [_place(S, "presents"), _place(S, "paper_far"), _place(S, "armchair"), _place(S, "paper")]
    if fg and not rest:
        for nm, x, y, z, k in fg_positions(fg_zoom, fg_at):
            sw = 1.5 * math.sin(2 * math.pi * t / 3.3 + len(nm))
            out.append(Placed(fg_sprite(nm), x, y + sw, z, rotation=0.6 * sw, scale_x=k, scale_y=k, tag=f"fg:{nm}"))
    return cull(out, cam)


# ============================================================================ the TV studio (drawn in code)
TV_PINK, TV_PINK2, TV_ORANGE, TV_RUST = "#fbb879", "#e38956", "#fd9925", "#c54d0e"
TV_RED, TV_BROWN, TV_GOLD, TV_GREEN, TV_GREEN2 = "#e9341e", "#a24447", "#fcd98c", "#55772e", "#958b41"
TV_INK = "#2a1410"
TV_BOX = (-860.0, -1260.0, 860.0, 1260.0)      # world box the studio covers (frame +- 320 / 300)


def _tv_ink(cv, pts, w=6.0, seed="tv", smooth=None):
    P = np.asarray(pts, float)
    if smooth is None:
        smooth = len(P) > 8          # short point lists are polygons with corners: no spline overshoot
    cv.ink(ink.stroke(P, w, ink.seeded(seed, len(P)), taper=(0.08, 0.08), wobble=0.4, smooth=smooth), w,
           color=TV_INK, opacity=1.0)


@lru_cache(maxsize=None)
def tv_sprite(part: str) -> Sprite:
    """Bold flat pieces of the studio, in world units (1 px per unit; they are seen small, inside a TV)."""
    def make():
        x0, y0, x1, y1 = TV_BOX
        if part == "curtain":
            cv = Canvas(TV_BOX, scale=0.75, pad=0)
            cv.fill(ink.path_d(np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])), TV_PINK)
            pitch = 120.0
            for i, xx in enumerate(np.arange(x0 - 60, x1 + 60, pitch)):
                rng = ink.seeded("pleat", i)
                ys = np.linspace(y0, y1, 24)
                wob = 6 * np.sin(ys / 260.0 + i)
                shade = np.c_[xx + 30 + wob, ys]
                shade2 = np.c_[xx + 78 + wob * 0.6 + 8 * np.sin(ys / 300 + i * 0.7), ys][::-1]
                cv.fill(ink.path_d(np.vstack([shade, shade2])), TV_PINK2)
                _tv_ink(cv, np.c_[xx + 30 + wob, ys], 5.0, f"p{i}")
                _tv_ink(cv, np.c_[xx + 78 + 0.6 * wob, ys], 3.0, f"q{i}")
            # valance with scallops across the top
            vy = -620.0
            cv.fill(ink.path_d(np.array([(x0, y0), (x1, y0), (x1, vy), (x0, vy)])), TV_RUST)
            for i, xx in enumerate(np.arange(x0, x1 + 1, 140.0)):
                C = ink.arc(xx + 70, vy, 70, 52, 0, 180, 18)
                cv.fill(ink.path_d(np.vstack([C, [[xx + 140, vy - 2], [xx, vy - 2]]])), TV_RUST)
                _tv_ink(cv, C, 6.0, f"v{i}")
            for k, yy in enumerate((vy - 70, vy - 110)):
                cv.fill(ink.path_d(np.array([(x0, yy - 10), (x1, yy - 10), (x1, yy + 10), (x0, yy + 10)])), TV_GOLD)
                _tv_ink(cv, [(x0, yy - 10), (x1, yy - 10)], 4.0, f"g{k}")
                _tv_ink(cv, [(x0, yy + 10), (x1, yy + 10)], 4.0, f"h{k}")
            return cv.sprite("tv_curtain", (0.0, 0.0))
        if part == "panel":     # a striped 1970s panel behind the couch, right of centre
            cv = Canvas((-120.0, -560.0, 760.0, 1260.0), scale=0.75, pad=4)
            px0, px1, py0 = 40.0, 700.0, -500.0
            cols = (TV_ORANGE, TV_RED, TV_RUST, TV_GOLD, TV_PINK2)
            cv.fill(ink.path_d(np.array([(px0, py0), (px1, py0), (px1, 1260), (px0, 1260)])), TV_BROWN)
            for i in range(10):
                a = px0 + 24 + i * 64
                curve = np.c_[a + 40 * np.sin(np.linspace(0, math.pi, 30)) * (i % 2 * 2 - 1) * 0.0
                              + np.linspace(0, 0, 30), np.linspace(py0 + 24, 1260, 30)]
                w = 44
                cv.fill(ink.path_d(np.vstack([curve, (curve + [w, 0])[::-1]])), cols[i % len(cols)])
            arch = ink.arc((px0 + px1) / 2, py0 + 10, (px1 - px0) / 2, 90, 180, 360, 30)
            cv.fill(ink.path_d(np.vstack([arch, [[px1, py0 + 12], [px0, py0 + 12]]])), TV_BROWN)
            _tv_ink(cv, arch, 7.0, "arch")
            _tv_ink(cv, [(px0, py0 + 10), (px0, 1260)], 7.0, "pl")
            _tv_ink(cv, [(px1, py0 + 10), (px1, 1260)], 7.0, "pr")
            # big sunburst disc on the panel
            cx, cy = (px0 + px1) / 2, py0 + 300
            for k in range(16):
                a = 2 * math.pi * k / 16
                tri = [(cx + 70 * math.cos(a - 0.12), cy + 70 * math.sin(a - 0.12)),
                       (cx + 230 * math.cos(a), cy + 230 * math.sin(a)),
                       (cx + 70 * math.cos(a + 0.12), cy + 70 * math.sin(a + 0.12))]
                cv.fill(ink.path_d(np.asarray(tri)), TV_GOLD)
                _tv_ink(cv, tri + [tri[0]], 3.5, f"s{k}")
            C = ink.arc(cx, cy, 78, 78, 0, 360, 40)
            cv.fill(ink.path_d(C), TV_ORANGE)
            _tv_ink(cv, C, 6.0, "sun")
            return cv.sprite("tv_panel", (0.0, 0.0))
        if part == "couch":
            cv = Canvas((-900.0, 540.0, 900.0, 1280.0), scale=1.0, pad=4)
            top = 700.0
            pts = [(-900, top + 60), (-700, top - 10), (-360, top + 20), (0, top - 6), (360, top + 20), (700, top - 10),
                   (900, top + 60), (900, 1280), (-900, 1280)]
            C = ink.catmull_rom(np.asarray(pts[:7], float), False, 8.0)
            body = np.vstack([C, [[900, 1280], [-900, 1280]]])
            cv.fill(ink.path_d(body), TV_RUST)
            for k, xx in enumerate((-360.0, 360.0)):          # tufted seams between the cushions
                _tv_ink(cv, [(xx, top + 30), (xx + 6, 1280)], 6.0, f"seam{k}")
            for k in range(14):
                bx = -840 + k * 130
                cv.fill(ink.path_d(np.asarray(ink.arc(bx, top + 120, 9, 9, 0, 360, 12))), TV_BROWN)
            hl = C[(C[:, 0] > -880) & (C[:, 0] < 880)] + [0, 26]
            cv.ink(ink.stroke(hl, 10.0, None, taper=(0.2, 0.2), wobble=0), 10.0, color=TV_ORANGE, opacity=0.9)
            _tv_ink(cv, C, 8.0, "couch")
            return cv.sprite("tv_couch", (0.0, 0.0))
        if part == "plant":
            cv = Canvas((-440.0, -380.0, 440.0, 420.0), scale=1.0, pad=4)
            pot = [(-110, 120), (110, 120), (80, 400), (-80, 400)]
            for k in range(9):
                a = math.radians(-150 + k * 15 + (6 if k % 2 else -4))
                L_ = 300 + 60 * ((k * 7) % 3)
                base = np.array([0.0, 120.0])
                tip = base + L_ * np.array([math.cos(a), math.sin(a)])
                mid = (base + tip) / 2 + np.array([-math.sin(a), math.cos(a)]) * 40
                leaf = np.vstack([ink.catmull_rom(np.array([base, mid + [12, 0], tip]), False, 6.0),
                                  ink.catmull_rom(np.array([tip, mid - [12, 0], base]), False, 6.0)])
                cv.fill(ink.path_d(leaf), TV_GREEN if k % 2 else TV_GREEN2)
                _tv_ink(cv, np.vstack([leaf, leaf[:1]]), 4.0, f"leaf{k}")
            cv.fill(ink.path_d(np.asarray(pot)), TV_ORANGE)
            cv.fill(ink.path_d(np.array([(-124, 100), (124, 100), (124, 150), (-124, 150)])), TV_RUST)
            _tv_ink(cv, pot + [pot[0]], 6.0, "pot")
            _tv_ink(cv, [(-124, 100), (124, 100), (124, 150), (-124, 150), (-124, 100)], 5.0, "rim")
            return cv.sprite("tv_plant", (0.0, 400.0))
        if part == "cone":
            H_, W_ = 1500, 700
            yy, xx = np.mgrid[0:H_, 0:W_].astype(np.float32)
            u = yy / H_
            half = 60 + 280 * u
            d = np.abs(xx - W_ / 2) / half
            a = np.clip(1 - d, 0, 1) ** 1.3 * (0.35 + 0.65 * (1 - u)) * np.clip(u * 6, 0, 1)
            rgba = np.zeros((H_, W_, 4), np.uint8)
            rgba[..., 0], rgba[..., 1], rgba[..., 2] = 255, 226, 170
            rgba[..., 3] = (a * 255).astype(np.uint8)
            return Sprite("tv_cone", rgba, (W_ / 2, 0.0), 1.0)
        raise KeyError(part)
    return _disk_sprite(_ckey("tv", part), make)


def tv_studio(t: float, cam: Camera | None = None, *, rest: bool = False) -> list[Placed]:
    """A bold, simple 1970s TV studio: pleated curtain, striped panel with a sunburst, two drifting spotlight
    cones, a potted plant, the top of a couch back along the bottom (a bust sits in front of it, z 0)."""
    out = [Placed(tv_sprite("curtain"), 0.0, 0.0, 600.0, tag="set:tv_curtain"),
           Placed(tv_sprite("panel"), 0.0, 0.0, 420.0, tag="set:tv_panel"),
           Placed(tv_sprite("plant"), -400.0, 560.0, 200.0, tag="set:tv_plant")]
    if not rest:
        for k, (x, ph) in enumerate(((-300.0, 0.0), (330.0, 0.45))):
            u = math.sin(2 * math.pi * (t / 3.1 + ph))
            out.append(Placed(tv_sprite("cone"), x + 40 * u, -1000.0, 300.0, rotation=(-9 if k == 0 else 8) + 4 * u,
                              opacity=0.55 + 0.1 * math.sin(2 * math.pi * t / 1.7 + k), blend="add",
                              tag="fx:spot"))
    out.append(Placed(tv_sprite("couch"), 0.0, 0.0, 60.0, tag="set:tv_couch"))
    return cull(out, cam)


# ============================================================================ anchors, focus, safe camera bounds

def _anchor(X, Y, z, **kw):
    x, y = wpos(X, Y)
    d = {"x": round(x, 1), "y": round(y, 1), "z": z}
    d.update(kw)
    return d


ANCHORS = {
    "beach": {
        # the hero stone's empty patch (beach(hero_gap=True) leaves the painted boulder out): x, y = contact point
        # (bottom centre) of a rock there; a prop drawn ~420 units wide is placed at Placed.scale = "scale"
        "hero_stone": _anchor(622, 2185, 0.0, centre=wpos(622, 2050), width_units=round(507 * K, 1),
                              scale=round(507 * K / 420.0, 3), note="rock prop ~420 units wide: scale it by 'scale'"),
        "sack": _anchor(1240, 1150, round(beach_z(1590.0), 1), mouth_width_units=round(380 * K, 1)),
        "cart": _anchor(1200, 680, 2400.0),
        "horizon_y": round(wpos(0, B_H)[1], 1),
    },
    "store": {
        # boxes slide along the counter top between these points (box bottoms on the line); a carry box there
        # is about `box_w_units` wide (the shelf boxes are 95 units seen at z 325)
        "counter_top_left": _anchor(60, 1972, 10.0, box_w_units=125.0),
        "counter_top_right": _anchor(990, 1970, 10.0, box_w_units=125.0),
        "register": _anchor(1270, 1760, 15.0, w_units=round(520 * K, 1), h_units=round(440 * K, 1)),
        "drawer": _anchor(1164, 1897, 12.0, w_units=round(260 * K, 1), h_units=round(80 * K, 1),
                          travel_units=round(DRAWER_TRAVEL[1] * K, 1)),
        "sign_board": {"x0": round(wpos(SIGN_INNER[0], 0)[0], 1), "y0": round(wpos(0, SIGN_INNER[1])[1], 1),
                       "x1": round(wpos(SIGN_INNER[2], 0)[0], 1), "y1": round(wpos(0, SIGN_INNER[3])[1], 1),
                       "z": 200.0, "note": "blank cream field inside the red frame; type a price into it at z 199"},
        "buyer_bust": _anchor(640, 1990, 60.0, head_w_units=150.0,
                              note="bust bottom at the counter's front edge; stands behind it (the counter hides "
                                   "the cut); faces the camera in front of the shelves"),
    },
    "xmas": {
        "box_spot": _anchor(650, 1900, 0.0, scale=1.0, box_w_units=300.0,
                            note="contact point (bottom centre) of a carry box ~300 units wide on the carpet"),
        "child_bust": _anchor(560, 2060, -60.0, head_w_units=260.0,
                              note="bust bottom centre; in front of the tree, its lights soft behind"),
        "tree": _anchor(300, 700, 800.0),
        "fire": _anchor(1400, 1140, 660.0),
    },
    "tv": {"bust": {"x": 0.0, "y": 960.0, "z": 0.0, "head_y": -120.0, "head_w_units": 330.0,
                    "note": "bust bottom at the frame bottom, in front of the couch back (z 60)"}},
}

FOCUS = {
    "beach": {"near_stones": -240.0, "stone_B": round(beach_z(2500.0), 1), "hero": 0.0, "stone_F": 9.5,
              "stone_D": 123.0, "sack_front": round(beach_z(1590.0), 1), "sack_back": round(beach_z(1395.0), 1),
              "mid_stones": 579.0, "cart": 2400.0, "shore": 5600.0, "surf": 7000.0, "sea": 13000.0,
              "headland": 25000.0, "sky": 60000.0},
    "store": {"floor": -300.0, "counter_front": -20.0, "box_line": 10.0, "drawer": 12.0, "register": 15.0,
              "counter_top": 40.0, "buyer": 60.0, "sign": 200.0, "garland": 230.0, "window": 260.0, "boxes": 325.0,
              "shelf": 330.0, "wall": 420.0, "street": 3000.0},
    "xmas": {"fg_bauble": -380.0, "fg_branch": -300.0, "child": -60.0, "paper": -50.0, "box_spot": 0.0,
             "armchair": 10.0, "carpet_mid": 310.0, "presents": 330.0, "fireplace": 650.0, "tree": 800.0,
             "lamp": 860.0, "window": 950.0, "outside": 6000.0},
    "tv": {"bust": 0.0, "couch": 60.0, "plant": 200.0, "panel": 420.0, "curtain": 600.0},
}


def layer_world_box(set_name: str, layer: str):
    L = spec_of(set_name, layer)
    meta = layer_meta(set_name)[layer]
    if meta["groups"]:
        x0, y0, x1, y1 = polys_bbox(L.extent)
    else:
        x0, y0, x1, y1 = meta["box"]
    X0, Y0 = wpos(x0, y0)
    X1, Y1 = wpos(x1, y1)
    return X0, Y0, X1, Y1


def safe_bounds(set_name: str, zoom: float, margin: float = 30.0, roll: float = 0.0) -> dict:
    """Camera-centre limits (x0, x1, y0, y1; None = unbounded) per layer at a zoom so that no CUT edge of any
    layer enters the frame; 'camera' = all of them together."""
    r = math.radians(roll)
    c, sn = abs(math.cos(r)), abs(math.sin(r))
    hw = (WIDTH * c + HEIGHT * sn) / 2 + margin
    hh = (WIDTH * sn + HEIGHT * c) / 2 + margin
    out = {}
    tot = [-1e9, 1e9, -1e9, 1e9]
    if set_name in ("tv", "tv_studio"):
        boxes = [("studio", 600.0, TV_BOX, "lrtb")]
    else:
        boxes = [(L.name, L.z, layer_world_box(set_name, L.name), L.open_edges)
                 for L in SPECS[set_name].layers if L.open_edges]
    for name, z, (X0, Y0, X1, Y1), oe in boxes:
        m = lens.layer_scale(z, zoom)
        pan = lens.pan_factor(z, zoom)
        if m is None:
            continue
        b = [None, None, None, None]
        if "l" in oe:
            b[0] = (m * X0 + hw) / pan
        if "r" in oe:
            b[1] = (m * X1 - hw) / pan
        if "t" in oe:
            b[2] = (m * Y0 + hh) / pan
        if "b" in oe:
            b[3] = (m * Y1 - hh) / pan
        out[name] = tuple(None if v is None else round(v, 1) for v in b)
        for i, v in enumerate(b):
            if v is not None:
                tot[i] = max(tot[i], v) if i in (0, 2) else min(tot[i], v)
    out["camera"] = tuple(None if abs(v) >= 1e9 else round(v, 1) for v in tot)
    return out


def clamp(set_name: str, cam: Camera, margin: float = 30.0) -> Camera:
    """The camera moved inside the set's safe bounds at its zoom (keeps the zoom)."""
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


def _visible(p: Placed, cam: Camera | None, margin=40.0) -> bool:
    if cam is None or p.fixed:
        return True
    from toon.stage.compose import screen_box
    b = screen_box(p, cam)
    if b is None:
        return False
    return b[2] > -margin and b[0] < WIDTH + margin and b[3] > -margin and b[1] < HEIGHT + margin


def cull(placed, cam):
    """Drop sprites that are off screen (or behind the lens) for this camera."""
    return [p for p in placed if _visible(p, cam)]


SET_FN = {"beach": beach, "store": store, "xmas": xmas, "tv": tv_studio}
STAGE_BG = {"beach": (126, 195, 252), "store": (253, 226, 180), "xmas": (96, 67, 147), "tv": (251, 184, 121)}


def prewarm(sets=("beach", "store", "xmas", "tv")) -> float:
    """Build every sprite once (fits, layers, warp states, drawer, snow, sweeps, glows, the TV studio), so a
    forked renderer only reads memory; the disk cache is written atomically."""
    t0 = time.perf_counter()
    for S in sets:
        if S == "tv":
            for part in ("curtain", "panel", "couch", "plant", "cone"):
                tv_sprite(part)
            continue
        layer_meta(S)
        for L in SPECS[S].layers:
            meta = layer_meta(S)[L.name]
            if meta["groups"]:
                for g in meta["groups"]:
                    sprite(S, L.name, g)
            else:
                hook = ANIM.get((S, L.name), {})
                for st in range(hook.get("states", 1)):
                    sprite(S, L.name, None, st)
    if "store" in sets:
        for st in range(1, DRAWER_STATES):
            drawer_sprite(st)
        for st in range(SNOW_STATES):
            store_snow(st)
        for st in range(SWEEP_STATES):
            glass_sweep(st, "top")
            glass_sweep(st, "front")
    if "xmas" in sets:
        xmas_derived()
        for nm, *_ in X_FG:
            fg_sprite(nm)
        for st in range(SNOW_STATES):
            xmas_snow(st)
    for S in sets:
        SET_FN[S](0.0, None)
        SET_FN[S](0.0, None, rest=True)
    return time.perf_counter() - t0
