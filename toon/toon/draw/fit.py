"""Fitting: turn one of our own finished illustrations into editable code-drawn data, and redraw it.

    fitted = fit_image("bust.png")            # -> Fitted (fills, blacks, strokes, dots)
    rgba   = render(fitted, scale=1.0)        # H x W x 4 uint8, drawn with the ink kit + rsvg
    save(fitted, "bust.json"); fitted = load("bust.json")
    m = measure(target_rgba, rgba)            # SSIM, colour error, ink precision / recall, diff image

Coordinates are image pixels of the source (x right, y down, pixel centres at +0.5). render(scale=s)
rasterises at s output pixels per source pixel. `Canvas` and `rasterise` from svg.py do the drawing.

What the data is
----------------
* Fill    flat colour region: closed rings (outer + holes, even-odd), colour, draw order. Fills are
          completed under the ink (each ink pixel goes to the nearest flat colour), and a fill is
          also extended over any hole or 1 px seam that a LATER fill paints, so neighbouring fills
          overlap instead of leaving anti-aliased gaps.
* Black   solid ink mass wider than a pen line (brows, pupils, nostrils, mouth interiors): rings.
* Stroke  one pen line: control points + a width per point (+ colour, closed flag). Redrawn with
          `ink.stroke` (no wobble, no swell, no taper: the fitted path and width ARE the line); when
          the fitted width varies along the line, `ink_profile` draws it (ink.stroke's own geometry
          with a per-point width, which ink.stroke cannot take).
* Dot     stipple dot: centre, radius, colour (blush dots, pores, ink specks).

Each record carries `part` ("" unless the fit was given a part map) so a character can be split into
layers. Pass `part_map` (int image, 0 = unassigned) + `part_names` (+ optional `part_rank`, the layer
order) to fit_image to cut every fill and black at part borders and label strokes and dots.

Method (fit_image)
------------------
 1. matte = alpha >= 128.  Lab colour of a 3x3 median-filtered copy (removes paper grain).
 2. palette: k-means on flat (low-gradient) pixels, near-duplicates merged (dE < 9), tiny clusters
    dropped. Ink = clusters darker than L* 32.
 3. ink mask: dark core (L* < 34) grown by a coverage test: each pixel near the core is unmixed
    between the ink colour and the nearest confident flat colour; coverage >= 0.5 is ink.
 4. flat labels: nearest palette colour, then slivers (<= 2 px wide) and specks are given to their
    neighbours; colours that live almost entirely in thin long components are LINE colours (the
    blue shirt check) and go to the stroke tracer with their own colour.
 5. dots: small round blobs of ink, and small round blobs of a colour that differs from what
    surrounds them (blush), become dots.
 6. blacks: opening of the ink by a disc 1.6x the typical half-width; what survives is solid black.
 7. strokes: the rest of the ink is skeletonised, the half-width read from the distance transform,
    spurs pruned, the skeleton graph split at junctions and re-joined straight through a junction
    when two branches line up (> 145 deg), end branches pulled onto the junction centre so the
    T-junction stays closed, smoothed, simplified (RDP 0.6 px), widths kept per control point.
 8. fills under the ink -> per-component rings (marching squares at 0.5, Gaussian-smoothed, RDP).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage import color as skcolor
from skimage.measure import approximate_polygon, find_contours
from skimage.morphology import disk, skeletonize

from toon.draw import ink
from toon.draw.svg import Canvas, rasterise

# ------------------------------------------------------------------------------------------ data


@dataclass
class Fill:
    color: str
    rings: list  # [[[x, y], ...], ...] outer ring(s) counter-clockwise, holes clockwise (nonzero rule)
    order: int = 0
    part: str = ""
    area: float = 0.0


@dataclass
class Black:
    color: str
    rings: list
    part: str = ""
    area: float = 0.0


@dataclass
class Stroke:
    color: str
    pts: list  # [[x, y], ...] control points
    widths: list  # full width (px) at each control point
    closed: bool = False
    part: str = ""

    @property
    def length(self) -> float:
        P = np.asarray(self.pts)
        return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) if len(P) > 1 else 0.0


@dataclass
class Dot:
    x: float
    y: float
    r: float
    color: str
    part: str = ""
    pts: list | None = None  # the dot's own irregular outline (image coords), if it was measured


@dataclass
class Fitted:
    width: int
    height: int
    fills: list = field(default_factory=list)
    blacks: list = field(default_factory=list)
    strokes: list = field(default_factory=list)
    dots: list = field(default_factory=list)
    palette: list = field(default_factory=list)  # [{"color", "kind": fill|ink|line, "share"}]
    meta: dict = field(default_factory=dict)

    def counts(self) -> dict:
        return {"fills": len(self.fills), "blacks": len(self.blacks), "strokes": len(self.strokes),
                "dots": len(self.dots), "colours": len(self.palette)}

    def select(self, parts) -> "Fitted":
        """A copy holding only the records whose part is in `parts`."""
        parts = set([parts] if isinstance(parts, str) else parts)
        keep = lambda L: [r for r in L if r.part in parts]  # noqa: E731
        return Fitted(self.width, self.height, keep(self.fills), keep(self.blacks), keep(self.strokes),
                      keep(self.dots), self.palette, dict(self.meta))


def save(f: Fitted, path) -> None:
    def rnd(o):
        if isinstance(o, float):
            return round(o, 2)
        if isinstance(o, list):
            return [rnd(v) for v in o]
        if isinstance(o, dict):
            return {k: rnd(v) for k, v in o.items()}
        return o
    d = rnd(asdict(f))
    Path(path).write_text(json.dumps(d, separators=(",", ":")))


def load(path) -> Fitted:
    d = json.loads(Path(path).read_text())
    return Fitted(d["width"], d["height"], [Fill(**r) for r in d["fills"]], [Black(**r) for r in d["blacks"]],
                  [Stroke(**r) for r in d["strokes"]], [Dot(**r) for r in d["dots"]], d.get("palette", []),
                  d.get("meta", {}))


# ------------------------------------------------------------------------------------------ helpers

def _hex(rgb) -> str:
    r, g, b = (int(round(float(v))) for v in rgb)
    return f"#{max(0, min(255, r)):02x}{max(0, min(255, g)):02x}{max(0, min(255, b)):02x}"


def _rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float)


def _lab(rgb: np.ndarray) -> np.ndarray:
    return skcolor.rgb2lab(np.clip(rgb, 0, 255).astype(np.float32) / 255.0)


def _rings_from_mask(m: np.ndarray, ox: int, oy: int, sigma: float = 1.0, tol: float = 0.5,
                     min_area: float = 3.0) -> list:
    """Sub-pixel closed rings around a binary mask crop, smoothed and simplified, in image coords."""
    pad = np.pad(m.astype(np.float32), 2)
    rings = []
    for c in find_contours(pad, 0.5):
        if len(c) < 4:
            continue
        xy = np.stack([c[:, 1] - 2 + ox + 0.5, c[:, 0] - 2 + oy + 0.5], 1)
        if np.allclose(xy[0], xy[-1]):
            xy = xy[:-1]
        if len(xy) < 3:
            continue
        if sigma > 0 and len(xy) > 8:
            s = min(sigma, len(xy) / 8)
            xy = np.stack([ndi.gaussian_filter1d(xy[:, 0], s, mode="wrap"),
                           ndi.gaussian_filter1d(xy[:, 1], s, mode="wrap")], 1)
        xy = approximate_polygon(np.vstack([xy, xy[:1]]), tol)[:-1]
        if len(xy) < 3 or abs(ink.polygon_area(xy)) < min_area:
            continue
        rings.append(xy)
    # orient: outer rings counter-clockwise (positive area), holes clockwise, so the shapes are drawn
    # with the NONZERO rule: a smoothed ring that twists in a 1-2 px channel then stays filled
    # instead of punching an even-odd slit through the fill
    out = []
    for i, R in enumerate(rings):
        probe = R[0][None]
        depth = sum(bool(ink.inside(Q, probe)[0]) for j, Q in enumerate(rings) if j != i)
        hole = depth % 2 == 1
        a = ink.polygon_area(R)
        if (a > 0) == hole:
            R = R[::-1]
        out.append(R.round(2).tolist())
    return out


def _components(mask: np.ndarray, conn: int = 2):
    lab, n = ndi.label(mask, structure=ndi.generate_binary_structure(2, conn))
    return lab, n, ndi.find_objects(lab)


# ------------------------------------------------------------------------------------------ fitting

def _palette(lab_s: np.ndarray, flat: np.ndarray, K: int = 22, merge_de: float = 9.0, min_share: float = 2e-4,
             seed: int = 0):
    pts = lab_s[flat]
    rng = np.random.default_rng(seed)
    if len(pts) > 250_000:
        pts = pts[rng.choice(len(pts), 250_000, replace=False)]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.2)
    cv2.setRNGSeed(seed)
    _, lbl, C = cv2.kmeans(pts.astype(np.float32), K, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    w = np.bincount(lbl.ravel(), minlength=K).astype(float)
    C = C.astype(float)
    cent = [C[i] for i in range(K)]
    wts = [w[i] for i in range(K)]
    while True:  # merge near-duplicates
        n = len(cent)
        best = None
        for i in range(n):
            for j in range(i + 1, n):
                d = float(np.linalg.norm(cent[i] - cent[j]))
                # inks are compared more loosely (anti-aliased browns are all ink)
                dark = lambda c: c[0] < 34 and math.hypot(c[1], c[2]) < 45  # noqa: E731
                lim = merge_de * (1.6 if dark(cent[i]) and dark(cent[j]) else 1.0)
                if d < lim and (best is None or d / lim < best[0]):
                    best = (d / lim, i, j)
        if best is None:
            break
        _, i, j = best
        cent[i] = (cent[i] * wts[i] + cent[j] * wts[j]) / (wts[i] + wts[j])
        wts[i] += wts[j]
        del cent[j], wts[j]
    tot = sum(wts)
    keep = [i for i in range(len(cent)) if wts[i] / tot >= min_share]
    return np.array([cent[i] for i in keep]), np.array([wts[i] / tot for i in keep])


def _nearest(lab_px: np.ndarray, cents: np.ndarray) -> np.ndarray:
    out = np.empty(len(lab_px), np.int32)
    for a in range(0, len(lab_px), 400_000):
        d = ((lab_px[a:a + 400_000, None, :] - cents[None]) ** 2).sum(-1)
        out[a:a + 400_000] = d.argmin(1)
    return out


def _fill_from_nearest(lbl: np.ndarray, unknown: np.ndarray) -> np.ndarray:
    """Give every `unknown` pixel the label of the nearest known pixel."""
    if not unknown.any():
        return lbl
    _, (iy, ix) = ndi.distance_transform_edt(unknown, return_indices=True)
    return lbl[iy, ix]


def _trace_skeleton(sk: np.ndarray, dist: np.ndarray, min_spur: float = 4.0, join_deg: float = 145.0):
    """Skeleton -> list of (points (N,2) xy, half-widths (N,), closed). Splits at junctions and
    re-joins the best-aligned pair of branches through each junction."""
    sk = sk.astype(bool)
    K8 = np.ones((3, 3), int)
    for _ in range(3):  # prune spurs a few rounds (a spur's removal can expose another)
        nb = ndi.convolve(sk.astype(int), K8, mode="constant") - 1
        nb = np.where(sk, nb, 0)
        junc = sk & (nb >= 3)
        seg = sk & ~junc
        slab, ns = ndi.label(seg, structure=np.ones((3, 3)))
        if ns == 0:
            break
        jdil = ndi.binary_dilation(junc, structure=np.ones((3, 3)))
        sizes = ndi.sum(np.ones_like(slab), slab, index=np.arange(1, ns + 1))
        endp = sk & (nb == 1)
        n_end = ndi.sum(endp, slab, index=np.arange(1, ns + 1))
        touch = ndi.sum(jdil & seg, slab, index=np.arange(1, ns + 1)) > 0
        hw = ndi.maximum(dist, slab, index=np.arange(1, ns + 1))
        spur = touch & (n_end >= 1) & (sizes < np.maximum(min_spur, 1.6 * hw))
        if not spur.any():
            break
        kill = np.isin(slab, np.nonzero(spur)[0] + 1)
        sk = sk & ~kill
        sk = skeletonize(sk)
    nb = ndi.convolve(sk.astype(int), K8, mode="constant") - 1
    nb = np.where(sk, nb, 0)
    junc = sk & (nb >= 3)
    seg = sk & ~junc
    jlab, nj = ndi.label(junc, structure=np.ones((3, 3)))
    jcent = np.array(ndi.center_of_mass(junc, jlab, range(1, nj + 1))).reshape(-1, 2) if nj else np.zeros((0, 2))
    slab, ns = ndi.label(seg, structure=np.ones((3, 3)))
    objs = ndi.find_objects(slab)
    H, W = sk.shape
    segs = []  # each: dict(pts yx int array ordered, ends=[jid or -1, jid or -1], closed)
    for k, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        y0, x0 = sl[0].start, sl[1].start
        sub = slab[sl] == k
        ys, xs = np.nonzero(sub)
        ys = ys + y0
        xs = xs + x0
        pix = set(zip(ys.tolist(), xs.tolist()))
        # neighbour count inside this segment
        def nbrs(p):
            y, x = p
            return [(y + dy, x + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                    if (dy or dx) and (y + dy, x + dx) in pix]
        def bfs(src, blocked=None):
            par = {src: None}
            q = [src]
            h = 0
            while h < len(q):
                c = q[h]
                h += 1
                for nq in nbrs(c):
                    if nq not in par and nq != blocked:
                        par[nq] = c
                        q.append(nq)
            return q[-1], par
        ends0 = [p for p in pix if len(nbrs(p)) <= 1]
        closed = not ends0
        blocked = None
        if closed:  # a ring: cut it next to an arbitrary pixel and walk the long way round
            s0 = next(iter(pix))
            blocked = s0
            a0 = nbrs(s0)[0] if nbrs(s0) else s0
            b0, par = bfs(a0, blocked)
            order = [b0]
            while par[order[-1]] is not None:
                order.append(par[order[-1]])
            order.append(s0)
        else:
            a0, _ = bfs(ends0[0])
            b0, par = bfs(a0)
            order = [b0]
            while par[order[-1]] is not None:
                order.append(par[order[-1]])
        P = np.array(order)
        ends = []
        for p in (P[0], P[-1]):
            y, x = p
            jy0, jy1, jx0, jx1 = max(0, y - 1), min(H, y + 2), max(0, x - 1), min(W, x + 2)
            js = jlab[jy0:jy1, jx0:jx1]
            js = js[js > 0]
            ends.append(int(js[0]) - 1 if len(js) else -1)
        if closed and (ends[0] >= 0 or ends[1] >= 0):
            closed = False
        segs.append({"P": P, "ends": ends, "closed": closed and len(P) > 6})
    # isolated junction blobs with no segments (tiny crosses) are dropped.
    # ---- pair branches through each junction
    inc: dict[int, list] = {}
    for si, s in enumerate(segs):
        for e in (0, 1):
            j = s["ends"][e]
            if j >= 0 and not s["closed"]:
                inc.setdefault(j, []).append((si, e))

    def outdir(si, e):
        P = segs[si]["P"][:, ::-1].astype(float)  # xy
        if e == 1:
            P = P[::-1]
        n = min(len(P) - 1, 10)
        if n < 1:
            return np.zeros(2)
        v = P[n] - P[0]
        return v / max(np.linalg.norm(v), 1e-9)

    link = {}  # (si, e) -> (sj, f)
    cos_lim = math.cos(math.radians(join_deg))
    for j, lst in inc.items():
        dirs = {k: outdir(*k) for k in lst}
        cand = []
        for a in range(len(lst)):
            for b in range(a + 1, len(lst)):
                if lst[a][0] == lst[b][0]:
                    continue
                c = float(np.dot(dirs[lst[a]], dirs[lst[b]]))
                if c < cos_lim:
                    cand.append((c, lst[a], lst[b]))
        cand.sort()
        used = set()
        for c, ka, kb in cand:
            if ka in used or kb in used:
                continue
            used.add(ka)
            used.add(kb)
            link[ka] = kb
            link[kb] = ka
    # ---- walk chains
    done = set()
    out = []

    def seg_xy(si, forward):
        P = segs[si]["P"][:, ::-1].astype(float)
        return P if forward else P[::-1]

    for si, s in enumerate(segs):
        if si in done:
            continue
        if s["closed"]:
            done.add(si)
            P = s["P"][:, ::-1].astype(float)
            out.append((P, dist[s["P"][:, 0], s["P"][:, 1]], True))
            continue
        # go back to the chain start
        cur, e_in = si, 0
        visited = {si}
        while (cur, e_in) in link:
            nj, nf = link[(cur, e_in)]
            if nj in visited:
                break
            visited.add(nj)
            cur, e_in = nj, 1 - nf
        # now walk forward from (cur, e_in) end
        chain = []
        start_si, start_e = cur, e_in
        cur, e = start_si, start_e
        loop = False
        while True:
            done.add(cur)
            chain.append((cur, e == 0))
            out_end = 1 - e
            if (cur, out_end) in link:
                nj, nf = link[(cur, out_end)]
                if nj in done:
                    loop = nj == start_si
                    break
                cur, e = nj, nf
            else:
                break
        pts, hws = [], []
        # start junction centre
        first_si, first_fw = chain[0]
        e0 = 0 if first_fw else 1
        j0 = segs[first_si]["ends"][e0]
        if j0 >= 0 and not loop:
            c = jcent[j0][::-1]
            pts.append(c[None])
            hws.append(np.array([dist[int(round(jcent[j0][0])), int(round(jcent[j0][1]))]]))
        for idx, (ci, fw) in enumerate(chain):
            P = seg_xy(ci, fw)
            yx = P[:, ::-1].astype(int)
            if idx > 0:
                # the junction passed through
                jprev = segs[ci]["ends"][0 if fw else 1]
                if jprev >= 0:
                    c = jcent[jprev][::-1]
                    pts.append(c[None])
                    hws.append(np.array([dist[int(round(jcent[jprev][0])), int(round(jcent[jprev][1]))]]))
            pts.append(P)
            hws.append(dist[yx[:, 0], yx[:, 1]])
        last_si, last_fw = chain[-1]
        e1 = 1 if last_fw else 0
        j1 = segs[last_si]["ends"][e1]
        if j1 >= 0 and not loop:
            c = jcent[j1][::-1]
            pts.append(c[None])
            hws.append(np.array([dist[int(round(jcent[j1][0])), int(round(jcent[j1][1]))]]))
        P = np.vstack(pts)
        hw = np.concatenate(hws)
        out.append((P, hw, loop))
    return out


def _simplify_stroke(P: np.ndarray, hw: np.ndarray, closed: bool, tol: float = 0.6, sigma: float = 1.6):
    """Smooth a pixel path, cut it to a modest number of control points, keep widths per point."""
    n = len(P)
    if n >= 5:
        mode = "wrap" if closed else "nearest"
        s = min(sigma, n / 5)
        Q = np.stack([ndi.gaussian_filter1d(P[:, 0], s, mode=mode), ndi.gaussian_filter1d(P[:, 1], s, mode=mode)], 1)
        if not closed:  # keep the true ends
            Q[0], Q[-1] = P[0], P[-1]
        hws = ndi.median_filter(hw, size=3, mode="wrap" if closed else "nearest")
        hws = ndi.gaussian_filter1d(hws.astype(float), min(1.0, n / 5), mode=mode)
    else:
        Q, hws = P.astype(float), hw.astype(float)
    if closed:
        Qc = np.vstack([Q, Q[:1]])
        A = approximate_polygon(Qc, tol)
    else:
        A = approximate_polygon(Q, tol)
    # control point indices (nearest original sample)
    idx = np.array([int(np.argmin(((Q - a) ** 2).sum(1))) for a in A])
    if closed:
        A = A[:-1]
        idx = idx[:-1]
    # densify very long spans so the width profile is kept (one control point per ~24 px)
    pts, wid = [], []
    for k in range(len(A) - (0 if closed else 1)):
        i0, i1 = idx[k], idx[(k + 1) % len(idx)]
        pts.append(A[k])
        wid.append(hws[i0])
        if i1 > i0 + 30:
            for m in range(i0 + 24, i1 - 12, 24):
                pts.append(Q[m])
                wid.append(hws[m])
    if not closed:
        pts.append(A[-1])
        wid.append(hws[idx[-1]])
    return np.asarray(pts), np.asarray(wid)


_LAST: dict = {}  # internals of the last fit (debugging)


def _split_by_part(s: Stroke, part_at, min_run: float = 22.0, step: float = 2.0) -> list:
    """Cut a stroke where it crosses from one part's region into another's. Runs shorter than
    `min_run` px join their longer neighbour; cut pieces overlap by one sample so they still meet."""
    P = np.asarray(s.pts, float)
    Wd = np.asarray(s.widths, float)
    if len(P) < 2:
        s.part = part_at(*P[0])
        return [s]
    d = ink.arclen(P)
    n = max(2, int(d[-1] / step) + 1)
    t = np.linspace(0, d[-1], n)
    Q = np.stack([np.interp(t, d, P[:, 0]), np.interp(t, d, P[:, 1])], 1)
    Wq = np.interp(t, d, Wd)
    lab = [part_at(x, y) for x, y in Q]
    runs = []
    for i, name in enumerate(lab):
        if runs and runs[-1][0] == name:
            runs[-1][2] = i
        else:
            runs.append([name, i, i])
    changed = True
    while changed and len(runs) > 1:
        changed = False
        lens = [(r[2] - r[1] + 1) * step for r in runs]
        k = int(np.argmin(lens))
        if lens[k] < min_run:
            if k == 0:
                j = 1
            elif k == len(runs) - 1:
                j = k - 1
            else:
                j = k - 1 if lens[k - 1] >= lens[k + 1] else k + 1
            a, b = min(j, k), max(j, k)
            runs[a] = [runs[j][0], runs[a][1], runs[b][2]]
            del runs[b]
            # merge equal neighbours
            m = []
            for r in runs:
                if m and m[-1][0] == r[0]:
                    m[-1][2] = r[2]
                else:
                    m.append(r)
            runs = m
            changed = True
    if len(runs) == 1 or s.closed:
        names = lab
        s.part = max(set(names), key=names.count)
        return [s]
    out = []
    for name, i0, i1 in runs:
        i1 = min(n - 1, i1 + 1)
        seg = Q[i0:i1 + 1]
        A = approximate_polygon(seg, 0.6)
        idx = [int(np.argmin(((seg - a) ** 2).sum(1))) for a in A]
        out.append(Stroke(s.color, A.round(2).tolist(), [round(float(Wq[i0 + k]), 2) for k in idx], False, name))
    return out


def fit_image(path, part_map: np.ndarray | None = None, part_names: dict | None = None,
              part_rank: dict | None = None, ink_L: float = 34.0, width_bias: float = 0.9,
              underlap: dict | None = None, verbose: int = 1) -> Fitted:
    """Fit one illustration (RGBA PNG with a transparent background, or RGB) -> Fitted.

    part_map   optional int image (H x W), 0 = no part; fills and blacks are cut at part borders,
               strokes and dots take the part under most of their points.
    part_names {int: name}; part_rank {name: layer index} (lower draws first)."""
    t0 = time.perf_counter()
    T = {}
    underlap = dict(underlap or {})
    im = Image.open(path).convert("RGBA")
    A = np.asarray(im)
    H, W = A.shape[:2]
    rgb = A[..., :3].astype(np.float32)
    matte = A[..., 3] >= 128
    med = cv2.medianBlur(A[..., :3], 3).astype(np.float32)
    lab_s = _lab(med)
    lab_r = _lab(rgb)
    L = lab_r[..., 0]

    # ---- palette
    gx = cv2.Sobel(lab_s[..., 0], cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lab_s[..., 0], cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    flat = matte & (grad < 18) & ndi.binary_erosion(matte, iterations=3)
    cents, shares = _palette(lab_s, flat)
    chroma = np.hypot(cents[:, 1], cents[:, 2])
    is_ink = (cents[:, 0] < 32) & (chroma < 45)
    if not is_ink.any():
        is_ink[np.argmin(cents[:, 0])] = True
    T["palette"] = time.perf_counter() - t0

    # ---- ink mask
    chroma_px = np.hypot(lab_r[..., 1], lab_r[..., 2])
    core = matte & (L < ink_L - 8) & ((chroma_px < 45) | (L < 14))
    ink_rgb = np.median(rgb[core & (ndi.distance_transform_edt(core) >= 1.5)], axis=0) if core.any() else np.array([23, 11, 8.])
    fill_c = cents[~is_ink]
    fill_idx = np.nonzero(~is_ink)[0]
    near_core = ndi.distance_transform_edt(~core)
    confident = matte & (near_core > 3.0) & (L >= ink_L)
    lbl_conf = np.full((H, W), -1, np.int32)
    lbl_conf[confident] = fill_idx[_nearest(lab_s[confident], fill_c)]
    lbl_conf[~matte] = -2  # background
    known = (lbl_conf != -1)
    F_lbl = _fill_from_nearest(lbl_conf, ~known)
    # fill colours in RGB (median of their confident pixels)
    pal_rgb = np.zeros((len(cents), 3))
    for i in range(len(cents)):
        m = lbl_conf == i
        pal_rgb[i] = np.median(rgb[m], axis=0) if m.sum() > 20 else skcolor.lab2rgb(cents[i][None, None])[0, 0] * 255
    for i in np.nonzero(is_ink)[0]:
        pal_rgb[i] = ink_rgb
    bg_rgb = np.median(rgb[~matte], axis=0) if (~matte).any() else np.zeros(3)
    Frgb = np.where((F_lbl >= 0)[..., None], pal_rgb[np.maximum(F_lbl, 0)], bg_rgb)
    band = matte & (near_core <= 3.0)
    d = Frgb[band] - rgb[band]
    v = Frgb[band] - ink_rgb
    cov = (d * v).sum(1) / np.maximum((v * v).sum(1), 1.0)
    inkm = core.copy()
    inkm[band] = cov >= 0.5
    # the figure's outer edge is its contour line: matte pixels next to the transparent background
    # (whose 'fill' would be the background) are ink when they are darker than any flat colour
    edge = band & (F_lbl == -2)
    inkm[edge] = L[edge] < 40
    inkm &= matte | ndi.binary_dilation(matte, iterations=2)
    T["ink"] = time.perf_counter() - t0

    # ---- flat labels for the non-ink pixels
    lbl = np.full((H, W), -1, np.int32)
    sel = matte & ~inkm
    lbl[sel] = fill_idx[_nearest(lab_s[sel], fill_c)]
    # near ink, trust the confident propagated label (no fringe colours from the anti-aliasing)
    nearink = sel & (near_core <= 3.0)
    lbl[nearink] = np.where(F_lbl[nearink] >= 0, F_lbl[nearink], -1)
    lbl[~matte] = -2

    # ---- dots of a different colour (blush), before sliver cleanup removes them
    dots: list[Dot] = []
    dot_mask = np.zeros((H, W), bool)
    dist_all = None
    for i in fill_idx:
        m = lbl == i
        if not m.any():
            continue
        cl, n, objs = _components(m, 1)
        sizes = ndi.sum(m, cl, index=np.arange(1, n + 1))
        for k in np.nonzero((sizes >= 6) & (sizes <= 260))[0]:
            sl = objs[k]
            if sl is None:
                continue
            sub = cl[sl] == k + 1
            hh, ww = sub.shape
            if max(hh, ww) > 3.2 * max(1, min(hh, ww)) or max(hh, ww) > 22:
                continue
            # surrounding label
            ys, xs = sl
            y0, y1, x0, x1 = max(0, ys.start - 2), min(H, ys.stop + 2), max(0, xs.start - 2), min(W, xs.stop + 2)
            ring = ndi.binary_dilation(np.pad(sub, 2), iterations=2)[2 - (ys.start - y0):, 2 - (xs.start - x0):]
            ring = ring[: y1 - y0, : x1 - x0] & ~np.pad(sub, ((ys.start - y0, y1 - ys.stop), (xs.start - x0, x1 - xs.stop)))
            around = lbl[y0:y1, x0:x1][ring]
            around = around[around >= 0]
            if len(around) == 0:
                continue
            sur = np.bincount(around).argmax()
            if sur == i or (np.bincount(around).max() < 0.7 * len(around)):
                continue
            if np.linalg.norm(cents[i] - cents[sur]) < 14:
                continue
            fillrat = sub.sum() / (hh * ww)
            if fillrat < 0.45:
                continue
            yy, xx = np.nonzero(sub)
            # the dot's own colour: the half of its pixels furthest from the surrounding colour
            px_lab = lab_r[yy + ys.start, xx + xs.start]
            dd = np.linalg.norm(px_lab - cents[sur], axis=1)
            core_px = dd >= np.median(dd)
            col = np.median(rgb[yy + ys.start, xx + xs.start][core_px], axis=0)
            ring = _rings_from_mask(sub, xs.start, ys.start, sigma=0.5, tol=0.3, min_area=2.0) if sub.sum() >= 10 else []
            dots.append(Dot(float(xx.mean() + xs.start + 0.5), float(yy.mean() + ys.start + 0.5),
                            float(math.sqrt(sub.sum() / math.pi)), _hex(col), pts=ring[0] if ring else None))
            dot_mask[sl] |= sub
    lbl[dot_mask] = -1

    # ---- clean slivers / specks (anti-aliasing at colour borders, grain)
    line_labels = []
    for i in fill_idx:
        m = lbl == i
        tot = m.sum()
        if tot == 0:
            continue
        dm = ndi.distance_transform_edt(m)
        cl, n, objs = _components(m, 2)
        if n == 0:
            continue
        mx = ndi.maximum(dm, cl, index=np.arange(1, n + 1))
        sizes = ndi.sum(m, cl, index=np.arange(1, n + 1))
        thin_long = (mx <= 4.5) & (sizes >= 60)
        if verbose > 1:
            print(f"  label {i} {_hex(pal_rgb[i])} px={tot} thin_share={sizes[thin_long].sum() / tot:.2f} "
                  f"med_dt={np.median(dm[m]):.2f} le3.5={(dm[m] <= 3.5).mean():.2f} comps={n}")
        # a line colour: most of its mass in thin long components, and it is not a big flat area
        if (dm[m] <= 3.5).mean() > 0.85 and tot > 0.0008 * matte.sum() and np.median(dm[m]) < 2.6:
            line_labels.append(int(i))
            small = sizes < 12
            lbl[np.isin(cl, np.nonzero(small)[0] + 1)] = -1
            continue
        bad = (mx <= 1.5) | (sizes < 25)
        if bad.any():
            lbl[np.isin(cl, np.nonzero(bad)[0] + 1)] = -1
    T["labels"] = time.perf_counter() - t0

    # ---- line-colour masks (coloured strokes) are taken out of the fills
    line_masks = {i: (lbl == i) for i in line_labels}
    for i in line_labels:  # a line colour is read from the middle of its lines, not their soft edges
        core_l = ndi.distance_transform_edt(line_masks[i]) >= 1.5
        if core_l.sum() > 50:
            pal_rgb[i] = np.median(rgb[core_l], axis=0)
    for i in line_labels:
        lbl[line_masks[i]] = -1
    # fills completed under everything (ink, dots, line colours, slivers)
    unknown = (lbl == -1)
    lbl_full = _fill_from_nearest(lbl, unknown)
    lbl_full[~matte & ~inkm] = -2
    # under ink pixels outside the matte (outer edge) -> background stays background

    # ---- ink: dots, blacks, thin strokes
    dist_ink = ndi.distance_transform_edt(inkm)
    sk0 = skeletonize(inkm)
    hw_vals = dist_ink[sk0]
    hw0 = float(np.median(hw_vals)) if len(hw_vals) else 3.0
    r_t = max(6, int(round(2.2 * hw0)))
    thick = cv2.morphologyEx(inkm.astype(np.uint8), cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_t + 1, 2 * r_t + 1))).astype(bool)
    # drop thick bits that are only a fat junction (small)
    cl, n, objs = _components(thick, 2)
    if n:
        sizes = ndi.sum(thick, cl, index=np.arange(1, n + 1))
        thick &= np.isin(cl, np.nonzero(sizes >= math.pi * r_t * r_t * 3.0)[0] + 1)
    blacks_m = thick
    thin = inkm & ~ndi.binary_dilation(blacks_m, iterations=1)
    # ink dots: small compact blobs
    cl, n, objs = _components(thin, 2)
    sizes = ndi.sum(thin, cl, index=np.arange(1, n + 1)) if n else np.zeros(0)
    ink_hex = _hex(ink_rgb)
    speck = np.zeros(n, bool)
    for k in range(n):
        sl = objs[k]
        if sl is None:
            continue
        hh = sl[0].stop - sl[0].start
        ww = sl[1].stop - sl[1].start
        a = sizes[k]
        if a < 4:
            speck[k] = True
            continue
        if max(hh, ww) <= 2.6 * hw0 + 4 and max(hh, ww) <= 1.9 * max(1, min(hh, ww)) and a <= math.pi * (2.4 * hw0) ** 2:
            sub = cl[sl] == k + 1
            yy, xx = np.nonzero(sub)
            ring = _rings_from_mask(sub, sl[1].start, sl[0].start, sigma=0.5, tol=0.3, min_area=2.0) if a >= 10 else []
            dots.append(Dot(float(xx.mean() + sl[1].start + 0.5), float(yy.mean() + sl[0].start + 0.5),
                            float(math.sqrt(a / math.pi)), ink_hex, pts=ring[0] if ring else None))
            speck[k] = True
    if n:
        thin &= ~np.isin(cl, np.nonzero(speck)[0] + 1)
    T["blacks"] = time.perf_counter() - t0

    strokes: list[Stroke] = []

    ink_lab = _lab(ink_rgb[None, None])[0, 0]

    def trace(mask, col, tint=False):
        dmask = ndi.distance_transform_edt(mask)
        sk = skeletonize(mask)
        for P, hw, closed in _trace_skeleton(sk, dmask):
            if len(P) < 2:
                continue
            Q, wv = _simplify_stroke(P + 0.5, hw, closed)
            if len(Q) < 2:
                continue
            w_full = np.clip(2.0 * (wv - 0.5) + width_bias, 1.0, None)
            Lq = float(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum())
            c = col
            if tint:  # keep a line's own ink tint (navy shirt folds, red-brown contours) when it differs
                yx = np.clip(P[:, ::-1].astype(int), 0, [H - 1, W - 1])
                t_rgb = np.median(rgb[yx[:, 0], yx[:, 1]], axis=0)
                tl = _lab(t_rgb[None, None])[0, 0]
                # a different HUE (navy, red), not just a lighter thin line of the same brown
                ang = abs(math.degrees(math.atan2(tl[2], tl[1]) - math.atan2(ink_lab[2], ink_lab[1])))
                ang = min(ang, 360 - ang)
                if math.hypot(tl[1], tl[2]) > 12 and ang > 45:
                    c = _hex(t_rgb)
            if Lq < 1.5 and not closed:
                # a tiny blob: a dot is the honest record
                dots.append(Dot(float(Q[:, 0].mean()), float(Q[:, 1].mean()), float(max(w_full.max() / 2, 1.0)), c))
                continue
            if not closed and len(Q) >= 2 and Lq > 1.5 * np.median(w_full):
                # a pointed end: where the fitted width falls toward an end, run the line on to a point
                # (the skeleton stops about a half-width short of the real tip)
                wm = float(np.median(w_full))
                Ql, Wl = list(Q), list(w_full)
                for end in (0, -1):
                    we = float(Wl[end])
                    if we < 0.7 * wm:
                        nb = Ql[1] if end == 0 else Ql[-2]
                        tdir = np.asarray(Ql[end]) - np.asarray(nb)
                        tdir = tdir / max(np.linalg.norm(tdir), 1e-9)
                        tip = np.asarray(Ql[end]) + tdir * (0.4 * wm + 0.4 * we)
                        if end == 0:
                            Ql.insert(0, tip)
                            Wl.insert(0, max(0.6, 0.3 * wm))
                        else:
                            Ql.append(tip)
                            Wl.append(max(0.6, 0.3 * wm))
                Q, w_full = np.asarray(Ql), np.asarray(Wl)
            strokes.append(Stroke(c, Q.round(2).tolist(), [round(float(x), 2) for x in w_full], bool(closed)))

    trace(thin, ink_hex, tint=True)
    for i in line_labels:
        m = line_masks[i]
        m = ndi.binary_closing(m, iterations=1) & matte
        trace(m, _hex(pal_rgb[i]))
    T["strokes"] = time.perf_counter() - t0

    # ---- parts
    pm = part_map if part_map is not None else np.zeros((H, W), np.int32)
    pnames = dict(part_names or {})
    pnames.setdefault(0, "")
    prank = dict(part_rank or {})

    def part_at(x, y):
        return pnames.get(int(pm[min(H - 1, max(0, int(y))), min(W - 1, max(0, int(x)))]), "")

    if part_map is None:
        for s in strokes:
            s.part = ""
    else:  # one pen stroke may cross a part border (a lid running into a cheek fold): cut it there
        strokes[:] = [q for s in strokes for q in _split_by_part(s, part_at)]
    for dt in dots:
        dt.part = part_at(dt.x, dt.y)

    # ---- no slivers: a flat-colour piece under 40 px (after the part cut) joins its neighbour, so
    # nothing is dropped later and no hole opens between pieces
    from skimage.measure import label as _cc_label
    for _ in range(2):
        key = np.where(lbl_full >= 0, lbl_full * 1000 + pm, -1)
        cc = _cc_label(key, background=-1, connectivity=1)
        sizes = np.bincount(cc.ravel())
        small = (sizes[cc] < 40) & (cc > 0)
        if not small.any():
            break
        tmp = lbl_full.copy()
        tmp[small] = -1
        lbl_full = np.where(small, _fill_from_nearest(tmp, tmp < 0), lbl_full)
    # ---- fills -> rings, painter's order: (part rank, area desc)
    fills: list[Fill] = []
    groups = []
    pids = np.unique(pm[matte])
    areas = {}
    for i in fill_idx:
        m_i = lbl_full == i
        if not m_i.any():
            continue
        for p in pids:
            m = m_i & (pm == p)
            a = int(m.sum())
            if a == 0:
                continue
            groups.append((prank.get(pnames.get(int(p), ""), 0), -a, int(i), int(p)))
            areas[(int(i), int(p))] = a
    groups.sort()
    order_img = np.full((H, W), -1, np.int32)
    gindex = {}
    for g, (_, _, i, p) in enumerate(groups):
        gindex[(i, p)] = g
        order_img[(lbl_full == i) & (pm == p)] = g
    _LAST.update(order_img=order_img, lbl_full=lbl_full, inkm=inkm, pm=pm)
    for g, (_, negarea, i, p) in enumerate(groups):
        m = order_img == g
        later = order_img > g
        cl, n, objs = _components(m, 2)
        for k in range(n):
            sl = objs[k]
            if sl is None:
                continue
            y0, y1 = max(0, sl[0].start - 3), min(H, sl[0].stop + 3)
            x0, x1 = max(0, sl[1].start - 3), min(W, sl[1].stop + 3)
            sub = cl[y0:y1, x0:x1] == k + 1
            lat = later[y0:y1, x0:x1]
            full = ndi.binary_fill_holes(sub)
            sub2 = sub | (full & lat)
            # overlap seams by 1 px (more for parts that sway on their own, e.g. hair under the skull)
            sub2 |= ndi.binary_dilation(sub2, iterations=int(underlap.get(pnames.get(p, ""), 1))) & lat
            rings = _rings_from_mask(sub2, x0, y0, sigma=1.0, tol=0.45)
            if rings:
                fills.append(Fill(_hex(pal_rgb[i]), rings, g, pnames.get(p, ""), float(sub.sum())))
    # ---- blacks -> rings
    blacks: list[Black] = []
    for p in pids:
        m = blacks_m & (pm == p)
        if not m.any():
            continue
        cl, n, objs = _components(m, 2)
        for k in range(n):
            sl = objs[k]
            y0, y1 = max(0, sl[0].start - 2), min(H, sl[0].stop + 2)
            x0, x1 = max(0, sl[1].start - 2), min(W, sl[1].stop + 2)
            sub = cl[y0:y1, x0:x1] == k + 1
            if p != 0:  # overlap neighbouring part's black by 1 px so a cut does not show
                sub = sub | (ndi.binary_dilation(sub, iterations=1) & blacks_m[y0:y1, x0:x1])
            rings = _rings_from_mask(sub, x0, y0, sigma=0.4, tol=0.3)  # light: brows keep a hairy edge
            if rings:
                blacks.append(Black(ink_hex, rings, pnames.get(int(p), ""), float(sub.sum())))
    T["polygons"] = time.perf_counter() - t0

    palette = []
    for i in range(len(cents)):
        kind = "ink" if is_ink[i] else ("line" if int(i) in line_labels else "fill")
        same = next((q for q in palette if q["color"] == _hex(pal_rgb[i]) and q["kind"] == kind), None)
        if same:  # the ink clusters all collapse to the one measured ink colour
            same["share"] += float(shares[i])
        else:
            palette.append({"color": _hex(pal_rgb[i]), "kind": kind, "share": float(shares[i])})
    f = Fitted(W, H, fills, blacks, strokes, dots, palette,
               {"source": str(path), "half_width_px": hw0, "black_radius_px": r_t, "bg_rgb": [float(v) for v in bg_rgb],
                "ink": ink_hex, "seconds": {k: round(v, 2) for k, v in T.items()}})
    if verbose:
        print(f"fit {Path(path).name}: {f.counts()}  hw0={hw0:.2f}  colours="
              f"{[p['color'] + ':' + p['kind'][0] for p in palette]}  {T['polygons']:.1f}s")
    return f


# ------------------------------------------------------------------------------------------ drawing

def ink_profile(pts, widths, closed: bool = False, spacing: float = 0.8) -> str:
    """ink.stroke's geometry (centripetal Catmull-Rom centre line, normals, half-round caps) with a
    width PER CONTROL POINT instead of one nominal width with a random pressure profile."""
    P = np.asarray(pts, float)
    Wd = np.asarray(widths, float)
    if len(P) < 2:
        return ""
    C = ink.catmull_rom(P, closed, spacing)
    if closed:
        C = C[:-1] if np.allclose(C[0], C[-1]) else C
        Pc = np.vstack([P, P[:1]])
        Wc = np.r_[Wd, Wd[:1]]
    else:
        Pc, Wc = P, Wd
    sc = ink.arclen(Pc)
    sc = sc / max(sc[-1], 1e-9)
    d = ink.arclen(C)
    if d[-1] < 1e-3:
        return ""
    hw = 0.5 * np.interp(d / d[-1], sc, Wc)
    N = ink.normals(C, closed)
    left = C + N * hw[:, None]
    right = C - N * hw[:, None]
    if closed:
        return ink.path_d(left) + ink.path_d(right[::-1])

    def cap(i, sgn):
        t = (C[min(i + 1, len(C) - 1)] - C[max(i - 1, 0)])
        t = t / max(np.linalg.norm(t), 1e-9) * sgn
        n = np.array([-t[1], t[0]])
        r = hw[i]
        a = np.linspace(0, np.pi, 9)[1:-1]
        return C[i] + np.outer(np.cos(a), n) * r + np.outer(np.sin(a), t) * r
    return ink.path_d(np.vstack([left, cap(len(C) - 1, 1.0), right[::-1], cap(0, -1.0)]))


def stroke_d(s: Stroke, profile: bool = True) -> str:
    w = np.asarray(s.widths, float)
    if not profile or len(w) < 2 or (w.max() - w.min()) < 0.12 * w.mean():
        return ink.stroke(s.pts, float(w.mean()), taper=(0.0, 0.0), swell=0.0, wobble=0.0, tip=1.0,
                          closed=s.closed, spacing=min(1.0, max(0.4, w.mean() * 0.3)))
    return ink_profile(s.pts, w, s.closed)


def dot_d(d: Dot) -> str:
    """A dot's own outline when it was measured, else a circle."""
    if d.pts and len(d.pts) >= 3:
        return ink.path_d(np.asarray(d.pts, float))
    return ink.path_d(ink.arc(d.x, d.y, d.r, d.r, 0, 360, max(8, int(d.r * 4)))[:-1])


def _rings_d(rings, smooth: bool = False) -> str:
    out = []
    for r in rings:
        R = np.asarray(r, float)
        if smooth and len(R) >= 4:
            R = ink.catmull_rom(R, True, 1.5)[:-1]
        out.append(ink.path_d(R))
    return "".join(out)


def draw(cv: Canvas, f: Fitted, profile: bool = True, dx: float = 0.0, dy: float = 0.0, k: float = 1.0,
         layers=("fills", "dots_fill", "blacks", "strokes", "dots_ink")) -> None:
    """Draw a Fitted into a Canvas (image coords mapped by p * k + (dx, dy)).
    Order: fills (painter's order), colour dots, blacks, strokes, ink dots."""
    grp = layers
    tf = f"translate({dx:.3f},{dy:.3f}) scale({k:.6f})" if (dx or dy or k != 1.0) else ""
    ink_hex = f.meta.get("ink", ink.INK)
    with cv.group(tf):
        if "fills" in grp:
            for fl in sorted(f.fills, key=lambda r: r.order):
                cv.fill(_rings_d(fl.rings), fl.color)
        if "dots_fill" in grp:
            for d in f.dots:
                if d.color != ink_hex:
                    cv.fill(dot_d(d), d.color)
        if "blacks" in grp:
            for b in f.blacks:
                cv.fill(_rings_d(b.rings), b.color)
        if "strokes" in grp:
            for s in f.strokes:
                cv.ink(stroke_d(s, profile), float(np.mean(s.widths)), color=s.color, opacity=1.0)
        if "dots_ink" in grp:
            for d in f.dots:
                if d.color == ink_hex:
                    cv.fill(dot_d(d), d.color)


def render(f: Fitted, scale: float = 1.0, profile: bool = True, background: str | None = None) -> np.ndarray:
    """Redraw a Fitted at `scale` output px per source px -> H x W x 4 uint8 (straight alpha)."""
    cv = Canvas((0, 0, f.width, f.height), scale=scale, pad=0, background=background)
    draw(cv, f, profile)
    return cv.render()


# ------------------------------------------------------------------------------------------ measuring

def over(rgba: np.ndarray, bg) -> np.ndarray:
    """Composite straight-alpha RGBA over a flat colour -> RGB float."""
    bg = _rgb(bg) if isinstance(bg, str) else np.asarray(bg, float)
    a = rgba[..., 3:4].astype(float) / 255.0
    return rgba[..., :3].astype(float) * a + bg * (1 - a)


def ink_pixels(rgb: np.ndarray, L_max: float = 34.0) -> np.ndarray:
    lab = _lab(rgb)
    return (lab[..., 0] < L_max) & (np.hypot(lab[..., 1], lab[..., 2]) < 45)


def measure(target: np.ndarray, fit: np.ndarray, bg: str = "#1f4fb8", region: np.ndarray | None = None) -> dict:
    """SSIM (luma, Gaussian window) over the whole card and inside the figure, mean absolute colour
    error (0-255 RGB, and dE76 in Lab) inside the figure, ink precision / recall within 1 px."""
    from skimage.metrics import structural_similarity
    if fit.shape[:2] != target.shape[:2]:
        fit = np.asarray(Image.fromarray(fit).resize(target.shape[1::-1], Image.LANCZOS))
    A = over(target, bg)
    B = over(fit, bg)
    ya = A @ [0.299, 0.587, 0.114]
    yb = B @ [0.299, 0.587, 0.114]
    s, smap = structural_similarity(ya, yb, data_range=255, gaussian_weights=True, sigma=1.5,
                                    use_sample_covariance=False, full=True)
    fig = region if region is not None else (target[..., 3] >= 128) | (fit[..., 3] >= 128)
    mae = float(np.abs(A - B)[fig].mean())
    de = float(np.linalg.norm(_lab(A) - _lab(B), axis=-1)[fig].mean())
    ia = ink_pixels(A) & fig
    ib = ink_pixels(B) & fig
    da = ndi.binary_dilation(ia, iterations=1, structure=np.ones((3, 3)))
    db = ndi.binary_dilation(ib, iterations=1, structure=np.ones((3, 3)))
    prec = float((ib & da).sum() / max(ib.sum(), 1))
    rec = float((ia & db).sum() / max(ia.sum(), 1))
    diff = np.clip(np.abs(A - B).sum(-1) * 1.5, 0, 255).astype(np.uint8)
    return {"ssim": float(s), "ssim_figure": float(smap[fig].mean()), "mae_rgb": mae, "dE": de,
            "ink_precision": prec, "ink_recall": rec, "ink_px_target": int(ia.sum()), "ink_px_fit": int(ib.sum()),
            "diff": diff, "composite_target": A.astype(np.uint8), "composite_fit": B.astype(np.uint8)}


def diff_image(m: dict) -> np.ndarray:
    """A readable difference picture: grey target, red = ink only in the target (lost),
    blue = ink only in the fit (extra), brightness = colour error."""
    A = m["composite_target"].astype(float)
    g = (A @ [0.299, 0.587, 0.114])[..., None].repeat(3, -1) * 0.35 + 150
    d = m["diff"].astype(float)[..., None] / 255.0
    out = g * (1 - d) + np.array([255, 230, 60]) * d
    ia = ink_pixels(m["composite_target"].astype(float))
    ib = ink_pixels(m["composite_fit"].astype(float))
    da = ndi.binary_dilation(ia, structure=np.ones((3, 3)))
    db = ndi.binary_dilation(ib, structure=np.ones((3, 3)))
    out[ia & ~db] = [220, 20, 20]
    out[ib & ~da] = [20, 60, 230]
    return np.clip(out, 0, 255).astype(np.uint8)


if __name__ == "__main__":  # python -m toon.draw.fit IMAGE [OUT_DIR]
    import sys
    src = Path(sys.argv[1])
    out = Path(sys.argv[2] if len(sys.argv) > 2 else ".")
    out.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    f = fit_image(src)
    save(f, out / f"{src.stem}.fit.json")
    t1 = time.perf_counter()
    img = render(f, 1.0)
    t2 = time.perf_counter()
    target = np.asarray(Image.open(src).convert("RGBA"))
    m = measure(target, img)
    Image.fromarray(img).save(out / f"{src.stem}.fit.png")
    Image.fromarray(diff_image(m)).save(out / f"{src.stem}.diff.png")
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if not isinstance(v, np.ndarray)},
          f"fit {t1 - t:.1f}s render {t2 - t1:.1f}s")
