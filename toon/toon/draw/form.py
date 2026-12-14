"""Form-model drawing (prototype): build a head from simple 3D masses, then derive 2D ink from them.

The model is a signed-distance field made of ellipsoids blended with a smooth minimum, grouped into
materials (skin, hair, beard), each with sub-labels (skin / nose / ear, beard / mustache). A camera
with yaw, pitch, roll and a mild perspective ray-marches the field into buffers (mask, depth, camera
normal, label, model position). From the buffers come, in 2D design units:

    mask_paths(buf, mask)        flat-fill polygons for any region (a material, the shade, the rim)
    edge_chains(buf, E)          ink polylines along an edge map (depth jumps, material boundaries)
    surface_curves(...)          curves defined on the surface in head coordinates (wrinkles, strands),
                                 snapped to the surface, projected, hidden-line removed, split into runs
    decal(...)                   an SVG affine that maps a feature's own 2D drawing onto the surface
                                 at an anchor (eyes, brows, mouth, nostrils)

Everything still goes through the ink kit (stroke, Pen, Guard), so the line character is unchanged.
Nothing here is used by the 2D cast; it is a separate prototype.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from toon.draw.ink import path_d


# ============================================================================ SDF primitives

@dataclass
class Prim:
    c: tuple
    r: tuple
    group: str            # material: skin | hair | beard ...
    label: str = ""       # sub-label inside the material (nose, ear, mustache); defaults to the group
    k: float = 20.0       # blend radius with the rest of its group
    op: str = "add"       # add | sub (sub carves its own group)
    R: np.ndarray | None = None  # optional rotation (model -> primitive local)

    def __post_init__(self):
        self.label = self.label or self.group


def ell_sdf(P: np.ndarray, c, r, R=None) -> np.ndarray:
    """Approximate signed distance to an ellipsoid (iq's bound)."""
    Q = P - np.asarray(c, float)
    if R is not None:
        Q = Q @ R
    r = np.asarray(r, float)
    q = Q / r
    k0 = np.linalg.norm(q, axis=1)
    k1 = np.linalg.norm(q / r, axis=1)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-6)


def smin(a, b, k):
    if k <= 0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def axis_R(direction) -> np.ndarray:
    """Rotation whose local y axis points along `direction` (for elongated masses: locks, nose segments)."""
    y = np.asarray(direction, float)
    y = y / np.linalg.norm(y)
    a = np.array([1.0, 0, 0]) if abs(y[0]) < 0.9 else np.array([0, 0, 1.0])
    x = a - np.dot(a, y) * y
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    return np.stack([x, y, z], 1)  # columns: P_local = P @ R


class FormModel:
    def __init__(self, prims: list[Prim]):
        self.prims = prims
        self.groups: dict[str, list[Prim]] = {}
        for p in prims:
            self.groups.setdefault(p.group, []).append(p)
        self.labels = sorted({p.label for p in prims})

    def group_sdf(self, P, g):
        d = None
        for p in self.groups[g]:
            if p.op != "add":
                continue
            e = ell_sdf(P, p.c, p.r, p.R)
            d = e if d is None else smin(d, e, p.k)
        for p in self.groups[g]:
            if p.op == "sub":
                d = smax(d, -ell_sdf(P, p.c, p.r, p.R), p.k)
        return d

    def sdf(self, P, groups=None):
        gs = groups or list(self.groups)
        return np.min([self.group_sdf(P, g) for g in gs], axis=0)

    def grad(self, P, groups=None, eps=0.7):
        g = np.zeros_like(P)
        for i in range(3):
            d = np.zeros(3)
            d[i] = eps
            g[:, i] = self.sdf(P + d, groups) - self.sdf(P - d, groups)
        return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)

    def label_of(self, P) -> np.ndarray:
        gs = list(self.groups)
        D = np.stack([self.group_sdf(P, g) for g in gs], 0)
        gi = np.argmin(D, 0)
        out = np.empty(len(P), dtype=object)
        for k, g in enumerate(gs):
            sel = gi == k
            if not sel.any():
                continue
            adds = [p for p in self.groups[g] if p.op == "add"]
            E = np.stack([ell_sdf(P[sel], p.c, p.r, p.R) for p in adds], 0)
            out[sel] = np.array([adds[i].label for i in np.argmin(E, 0)], dtype=object)
        return np.array([self.labels.index(x) for x in out], dtype=np.int16)

    def snap(self, P, groups=None, iters=8):
        P = np.array(P, float, copy=True)
        for _ in range(iters):
            d = self.sdf(P, groups)
            P -= d[:, None] * self.grad(P, groups)
        return P


# ============================================================================ camera and buffers

def rot_matrix(yaw, pitch, roll):
    a, b, c = map(math.radians, (yaw, pitch, roll))
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


@dataclass
class Cam:
    yaw: float = 0.0
    pitch: float = 0.0   # + = chin toward the viewer (head tipped back)
    roll: float = 0.0
    F: float = 2600.0    # camera distance: a little perspective

    @property
    def R(self):
        return rot_matrix(self.yaw, self.pitch, self.roll)

    def project(self, P):
        Q = np.asarray(P, float) @ self.R.T
        s = self.F / (self.F - Q[:, 2])
        return np.stack([Q[:, 0] * s, Q[:, 1] * s], 1), Q[:, 2]

    def eye_model(self):
        return self.R.T @ np.array([0, 0, self.F])


@dataclass
class Buffers:
    x0: float
    y0: float
    step: float
    mask: np.ndarray
    depth: np.ndarray
    ncam: np.ndarray
    label: np.ndarray
    pos: np.ndarray
    names: list
    cam: Cam = field(repr=False, default=None)

    def code(self, *names):
        return [self.names.index(n) for n in names if n in self.names]

    def is_label(self, *names):
        return np.isin(self.label, self.code(*names)) & self.mask


def render(model: FormModel, cam: Cam, box, step: float = 1.6, iters: int = 140) -> Buffers:
    x0, y0, x1, y1 = box
    xs = np.arange(x0, x1, step)
    ys = np.arange(y0, y1, step)
    X, Y = np.meshgrid(xs, ys)
    H, W = X.shape
    O = np.array([0, 0, cam.F])
    D = np.stack([X.ravel(), Y.ravel(), -np.full(X.size, cam.F)], 1)
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    t = (520 - cam.F) / D[:, 2]
    t1 = (-560 - cam.F) / D[:, 2]
    R = cam.R
    hit = np.zeros(X.size, bool)
    act = np.arange(X.size)
    for _ in range(iters):
        if len(act) == 0:
            break
        Pc = O + D[act] * t[act, None]
        d = model.sdf(Pc @ R)
        h = d < 0.3
        hit[act[h]] = True
        t[act] += np.maximum(d, 0.25) * 0.85
        keep = ~h & (t[act] < t1[act])
        act = act[keep]
    mask = hit.reshape(H, W)
    idx = np.nonzero(hit)[0]
    Pc = O + D[idx] * t[idx, None]
    Pm = Pc @ R
    nm = model.grad(Pm)
    nc = nm @ R.T
    depth = np.full(X.size, -1e9)
    depth[idx] = Pc[:, 2]
    ncam = np.zeros((X.size, 3))
    ncam[idx] = nc
    pos = np.zeros((X.size, 3))
    pos[idx] = Pm
    lab = np.full(X.size, -1, np.int16)
    lab[idx] = model.label_of(Pm)
    return Buffers(x0, y0, step, mask, depth.reshape(H, W), ncam.reshape(H, W, 3), lab.reshape(H, W),
                   pos.reshape(H, W, 3), model.labels, cam)


# ============================================================================ 2D derivations

def _px_to_units(buf: Buffers, P):
    P = np.asarray(P, float)
    return np.stack([buf.x0 + P[:, 0] * buf.step, buf.y0 + P[:, 1] * buf.step], 1)


def _smooth_closed(P, win=5):
    if len(P) < win * 2:
        return P
    k = np.ones(win) / win
    ext = np.vstack([P[-win:], P, P[:win]])
    return np.stack([np.convolve(ext[:, i], k, "same")[win:-win] for i in (0, 1)], 1)


def mask_paths(buf: Buffers, mask, min_area: float = 40.0, blur: float = 1.2, smooth: int = 5) -> list[np.ndarray]:
    """Closed polygons (design units) of a mask, smoothed so the stair steps go. Use with evenodd."""
    m = (mask.astype(np.float32) * 255)
    if blur:
        m = cv2.GaussianBlur(m, (0, 0), blur)
    m = (m > 127).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        c = c[:, 0, :].astype(float)
        if abs(cv2.contourArea(c.astype(np.float32))) * buf.step ** 2 < min_area or len(c) < 8:
            continue
        out.append(_px_to_units(buf, _smooth_closed(c, smooth)))
    return out


def region_d(polys) -> str:
    return "".join(path_d(p) for p in polys)


def thin(mask):
    from toon.draw.measure import _thin
    return _thin(mask)


def trace_chains(sk: np.ndarray) -> list[np.ndarray]:
    """Walk a 1-px skeleton into polylines (pixel coords, x/y), splitting at junctions."""
    pts = set(map(tuple, np.argwhere(sk)))
    nb8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    def nbrs(p):
        return [(p[0] + a, p[1] + b) for a, b in nb8 if (p[0] + a, p[1] + b) in pts]
    deg = {p: len(nbrs(p)) for p in pts}
    seen = set()
    chains = []

    def walk(start):
        ch = [start]
        seen.add(start)
        cur = start
        while True:
            nx = [q for q in nbrs(cur) if q not in seen]
            if not nx:
                break
            # prefer 4-neighbours so the walk does not skip corners
            nx.sort(key=lambda q: abs(q[0] - cur[0]) + abs(q[1] - cur[1]))
            cur = nx[0]
            ch.append(cur)
            seen.add(cur)
            if deg[cur] >= 3:
                break
        return ch
    for p in sorted(pts):
        if deg[p] == 1 and p not in seen:
            chains.append(walk(p))
    for p in sorted(pts):
        if p not in seen:
            chains.append(walk(p))
    return [np.array([[c, r] for r, c in ch], float) for ch in chains if len(ch) > 1]


def _smooth_open(P, win=5):
    if len(P) < win + 2:
        return P
    k = np.ones(win) / win
    out = P.copy()
    for i in (0, 1):
        pad = np.r_[np.full(win, P[0, i]), P[:, i], np.full(win, P[-1, i])]
        out[:, i] = np.convolve(pad, k, "same")[win:-win]
    return out


def edge_chains(buf: Buffers, E: np.ndarray, min_len: float = 8.0) -> list[np.ndarray]:
    out = []
    for ch in trace_chains(thin(E)):
        P = _px_to_units(buf, _smooth_open(ch, 5))
        if len(P) > 2 and np.linalg.norm(np.diff(P, axis=0), axis=1).sum() >= min_len:
            out.append(P[::2] if len(P) > 6 else P)
    return out


def depth_edges(buf: Buffers, thr: float = 9.0) -> np.ndarray:
    """Occluding-contour pixels inside the figure: the near side of every depth jump above thr."""
    D, M = buf.depth, buf.mask
    E = np.zeros_like(M)
    j = D[:, :-1] - D[:, 1:]
    both = M[:, :-1] & M[:, 1:]
    E[:, :-1] |= both & (j > thr)
    E[:, 1:] |= both & (j < -thr)
    j = D[:-1] - D[1:]
    both = M[:-1] & M[1:]
    E[:-1] |= both & (j > thr)
    E[1:] |= both & (j < -thr)
    return E


def label_edges(buf: Buffers, a: list[str], b: list[str]) -> np.ndarray:
    """Pixels of label set a that touch label set b."""
    A = buf.is_label(*a)
    B = buf.is_label(*b)
    Bd = cv2.dilate(B.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    return A & Bd


# ============================================================================ surface curves and decals

def resample3(P, spacing):
    P = np.asarray(P, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if d[-1] < 1e-6:
        return P[:1]
    s = np.linspace(0, d[-1], max(2, int(d[-1] / spacing) + 1))
    return np.stack([np.interp(s, d, P[:, i]) for i in range(3)], 1)


def visible(buf: Buffers, P3, allowed: list[str] | None = None, tol: float = 3.5):
    cam = buf.cam
    P2, z = cam.project(P3)
    c = np.round((P2[:, 0] - buf.x0) / buf.step).astype(int)
    r = np.round((P2[:, 1] - buf.y0) / buf.step).astype(int)
    H, W = buf.mask.shape
    ok = (c >= 0) & (c < W) & (r >= 0) & (r < H)
    vis = np.zeros(len(P3), bool)
    cc, rr = c[ok], r[ok]
    v = buf.mask[rr, cc] & (z[ok] >= buf.depth[rr, cc] - tol)
    if allowed is not None:
        v &= np.isin(buf.label[rr, cc], buf.code(*allowed))
    vis[np.nonzero(ok)[0]] = v
    return P2, vis


def runs(P2, vis, min_len: float = 5.0) -> list[np.ndarray]:
    out, cur = [], []
    for p, v in zip(P2, vis):
        if v:
            cur.append(p)
        else:
            if len(cur) > 1:
                out.append(np.asarray(cur))
            cur = []
    if len(cur) > 1:
        out.append(np.asarray(cur))
    return [r for r in out if np.linalg.norm(np.diff(r, axis=0), axis=1).sum() >= min_len]


def surface_curves(model: FormModel, buf: Buffers, pts3, groups=None, allowed=None, spacing: float = 2.0,
                   snap: bool = True, min_len: float = 5.0, tol: float = 3.5) -> list[np.ndarray]:
    """A curve given in head coordinates: snapped onto the surface, projected, hidden parts removed."""
    P = resample3(pts3, spacing)
    if snap:
        P = model.snap(P, groups)
    P2, vis = visible(buf, P, allowed, tol)
    return runs(P2, vis, min_len)


def local_frame(model: FormModel, anchor, groups=None):
    a = model.snap(np.asarray([anchor], float), groups)[0]
    n = model.grad(a[None], groups)[0]
    ex = np.array([1.0, 0, 0])
    if abs(n[0]) > 0.85:  # on a side face (an ear, a temple): run along the face toward the front
        ex = np.array([0, 0, -np.sign(n[0])])
    tu = ex - np.dot(ex, n) * n
    tu /= np.linalg.norm(tu)
    tv = np.cross(n, tu)
    return a, n, tu, tv


def to_surface(model, frame, pts2, groups=None, snap=True):
    a, n, tu, tv = frame
    P = np.asarray(pts2, float)
    P3 = a + P[:, :1] * tu + P[:, 1:2] * tv
    return model.snap(P3, groups) if snap else P3


def decal(buf: Buffers, frame, h: float = 8.0):
    """SVG transform mapping a feature's local 2D drawing (x along tu, y along tv) onto the surface at the
    frame's anchor, plus how squarely the surface faces the camera (n . view, 0..1) and visibility."""
    cam = buf.cam
    a, n, tu, tv = frame
    P2, z = cam.project(np.stack([a, a + tu * h, a + tv * h]))
    J = np.stack([(P2[1] - P2[0]) / h, (P2[2] - P2[0]) / h], 1)
    t = P2[0]
    facing = float((n @ cam.R.T)[2])
    _, vis = visible(buf, a[None], None, tol=6.0)
    tr = f"matrix({J[0, 0]:.5f} {J[1, 0]:.5f} {J[0, 1]:.5f} {J[1, 1]:.5f} {t[0]:.3f} {t[1]:.3f})"
    return tr, facing, bool(vis[0])


def sample_surface(model: FormModel, buf: Buffers, n: int, rng, groups, allowed, region=None):
    """Random visible points on a material, from the buffer (model coords + screen coords)."""
    M = buf.is_label(*allowed)
    if region is not None:
        M &= region
    idx = np.argwhere(M)
    if len(idx) == 0:
        return np.zeros((0, 3)), np.zeros((0, 2))
    pick = idx[rng.choice(len(idx), size=min(n, len(idx)), replace=False)]
    P3 = buf.pos[pick[:, 0], pick[:, 1]]
    P2 = np.stack([buf.x0 + pick[:, 1] * buf.step, buf.y0 + pick[:, 0] * buf.step], 1)
    return P3, P2


def grow_strands(model: FormModel, buf: Buffers, seeds3, direction_fn, length, steps: int = 6, groups=None,
                 allowed=None, lift: float = 1.0, min_len: float = 6.0, rng=None, wave: float = 0.25):
    """Grow strands over a surface from seed points along a direction field (model space), re-snapping
    each step so they hug the form; return visible 2D runs."""
    out = []
    rng = rng or np.random.default_rng(0)
    for s in seeds3:
        P = [s]
        L = length() if callable(length) else length
        ph = rng.uniform(0, 6.28)
        for k in range(steps):
            p = P[-1]
            n = model.grad(p[None], groups)[0]
            d = np.asarray(direction_fn(p), float)
            d = d - np.dot(d, n) * n
            nd = np.linalg.norm(d)
            if nd < 1e-6:
                break
            d /= nd
            side = np.cross(n, d)
            d = d + side * wave * math.sin(ph + k * 1.4)
            q = p + d / np.linalg.norm(d) * L / steps
            q = model.snap(q[None], groups, iters=3)[0] + n * lift
            P.append(q)
        if len(P) < 3:
            continue
        P2, vis = visible(buf, resample3(np.asarray(P), 2.0), allowed, tol=5.0)
        out += runs(P2, vis, min_len)
    return out
