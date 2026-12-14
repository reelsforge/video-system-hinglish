"""Gary's full figure as a light cut-out rig, fitted from our own drawing films/pet-rock/refs/gary_figure.png.

    from toon.films.pet_rock import gary_fig as GF      (or the same functions through gary.figure / figure_point)
    pl = GF.figure("stand", x=0, y=900, height=900, t=t)          # (x, y) = the soles
    pl = GF.figure("lift_box", x=0, y=900, k=0.7, t=t)            # k 0..1: the box rises to face height
    pl = GF.figure("look_down", x=0, y=900, k=1.0, t=t)           # k 0..1: the head tips down toward his box side
    GF.figure_point("box", "lift_box", x=0, y=900, k=0.7)         # "head" (face centre), "box" (box centre), "feet"

UNITS: height = crown of the hair to the soles in world units (default 900). (x, y) is the soles point (between
the two shoes, on the front shoe's sole line). flip=True mirrors him (he faces screen left instead of right).
Sprites are drawn at 1 sprite px per source px = ~3 px per unit at height 900 (sharp up to height ~1800 at zoom 1).

PARTS (back to front): upper_arm (the box arm's upper arm: hidden in the drawing, drawn by code as a corduroy
sleeve in the drawing's own jacket colour, rib spacing and line widths; it shows when the box is lifted),
forearm (sleeve + cuff of the box arm), legs (trousers and shoes, static), torso (jacket, shirt, belt, neck,
completed behind the box/hand/forearm and up under the chin), pocket_arm (the other arm, hand in pocket),
head (hair, face, ears), box (the carry box, its own part), hand (the box hand, over the handle).
Joints (source px): shoulder (850, 790), elbow (1165, 1090), neck (650, 600), hip (690, 1300).
"""
from __future__ import annotations

import json
import math
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from toon.core import Placed, Sprite
from toon.draw import fit as F
from toon.draw.svg import Canvas
from toon.films.pet_rock import gary as G

SRC = G.REFS / "gary_figure.png"
FIT = G.FIT / "figure"
W_F, H_F = 1520, 2688
CROWN_Y = 13.0
FEET = (795.0, 2671.0)                 # soles point (source px)
HPX = FEET[1] - CROWN_Y                # crown to soles, source px
U0 = 900.0 / HPX                       # units per source px at height 900
PXS = 1.0                              # sprite px per source px

J = {"shoulder": (850.0, 790.0), "elbow": (1165.0, 1090.0), "neck": (650.0, 600.0), "hip": (690.0, 1300.0),
     "pocket_shoulder": (330.0, 760.0)}
BOX_C = (975.0, 985.0)
HEAD_C = (680.0, 330.0)

FPARTS = ["upper_arm", "forearm", "legs", "torso", "pocket_arm", "head", "box", "hand"]
FRANK = {p: i for i, p in enumerate(FPARTS)}
FPID = {p: i + 1 for i, p in enumerate(FPARTS)}
RANK_OF = np.array([-1] + [FRANK[p] for p in FPARTS])
PIVOT = {"upper_arm": J["shoulder"], "forearm": J["elbow"], "legs": FEET, "torso": J["hip"],
         "pocket_arm": J["pocket_shoulder"], "head": J["neck"], "box": J["elbow"], "hand": J["elbow"]}
FROM_COMPLETED = ("torso", "legs", "pocket_arm")

POLY = {
    "head": [(300, 0), (980, 0), (980, 540), (800, 585), (725, 612), (640, 618), (565, 595), (470, 560), (300, 560)],
    "hand": [(925, 680), (1160, 680), (1160, 925), (925, 925)],
    "box": [(806, 806), (1140, 806), (1140, 1156), (806, 1156)],
    "forearm": [(1085, 850), (1228, 850), (1232, 1118), (1088, 1118)],
    "pocket_arm": [(255, 690), (432, 690), (410, 820), (395, 960), (392, 1140), (420, 1200), (470, 1290),
                   (522, 1335), (522, 1505), (400, 1505), (300, 1440), (205, 1300), (160, 1200), (178, 1060),
                   (220, 900)],
}
REFC = {"skin": "#f88f62", "brown": "#a74d23", "yellow": "#feb621", "trouser": "#d78b4e", "box": "#e8a670"}


@lru_cache(maxsize=1)
def image() -> np.ndarray:
    return np.asarray(Image.open(SRC).convert("RGBA"))


def _classes(A):
    med = cv2.medianBlur(A[..., :3], 5).astype(np.float32)
    lab = F._lab(med)
    names = list(REFC)
    refs = F._lab(np.array([F._rgb(REFC[n]) for n in names])[None])[0]
    d = np.stack([np.linalg.norm(lab - r, axis=-1) for r in refs], -1)
    cls = d.argmin(-1)
    ok = d.min(-1) < 24
    return {n: (cls == i) & ok & (A[..., 3] >= 128) for i, n in enumerate(names)}


def _front_ink(pm, A):
    inkl = F.ink_pixels(A[..., :3].astype(float)) & (A[..., 3] >= 128)
    pm0 = pm.copy()
    for p in FPARTS:
        near = G._dil((pm0 == FPID[p]) & ~inkl, 6)
        pm[inkl & near & (RANK_OF[pm] < FRANK[p])] = FPID[p]
    return pm


@lru_cache(maxsize=1)
def region_map() -> np.ndarray:
    A = image()
    H, W = A.shape[:2]
    matte = A[..., 3] >= 128
    c = _classes(A)
    yy = np.arange(H)[:, None] * np.ones((1, W), bool)
    pm = np.full((H, W), FPID["torso"], np.int32)
    poly = {k: G._poly_mask(v, H, W) for k, v in POLY.items()}
    legs = G._dil(G._close(c["trouser"] & (yy > 1270), 5), 6) & (yy > 1270) | (yy > 2380)
    pm[legs] = FPID["legs"]
    pm[poly["pocket_arm"] & ~(c["trouser"] & ~G._dil(c["skin"], 8))] = FPID["pocket_arm"]
    pm[poly["head"]] = FPID["head"]
    pm[poly["forearm"]] = FPID["forearm"]
    box = G._dil(G._close(c["box"] & poly["box"], 4), 7) & poly["box"]
    pm[box] = FPID["box"]
    hand = G._dil(G._close(c["skin"] & poly["hand"], 3), 6) & poly["hand"]
    pm[hand] = FPID["hand"]
    pm[~matte] = 0
    return _front_ink(pm, A)


# ------------------------------------------------------------------------------------------ completion

@lru_cache(maxsize=1)
def completed() -> tuple[np.ndarray, np.ndarray]:
    """The drawing with the box, box hand and forearm taken away and the jacket continued behind them (its ribs
    run on vertically from below the box, its right edge is joined straight across with the drawing's contour
    width), and the neck continued up under the chin. Returns (RGBA, part map)."""
    A = image().copy()
    H, W = A.shape[:2]
    pm = region_map().copy()
    occl = G._dil(np.isin(pm, [FPID["box"], FPID["hand"], FPID["forearm"]]), 3)
    torso = pm == FPID["torso"]
    ys = np.nonzero(occl.any(1))[0]
    ya, yb = int(ys.min()), int(ys.max())
    ink_rgb = np.array([48, 20, 7], np.uint8)

    def edge(y):   # rightmost torso pixel left of x=1000 in that row
        r = np.nonzero(torso[y, :1000] & ~occl[y, :1000])[0]
        return float(r.max()) if len(r) else 880.0
    y_top = 805
    y_bot = yb + 4
    xe_top, xe_bot = edge(y_top), edge(y_bot)
    for y in range(ya, yb + 1):
        cols = np.nonzero(occl[y])[0]
        if not len(cols):
            continue
        u = np.clip((y - y_top) / max(1, y_bot - y_top), 0, 1)
        xe = xe_top + (xe_bot - xe_top) * u
        for x in cols:
            if x < xe - 5:
                ysrc = y_bot + 2
                A[y, x] = A[ysrc, x]
                pm[y, x] = FPID["torso"]
            elif x <= xe + 2:
                A[y, x, :3] = ink_rgb
                A[y, x, 3] = 255
                pm[y, x] = FPID["torso"]
            else:
                A[y, x] = 0
                pm[y, x] = 0
    # the neck runs on up under the chin (rows copied upward from just below the head's cut)
    head = pm == FPID["head"]
    r0 = 632
    row = (A[r0, :, 3] >= 128) & ~G._dil(np.isin(pm[r0:r0 + 1], [FPID["head"]]), 1)[0]
    cand = np.nonzero(row[480:820])[0] + 480
    xl, xr = (int(cand.min()), int(cand.max())) if len(cand) else (560, 740)
    for y in range(500, r0):
        sel = head[y].copy()
        sel[:xl] = False
        sel[xr + 1:] = False
        A[y, sel] = A[r0, sel]
        pm[y, sel] = FPID["torso"]
    A[head & (pm == FPID["head"])] = 0
    pm[pm == FPID["head"]] = 0
    for p in ("box", "hand", "forearm"):
        A[pm == FPID[p]] = 0
        pm[pm == FPID[p]] = 0
    # leftovers of the taken-away parts (stray outline bits) are cut off from the body: keep the body only
    lab_, n = ndi.label(A[..., 3] >= 128)
    if n > 1:
        sz = ndi.sum(np.ones_like(lab_), lab_, range(1, n + 1))
        keep = lab_ == (int(np.argmax(sz)) + 1)
        A[~keep] = 0
        pm[~keep] = 0
    return A, pm


# ------------------------------------------------------------------------------------------ fitting

def _fit(which: str) -> str:
    t = time.perf_counter()
    FIT.mkdir(parents=True, exist_ok=True)
    names = {v: k for k, v in FPID.items()}
    if which == "orig":
        f = F.fit_image(SRC, part_map=region_map(), part_names=names, part_rank=FRANK,
                        underlap={"torso": 14, "legs": 12, "forearm": 4, "box": 2, "head": 3})
    else:
        A, pm = completed()
        p = FIT / "figure_completed.png"
        Image.fromarray(A).save(p)
        f = F.fit_image(p, part_map=pm, part_names=names, part_rank=FRANK,
                        underlap={"torso": 14, "legs": 12, "pocket_arm": 3})
    f.meta["fit_seconds"] = round(time.perf_counter() - t, 1)
    F.save(f, FIT / f"raw_{which}.json")
    return which


def fit(force: bool = False):
    todo = [w for w in ("orig", "completed") if force or not (FIT / f"raw_{w}.json").exists()]
    if not todo:
        return
    completed()                       # writes nothing yet; children rebuild it (spawn: forked cv2/BLAS hung)
    from multiprocessing import get_context
    with get_context("spawn").Pool(len(todo)) as pool:
        for w in pool.imap_unordered(_fit, todo):
            print("fitted figure", w, flush=True)


def _upper_arm(f_ref: F.Fitted) -> F.Fitted:
    """The hidden upper arm of the box arm, drawn by code: a tapered corduroy sleeve from the shoulder to the
    elbow in the jacket's fitted colour, with rib lines and contour at the drawing's measured widths."""
    jacket = max((r for r in f_ref.fills if r.part == "torso"), key=lambda r: r.area).color
    ink = f_ref.meta.get("ink", "#301407")
    ws = sorted(np.mean(s.widths) for s in f_ref.strokes if s.part == "torso")
    rib_w = float(np.median(ws)) if ws else 3.0
    S, E = np.array(J["shoulder"]) + np.array([-25.0, 35.0]), np.array(J["elbow"]) + np.array([-12.0, -40.0])
    ax = (E - S) / np.linalg.norm(E - S)
    nrm = np.array([-ax[1], ax[0]])
    r0, r1 = 62.0, 48.0
    L = float(np.linalg.norm(E - S))
    # outline: two sides + round caps
    t = np.linspace(0, 1, 24)
    left = [S + ax * L * u + nrm * (r0 + (r1 - r0) * u) for u in t]
    right = [S + ax * L * u - nrm * (r0 + (r1 - r0) * u) for u in t[::-1]]
    a1 = np.linspace(-math.pi / 2, math.pi / 2, 14)
    cap_e = [E + (ax * math.cos(a) + nrm * math.sin(a)) * r1 for a in a1[::-1]]
    a0 = np.linspace(math.pi / 2, 3 * math.pi / 2, 14)
    cap_s = [S + (ax * math.cos(a) + nrm * math.sin(a)) * r0 for a in a0[::-1]]
    ring = np.array(left + cap_e[1:-1] + right + cap_s[1:-1])
    if F.ink.polygon_area(ring) < 0:
        ring = ring[::-1]
    out = F.Fitted(W_F, H_F, [F.Fill(jacket, [ring.round(2).tolist()], 0, "upper_arm", 1.0)])
    out.strokes.append(F.Stroke(ink, ring.round(2).tolist(), [6.0] * len(ring), True, "upper_arm"))
    rng = np.random.default_rng(7)
    for off in np.arange(-r0 + 10, r0 - 8, 13.0):
        u0, u1 = 0.04 + 0.03 * rng.random(), 0.96 - 0.03 * rng.random()
        pts = []
        for u in np.linspace(u0, u1, 9):
            rr = r0 + (r1 - r0) * u
            o = off * rr / r0
            if abs(o) > rr - 6:
                continue
            pts.append(S + ax * L * u + nrm * (o + 1.5 * math.sin(7 * u + off)))
        if len(pts) >= 3:
            out.strokes.append(F.Stroke(ink, np.array(pts).round(2).tolist(), [rib_w] * len(pts), False, "upper_arm"))
    return out


@lru_cache(maxsize=1)
def fitted() -> F.Fitted:
    a = F.load(FIT / "raw_orig.json")
    b = F.load(FIT / "raw_completed.json")
    pick = lambda f, keep: f.select(set(keep))  # noqa: E731
    fa = pick(a, [p for p in FPARTS if p not in FROM_COMPLETED])
    fb = pick(b, FROM_COMPLETED)
    ua = _upper_arm(fb)
    out = F.Fitted(W_F, H_F, fa.fills + fb.fills + ua.fills, fa.blacks + fb.blacks, fa.strokes + fb.strokes + ua.strokes,
                   fa.dots + fb.dots, a.palette, dict(a.meta))
    return out


# ------------------------------------------------------------------------------------------ sprites

_SP: dict = {}


def part_sprite(part: str) -> Sprite | None:
    if part in _SP:
        return _SP[part]
    from toon.stage import spritecache as SC
    d = G.FIT / "sprites"
    d.mkdir(parents=True, exist_ok=True)
    h = G._src_digest() + "_" + str(int((FIT / "raw_orig.json").stat().st_mtime) % 100000) + \
        str(int((FIT / "raw_completed.json").stat().st_mtime) % 100000) + "_" + \
        __import__("hashlib").sha1(Path(__file__).read_bytes()).hexdigest()[:8]
    base = d / f"garyfig_{part}_{h}"
    sp = None
    if Path(f"{base}.json").exists():
        try:
            sp = SC._load(base)
        except Exception:
            sp = None
    if sp is None:
        g = fitted().select({part})
        if not (g.fills or g.blacks or g.strokes or g.dots):
            _SP[part] = None
            return None
        x0, y0, x1, y1 = G._bbox_units(g, pad=8.0)          # in units of K; convert back to px
        box = (x0 / G.K * U0, y0 / G.K * U0, x1 / G.K * U0, y1 / G.K * U0)
        cv = Canvas(box, scale=PXS / U0, pad=0)
        with cv.group(f"scale({U0:.6f})"):
            F.draw(cv, g, True)
        pv = np.asarray(PIVOT[part]) * U0
        sp = cv.sprite(f"garyfig_{part}", pivot=(float(pv[0]), float(pv[1])))
        for old in d.glob(f"garyfig_{part}_*"):
            if not old.name.startswith(base.name):
                old.unlink(missing_ok=True)
        SC._save(base, sp, f"fig/{part}")
        sp = SC._load(base)
    _SP[part] = sp
    return sp


def prewarm():
    for p in FPARTS:
        part_sprite(p)


# ------------------------------------------------------------------------------------------ posing

def _rot(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def _ease(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


POSES = ("stand", "lift_box", "look_down")


def _pose(pose: str, t: float, k: float):
    """{part: (pivot_px_after, rotation_deg)} in source px (unflipped) for a pose."""
    if pose not in POSES:
        raise ValueError(f"pose must be one of {POSES}")
    br = math.sin(2 * math.pi * t / 3.6)
    ws = math.sin(2 * math.pi * t / 5.2)
    hip = np.array(J["hip"])
    r_ub = 0.5 * ws                                   # weight shift: the upper body leans a little
    d_ub = np.array([5.0 * ws, -2.5 * br])            # px; breath lifts the chest
    head_rot = 0.8 * math.sin(2 * math.pi * t / 4.3 + 0.7)
    head_d = np.zeros(2)
    a_up = 0.0                                        # upper arm rotation (deg, + clockwise)
    swing = 0.6 * math.sin(2 * math.pi * t / 2.1)     # the box swings a little on the hand
    if pose == "lift_box":
        e = _ease(k)
        a_up = -62.0 * e
        head_rot += 2.0 * e
        swing *= (1 - 0.7 * e)
    if pose == "look_down":
        e = _ease(k)
        head_rot += 7.0 * e
        head_d = np.array([6.0, 5.0]) * e
        r_ub += 0.8 * e
    def ub(p):
        return hip + _rot(r_ub) @ (np.asarray(p, float) - hip) + d_ub
    out = {"legs": (np.array(FEET), 0.0)}
    out["torso"] = (ub(J["hip"]), r_ub)
    out["pocket_arm"] = (ub(J["pocket_shoulder"]), r_ub + 0.25 * br)
    out["head"] = (ub(np.array(J["neck"]) + head_d), r_ub + head_rot)
    S = np.array(J["shoulder"])
    E = np.array(J["elbow"])
    E2 = S + _rot(a_up) @ (E - S)
    out["upper_arm"] = (ub(S), r_ub + a_up)
    for p in ("forearm", "box", "hand"):
        out[p] = (ub(E2), r_ub + swing)
    return out


def _to_world(pts_px, x, y, height, flip):
    s = height / 900.0
    v = (np.asarray(pts_px, float) - np.asarray(FEET)) * U0 * s
    if flip:
        v[..., 0] = -v[..., 0]
    return v + np.array([x, y])


def figure(pose: str = "stand", *, x: float = 0.0, y: float = 0.0, z: float = 0.0, height: float = 900.0,
           flip: bool = False, t: float = 0.0, k: float = 1.0, tag: str = "gary_fig") -> list[Placed]:
    """The posed figure; (x, y) = the soles, height = crown to soles (units). Poses: "stand" (idle: breath and a
    slow weight shift), "lift_box" (k 0..1: the box arm raises the box to chest / face height), "look_down"
    (k 0..1: the head tips ~7 deg toward the box side, the body leans in a little)."""
    P = _pose(pose, t, k)
    s = height / 900.0
    pl = []
    for p in FPARTS:
        sp = part_sprite(p)
        if sp is None or (p == "upper_arm" and abs(P[p][1] - P["torso"][1]) < 1.0):
            continue                                  # at rest the upper arm is fully hidden: leave it out
        piv, r = P[p]
        w = _to_world(piv, x, y, height, flip)
        pl.append(Placed(sp, float(w[0]), float(w[1]), z, rotation=(-r if flip else r), scale_x=(-s if flip else s),
                         scale_y=s, tag=f"{tag}:{p}"))
    return pl


def _carry(pose, part, q, t, k):
    P = _pose(pose, t, k)
    piv, r = P[part]
    return np.asarray(piv) + _rot(r) @ (np.asarray(q, float) - np.asarray(PIVOT[part]))


def figure_point(name: str, pose: str = "stand", *, x: float = 0.0, y: float = 0.0, height: float = 900.0,
                 flip: bool = False, t: float = 0.0, k: float = 1.0, **_) -> tuple[float, float]:
    """World point: "head" (face centre), "box" (centre of the box), "feet" (the soles point)."""
    if name == "feet":
        return float(x), float(y)
    if name == "head":
        q = _carry(pose, "head", HEAD_C, t, k)
    elif name == "box":
        q = _carry(pose, "box", BOX_C, t, k)
    else:
        raise ValueError(name)
    w = _to_world(q, x, y, height, flip)
    return float(w[0]), float(w[1])


def figure_bounds(pose="stand", **kw):
    """Rough world box of the posed figure (for framing)."""
    pts = [figure_point("head", pose, **kw), figure_point("box", pose, **kw), figure_point("feet", pose, **kw)]
    h = kw.get("height", 900.0)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs) - 0.25 * h, min(ys) - 0.3 * h, max(xs) + 0.25 * h, max(ys))


# ------------------------------------------------------------------------------------------ proof

def compose_rest(scale=1.0) -> np.ndarray:
    cv = Canvas((0, 0, W_F, H_F), scale=scale, pad=0)
    f = fitted()
    for p in FPARTS:
        F.draw(cv, f.select({p}), True)
    return cv.render()


def render_placed(pl, size=(900, 1300), center=(0.0, -450.0), zoom=1.0, bg=(31, 79, 184)) -> np.ndarray:
    """Quick CPU composite of Placed sprites (for sheets)."""
    Wd, Hd = size
    out = np.zeros((Hd, Wd, 3), np.float32) + np.asarray(bg, np.float32)
    for p in pl:
        sp = p.sprite
        k = zoom / sp.px_per_unit
        sx, sy = p.scale_x * k, p.scale_y * k
        th = math.radians(p.rotation)
        c, s_ = math.cos(th), math.sin(th)
        M = np.array([[c * sx, -s_ * sy], [s_ * sx, c * sy]])
        tx = (p.x - center[0]) * zoom + Wd / 2
        ty = (p.y - center[1]) * zoom + Hd / 2
        off = np.array([tx, ty]) - M @ np.asarray(sp.pivot)
        A2 = np.hstack([M, off[:, None]]).astype(np.float32)
        rgba = sp.rgba.astype(np.float32)
        warped = cv2.warpAffine(rgba, A2, (Wd, Hd), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
        a = warped[..., 3:4] / 255.0
        out = warped[..., :3] * a + out * (1 - a)
    return np.clip(out, 0, 255).astype(np.uint8)


def proof(outdir: Path) -> dict:
    from toon.films.pet_rock.gary_proof import _label, _on
    A = image()
    img = compose_rest(1.0)
    m = F.measure(A, img)
    Image.fromarray(F.diff_image(m)).save(outdir / "diff_figure.png")
    met = {"ink_precision": round(m["ink_precision"], 4), "ink_recall": round(m["ink_recall"], 4),
           "ssim": round(m["ssim"], 4), "ssim_figure": round(m["ssim_figure"], 4), "dE": round(m["dE"], 2),
           "records": fitted().counts()}
    print("figure", met, flush=True)
    # target vs code
    s = 0.5
    w, h = int(W_F * s), int(H_F * s)
    card = Image.new("RGB", (2 * w + 30, h + 70), (12, 22, 60))
    card.paste(Image.fromarray(_on(A)).resize((w, h), Image.LANCZOS), (10, 60))
    card.paste(Image.fromarray(_on(img)).resize((w, h), Image.LANCZOS), (w + 20, 60))
    _label(card, "figure: drawing", (14, 12), 30)
    _label(card, "code (rest pose)", (w + 24, 12), 30)
    card.save(outdir / "figure_target_vs_code.png")
    # poses
    poses = [("stand t=0", "stand", 0.0, 0.0, False), ("stand t=1.3", "stand", 1.3, 0.0, False),
             ("lift_box k=0.5", "lift_box", 0.0, 0.5, False), ("lift_box k=1", "lift_box", 0.0, 1.0, False),
             ("look_down k=1", "look_down", 0.0, 1.0, False), ("lift_box k=1, flip", "lift_box", 0.0, 1.0, True)]
    tiles = []
    for name, p, t, k, fl in poses:
        pl = figure(p, x=0.0, y=0.0, height=1100.0, t=t, k=k, flip=fl)
        im = Image.fromarray(render_placed(pl, size=(800, 1240), center=(0.0, -560.0)))
        _label(im, name, (12, 10), 30)
        bx, by = figure_point("box", p, x=0.0, y=0.0, height=1100.0, t=t, k=k, flip=fl)
        hx, hy = figure_point("head", p, x=0.0, y=0.0, height=1100.0, t=t, k=k, flip=fl)
        from PIL import ImageDraw
        d = ImageDraw.Draw(im)
        for (qx, qy) in ((bx, by), (hx, hy), (0.0, 0.0)):
            u, v = qx + 400, qy + 560 + 620
            d.ellipse((u - 6, v - 6, u + 6, v + 6), outline=(0, 255, 0), width=3)
        tiles.append(im)
    sheet = Image.new("RGB", (3 * 810 + 10, 2 * 1250 + 10), (230, 230, 230))
    for i, t_ in enumerate(tiles):
        sheet.paste(t_, (10 + (i % 3) * 810, 10 + (i // 3) * 1250))
    sheet.save(outdir / "figure_poses.png")
    return met
