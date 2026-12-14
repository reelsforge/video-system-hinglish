"""Gary (the Pet Rock lead) as code-drawn, mixable parts fitted from our own five drawings.

    from toon.films.pet_rock import gary as G
    pl = G.bust("tired", state={"eyes": "blink"}, moves={"brow_r": (0, -12, -4)}, x=0, y=0, t=t)
    G.bust_point("eye_l", x=0, y=0)          # world point of a named feature on the posed bust
    G.bust_bounds(x=0, y=0)                  # (x0, y0, x1, y1) of the drawn card (clamp the camera to it)
    G.blink_state(t, times=[1.0, 3.2])       # {"eyes": ...} for a blink at those times (24 fps)
    pl = G.figure("lift_box", x=0, y=800, height=900, t=t, k=0.6)   # the full figure, soles at (x, y)
    G.figure_point("box", ...)               # "head", "box", "feet"
    G.prewarm()                              # build every sprite once (before the renderer forks)

    PYTHONPATH=. uv run python -m toon.films.pet_rock.gary fit      (from toon/: fits -> films/pet-rock/fit/gary)

UNITS AND PIVOTS (the bust)
  * 1 world unit = 1 output px at camera zoom 1 on z = 0 (toon.core). At scale=1.0 the head, crown of
    the hair to the chin, is HEAD_UNITS = 900 units tall, so a close-up at zoom ~1 fills the 1080 x 1920
    frame. Source drawings are 1744 x 2336 px; PPU_SRC source px per unit (= 1.8). Sprites are drawn at
    SCALE = 2 px per unit (sharp up to camera zoom 2).
  * (x, y) of bust() is where the PIVOT goes: the centre of the face (bridge of the nose, between the eyes
    and the mouth; master px PIVOT_PX). rot (deg, clockwise) and scale act about it.
  * The card: from the hair's crown ~490 units above the pivot to the chest; the jacket, shirt and their rib
    strokes / outlines are continued EXT_PX source px (~560 units) below the drawing's cut, so the card's
    bottom is ~1240 units below the pivot. Its sides are cut at +-480 units (the shoulders run off the card).
    bust_bounds() gives the exact box; clamp the camera inside it.
  * moves: {group: (dx, dy, deg)} in units (before scale/rot), deg about the group's own pivot (GPIV).
    Groups: the parts in PARTS, plus "eyes" (both eyes), "brows" (both brows), "face" moves everything of
    the head (not the jacket/collar/neck).
  * state: {group: expr} swaps a part (or "eyes"/"brows" pair) for another expression's drawing of it.
  * stretch: a jaw stretch below brow height (1.0 = none, 1.03 = jaw dropped 3 %), anchored at the brows.

PARTS (draw order, back to front) and what was done to make them mix without seams
  backing    one skin fill under the whole face block: the union over all four expressions of every
             moving part's region, dilated, inside the head (never past the drawings' mattes). Whatever part
             is moved or swapped, skin shows under it, not a hole.
  hair       all hair but the sideburns and moustache; fills run 12 px under the parts drawn over it
  jacket, collar, neck   shared by all expressions (the master's drawing), continued below the cut
  face       forehead, cheeks, blush, face outline above the moustache
  sideburns  the hair strips along both sides of the face
  eye_l, eye_r   lids, whites, irises, lashes, crow's feet and bags (below each brow, x-split at the nose)
  brow_l, brow_r the solid brow shape plus a skin ring
  mouth      the whole lower face (lips / teeth / tongue / smile lines, chin and jaw outline)
  moustache  the moustache hair
  nose       the nose, its bridge lines and nostrils (over the moustache)
Parts of idea / grin / blink that are the same drawing as the master's (tested on ink and colour) use the
master's records exactly, so they are pixel-identical between expressions.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from toon.core import Placed, Sprite
from toon.draw import fit as F
from toon.draw.svg import Canvas

HERE = Path(__file__).resolve()
ROOT = HERE.parents[4]                       # video-system/
REFS = ROOT / "films" / "pet-rock" / "refs"
FIT = ROOT / "films" / "pet-rock" / "fit" / "gary"
OUTDIR = ROOT / "films" / "pet-rock" / "out" / "gary"
SRC = {"tired": "gary_tired.png", "idea": "gary_idea.png", "grin": "gary_grin.png", "blink": "gary_blink.png"}
EXPRESSIONS = ("tired", "idea", "grin", "blink")
MASTER = "tired"
W_SRC, H_SRC = 1744, 2336
EXT_PX = 1020                                # jacket / shirt continued this many source px below the cut
CUT_ROW = 2326                               # last fully opaque row used as the continuation source

CROWN_Y, CHIN_Y = 4.0, 1656.0                # master px: top of the hair, bottom of the chin outline
HEAD_UNITS = 900.0
PPU_SRC = (CHIN_Y - CROWN_Y) / HEAD_UNITS    # source px per unit (~1.836)
K = 1.0 / PPU_SRC                            # source px -> units
SCALE = 2.0                                  # sprite px per unit
PIVOT_PX = (852.0, 905.0)                    # centre of the face (master px)
COBALT = "#1f4fb8"

PARTS = ["backing", "hair", "jacket", "neck", "collar", "face", "sideburns", "eye_l", "eye_r", "brow_l", "brow_r",
         "mouth", "moustache", "nose"]
RANK = {p: i for i, p in enumerate(PARTS)}
PID = {p: i + 1 for i, p in enumerate(PARTS)}
RANK_OF_PID = np.array([-1] + [RANK[p] for p in PARTS])
ALWAYS_MASTER = ("jacket", "collar", "neck")     # the same clothes in every drawing; only the master is continued
MOVING = ("eye_l", "eye_r", "brow_l", "brow_r", "mouth", "moustache", "nose")
GROUP_ALIAS = {"eyes": ("eye_l", "eye_r"), "brows": ("brow_l", "brow_r")}
HEAD_PARTS = ("hair", "face", "sideburns", "eye_l", "eye_r", "brow_l", "brow_r", "mouth", "moustache", "nose",
              "backing")
# group pivots (master px): moves rotate a part about these
GPIV = {"backing": PIVOT_PX, "hair": (852, 600), "jacket": (852, 2100), "neck": (852, 1800), "collar": (852, 1900),
        "face": PIVOT_PX, "sideburns": (852, 1000), "eye_l": (665, 725), "eye_r": (1040, 725),
        "brow_l": (640, 570), "brow_r": (1060, 570), "mouth": (850, 1330), "moustache": (850, 1180),
        "nose": (860, 1000)}

# ------------------------------------------------------------------------------------------ colour classes
REF = {"skin": "#fa8c6a", "shade": "#c4462e", "blush": "#ec6a55", "brown": "#a04621", "yellow": "#fcb12f",
       "white": "#d7aec9", "iris": "#8a4d12", "teeth": "#f6dcbf", "tongue": "#ee6d78", "ink": "#2a1006"}
SKINISH = ("skin", "shade", "blush")

# ------------------------------------------------------------------------------------------ region polygons
# image px of each drawing (x right, y down; "_l" = screen left). Brows are found as the big solid ink
# blob in a search box; eyes are what lies below the brow in the eye box; the nose box cuts both eyes.
BROW_BOX = {"l": [(430, 400), (832, 400), (832, 720), (430, 720)], "r": [(868, 400), (1265, 400), (1265, 720), (868, 720)]}
EYE_BOX = {"l": [(440, 520), (792, 520), (792, 850), (440, 850)], "r": [(905, 520), (1272, 520), (1272, 850), (905, 850)]}
SIDEBURN = {"l": [(395, 700), (478, 700), (486, 1000), (480, 1450), (400, 1450), (385, 1000)],
            "r": [(1172, 700), (1262, 700), (1275, 1000), (1265, 1450), (1150, 1450)]}
_NOSE = [(786, 520), (905, 520), (905, 640), (912, 720), (962, 840), (1030, 890), (1070, 960), (1075, 1050), (1040, 1110),
         (960, 1140), (905, 1188), (835, 1188), (770, 1130), (700, 1110), (655, 1040), (660, 950), (720, 880),
         (775, 840), (782, 700)]
_NOSE_GRIN = [(786, 520), (905, 520), (905, 640), (912, 720), (962, 800), (1040, 860), (1075, 930), (1072, 1010), (1025, 1062),
              (950, 1082), (900, 1128), (820, 1128), (760, 1082), (690, 1062), (648, 1000), (652, 920), (720, 850),
              (775, 800), (782, 700)]
POLY = {
    "tired": {"nose": _NOSE, "moust": [(455, 990), (1240, 990), (1240, 1440), (455, 1440)],
              "moust_seeds": [(560, 1200), (1120, 1200), (850, 1215), (790, 1225), (910, 1225), (850, 1245)],
              "mouth": [(440, 1150), (1255, 1150), (1255, 1790), (440, 1790)],
              "chin_seed": (850, 1450)},
    "idea": {"nose": _NOSE, "moust": [(455, 960), (1240, 960), (1240, 1440), (455, 1440)],
             "moust_seeds": [(560, 1200), (1110, 1110), (850, 1215), (790, 1225), (910, 1225), (850, 1245)],
             "mouth": [(440, 1150), (985, 1150), (1005, 1060), (1255, 1060), (1255, 1790), (440, 1790)],
             "chin_seed": (850, 1450)},
    "grin": {"nose": _NOSE_GRIN, "moust": [(445, 905), (1250, 905), (1250, 1205), (445, 1205)],
             "moust_seeds": [(560, 1060), (1120, 1060), (850, 1140), (790, 1150), (910, 1150), (850, 1160)],
             "mouth": [(440, 1080), (1255, 1080), (1255, 1810), (440, 1810)],
             "chin_seed": (850, 1700)},
}
POLY["blink"] = POLY["tired"]
NECK_SEEDS = [(560, 1700), (1140, 1700), (820, 2250), (850, 2000)]


def _poly_mask(poly, H, W):
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).polygon([tuple(map(float, p)) for p in poly], fill=1)
    return np.asarray(im).astype(bool)


def _disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _dil(m, r):
    return cv2.dilate(m.astype(np.uint8), _disk(r)).astype(bool) if r > 0 else m.astype(bool)


def _ero(m, r):
    return cv2.erode(m.astype(np.uint8), _disk(r)).astype(bool)


def _close(m, r):
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, _disk(r)).astype(bool)


def _open(m, r):
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, _disk(r)).astype(bool)


def _seeded(mask, seeds, search=25):
    """The connected components of mask that contain (or lie within `search` px of) any seed."""
    lab, n = ndi.label(mask)
    keep = set()
    H, W = mask.shape
    for (x, y) in seeds:
        x0, x1, y0, y1 = max(0, x - search), min(W, x + search + 1), max(0, y - search), min(H, y + search + 1)
        win = lab[y0:y1, x0:x1]
        if (win > 0).any():
            yy, xx = np.nonzero(win)
            d = (yy + y0 - y) ** 2 + (xx + x0 - x) ** 2
            keep.add(int(win[yy[d.argmin()], xx[d.argmin()]]))
    return np.isin(lab, list(keep)) if keep else np.zeros_like(mask)


# ------------------------------------------------------------------------------------------ sources

@lru_cache(maxsize=8)
def target(expr: str) -> np.ndarray:
    return np.asarray(Image.open(REFS / SRC[expr]).convert("RGBA"))


def _gray_on_cobalt(A):
    a = A[..., 3:4].astype(np.float32) / 255
    c = A[..., :3].astype(np.float32) * a + np.array([31, 79, 184], np.float32) * (1 - a)
    return (c @ np.array([0.299, 0.587, 0.114], np.float32)).astype(np.float32)


@lru_cache(maxsize=8)
def registration(expr: str) -> np.ndarray:
    """2x3 affine mapping this drawing's px onto the master's px, measured (ECC) on the features that do not
    change with the expression: the hair outside the face, the collar and the jacket."""
    if expr == MASTER:
        return np.eye(2, 3)
    p = FIT / f"register_{expr}.json"
    if p.exists():
        return np.asarray(json.loads(p.read_text())["affine"], float)
    M = _gray_on_cobalt(target(MASTER))
    B = _gray_on_cobalt(target(expr))
    mask = np.ones(M.shape, np.uint8)
    mask[350:1800, 380:1320] = 0            # the face block changes; everything around it does not
    Wm = np.eye(2, 3, dtype=np.float32)
    _, Wm = cv2.findTransformECC(cv2.GaussianBlur(M, (0, 0), 1.5), cv2.GaussianBlur(B, (0, 0), 1.5), Wm,
                                 cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-7),
                                 mask, 5)
    # ECC's warp maps master px -> drawing px; we store drawing px -> master px
    A3 = np.vstack([Wm.astype(float), [0, 0, 1]])
    inv = np.linalg.inv(A3)[:2]
    FIT.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"affine": inv.round(6).tolist(), "note": "drawing px -> master px"}))
    return inv


def _classes(rgba):
    med = cv2.medianBlur(rgba[..., :3], 5).astype(np.float32)
    lab = F._lab(med)
    names = list(REF)
    refs = F._lab(np.array([F._rgb(REF[n]) for n in names])[None])[0]
    d = np.stack([np.linalg.norm(lab - r, axis=-1) for r in refs], -1)
    cls = d.argmin(-1)
    ok = d.min(-1) < 26
    return {n: (cls == i) & ok & (rgba[..., 3] >= 128) for i, n in enumerate(names)}


# ------------------------------------------------------------------------------------------ the master, continued

def _continue_down(A: np.ndarray, ext: int = EXT_PX, row: int = CUT_ROW) -> np.ndarray:
    """Continue the drawing below its cut: every column of the source row runs on down along a smooth,
    never-crossing slope field measured from the ink lines (ribs, lapel edges, shirt lines) in the last
    ~70 rows, so lines carry on at their own angle and the fills between them follow."""
    H, W = A.shape[:2]
    L = F._lab(A[..., :3].astype(float))[..., 0]
    ink = (L < 40) & (A[..., 3] >= 128)
    r0, r1 = row, row - 70
    # ink runs on the two rows, matched by nearest x -> slope dx/dy (positive: the line moves right going down)
    def runs(r):
        m = ink[r]
        e = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
        return [((a + b - 1) / 2.0, b - a) for a, b in zip(e[::2], e[1::2]) if 2 <= b - a <= 26]
    lo, hi = runs(r0), runs(r1)
    xs, ss = [], []
    for x, w in lo:
        best = None
        for x2, w2 in hi:
            if abs(x2 - x) < 30 and (best is None or abs(x2 - x) < abs(best - x)):
                best = x2
        if best is not None:
            xs.append(x)
            ss.append((x - best) / (r0 - r1))
    xs, ss = np.asarray(xs), np.clip(np.asarray(ss), -0.35, 0.35)
    xg = np.arange(W, dtype=float)
    s = np.interp(xg, xs, ss) if len(xs) else np.zeros(W)
    s = ndi.gaussian_filter1d(s, 40, mode="nearest")
    # never cross: the map x -> x + s(x) * ext must stay increasing
    X = xg + s * ext
    for i in range(1, W):
        X[i] = max(X[i], X[i - 1] + 0.35)
    s = (X - xg) / ext
    out = np.zeros((H + ext, W, 4), np.uint8)
    out[:row + 1] = A[:row + 1]
    src = A[row].astype(np.float32)
    # a near-horizontal ink run on the source row would smear: replace runs longer than 26 px by the fill next to them
    m = ink[row]
    e = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
    for a, b in zip(e[::2], e[1::2]):
        if b - a > 26:
            src[a:b] = src[max(0, a - 3)] if a >= 3 else src[min(W - 1, b + 2)]
    src[:, 3] = 255
    for d in range(1, H + ext - row):
        xd = xg + s * d                 # where each source column lands on this row
        y = row + d
        for c in range(4):
            out[y, :, c] = np.clip(np.interp(xg, xd, src[:, c]), 0, 255).astype(np.uint8)
    return out


@lru_cache(maxsize=1)
def master_ext() -> np.ndarray:
    p = FIT / "tired_ext.png"
    if p.exists():
        return np.asarray(Image.open(p).convert("RGBA"))
    out = _continue_down(target(MASTER))
    FIT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out).save(p)
    return out


def source_image(expr: str) -> np.ndarray:
    return master_ext() if expr == MASTER else target(expr)


# ------------------------------------------------------------------------------------------ part map

@lru_cache(maxsize=8)
def region_map(expr: str) -> np.ndarray:
    """int part map of the drawing (PID values, 0 = background) - a partition of its matte."""
    A = source_image(expr)
    H, W = A.shape[:2]
    matte = A[..., 3] >= 128
    c = _classes(A)
    P = POLY[expr]
    yy = np.arange(H)[:, None] * np.ones((1, W), bool)
    skin = c["skin"] | c["shade"] | c["blush"]
    pm = np.zeros((H, W), np.int32)

    def put(name, m):
        pm[m & matte] = PID[name]

    # clothes
    jacket = _dil(_close(c["brown"] & (yy > 1480), 6), 6) & (yy > 1480)
    put("jacket", jacket)
    collar = _dil(_close(c["yellow"], 6), 6)
    neck_comp = _seeded(skin & (yy > 1400), NECK_SEEDS)
    put("neck", _dil(neck_comp, 6) & (yy > 1420))
    put("collar", collar)
    # hair
    # face skin: the forehead / cheeks component and the chin component
    face_skin = _seeded(skin & (yy < 1840) & ~neck_comp, [(850, 450), P["chin_seed"], (520, 950), (1180, 950)])
    head = ndi.binary_fill_holes(_dil(face_skin, 10))
    ink = F.ink_pixels(A[..., :3].astype(float))
    # brows: the big solid ink blob in each search box
    brows = {}
    for s in ("l", "r"):
        box = _poly_mask(BROW_BOX[s], H, W)
        blob = _open(ink & box, 8)
        lab, n = ndi.label(blob)
        if n:
            sizes = ndi.sum(blob, lab, range(1, n + 1))
            blob = lab == (int(np.argmax(sizes)) + 1)
        inkb = ink & box & ~blob
        labb, nb = ndi.label(inkb)
        touch = np.unique(labb[_dil(blob, 2) & inkb])
        touch = touch[touch > 0]
        if len(touch):                                       # the hair ticks hanging off the brow body (small
            szb = ndi.sum(inkb, labb, touch)                  # pieces; a lid line touching the brow is long)
            touch = touch[szb < 700]
        attached = np.isin(labb, touch) & _dil(blob, 22)
        brows[s] = (_dil(blob, 6) | _dil(attached, 3)) & box
    # hair: brown outside the face (the iris and the moustache are brown too)
    hair = _dil(_close(c["brown"] & (yy < 1500), 4), 7) & ~_dil(skin | c["white"], 4) & (yy < 1520) & ~_ero(head, 14) & ~brows["l"] & ~brows["r"]
    put("hair", hair)
    put("face", face_skin)
    for s in ("l", "r"):
        put("sideburns", _poly_mask(SIDEBURN[s], H, W) & hair)
    # moustache: the brown component(s) at the seeds inside the moustache box
    mpoly = _poly_mask(P["moust"], H, W)
    mb = _close(c["brown"] & mpoly, 2)
    mo = _seeded(mb, P["moust_seeds"])
    lab_, n_ = ndi.label(_open(mb, 3))
    if n_:   # every other brown piece in the box whose centre lies inside the face (not the sideburns)
        cx = ndi.center_of_mass(lab_ > 0, lab_, range(1, n_ + 1))
        sz = ndi.sum(lab_ > 0, lab_, range(1, n_ + 1))
        inner = [i + 1 for i, (cy_, cx_) in enumerate(cx) if 520 < cx_ < 1175 and sz[i] > 400]
        mo |= _seeded(mb, [(int(x), int(y)) for i in inner for (y, x) in [cx[i - 1]]], search=8) | np.isin(lab_, inner)
    mo = _dil(_close(mo, 12), 7) & mpoly & ~_dil(c["teeth"] | c["tongue"], 2)
    mouth = _poly_mask(P["mouth"], H, W) & head & ~neck_comp & ~mo & ~collar & ~(hair & ~_ero(head, 14))
    put("mouth", mouth)
    put("moustache", mo)
    # eyes: below the brow in the eye box
    for s in ("l", "r"):
        below = np.maximum.accumulate(brows[s], axis=0)
        eye = _poly_mask(EYE_BOX[s], H, W) & _ero(head, 22) & ~hair & ~brows[s] & (below | (yy > 640))
        put(f"eye_{s}", eye)
    for s in ("l", "r"):
        put(f"brow_{s}", brows[s])
    put("nose", _poly_mask(P["nose"], H, W) & ~mo & ~hair & ~brows["l"] & ~brows["r"])
    # everything left over joins the nearest part
    left = matte & (pm == 0)
    if left.any():
        _, (iy, ix) = ndi.distance_transform_edt(pm == 0, return_indices=True)
        pm[left] = pm[iy[left], ix[left]]
    pm[~matte] = 0
    # an ink line between two parts belongs to the FRONT one (it is drawn over the back part's fill, which
    # stops at the line; the front part's fill runs under its own line)
    inkl = F.ink_pixels(A[..., :3].astype(float)) & matte
    pm0 = pm.copy()
    for p in PARTS:
        if p in ("backing",):
            continue
        near = _dil((pm0 == PID[p]) & ~inkl, 6)
        pm[inkl & near & (RANK_OF_PID[pm] < RANK[p])] = PID[p]
    return pm


def part_names():
    return {v: k for k, v in PID.items()}


def debug_map(expr: str, path):
    pm = region_map(expr)
    cols = np.array([(31, 79, 184), (0, 0, 0), (255, 140, 0), (90, 90, 90), (200, 160, 120), (255, 255, 0),
                     (255, 120, 160), (0, 160, 0), (255, 0, 0), (0, 0, 255), (160, 0, 160), (0, 200, 200),
                     (255, 255, 255), (120, 60, 0), (0, 255, 120)], np.uint8)
    A = source_image(expr)
    g = (A[..., :3].astype(float) @ [0.3, 0.59, 0.11])[..., None]
    out = (0.55 * cols[pm] + 0.45 * g).astype(np.uint8)
    Image.fromarray(out).save(path)


# ------------------------------------------------------------------------------------------ fitting

UNDERLAP = {"hair": 12, "jacket": 4, "neck": 10, "collar": 3, "face": 8, "sideburns": 3, "eye_l": 2, "eye_r": 2,
            "brow_l": 2, "brow_r": 2, "mouth": 3, "moustache": 2, "nose": 2}


def _raw_path(expr):
    return FIT / f"raw_{expr}.json"


def _fit_one(expr: str) -> str:
    """Fit one drawing with its part map (run in a worker process)."""
    t = time.perf_counter()
    pm = region_map(expr)
    src = FIT / "tired_ext.png" if expr == MASTER else REFS / SRC[expr]
    if expr == MASTER:
        master_ext()
    f = F.fit_image(src, part_map=pm, part_names=part_names(), part_rank=RANK, underlap=UNDERLAP, verbose=1)
    f.meta["fit_seconds"] = round(time.perf_counter() - t, 1)
    FIT.mkdir(parents=True, exist_ok=True)
    F.save(f, _raw_path(expr))
    return expr


def fit_all(force: bool = False, procs: int = 3):
    todo = [e for e in EXPRESSIONS if force or not _raw_path(e).exists()]
    for e in EXPRESSIONS:
        registration(e)
    master_ext()
    if todo:
        from multiprocessing import get_context
        with get_context("fork").Pool(min(procs, len(todo))) as pool:
            for e in pool.imap_unordered(_fit_one, todo):
                print("fitted", e, flush=True)


def _affine_records(f: F.Fitted, A: np.ndarray) -> F.Fitted:
    """Map every coordinate of a Fitted through a 2x3 affine (drawing px -> master px)."""
    if np.allclose(A, np.eye(2, 3)):
        return f
    M, b = A[:, :2], A[:, 2]

    def tp(P):
        P = np.asarray(P, float)
        return (P @ M.T + b).round(2).tolist()
    fills = [F.Fill(r.color, [tp(R) for R in r.rings], r.order, r.part, r.area) for r in f.fills]
    blacks = [F.Black(r.color, [tp(R) for R in r.rings], r.part, r.area) for r in f.blacks]
    strokes = [F.Stroke(r.color, tp(r.pts), r.widths, r.closed, r.part) for r in f.strokes]
    dots = []
    for d in f.dots:
        x, y = (np.array([d.x, d.y]) @ M.T + b)
        dots.append(F.Dot(float(x), float(y), d.r, d.color, d.part, tp(d.pts) if d.pts else None))
    return F.Fitted(f.width, f.height, fills, blacks, strokes, dots, f.palette, dict(f.meta))


@lru_cache(maxsize=8)
def shared_parts(expr: str) -> dict:
    """{part: (shared?, stats)}: is this expression's drawing of the part the master's drawing?"""
    if expr == MASTER:
        return {p: (True, {}) for p in PARTS}
    pa, pb = region_map(MASTER)[:H_SRC], region_map(expr)
    A, B = target(MASTER), target(expr)
    ia, ib = F.ink_pixels(A[..., :3].astype(float)), F.ink_pixels(B[..., :3].astype(float))
    da, db = _dil(ia, 2), _dil(ib, 2)
    ma5 = cv2.medianBlur(A[..., :3], 5).astype(int)
    mb5 = cv2.medianBlur(B[..., :3], 5).astype(int)
    out = {}
    for p in PARTS:
        ma, mb = pa == PID[p], pb == PID[p]
        if p in ALWAYS_MASTER:
            out[p] = (True, {"forced": True})
            continue
        if not ma.any() or not mb.any():
            out[p] = (False, {"iou": 0.0})
            continue
        iou = float((ma & mb).sum() / max((ma | mb).sum(), 1))
        u = ma | mb
        rec = float((ia & db & u).sum() / max((ia & u).sum(), 1))
        prec = float((ib & da & u).sum() / max((ib & u).sum(), 1))
        col = float((np.abs(ma5 - mb5).sum(-1)[u & ~da & ~db] > 60).mean())
        ok = iou > 0.95 and min(rec, prec) > 0.95 and col < 0.02
        out[p] = (ok, {"iou": round(iou, 3), "ink_recall": round(rec, 3), "ink_precision": round(prec, 3),
                       "colour_changed": round(col, 4)})
    return out


def _snap_colours(f: F.Fitted, master: F.Fitted, max_de: float = 10.0) -> None:
    """The master's exact colours where an expression uses the same paint (dE < 10), so mixed parts meet
    without a tone step."""
    pal = sorted({p["color"] for p in master.palette} | {master.meta.get("ink", "")} - {""})
    plab = F._lab(np.array([F._rgb(c) for c in pal])[None])[0]
    cache = {}

    def snap(c):
        if c not in cache:
            d = np.linalg.norm(plab - F._lab(F._rgb(c)[None, None])[0, 0], axis=1)
            cache[c] = pal[int(d.argmin())] if d.min() < max_de else c
        return cache[c]
    for r in f.fills + f.blacks + f.strokes + f.dots:
        r.color = snap(r.color)
    f.meta["ink"] = snap(f.meta.get("ink", master.meta.get("ink")))


@lru_cache(maxsize=1)
def _skin_colour() -> str:
    f = F.load(_raw_path(MASTER))
    return max((fl for fl in f.fills if fl.part == "face"), key=lambda r: r.area).color


@lru_cache(maxsize=1)
def backing_record() -> F.Fill:
    """One skin fill under the whole face block, the same for every expression."""
    p = FIT / "backing.json"
    if p.exists():
        d = json.loads(p.read_text())
        return F.Fill(d["color"], d["rings"], -1, "backing", d["area"])
    m = np.zeros((H_SRC, W_SRC), bool)
    inside = np.ones((H_SRC, W_SRC), bool)
    ids = [PID[q] for q in MOVING]
    for e in EXPRESSIONS:
        pm = region_map(e)[:H_SRC]
        m |= np.isin(pm, ids)
        inside &= target(e)[..., 3] >= 128
    m = ndi.binary_fill_holes(_dil(m, 8)) & _dil(inside, 2)
    rings = F._rings_from_mask(m, 0, 0, sigma=2.0, tol=1.0)
    rec = F.Fill(_skin_colour(), rings, -1, "backing", float(m.sum()))
    p.write_text(json.dumps({"color": rec.color, "rings": rec.rings, "area": rec.area}))
    return rec


IRIS_REF = "#7f4a12"


def _irises(expr: str, f: F.Fitted) -> F.Fitted:
    """The irises redrawn as code shapes (the fit's palette merges the small ochre iris into the hair brown):
    an iris disc, a darker rim and the pupil, each clipped to the eye opening (sclera), measured per eye from
    the drawing; the fit's records inside the iris are dropped (the lid lines that cross it are kept)."""
    A = target(expr)
    H, W = A.shape[:2]
    pm = region_map(expr)[:H]
    lab = F._lab(cv2.medianBlur(A[..., :3], 3).astype(float))
    d_iris = np.linalg.norm(lab - F._lab(F._rgb(IRIS_REF)[None, None])[0, 0], axis=-1)
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    ink = (lab[..., 0] < 26) & (chroma < 26)
    white = np.linalg.norm(lab - F._lab(F._rgb(REF["white"])[None, None])[0, 0], axis=-1) < 20
    new_fills, discs = [], []
    for s_ in ("l", "r"):
        eye = pm == PID[f"eye_{s_}"]
        if (white & eye).sum() < 800:
            continue                                        # a closed eye: no iris
        iris = (d_iris < 25) & eye & (chroma > 28)
        lab_, n = ndi.label(_close(iris, 2))
        if not n:
            continue
        iris = lab_ == (int(np.argmax(ndi.sum(iris, lab_, range(1, n + 1)))) + 1)
        ys, xs = np.nonzero(iris)
        r = (xs.max() - xs.min() + 1) / 2.0 + 1.0
        cx = (xs.max() + xs.min() + 1) / 2.0
        cy = ys.max() + 1 - r
        yy, xx = np.mgrid[0:H, 0:W]
        dd = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy)
        pup = ink & (dd < r * 0.75) & eye
        lp, npup = ndi.label(pup)
        if npup:
            pup = lp == (int(np.argmax(ndi.sum(pup, lp, range(1, npup + 1)))) + 1)
            py_, px_ = np.nonzero(pup)
            pr = (px_.max() - px_.min() + 1) / 2.0
            pcx = (px_.max() + px_.min() + 1) / 2.0
            pcy = py_.max() + 1 - pr
        else:
            pr, pcx, pcy = r * 0.45, cx, cy
        opening = ndi.binary_fill_holes(_close(white | iris | pup, 4)) & eye
        opening = _dil(opening, 3) & eye
        col = F._hex(np.median(A[..., :3][iris & (dd < r - 4)], axis=0))
        rim = F._hex(np.median(A[..., :3][iris & (dd < r - 4)], axis=0) * 0.62)
        ink_hex = f.meta.get("ink", "#301407")
        for m, c_, o in ((opening & (dd < r), rim, 0), (opening & (dd < r - 3.2), col, 1),
                         (opening & (np.hypot(xx + 0.5 - pcx, yy + 0.5 - pcy) < pr), ink_hex, 2)):
            rings = F._rings_from_mask(m, 0, 0, sigma=0.8, tol=0.3)
            if rings:
                new_fills.append(F.Fill(c_, rings, 10_000 + o, f"eye_{s_}", float(m.sum())))
        discs.append((f"eye_{s_}", cx, cy, r))
    if not discs:
        return f

    def inside(part, P, pad):
        for (pp, cx, cy, r) in discs:
            if pp == part:
                P = np.asarray(P, float).reshape(-1, 2)
                if (np.hypot(P[:, 0] - cx, P[:, 1] - cy) < r + pad).all():
                    return True
        return False
    fills = [r_ for r_ in f.fills if not (inside(r_.part, r_.rings[0], 2) and r_.color != REF["white"])
             or r_.area > 3.14 * 60 * 60]
    blacks = [r_ for r_ in f.blacks if not inside(r_.part, r_.rings[0], 3)]
    strokes = [r_ for r_ in f.strokes if not inside(r_.part, r_.pts, 2)]
    dots = [d for d in f.dots if not inside(d.part, [[d.x, d.y]], 1)]
    # the fit's sclera fill stays; the new iris shapes are drawn over it (high order), under the lid strokes
    return F.Fitted(f.width, f.height, fills + new_fills, blacks, strokes, dots, f.palette, dict(f.meta))


def _brows_traced(expr: str, f: F.Fitted) -> F.Fitted:
    """Each brow's solid shape (body and hair ticks in one outline) traced straight from the drawing's ink as
    one black shape: the generic fit splits the ticks off the body into loose dashes."""
    A = target(expr)
    H, W = A.shape[:2]
    pm = region_map(expr)[:H]
    L = F._lab(A[..., :3].astype(float))[..., 0]
    out_b, drop = [], np.zeros((H, W), bool)
    for s_ in ("l", "r"):
        reg = pm == PID[f"brow_{s_}"]
        m = (L < 42) & reg
        lab_, n = ndi.label(m)
        if not n:
            continue
        sz = ndi.sum(m, lab_, range(1, n + 1))
        m = np.isin(lab_, [i + 1 for i in range(n) if sz[i] > 2500])
        if not m.any():
            continue
        rings = F._rings_from_mask(m, 0, 0, sigma=0.7, tol=0.25)
        out_b.append(F.Black(f.meta.get("ink", "#301407"), rings, f"brow_{s_}", float(m.sum())))
        drop |= _dil(m, 3) & reg
    if not out_b:
        return f

    def gone(part, P):
        if not part.startswith("brow"):
            return False
        P = np.asarray(P, float).reshape(-1, 2)
        yx = np.clip(P[:, ::-1].round().astype(int), 0, [H - 1, W - 1])
        return drop[yx[:, 0], yx[:, 1]].mean() >= 0.7
    blacks = [b for b in f.blacks if not gone(b.part, b.rings[0])] + out_b
    strokes = [r_ for r_ in f.strokes if not gone(r_.part, r_.pts)]
    dots = [d for d in f.dots if not gone(d.part, [[d.x, d.y]])]
    return F.Fitted(f.width, f.height, f.fills, blacks, strokes, dots, f.palette, dict(f.meta))


@lru_cache(maxsize=8)
def fitted(expr: str) -> F.Fitted:
    """Final records of an expression in MASTER px: its own parts (registered), the master's records for the
    parts that are the same drawing, master colours, and the shared backing."""
    f = _affine_records(_brows_traced(expr, _irises(expr, F.load(_raw_path(expr)))), registration(expr))
    if expr != MASTER:
        m = fitted(MASTER)
        keep = {p for p, (s, _) in shared_parts(expr).items() if s and p != "backing"}

        def mix(own, master):
            return [r for r in own if r.part not in keep] + [r for r in master if r.part in keep]
        f = F.Fitted(f.width, f.height, mix(f.fills, m.fills), mix(f.blacks, m.blacks), mix(f.strokes, m.strokes),
                     mix(f.dots, m.dots), f.palette, dict(f.meta))
        f.meta["shared_with_master"] = sorted(keep)
        _snap_colours(f, F.load(_raw_path(MASTER)))
    f.fills = [r for r in f.fills if r.part != "backing"] + [backing_record()]
    return f


# ------------------------------------------------------------------------------------------ sprites

def _src_digest() -> str:
    h = hashlib.sha1(HERE.read_bytes())
    for p in sorted(FIT.glob("raw_*.json")) + [FIT / "backing.json"] + sorted(FIT.glob("register_*.json")):
        if p.exists():
            h.update(p.name.encode())
            h.update(str(p.stat().st_mtime_ns).encode())
    return h.hexdigest()[:12]


_SPRITES: dict = {}


def owner(expr: str, part: str) -> str:
    """Which drawing's records this expression uses for a part (the master's when they are the same)."""
    if part == "backing" or expr == MASTER:
        return MASTER
    return MASTER if shared_parts(expr)[part][0] else expr


def _bbox_units(g: F.Fitted, pad=6.0):
    pts = [np.asarray(r, float) for fl in g.fills for r in fl.rings] + \
          [np.asarray(r, float) for b in g.blacks for r in b.rings] + [np.asarray(s.pts, float) for s in g.strokes] + \
          [np.array([[d.x - d.r, d.y - d.r], [d.x + d.r, d.y + d.r]]) for d in g.dots]
    P = np.vstack(pts) * K
    w = max((max(s.widths) for s in g.strokes), default=0) * K
    return (P[:, 0].min() - pad - w, P[:, 1].min() - pad - w, P[:, 0].max() + pad + w, P[:, 1].max() + pad + w)


def _draw_records(cv: Canvas, g: F.Fitted):
    with cv.group(f"scale({K:.6f})"):
        F.draw(cv, g, True)


def part_sprite(expr: str, part: str) -> Sprite | None:
    """The sprite of one part of one expression (2 px per unit; pivot = GPIV[part]). Disk-cached in
    films/pet-rock/fit/gary/sprites (atomic writes; safe for forked render workers)."""
    own = owner(expr, part)
    key = (own, part)
    if key in _SPRITES:
        return _SPRITES[key]
    from toon.stage import spritecache as SC
    d = FIT / "sprites"
    d.mkdir(parents=True, exist_ok=True)
    base = d / f"gary_{own}_{part}_{_src_digest()}"
    sp = None
    if Path(f"{base}.json").exists():
        try:
            sp = SC._load(base)
        except Exception:
            sp = None
    if sp is None:
        g = fitted(own).select({part})
        if not (g.fills or g.blacks or g.strokes or g.dots):
            _SPRITES[key] = None
            return None
        cv = Canvas(_bbox_units(g), scale=SCALE, pad=0)
        _draw_records(cv, g)
        piv = np.asarray(GPIV[part], float) * K
        sp = cv.sprite(f"gary_{own}_{part}", pivot=(float(piv[0]), float(piv[1])))
        for old in d.glob(f"gary_{own}_{part}_*"):
            if not old.name.startswith(base.name):
                old.unlink(missing_ok=True)
        SC._save(base, sp, f"{own}/{part}")
        sp = SC._load(base)
    _SPRITES[key] = sp
    return sp


def prewarm():
    """Build (or load) every bust and figure sprite once, before the renderer forks its workers."""
    for e in EXPRESSIONS:
        for p in PARTS:
            part_sprite(e, p)
    from toon.films.pet_rock import gary_fig
    gary_fig.prewarm()


# ------------------------------------------------------------------------------------------ the bust in the world

def _rotm(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def _resolve(expr, state, moves, t):
    """{part: (expr, (dx, dy, deg), pivot_px)} for a posed bust, breath and hair sway included."""
    state, moves = dict(state or {}), dict(moves or {})
    out = {}
    br = math.sin(2 * math.pi * t / 3.4)
    sw = math.sin(2 * math.pi * t / 2.3) + 0.4 * math.sin(2 * math.pi * t / 0.93 + 1.1)
    for p in PARTS:
        e = state.get(p)
        if e is None:
            for a, ps in GROUP_ALIAS.items():
                if p in ps and a in state:
                    e = state[a]
        e = e or expr
        if e not in EXPRESSIONS:
            raise ValueError(f"unknown expression {e!r} for {p}")
        mv = np.zeros(3)
        for k in [p] + [a for a, ps in GROUP_ALIAS.items() if p in ps] + (["face"] if p in HEAD_PARTS and p != "face" else []):
            if k in moves:
                v = moves[k]
                mv += np.array([v[0], v[1], v[2] if len(v) > 2 else 0.0], float)
        piv = GPIV[p]
        if p in ("hair", "sideburns"):           # one rigid sway about the crown of the hair
            mv += np.array([1.1 * sw, -0.3 * abs(sw), 0.28 * sw])
            piv = GPIV["hair"]
        if p in ("jacket", "collar", "neck"):    # breath: the chest rises and falls
            mv += np.array([0.0, -1.8 * br, 0.0])
        if p == "face" and "face" in moves:      # "face" moves the whole head about the face centre
            piv = PIVOT_PX
        out[p] = (e, mv, piv)
    return out, br


def bust(expr: str = "tired", *, state: dict | None = None, moves: dict | None = None, x: float = 0.0, y: float = 0.0,
         z: float = 0.0, scale: float = 1.0, rot: float = 0.0, t: float = 0.0, stretch: float = 1.0,
         tag: str = "gary") -> list[Placed]:
    """The layered bust: (x, y) = the face centre (PIVOT), scale 1 = head 900 units tall, rot deg clockwise.
    state {group: expr} swaps parts, moves {group: (dx, dy, deg)} in units, t (s) drives breath and hair."""
    parts, br = _resolve(expr, state, moves, t)
    sc = scale * (1.0 + 0.0025 * br)
    O = np.array([x, y], float)
    R = _rotm(rot)
    P0 = np.asarray(PIVOT_PX, float)
    pl = []
    for p in PARTS:
        e, mv, piv = parts[p]
        sp = part_sprite(e, p)
        if sp is None:
            continue
        g = np.asarray(GPIV[p], float)
        c = np.asarray(piv, float)
        pos_px = c + _rotm(mv[2]) @ (g - c)          # the part's pivot after its own rotation about piv
        v = (pos_px - P0) * K + mv[:2]
        w = O + R @ (sc * v)
        sy = sc * (stretch if p == "mouth" else 1.0)
        pl.append(Placed(sp, float(w[0]), float(w[1]), z, rotation=rot + float(mv[2]), scale_x=sc, scale_y=sy,
                         tag=f"{tag}:{p}"))
    return pl


POINTS = {  # name: (part that carries it, {expr: master px}) ; "*" = every expression
    "eye_l": ("eye_l", {"*": (668, 692)}), "eye_r": ("eye_r", {"*": (1040, 690)}),
    "brow_l": ("brow_l", {"*": (640, 560), "idea": (630, 630)}),
    "brow_r": ("brow_r", {"*": (1060, 560), "idea": (1030, 500)}),
    "nose": ("nose", {"*": (860, 1110), "grin": (860, 1050)}),
    "mouth": ("mouth", {"*": (850, 1290), "idea": (880, 1270), "grin": (850, 1330)}),
    "chin": ("mouth", {"*": (850, 1652), "grin": (850, 1772)}),
    "crown": ("hair", {"*": (900, 8)}),
}


def bust_point(name: str, expr: str = "tired", *, state: dict | None = None, moves: dict | None = None,
               x: float = 0.0, y: float = 0.0, z: float = 0.0, scale: float = 1.0, rot: float = 0.0, t: float = 0.0,
               stretch: float = 1.0, tag: str = "gary") -> tuple[float, float]:
    """World (x, y) of a named feature on the bust posed with the same arguments as bust()."""
    part, table = POINTS[name]
    parts, br = _resolve(expr, state, moves, t)
    e, mv, piv = parts[part]
    q = np.asarray(table.get(e, table["*"]), float)
    c = np.asarray(piv, float)
    qq = c + _rotm(mv[2]) @ (q - c)
    v = (qq - np.asarray(PIVOT_PX, float)) * K + mv[:2]
    if part == "mouth" and stretch != 1.0:
        gy = (GPIV["mouth"][1] - PIVOT_PX[1]) * K + mv[1]
        v[1] = gy + (v[1] - gy) * stretch
    sc = scale * (1.0 + 0.0025 * br)
    w = np.array([x, y]) + _rotm(rot) @ (sc * v)
    return float(w[0]), float(w[1])


def bust_bounds(*, x: float = 0.0, y: float = 0.0, scale: float = 1.0, rot: float = 0.0, **_) -> tuple:
    """(x0, y0, x1, y1) world box inside the drawn card (axis-aligned, inside the rotated card): the
    camera must stay inside it horizontally and below the top; the sides and the bottom are cut edges."""
    P0 = np.asarray(PIVOT_PX, float)
    m = 6.0   # px kept off the cut edges
    corners = np.array([[m, 0.0], [W_SRC - m, 0.0], [W_SRC - m, H_SRC + EXT_PX - m], [m, H_SRC + EXT_PX - m]])
    R = _rotm(rot)
    w = np.array([x, y]) + ((corners - P0) * K * scale) @ R.T
    x0 = max(w[0, 0], w[3, 0])
    x1 = min(w[1, 0], w[2, 0])
    y0 = max(w[0, 1], w[1, 1])
    y1 = min(w[2, 1], w[3, 1])
    return (float(x0), float(y0), float(x1), float(y1))


def blink_state(t: float, times, fps: float = 24.0) -> dict:
    """State for blinks at `times` (s): 1 frame half-lid, 2 frames closed, 1 frame half-lid (the "tired"
    lid is the half-closed eye, the "blink" lid the closed one). Merge into your state dict."""
    for tb in times:
        f = int(math.floor((t - tb) * fps + 1e-6))
        if f in (1, 2):
            return {"eyes": "blink"}
        if f in (0, 3):
            return {"eyes": "tired"}
    return {}


# ------------------------------------------------------------------------------------------ the figure (gary_fig)

def figure(pose: str = "stand", *, x: float = 0.0, y: float = 0.0, z: float = 0.0, height: float = 900.0,
           flip: bool = False, t: float = 0.0, tag: str = "gary_fig", **kw) -> list[Placed]:
    from toon.films.pet_rock import gary_fig
    return gary_fig.figure(pose, x=x, y=y, z=z, height=height, flip=flip, t=t, tag=tag, **kw)


def figure_point(name: str, pose: str = "stand", **kw) -> tuple[float, float]:
    from toon.films.pet_rock import gary_fig
    return gary_fig.figure_point(name, pose, **kw)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "fit":
        fit_all(force="--force" in sys.argv)
        from toon.films.pet_rock import gary_fig
        gary_fig.fit(force="--force" in sys.argv)
