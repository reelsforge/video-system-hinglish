"""The captain's bust as code-drawn parts and expressions, fitted from our own four bust drawings.

    PYTHONPATH=. uv run python -m toon.films.gen_test.captain_fit        (from toon/; writes out/fit/)

    from toon.films.gen_test import captain_fit as C
    f = C.fitted("grin")                              # Fitted with every record labelled with a part
    sp = C.sprites("smug")      # {"head", "head_base", "eyes", "brows", "mouth_group", "hair", "shirt"}
    rgba = C.compose({"eyes": "blink"}, base="grin")  # mixed state, optional layer moves:
    rgba = C.compose({}, base="smug", moves={"brow_r": (0, -14, -4)})   # (dx, dy units, deg)

Units: the film's bust convention (1.6 source px per unit, 1090 x 1460 units, face-centre pivot at
unit (545, 562.5)); sprites are drawn at 2 px per unit.

Parts are cut with REGIONS: polygons in image px drawn over each bust (smug is the master; blink uses
the smug polygons; grin and shock have their own where the features moved) plus colour regions for
hair, shirt, beard/moustache cream and sweat. Every fill and black is cut at region borders, every
stroke and dot goes to the region under most of its points.

Sharing: a part of blink / grin / shock whose region and target pixels match the smug master is
replaced by the smug records (so it is pixel-identical between expressions); every other part is a
replacement part fitted from that expression's drawing. `compose` mixes parts across expressions.
"""
from __future__ import annotations

import json
import math
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

from toon.core import Sprite
from toon.draw import fit as F
from toon.draw.svg import Canvas

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ASSETS = ROOT / "films" / "gen-test" / "assets"
OUT = ROOT / "films" / "gen-test" / "out" / "fit"
SRC = {"smug": "bust_smug_gpt.png", "blink": "bust_blink.png", "grin": "bust_grin.png", "shock": "bust_shock.png"}
EXPRS = list(SRC)
PPU_SRC = 1.6          # source px per design unit (as film.py's BUST_PPU)
SCALE = 2.0            # sprite px per unit
K = 1.0 / PPU_SRC      # image px -> units
PIVOT_PX = (872.0, 900.0)
COBALT = "#1f4fb8"

# draw order (rank) of the parts; the layer each part belongs to
PARTS = ["hair", "neck", "ear_l", "ear_r", "earring", "backing", "skin", "nose", "sweat", "shirt",
         "eye_l", "eye_r", "brow_l", "brow_r", "beard", "moustache", "mouth",
         "glasses", "pipe"]  # the last two are props (used by built characters, not by the captain)
RANK = {p: i for i, p in enumerate(PARTS)}
PID = {p: i + 1 for i, p in enumerate(PARTS)}
LAYERS = {
    "hair": ["hair"],
    "head_base": ["neck", "ear_l", "ear_r", "earring", "skin", "backing", "nose", "sweat"],
    "shirt": ["shirt"],
    "eyes": ["eye_l", "eye_r", "glasses"],
    "brows": ["brow_l", "brow_r"],
    "mouth_group": ["beard", "moustache", "mouth"],   # mouth + moustache + beard
    "pipe": ["pipe"],
}
LAYER_OF = {p: L for L, ps in LAYERS.items() for p in ps}
LAYER_PIVOT_PX = {"hair": (872, 700), "head_base": PIVOT_PX, "shirt": (872, 2100), "eyes": (840, 620),
                  "brows": (800, 480), "mouth_group": (820, 1150),
                  "pipe": (872, 860)}

# ------------------------------------------------------------------------------------------ regions
# polygons in image px (x right, y down; "_l" = screen left)
_COMMON = {
    "ear_l": [(130, 680), (250, 665), (298, 720), (300, 860), (296, 1000), (250, 1070), (165, 1050), (120, 900)],
    "ear_r": [(1296, 630), (1385, 620), (1440, 680), (1450, 830), (1425, 960), (1298, 965)],
    "earring": [(1298, 935), (1400, 935), (1400, 1078), (1298, 1078)],
}
_SMUG = {
    "brow_l": [(375, 392), (800, 392), (805, 545), (770, 585), (700, 568), (560, 568), (375, 578)],
    "brow_r": [(835, 422), (1218, 422), (1218, 588), (1000, 590), (850, 595), (828, 550)],
    "eye_l": [(372, 578), (560, 568), (700, 568), (770, 585), (790, 650), (765, 720), (700, 785),
              (560, 805), (430, 790), (372, 700)],
    "eye_r": [(850, 595), (1000, 590), (1218, 588), (1228, 700), (1185, 785), (1050, 805), (930, 785),
              (870, 720), (845, 650)],
    "nose": [(770, 585), (850, 595), (845, 650), (870, 720), (930, 785), (1000, 860), (1060, 960),
             (1040, 1060), (960, 1110), (840, 1130), (720, 1110), (620, 1060), (600, 970), (640, 880),
             (700, 785), (765, 720), (790, 650)],
    "moustache": [(170, 975), (560, 925), (800, 1040), (1080, 925), (1450, 990), (1450, 1505), (1250, 1505),
                  (1150, 1330), (1060, 1240), (800, 1200), (560, 1240), (400, 1330), (330, 1505), (170, 1505)],
    "mouth": [(560, 1160), (700, 1150), (800, 1135), (1000, 1150), (1060, 1200), (1060, 1290), (980, 1370),
              (800, 1385), (620, 1370), (545, 1290), (545, 1200)],
    "neck": [(290, 1440), (600, 1750), (800, 1960), (1000, 1800), (1290, 1420), (1360, 2336), (240, 2336)],
}
_GRIN = dict(_SMUG)
_GRIN.update({
    "moustache": [(150, 895), (560, 875), (800, 995), (1080, 875), (1450, 915), (1450, 1460), (1260, 1460),
                  (1215, 1200), (1050, 1150), (800, 1140), (560, 1150), (380, 1200), (330, 1460), (150, 1460)],
    "mouth": [(380, 1145), (560, 1125), (800, 1135), (1050, 1125), (1225, 1145), (1195, 1350), (1100, 1530),
              (950, 1632), (800, 1648), (640, 1628), (500, 1530), (405, 1350)],
})


def _circle(cx, cy, r, n=40, xmin=-1e9, xmax=1e9):
    return [(min(xmax, max(xmin, cx + r * math.cos(t))), cy + r * math.sin(t))
            for t in np.linspace(0, 2 * math.pi, n, endpoint=False)]


_SHOCK = {
    "brow_l": [(440, 180), (790, 180), (795, 405), (700, 428), (616, 412), (520, 432), (450, 480), (395, 520),
               (395, 300)],
    "brow_r": [(822, 185), (1185, 185), (1185, 520), (1115, 478), (1000, 418), (900, 418), (826, 440)],
    "eye_l": _circle(616, 577, 200, xmax=795),
    "eye_r": _circle(988, 571, 200, xmin=826),
    "nose": [(795, 405), (826, 405), (860, 700), (950, 780), (1040, 880), (1072, 980), (1040, 1080), (960, 1125),
             (840, 1140), (720, 1125), (620, 1080), (588, 980), (630, 870), (720, 780), (780, 700)],
    "moustache": [(320, 975), (560, 945), (800, 1050), (1060, 945), (1310, 995), (1310, 1760), (1085, 1760),
                  (1085, 1150), (800, 1110), (540, 1150), (540, 1760), (320, 1760)],
    "mouth": [(545, 1118), (800, 1105), (1065, 1118), (1105, 1300), (1095, 1600), (1060, 1725), (800, 1738),
              (565, 1725), (520, 1600), (510, 1300)],
    "neck": [(290, 1500), (1310, 1500), (1360, 2336), (240, 2336)],
}
POLYS = {"smug": {**_COMMON, **_SMUG}, "blink": {**_COMMON, **_SMUG}, "grin": {**_COMMON, **_GRIN},
         "shock": {**_COMMON, **_SHOCK}}

REF = {"skin": "#fa8169", "shade": "#bd4231", "hair": "#fcd86f", "cream": "#fce2a0", "teeth": "#fce2bb",
       "lilac": "#d69ec6", "blue": "#2f3ca4", "sweat": "#cbe4f7", "ink": "#32180e", "gold": "#faa304",
       "tongue": "#f17187", "red": "#f46059", "white": "#eabfe4"}


def _poly_mask(poly, H, W):
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).polygon([tuple(map(float, p)) for p in poly], fill=1)
    return np.asarray(im).astype(bool)


def _classes(rgba):
    med = cv2.medianBlur(rgba[..., :3], 5).astype(np.float32)
    lab = F._lab(med)
    names = list(REF)
    refs = F._lab(np.array([F._rgb(REF[n]) for n in names])[None])[0]
    d = np.stack([np.linalg.norm(lab - r, axis=-1) for r in refs], -1)
    cls = d.argmin(-1)
    ok = d.min(-1) < 22
    out = {n: (cls == i) & ok & (rgba[..., 3] >= 128) for i, n in enumerate(names)}
    return out


def _disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _dil(m, r):
    return cv2.dilate(m.astype(np.uint8), _disk(r)).astype(bool)


def _close(m, r):
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, _disk(r)).astype(bool)


@lru_cache(maxsize=8)
def target(expr: str) -> np.ndarray:
    return np.asarray(Image.open(ASSETS / SRC[expr]).convert("RGBA"))


@lru_cache(maxsize=8)
def region_masks(expr: str) -> dict:
    """{part: bool mask} after priorities (a partition of the matte)."""
    A = target(expr)
    H, W = A.shape[:2]
    matte = A[..., 3] >= 128
    c = _classes(A)
    P = POLYS[expr]
    yy = np.arange(H)[:, None] * np.ones((1, W))
    pm = np.full((H, W), PID["skin"], np.int32)

    def put(name, m):
        pm[m & matte] = PID[name]

    put("neck", _poly_mask(P["neck"], H, W))
    shirt = _close((c["lilac"] | c["blue"]) & (yy > 1350), 8)
    put("shirt", _dil(shirt, 7) & (yy > 1300))
    skinish = _dil(c["skin"] | c["shade"], 5)
    hair = _dil(_close(c["hair"], 4), 7) & ~skinish
    put("hair", hair)
    put("ear_l", _poly_mask(P["ear_l"], H, W))
    put("ear_r", _poly_mask(P["ear_r"], H, W))
    cream_c = _close(c["cream"] | (c["teeth"] & (yy > 900)), 4)
    cream = _dil(cream_c, 7) & (yy > 860)
    put("beard", cream)
    moust = cream & _poly_mask(P["moustache"], H, W)
    put("moustache", moust)
    # the mouth keeps its lips, teeth and interior but never the moustache hair that hangs over it,
    # so a jaw drop moves the mouth and beard out from under a moustache that stays put
    put("mouth", _poly_mask(P["mouth"], H, W) & ~moust)
    nose = _poly_mask(P["nose"], H, W) & ~cv2.erode(cream_c.astype(np.uint8), _disk(5)).astype(bool)
    put("nose", nose & ~hair)
    put("eye_l", _poly_mask(P["eye_l"], H, W) & ~hair)
    put("eye_r", _poly_mask(P["eye_r"], H, W) & ~hair)
    put("brow_l", _poly_mask(P["brow_l"], H, W) & ~hair)
    put("brow_r", _poly_mask(P["brow_r"], H, W) & ~hair)
    put("earring", _poly_mask(P["earring"], H, W))
    put("sweat", _dil(c["sweat"] & ~_dil(c["skin"] | c["lilac"] | c["white"], 3), 9))
    pm[~matte] = 0
    return pm


def part_names():
    return {v: k for k, v in PID.items()}


# ------------------------------------------------------------------------------------------ fitting

def _raw_path(expr):
    return OUT / f"captain_{expr}.raw.json"


def fit_raw(expr: str, force: bool = False) -> F.Fitted:
    p = _raw_path(expr)
    if p.exists() and not force:
        return F.load(p)
    t = time.perf_counter()
    pm = region_masks(expr)
    f = F.fit_image(ASSETS / SRC[expr], part_map=pm, part_names=part_names(), part_rank=RANK,
                    underlap={"hair": 10})
    f.meta["fit_seconds"] = round(time.perf_counter() - t, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    F.save(f, p)
    return f


def _backing(expr: str, f: F.Fitted) -> list:
    """A skin fill under the moving face layers (eyes, brows, mouth group, nose), so a layer moved by a
    few units shows skin, not a hole."""
    pm = region_masks(expr)
    m = np.isin(pm, [PID[p] for p in ("eye_l", "eye_r", "brow_l", "brow_r", "nose", "mouth", "moustache", "beard")])
    lab_, n = ndi.label(m)
    if n > 1:  # the face block only (stray cream-classified hair tips are not face)
        m = lab_ == (np.argmax(ndi.sum(m, lab_, range(1, n + 1))) + 1)
    m = ndi.binary_fill_holes(m)
    # reach 3 px past the region borders so a replacement part from another expression never shows a
    # hairline gap at its border; never over the hair, never outside the figure
    m = _dil(m, 3) & (target(expr)[..., 3] >= 128) & (pm != PID["hair"])
    skin = max((fl for fl in f.fills if fl.part == "skin"), key=lambda r: r.area).color
    rings = F._rings_from_mask(m, 0, 0, sigma=2.0, tol=1.0)
    return [F.Fill(skin, rings, -1, "backing", float(m.sum()))]


def shared_parts(expr: str) -> dict:
    """{part: (shared?, stats)} comparing this expression's drawing with the smug master in that part."""
    if expr == "smug":
        return {p: (True, {}) for p in PARTS}
    pa, pb = region_masks("smug"), region_masks(expr)
    A, B = target("smug"), target(expr)
    ia, ib = F.ink_pixels(A[..., :3].astype(float)), F.ink_pixels(B[..., :3].astype(float))
    da, db = _dil(ia, 2), _dil(ib, 2)
    # lines of any colour (the blue check included) are compared as lines, not as colour
    la = F._lab(A[..., :3].astype(float))[..., 0] < 50
    lb = F._lab(B[..., :3].astype(float))[..., 0] < 50
    near_line = _dil(la | lb, 3)
    ma5 = cv2.medianBlur(A[..., :3], 5).astype(int)
    mb5 = cv2.medianBlur(B[..., :3], 5).astype(int)
    out = {}
    for p in PARTS:
        ma, mb = pa == PID[p], pb == PID[p]
        if not ma.any() or not mb.any():
            out[p] = (False, {"iou": 0.0})
            continue
        iou = float((ma & mb).sum() / max((ma | mb).sum(), 1))
        u = ma | mb
        # the same drawing = the same ink (within 2 px: the busts are registered to ~1.5 px) and the
        # same flat colours (after a 5x5 median, so paper grain does not count)
        rec = float((ia & db & u).sum() / max((ia & u).sum(), 1))
        prec = float((ib & da & u).sum() / max((ib & u).sum(), 1))
        col = float((np.abs(ma5 - mb5).sum(-1)[u & ~da & ~db & ~near_line] > 60).mean())
        ok = iou > 0.95 and min(rec, prec) > 0.95 and col < 0.02
        out[p] = (ok, {"iou": round(iou, 3), "ink_recall": round(rec, 3), "ink_precision": round(prec, 3),
                       "colour_changed": round(col, 4)})
    return out


@lru_cache(maxsize=8)
def fitted(expr: str) -> F.Fitted:
    """The final per-expression data: own replacement parts + smug records for the shared parts."""
    f = fit_raw(expr)
    sh = shared_parts(expr)
    if expr != "smug":
        m = fitted("smug")
        keep = {p for p, (s, _) in sh.items() if s and p != "backing"}

        def mix(own, master):
            return [r for r in own if r.part not in keep] + [r for r in master if r.part in keep]
        f = F.Fitted(f.width, f.height, mix(f.fills, m.fills), mix(f.blacks, m.blacks), mix(f.strokes, m.strokes),
                     mix(f.dots, m.dots), f.palette, dict(f.meta))
        f.meta["shared_with_smug"] = sorted(keep)
    if expr != "smug":
        _snap_colours(f, fitted("smug"))
    if expr != "smug" and "skin" in f.meta.get("shared_with_smug", []):
        back = [r for r in fitted("smug").fills if r.part == "backing"]  # same skin -> same backing
    else:
        back = _backing(expr, f)
    f.fills = [r for r in f.fills if r.part != "backing"] + back
    return f


def _snap_colours(f: F.Fitted, master: F.Fitted, max_de: float = 10.0) -> None:
    """Give an expression the master's exact colours where they are the same paint (dE < 10), so
    parts mixed across expressions meet without a visible tone step."""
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


# ------------------------------------------------------------------------------------------ drawing

def _records(f: F.Fitted, part: str) -> F.Fitted:
    return f.select({part})


def draw_parts(cv: Canvas, items, profile=True):
    """items: list of (Fitted for one part, (dx, dy, deg), pivot_units). Draws in part rank order;
    within a part: fills, colour dots, blacks, strokes, ink dots."""
    for g, (dx, dy, deg), piv in items:
        tf = []
        if dx or dy:
            tf.append(f"translate({dx:.3f},{dy:.3f})")
        if deg:
            tf.append(f"rotate({deg:.3f},{piv[0]:.3f},{piv[1]:.3f})")
        tf.append(f"scale({K:.6f})")
        with cv.group(" ".join(tf)):
            F.draw(cv, g, profile)


def _parts_items(state: dict, base: str, moves: dict | None, only=None, source=None, order=None):
    """source: expr -> Fitted (default: the captain's fitted()); lets another character's data
    (toon.draw.learned.build_head) use the same compose / mixes / moves."""
    src = source or fitted
    moves = moves or {}
    items = []
    for p in (order or PARTS):
        if only is not None and p not in only:
            continue
        L = LAYER_OF[p]
        expr = state.get(p, state.get(L, base))
        g = _records(src(expr), p)
        if not (g.fills or g.blacks or g.strokes or g.dots):
            continue
        mv = moves.get(p, moves.get(L, (0.0, 0.0, 0.0)))
        mv = (mv[0], mv[1], mv[2] if len(mv) > 2 else 0.0)
        piv = np.mean(np.vstack([np.asarray(r, float) for fl in g.fills for r in fl.rings]
                                + [np.asarray(b.rings[0], float) for b in g.blacks]
                                + [np.asarray(s.pts, float) for s in g.strokes] or [np.zeros((1, 2))]), axis=0) * K
        items.append((g, mv, piv))
    return items


def compose(state: dict | None = None, base: str = "smug", moves: dict | None = None, scale: float = SCALE,
            only=None, background: str | None = None, source=None, order=None) -> np.ndarray:
    """A full head for a mixed state. state maps part or layer names to expressions, e.g.
    {"eyes": "blink"} or {"eye_l": "shock", "brow_l": "shock"}; moves maps part or layer names to
    (dx, dy[, deg]) in units. Returns RGBA at `scale` px per unit (the whole 1090 x 1460 unit card)."""
    f0 = (source or fitted)(base)
    cv = Canvas((0, 0, f0.width * K, f0.height * K), scale=scale, pad=0, background=background)
    draw_parts(cv, _parts_items(state or {}, base, moves, only, source, order))
    return cv.render()


def _bbox_units(g: F.Fitted, pad=6.0):
    pts = [np.asarray(r, float) for fl in g.fills for r in fl.rings] + \
          [np.asarray(r, float) for b in g.blacks for r in b.rings] + [np.asarray(s.pts, float) for s in g.strokes] + \
          [np.array([[d.x - d.r, d.y - d.r], [d.x + d.r, d.y + d.r]]) for d in g.dots]
    P = np.vstack(pts) * K
    w = max((max(s.widths) for s in g.strokes), default=0) * K
    return (P[:, 0].min() - pad - w, P[:, 1].min() - pad - w, P[:, 0].max() + pad + w, P[:, 1].max() + pad + w)


def sprites(expr: str, state: dict | None = None, source=None, name: str = "captain", order=None) -> dict:
    """Sprites at 2 px per unit: "head" (everything), and the separable layers "hair", "head_base",
    "shirt", "eyes", "brows", "mouth_group" (mouth + moustache + beard). Pivots in sprite px; layer sprites
    share the head's unit frame, so placing every layer at its pivot's world position (pivot units
    are in sprite.name's meta) rebuilds the head."""
    out = {}
    st = state or {}
    groups = {"head": PARTS, **LAYERS}
    for lname, parts in groups.items():
        items = _parts_items(st, expr, None, only=parts, source=source, order=order)
        if not items:
            continue
        g_all = F.Fitted(0, 0, [r for g, _, _ in items for r in g.fills], [r for g, _, _ in items for r in g.blacks],
                         [r for g, _, _ in items for r in g.strokes], [r for g, _, _ in items for r in g.dots])
        box = _bbox_units(g_all)
        cv = Canvas(box, scale=SCALE, pad=0)
        draw_parts(cv, items)
        piv = LAYER_PIVOT_PX.get(lname, PIVOT_PX)
        out[lname] = cv.sprite(f"{name}_{expr}_{lname}", pivot=(piv[0] * K, piv[1] * K))
    return out


# ------------------------------------------------------------------------------------------ sheets

def _font(size):
    for p in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _on(rgba, bg=COBALT):
    a = rgba[..., 3:4] / 255.0
    return (rgba[..., :3] * a + F._rgb(bg) * (1 - a)).astype(np.uint8)


def _label(img: Image.Image, text, xy=(16, 12), size=34, fill=(255, 255, 255)):
    d = ImageDraw.Draw(img)
    f = _font(size)
    x, y = xy
    d.text((x + 2, y + 2), text, font=f, fill=(0, 0, 0))
    d.text((x, y), text, font=f, fill=fill)


def build_all(out: Path = OUT):
    out.mkdir(parents=True, exist_ok=True)
    timing = {}
    rows = []
    t0 = time.perf_counter()
    for e in EXPRS:
        fit_raw(e)
    timing["fit_all"] = round(time.perf_counter() - t0, 1)
    # ---- Job 1 deliverables on the smug master (plain fit, no parts)
    t = time.perf_counter()
    plain = F.fit_image(ASSETS / SRC["smug"], verbose=False)
    timing["fit_smug_plain"] = round(time.perf_counter() - t, 1)
    F.save(plain, out / "smug_plain.fit.json")
    t = time.perf_counter()
    red = F.render(plain, 1.0)
    timing["render_smug_1x"] = round(time.perf_counter() - t, 1)
    A = target("smug")
    m = F.measure(A, red)
    sbs = np.concatenate([_on(A), _on(red)], 1)
    im = Image.fromarray(sbs)
    _label(im, "target", size=48)
    _label(im, "code redraw", (A.shape[1] + 16, 12), size=48)
    im.save(out / "smug_target_vs_code.png")
    Image.fromarray(F.diff_image(m)).save(out / "smug_diff.png")
    boxes = {"eyes": (380, 380, 1230, 830), "nose": (590, 780, 1080, 1140), "mouth": (480, 1060, 1120, 1420),
             "beard edge": (200, 1250, 700, 1750), "hair": (1100, 120, 1720, 620), "shirt": (380, 1880, 1180, 2330)}
    tiles = []
    for name, (x0, y0, x1, y1) in boxes.items():
        z = 560 / (y1 - y0) if (y1 - y0) > (x1 - x0) * 0.9 else 900 / (x1 - x0)
        z = min(z, 2.0)
        sz = (int((x1 - x0) * z), int((y1 - y0) * z))
        a = Image.fromarray(_on(A[y0:y1, x0:x1])).resize(sz, Image.LANCZOS)
        b = Image.fromarray(_on(red[y0:y1, x0:x1])).resize(sz, Image.LANCZOS)
        col = Image.new("RGB", (sz[0], sz[1] * 2 + 6), (255, 255, 255))
        col.paste(a, (0, 0))
        col.paste(b, (0, sz[1] + 6))
        _label(col, name + " - target", size=26)
        _label(col, "code", (16, sz[1] + 18), size=26)
        tiles.append(col)
    Hh = max(t.size[1] for t in tiles)
    # two rows of three
    r1, r2 = tiles[:3], tiles[3:]
    Wd = max(sum(t.size[0] for t in r1), sum(t.size[0] for t in r2)) + 40
    sheet = Image.new("RGB", (Wd, 2 * Hh + 30), (240, 240, 240))
    for r, row in enumerate((r1, r2)):
        x = 10
        for t_ in row:
            sheet.paste(t_, (x, r * (Hh + 10) + 10))
            x += t_.size[0] + 10
    sheet.save(out / "closeups.png")
    metrics = {"smug_plain": {k: v for k, v in m.items() if not isinstance(v, np.ndarray)} | plain.counts()}
    # half size (sprite 2x -> screen 1x)
    half = lambda x: cv2.resize(x, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)  # noqa: E731
    mh = F.measure(half(A), half(red))
    metrics["smug_plain"]["ssim_half"] = mh["ssim"]
    metrics["smug_plain"]["ssim_figure_half"] = mh["ssim_figure"]
    # ---- per expression: parts-based head redraw vs target
    heads = {}
    for e in EXPRS:
        t = time.perf_counter()
        f = fitted(e)
        img = compose({}, base=e, scale=PPU_SRC)  # back at source resolution
        timing[f"compose_{e}"] = round(time.perf_counter() - t, 1)
        heads[e] = img
        me = F.measure(target(e), img)
        mhalf = F.measure(half(target(e)), half(img))
        raw = F.load(_raw_path(e))
        c = raw.counts()
        metrics[e] = {"ssim": me["ssim"], "ssim_figure": me["ssim_figure"], "ssim_half": mhalf["ssim"],
                      "ssim_figure_half": mhalf["ssim_figure"], "mae_rgb": me["mae_rgb"], "dE": me["dE"],
                      "ink_precision": me["ink_precision"], "ink_recall": me["ink_recall"], **c,
                      "fit_seconds": raw.meta.get("fit_seconds"), "shared_with_smug": f.meta.get("shared_with_smug", []),
                      "final_records": f.counts()}
        F.save(f, out / f"captain_{e}.json")
    # ---- four expressions on the cobalt card
    W2 = heads["smug"].shape[1] // 2
    H2 = heads["smug"].shape[0] // 2
    card = Image.new("RGB", (W2 * 4 + 50, H2 + 70), COBALT)
    for i, e in enumerate(EXPRS):
        im = Image.fromarray(heads[e]).resize((W2, H2), Image.LANCZOS)
        card.paste(im, (10 + i * (W2 + 10), 60), im)
        _label(card, e, (20 + i * (W2 + 10), 10), size=40)
    card.save(out / "four_expressions_code.png")
    # ---- parts sheet (smug, plus the replacement parts of the other expressions)
    tiles = []
    for e in EXPRS:
        sh = shared_parts(e)
        for p in PARTS:
            if e != "smug" and sh[p][0]:
                continue
            g = _records(fitted(e), p)
            if not (g.fills or g.blacks or g.strokes or g.dots):
                continue
            box = _bbox_units(g, pad=8)
            cv = Canvas(box, scale=1.0, pad=0, background="#e9e4da")
            draw_parts(cv, [(g, (0, 0, 0), (0, 0))])
            r = cv.render()
            im = Image.fromarray(r[..., :3])
            im.thumbnail((300, 300))
            tile = Image.new("RGB", (310, 350), (250, 250, 250))
            tile.paste(im, ((310 - im.size[0]) // 2, 44 + (300 - im.size[1]) // 2))
            c = g.counts()
            ImageDraw.Draw(tile).text((8, 4), f"{e}:{p}", font=_font(22), fill=(20, 20, 20))
            ImageDraw.Draw(tile).text((8, 27), f"f{c['fills']} b{c['blacks']} s{c['strokes']} d{c['dots']}",
                                      font=_font(14), fill=(90, 90, 90))
            tiles.append(tile)
    cols = 9
    rows_n = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 314 + 4, rows_n * 354 + 4), (200, 200, 200))
    for i, t_ in enumerate(tiles):
        sheet.paste(t_, (4 + (i % cols) * 314, 4 + (i // cols) * 354))
    sheet.save(out / "parts_sheet.png")
    # ---- mixes the targets never showed
    t = time.perf_counter()
    mixes = [("grin + blink eyes", {"eyes": "blink"}, "grin", None),
             ("smug (closed mouth) + shock eyes & brows", {"eyes": "shock", "brows": "shock"}, "smug", None),
             ("smug, one brow raised", {}, "smug", {"brow_r": (0.0, -40.0, -7.0)}),
             ("grin, jaw drop 6 + hair sway", {}, "grin", {"mouth": (0.0, 6.0, 0.0), "beard": (0.0, 6.0, 0.0),
                                                           "hair": (2.5, 0.0, 1.0)})]
    imgs = [compose(s, b, mv, scale=1.0) for _, s, b, mv in mixes]
    timing["mixes"] = round(time.perf_counter() - t, 1)
    w, h = imgs[0].shape[1], imgs[0].shape[0]
    card = Image.new("RGB", (len(imgs) * (w + 10) + 10, h + 70), COBALT)
    for i, (im, (name, *_)) in enumerate(zip(imgs, mixes)):
        pim = Image.fromarray(im)
        card.paste(pim, (10 + i * (w + 10), 60), pim)
        _label(card, name, (16 + i * (w + 10), 14), size=26)
    card.save(out / "mix_test.png")
    # ---- sprites (timed) and a sprite check: layers rebuild the head
    t = time.perf_counter()
    sps = {e: sprites(e) for e in EXPRS}
    timing["sprites_all"] = round(time.perf_counter() - t, 1)
    # ---- metrics table
    (out / "metrics.json").write_text(json.dumps({"metrics": metrics, "timing_s": timing,
                                                  "sharing": {e: {p: s for p, s in shared_parts(e).items()} for e in EXPRS},
                                                  "sprites": {e: {k: [list(v.rgba.shape), [round(x, 1) for x in v.pivot]]
                                                                  for k, v in sps[e].items()} for e in EXPRS}},
                                                 indent=1, default=float))
    cols_ = ["ssim", "ssim_figure", "ssim_half", "ssim_figure_half", "mae_rgb", "dE", "ink_precision", "ink_recall",
             "fills", "blacks", "strokes", "dots", "colours"]
    lines = ["image," + ",".join(cols_)]
    for k, v in metrics.items():
        lines.append(k + "," + ",".join(f"{v.get(c, ''):.4f}" if isinstance(v.get(c), float) else str(v.get(c, ""))
                                        for c in cols_))
    (out / "metrics.csv").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("timing", timing)
    for e in EXPRS:
        print(e, "shared with smug:", metrics[e]["shared_with_smug"])
    return metrics


if __name__ == "__main__":
    build_all()
