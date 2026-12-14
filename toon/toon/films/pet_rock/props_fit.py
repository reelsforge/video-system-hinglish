"""Pet Rock props: fitting our two prop drawings into editable code data, split into named parts.

    PYTHONPATH=. uv run python -m toon.films.pet_rock.props_fit          (from toon/; fits both sheets)

    from toon.films.pet_rock import props_fit as PF
    f = PF.fitted("rock")            # Fitted of the whole sheet, every record labelled with a part
    g = PF.part("rock", "ob_straw")  # the records of one part

Sheets (2048 x 2048 RGBA, transparent, in films/pet-rock/refs/):
  rock   props_rock.png  the grey rock; the closed carry box; the open box (back + handle panel, left flap,
                         right flap, wood shavings, the rock on them, front + side wall); a blank booklet
  pets   props_pets.png  the dog (its red leash cut out as its own part), the cat, the empty bowl, the slipper

Parts are cut with a PART MAP (polygons in image px plus colour classes) handed to toon.draw.fit.fit_image,
so fills are cut exactly at part borders and every stroke / dot belongs to the part under most of it.
The fit data lives in films/pet-rock/fit/props/<sheet>.parts.json (refit when the drawing or this file's
REGION_VERSION changes).
"""
from __future__ import annotations

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from toon.draw import fit as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
REFS = ROOT / "films" / "pet-rock" / "refs"
FIT = ROOT / "films" / "pet-rock" / "fit" / "props"
SRC = {"rock": REFS / "props_rock.png", "pets": REFS / "props_pets.png"}
REGION_VERSION = "r6"

# ------------------------------------------------------------------------------------------ regions (image px)
# the open box (bottom-left of props_rock)
OB_LFLAP = [(44, 1236), (268, 1116), (376, 1206), (374, 1224), (163, 1436), (150, 1428)]
OB_RFLAP = [(700, 1566), (878, 1240), (1052, 1176), (952, 1402)]
OB_FRONT = [(128, 1462), (704, 1548), (893, 1420), (914, 1420), (914, 1815), (706, 1990), (128, 1990)]
OB_ROCK = (548.0, 1405.0, 212.0, 116.0)     # ellipse cx, cy, rx, ry around the rock drawn in the box
OB_INTERIOR = [(150, 1480), (160, 1420), (372, 1212), (880, 1246), (893, 1424), (704, 1556)]
# the booklet (bottom-right): the cover's top edge runs (1290, 1222) -> (1925, 1182)
BOOK_TOP = ((1290.0, 1226.0), (1925.0, 1186.0))
# the dog's leash (top of props_pets): a straight strap from off the left edge to the clasp ring
LEASH_A, LEASH_B = (20.0, 366.0), (1066.0, 472.0)
LEASH_HALF = 30.0
# the cat's bowl, the slipper (bottom of props_pets)
BOWL = [(592, 1770), (1012, 1770), (1012, 1995), (592, 1995)]

ROCK_PARTS = ["rock", "cbox", "book_pages", "book_cover", "ob_back", "ob_lflap", "ob_rflap", "ob_straw",
              "ob_rock", "ob_front", "ob_straw_front"]
PETS_PARTS = ["dog", "leash", "cat", "bowl", "slipper"]
PARTS = {"rock": ROCK_PARTS, "pets": PETS_PARTS}

REF = {"straw": "#f9d281", "rock_l": "#b0a3a2", "rock_d": "#7b6e6e", "rock_h": "#d0c1b3", "red": "#cd2f27",
       "card": "#dd9462", "card_d": "#bb7246", "ink": "#331709", "page": "#fbddb9",
       "blue": "#527bb0", "blue_l": "#82a5c4", "blue_d": "#395478"}


def _poly_mask(poly, H, W):
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).polygon([tuple(map(float, p)) for p in poly], fill=1)
    return np.asarray(im).astype(bool)


def _ellipse_mask(e, H, W, grow=0.0):
    cx, cy, rx, ry = e
    yy, xx = np.mgrid[0:H, 0:W]
    return ((xx + 0.5 - cx) / (rx + grow)) ** 2 + ((yy + 0.5 - cy) / (ry + grow)) ** 2 <= 1.0


def _disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _dil(m, r):
    return cv2.dilate(m.astype(np.uint8), _disk(r)).astype(bool)


def _classes(rgba, names):
    med = cv2.medianBlur(rgba[..., :3], 5).astype(np.float32)
    lab = F._lab(med)
    refs = F._lab(np.array([F._rgb(REF[n]) for n in names])[None])[0]
    d = np.stack([np.linalg.norm(lab - r, axis=-1) for r in refs], -1)
    cls = d.argmin(-1)
    ok = d.min(-1) < 20
    return {n: (cls == i) & ok & (rgba[..., 3] >= 128) for i, n in enumerate(names)}


@lru_cache(maxsize=2)
def target(sheet: str) -> np.ndarray:
    return np.asarray(Image.open(SRC[sheet]).convert("RGBA"))


def _line_dist(H, W, a, b):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32) + 0.5
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    u = (b - a) / np.linalg.norm(b - a)
    s = (xx - a[0]) * u[0] + (yy - a[1]) * u[1]
    d = np.abs(-(xx - a[0]) * u[1] + (yy - a[1]) * u[0])
    return s, d


def part_map(sheet: str) -> np.ndarray:
    A = target(sheet)
    H, W = A.shape[:2]
    matte = A[..., 3] >= 128
    names = PARTS[sheet]
    pid = {p: i + 1 for i, p in enumerate(names)}
    pm = np.zeros((H, W), np.int32)
    yy, xx = np.mgrid[0:H, 0:W]
    if sheet == "rock":
        c = _classes(A, list(REF))
        pm[(xx < 1000) & (yy < 900)] = pid["rock"]
        pm[(xx >= 1000) & (yy < 950)] = pid["cbox"]
        book = (xx >= 1200) & (yy >= 950)
        (x0, y0), (x1, y1) = BOOK_TOP
        ytop = y0 + (xx - x0) * (y1 - y0) / (x1 - x0)
        pm[book] = pid["book_cover"]
        pm[book & (yy < ytop - 4)] = pid["book_pages"]
        ob = (xx < 1100) & (yy >= 950)
        pm[ob] = pid["ob_back"]
        pm[ob & _poly_mask(OB_LFLAP, H, W)] = pid["ob_lflap"]
        pm[ob & _poly_mask(OB_RFLAP, H, W)] = pid["ob_rflap"]
        front = _poly_mask(OB_FRONT, H, W)
        pm[ob & front] = pid["ob_front"]
        interior = _poly_mask(OB_INTERIOR, H, W) | front
        straw = _dil(cv2.morphologyEx(c["straw"].astype(np.uint8), cv2.MORPH_OPEN, _disk(1)).astype(bool), 6)
        straw &= interior | _dil(_poly_mask(OB_INTERIOR, H, W), 40)
        straw &= ~(_poly_mask(OB_LFLAP, H, W) & ~_dil(c["straw"], 6))
        grey = c["rock_l"] | c["rock_d"] | c["rock_h"]
        rock_in = _ellipse_mask(OB_ROCK, H, W) & (_dil(grey, 7) | _ellipse_mask(OB_ROCK, H, W, -14))
        rock_in &= ~cv2.erode(straw.astype(np.uint8), _disk(4)).astype(bool) | ~_dil(c["straw"], 2)
        pm[ob & straw & ~rock_in] = pid["ob_straw"]
        pm[ob & rock_in & ~(c["straw"])] = pid["ob_rock"]
        pm[ob & c["straw"]] = pid["ob_straw"]
        # shavings IN FRONT of the rock (over its lower part) and hanging over the front wall's top edge
        lower = _ellipse_mask(OB_ROCK, H, W, 14.0) & (yy > OB_ROCK[1] + 0.3 * OB_ROCK[3])
        over_front = _dil(front, 26) & (yy > 1440)
        sf_ = _dil(c["straw"], 6) & (lower | over_front) & ob
        pm[sf_ & ((pm == pid["ob_straw"]) | (pm == pid["ob_rock"]) | (pm == pid["ob_front"]))] = pid["ob_straw_front"]
    else:
        c = _classes(A, ["red", "ink", "straw", "page", "blue", "blue_l", "blue_d"])
        pm[(yy < 1000)] = pid["dog"]
        s, d = _line_dist(H, W, LEASH_A, LEASH_B)
        L = np.hypot(LEASH_B[0] - LEASH_A[0], LEASH_B[1] - LEASH_A[1])
        band = (d < LEASH_HALF) & (s > -40) & (s < L)
        leash = band & (d < 19.0 + 13.0 * np.clip(1.0 - s / L, 0, 1))
        pm[leash & (yy < 1000)] = pid["leash"]
        pm[(yy >= 1000) & (xx < 1040)] = pid["cat"]
        blue = c["blue"] | c["blue_l"] | c["blue_d"]
        blue = cv2.morphologyEx(blue.astype(np.uint8), cv2.MORPH_CLOSE, _disk(9)).astype(bool)
        pm[_poly_mask(BOWL, H, W) & _dil(blue, 7) & (yy >= 1000)] = pid["bowl"]
        pm[(yy >= 1000) & (xx >= 1040)] = pid["slipper"]
    pm[~matte] = 0
    return pm


def _src_hash(sheet: str) -> str:
    h = hashlib.sha1(Path(SRC[sheet]).read_bytes())
    h.update(REGION_VERSION.encode())
    return h.hexdigest()[:12]


def _path(sheet):
    return FIT / f"{sheet}.parts.json"


def fit_sheet(sheet: str, force: bool = False) -> F.Fitted:
    p = _path(sheet)
    key = _src_hash(sheet)
    if p.exists() and not force:
        f = F.load(p)
        if f.meta.get("key") == key:
            return f
    names = PARTS[sheet]
    pm = part_map(sheet)
    f = F.fit_image(SRC[sheet], part_map=pm, part_names={i + 1: n for i, n in enumerate(names)},
                    part_rank={n: i for i, n in enumerate(names)}, underlap={"ob_rock": 2, "leash": 2})
    f.meta["key"] = key
    FIT.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".tmp{np.random.randint(1 << 30)}")
    F.save(f, tmp)
    tmp.replace(p)
    Image.fromarray((pm * (255 // max(1, len(names)))).astype(np.uint8)).save(FIT / f"{sheet}.partmap.png")
    return f


@lru_cache(maxsize=2)
def fitted(sheet: str) -> F.Fitted:
    return fit_sheet(sheet)


@lru_cache(maxsize=64)
def part(sheet: str, name: str) -> F.Fitted:
    return fitted(sheet).select({name})


def ink_hex(sheet: str = "rock") -> str:
    return fitted(sheet).meta["ink"]


def half_width(sheet: str = "rock") -> float:
    return float(fitted(sheet).meta["half_width_px"])


if __name__ == "__main__":
    import sys
    from concurrent.futures import ProcessPoolExecutor
    sheets = sys.argv[1:] or ["rock", "pets"]
    with ProcessPoolExecutor(2) as ex:
        for s, f in zip(sheets, ex.map(fit_sheet, sheets, [True] * len(sheets))):
            print(s, f.counts(), {n: f.select({n}).counts()["strokes"] for n in PARTS[s]})
