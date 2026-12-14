"""Pet Rock supporting cast, code-drawn: the three bar friends, the department-store buyer and the child.

    from toon.films.pet_rock import cast as K
    pl = K.friends("complain", x=0, y=0, t=t)          # -> list[Placed]   (S6)
    pl = K.friends("laugh", x=0, y=0, t=t, tip=0.6)     # (S10, about 1 s, add camera shake)
    pl = K.friend("woman", "complain", x=0, y=0, t=t)   # one person alone (no table unless table=True)
    pl = K.buyer("impressed", x=0, y=0, t=t, k=0.7)     # (S21)
    pl = K.child(x=0, y=0, t=t, squeeze=0.5)            # (S1-S2, S29)
    K.prewarm()                                         # build every sprite once (before the renderer forks)

    PYTHONPATH=. uv run python -m toon.films.pet_rock.cast build friends|buyer|child   (fit + parts, cached)
    PYTHONPATH=. uv run python -m toon.films.pet_rock.cast proofs                      (out/cast/*.png)

UNITS AND PIVOTS
----------------
Every drawing is 1744 x 2336 source px. scale=1.0 maps the drawing's frame height to 1500 world units
(K = 1500/2336 = 0.642 units per source px; sprites are drawn at 2 px per unit). (x, y) is the world
position of the character's PIVOT = the centre of the main face:
    friends  the woman's face (between her eyes and nose), source px (925, 790)
    buyer    his face (between the eyes, above the nose),  source px (1010, 800)
    child    his face (eyes / nose),                        source px (720, 800)
friends_point(name) / buyer_point(what) / child_point(what) give other anchors in world units for the same
x, y, scale. *_bounds(...) give the world box of the whole drawing (x0, y0, x1, y1).

HOW IT IS MADE (the gen_test method: nothing is pasted from the pictures)
-----------------------------------------------------------------------
1. PART MAP: rough polygons over each drawing (painted back to front, some filtered by colour class) are
   snapped to the drawing's own line work: every region enclosed by ink takes the majority part of its
   pixels, every ink pixel goes to the FRONT-most part whose flat colour lies within 6 px (the part in front
   owns the outline). Brows are the solid-black core inside their polygon; glasses are the inside of their
   own closed outline.
2. FIT: toon.draw.fit.fit_image(drawing, part_map) -> flat fills, solid blacks, ink strokes with width
   profiles, dots; strokes re-split at part borders (figure_rig.split_strokes).
3. COMPLETION: what a part hides of another is completed with figure_rig.complete_part (texture cloned from
   the part's own visible area, the hidden stretch of the outline drawn at the part's contour width): the
   bodies behind each other / the table / the glasses / the heads, the heavy man's head under his hand, the
   woman's hair under the cap man's head, the table under the glasses, the buyer's suit under his hand and
   chin, the child's pyjamas under his arms and his cheek under the box. Face layers (brows, eyes, mouth)
   sit on a skin BACKING so a moved, shrunk or hidden layer never shows a hole.
4. NEW DRAWING (code, same ink kit and measured line weights): the friends' closed happy eye arcs and wide
   laughing mouths; the buyer's eye openings and mouth corners are vector warps of the fitted data (strokes
   keep their widths), the child's hug squeeze and hair sway too.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import sys
import time
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from toon.core import Placed, Sprite
from toon.draw import fit as F
from toon.draw import ink
from toon.draw.svg import Canvas

HERE = Path(__file__).resolve()
ROOT = HERE.parents[4]                                   # video-system/
REFS = ROOT / "films" / "pet-rock" / "refs"
FITDIR = ROOT / "films" / "pet-rock" / "fit" / "cast"
OUTDIR = ROOT / "films" / "pet-rock" / "out" / "cast"
SRC_W, SRC_H = 1744, 2336
K = 1500.0 / SRC_H          # world units per source px at scale 1
PPU = 2.0                   # sprite px per unit
SCALE = PPU * K             # sprite px per source px

# ============================================================================ geometry helpers


def _poly_mask(shape, pts):
    im = Image.new("L", (shape[1], shape[0]), 0)
    ImageDraw.Draw(im).polygon([tuple(map(float, p)) for p in pts], fill=1)
    return np.asarray(im).astype(bool)


def _disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _dil(m, r):
    return cv2.dilate(m.astype(np.uint8), _disk(r)).astype(bool) if r > 0 else m.copy()


def _ero(m, r):
    return cv2.erode(m.astype(np.uint8), _disk(r)).astype(bool)


def _open(m, r):
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, _disk(r)).astype(bool)


def _ellipse_pts(cx, cy, a, b, t0=0.0, t1=2 * math.pi, n=60):
    return [(cx + a * math.cos(t), cy + b * math.sin(t)) for t in np.linspace(t0, t1, n)]


def _rings(m, sigma=1.0, tol=0.45):
    if m.sum() < 10:
        return []
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = max(0, ys.min() - 2), ys.max() + 3, max(0, xs.min() - 2), xs.max() + 3
    return F._rings_from_mask(m[y0:y1, x0:x1], x0, y0, sigma=sigma, tol=tol)


# ============================================================================ the three drawings (source px)

# table top: an ellipse (friends)
TABLE = (868.0, 2205.0, 815.0, 162.0)


def _table_top_y(x):
    cx, cy, a, b = TABLE
    u = np.clip((np.asarray(x, float) - cx) / a, -1, 1)
    return cy - b * np.sqrt(1 - u * u)


def _table_poly():
    cx, cy, a, b = TABLE
    top = [(float(x), float(_table_top_y(x))) for x in np.linspace(cx - a + 2, cx + a - 2, 80)]
    return [(0, 2236), (cx - a + 2, 2236)] + top + [(cx + a - 2, 2236), (SRC_W, 2236), (SRC_W, SRC_H), (0, SRC_H)]


SPECS = {
    "friends": {
        "file": "friends.png",
        "order": ["heavy_body", "heavy_head", "heavy_eye_l", "heavy_eye_r", "heavy_mouth", "heavy_brow_l",
                  "heavy_brow_r",
                  "woman_body", "woman_head", "woman_eye_l", "woman_eye_r", "woman_mouth", "woman_brow_l",
                  "woman_brow_r",
                  "woman_arm",
                  "cap_body", "cap_head", "cap_eye_l", "cap_eye_r", "cap_mouth", "cap_brow_l", "cap_brow_r",
                  "heavy_arm", "table", "glass1", "glass2", "glass3"],
        "classes": {"orange": [(300, 1800), (150, 1700), (500, 1650), (100, 1950)],
                    "teal": [(950, 1550), (1000, 1800), (700, 1900), (1100, 1500)],
                    "skin": [(450, 1250), (920, 1250), (1400, 1150), (300, 1100)],
                    "cream": [(1250, 1550), (1220, 1850)], "vest": [(1500, 1700), (1440, 1950)],
                    "wood": [(870, 2280), (200, 2200), (1500, 2200)], "beer": [(400, 2050), (880, 2050)]},
        # (part, polygon, include classes or None, exclude classes or None), painted in this order
        "paint": [
            ("heavy_body", [(0, 1250), (720, 1250), (760, 2336), (0, 2336)], None, None),
            ("woman_body", [(600, 1280), (840, 1130), (1010, 1130), (1110, 1280), (1260, 1330), (1270, 2336),
                            (600, 2336)], None, ["orange"]),
            ("cap_body", [(1140, 1330), (1744, 1330), (1744, 2336), (1140, 2336)], None, ["teal"]),
            ("heavy_head", [(150, 1300), (140, 1050), (130, 900), (60, 760), (30, 640), (300, 600), (560, 640),
                            (575, 800), (605, 900), (630, 1000), (650, 1100), (650, 1250), (615, 1335),
                            (545, 1425), (430, 1472), (300, 1442), (200, 1372)], None, None),
            ("woman_head", [(540, 560), (600, 440), (700, 360), (850, 310), (1000, 310), (1120, 360), (1230, 440),
                            (1300, 560), (1310, 700), (1300, 850), (1270, 960), (1200, 1010), (1050, 1005),
                            (1015, 1060), (980, 1143), (920, 1155), (868, 1133), (826, 1062), (795, 1008),
                            (650, 1000), (555, 955), (535, 800)], None, None),
            ("woman_arm", [(570, 1200), (595, 1105), (640, 1095), (658, 1055), (702, 1050), (725, 1100),
                           (752, 1085), (795, 1108), (795, 1170), (842, 1175), (875, 1198), (862, 1245),
                           (822, 1300), (812, 1400), (813, 1598), (832, 1640), (832, 1724), (698, 1728),
                           (694, 1640), (714, 1598), (716, 1420), (698, 1342), (650, 1292), (598, 1252)], None, None),
            ("cap_head", [(1180, 1000), (1230, 930), (1240, 820), (1300, 735), (1420, 685), (1560, 685),
                          (1680, 735), (1725, 820), (1744, 860), (1744, 1290), (1690, 1285), (1565, 1265),
                          (1525, 1335), (1485, 1385), (1400, 1398), (1340, 1372), (1308, 1300), (1298, 1222),
                          (1228, 1212), (1178, 1152)], None, None),
            ("heavy_arm", [(0, 1565), (0, 980), (18, 880), (40, 805), (90, 738), (140, 708), (192, 694),
                           (232, 700), (282, 760), (302, 830), (292, 882), (252, 922), (222, 962), (200, 1030),
                           (165, 1062), (160, 1200), (160, 1350), (150, 1480), (120, 1545), (60, 1568)], None, None),
            ("table", "TABLE", None, None),
            # face layers (refined below to the drawing's own lines)
            ("heavy_eye_l", [(225, 905), (352, 893), (356, 982), (225, 988)], None, None),
            ("heavy_eye_r", [(368, 848), (488, 845), (490, 926), (368, 926)], None, None),
            ("heavy_mouth", [(292, 1048), (400, 1028), (508, 1038), (514, 1120), (474, 1204), (380, 1228),
                             (298, 1204), (286, 1120)], None, None),
            ("woman_eye_l", [(806, 662), (926, 658), (928, 742), (806, 748)], None, None),
            ("woman_eye_r", [(970, 672), (1082, 672), (1084, 750), (970, 752)], None, None),
            ("woman_mouth", [(843, 868), (1002, 862), (1012, 950), (994, 1054), (898, 1064), (848, 1004),
                             (838, 930)], None, None),
            ("cap_eye_l", [(1360, 950), (1476, 950), (1476, 1024), (1360, 1026)], None, None),
            ("cap_eye_r", [(1496, 984), (1612, 984), (1612, 1062), (1496, 1062)], None, None),
            ("cap_mouth", [(1322, 1205), (1420, 1193), (1492, 1222), (1494, 1302), (1442, 1342), (1358, 1338),
                           (1316, 1290)], None, None),
        ],
        "brows": {"heavy_brow_l": [(192, 835), (352, 830), (358, 918), (192, 925)],
                  "heavy_brow_r": [(345, 790), (500, 788), (500, 880), (345, 885)],
                  "woman_brow_l": [(794, 572), (930, 572), (930, 656), (794, 656)],
                  "woman_brow_r": [(984, 582), (1104, 582), (1104, 648), (984, 648)],
                  "cap_brow_l": [(1335, 872), (1468, 872), (1468, 946), (1335, 952)],
                  "cap_brow_r": [(1494, 930), (1645, 930), (1645, 992), (1494, 992)]},
        "inklines": {},
        "glasses": {"glass1": (296, 1846, 540, 2228), "glass2": (772, 1830, 1020, 2205),
                    "glass3": (1256, 1858, 1494, 2228)},
        "faces": {"heavy_head": ["heavy_eye_l", "heavy_eye_r", "heavy_mouth", "heavy_brow_l", "heavy_brow_r"],
                  "woman_head": ["woman_eye_l", "woman_eye_r", "woman_mouth", "woman_brow_l", "woman_brow_r"],
                  "cap_head": ["cap_eye_l", "cap_eye_r", "cap_mouth", "cap_brow_l", "cap_brow_r"]},
        "skin_at": {"heavy_head": (450, 1250), "woman_head": (930, 1100), "cap_head": (1330, 1145)},
        # hidden extents (completed only where a part in front covers them); "band" = only within N px of
        # the part's visible area; "under" adds whole masks of other parts (the glasses)
        "hide": {
            "heavy_body": {"poly": [(0, 1330), (160, 1330), (300, 1250), (620, 1250), (720, 1320), (770, 1500),
                                    (770, 2336), (0, 2336)], "table_cut": 70, "under": ["glass1"],
                           "neck": ([(220, 1290), (600, 1290), (600, 1490), (220, 1490)], (400, 1525))},
            "woman_body": {"poly": [(630, 1280), (840, 1130), (1010, 1130), (1120, 1290), (1250, 1340),
                                    (1265, 2336), (625, 2336)], "table_cut": 70, "under": ["glass2"],
                           "neck": ([(830, 1040), (1020, 1040), (1020, 1210), (830, 1210)], (925, 1260))},
            "cap_body": {"poly": [(1140, 1330), (1300, 1330), (1330, 1250), (1500, 1250), (1560, 1330),
                                  (1744, 1330), (1744, 2336), (1140, 2336)], "table_cut": 70, "under": ["glass3"],
                         "neck": ([(1320, 1240), (1510, 1240), (1510, 1425), (1320, 1425)], (1415, 1418))},
            "heavy_head": {"poly": [(150, 1300), (140, 1050), (140, 900), (168, 772), (220, 682), (330, 632),
                                    (450, 645), (530, 700), (575, 800), (600, 900), (625, 1000), (645, 1100),
                                    (645, 1250), (610, 1330)], "plain": (330, 730)},
            "woman_head": {"poly": [(1140, 440), (1240, 455), (1300, 560), (1312, 700), (1302, 850), (1272, 960),
                                    (1200, 1004), (1140, 1004)], "plain": (700, 600)},
            "table": {"poly": _table_poly(), "under": ["glass1", "glass2", "glass3"]},
        },
        "strands": ["woman_head"],
        "pivot": (925.0, 790.0),
        "pivots": {"heavy_body": (350, 2100), "woman_body": (930, 2100), "cap_body": (1450, 2100),
                   "heavy_head": (420, 1420), "woman_head": (930, 1150), "cap_head": (1420, 1385),
                   "heavy_arm": (30, 1530), "woman_arm": (762, 1700), "table": (868, 2205),
                   "glass1": (416, 2205), "glass2": (895, 2180), "glass3": (1375, 2205)},
    },
    "buyer": {
        "file": "buyer.png",
        "order": ["body", "head", "eye_l", "eye_r", "mouth", "brow_l", "brow_r", "hand"],
        "classes": {"skin": [(1000, 1200), (800, 1100)], "box": [(300, 700), (500, 650)],
                    "hair": [(700, 150), (1000, 100)]},
        "paint": [
            ("body", "ALL", None, None),
            ("head", [(600, 250), (640, 70), (800, 30), (1000, 20), (1200, 40), (1420, 80), (1505, 200),
                      (1495, 500), (1505, 620), (1495, 900), (1462, 1000), (1440, 1200), (1405, 1290),
                      (1300, 1380), (1200, 1425), (1000, 1448), (800, 1425), (690, 1370), (628, 1300),
                      (600, 1150), (590, 900), (590, 600)],
             None, None),
            ("hand", [(60, 520), (200, 465), (560, 462), (598, 520), (598, 980), (482, 1000), (466, 1100),
                      (410, 1250), (392, 1400), (404, 1500), (376, 1650), (366, 1760), (354, 1950), (344, 2068),
                      (150, 2040), (66, 1984), (62, 1700), (76, 1600), (26, 1400), (6, 1250), (16, 1100),
                      (56, 1000)], None, ["hair"]),
            ("eye_l", [(745, 598), (840, 588), (988, 615), (992, 668), (900, 690), (758, 684)], None, None),
            ("eye_r", [(1048, 618), (1180, 612), (1298, 628), (1300, 685), (1200, 698), (1052, 690)], None, None),
        ],
        "brows": {"brow_l": [(725, 385), (1030, 385), (1030, 548), (725, 548)],
                  "brow_r": [(1036, 520), (1378, 520), (1378, 614), (1036, 614)]},
        "inklines": {"mouth": [(848, 1004), (1000, 986), (1188, 1012), (1195, 1066), (1140, 1096), (960, 1096),
                               (852, 1062)]},
        "glasses": {},
        "faces": {"head": ["eye_l", "eye_r", "mouth", "brow_l", "brow_r"]},
        "skin_at": {"head": (1000, 1200)},
        "hide": {
            "body": {"poly": [(0, 1650), (200, 1560), (380, 1478), (520, 1418), (620, 1380), (620, 2336), (0, 2336)],
                     "poly2": [(640, 1120), (1370, 1120), (1370, 1480), (1000, 1590), (640, 1480)],
                     "neck": ([(640, 1120), (1370, 1120), (1370, 1480), (1000, 1590), (640, 1480)], (1000, 1520))},
        },
        "extend_down": {"body": 400.0 / K + 30},
        "ink_from": (["head", "hand"], ["head", "eye_l", "eye_r", "mouth", "brow_l", "brow_r", "hand"]),
        "pivot": (1010.0, 800.0),
        "pivots": {"body": (1000, 2336), "head": (1000, 1440), "hand": (200, 2062)},
    },
    "child": {
        "file": "child.png",
        "order": ["body", "head", "hair", "arms"],
        "classes": {"hair": [(500, 300), (800, 200), (300, 700), (1300, 550)],
                    "skin": [(600, 1250), (300, 1050), (950, 600)], "box": [(1250, 1100), (1500, 1300)]},
        "paint": [
            ("body", "ALL", None, None),
            ("head", [(160, 800), (300, 600), (450, 470), (700, 410), (950, 470), (1100, 600), (1150, 750),
                      (1100, 900), (1000, 1000), (880, 1250), (800, 1405), (700, 1442), (580, 1440), (450, 1382),
                      (350, 1250), (300, 1160), (200, 1130), (150, 1000)], None, None),
            ("hair", [(0, 0), (1744, 0), (1744, 760), (1450, 820), (1200, 860), (1000, 975), (950, 1300),
                      (0, 1300)], ["hair"], None),
            ("arms", [(690, 1662), (1000, 990), (1240, 838), (1460, 826), (1562, 896), (1712, 1150), (1706, 1310),
                      (1630, 1690), (1660, 1760), (1720, 1900), (1700, 2120), (1600, 2240), (1400, 2240),
                      (1000, 2215), (880, 2160), (700, 2200), (560, 2190), (548, 1720)], None, None),
        ],
        "brows": {}, "inklines": {}, "glasses": {}, "faces": {}, "skin_at": {"head": (600, 1250)},
        "hide": {
            "body": {"poly": [(60, 1380), (1650, 1380), (1744, 2336), (40, 2336)], "band": 70,
                     "poly2": [(420, 1300), (900, 1300), (880, 1600), (420, 1600)],
                     "neck": ([(420, 1300), (900, 1300), (880, 1600), (420, 1600)], (620, 1480))},
            "head": {"poly": [(860, 900), (1000, 960), (1030, 1100), (960, 1300), (860, 1420), (760, 1445),
                              (760, 1000)]},
        },
        "skull": {"head": [(250, 800), (300, 560), (450, 420), (700, 360), (950, 420), (1120, 560), (1160, 760),
                           (1080, 880), (930, 760), (700, 700), (450, 720), (300, 900)]},
        "pivot": (720.0, 800.0),
        "pivots": {"body": (870, 2336), "head": (650, 1430), "hair": (650, 1430), "arms": (1150, 1650)},
    },
}

FACE_PARTS = {}
for _d, _s in SPECS.items():
    for _h, _ps in _s["faces"].items():
        for _p in _ps:
            FACE_PARTS[(_d, _p)] = _h


@lru_cache(maxsize=4)
def image(d: str) -> np.ndarray:
    return np.asarray(Image.open(REFS / SPECS[d]["file"]).convert("RGBA"))


def _sample_lab(A, pts, r=4):
    med = cv2.medianBlur(np.ascontiguousarray(A[..., :3]), 5).astype(np.float32)
    lab = F._lab(med)
    return np.array([np.median(lab[y - r:y + r + 1, x - r:x + r + 1].reshape(-1, 3), 0) for x, y in pts])


def class_masks(d: str, thr: float = 16.0) -> dict:
    A = image(d)
    cl = SPECS[d]["classes"]
    names, refs = [], []
    for n, pts in cl.items():
        for c in _sample_lab(A, pts):
            names.append(n)
            refs.append(c)
    med = cv2.medianBlur(np.ascontiguousarray(A[..., :3]), 5).astype(np.float32)
    lab = F._lab(med)
    D = np.stack([np.linalg.norm(lab - r, axis=-1) for r in refs], -1)
    k = D.argmin(-1)
    ok = D.min(-1) < thr
    out = {}
    for n in cl:
        idx = [i for i, m in enumerate(names) if m == n]
        out[n] = np.isin(k, idx) & ok
    return out


# ============================================================================ 1. part map

def build_part_map(d: str):
    sp = SPECS[d]
    A = image(d)
    S = A.shape[:2]
    matte = A[..., 3] >= 128
    inkm = F.ink_pixels(A[..., :3].astype(float))
    order = sp["order"]
    pid = {n: i + 1 for i, n in enumerate(order)}
    names = {i: n for n, i in pid.items()}
    cls = class_masks(d)
    rough = np.zeros(S, np.int32)
    polys = {}
    for part, poly, inc, exc in sp["paint"]:
        if poly == "ALL":
            m = matte.copy()
        elif poly == "TABLE":
            m = _poly_mask(S, _table_poly())
        else:
            m = _poly_mask(S, poly)
        polys[part] = m.copy()
        if inc:
            ci = np.zeros(S, bool)
            for c in inc:
                ci |= cls[c]
            # a colour region, with the lines inside / around it
            m &= _dil(ci, 2) | (inkm & _dil(ci, 8))
        if exc:
            for c in exc:
                m &= ~_dil(cls[c], 2)
        rough[m & matte] = pid[part]
    # leftovers: nearest label
    hole = matte & (rough == 0)
    if hole.any():
        _, (iy, ix) = ndi.distance_transform_edt(rough == 0, return_indices=True)
        rough[hole] = rough[iy[hole], ix[hole]]
    # ---- snap to the drawing's lines: each ink-bounded region takes its majority part (minor shares only)
    nonink = matte & ~inkm
    lab, n = ndi.label(nonink)
    NL = len(order) + 1
    idx = lab[nonink]
    lb = rough[nonink]
    cnt = np.bincount(idx * NL + lb, minlength=(n + 1) * NL).reshape(n + 1, NL).astype(np.float64)
    tot = np.maximum(cnt.sum(1), 1)
    maj = cnt.argmax(1)
    share = cnt[idx, lb] / tot[idx]
    face_ids = np.array([pid[p] for p in order if (d, p) in FACE_PARTS], int)
    is_face = np.isin(lb, face_ids)
    # face layers keep a region only when it lies mostly inside their polygon, and never plain skin
    skin = cls.get("skin", np.zeros(S, bool))[nonink]
    cnt_nf = cnt.copy()
    cnt_nf[:, face_ids] = 0
    maj_nf = cnt_nf.argmax(1)
    newl = np.where(share < 0.12, maj[idx], lb)
    drop_face = is_face & ((share < 0.6) | skin)
    newl = np.where(drop_face, maj_nf[idx], newl)
    pm = rough.copy()
    pm[nonink] = newl
    # ---- ink goes to the front-most part whose flat colour is within 6 px (face layers: inside their polygon)
    for p in order:
        own = nonink & (pm == pid[p])
        if not own.any():
            continue
        if (d, p) in FACE_PARTS:
            near = _dil(own, 10) & _dil(polys.get(p, own), 4)
        else:
            near = _dil(own, 6)
        pm[inkm & matte & near] = pid[p]
    # ---- brows: the solid-black core inside the polygon
    dark = F.ink_pixels(A[..., :3].astype(float), 24.0)
    for p, poly in sp["brows"].items():
        P = _poly_mask(S, poly)
        head = FACE_PARTS[(d, p)]
        front = [m for m in order[order.index(head) + 1:] if (d, m) not in FACE_PARTS]
        P &= ~_dil(np.isin(rough, [pid[m] for m in front]), 3)
        core = _open(dark & P, 4)
        lab2, n2 = ndi.label(core)
        if n2:
            sizes = ndi.sum(core, lab2, range(1, n2 + 1))
            keep = np.isin(lab2, 1 + np.nonzero(sizes >= 0.6 * sizes.max())[0])
            # the thin tapering tails of the brow: dark pixels connected to the core, close to it
            near = dark & P & _dil(keep, 22)
            lab4, _ = ndi.label(near)
            keep |= np.isin(lab4, np.unique(lab4[keep & near]))
            m = _dil(keep, 3) & P & matte
            pm[m] = pid[p]
            polys[p] = P
    # ---- ink-line layers (a mouth drawn as a single line)
    for p, poly in sp["inklines"].items():
        P = _poly_mask(S, poly)
        m = _dil(inkm & P, 2) & P & matte
        pm[m] = pid[p]
        polys[p] = P
    # ---- glasses: the inside of their own closed outline
    for p, (x0, y0, x1, y1) in sp["glasses"].items():
        sub = inkm[y0:y1, x0:x1]
        filled = ndi.binary_fill_holes(sub)
        lab3, _ = ndi.label(filled)
        c = lab3[(y1 - y0) * 2 // 3, (x1 - x0) // 2]
        g = np.zeros(S, bool)
        if c:
            g[y0:y1, x0:x1] = lab3 == c
        g = _dil(g, 2) & matte
        pm[g] = pid[p]
        polys[p] = g
    pm[~matte] = 0
    return pm, names, polys


# ============================================================================ 2-3. fit, split, complete

def _hash(*parts) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(p if isinstance(p, bytes) else str(p).encode())
    return h.hexdigest()[:16]


def _atomic_write(path: Path, text: str):
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def _fitted_to_dict(f: F.Fitted):
    def rnd(o):
        if isinstance(o, float):
            return round(o, 2)
        if isinstance(o, list):
            return [rnd(v) for v in o]
        if isinstance(o, dict):
            return {k: rnd(v) for k, v in o.items()}
        return o
    return rnd(asdict(f))


def _fitted_from_dict(d):
    return F.Fitted(d["width"], d["height"], [F.Fill(**r) for r in d["fills"]], [F.Black(**r) for r in d["blacks"]],
                    [F.Stroke(**r) for r in d["strokes"]], [F.Dot(**r) for r in d["dots"]], d.get("palette", []),
                    d.get("meta", {}))


def _spec_key(d):
    sp = SPECS[d]
    return _hash((REFS / sp["file"]).read_bytes(), json.dumps(sp, sort_keys=True, default=str),
                 Path(F.__file__).read_bytes())


def fit_raw(d: str, verbose=1):
    """The plain fit with the part map (cached in fit/cast/)."""
    FITDIR.mkdir(parents=True, exist_ok=True)
    pm, names, polys = build_part_map(d)
    key = _hash(_spec_key(d), pm.tobytes())
    p = FITDIR / f"{d}_fit_{key}.json"
    if p.exists():
        return F.load(p), pm, names, polys
    t = time.perf_counter()
    f = F.fit_image(REFS / SPECS[d]["file"], part_map=pm, part_names=names,
                    part_rank={n: i for i, n in names.items()}, verbose=verbose)
    f.meta["fit_seconds"] = round(time.perf_counter() - t, 1)
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    F.save(f, tmp)
    os.replace(tmp, p)
    for old in FITDIR.glob(f"{d}_fit_*.json"):
        if old != p:
            old.unlink(missing_ok=True)
    return f, pm, names, polys


def _hide_mask(d, name, pm, pid, polys, S):
    h = SPECS[d]["hide"][name]
    m = _poly_mask(S, h["poly"])
    if "band" in h:
        m &= _dil(pm == pid[name], h["band"])
    if "poly2" in h:
        m |= _poly_mask(S, h["poly2"])
    if "table_cut" in h:
        yy = np.arange(S[0])[:, None]
        m &= yy <= (_table_top_y(np.arange(S[1]))[None, :] + h["table_cut"])
    for u in h.get("under", []):
        m |= _dil(polys[u], 6)
    return m


def _extend_down(f: F.Fitted, H: float, D: float) -> F.Fitted:
    """Continue a part below the drawing's bottom edge by D source px: the colour runs of its bottom rows are
    extruded along their own measured edge slopes (fill quads, an ink line on each extruded edge of a non-base
    run), and every stroke that reaches the edge (pinstripes, lapel lines) runs on along its last 60 px."""
    W = f.width
    band = 140
    cv = Canvas((0, H - band, W, H), scale=1.0, pad=0)
    F.draw(cv, f)
    R = cv.render()
    cols = sorted({r.color for r in f.fills} | {r.color for r in f.blacks})
    cl = F._lab(np.array([F._rgb(c) for c in cols])[None])[0]

    def runs(row):
        px = R[row]
        lab = F._lab(px[None, :, :3].astype(float))[0]
        k = np.argmin(((lab[:, None, :] - cl[None]) ** 2).sum(-1), 1)
        k[px[:, 3] < 128] = -1
        k = ndi.median_filter(k, size=31, mode="nearest")
        out = []
        a = 0
        for i in range(1, W + 1):
            if i == W or k[i] != k[a]:
                if k[a] >= 0 and i - a >= 20:
                    out.append([a, i, int(k[a])])
                a = i
        return out
    y1, y0 = band - 3, band - 100
    r1, r0 = runs(y1), runs(y0)
    if not r1:
        return f
    cnt = {}
    for a_, b_, k in r1:
        cnt[k] = cnt.get(k, 0) + b_ - a_
    base = max(cnt, key=cnt.get)
    xs = [r[0] for r in r1] + [r[1] for r in r1]
    Hb = H - 3
    fills = [F.Fill(cols[base], [[[min(xs) - 2, Hb], [max(xs) + 2, Hb], [max(xs) + 2, H + D], [min(xs) - 2, H + D]]],
                    10 ** 6, f.fills[0].part if f.fills else "", 0.0)]
    ink_hex = f.meta.get("ink", ink.INK)
    lw = _line_w(f, 4.6)
    strokes = []
    dy = float(y1 - y0)
    for a1, b1, k in r1:
        if k == base:
            continue
        cand = [r for r in r0 if r[2] == k and r[0] < b1 + 60 and r[1] > a1 - 60]
        if cand:
            a0, b0, _ = min(cand, key=lambda r: abs((r[0] + r[1]) / 2 - (a1 + b1) / 2))
            sa, sb = (a1 - a0) / dy, (b1 - b0) / dy
        else:
            sa = sb = 0.0
        L = D + 3
        qa, qb = a1 + sa * L, b1 + sb * L
        if qb - qa < 4:                      # the run closes: meet at a point
            m = (qa + qb) / 2
            qa, qb = m - 2, m + 2
        fills.append(F.Fill(cols[k], [[[a1, Hb], [b1, Hb], [qb, H + D], [qa, H + D]]], 10 ** 6 + 1,
                            fills[0].part, 0.0))
        for x_, q_ in ((a1, qa), (b1, qb)):
            strokes.append(F.Stroke(ink_hex, [[x_, Hb - 6], [q_, H + D]], [lw, lw], False, fills[0].part))
    for s in f.strokes:
        P = np.asarray(s.pts, float)
        if s.closed or len(P) < 2:
            strokes.append(s)
            continue
        pts, Wd = P.tolist(), list(s.widths)
        for end in (0, -1):
            q = P[end]
            if q[1] < H - 8:
                continue
            seq = P if end == -1 else P[::-1]
            acc, j = 0.0, len(seq) - 1
            while j > 0 and acc < 60:
                acc += float(np.linalg.norm(seq[j] - seq[j - 1]))
                j -= 1
            v = seq[-1] - seq[j]
            if np.linalg.norm(v) < 10 or v[1] < 0.5 * np.linalg.norm(v):
                continue
            tt = (H + D - q[1]) / v[1]
            xe = q[0] + v[0] * tt
            if xe < min(xs) or xe > max(xs):        # stop at the suit's side edge
                bound = min(xs) if xe < min(xs) else max(xs)
                tt = (bound - q[0]) / v[0] if abs(v[0]) > 1e-6 else tt
            if tt <= 0:
                continue
            newp = (q + v * tt).tolist()
            if end == 0:
                pts, Wd = [newp] + pts, [Wd[0]] + Wd
            else:
                pts, Wd = pts + [newp], Wd + [Wd[-1]]
        strokes.append(F.Stroke(s.color, pts, Wd, s.closed, s.part))
    return F.Fitted(f.width, f.height, list(f.fills) + fills, list(f.blacks), strokes, list(f.dots), f.palette,
                    dict(f.meta))


def _parts_path(d):
    return FITDIR / f"{d}_parts_{_hash(_spec_key(d), inspect.getsource(build_parts), inspect.getsource(_extend_down))}.json"


def build_parts(d: str, verbose=True) -> dict:
    """{part: Fitted} with completed hidden areas and face backings (cached in fit/cast/)."""
    path = _parts_path(d)
    if path.exists():
        return _load_parts(path)
    from toon.films.gen_test import figure_rig as fr
    t0 = time.perf_counter()
    f, pm, names, polys = fit_raw(d)
    sp = SPECS[d]
    A = image(d)
    S = pm.shape
    pid = {n: i for i, n in names.items()}
    order = sp["order"]
    f.strokes = fr.split_strokes(f.strokes, pm, names)
    flatlab, pal = fr._flat_labels(A, f)
    inkm = F.ink_pixels(A[..., :3].astype(float))
    zero = np.zeros(S, bool)
    parts = {}
    stats = {}
    for n in order:
        fz = f.select(n)
        if n in sp["hide"]:
            own_face = set(sp["faces"].get(n, []))
            later = [m for m in order[order.index(n) + 1:] if m not in own_face]
            occl = np.isin(pm, [pid[m] for m in later])
            hide = _hide_mask(d, n, pm, pid, polys, S)
            t = time.perf_counter()
            pd, hid = fr.complete_part(n, fz, pm, pid[n], occl, hide, A, flatlab, pal, inkm, zero, (), verbose)
            # keep every original record (complete_part drops / recolours minor colours such as blush dots);
            # add only what it made: hidden fills (order < 0), cloned strokes / dots, hidden outline runs
            g = pd.fitted
            ids = {id(r) for r in fz.strokes + fz.dots}
            new_fills = [r for r in g.fills if r.order < 0]
            new_strokes = [r for r in g.strokes if id(r) not in ids]
            new_dots = [r for r in g.dots if id(r) not in ids]
            if "plain" in sp["hide"][n]:         # flat paint only (no cloned marks), e.g. skin under a hand
                pxy = sp["hide"][n]["plain"]
                pcol = _nearest_fill_colour(f, np.median(A[pxy[1] - 3:pxy[1] + 4, pxy[0] - 3:pxy[0] + 4, :3].reshape(-1, 3), 0))
                if A[pxy[1], pxy[0], :3].astype(float) @ [0.299, 0.587, 0.114] < 60:
                    pcol = f.meta.get("ink", ink.INK)
                new_fills = [F.Fill(pcol, r.rings, r.order, r.part, r.area) for r in new_fills]
                new_strokes = [r for r in new_strokes if not _is_clone(r, g)]
                new_dots = []
            if "neck" in sp["hide"][n]:          # under a head: plain neck skin, no cloned shirt
                npoly, nxy = sp["hide"][n]["neck"]
                nm = _poly_mask(S, npoly) & hid
                if nm.any():
                    def inside(P_):
                        P_ = np.asarray(P_, float)
                        xi = np.clip(P_[:, 0].astype(int), 0, S[1] - 1)
                        yi = np.clip(P_[:, 1].astype(int), 0, S[0] - 1)
                        return nm[yi, xi].mean() > 0.5
                    new_strokes = [r for r in new_strokes if not inside(r.pts)]
                    new_dots = [r for r in new_dots if not nm[int(np.clip(r.y, 0, S[0] - 1)), int(np.clip(r.x, 0, S[1] - 1))]]
                    col = _nearest_fill_colour(f, np.median(A[nxy[1] - 3:nxy[1] + 4, nxy[0] - 3:nxy[0] + 4, :3].reshape(-1, 3), 0))
                    new_fills.append(F.Fill(col, _rings(_dil(nm, 2) & _dil(hid, 1), 1.0, 0.45), -0.5, n, float(nm.sum())))
            fz = F.Fitted(fz.width, fz.height, new_fills + list(fz.fills), list(fz.blacks),
                          new_strokes + list(fz.strokes), new_dots + list(fz.dots), fz.palette, dict(fz.meta))
            stats[n] = {"hidden_px": int(hid.sum()), "s": round(time.perf_counter() - t, 1)}
        parts[n] = fz
    # large solid-black masses that are really a dark paint (the woman's brown hair) keep the drawing's colour
    ink_lab = F._lab(F._rgb(f.meta.get("ink", ink.INK))[None, None])[0, 0]
    for n in order:
        for b in parts[n].blacks:
            if b.area < 5000:
                continue
            bm = np.zeros(S, np.uint8)
            for r in b.rings:
                cv2.fillPoly(bm, [np.round(np.asarray(r)).astype(np.int32)], 1)
            bm = bm.astype(bool) & (A[..., 3] >= 128)
            if bm.sum() < 2000:
                continue
            med = np.median(A[..., :3][bm], 0)
            if np.linalg.norm(F._lab(med[None, None])[0, 0] - ink_lab) > 6:
                b.color = F._hex(med)
            # lighter strands painted inside a dark mass (hair): traced as strokes in their own colour
            if n not in sp.get("strands", ()):
                continue
            Lm = F._lab(cv2.medianBlur(np.ascontiguousarray(A[..., :3]), 3).astype(np.float32))[..., 0]
            hi = bm & _ero(bm, 3) & (Lm > 14.0)
            hi = ndi.binary_opening(hi, iterations=1)
            labh, nh = ndi.label(hi)
            if nh:
                sz = ndi.sum(hi, labh, range(1, nh + 1))
                hi = np.isin(labh, 1 + np.nonzero(sz >= 25)[0])
            if hi.sum() < 0.03 * bm.sum():
                continue
            col = F._hex(np.median(A[..., :3][hi], 0))
            dm = ndi.distance_transform_edt(hi)
            from skimage.morphology import skeletonize
            for P_, hw, closed in F._trace_skeleton(skeletonize(hi), dm):
                if len(P_) < 3:
                    continue
                Q, wv = F._simplify_stroke(P_ + 0.5, hw, closed)
                if len(Q) < 2:
                    continue
                wf = np.clip(2.0 * (wv - 0.5) + 0.9, 1.0, None)
                parts[n].strokes.append(F.Stroke(col, Q.round(2).tolist(), [round(float(x), 2) for x in wf],
                                                 bool(closed), n))
    # the drawing's own line colour where the fit's single ink colour is another paint (the buyer's navy suit
    # made the fit's ink navy; his face, hand and box are drawn in dark brown)
    if "ink_from" in sp:
        src_parts, ink_parts = sp["ink_from"]
        Lm = F._lab(A[..., :3].astype(float))[..., 0]
        m = np.isin(pm, [pid[q] for q in src_parts]) & (Lm < 22)
        line = F._hex(np.median(A[..., :3][m], 0))
        ink0 = f.meta.get("ink", ink.INK)
        for q in ink_parts:
            for r in parts[q].strokes + parts[q].blacks + parts[q].dots:
                if r.color == ink0:
                    r.color = line
    # face backings: skin under the moving face layers
    for head, fps_ in sp["faces"].items():
        m = np.isin(pm, [pid[p] for p in fps_])
        m = ndi.binary_fill_holes(_dil(m, 3))
        m = _dil(m, 3) & (A[..., 3] >= 128)
        x, y = sp["skin_at"][head]
        skin = _nearest_fill_colour(f, A[y, x, :3])
        parts[head].fills.insert(0, F.Fill(skin, _rings(m, 2.0, 1.0), -5, head, float(m.sum())))
    # skull under the hair (child): plain skin, no outline
    for head, poly in sp.get("skull", {}).items():
        m = _poly_mask(S, poly) & ~(pm == pid[head]) & (pm > 0)
        x, y = sp["skin_at"][head]
        skin = _nearest_fill_colour(f, A[y, x, :3])
        parts[head].fills.insert(0, F.Fill(skin, _rings(m, 2.0, 1.0), -6, head, float(m.sum())))
    for n, D in sp.get("extend_down", {}).items():
        parts[n] = _extend_down(parts[n], S[0], D)
    meta = {"seconds": round(time.perf_counter() - t0, 1), "complete": stats, "fit_counts": f.counts(),
            "ink": f.meta.get("ink", ink.INK)}
    d_out = {"meta": meta, "parts": {n: _fitted_to_dict(v) for n, v in parts.items()}}
    _atomic_write(path, json.dumps(d_out, separators=(",", ":")))
    np.save(FITDIR / f"{d}_partmap.npy", pm)
    for old in FITDIR.glob(f"{d}_parts_*.json"):
        if old != path:
            old.unlink(missing_ok=True)
    if verbose:
        print(f"{d}: parts built in {meta['seconds']}s", stats)
    return _load_parts(path)


def _is_clone(r, g) -> bool:
    """complete_part puts its cloned strokes first and its hidden-outline runs (constant width) last."""
    w = np.asarray(r.widths, float)
    return not (len(w) > 3 and np.ptp(w) < 1e-6)


def _nearest_fill_colour(f: F.Fitted, rgb) -> str:
    pal = [p["color"] for p in f.palette if p["kind"] == "fill"]
    cl = F._lab(np.array([F._rgb(c) for c in pal])[None])[0]
    q = F._lab(np.asarray(rgb, float)[None, None])[0, 0]
    return pal[int(np.argmin(np.linalg.norm(cl - q, axis=1)))]


_PARTS: dict = {}


def _load_parts(path) -> dict:
    d = json.loads(Path(path).read_text())
    out = {n: _fitted_from_dict(v) for n, v in d["parts"].items()}
    out["_meta"] = d["meta"]
    return out


def parts(d: str) -> dict:
    if d not in _PARTS:
        _PARTS[d] = build_parts(d, verbose=False)
    return _PARTS[d]


def part_map(d: str) -> np.ndarray:
    p = FITDIR / f"{d}_partmap.npy"
    if not p.exists():
        build_parts(d)
    return np.load(p)


# ============================================================================ geometry of the fitted parts

def _pts_of(f: F.Fitted):
    L = [np.asarray(r, float) for fl in f.fills for r in fl.rings] + \
        [np.asarray(r, float) for b in f.blacks for r in b.rings] + [np.asarray(s.pts, float) for s in f.strokes] + \
        [np.array([[dd.x, dd.y]]) for dd in f.dots]
    return np.vstack(L) if L else np.zeros((1, 2))


def _bbox(f: F.Fitted, pad=4.0):
    P = _pts_of(f)
    w = max((max(s.widths) for s in f.strokes), default=0)
    r = max((dd.r for dd in f.dots), default=0)
    e = pad + max(w, r)
    return (P[:, 0].min() - e, P[:, 1].min() - e, P[:, 0].max() + e, P[:, 1].max() + e)


@lru_cache(maxsize=64)
def _region_box(d: str, part: str):
    """Bounding box (source px) of a part's own pixels in the drawing."""
    pm = part_map(d)
    order = SPECS[d]["order"]
    ys, xs = np.nonzero(pm == order.index(part) + 1)
    return (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))


def _centroid(d, part):
    x0, y0, x1, y1 = _region_box(d, part)
    return ((x0 + x1) / 2, (y0 + y1) / 2)


def _tf(f: F.Fitted, fn) -> F.Fitted:
    def P2(L):
        return fn(np.asarray(L, float)).tolist()
    fills = [F.Fill(fl.color, [P2(r) for r in fl.rings], fl.order, fl.part, fl.area) for fl in f.fills]
    blacks = [F.Black(b.color, [P2(r) for r in b.rings], b.part, b.area) for b in f.blacks]
    strokes = [F.Stroke(s.color, P2(s.pts), list(s.widths), s.closed, s.part) for s in f.strokes]
    D = fn(np.array([[dd.x, dd.y] for dd in f.dots], float)) if f.dots else np.zeros((0, 2))
    dots = [F.Dot(float(p[0]), float(p[1]), dd.r, dd.color, dd.part) for p, dd in zip(D, f.dots)]
    return F.Fitted(f.width, f.height, fills, blacks, strokes, dots, f.palette, dict(f.meta))


def _line_w(f: F.Fitted, default=5.0) -> float:
    ws = [float(np.median(s.widths)) for s in f.strokes if s.length > 25]
    return float(np.median(ws)) if ws else default


# ============================================================================ code-drawn additions

def _sample(d, xy):
    A = image(d)
    x, y = xy
    return F._hex(np.median(A[y - 3:y + 4, x - 3:x + 4, :3].reshape(-1, 3), 0))


MOUTH_COLOURS = {"heavy": {"in": (335, 1140), "tongue": (390, 1160), "teeth": (410, 1078)},
                 "woman": {"in": (965, 935), "tongue": (930, 925), "teeth": (920, 888)},
                 "cap": {"in": (1450, 1265), "tongue": (1415, 1290), "teeth": (1408, 1232)}}


def happy_eye(d: str, eye: str, lw: float, ink_hex: str) -> F.Fitted:
    """A closed, laughing eye: an upward arc across the eye opening, the drawing's own lid weight, tapered ends,
    and one small laugh crease at the outer corner."""
    x0, y0, x1, y1 = _region_box(d, eye)
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 + 0.12 * h
    xs = np.linspace(x0 + 0.08 * w, x1 - 0.08 * w, 9)
    u = (xs - cx) / (0.46 * w)
    ys = cy + 0.10 * h - 0.42 * h * (1 - u * u)
    pts = np.stack([xs, ys], 1)
    wd = lw * np.array([0.45, 0.8, 1.0, 1.1, 1.15, 1.1, 1.0, 0.8, 0.45])
    out = [F.Stroke(ink_hex, pts.tolist(), wd.tolist(), False, "happy")]
    outer_left = eye.endswith("_l")
    sx = -1 if outer_left else 1
    ex = x0 if outer_left else x1
    for k, dy in enumerate((-0.05, 0.35)):
        a = np.array([ex + sx * 0.02 * w, cy + dy * h])
        b = a + np.array([sx * 0.2 * w, (dy - 0.1) * h * 0.6 + (0.06 * h if k else -0.06 * h)])
        out.append(F.Stroke(ink_hex, [a.tolist(), ((a + b) / 2).tolist(), b.tolist()],
                            [lw * 0.6, lw * 0.55, lw * 0.25], False, "happy"))
    return F.Fitted(SRC_W, SRC_H, [], [], out, [])


def laugh_mouth(d: str, who: str, lw: float, ink_hex: str):
    """A wide-open laughing mouth (D shape: corners up, deep round bottom), upper teeth and tongue, drawn in
    the character's own mouth colours and outline weight. Returns (Canvas-draw function, box, pivot)."""
    x0, y0, x1, y1 = _region_box(d, f"{who}_mouth")
    w0, h0 = x1 - x0, y1 - y0
    cx = (x0 + x1) / 2
    W = w0 * 1.12
    H = h0 * 1.12
    top = y0 + 0.02 * h0
    xl, xr = cx - W / 2, cx + W / 2
    n = 24
    ts = np.linspace(0, 1, n)
    xs = xl + ts * (xr - xl)
    u = (xs - cx) / (W / 2)
    top_y = top + 0.10 * H * (1 - u * u)             # sags a little in the middle: corners are the highest
    bot_y = top + 0.04 * H + (H * 0.96) * np.sqrt(np.clip(1 - u ** 4, 0, 1)) ** 1.2
    outline = np.vstack([np.stack([xs, top_y], 1), np.stack([xs[::-1], bot_y[::-1]], 1)[1:-1]])
    col = {k: _sample(d, v) for k, v in MOUTH_COLOURS[who].items()}
    teeth_h = 0.2 * H
    teeth = np.vstack([np.stack([xs, top_y - 4], 1), np.stack([xs[::-1], (top_y + teeth_h * (0.75 + 0.25 * (1 - u * u)))[::-1]], 1)])
    tg = np.array(_ellipse_pts(cx, top + 0.88 * H, 0.33 * W, 0.3 * H, n=40))
    clip_d = ink.path_d(outline)

    def draw(cv):
        cv.fill(clip_d, col["in"])
        with cv.clipped(clip_d):
            cv.fill(ink.path_d(tg), col["tongue"])
            cv.fill(ink.path_d(teeth), col["teeth"])
            tb = np.stack([xs, top_y + teeth_h * (0.75 + 0.25 * (1 - u * u))], 1)
            cv.ink(F.ink_profile(tb[2:-2], [lw * 0.55] * (n - 4)), lw * 0.55, color=ink_hex, opacity=1.0)
        cv.ink(F.ink_profile(outline, [lw] * len(outline), closed=True), lw, color=ink_hex, opacity=1.0)
    pad = lw + 4
    box = (xl - pad, top - pad - 4, xr + pad, top + H + pad)
    return draw, box, (cx, top + 0.05 * H)


# ============================================================================ sprites

def _render(name: str, f: F.Fitted, pivot, box=None, pad=6.0) -> Sprite:
    box = box or _bbox(f)
    cv = Canvas(box, scale=SCALE, pad=pad)
    F.draw(cv, f)
    sp = cv.sprite(name, pivot)
    return Sprite(name, sp.rgba, sp.pivot, PPU)


def _render_fn(name, draw, box, pivot, pad=6.0) -> Sprite:
    cv = Canvas(box, scale=SCALE, pad=pad)
    draw(cv)
    sp = cv.sprite(name, pivot)
    return Sprite(name, sp.rgba, sp.pivot, PPU)


EYE_LEVELS = np.round(np.arange(0.70, 1.451, 0.05), 2)     # buyer eye-opening scales
MOUTH_LEVELS = 5                                          # buyer mouth-corner lift steps (0..1)
SQ_LEVELS = 6                                             # child squeeze steps (0..1)
NW = 8                                                    # child hair-sway phases


def _eye_floor(d, eye):
    """y of the lower lid (bottom of the eye white) in source px."""
    pm = part_map(d)
    A = image(d)
    inkm = F.ink_pixels(A[..., :3].astype(float))
    m = (pm == SPECS[d]["order"].index(eye) + 1) & ~inkm
    ys = np.nonzero(m)[0]
    return float(np.percentile(ys, 97))


def eye_warp(d, eye, s):
    yl = _eye_floor(d, eye)

    def fn(P):
        Q = P.copy()
        Q[:, 1] = yl + (P[:, 1] - yl) * s
        return Q
    return fn


def mouth_warp(d, part, lift):
    x0, y0, x1, y1 = _region_box(d, part)
    cx, hw = (x0 + x1) / 2, (x1 - x0) / 2

    def fn(P):
        Q = P.copy()
        u = np.clip(np.abs(P[:, 0] - cx) / hw, 0, 1.2)
        Q[:, 1] -= lift * u ** 2.2
        Q[:, 0] += np.sign(P[:, 0] - cx) * lift * 0.25 * u ** 2
        return Q
    return fn


@lru_cache(maxsize=4)
def _arms_weight():
    """Child squeeze falloff: 1 well inside the arms+box region, 0 at its border with the body."""
    pm = part_map("child")
    m = pm == SPECS["child"]["order"].index("arms") + 1
    m = ndi.binary_fill_holes(_dil(m, 4))
    dist = ndi.distance_transform_edt(m)
    return np.clip(dist / 160.0, 0, 1)


def squeeze_warp(s):
    Wt = _arms_weight()
    c = np.array([1180.0, 1450.0])

    def fn(P):
        xi = np.clip(np.round(P[:, 0]).astype(int), 0, SRC_W - 1)
        yi = np.clip(np.round(P[:, 1]).astype(int), 0, SRC_H - 1)
        w = Wt[yi, xi] ** 1.5 * s
        Q = P.copy()
        Q[:, 0] = P[:, 0] + (c[0] - P[:, 0]) * 0.045 * w
        Q[:, 1] = P[:, 1] + (c[1] - P[:, 1]) * 0.03 * w
        return Q
    return fn


def hair_warp(phase):
    c = np.array([700.0, 700.0])

    def fn(P):
        v = P - c
        r = np.hypot(v[:, 0], v[:, 1])
        s = np.clip((r - 330.0) / 420.0, 0, 1) ** 1.4      # roots stay, tips move
        ang = np.arctan2(v[:, 1], v[:, 0])
        ph = 2 * np.pi * phase + 1.6 * ang + 3.0 * s
        ph0 = 1.6 * ang + 3.0 * s
        Q = P.copy()
        Q[:, 0] += 9.0 * s * (np.sin(ph) - np.sin(ph0))
        Q[:, 1] += 6.0 * s * (np.cos(ph) - np.cos(ph0))
        return Q
    return fn


def _sprite_key(d):
    src = "".join(inspect.getsource(fn) for fn in (_build_sprites, _render, _render_fn, happy_eye, laugh_mouth,
                                                     eye_warp, mouth_warp, squeeze_warp, hair_warp, _arms_weight,
                                                     _eye_floor, _bbox, _tf))
    return _hash(_parts_path(d).name, src, json.dumps(MOUTH_COLOURS), EYE_LEVELS.tobytes(), MOUTH_LEVELS, SQ_LEVELS,
                 NW, SCALE, Path(ink.__file__).read_bytes())


def _build_sprites(d: str) -> dict:
    P = parts(d)
    sp = SPECS[d]
    piv = sp["pivots"]
    out = {}
    ink_hex = P["_meta"].get("ink", ink.INK)
    for n in sp["order"]:
        f = P[n]
        if not (f.fills or f.blacks or f.strokes or f.dots):
            continue
        if d == "child" and n in ("hair", "arms"):
            continue
        if d == "buyer" and n in ("eye_l", "eye_r", "mouth"):
            continue
        out[n] = _render(f"{d}_{n}", f, piv.get(n, _centroid(d, n)))
    if d == "friends":
        for who in ("heavy", "woman", "cap"):
            lw = _line_w(P[f"{who}_eye_l"], 5.0)
            for e in ("eye_l", "eye_r"):
                f = happy_eye(d, f"{who}_{e}", lw, ink_hex)
                out[f"{who}_{e}_happy"] = _render(f"{d}_{who}_{e}_happy", f, _centroid(d, f"{who}_{e}"))
            mlw = _line_w(P[f"{who}_mouth"], 5.5)
            draw, box, pv = laugh_mouth(d, who, mlw, ink_hex)
            out[f"{who}_mouth_laugh"] = _render_fn(f"{d}_{who}_mouth_laugh", draw, box, pv)
    if d == "buyer":
        for e in ("eye_l", "eye_r"):
            for s in EYE_LEVELS:
                out[f"{e}@{s:.2f}"] = _render(f"buyer_{e}@{s:.2f}", _tf(P[e], eye_warp(d, e, float(s))),
                                              _centroid(d, e))
        for k in range(MOUTH_LEVELS):
            lift = 16.0 * k / (MOUTH_LEVELS - 1)
            out[f"mouth@{k}"] = _render(f"buyer_mouth@{k}", _tf(P["mouth"], mouth_warp(d, "mouth", lift)),
                                        _centroid(d, "mouth"))
    if d == "child":
        for k in range(SQ_LEVELS):
            s = k / (SQ_LEVELS - 1)
            out[f"arms@{k}"] = _render(f"child_arms@{k}", _tf(P["arms"], squeeze_warp(s)), piv["arms"])
        for k in range(NW):
            out[f"hair@{k}"] = _render(f"child_hair@{k}", _tf(P["hair"], hair_warp(k / NW)), piv["hair"])
    return out


_SP: dict = {}


def sprites(d: str) -> dict:
    """All sprites of one drawing (disk cache in fit/cast/sprites/, written atomically, memory-mapped)."""
    if d in _SP:
        return _SP[d]
    from toon.stage.spritecache import _load, _save
    cdir = FITDIR / "sprites"
    cdir.mkdir(parents=True, exist_ok=True)
    key = _sprite_key(d)
    base = cdir / f"{d}_{key}"
    if Path(f"{base}.json").exists():
        try:
            _SP[d] = _load(base)
            return _SP[d]
        except Exception as e:  # noqa: BLE001
            print(f"cast: rebuilding sprites {d} ({e})", file=sys.stderr)
    obj = _build_sprites(d)
    _save(base, obj, d)
    for old in cdir.glob(f"{d}_*.json"):
        if old.stem != base.name:
            for npy in cdir.glob(f"{old.stem}_*.npy"):
                npy.unlink(missing_ok=True)
            old.unlink(missing_ok=True)
    _SP[d] = _load(base)
    return _SP[d]


def prewarm():
    """Build (or load) every cast sprite once, in the parent, before the renderer forks."""
    for d in SPECS:
        sprites(d)
    for d in SPECS:
        for n in SPECS[d]["order"]:
            _region_box(d, n)
    _eye_floor_cached("buyer", "eye_l")
    _eye_floor_cached("buyer", "eye_r")


@lru_cache(maxsize=8)
def _eye_floor_cached(d, e):
    return _eye_floor(d, e)


# ============================================================================ placing (affine chain, source px)

def _T(dx, dy):
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], float)


def _R(deg, about):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    px, py = about
    return _T(px, py) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ _T(-px, -py)


def _S(sx, sy, about):
    px, py = about
    return _T(px, py) @ np.diag([sx, sy, 1.0]) @ _T(-px, -py)


def _root(d, x, y, scale):
    px, py = SPECS[d]["pivot"]
    return _T(x, y) @ np.diag([scale * K, scale * K, 1.0]) @ _T(-px, -py)


def _place(sp: Sprite, M, q, z, tag, opacity=1.0) -> Placed:
    """q = the sprite's pivot in source px (where it was drawn); M maps source px -> world."""
    p = M @ np.array([q[0], q[1], 1.0])
    L = M[:2, :2] / K
    sx = math.hypot(L[0, 0], L[1, 0])
    rot = math.degrees(math.atan2(L[1, 0], L[0, 0]))
    sy = (L[0, 0] * L[1, 1] - L[0, 1] * L[1, 0]) / max(sx, 1e-9)
    return Placed(sp, float(p[0]), float(p[1]), z, rot, sx, sy, opacity, tag=tag)


def _pivot_src(d, sp: Sprite, name):
    """Source-px position of a sprite's pivot (inverse of Canvas.to_px)."""
    pv = SPECS[d]["pivots"].get(name)
    return pv if pv is not None else _centroid(d, name)


def _to_world(d, x, y, scale, q):
    p = _root(d, x, y, scale) @ np.array([q[0], q[1], 1.0])
    return (float(p[0]), float(p[1]))


def _bounds(d, x, y, scale):
    a = _to_world(d, x, y, scale, (0, 0))
    b = _to_world(d, x, y, scale, (SRC_W, SRC_H))
    return (a[0], a[1], b[0], b[1])


# ---------------------------------------------------------------------------- shared timing helpers

def _h01(i: int, seed: int) -> float:
    v = math.sin(i * 12.9898 + seed * 78.233) * 43758.5453
    return v - math.floor(v)


def _talk(t: float, seed: int, rate: float = 5.2) -> float:
    """Mouth openness 0..1 on a syllable rhythm with short pauses (smooth between syllables)."""
    u = t * rate
    i = math.floor(u)
    f = u - i

    def val(k):
        if _h01(k // 7, seed + 3) < 0.25 and k % 7 >= 5:   # a breath now and then
            return 0.0
        return 1.0 if _h01(k, seed) > 0.32 else 0.25
    a, b = val(i), val(i + 1)
    s = 0.5 - 0.5 * math.cos(math.pi * min(1.0, f / 0.45))
    return a + (b - a) * s


def _smooth(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


# ============================================================================ friends

PEOPLE = ("heavy", "woman", "cap")
FACE_C = {"heavy": (380.0, 1000.0), "woman": (925.0, 790.0), "cap": (1440.0, 1080.0)}
PHASE = {"heavy": 0.0, "woman": 2.1, "cap": 4.2}
SEED = {"heavy": 11, "woman": 23, "cap": 37}


def _friend_pose(who: str, mode: str, t: float):
    """Pose numbers for one friend (source px / degrees)."""
    ph = PHASE[who]
    tau = 2 * math.pi
    p = {"body": (0.0, 0.0, 0.0), "head": (0.0, 0.0, 0.0, 1.0), "arm": 0.0, "mouth": 1.0, "laugh": 0.0,
         "brow": (0.0, 0.0)}
    if mode == "complain":
        breath = 2.5 * math.sin(tau * 0.45 * t + ph)
        # talking jabs: a quick forward/down accent on the stressed syllables
        u = (t * 1.75 + ph / tau) % 1.0
        jab = math.exp(-((u - 0.12) / 0.07) ** 2)
        talk = _talk(t, SEED[who])
        p["mouth"] = 0.70 + 0.30 * talk
        if who == "heavy":
            rot = -1.5 + 2.2 * math.sin(tau * 0.8 * t + ph) + 1.2 * jab
            p["head"] = (0.0, 4.0 * jab + breath * 0.5, rot, 1.0)
            # pat the forehead: lift the hand off slowly, slap it back
            v = (t * 1.35) % 1.0
            lift = _smooth(v / 0.62) if v < 0.62 else max(0.0, 1.0 - (v - 0.62) / 0.09) - 0.15 * math.sin(
                min(1.0, max(0.0, (v - 0.71) / 0.2)) * math.pi)
            p["arm"] = -5.5 * lift + 0.85 * rot
        elif who == "woman":
            rot = 2.0 * math.sin(tau * 0.9 * t + ph) - 2.5 * jab
            p["head"] = (-3.0 * jab, 9.0 * jab + breath * 0.4, rot, 1.0)
            p["arm"] = 3.6 * math.sin(tau * 4.3 * t) * (0.55 + 0.45 * math.sin(tau * 0.7 * t) ** 2) + \
                2.0 * math.sin(tau * 0.9 * t + 1.0)
        else:
            rot = 4.5 * math.sin(tau * 1.6 * t + ph) * (0.6 + 0.4 * math.sin(tau * 0.35 * t) ** 2)
            p["head"] = (0.0, 3.0 * jab + breath * 0.4, rot, 1.0)
        p["body"] = (0.0, breath, 0.0)
    elif mode == "laugh":
        back = _smooth(t / 0.2)
        fast = math.sin(tau * 6.2 * t + ph)
        hop = abs(math.sin(tau * 3.1 * t + ph))
        lean = {"heavy": -6.5, "woman": 4.0, "cap": 6.5}[who]
        rot = back * lean + 1.8 * fast * back
        p["head"] = (0.0, -back * 24.0 - 9.0 * hop * back, rot, 1.0 - 0.035 * back)
        p["body"] = (0.0, -6.0 * hop * back + 3.0 * fast, 0.6 * fast * back)
        p["laugh"] = back
        p["mouth"] = 0.86 + 0.14 * hop
        p["brow"] = (-30.0 * back, 14.0 * back)          # (dy, out-of-frown degrees)
        if who == "heavy":
            p["arm"] = 0.85 * rot - 7.0 * back - 2.0 * hop
        elif who == "woman":
            p["arm"] = -4.0 * back + 4.5 * fast
    return p


def _friend_placed(who, mode, M0, t, z, tag, laugh_override=None):
    d = "friends"
    sp = sprites(d)
    pv = SPECS[d]["pivots"]
    p = _friend_pose(who, mode, t)
    bdx, bdy, brot = p["body"]
    Mb = M0 @ _T(bdx, bdy) @ _R(brot, pv[f"{who}_body"])
    hdx, hdy, hrot, hsy = p["head"]
    hp = pv[f"{who}_head"]
    Mh = Mb @ _T(hdx, hdy) @ _R(hrot, hp) @ _S(1.0, hsy, hp)
    out = []
    lg = p["laugh"] if laugh_override is None else laugh_override
    out.append(_place(sp[f"{who}_body"], Mb, pv[f"{who}_body"], z, f"{tag}:{who}:body"))
    head_items = [_place(sp[f"{who}_head"], Mh, hp, z, f"{tag}:{who}:face")]
    for e in ("eye_l", "eye_r"):
        name = f"{who}_{e}"
        c = _centroid(d, name)
        if lg > 0.5:
            head_items.append(_place(sp[f"{name}_happy"], Mh, c, z, f"{tag}:{who}:eye"))
        else:
            head_items.append(_place(sp[name], Mh, c, z, f"{tag}:{who}:eye"))
    mname = f"{who}_mouth"
    if lg > 0.5:
        x0, y0, x1, y1 = _region_box(d, mname)
        top = (0.5 * (x0 + x1), y0 + 0.02 * (y1 - y0) + 0.05 * 1.12 * (y1 - y0))
        Mm = Mh @ _S(1.0, p["mouth"], top)
        head_items.append(_place(sp[f"{mname}_laugh"], Mm, top, z, f"{tag}:{who}:mouth"))
    else:
        x0, y0, x1, y1 = _region_box(d, mname)
        c = _centroid(d, mname)
        top = (c[0], y0 + 0.15 * (y1 - y0))
        Mm = Mh @ _S(1.0, p["mouth"], top)
        head_items.append(_place(sp[mname], Mm, c, z, f"{tag}:{who}:mouth"))
    bdy_, bdeg = p["brow"]
    for e, sgn in (("brow_l", -1), ("brow_r", 1)):
        name = f"{who}_{e}"
        c = _centroid(d, name)
        Mbr = Mh @ _T(0, bdy_) @ _R(sgn * bdeg, c)
        head_items.append(_place(sp[name], Mbr, c, z, f"{tag}:{who}:brow"))
    out += head_items
    if f"{who}_arm" in sp:
        ap = pv[f"{who}_arm"]
        Ma = Mb @ _R(p["arm"], ap)
        out.append((f"{who}_arm", _place(sp[f"{who}_arm"], Ma, ap, z, f"{tag}:{who}:hand")))
    return out


def _glasses_placed(M0, mode, t, z, tag, tip):
    d = "friends"
    sp = sprites(d)
    pv = SPECS[d]["pivots"]
    tau = 2 * math.pi
    out = []
    shake_x = 0.0
    if mode == "laugh":
        back = _smooth(t / 0.15)
        shake_x = 4.0 * math.sin(tau * 7.3 * t) * back
    Mt = M0 @ _T(shake_x, 0.0)
    out.append(_place(sp["table"], Mt, pv["table"], z, f"{tag}:table"))
    for i, g in enumerate(("glass1", "glass2", "glass3")):
        gp = pv[g]
        dy, rot = 0.0, 0.0
        M = Mt
        if mode == "laugh":
            back = _smooth(t / 0.12)
            dy = -26.0 * abs(math.sin(tau * 3.4 * t + 1.7 * i)) * back
            rot = 3.0 * math.sin(tau * 5.1 * t + i) * back
            if g == "glass3" and tip > 0:
                x0, y0, x1, y1 = _region_box(d, g)
                corner = (x1 - 6, y1 - 8)
                M = Mt @ _R(34.0 * _smooth(tip), corner) @ _T(0, dy * (1 - tip))
                out.append(_place(sp[g], M, gp, z, f"{tag}:glass"))
                continue
        M = Mt @ _T(0, dy) @ _R(rot, gp)
        out.append(_place(sp[g], M, gp, z, f"{tag}:glass"))
    return out


def friends(mode: str = "complain", *, x: float = 0.0, y: float = 0.0, z: float = 0.0, scale: float = 1.0,
            t: float = 0.0, tag: str = "friends", table: bool = True, tip: float = 0.0) -> list[Placed]:
    """The three friends at their table. mode "complain" (S6, loops) or "laugh" (S10, t from the laugh start;
    tip 0..1 tips the right-hand glass over). (x, y) = the woman's face centre in world units; scale 1 = the
    drawing's 2336 px height -> 1500 units. Draw order: heavy man, woman, woman's hand, cap man, heavy man's
    hand, table, glasses (all at depth z; list order = draw order)."""
    M0 = _root("friends", x, y, scale)
    groups = {w: _friend_placed(w, mode, M0, t, z, tag) for w in PEOPLE}
    out = []

    def plain(w):
        return [q for q in groups[w] if not isinstance(q, tuple)]

    def arm(w):
        return [q[1] for q in groups[w] if isinstance(q, tuple)]
    out += plain("heavy") + plain("woman") + arm("woman") + plain("cap") + arm("heavy")
    if table:
        out += _glasses_placed(M0, mode, t, z, f"{tag}:prop", tip)
    return out


def friend(name: str, mode: str = "complain", *, x: float = 0.0, y: float = 0.0, z: float = 0.0,
           scale: float = 1.0, t: float = 0.0, tag: str = "friends", table: bool = False,
           tip: float = 0.0) -> list[Placed]:
    """One friend alone ("heavy", "woman", "cap"), same coordinates as friends() (the pivot stays the woman's
    face, so friend(...) parts land exactly where friends(...) puts them)."""
    M0 = _root("friends", x, y, scale)
    g = _friend_placed(name, mode, M0, t, z, tag)
    out = [q for q in g if not isinstance(q, tuple)] + [q[1] for q in g if isinstance(q, tuple)]
    if table:
        out += _glasses_placed(M0, mode, t, z, f"{tag}:prop", tip)
    return out


def friends_point(name: str, *, x: float = 0.0, y: float = 0.0, scale: float = 1.0) -> tuple[float, float]:
    """World position of a face centre ("heavy", "woman", "cap") or "table" / "glass1".."glass3"."""
    if name in FACE_C:
        return _to_world("friends", x, y, scale, FACE_C[name])
    return _to_world("friends", x, y, scale, SPECS["friends"]["pivots"][name])


def friends_bounds(*, x: float = 0.0, y: float = 0.0, scale: float = 1.0):
    return _bounds("friends", x, y, scale)


# ============================================================================ buyer

def _eye_sprite(sp, e, s):
    s = float(np.clip(s, EYE_LEVELS[0], EYE_LEVELS[-1]))
    k = float(EYE_LEVELS[int(np.argmin(np.abs(EYE_LEVELS - s)))])
    return sp[f"{e}@{k:.2f}"]


def buyer(state: str = "sceptical", *, x: float = 0.0, y: float = 0.0, z: float = 0.0, scale: float = 1.0,
          t: float = 0.0, k: float = 0.0, tag: str = "buyer") -> list[Placed]:
    """The buyer. state "sceptical": the box leans slowly toward his face (t seconds, settles by ~4 s) and his
    eyes narrow; "impressed": k 0..1 blends to both brows up, eyes wide, mouth corners up, a small nod.
    (x, y) = his face centre; the suit runs 400+ units below the drawing's bottom edge."""
    d = "buyer"
    sp = sprites(d)
    pv = SPECS[d]["pivots"]
    k = float(np.clip(k, 0, 1)) if state == "impressed" else 0.0
    M0 = _root(d, x, y, scale)
    tau = 2 * math.pi
    lean = 3.2 * _smooth(t / 4.0) + 0.25 * math.sin(tau * 0.4 * t)
    narrow = _smooth(t / 3.2)
    breath = 2.0 * math.sin(tau * 0.3 * t)
    eye_s = (1.0 - 0.2 * narrow) * (1 - k) + 1.32 * k
    nod = math.sin(math.pi * k) * (1.0 if k < 1 else 0.0)
    Mb = M0 @ _T(0, breath)
    hp = pv["head"]
    Mh = Mb @ _T(0, 10.0 * nod) @ _R(-0.8 * narrow * (1 - k) + 1.5 * nod, hp)
    out = [_place(sp["body"], Mb, pv["body"], z, f"{tag}:body"),
           _place(sp["head"], Mh, hp, z, f"{tag}:face")]
    for e in ("eye_l", "eye_r"):
        out.append(_place(_eye_sprite(sp, e, eye_s), Mh, _centroid(d, e), z, f"{tag}:eye"))
    mk = int(round(k * (MOUTH_LEVELS - 1)))
    out.append(_place(sp[f"mouth@{mk}"], Mh, _centroid(d, "mouth"), z, f"{tag}:mouth"))
    # brows: the raised (left) one twitches higher while sceptical; impressed lifts both, out of the frown
    for e, dy, deg in (("brow_l", -8.0 * narrow * (1 - k) - 26.0 * k, -3.0 * k),
                       ("brow_r", -46.0 * k, 5.0 * k)):
        c = _centroid(d, e)
        out.append(_place(sp[e], Mh @ _T(0, dy) @ _R(deg, c), c, z, f"{tag}:brow"))
    ap = pv["hand"]
    out.append(_place(sp["hand"], Mb @ _R(lean, ap), ap, z, f"{tag}:hand"))
    return out


BUYER_PTS = {"face": (1010.0, 800.0), "box": (330.0, 730.0), "hand": (250.0, 1250.0)}


def buyer_point(what: str = "face", *, x: float = 0.0, y: float = 0.0, scale: float = 1.0):
    return _to_world("buyer", x, y, scale, BUYER_PTS[what])


def buyer_bounds(*, x: float = 0.0, y: float = 0.0, scale: float = 1.0, extended: bool = True):
    b = _bounds("buyer", x, y, scale)
    if extended:
        b = (b[0], b[1], b[2], b[3] + 400.0 * scale)
    return b


# ============================================================================ child

def child(*, x: float = 0.0, y: float = 0.0, z: float = 0.0, scale: float = 1.0, t: float = 0.0,
          squeeze: float = 0.0, tag: str = "child") -> list[Placed]:
    """The child hugging the box: an idle of pure joy (bounce, rock, hair sway) at any t; squeeze 0..1 hugs
    harder (box and arms squash, head tilts into the box). (x, y) = his face centre."""
    d = "child"
    sp = sprites(d)
    pv = SPECS[d]["pivots"]
    s = float(np.clip(squeeze, 0, 1))
    tau = 2 * math.pi
    M0 = _root(d, x, y, scale)
    bounce = -11.0 * abs(math.sin(math.pi * 1.25 * t))
    rock = 1.0 * math.sin(tau * 0.62 * t)
    Mb = M0 @ _T(0, bounce) @ _R(rock, pv["body"])
    hp = pv["head"]
    tilt = 4.0 * s + 1.2 * math.sin(tau * 0.62 * t + 0.8)
    Mh = Mb @ _T(6.0 * s, 8.0 * s + 3.0 * abs(math.sin(math.pi * 1.25 * t + 0.4))) @ _R(tilt, hp)
    hk = int((t / 1.4 % 1.0) * NW) % NW
    sk = int(round(s * (SQ_LEVELS - 1)))
    return [_place(sp["body"], Mb, pv["body"], z, f"{tag}:body"),
            _place(sp["head"], Mh, hp, z, f"{tag}:face"),
            _place(sp[f"hair@{hk}"], Mh, pv["hair"], z, f"{tag}:hair"),
            _place(sp[f"arms@{sk}"], Mb, pv["arms"], z, f"{tag}:box")]


CHILD_PTS = {"face": (720.0, 800.0), "box": (1250.0, 1250.0)}


def child_point(what: str = "face", *, x: float = 0.0, y: float = 0.0, scale: float = 1.0):
    return _to_world("child", x, y, scale, CHILD_PTS[what])


def child_bounds(*, x: float = 0.0, y: float = 0.0, scale: float = 1.0):
    return _bounds("child", x, y, scale)


# ============================================================================ CLI

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "proofs"
    if cmd == "build":
        for d in sys.argv[2:] or list(SPECS):
            build_parts(d)
            sprites(d)
    elif cmd == "map":
        for d in sys.argv[2:] or list(SPECS):
            pm, names, _ = build_part_map(d)
            np.save(FITDIR / f"{d}_partmap_preview.npy", pm)
    elif cmd == "proofs":
        from toon.films.pet_rock import cast_proofs
        cast_proofs.main()
