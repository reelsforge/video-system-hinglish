"""Pet Rock sets, part A: the 1975 bar and the writer's desk, as layered, animated code data fitted from our own
two set paintings (films/pet-rock/refs/set_bar.png, set_desk.png).

    from toon.films.pet_rock import sets_a as sa
    placed = sa.bar(t, cam)                                   # the bar (fan, smoke, shaft, lamps, beer)
    placed = sa.bar(t, cam, table=False)                      # without its table: the friends' drawing goes there
    placed = sa.desk(t, cam, typing=1.0, paper=0.4)           # night desk: keys, carriage, paper feed
    placed += sa.paper_ball(k, seed=1)                        # a crumpled page thrown into the basket, k 0..1
    placed = sa.desk(t, cam, mode="sunset")                   # the last shot: the same set relit in code
    sa.ANCHORS["desk"]["lamp_pool"]                           # where the rock sits, world x, y, z + scale
    sa.FOCUS["bar"]["bar_top"]                                # named focus depths
    sa.safe_bounds("bar", zoom)["camera"]                     # camera-centre limits so no layer edge shows
    sa.prewarm()                                              # build every sprite once (before forking)

Method (the one proven in toon.films.gen_test.sets_fit, whose helpers are imported here):
1. Fit.  `toon.draw.fit.fit_image` turns each painting into flat fills, solid blacks, ink strokes and dots. The bar
   is fitted with a lower ink threshold (ink_L 22) so its dark teal ceiling, floor and mirror stay COLOURS instead
   of becoming solid black. Fitted twice: plain (to read the flat colour of every pixel), then with a PART MAP made
   from the ownership regions below, so fills are cut at layer borders and outlines go to the nearer layer.
2. Regions.  Each layer owns hand-placed polygons over the painting (optionally limited by palette colours or by
   the painting's own dark shadow pixels) and has an EXTENT: what it shows, what nearer layers hide, and travel
   beyond the painting's edges.
3. Completion.  Flat colours grow into hidden areas and ink lines (plank seams) are continued across them; beyond
   the painting edges layers are continued by shifted copies of their own records (the bar top along its own
   slope) or by mirrored copies (walls, floor, stool, rug, ceiling).
4. Life, deterministic in t: the fan's blades turn (6 drawings, the fitted blades rotated in their own
   foreshortened plane), lamps sway on their chains with an additive glow, smoke curls rise and fade, the window
   shaft breathes with dust motes, the beer's bubbles rise; at the desk the keys jitter, the carriage steps and
   returns, type bars flick, the page feeds with typed lines, a paper ball can be thrown, steam rises from the mug,
   dust drifts in the lamp light, and the lamp pool is a real light (fitted pool colours <-> unlit wood, plus glow).
5. Sunset.  mode="sunset" re-colours the SAME fitted records in code (night violet/cobalt shadows -> warm violet
   and rose), repaints the window sky as orange-to-salmon bands with a low sun behind the trees, and paints a long
   window-shaped light across the wall, desk and floor by re-drawing every layer with a lit palette inside it.

Units are toon.core's: 1 world unit = 1 output px at zoom 1 on z = 0; a 1520 x 2688 painting maps to the 1080 x 1920
frame at rest: world = (painting_px - centre) * K, K = 1920 / 2688.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import approximate_polygon

from toon.core import HEIGHT, WIDTH, Camera, Placed, Sprite
from toon.draw import fit as F
from toon.draw import ink
from toon.draw.svg import Canvas, rasterise
from toon.stage import lens
from toon.stage import spritecache as _sc
from toon.films.gen_test import sets_fit as sf
from toon.films.gen_test.sets_fit import (K, PCX, PCY, PH, PW, Built, LayerSpec, Own, SetSpec, _apply_ops,
                                          _draw_clipped, _flat_complete, _label, _layer_box, _line_complete,
                                          _reassign_contours, all_records, band, colour_ids, ellipse, empty_like,
                                          from_records, poly_mask, polys_bbox, polys_d, rasterise_fills,
                                          rasterise_ink, rect, records_in, wpos, xform)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
REFS = ROOT / "films" / "pet-rock" / "refs"
FIT = ROOT / "films" / "pet-rock" / "fit" / "sets_a"
CACHE = FIT / "cache"
OUT = ROOT / "films" / "pet-rock" / "out" / "sets_a"

INK_L = {"bar": 22.0, "desk": 34.0}
E = 260.0                      # travel beyond the painting edges (painting px) for edge-cut layers


def to_world(X, Y):
    return (np.asarray(X, float) - PCX) * K, (np.asarray(Y, float) - PCY) * K


# ============================================================================ edge extension ops

def edge_ops(sides: str, y0=-E, y1=PH + E, x0=-E, x1=PW + E, w=E) -> list:
    """Mirror copies of a layer's own records across the painting edges it is cut by (l, r, t, b)."""
    ops = []
    if "l" in sides:
        ops.append(("mirror_x", [rect(0, y0, w, y1)], 0.0, [rect(-w, y0, 0.5, y1)]))
    if "r" in sides:
        ops.append(("mirror_x", [rect(PW - w, y0, PW, y1)], float(PW), [rect(PW - 0.5, y0, PW + w, y1)]))
    if "t" in sides:
        ops.append(("mirror_y", [rect(x0, 0, x1, w)], 0.0, [rect(x0, -w, x1, 0.5)]))
    if "b" in sides:
        ops.append(("mirror_y", [rect(x0, PH - w, x1, PH)], float(PH), [rect(x0, PH - 0.5, x1, PH + w)]))
    return ops


def grow(poly, k=1.0, dx=0.0, dy=0.0):
    P = np.asarray(poly, float)
    c = P.mean(0)
    return [tuple(v) for v in c + (P - c) * k + [dx, dy]]


# ============================================================================ SET 1: the bar (set_bar.png)
B_TEAL, B_BROWN, B_BROWN2, B_DARKBR = "#204443", "#90391a", "#b44a1b", "#714027"
B_GREY, B_SHAFT, B_PANE, B_ORANGE = "#4f463e", "#8b7155", "#6e9a8f", "#fc931d"
B_TAN = "#8f4b25"
B_WALLS = (B_TEAL, B_BROWN, B_DARKBR, B_GREY)


def bar_edge_y(x):
    """Painting y of the far edge of the foreground bar top (its back outline) at painting x."""
    return 1937.0 - 0.145 * x


BAR_SLOPE = -0.145
LAMP_HOOK = {"lamp_1": (342.0, -300.0), "lamp_2": (607.0, 182.0), "lamp_3": (759.0, 542.0)}
LAMP_SHADE = {"lamp_1": (320.0, 600.0, 280.0, 120.0), "lamp_2": (600.0, 860.0, 150.0, 60.0),
              "lamp_3": (760.0, 1000.0, 95.0, 42.0)}       # glow centre x, y and radii (painting px)
FAN_C = np.array([1165.0, 315.0])                           # hub (rotation axis) in painting px
FAN_M = np.array([[311.0, 312.5], [-110.0, 77.5]]) / 330.0  # unit disc -> the blades' foreshortened plane
SHAFT = [(1212, 870), (1212, 1160), (842, 1470), (782, 1400)]
SMOKE_POLY = [(690, 280), (860, 280), (1000, 540), (1290, 600), (1290, 800), (1215, 1160), (1000, 1190),
              (790, 1130), (770, 900), (830, 700), (690, 560)]
EXTRA = {   # (set, layer) -> fn() -> extra Fill records drawn over the layer's fitted fills
    ("bar", "floor"): lambda: painted_fills("bar", [rect(640, 1500, 1530, 2000)], [(7.0, None)], owner=("floor",),
                                            min_area=300.0, close=3),
}
HAZE_CEIL = [(690, 280), (860, 280), (1000, 540), (1290, 600), (1290, 660), (1000, 690), (700, 715), (692, 548)]
GLASS = [(1048, 1668), (1281, 1668), (1272, 1760), (1250, 2046), (1085, 2048), (1062, 1760)]
STOOL = [(926, 2700), (924, 2560), (956, 2478), (1040, 2425), (1150, 2394), (1270, 2382), (1400, 2384),
         (1530, 2394), (1530, 2700)]


def _bar_spec() -> SetSpec:
    lamp1 = [(298, 290), (392, 290), (410, 340), (470, 368), (530, 410), (572, 470), (592, 540), (594, 612),
             (578, 652), (532, 674), (420, 692), (330, 698), (200, 692), (100, 674), (48, 642), (42, 580),
             (68, 490), (120, 418), (200, 370), (262, 340), (270, 296)]
    chain1 = band([(342, -20), (342, 230), (342, 300)], 24)
    lamp2 = [(588, 678), (628, 678), (652, 700), (657, 742), (702, 768), (737, 810), (748, 862), (737, 898),
             (690, 912), (600, 918), (510, 912), (458, 898), (450, 860), (468, 800), (518, 760), (562, 744),
             (566, 700)]
    chain2 = band([(607, 168), (607, 690)], 17)
    lamp3 = [(745, 888), (775, 888), (796, 924), (832, 950), (852, 990), (855, 1022), (830, 1038), (760, 1044),
             (690, 1038), (664, 1022), (666, 990), (688, 950), (724, 924)]
    chain3 = band([(759, 535), (759, 892)], 15)
    fan_body = [(1105, 32), (1278, 32), (1270, 108), (1206, 112), (1206, 222), (1262, 236), (1272, 290), (1296, 300),
                (1298, 350), (1258, 376), (1202, 384), (1198, 562), (1172, 562), (1168, 384), (1110, 372),
                (1080, 352), (1080, 300), (1100, 290), (1104, 236), (1162, 222), (1162, 112), (1108, 106)]
    blades = [band([(1112, 300), (965, 258), (818, 240)], 30, 32),
              band([(1235, 292), (1380, 226), (1504, 186)], 32, 36),
              band([(1122, 352), (1000, 386), (878, 412)], 30, 34),
              band([(1232, 350), (1340, 368), (1448, 402)], 30, 36)]
    cabinets = [(-10, 1470), (300, 1470), (395, 1420), (400, 1335), (525, 1335), (530, 1465), (645, 1478),
                (700, 1495), (700, 1560), (668, 1585), (665, 1965), (-10, 1965)]
    jukebox = [(555, 1548), (816, 1548), (816, 1250), (802, 1180), (762, 1120), (720, 1088), (690, 1088),
               (648, 1115), (600, 1170), (558, 1250)]
    shelves = [(-10, -10), (330, -10), (362, 140), (402, 200), (482, 300), (482, 1580), (-10, 1580)]
    lwall = [(482, 300), (692, 548), (700, 1580), (482, 1580)]
    ceiling = [(330, -10), (1530, -10), (1530, 642), (1000, 680), (700, 708), (692, 548), (402, 200), (362, 140)]
    chairs = [[(885, 1315), (1000, 1328), (1018, 1460), (1116, 1470), (1116, 1532), (1106, 1678), (893, 1678),
               (896, 1540), (914, 1460)],
              [(1024, 1364), (1140, 1358), (1148, 1292), (1282, 1292), (1292, 1358), (1332, 1374), (1326, 1422),
               (1300, 1442), (1300, 1490), (1282, 1622), (1256, 1658), (1108, 1658), (1114, 1620), (1134, 1490),
               (1130, 1442), (1028, 1422)],
              [(1344, 1316), (1430, 1312), (1492, 1328), (1488, 1420), (1466, 1500), (1462, 1704), (1440, 1712),
               (1400, 1596), (1372, 1720), (1338, 1720), (1330, 1600), (1296, 1642), (1264, 1684), (1242, 1684),
               (1252, 1560), (1242, 1500), (1258, 1478), (1318, 1478), (1344, 1420)]]
    floor = [(640, 1522), (1530, 1552), (1530, 2000), (640, 2000)]
    bar_top = [(-10, bar_edge_y(-10) - 9), (1530, bar_edge_y(1530) - 9), (1530, 2700), (-10, 2700)]
    owners = [
        ("stool", -330.0, Own([STOOL])),
        ("bar_top", -150.0, Own([bar_top, GLASS])),
        ("lamp_1", 200.0, [Own([lamp1], excl=B_WALLS + (B_BROWN2,)), Own([chain1], excl=B_WALLS)]),
        ("lamp_2", 380.0, [Own([lamp2], excl=B_WALLS + (B_BROWN2,)), Own([chain2], excl=B_WALLS)]),
        ("fan", 540.0, Own([fan_body], excl=(B_TEAL,))),
        ("fan_blades", 550.0, Own(blades, excl=(B_TEAL,))),
        ("cabinets", 400.0, Own([cabinets])),
        ("lamp_3", 470.0, [Own([lamp3], excl=B_WALLS + (B_BROWN2,)), Own([chain3], excl=B_WALLS)]),
        ("jukebox", 700.0, Own([jukebox])),
        ("shelves", 560.0, Own([shelves])),
        ("left_wall", 740.0, Own([lwall])),
        ("ceiling", 620.0, Own([ceiling])),
        ("table", 650.0, Own(chairs, excl=(B_TEAL, B_GREY, B_SHAFT))),
        ("floor", 760.0, Own([floor])),
        ("back_wall", 950.0, Own([rect(-10, -10, 1530, 2700)])),
    ]
    ye = lambda x: bar_edge_y(x) - 10.0  # noqa: E731
    bar_ext = [[(-900, ye(-900)), (1046, ye(1046)), (1046, 1660), (1290, 1660), (1290, ye(1290)),
                (PW + 720, ye(PW + 720)), (PW + 720, PH + E), (-900, PH + E)]]
    bar_ops = [("shift", [rect(0, 1600, 420, PH)], (-420.0, 420.0 * -BAR_SLOPE), 2, [rect(-900, 1500, 0.5, PH + 400)]),
               ("shift", [rect(1292, 1500, PW, PH)], (228.0, 228.0 * BAR_SLOPE), 3, [rect(PW - 0.5, 1300, PW + 720, PH + 400)]),
               ("mirror_y", [rect(-900, PH - 220, PW + 720, PH)], float(PH), [rect(-900, PH - 0.5, PW + 720, PH + E)])]
    stool_ext = [STOOL[:-1] + [(PW + E, 2400), (PW + E, PH + E), (926, PH + E)]]
    layers = [
        LayerSpec("back_wall", 950.0, ("back_wall",), [rect(430, 380, PW + E, 1760)], "flat", True,
                  edge_ops("r", 380, 1760), 1.0, open_edges="r"),
        LayerSpec("floor", 760.0, ("floor",), [rect(430, 1440, PW + E, 2200)], "flat", False,
                  edge_ops("r", 1440, 2200), 1.0, open_edges="r"),
        LayerSpec("ceiling", 620.0, ("ceiling",),
                  [[(240, -E), (PW + E, -E), (PW + E, 780), (700, 790), (640, 560), (340, 190), (240, -E)]], "flat",
                  True, edge_ops("tr", -E, 790, 200, PW + E), 1.0, open_edges="tr"),
        LayerSpec("left_wall", 740.0, ("left_wall",), [[(430, 230), (720, 520), (730, 1720), (430, 1720)]], "flat",
                  True, [], 1.0),
        LayerSpec("jukebox", 700.0, ("jukebox",), [jukebox], "flat", False, [], 1.0),
        LayerSpec("table", 650.0, ("table",), chairs, "flat", False, [], 1.0),
        LayerSpec("shelves", 560.0, ("shelves",),
                  [[(-E, -E), (340, -E), (372, 130), (420, 196), (530, 320), (530, 1720), (-E, 1720)]], "flat", True,
                  edge_ops("lt", -E, 1720, -E, 540), 1.0, open_edges="lt"),
        LayerSpec("fan_blades", 550.0, ("fan_blades",), blades, "flat", False, [], 1.0),
        LayerSpec("fan", 540.0, ("fan",), [fan_body], "none", False, [], 1.5),
        LayerSpec("lamp_3", 470.0, ("lamp_3",), [lamp3, chain3], "flat", False, [], 1.5),
        LayerSpec("cabinets", 400.0, ("cabinets",), [[(-E, 1300), (540, 1300), (722, 1478), (722, 2000), (-E, 2000)]],
                  "flat", True, edge_ops("l", 1300, 2000), 1.0, open_edges="l"),
        LayerSpec("lamp_2", 380.0, ("lamp_2",), [lamp2, chain2], "flat", False, [], 1.5),
        LayerSpec("lamp_1", 200.0, ("lamp_1",), [lamp1, band([(342, -E), (342, 300)], 24)], "flat", False,
                  [("mirror_y", [rect(300, 0, 384, 230)], 0.0, [rect(300, -230, 384, 0.5)]),
                   ("shift", [rect(300, -230, 384, 0)], (0.0, -228.0), 1, [rect(300, -E, 384, -229)])], 1.5,
                  open_edges="t"),
        LayerSpec("bar_top", -150.0, ("bar_top",), bar_ext, "flat", True, bar_ops, 3.0, open_edges="lrb"),
        LayerSpec("stool", -330.0, ("stool",), stool_ext, "flat", False, edge_ops("rb", 2300, PH + E, 900, PW + E),
                  1.0, open_edges="rb"),
    ]
    return SetSpec("bar", "set_bar.png", owners, layers, None)


# ============================================================================ SET 2: the desk (set_desk.png)
D_WALL, D_RED, D_WOOD, D_CREAM, D_CORK = "#71457d", "#993c33", "#9b3c1a", "#eeb88e", "#c36938"
D_POOL, D_SKY, D_ORANGE, D_WOOD2, D_TAN = "#fda627", "#0220a2", "#da7720", "#b6461c", "#e49a5d"
D_CHAIR, D_SHADE, D_OLIVE, D_OLIVE2, D_INK = "#e25622", "#fedb71", "#775a29", "#916f2b", "#1c1219"
D_SHADOW_PX = ("#1d1319",)
D_TOP_SCALE = 3.6              # desk top sprite px per painting px: crisp at 5x zoom (5 * K * ... ~ 3.57)
PAPER = [(166, 1040), (456, 1000), (506, 1160), (505, 1198), (200, 1214)]
CARRIAGE = [(18, 1360), (26, 1290), (62, 1214), (98, 1196), (100, 1150), (146, 1128), (176, 1146), (200, 1180),
            (380, 1170), (490, 1130), (500, 1102), (552, 1098), (580, 1128), (612, 1140), (624, 1205), (565, 1214),
            (470, 1200), (300, 1222), (205, 1238), (160, 1262), (140, 1300), (108, 1352), (60, 1380), (30, 1380)]
KEYS = [(240, 1378), (600, 1338), (642, 1358), (648, 1440), (600, 1472), (560, 1480), (340, 1504), (250, 1502), (234, 1450)]
TYPEWRITER = [(96, 1290), (150, 1240), (587, 1236), (612, 1300), (640, 1380), (672, 1480), (668, 1536), (620, 1556),
              (400, 1590), (270, 1604), (205, 1585), (150, 1520), (100, 1420)]
LAMP = [(1010, 760), (1040, 768), (1050, 800), (1075, 832), (1100, 826), (1120, 852), (1108, 880), (1074, 900),
        (1076, 960), (1082, 1030), (1075, 1068), (1010, 1072), (900, 1068), (820, 1040), (784, 1000), (788, 960),
        (830, 900), (900, 850), (960, 810), (990, 775)]
LAMP_ARM = [band([(1094, 852), (1296, 1028)], 26), band([(1296, 1028), (1198, 1240)], 26),
            ellipse(1094, 852, 30, 30), ellipse(1296, 1028, 32, 32), ellipse(1198, 1236, 30, 30)]
LAMP_BASE = [(1046, 1300), (1080, 1266), (1150, 1252), (1180, 1252), (1240, 1262), (1300, 1288), (1312, 1330),
             (1300, 1362), (1200, 1370), (1058, 1364)]
MUG = [(1244, 1330), (1300, 1302), (1392, 1308), (1404, 1356), (1446, 1356), (1462, 1420), (1450, 1472),
       (1402, 1500), (1384, 1522), (1300, 1532), (1252, 1512)]
DESK_TOP = [(-10, 1322), (560, 1264), (1060, 1252), (1530, 1368), (1530, 1704), (1250, 1714), (130, 1914),
            (88, 1850), (-10, 1600)]
DRAWERS = [(98, 1838), (1250, 1690), (1530, 1650), (1530, 2072), (1350, 2052), (1000, 2092), (532, 2282),
           (522, 2334), (98, 2344)]
CHAIR = [(538, 1740), (620, 1698), (800, 1686), (1000, 1696), (1182, 1676), (1228, 1718), (1204, 1850),
         (1144, 1960), (1104, 2180), (1146, 2642), (1100, 2656), (1040, 2424), (702, 2444), (664, 2694),
         (588, 2694), (600, 2444), (562, 2484), (488, 2484), (498, 2232), (504, 2080), (538, 1990), (538, 1900)]
BASKET = [(-10, 2010), (60, 1992), (150, 1996), (252, 2058), (302, 2118), (322, 2172), (302, 2262), (264, 2602),
          (222, 2644), (60, 2650), (20, 2604), (-10, 2500)]
BALL_A = ellipse(332, 2474, 74, 58, 40)
BALL_B = ellipse(220, 2568, 72, 60, 40)
RUG = [(1144, 2156), (1530, 2116), (1530, 2700), (1288, 2700), (1184, 2330)]
CURTAIN = [(734, -10), (956, -10), (956, 1252), (870, 1258), (790, 1254), (734, 1100)]
PANES = [rect(1038, -10, 1472, 393), rect(1038, 454, 1472, 946)]


def _desk_spec() -> SetSpec:
    shadow = dict(excl=(D_WALL,), excl_px=D_SHADOW_PX)
    owners = [
        ("chair", -260.0, Own([CHAIR], **shadow)),
        ("ball_a", -175.0, Own([BALL_A], excl=(D_WALL,))),
        ("wastebasket", -170.0, Own([BASKET, BALL_B], **shadow)),
        ("rug", -90.0, Own([RUG], **shadow)),
        ("mug", -8.0, Own([MUG], excl=(D_WALL,))),
        ("keys", 18.0, Own([KEYS], incl=(D_CREAM, D_TAN, D_POOL, D_SHADE))),
        ("carriage", 17.0, Own([CARRIAGE], excl=(D_WALL,))),
        ("paper", 22.0, Own([PAPER], excl=(D_WALL,))),
        ("typewriter", 20.0, Own([TYPEWRITER], excl=(D_WALL, D_WOOD, D_POOL))),
        ("lamp", 45.0, [Own([LAMP], excl=(D_WALL, D_SKY, D_RED)), Own(LAMP_ARM, excl=(D_WALL, D_SKY, D_RED, D_WOOD)),
                         Own([LAMP_BASE], excl=(D_WALL, D_WOOD, D_WOOD2))]),
        ("drawers", -30.0, Own([DRAWERS], excl=(D_WALL,))),
        ("desk_top", 0.0, Own([DESK_TOP], excl=(D_WALL,))),
        ("sky", 3000.0, Own(PANES)),
        ("curtain", 320.0, Own([CURTAIN], excl=(D_WALL,))),
        ("floor", 140.0, Own([rect(-10, 1960, 1530, 2700)])),
        ("wall", 360.0, Own([rect(-10, -10, 1530, 2700)])),
    ]
    paper_ext = [[(160, 1030), (462, 995), (520, 1220), (560, 1470), (180, 1470), (196, 1220)]]
    car_ext = [CARRIAGE]
    tw_ext = [TYPEWRITER, rect(20, 1238, 640, 1330)]
    top_ext = [DESK_TOP[:4] + [(PW + E, 1380), (PW + E, 1710)] + DESK_TOP[4:]]
    layers = [
        LayerSpec("sky", 3000.0, ("sky",), [rect(860, -E, PW + E, 1100)], "flat", False, edge_ops("tr", -E, 1100, 860, PW + E),
                  0.6, open_edges="tr"),
        LayerSpec("wall", 360.0, ("wall",), [rect(-E, -E, PW + E, 2350)], "flat", True, edge_ops("ltr", -E, 2350, -E, PW + E),
                  1.0, open_edges="ltr"),
        LayerSpec("curtain", 320.0, ("curtain",), [[(726, -E), (964, -E), (964, 1262), (726, 1262)]], "flat", True,
                  edge_ops("t", -E, 0, 700, 1000), 1.0, open_edges="t"),
        LayerSpec("floor", 140.0, ("floor",), [rect(-E, 1880, PW + E, PH + E)], "flat", False,
                  edge_ops("lrb", 1880, PH + E, -E, PW + E), 1.0, open_edges="lrb"),
        LayerSpec("lamp", 45.0, ("lamp",), [LAMP, *LAMP_ARM, LAMP_BASE], "flat", False, [], 1.6),
        LayerSpec("paper", 22.0, ("paper",), paper_ext, "flat", True, [], 2.4),
        LayerSpec("typewriter", 20.0, ("typewriter",), tw_ext, "flat", True, [], 2.0),
        LayerSpec("keys", 18.0, ("keys",), [KEYS], "none", False, [], 2.4),
        LayerSpec("carriage", 17.0, ("carriage",), car_ext, "flat", True, [], 2.0),
        LayerSpec("desk_top", 0.0, ("desk_top",), top_ext, "flat", True,
                  edge_ops("r", 1240, 1760, 0, 0, 200), D_TOP_SCALE, open_edges="r"),
        LayerSpec("mug", -8.0, ("mug",), [MUG], "flat", False, [], 2.4),
        LayerSpec("drawers", -30.0, ("drawers",), [DRAWERS[:2] + [(PW + E, 1640), (PW + E, 2080)] + DRAWERS[3:]],
                  "flat", True, edge_ops("r", 1600, 2100, 0, 0, 200), 2.0, open_edges="r"),
        LayerSpec("rug", -90.0, ("rug",), [RUG[:2] + [(PW + E, 2110), (PW + E, PH + E), (1288, PH + E)] + RUG[4:]],
                  "flat", False, edge_ops("rb", 2100, PH + E, 1100, PW + E), 1.2, open_edges="rb"),
        LayerSpec("wastebasket", -170.0, ("wastebasket", "ball_a"), [[(-E, 1980)] + BASKET[1:-1] + [(-E, 2660)], BALL_B, BALL_A],
                  "flat", False, [("mirror_x", [rect(0, 1980, 150, 2660)], 0.0, [rect(-150, 1980, 0.5, 2660)])], 1.4,
                  open_edges="l"),
        LayerSpec("chair", -260.0, ("chair",), [CHAIR[:13] + [(664, PH + E), (588, PH + E)] + CHAIR[15:]], "flat", False,
                  edge_ops("b", 2400, PH + E, 400, 1200), 1.2, open_edges="b"),
    ]
    return SetSpec("desk", "set_desk.png", owners, layers, None)


SPECS: dict[str, SetSpec] = {"bar": _bar_spec(), "desk": _desk_spec()}


# ============================================================================ fitting with layer parts

def _img(S: str) -> Path:
    return REFS / SPECS[S].image


def _atomic_save_fit(f: F.Fitted, p: Path):
    tmp = p.with_name(p.name + f".tmp{os.getpid()}.json")
    F.save(f, tmp)
    os.replace(tmp, p)


def _fit_cached(S: str, tag: str, part_map=None, names=None, rank=None) -> F.Fitted:
    FIT.mkdir(parents=True, exist_ok=True)
    path = _img(S)
    h = hashlib.sha1(path.read_bytes()).hexdigest()[:12] + f"_ink{int(INK_L[S])}"
    if part_map is not None:
        h += "_" + hashlib.sha1(part_map.tobytes() + json.dumps([names, rank], sort_keys=True).encode()).hexdigest()[:12]
    p = FIT / f"{path.stem}.{tag}.{h}.fit.json"
    if p.exists():
        return F.load(p)
    f = F.fit_image(path, part_map=part_map, part_names=names, part_rank=rank, ink_L=INK_L[S], verbose=False)
    _atomic_save_fit(f, p)
    if tag == "parts":   # stale part fits of this set
        for q in FIT.glob(f"{path.stem}.parts.*.fit.json"):
            if q != p:
                q.unlink(missing_ok=True)
    return F.load(p)


@lru_cache(maxsize=None)
def plain_fit(S: str) -> F.Fitted:
    return _fit_cached(S, "plain")


@lru_cache(maxsize=None)
def label_raster(S: str):
    f = plain_fit(S)
    ids = colour_ids(f)
    lbl = rasterise_fills(f.fills, (PH, PW), ids=ids)
    if (lbl < 0).any():
        lbl = F._fill_from_nearest(lbl, lbl < 0)
    return lbl, ids


@lru_cache(maxsize=None)
def _painting_lab(S: str):
    from PIL import Image
    a = np.asarray(Image.open(_img(S)).convert("RGB"))
    a = cv2.medianBlur(a, 5)
    return F._lab(a.astype(np.float32))


def _painting_near(S: str, cols, de: float = 16.0) -> np.ndarray:
    lab = _painting_lab(S)
    out = np.zeros(lab.shape[:2], bool)
    for c in cols:
        cl = F._lab(F._rgb(c)[None, None, :].astype(np.float32))[0, 0]
        out |= np.linalg.norm(lab - cl, axis=-1) < de
    return out


@lru_cache(maxsize=None)
def owner_map(S: str):
    """Part id per painting pixel (sets_fit.owner_map, for this module's sets)."""
    spec = SPECS[S]
    lbl, ids = label_raster(S)
    pm = np.zeros((PH, PW), np.int32)
    names, zs = {}, {}
    inkm = rasterise_ink(plain_fit(S), (PH, PW))
    for k, (pname, z, owns) in enumerate(spec.owners):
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
                m &= ~_painting_near(S, o.excl_px)
            if o.excl or o.incl or o.excl_px:
                g = m.copy()
                for _ in range(4):
                    g = ndi.binary_dilation(g, iterations=2) & poly & (inkm | g)
                m |= g
            pm[m] = pid
    if (pm == 0).any():
        pm = F._fill_from_nearest(pm, pm == 0)
    return pm, names, zs


@lru_cache(maxsize=None)
def part_fit(S: str) -> F.Fitted:
    pm, names, zs = owner_map(S)
    order = sorted(zs, key=lambda n: -zs[n])
    rank = {n: i for i, n in enumerate(order)}
    f = _fit_cached(S, "parts", pm, {int(k): v for k, v in names.items()}, rank)
    _reassign_contours(f, pm, names, zs)
    if S in SHADOW_L:
        f.blacks = f.blacks + shadow_blacks(S)
    return f


SHADOW_L = {"desk": 17.0}   # sets whose ink threshold swallowed dark painted shadows


def shadow_blacks(S: str, min_area: int = 900):
    """Dark painted shadows the ink threshold turned solid black: where the fit renders black but the painting is
    a dark colour (Lab L above SHADOW_L), trace the region per owner and give it the painting's median colour.
    Drawn after the fit's blacks, so true lines (painting really black there) stay black."""
    from PIL import Image
    lab_f = _plain_render_lab(S)
    lab_p = _painting_lab(S)
    dark_fit = lab_f[..., 0] < 12.0
    m = dark_fit & (lab_p[..., 0] > SHADOW_L[S])
    m = ndi.binary_opening(m, iterations=2)
    m = ndi.binary_closing(m, iterations=2) & dark_fit
    rgb = cv2.medianBlur(np.asarray(Image.open(_img(S)).convert("RGB")), 5)
    pm, names, _ = owner_map(S)
    out = []
    for k, nm in names.items():
        mk = m & (pm == k)
        lab_, n = ndi.label(mk)
        if not n:
            continue
        areas = ndi.sum(mk, lab_, np.arange(1, n + 1))
        for i in np.nonzero(areas >= min_area)[0]:
            comp = lab_ == (i + 1)
            sl = ndi.find_objects(comp.astype(np.int32))[0]
            y0, y1 = max(0, sl[0].start - 2), min(PH, sl[0].stop + 2)
            x0, x1 = max(0, sl[1].start - 2), min(PW, sl[1].stop + 2)
            rings = F._rings_from_mask(comp[y0:y1, x0:x1], x0, y0, sigma=1.2, tol=0.7)
            if rings:
                out.append(F.Black(_hex(np.median(rgb[comp], axis=0)), rings, nm, float(areas[i])))
    return out


@lru_cache(maxsize=None)
def _plain_render_lab(S: str):
    img = F.render(plain_fit(S), 1.0)[..., :3].astype(np.float32)
    return F._lab(img)


def painted_fills(S: str, polys, levels, owner=None, min_area=60.0, close=5, max_chroma=None, ink_L=24.0, excl=(),
                  base="fit"):
    """Colour the fit's palette merged away, recovered as code fills: painting pixels inside `polys` (and, if
    given, owned by part `owner`) that are lighter than the plain fit by more than dL, traced into rings.
    levels: [(dL, colour or None = the pixels' median colour)], drawn in order (faint first)."""
    from PIL import Image
    lab_p = _painting_lab(S)
    lab_f = _plain_render_lab(S)
    region = poly_mask(polys)
    if owner is not None:
        pm, names, _ = owner_map(S)
        region &= np.isin(pm, [k for k, v in names.items() if v in owner])
    if excl:
        region &= ~poly_mask(excl)
    inkm = F.ink_pixels(np.asarray(Image.open(_img(S)).convert("RGB")).astype(float), ink_L)
    region &= ~ndi.binary_dilation(inkm, iterations=1)
    if base == "fit":
        dL = lab_p[..., 0] - lab_f[..., 0]
    else:   # thin translucent marks (smoke): lighter than the painting's own local median
        L8 = np.clip(lab_p[..., 0] * 2.55, 0, 255).astype(np.uint8)
        dL = lab_p[..., 0] - cv2.medianBlur(L8, 61).astype(np.float32) / 2.55
    if max_chroma is not None:
        region &= np.hypot(lab_p[..., 1], lab_p[..., 2]) < max_chroma
    rgb = np.asarray(Image.open(_img(S)).convert("RGB"))
    out = []
    for i, (th, col) in enumerate(levels):
        m = region & (dL > th)
        m = ndi.binary_closing(m, iterations=close) & region if close else m
        m = ndi.binary_opening(m, iterations=1)
        lab_, n = ndi.label(m)
        if not n:
            continue
        areas = ndi.sum(m, lab_, np.arange(1, n + 1))
        keep = np.isin(lab_, 1 + np.nonzero(areas >= min_area)[0])
        if not keep.any():
            continue
        c = col or _hex(np.median(rgb[keep], axis=0))
        sl = ndi.find_objects(keep.astype(np.int32))[0]
        y0, y1 = max(0, sl[0].start - 2), min(PH, sl[0].stop + 2)
        x0, x1 = max(0, sl[1].start - 2), min(PW, sl[1].stop + 2)
        rings = F._rings_from_mask(keep[y0:y1, x0:x1], x0, y0, sigma=1.6, tol=0.8)
        if rings:
            out.append(F.Fill(c, rings, 10 ** 6 + i, "painted", float(keep.sum())))
    return out



def tone_clean(S: str, owner: str, region, cuts, smooth=7.0, min_area=2500.0, tick_len=12.0, base_color=None):
    """Replace an owner's blotchy fitted tones inside `region` with clean shapes: the painting's lightness (hatch
    ink removed, nearest-filled under nearer parts, blurred) cut at `cuts` into levels; the most common level
    becomes one flat base shape, the others smooth-edged shapes in their median painting colour.
    Returns (overlay Black records, region mask) - drawn after the fit's blacks, under its strokes."""
    from PIL import Image
    rgb = np.asarray(Image.open(_img(S)).convert("RGB"))
    lab = _painting_lab(S)
    pm, names, _ = owner_map(S)
    if isinstance(region[0][0], (int, float)):
        region = [region]
    oid = [k for k, v in names.items() if v == owner][0]
    Rm = poly_mask(region)
    own = Rm & (pm == oid)
    dark = F.ink_pixels(rgb.astype(float), 12.0)
    inkm = ndi.binary_dilation(dark & ~ndi.binary_opening(dark, iterations=5), iterations=1)   # thin lines only
    good = own & ~inkm
    idx = ndi.distance_transform_edt(~good, return_indices=True)[1]
    Lf = lab[..., 0][idx[0], idx[1]]
    Lf = cv2.GaussianBlur(Lf.astype(np.float32), (0, 0), 3.0)
    lev = np.digitize(Lf, cuts)
    counts = [int((good & (lev == i)).sum()) for i in range(len(cuts) + 1)]
    base = int(np.argmax(counts))
    out = []
    y0, y1 = np.nonzero(Rm.any(1))[0][[0, -1]]
    x0, x1 = np.nonzero(Rm.any(0))[0][[0, -1]]
    y0, x0 = max(0, y0 - 3), max(0, x0 - 3)
    y1, x1 = min(PH, y1 + 4), min(PW, x1 + 4)

    def rings(m):
        return F._rings_from_mask(m[y0:y1, x0:x1], x0, y0, sigma=3.0, tol=0.8)

    def colour(m):
        sel = m & good
        return _hex(np.median(rgb[sel], axis=0)) if sel.sum() > 50 else None

    out.append(F.Black(base_color or colour(lev == base) or "#71457d", rings(Rm), owner, float(Rm.sum())))
    for i in sorted([i for i in range(len(cuts) + 1) if i != base], key=lambda i: abs(i - base)):
        m = (cv2.GaussianBlur((lev == i).astype(np.float32), (0, 0), smooth) > 0.5) & Rm
        lab_, n = ndi.label(m)
        if not n:
            continue
        areas = ndi.sum(m, lab_, np.arange(1, n + 1))
        m = np.isin(lab_, 1 + np.nonzero(areas >= min_area)[0])
        m = ndi.binary_fill_holes(m)
        c = colour(m)
        if base_color and i < base and c:   # explicit base: darker levels keep its hue, the painting's depth
            c = _mix(base_color, c, 0.92)
        if c and m.any():
            out.append(F.Black(c, rings(m), owner, float(m.sum())))
    return out, Rm


CLEAN = {   # (set, layer) -> (owner, region(s), lightness cuts[, smooth, min_area, tick_len, base colour])
    ("bar", "back_wall"): [("back_wall", [(693, 713), (1000, 690), (1197, 672), (1197, 1200), (1100, 1290),
                                           (1100, 1545), (693, 1545)], [21.0], 9.0, 4000.0, 12.0, "#7a402a")],
    ("bar", "ceiling"): [("ceiling", [[(700, 574), (1300, 501), (1300, 606), (700, 662)],
                                      [(690, 300), (1300, 300), (1300, 457), (700, 537)]], [13.0], 6.0, 3000.0, 12.0,
                          B_TEAL),
                         ("ceiling", [(700, 664), (1300, 608), (1300, 657), (700, 711)], [], 4.0, 3000.0, 12.0,
                          B_BROWN)],
    ("desk", "floor"): [("floor", rect(-10, 1958, 1530, 2700), [14.0, 24.5], 7.0, 2500.0, 12.0, D_WALL)],
    ("desk", "wall"): [("wall", [(790, 1036), (1530, 1032), (1530, 1300), (790, 1300)], [15.0, 23.5], 7.0, 2500.0,
                        12.0, D_WALL)],
}
def _planks(x0, x1, ytop, y1, step=27.0, seed=5, color="#231c13"):
    """Board seams and a little grain drawn in code over a cleaned wall (vertical, slightly wavering)."""
    rng = np.random.default_rng(seed)
    out = []
    x = x0 + step * 0.4
    while x < x1:
        ya = ytop(x) + 4
        ys = np.linspace(ya, y1, 12)
        xs = x + np.cumsum(rng.normal(0, 0.5, len(ys)))
        w = rng.uniform(1.8, 2.6)
        out.append(F.Stroke(color, np.c_[xs, ys].tolist(), [w * rng.uniform(0.7, 1.1) for _ in ys], False, "planks"))
        for _ in range(3):   # grain dashes inside the board
            gy = rng.uniform(ya + 20, y1 - 60)
            gx = x + rng.uniform(6, step - 6)
            L_ = rng.uniform(25, 70)
            out.append(F.Stroke(color, [[gx, gy], [gx + rng.normal(0, 1), gy + L_ / 2], [gx + rng.normal(0, 1.5), gy + L_]],
                                [0.8, 1.4, 0.7], False, "planks"))
        x += step * rng.uniform(0.85, 1.15)
    return out


PLANKS = {("bar", "back_wall"): lambda: _planks(706.0, 1190.0, lambda x: 712.0 - (x - 700.0) * 40.0 / 495.0, 1545.0)}
SMOOTH = {("desk", "desk_top"): 5.0, ("desk", "drawers"): 5.0}   # re-smooth rings (stair-stepped completion edges)


def _resmooth(rings, sigma):
    out = []
    for r in rings:
        xy = np.asarray(r, float)
        if len(xy) > 12:
            s_ = min(sigma, len(xy) / 10)
            xy = np.stack([ndi.gaussian_filter1d(xy[:, 0], s_, mode="wrap"),
                           ndi.gaussian_filter1d(xy[:, 1], s_, mode="wrap")], 1)
            xy = approximate_polygon(np.vstack([xy, xy[:1]]), 0.5)[:-1]
        out.append(xy.tolist() if hasattr(xy, "tolist") else xy)
    return out


def build_layer(S: str, L: LayerSpec) -> Built:
    f = part_fit(S)
    pm, names, zs = owner_map(S)
    t0 = time.perf_counter()
    draw = L.draw or (L.name,)
    sub = f.select(set(draw))
    if (S, L.name) in EXTRA:
        sub = replace(sub, fills=sub.fills + EXTRA[(S, L.name)]())
    if L.drop:
        sub = from_records(sub, [r for r in all_records(sub) if getattr(r, "color", "") not in L.drop])
    if (S, L.name) in CLEAN:
        ov, Rm = [], np.zeros((PH, PW), bool)
        for ent in CLEAN[(S, L.name)]:
            o, m = tone_clean(S, *ent)
            ov += o
            Rm |= m

        def inside(x, y):
            xi, yi = int(np.clip(x, 0, PW - 1)), int(np.clip(y, 0, PH - 1))
            return bool(Rm[yi, xi])
        strokes = [st for st in sub.strokes                 # keep hatch ticks (thin), drop specks and blots
                   if not ((st.length < 12.0 or float(np.mean(st.widths)) > 4.6)
                           and inside(*np.asarray(st.pts, float).mean(0)))]
        dots = [d for d in sub.dots if not inside(d.x, d.y)]
        sub = replace(sub, blacks=sub.blacks + ov, strokes=strokes + PLANKS.get((S, L.name), lambda: [])(), dots=dots)
    ext = L.extent
    ids = dict(colour_ids(f))
    for r in sub.fills:
        ids.setdefault(r.color, len(ids))
    cols = {v: k for k, v in ids.items()}
    nearer = np.isin(pm, [k for k, v in names.items() if zs[v] < L.z and v not in draw])
    Eext = poly_mask(ext) if ext else np.ones((PH, PW), bool)
    info = {}
    clip = [ext] if ext else []
    if L.complete == "flat":
        lbl = rasterise_fills(sub.fills, (PH, PW), ids=ids)
        lbl[~Eext] = -1
        D = lbl >= 0
        R = Eext & nearer & ~D
        comp = _flat_complete(sub.fills, R, lbl, cols, 0, 0)
        if (S, L.name) in SMOOTH:
            sg = SMOOTH[(S, L.name)]
            comp = [replace(r, rings=_resmooth(r.rings, sg)) for r in comp]
            sub = replace(sub, blacks=[replace(b, rings=_resmooth(b.rings, sg)) for b in sub.blacks])
        info["completed_px"] = int(R.sum())
        extra = _line_complete(sub, R | (Eext & nearer), D | rasterise_ink(sub, (PH, PW)), 0, 0) if L.lines else []
        info["lines_added"] = len(extra)
        cf = empty_like(f)
        cf.fills = comp
        body = replace(sub, strokes=sub.strokes + extra)
        ext_chunks = _apply_ops([(cf, clip), (body, clip)], L.ops, f)
        chunks = [(cf, clip)] + ext_chunks + [(body, clip)]
    else:
        chunks = _apply_ops([(sub, clip)], L.ops, f) + [(sub, clip)]
    b = Built(L, chunks, _layer_box(L, chunks), info)
    b.info["build_s"] = round(time.perf_counter() - t0, 2)
    return b


@lru_cache(maxsize=None)
def built(S: str) -> dict:
    return {L.name: build_layer(S, L) for L in SPECS[S].layers}


def spec_of(S: str, layer: str) -> LayerSpec:
    return next(L for L in SPECS[S].layers if L.name == layer)


# ============================================================================ sprite cache (disk, atomic, fork-safe)

_MEM: dict = {}
_SRC_H = hashlib.sha1(Path(__file__).read_bytes()).hexdigest()[:10]


def _cached(key: tuple, build):
    """Memory + disk cache of a Sprite builder under films/pet-rock/fit/sets_a/cache (spritecache's atomic
    .npy + premultiplied mip format, memory-mapped by every forked render worker)."""
    if key in _MEM:
        return _MEM[key]
    CACHE.mkdir(parents=True, exist_ok=True)
    k = repr(key)
    h = hashlib.sha1(f"{k}|{_SRC_H}".encode()).hexdigest()[:16]
    qual = "_".join(str(x) for x in key[:2])
    base = CACHE / f"{qual}_{h}"
    if Path(f"{base}.json").exists():
        try:
            _MEM[key] = _sc._load(base)
            return _MEM[key]
        except Exception:
            pass
    obj = build()
    try:
        _sc._prune(CACHE, qual, k, keep=base.name)
        _sc._save(base, obj, k)
        obj = _sc._load(base)
    except OSError:
        pass
    _MEM[key] = obj
    return obj


# ============================================================================ looks: night / sunset recolouring

def _hex(c):
    return "#%02x%02x%02x" % tuple(int(round(max(0, min(255, v)))) for v in c)


def _mix(a, b, t):
    A, B = F._rgb(a).astype(float), F._rgb(b).astype(float)
    return _hex(A + (B - A) * t)


# night -> sunset: shadow palette (the room lit only by the sky) and lit palette (inside the window light)
SUNSET_SHADOW = {D_WALL: "#87506f", D_RED: "#9c4239", D_WOOD: "#a4472b", D_WOOD2: "#b9542d", D_CORK: "#c6703f",
                 D_CREAM: "#efb593", D_TAN: "#e19663", D_ORANGE: "#cf7536", D_CHAIR: "#d4593a", D_OLIVE: "#7d5a37",
                 D_OLIVE2: "#966f3f", D_POOL: "#a4472b", D_SHADE: "#a8784a", D_SKY: "#f29a6a"}
SUNSET_LIT = {D_WALL: "#e3936f", D_RED: "#d9663f", D_WOOD: "#d9763a", D_WOOD2: "#ea8b42", D_CORK: "#f19b59",
              D_CREAM: "#ffd8a6", D_TAN: "#ffbe7a", D_ORANGE: "#f7a147", D_CHAIR: "#f57f43", D_OLIVE: "#a98140",
              D_OLIVE2: "#c4994c", D_POOL: "#d9763a", D_SHADE: "#d29a5c", D_SKY: "#ffc98a"}
LAMP_OFF = {D_POOL: D_WOOD, D_SHADE: "#b58a52"}       # night, lamp off: the pool's wood unlit, the shade dim


def _shift_dark(c: str, to: str, k: float) -> str:
    """Inks and solid blacks: keep their darkness, take a little of the new light's hue."""
    return _mix(c, to, k)


def look_fn(mode: str, which: str = "shadow", lamp_off: bool = False):
    """Colour map hex -> hex for a look. which: 'shadow' (the base palette) or 'lit' (inside the sun light)."""
    if mode == "night":
        if not lamp_off:
            return None
        return lambda c: LAMP_OFF.get(c, c)
    table = SUNSET_SHADOW if which == "shadow" else SUNSET_LIT
    dark_to = "#4a1c2c" if which == "shadow" else "#6a2a24"

    def fn(c):
        if c in table:
            return table[c]
        L = F._lab(F._rgb(c)[None, None, :].astype(np.float32))[0, 0, 0]
        if L < 40:
            return _shift_dark(c, dark_to, 0.22 if which == "shadow" else 0.3)
        # an unlisted mid colour: nudge it the same way as its nearest listed colour
        near = min(table, key=lambda k: float(np.sum((F._rgb(k).astype(float) - F._rgb(c).astype(float)) ** 2)))
        d = F._rgb(table[near]).astype(float) - F._rgb(near).astype(float)
        return _hex(F._rgb(c).astype(float) + d)
    return fn


# the low sun's light through the window: two sash panes thrown long across the wall, desk and floor
SUN_LIGHT = [
    # on the wall beside the window (over the curtain and the cork board's right edge)
    [(1030, 470), (560, 560), (530, 900), (1030, 780)],
    [(1030, 820), (522, 950), (500, 1180), (1030, 1060)],
    # across the desk top, the two panes thrown long toward the front-left
    [(1150, 1300), (1530, 1350), (1000, 1720), (560, 1790)],
    [(1530, 1380), (1530, 1460), (1180, 1700), (1060, 1712)],
    # on the floor and the rug
    [(1180, 2030), (1530, 2010), (1530, 2240), (880, 2600), (640, 2620)],
]


def _recolor(f: F.Fitted, cmap) -> F.Fitted:
    if cmap is None:
        return f
    out = empty_like(f)
    out.fills = [replace(r, color=cmap(r.color)) for r in f.fills]
    out.blacks = [replace(r, color=cmap(r.color)) for r in f.blacks]
    out.strokes = [replace(r, color=cmap(r.color)) for r in f.strokes]
    out.dots = [replace(r, color=cmap(r.color)) for r in f.dots]
    out.meta = dict(f.meta)
    return out


def _draw_chunks(cv, chunks, warp=None, cmap=None):
    for f, clips in chunks:
        g = xform(f, warp) if warp is not None else f
        g = _recolor(g, cmap)
        cl = [[np.asarray(warp(np.asarray(p, float))) for p in c] for c in clips] if warp is not None else clips
        _draw_clipped(cv, g, cl)


# ============================================================================ layer sprites

ANIM: dict = {}   # (set, layer) -> {"warp": fn(state) -> point map, "pivot": painting px, "states": n, "box_pad": px}


def _render_layer(S, layer, state, mode, lamp_off, region):
    b = built(S)[layer]
    hook = ANIM.get((S, layer), {})
    warp = hook["warp"](state) if (state and "warp" in hook) else None
    pivot = hook.get("pivot", (PCX, PCY))
    box = b.box
    if "box_pad" in hook:
        p = hook["box_pad"]
        box = (box[0] - p, box[1] - p, box[2] + p, box[3] + p)
    if region is not None:
        box = (max(box[0], region[0]), max(box[1], region[1]), min(box[2], region[2]), min(box[3], region[3]))
    box = (math.floor(box[0]), math.floor(box[1]), math.ceil(box[2]), math.ceil(box[3]))
    s = b.spec.scale
    cv = Canvas(box, scale=s, pad=4.0)
    if layer == "sky" and mode == "sunset":
        _sunset_sky(cv, b)
    else:
        _draw_chunks(cv, b.chunks, warp, look_fn(mode, "shadow", lamp_off))
        if mode == "sunset":
            with cv.clipped(polys_d(SUN_LIGHT)):
                _draw_chunks(cv, b.chunks, warp, look_fn(mode, "lit"))
    rgba = rasterise(cv.svg(), use_cache=False)
    return Sprite(f"{S}_{layer}_{state}_{mode}", rgba, cv.to_px(*pivot), s / K)


def sprite(S: str, layer: str, state: int = 0, mode: str = "night", lamp_off: bool = False, region=None) -> Sprite:
    return _cached((S, layer, int(state), mode, bool(lamp_off), region),
                   lambda: _render_layer(S, layer, state, mode, lamp_off, region))


def _place(S, layer, state=0, mode="night", dx=0.0, dy=0.0, z=None, tag=None, lamp_off=False, region=None, **kw):
    L = spec_of(S, layer)
    hook = ANIM.get((S, layer), {})
    sp = sprite(S, layer, state, mode, lamp_off, region)
    x, y = wpos(*hook.get("pivot", (PCX, PCY)))
    return Placed(sp, x + dx, y + dy, L.z if z is None else z, tag=tag or f"set:{S}:{layer}", **kw)


# ============================================================================ procedural helpers (numpy sprites)

def _soft_sprite(name, polys, color, alpha, blur_px, ppu=0.5, pivot=(PCX, PCY), pad=None, gradient=None) -> Sprite:
    """A soft-edged shape in painting coordinates (rasterised small, blurred): glows, the light shaft, shadows.
    gradient: optional fn(X, Y painting px arrays) -> 0..1 multiplier."""
    pad = pad if pad is not None else 3 * blur_px
    x0, y0, x1, y1 = polys_bbox(polys)
    x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
    s = ppu * K                                  # sprite px per painting px
    W_, H_ = max(2, int((x1 - x0) * s)), max(2, int((y1 - y0) * s))
    m = np.zeros((H_, W_), np.float32)
    for p in polys:
        P = np.round((np.asarray(p, float) - [x0, y0]) * s * 16).astype(np.int32)
        cv2.fillPoly(m, [P], 1.0, lineType=cv2.LINE_AA, shift=4)
    if blur_px > 0:
        m = cv2.GaussianBlur(m, (0, 0), blur_px * s)
    if gradient is not None:
        yy, xx = np.mgrid[0:H_, 0:W_].astype(np.float32)
        m *= gradient(xx / s + x0, yy / s + y0).astype(np.float32)
    rgba = np.zeros((H_, W_, 4), np.uint8)
    rgba[..., :3] = color
    rgba[..., 3] = np.clip(m * alpha * 255, 0, 255).astype(np.uint8)
    return Sprite(name, rgba, ((pivot[0] - x0) * s, (pivot[1] - y0) * s), ppu)


def _dot_sprite(name, r_px, color, soft=0.6, ppu=4.0, ring=False) -> Sprite:
    R = int(math.ceil(r_px * ppu * 2.2)) + 2
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32) / ppu
    d = np.sqrt(xx * xx + yy * yy)
    if ring:   # a bubble: thin bright rim, faint body, a highlight
        a = np.clip(1.0 - np.abs(d - r_px) / 0.5, 0, 1) * 0.9 + np.clip(1 - d / r_px, 0, 1) * 0.18
        a += np.clip(1.0 - np.hypot(xx + r_px * 0.35, yy + r_px * 0.35) / (r_px * 0.3), 0, 1)
    else:
        a = np.clip((r_px - d) / max(soft, 1e-3) + 0.5, 0, 1) if soft < 1.5 else np.exp(-(d / r_px) ** 2 * 2.0)
    rgba = np.zeros(d.shape + (4,), np.uint8)
    rgba[..., :3] = color
    rgba[..., 3] = np.clip(a * 255, 0, 255).astype(np.uint8)
    return Sprite(name, rgba, (R, R), ppu)


def _hash01(*a) -> float:
    return int(hashlib.md5(repr(a).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


# ============================================================================ bar: life

FAN_STATES = 6
SMOKE_OP = 0.55


def fan_warp(state: int):
    """The fitted blades turned by state * 15 deg in their own (foreshortened) plane about the hub."""
    th = math.radians(90.0 / FAN_STATES * state)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    A = FAN_M @ R @ np.linalg.inv(FAN_M)

    def fn(P):
        P = np.asarray(P, float)
        return (P - FAN_C) @ A.T + FAN_C
    return fn


ANIM[("bar", "fan_blades")] = {"warp": fan_warp, "states": FAN_STATES, "box_pad": 140.0}
for _nm, _hk in LAMP_HOOK.items():
    ANIM[("bar", _nm)] = {"pivot": _hk}

SMOKE_SHAPES = 3


def _smoke_sprite(k: int) -> Sprite:
    """One curl of cigarette smoke: two soft wandering ribbons (ink kit), blurred, cool grey."""
    rng = np.random.default_rng(40 + k)
    H = 520.0
    ys = np.linspace(0, -H, 14)
    xs = 26.0 * np.sin(ys / (70.0 + 12 * k) + k) + 0.06 * ys * (1 if k % 2 else -1)
    pts = np.c_[xs, ys]
    cv = Canvas((-140, -H - 40, 140, 40), scale=0.5, pad=0)
    cv.fill(ink.stroke(pts, 16.0, rng, taper=(0.35, 0.5), swell=0.6, wobble=4.0), "#c9d3cc", 0.55)
    pts2 = pts + [14.0, -30.0]
    cv.fill(ink.stroke(pts2[3:], 7.0, rng, taper=(0.4, 0.6), swell=0.7, wobble=5.0), "#e3e8e2", 0.5)
    rgba = rasterise(cv.svg(), use_cache=False).astype(np.float32)
    rgba[..., 3] = cv2.GaussianBlur(rgba[..., 3], (0, 0), 3.0)
    sp = Sprite(f"bar_smoke_{k}", np.clip(rgba, 0, 255).astype(np.uint8), cv.to_px(0.0, 0.0), 0.5 / K)
    return sp


def smoke_sprite(k: int) -> Sprite:
    return _cached(("bar", "smoke", k), lambda: _smoke_sprite(k))


def _shaft_grad(X, Y, slats=0.45, fall=0.7):
    """Light along the shaft: strongest at the window, fading down-left; the blind's slats cut it into faint
    stripes that blur out with distance from the window."""
    s = np.clip((1212.0 - X) / 420.0, 0.0, 1.0)
    ytop = 870.0 + 530.0 * (1212.0 - X) / 430.0
    ybot = 1160.0 + 310.0 * (1212.0 - X) / 370.0
    w = (Y - ytop) / np.maximum(ybot - ytop, 1.0)
    stripe = 0.5 + 0.5 * np.cos(2 * np.pi * w * 9.0)
    near = (1.0 - s) ** 1.6
    return (1.0 - fall * s) * (1.0 - slats * stripe * near)


HAZE_N = 4


def _haze_sprite(k: int) -> Sprite:
    """One rising ribbon of smoke haze: a wide, faint, blurred body with a thin lighter core, curling."""
    rng = np.random.default_rng(70 + k)
    H = 560.0
    ys = np.linspace(0.0, -H, 60)
    ph = rng.uniform(0, 2 * np.pi)
    lam = 95.0 + 25.0 * k
    amp = 22.0 + 18.0 * (ys / -H) ** 1.2 * (1.5 + k % 2)
    xs = amp * np.sin(ys / lam + ph) + (0.10 if k % 2 else -0.12) * ys
    ppu = 0.6
    s = ppu * K
    pad = 90.0
    x0, x1 = xs.min() - pad, xs.max() + pad
    y0, y1 = -H - pad, pad
    W_, H_ = int((x1 - x0) * s), int((y1 - y0) * s)
    P = np.c_[(xs - x0) * s, (ys - y0) * s]
    body = np.zeros((H_, W_), np.float32)
    core = np.zeros((H_, W_), np.float32)
    for i in range(len(P) - 1):     # the body widens and thins out as it rises
        u = i / (len(P) - 1)
        a, b = tuple(np.round(P[i] * 16).astype(int)), tuple(np.round(P[i + 1] * 16).astype(int))
        cv2.line(body, a, b, float(np.sin(np.pi * min(1.0, u * 1.4 + 0.08)) ** 0.7), int(max(2, (22 + 46 * u) * s)),
                 cv2.LINE_AA, 4)
        cv2.line(core, a, b, float(1.0 - u) ** 0.8, int(max(1, (9 + 6 * u) * s)), cv2.LINE_AA, 4)
    body = cv2.GaussianBlur(body, (0, 0), 16 * s)
    core = cv2.GaussianBlur(core, (0, 0), 5.0 * s)
    ab, ac = np.clip(body * 0.72, 0, 1), np.clip(core * 0.2, 0, 1)
    a = 1 - (1 - ab) * (1 - ac)
    cb, cc = np.array([186, 190, 182], np.float32), np.array([228, 230, 222], np.float32)
    col = (cb * ab[..., None] * (1 - ac[..., None]) + cc * ac[..., None]) / np.maximum(a[..., None], 1e-4)
    rgba = np.dstack([np.clip(col, 0, 255), a * 255]).astype(np.uint8)
    return Sprite(f"bar_haze_{k}", rgba, ((0 - x0) * s, (0 - y0) * s), ppu)


def haze_sprite(k: int) -> Sprite:
    return _cached(("bar", "haze", k), lambda: _haze_sprite(k))


def _haze(t: float, rest: bool) -> list[Placed]:
    """Smoke haze: ribbons rise from the room into the light shaft, curl, swell and fade (at rest: frozen)."""
    out = []
    for k in range(HAZE_N):
        per = 9.0 + 1.3 * k
        u = ((t if not rest else 0.0) / per + k / HAZE_N + 0.13) % 1.0
        X0 = 880.0 + 95.0 * k + 30.0 * math.sin(2 * math.pi * (u * 0.8 + 0.3 * k))
        Y0 = 1180.0 - 70.0 * (k % 2)
        X, Y = X0 - 110.0 * u, Y0 - 520.0 * u
        op = math.sin(math.pi * u) ** 1.3
        sc = 0.8 + 0.55 * u
        x, y = wpos(X, Y)
        out.append(Placed(haze_sprite(k), x, y, 600.0 - 8 * k, rotation=-6.0 * u + 5.0 * math.sin(2 * math.pi * u + k),
                          scale_x=sc * (1 if k % 2 else -1), scale_y=sc, opacity=op, tag="fx:bar:smoke"))
    return out


def glow_sprite(S: str, name: str) -> Sprite:
    def build():
        if S == "bar" and name in LAMP_SHADE:
            cx, cy, rx, ry = LAMP_SHADE[name]
            g = lambda X, Y: np.exp(-(((X - cx) / (rx * 1.6)) ** 2 + ((Y - cy) / (ry * 2.6)) ** 2))  # noqa: E731
            return _soft_sprite(f"bar_glow_{name}", [ellipse(cx, cy, rx * 1.9, ry * 3.0)], (255, 176, 70), 0.42,
                                30.0, 0.35, LAMP_HOOK[name], gradient=g)
        if name == "shaft":       # the "add" glow
            return _soft_sprite("bar_shaft", [SHAFT], (255, 214, 150), 0.26, 16.0, 0.5, gradient=_shaft_grad)
        if name == "shaft_wash":  # normal-blend pale haze the light lights up
            return _soft_sprite("bar_shaft_wash", [SHAFT], (226, 205, 168), 0.30, 22.0, 0.5,
                                gradient=lambda X, Y: _shaft_grad(X, Y, slats=0.3, fall=0.55))
        if name == "shaft_core":  # a narrower brighter band down the middle of the beam
            core = [(1212, 930), (1212, 1090), (836, 1430), (800, 1395)]
            return _soft_sprite("bar_shaft_core", [core], (240, 222, 186), 0.22, 30.0, 0.5,
                                gradient=lambda X, Y: _shaft_grad(X, Y, slats=0.5, fall=0.8))
        if name == "pool":     # the desk lamp's pool of light, from the fitted pool shape
            f = part_fit("desk").select({"desk_top"})
            pool = [r.rings[0] for r in f.fills if r.color == D_POOL and r.area > 2000]
            return _soft_sprite("desk_pool_glow", pool, (255, 190, 90), 0.30, 26.0, 0.35)
        if name == "cone":
            cone = [[(790, 1000), (1075, 1066), (1250, 1640), (700, 1860), (300, 1820)]]
            g = lambda X, Y: np.clip(1.15 - (Y - 1040.0) / 900.0, 0.0, 1.0)  # noqa: E731
            return _soft_sprite("desk_cone", cone, (255, 214, 140), 0.16, 40.0, 0.3, gradient=g)
        if name == "bulb":
            return _soft_sprite("desk_bulb", [ellipse(930, 1025, 150, 52)], (255, 224, 150), 0.55, 34.0, 0.35)
        raise KeyError(name)
    return _cached((S, "glow", name), build)


@lru_cache(maxsize=None)
def mote_sprite(S: str) -> Sprite:
    return _dot_sprite(f"{S}_mote", 1.6, (255, 236, 190), soft=2.0, ppu=3.0)


@lru_cache(maxsize=None)
def bubble_sprite() -> Sprite:
    return _dot_sprite("bar_bubble", 2.6, (255, 246, 214), ring=True, ppu=6.0)


def _motes(S, t, poly, n, z0, z1, seed, speed=(6.0, -4.0), size=(0.7, 1.4), op=0.85) -> list[Placed]:
    """Dust motes drifting slowly inside a painting-px polygon, twinkling as they turn in the light."""
    x0, y0, x1, y1 = polys_bbox([poly])
    P = np.asarray(poly, np.float32)
    out = []
    sp = mote_sprite(S)
    for i in range(n):
        u, v, w = _hash01(seed, i, 0), _hash01(seed, i, 1), _hash01(seed, i, 2)
        X = x0 + ((u * (x1 - x0) + speed[0] * t * (0.5 + w) + 9 * math.sin(t * 0.7 + 6 * w)) % (x1 - x0))
        Y = y0 + ((v * (y1 - y0) + speed[1] * t * (0.5 + u) + 7 * math.sin(t * 0.9 + 5 * u)) % (y1 - y0))
        if cv2.pointPolygonTest(P, (float(X), float(Y)), True) < 6:
            continue
        tw = 0.5 + 0.5 * math.sin(t * (1.3 + 2.0 * w) + 10 * v)
        x, y = wpos(X, Y)
        s = size[0] + (size[1] - size[0]) * w
        out.append(Placed(sp, x, y, z0 + (z1 - z0) * v, scale_x=s, scale_y=s, opacity=op * tw ** 1.5, blend="add",
                          tag=f"fx:{S}:mote"))
    return out


def bar(t: float, cam: Camera | None = None, *, bar_top: bool = True, table: bool = True, stool: bool = True,
        rest: bool = False) -> list[Placed]:
    """The bar at time t (s). rest=True: the painting's own arrangement, no life (for measuring).
    bar_top / table / stool: show those layers (the friends are a separate drawing with their own table)."""
    S = "bar"
    out: list[Placed] = []
    out.append(_place(S, "back_wall"))
    br = 0.9 if rest else 0.8 + 0.16 * math.sin(2 * math.pi * t / 5.3) + 0.05 * math.sin(2 * math.pi * t / 1.7)
    out.append(Placed(glow_sprite(S, "shaft_wash"), 0.0, 0.0, 946.0, opacity=min(1.0, br + 0.1), tag="fx:bar:shaft_wash"))
    out.append(Placed(glow_sprite(S, "shaft_core"), 0.0, 0.0, 944.0, opacity=br, tag="fx:bar:shaft_core"))
    out.append(Placed(glow_sprite(S, "shaft"), 0.0, 0.0, 940.0, opacity=br, blend="add", tag="fx:bar:shaft"))
    if not rest:
        out += _motes(S, t, SHAFT, 70, 900.0, 930.0, 11, speed=(-7.0, -3.0), op=0.9)
    out.append(_place(S, "floor"))
    out.append(_place(S, "left_wall"))
    out.append(_place(S, "jukebox"))
    if table:
        out.append(_place(S, "table"))
    out.append(_place(S, "ceiling"))
    out += _haze(t, rest)
    out.append(_place(S, "shelves"))
    st = 0 if rest else int(t * 12.0) % FAN_STATES       # on twos: a quarter turn every half second
    out.append(_place(S, "fan_blades", state=st))
    out.append(_place(S, "fan"))
    for nm, per, amp, ph in (("lamp_3", 3.7, 0.9, 0.4), ("lamp_2", 4.3, 0.7, 1.9), ("lamp_1", 5.1, 0.45, 3.1)):
        rot = 0.0 if rest else amp * math.sin(2 * math.pi * t / per + ph) + 0.15 * math.sin(2 * math.pi * t / 1.3 + ph)
        if nm == "lamp_1":
            out.append(_place(S, "cabinets"))
        out.append(_place(S, nm, rotation=rot, tag=f"prop:bar:{nm}"))
        if not rest:
            fl = 0.88 + 0.08 * math.sin(2 * math.pi * t / 2.9 + ph) + 0.04 * math.sin(2 * math.pi * t * 3.1 + ph)
            hx, hy = wpos(*LAMP_HOOK[nm])
            out.append(Placed(glow_sprite(S, nm), hx, hy, spec_of(S, nm).z - 2.0, rotation=rot, opacity=fl,
                              blend="add", tag=f"fx:bar:{nm}_glow"))
    if bar_top:
        out.append(_place(S, "bar_top"))
        if not rest:
            out += _bubbles(t)
    if stool:
        out.append(_place(S, "stool"))
    return cull(out, cam)


GLASS_BODY = [(1092, 1792), (1252, 1792), (1236, 2010), (1104, 2010)]


def _bubbles(t) -> list[Placed]:
    out = []
    sp = bubble_sprite()
    for i in range(16):
        u, v = _hash01("bub", i, 0), _hash01("bub", i, 1)
        per = 2.2 + 2.0 * v
        ph = ((t + u * per) / per) % 1.0
        X = 1112 + 120 * u + 4 * math.sin(2 * math.pi * (ph * 2 + v))
        Y = 2000 - 210 * ph
        x, y = wpos(X, Y)
        s = 0.6 + 0.7 * ph * (0.5 + v)
        out.append(Placed(sp, x, y, -151.0, scale_x=s, scale_y=s, opacity=0.9 * min(1.0, ph * 6, (1 - ph) * 8),
                          tag="fx:bar:bubble"))
    return out


# ============================================================================ desk: life

KEY_STATES = 6
CW, LH, LINE_CHARS, ROWS = 8.0, 22.0, 22, 10     # typed text: char width, line height (painting px)
STRIKE = (387.0, 1194.0)                           # where the type bars hit the platen
C0 = 17.6                                          # the painted carriage sits with 17.6 characters typed on the line
KEY_RATE = 9.0                                     # keystrokes per second at typing = 1


@lru_cache(maxsize=None)
def key_centres() -> np.ndarray:
    f = part_fit("desk").select({"keys"})
    cs = []
    for r in f.fills:
        if r.color in (D_CREAM, D_TAN, D_SHADE) and 120 < r.area < 3000:
            P = np.asarray(r.rings[0], float)
            cs.append(P.mean(0))
    return np.array(cs) if cs else np.zeros((0, 2))


def key_warp(state: int):
    """A key (or two) pressed: its cap and rim sink 6 px."""
    C = key_centres()
    if not len(C):
        return lambda P: np.asarray(P, float)
    rng = np.random.default_rng(state * 31 + 7)
    pick = C[rng.choice(len(C), size=min(2, len(C)), replace=False)]

    def fn(P):
        P = np.asarray(P, float).copy()
        for c in pick:
            m = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) < 15.0
            P[m] += [0.0, 6.0]
        return P
    return fn


ANIM[("desk", "keys")] = {"warp": key_warp, "states": KEY_STATES, "box_pad": 8.0}


def _keystrokes(t: float, typing: float):
    """Deterministic keystrokes: (total so far, struck this frame?, index). typing scales the rate."""
    if typing <= 0:
        return 0, False, -1
    j = int(t * KEY_RATE)
    hits = [_hash01("key", i) < 0.25 + 0.7 * typing for i in range(j + 1)]
    n = sum(hits)
    struck = hits[-1] and (t * KEY_RATE - j) < 0.5
    return n, struck, j


def _text_row(k: int, n: int) -> Sprite:
    """Typed row k with its first n characters (numpy, 3 px per painting px)."""
    s = 3.0
    W_, H_ = int(LINE_CHARS * CW * s) + 8, int(9 * s)
    a = np.zeros((H_, W_), np.float32)
    rng = np.random.default_rng(1000 + k)
    words = rng.integers(2, 8, 12)
    pos, gaps = 0, set()
    for w in words:
        pos += int(w)
        gaps.add(pos)
        pos += 1
    for i in range(min(n, LINE_CHARS)):
        if i in gaps or (k % 4 == 3 and i > LINE_CHARS - 6):
            continue
        hgt = rng.uniform(4.0, 6.5)
        x0 = int((i * CW + 1.2) * s)
        y1 = int(8 * s)
        a[int(y1 - hgt * s):y1, x0:x0 + int(CW * 0.62 * s)] = rng.uniform(0.55, 0.9)
    a = cv2.GaussianBlur(a, (0, 0), 0.6)
    rgba = np.zeros((H_, W_, 4), np.uint8)
    rgba[..., :3] = (40, 26, 30)
    rgba[..., 3] = np.clip(a * 255, 0, 255).astype(np.uint8)
    return Sprite(f"desk_text_{k}_{n}", rgba, (0.0, 8 * s), s / K)


@lru_cache(maxsize=None)
def text_row(k: int, n: int) -> Sprite:
    return _text_row(k, n)


def _typebar(k: int) -> Sprite:
    """One type bar flung up from the basket to the platen (ink kit)."""
    rng = np.random.default_rng(k)
    bx = STRIKE[0] - 60 + 40 * k
    cv = Canvas((STRIKE[0] - 90, STRIKE[1] - 10, STRIKE[0] + 90, 1345), scale=3.0, pad=2)
    pts = [(bx, 1336.0), ((bx + STRIKE[0]) / 2 + 4, 1290.0), (STRIKE[0], STRIKE[1] + 4)]
    cv.fill(ink.stroke(pts, 5.0, rng, taper=(0.1, 0.1), swell=0.1, wobble=0.2), "#1c1219")
    cv.fill(ink.stroke(pts, 2.2, rng, taper=(0.2, 0.2), swell=0.1, wobble=0.1), "#d9c8a0")
    rgba = rasterise(cv.svg(), use_cache=False)
    return Sprite(f"desk_typebar_{k}", rgba, cv.to_px(PCX, PCY), 3.0 / K)


def typebar_sprite(k: int) -> Sprite:
    return _cached(("desk", "typebar", k), lambda: _typebar(k))


def _steam(k: int) -> Sprite:
    rng = np.random.default_rng(70 + k)
    H = 260.0
    ys = np.linspace(0, -H, 10)
    xs = 12.0 * np.sin(ys / 38.0 + 1.7 * k) * (1 + ys / -H)
    cv = Canvas((-70, -H - 20, 70, 20), scale=1.0, pad=0)
    cv.fill(ink.stroke(np.c_[xs, ys], 9.0, rng, taper=(0.3, 0.6), swell=0.5, wobble=2.5), "#fff4e6", 0.7)
    rgba = rasterise(cv.svg(), use_cache=False).astype(np.float32)
    rgba[..., 3] = cv2.GaussianBlur(rgba[..., 3], (0, 0), 2.5)
    return Sprite(f"desk_steam_{k}", np.clip(rgba, 0, 255).astype(np.uint8), cv.to_px(0.0, 0.0), 1.0 / K)


def steam_sprite(k: int) -> Sprite:
    return _cached(("desk", "steam", k), lambda: _steam(k))


def _sunset_sky(cv: Canvas, b: Built):
    """The window sky repainted: orange to salmon bands, a low sun, the fitted trees in warm dark silhouette."""
    x0, y0, x1, y1 = -E, -E, PW + E, 1100
    bands = [(-E, "#dc5f3c"), (60, "#e5713f"), (200, "#ee8646"), (360, "#f49a52"), (520, "#f7ad62"),
             (660, "#f8bd74"), (780, "#f6c386"), (880, "#f3b39a")]
    for i, (yb, col) in enumerate(bands):
        ye = bands[i + 1][0] if i + 1 < len(bands) else y1
        wav = [(x, yb + 6 * math.sin(x / 90.0 + i)) for x in np.linspace(x0, x1, 40)]
        cv.fill(ink.path_d(wav + [(x1, ye + 8), (x0, ye + 8)]), col)
    for j, (yy, ln) in enumerate(((300, 300), (470, 220), (640, 340), (730, 180))):   # salmon cloud streaks
        xs = 1040 + 140 * ((j * 0.37) % 1.0)
        cv.fill(ink.path_d(ink.blob([(xs, yy), (xs + ln, yy - 6), (xs + ln + 30, yy + 4), (xs + ln, yy + 12),
                                     (xs, yy + 10)], np.random.default_rng(j), 1.2, 2.0, 30.0)), "#f19a8c", 0.85)
    cv.fill(ink.path_d(ellipse(1280, 812, 112, 112, 64)), "#fbd08c", 0.55)
    cv.fill(ink.path_d(ellipse(1280, 812, 70, 70, 64)), "#ffe6a6")
    for g, clips in b.chunks:
        trees = from_records(g, [r for r in all_records(g) if getattr(r, "color", "") != D_SKY])
        _draw_clipped(cv, _recolor(trees, lambda c: "#3e1a2e"), clips)


def ball_sprite() -> Sprite:
    def build():
        f = part_fit("desk").select({"ball_a"})
        x0, y0, x1, y1 = polys_bbox([BALL_A])
        cv = Canvas((x0, y0, x1, y1), scale=2.0, pad=6)
        F.draw(cv, f)
        rgba = rasterise(cv.svg(), use_cache=False)
        return Sprite("desk_ball", rgba, cv.to_px(332.0, 2474.0), 2.0 / K)
    return _cached(("desk", "ball", 0), build)


def paper_ball(k: float, seed: int = 0) -> list[Placed]:
    """A crumpled page thrown from the typewriter into the wastebasket; k = progress 0..1 (nothing outside).
    It arcs over the desk's left end, spinning, and drops into the pile behind the basket's front rim."""
    if k < 0 or k > 1:
        return []
    a = np.array([300.0 + 30 * _hash01("pb", seed), 1080.0])
    c = np.array([140.0 + 40 * _hash01("pb", seed, 1), 2085.0])
    peak = 760.0 - 120 * _hash01("pb", seed, 2)
    X = a[0] + (c[0] - a[0]) * k
    Y = (1 - k) ** 2 * a[1] + 2 * (1 - k) * k * (peak * 2 - (a[1] + c[1]) / 2) + k * k * c[1]
    if k > 0.86:                       # settles into the pile
        Y += 60 * (k - 0.86) / 0.14
    x, y = wpos(X, Y)
    z = 30.0 + (-168.0 - 30.0) * min(1.0, k * 1.15)
    s = 0.62 + 0.38 * k
    rot = (420 + 200 * _hash01("pb", seed, 3)) * k * (1 if seed % 2 == 0 else -1)
    return [Placed(ball_sprite(), x, y, z, rotation=rot, scale_x=s, scale_y=s, tag="prop:desk:paper_ball")]


def desk(t: float, cam: Camera | None = None, *, mode: str = "night", typing: float = 0.0, paper: float = 0.0,
         lamp: float = 1.0, chair: bool = True, rest: bool = False) -> list[Placed]:
    """The writer's desk at time t (s).
    mode   "night" (as painted) or "sunset" (the same records recoloured, the sky repainted, sun light across
           the room, lamp off)
    typing 0..1 typing intensity: keys jitter, type bars flick, the carriage steps left and returns
    paper  0..1 the page fed up out of the typewriter (typed rows appear as it feeds)
    lamp   0..1 the desk lamp's light (pool colours, glow, dust in the beam); forced 0 at sunset
    chair  show the chair; rest = the painting's own arrangement without any life."""
    S = "desk"
    sun = mode == "sunset"
    lamp = 0.0 if sun else float(np.clip(lamp, 0.0, 1.0))
    out: list[Placed] = []
    out.append(_place(S, "sky", mode=mode))
    out.append(_place(S, "wall", mode=mode))
    out.append(_place(S, "curtain", mode=mode))
    out.append(_place(S, "floor", mode=mode))
    out.append(_place(S, "lamp", mode=mode, lamp_off=lamp < 0.5 and not sun))
    if 0.0 < lamp < 1.0 and not rest:   # cross-fade to the other state of the shade
        out.append(_place(S, "lamp", mode=mode, lamp_off=lamp >= 0.5, z=spec_of(S, "lamp").z - 0.1,
                          opacity=1.0 - lamp if lamp >= 0.5 else lamp))
    # typewriter: paper (feed + carriage), body, carriage, keys
    n, struck, j = _keystrokes(t, 0.0 if rest else typing)
    line_n = (int(C0) + n) % LINE_CHARS if n else None
    cdx = 0.0 if line_n is None else (C0 - line_n) * CW * K
    feed = 0.0 if rest else float(np.clip(paper, 0, 1)) * ROWS * LH
    out.append(_place(S, "paper", mode=mode, dx=cdx, dy=-feed * K))
    if not rest and (line_n is not None or paper > 0):
        R = int(paper * ROWS + 1e-6)
        X = STRIKE[0] - C0 * CW
        for k in range(R + 1):
            m = LINE_CHARS if k < R else (line_n or 0)
            if m <= 0:
                continue
            x, y = wpos(X, STRIKE[1] + k * LH - feed)
            out.append(Placed(text_row(k, m), x + cdx, y, 21.9, tag="fx:desk:text"))
    out.append(_place(S, "typewriter", mode=mode))
    out.append(_place(S, "carriage", mode=mode, dx=cdx))
    kst = (1 + j % (KEY_STATES - 1)) if struck else 0
    out.append(_place(S, "keys", state=kst, mode=mode))
    if struck:
        out.append(Placed(typebar_sprite(j % 3), 0.0, 0.0, 16.5, tag="fx:desk:typebar"))
    out.append(_place(S, "desk_top", mode=mode, lamp_off=lamp < 0.5 and not sun))
    if 0.0 < lamp < 1.0 and not rest:
        out.append(_place(S, "desk_top", mode=mode, lamp_off=lamp >= 0.5, z=-0.1, opacity=1.0 - lamp if lamp >= 0.5 else lamp,
                          region=POOL_REGION))
    out.append(_place(S, "mug", mode=mode))
    if not rest:
        for k in range(3):
            per = 3.2 + 0.6 * k
            u = ((t + k * 1.1) / per) % 1.0
            x, y = wpos(1310 + 34 * k + 10 * math.sin(2 * math.pi * u + k), 1318 - 190 * u)
            out.append(Placed(steam_sprite(k), x, y, -9.0, scale_x=0.8 + 0.5 * u, scale_y=0.7 + 0.6 * u,
                              opacity=(0.75 if not sun else 0.5) * math.sin(math.pi * u) ** 1.3, tag="fx:desk:steam"))
    if lamp > 0 and not rest:
        fl = lamp * (0.94 + 0.04 * math.sin(2 * math.pi * t / 3.7) + 0.02 * math.sin(2 * math.pi * t * 2.3))
        out.append(Placed(glow_sprite(S, "pool"), 0.0, 0.0, -0.5, opacity=fl, blend="add", tag="fx:desk:pool_glow"))
        out.append(Placed(glow_sprite(S, "cone"), 0.0, 0.0, 30.0, opacity=fl, blend="add", tag="fx:desk:cone"))
        out.append(Placed(glow_sprite(S, "bulb"), 0.0, 0.0, 44.0, opacity=fl, blend="add", tag="fx:desk:bulb"))
        out += _motes(S, t, DUST_CONE, 46, 2.0, 40.0, 23, speed=(3.0, 5.0), op=0.8 * lamp)
    if sun and not rest:
        out += _motes(S, t, SUN_LIGHT[2], 30, -2.0, 30.0, 29, speed=(-4.0, 2.0), op=0.6)
    out.append(_place(S, "drawers", mode=mode))
    out.append(_place(S, "rug", mode=mode))
    out.append(_place(S, "wastebasket", mode=mode))
    if chair:
        out.append(_place(S, "chair", mode=mode))
    return cull(out, cam)


POOL_REGION = (270.0, 1380.0, 1260.0, 1860.0)
DUST_CONE = [(800, 1020), (1070, 1080), (1200, 1560), (720, 1760), (380, 1700)]


# ============================================================================ anchors, focus, camera bounds

def _anchor(X, Y, z, **kw):
    x, y = wpos(X, Y)
    d = {"x": round(x, 1), "y": round(y, 1), "z": z, "painting_px": (X, Y)}
    d.update(kw)
    return d


ANCHORS = {
    "bar": {
        # the empty spot on the bar top left of the ashtray; a rock about 150 units wide reads right beside the
        # 214-unit ashtray. scale = world units per painting px of the bar top there (no extra perspective).
        "rock_spot": _anchor(500.0, 2115.0, -150.0, scale=1.0, rock_width_units=150.0, surface="bar_top",
                             note="pivot the rock at its contact point; z -151 puts it on the bar top"),
        # head centre of a ~900-unit head in front of the room, lamp_2 behind his head as a halo
        "gary_bust": _anchor(600.0, 820.0, 60.0, head_height_units=900.0,
                             note="head centre; the bar top (z -150) hides him below about y 345"),
        "friends": _anchor(1175.0, 1700.0, 640.0, group_width_units=440.0, table_top_y=round(wpos(0, 1392)[1], 1),
                           note="floor point under the table; hide the set's table with bar(table=False)"),
        "fan": _anchor(*FAN_C, 545.0),
        "lamp_1": _anchor(320.0, 600.0, 200.0, hook=wpos(*LAMP_HOOK["lamp_1"])),
        "lamp_2": _anchor(600.0, 840.0, 380.0, hook=wpos(*LAMP_HOOK["lamp_2"])),
        "lamp_3": _anchor(760.0, 990.0, 470.0, hook=wpos(*LAMP_HOOK["lamp_3"])),
        "ashtray": _anchor(845.0, 1965.0, -150.0),
        "glass": _anchor(1165.0, 1860.0, -150.0),
        "window": _anchor(1360.0, 990.0, 950.0),
        "jukebox": _anchor(690.0, 1320.0, 700.0),
    },
    "desk": {
        "lamp_pool": _anchor(800.0, 1530.0, 0.0, scale=1.0, rock_width_units=120.0,
                             note="centre of the lamp pool on the desk top; z -1 puts a prop on it"),
        "desk_left": _anchor(430.0, 1745.0, 0.0, note="front-left of the desk top, in front of the typewriter"),
        "desk_right": _anchor(1120.0, 1600.0, 0.0, note="right of the pool, before the mug"),
        "rug": _anchor(1350.0, 2400.0, -90.0),
        "window_sill": _anchor(1250.0, 958.0, 355.0, note="on the sill below the lower pane (the last shot)"),
        "gary_window": _anchor(880.0, 2000.0, 300.0, height_units=900.0,
                               note="soles of a standing figure beside the window (hidden by the desk); "
                                    "top of head about y = this y - 900"),
        "typewriter": _anchor(390.0, 1400.0, 20.0, strike=wpos(*STRIKE)),
        "wastebasket": _anchor(150.0, 2120.0, -170.0),
        "mug": _anchor(1340.0, 1330.0, -8.0),
    },
}

FOCUS = {
    "bar": {"stool": -330.0, "bar_top": -150.0, "subject": 60.0, "lamp_1": 200.0, "cabinets": 400.0,
            "lamp_2": 380.0, "lamp_3": 470.0, "fan": 545.0, "shelves": 560.0, "table": 650.0, "jukebox": 700.0,
            "floor": 760.0, "back_wall": 950.0},
    "desk": {"chair": -260.0, "wastebasket": -170.0, "rug": -90.0, "drawers": -30.0, "lamp_pool": 0.0,
             "desk_top": 0.0, "subject": 0.0, "typewriter": 20.0, "lamp": 45.0, "floor": 140.0, "gary_window": 300.0,
             "curtain": 320.0, "wall": 360.0, "window": 360.0, "sky": 3000.0},
}


def safe_bounds(S: str, zoom: float, margin: float = 24.0, roll: float = 0.0) -> dict:
    """Camera-centre limits (x0, x1, y0, y1; None = unbounded) per edge-cut layer at a zoom so that no cut edge
    enters the frame; 'camera' is their intersection. Uses each layer's extent (what it was built to cover)."""
    r = math.radians(roll)
    c, sn = abs(math.cos(r)), abs(math.sin(r))
    hw = (WIDTH * c + HEIGHT * sn) / 2 + margin
    hh = (WIDTH * sn + HEIGHT * c) / 2 + margin
    out, tot = {}, [-1e9, 1e9, -1e9, 1e9]
    for L in SPECS[S].layers:
        m, pan = lens.layer_scale(L.z, zoom), lens.pan_factor(L.z, zoom)
        if m is None:
            continue
        ex0, ey0, ex1, ey1 = polys_bbox(L.extent)
        X0, Y0 = wpos(ex0, ey0)
        X1, Y1 = wpos(ex1, ey1)
        b = [None, None, None, None]
        # every layer whose extent ends at or inside a painting edge is cut there (or is a painted-edge object)
        if ex0 <= 0.5 or "l" in L.open_edges:
            b[0] = (m * X0 + hw) / pan
        if ex1 >= PW - 0.5 or "r" in L.open_edges:
            b[1] = (m * X1 - hw) / pan
        if ey0 <= 0.5 or "t" in L.open_edges:
            b[2] = (m * Y0 + hh) / pan
        if ey1 >= PH - 0.5 or "b" in L.open_edges:
            b[3] = (m * Y1 - hh) / pan
        if all(v is None for v in b):
            continue
        out[L.name] = tuple(None if v is None else round(v, 1) for v in b)
        for i, v in enumerate(b):
            if v is not None:
                tot[i] = max(tot[i], v) if i in (0, 2) else min(tot[i], v)
    out["camera"] = tuple(None if abs(v) >= 1e9 else round(v, 1) for v in tot)
    return out


def aim(x: float, y: float, z: float, zoom: float) -> tuple[float, float]:
    """Camera centre (cam.x, cam.y) that puts world point (x, y) at depth z in the middle of the frame."""
    k = lens.layer_scale(z, zoom) / lens.pan_factor(z, zoom)
    return x * k, y * k


def clamp(S: str, cam: Camera, margin: float = 24.0) -> Camera:
    """Move a camera's centre inside the set's safe bounds at its zoom (keeps the zoom)."""
    x0, x1, y0, y1 = safe_bounds(S, cam.zoom, margin, cam.roll)["camera"]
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
    """Drop placed sprites that fall wholly outside the frame (or behind the lens)."""
    return [p for p in placed if _visible(p, cam)]


# ============================================================================ prewarm

def prewarm(sets=("bar", "desk")):
    """Build every sprite once (fills the disk cache; the renderer forks its workers after this)."""
    for S in sets:
        for L in SPECS[S].layers:
            st = ANIM.get((S, L.name), {}).get("states", 1)
            for s in range(st):
                sprite(S, L.name, s, "night")
        if S == "bar":
            for k in range(HAZE_N):
                haze_sprite(k)
            glow_sprite(S, "shaft_wash")
            glow_sprite(S, "shaft_core")
            for nm in LAMP_HOOK:
                glow_sprite(S, nm)
            glow_sprite(S, "shaft")
            mote_sprite(S)
            bubble_sprite()
            bar(0.0, None)
            bar(0.0, None, rest=True)
        else:
            for L in SPECS[S].layers:
                sprite(S, L.name, 0, "sunset")
            sprite(S, "lamp", 0, "night", True)
            sprite(S, "desk_top", 0, "night", True)
            sprite(S, "desk_top", 0, "night", True, POOL_REGION)
            sprite(S, "desk_top", 0, "night", False, POOL_REGION)
            for nm in ("pool", "cone", "bulb"):
                glow_sprite(S, nm)
            mote_sprite(S)
            ball_sprite()
            for k in range(3):
                steam_sprite(k)
                typebar_sprite(k)
            for k in range(ROWS + 1):
                for n in range(LINE_CHARS + 1):
                    text_row(k, n)
            desk(0.0, None)
            desk(0.0, None, mode="sunset")
            desk(0.0, None, rest=True)


# ============================================================================ proofs (python -m toon.films.pet_rock.sets_a ...)

SET_FN = {"bar": bar, "desk": desk}
STAGE_BG = {"bar": (32, 68, 67), "desk": (113, 69, 125)}


def rest_composite(S: str, scale: float = 2688 / 1920, **kw) -> np.ndarray:
    from toon.core import FrameSpec
    from toon.stage.compose import compose_world
    pl = SET_FN[S](0.0, Camera(), rest=True, **kw)
    img = compose_world(FrameSpec(0, pl, Camera(), (255, 0, 255)), scale, use_lens=False)
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def _ink_pr(A, B, L_max=22.0):
    """Line-ink precision / recall within 1 px using a stricter darkness (true ink lines, not dark fills)."""
    ia, ib = F.ink_pixels(A.astype(float), L_max), F.ink_pixels(B.astype(float), L_max)
    da = ndi.binary_dilation(ia, structure=np.ones((3, 3)))
    db = ndi.binary_dilation(ib, structure=np.ones((3, 3)))
    return float((ib & da).sum() / max(ib.sum(), 1)), float((ia & db).sum() / max(ia.sum(), 1))


def target_vs_code(S: str) -> dict:
    from PIL import Image
    OUT.mkdir(parents=True, exist_ok=True)
    T = np.asarray(Image.open(_img(S)).convert("RGBA"))
    R = rest_composite(S)
    x0 = (PW - R.shape[1]) // 2
    Tc = np.ascontiguousarray(T[:, x0:x0 + R.shape[1]])
    Rc = np.dstack([R, np.full(R.shape[:2], 255, np.uint8)])
    m = F.measure(Tc, Rc)
    plain = F.render(plain_fit(S), 1.0)[:, x0:x0 + R.shape[1]]
    mp = F.measure(Tc, np.ascontiguousarray(plain))
    p22, r22 = _ink_pr(Tc[..., :3], R)
    dif = F.diff_image(m)
    panel = np.hstack([Tc[..., :3], np.full((PH, 12, 3), 255, np.uint8), R, np.full((PH, 12, 3), 255, np.uint8), dif])
    panel = cv2.resize(panel, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    bar_ = np.full((150, panel.shape[1], 3), 24, np.uint8)
    _label(bar_, [f"{S}: painting | {len(SPECS[S].layers)} code-drawn layers reassembled at rest (stage compositor) | difference",
                  f"layers vs painting: SSIM {m['ssim']:.3f}  ink precision {m['ink_precision']:.3f}  recall {m['ink_recall']:.3f}"
                  f"  (line ink L<22: {p22:.3f} / {r22:.3f})  colour error {m['mae_rgb']:.1f}/255 (dE {m['dE']:.2f})",
                  f"single-plate fit for reference: SSIM {mp['ssim']:.3f}  precision {mp['ink_precision']:.3f}  recall {mp['ink_recall']:.3f}"],
           (16, 40), 0.85)
    Image.fromarray(np.vstack([bar_, panel])).save(OUT / f"{S}_target_vs_code.png", optimize=True)
    return {"layers": {k: round(v, 4) for k, v in m.items() if isinstance(v, float)}, "line_ink_L22": (round(p22, 4), round(r22, 4)),
            "plain": {k: round(v, 4) for k, v in mp.items() if isinstance(v, float)}}


def _paint_layer(t, S, layer, scale, win, state=0, mode="night"):
    hook = ANIM.get((S, layer), {})
    px, py = hook.get("pivot", (PCX, PCY))
    sf._paint_sprite(t, sprite(S, layer, state, mode), scale, win, px - PCX, py - PCY)


def layers_sheet(S: str, mode: str = "night", win=None, scale=0.16, cols=5):
    from PIL import Image
    win = win or (-560, -300, 2080, 2988)
    tiles = []
    for L in sorted(SPECS[S].layers, key=lambda L: -L.z):
        b = built(S)[L.name]
        W_, H_ = int((win[2] - win[0]) * scale), int((win[3] - win[1]) * scale)
        yy, xx = np.mgrid[0:H_, 0:W_]
        chk = ((xx // 10 + yy // 10) % 2).astype(np.float32)
        t = np.dstack([0.72 + 0.1 * chk] * 3).astype(np.float32)
        _paint_layer(t, S, L.name, scale, win, 0, mode)
        img = (t * 255).astype(np.uint8)
        cv2.rectangle(img, (int((0 - win[0]) * scale), int((0 - win[1]) * scale)),
                      (int((PW - win[0]) * scale), int((PH - win[1]) * scale)), (230, 30, 30), 1)
        info = b.info
        extra = f"completed {info.get('completed_px', 0) / 1000:.0f}k px, +{info.get('lines_added', 0)} lines"
        _label(img, [f"{L.name}", f"z {L.z:g}  x{L.scale:g}", extra], (6, 18), 0.48)
        tiles.append(img)
    rows = []
    for i in range(0, len(tiles), cols):
        r = tiles[i:i + cols]
        while len(r) < cols:
            r.append(np.full_like(tiles[0], 30))
        rows.append(np.hstack([np.pad(x, ((3, 3), (3, 3), (0, 0)), constant_values=30) for x in r]))
    sheet = np.vstack(rows)
    head = np.full((70, sheet.shape[1], 3), 24, np.uint8)
    _label(head, [f"{S} ({mode}): every layer alone at rest, far to near (red = the painting's frame; outside it = "
                  f"extension, under where nearer layers sat = completion)"], (10, 42), 0.62)
    Image.fromarray(np.vstack([head, sheet])).save(OUT / f"{S}_layers{'' if mode == 'night' else '_' + mode}.png",
                                                   optimize=True)


def owners_overlay(S: str, path):
    """Debug: the ownership map tinted over the painting with part names."""
    from PIL import Image
    pm, names, zs = owner_map(S)
    T = np.asarray(Image.open(_img(S)).convert("RGB")).astype(np.float32)
    rng = np.random.default_rng(3)
    pal = rng.uniform(40, 255, (len(names) + 2, 3))
    over = 0.55 * T + 0.45 * pal[pm]
    edge = (ndi.maximum_filter(pm, 3) != ndi.minimum_filter(pm, 3))
    over[edge] = (255, 255, 255)
    img = over.astype(np.uint8)
    for pid, nm in names.items():
        ys, xs = np.nonzero(pm == pid)
        if len(xs):
            _label(img, [nm], (int(np.median(xs)) - 40, int(np.median(ys))), 1.1)
    Image.fromarray(img).save(path)


def stage_frame(S: str, t: float, cam: Camera, finish=True, extra=(), **kw) -> np.ndarray:
    from toon.core import FrameSpec
    from toon.stage.compose import render_frame
    from toon.stage.finish import FinishParams
    fp = FinishParams(ink_soften_px=0.25, unsharp_amount=0.0, rim_amount=0.0, mottle_amount=0.006, mottle_size_px=40.0,
                      chroma_blur_px=0.0, saturation=1.0, warmth=0.0, black_lift=(0.0, 0.0, 0.0), bloom_threshold=0.92,
                      bloom_amount=0.06, vignette=0.08, grain_amount=0.008, grain_size_px=1.2) if finish else None
    pl = SET_FN[S](t, cam, **kw) + list(extra)
    return render_frame(FrameSpec(int(t * 24), pl, cam, STAGE_BG[S]), 1.0, fp, None)


@lru_cache(maxsize=None)
def rock_placeholder(w_units: float = 150.0) -> Sprite:
    """A grey ellipse with a soft contact shadow where the rock goes (proof frames only)."""
    s = 4.0
    W_, H_ = int(w_units * 1.3 * s), int(w_units * 0.9 * s)
    rgba = np.zeros((H_, W_, 4), np.uint8)
    c = (W_ // 2, int(H_ * 0.62))
    sh = np.zeros((H_, W_), np.float32)
    cv2.ellipse(sh, (c[0], c[1] + int(4 * s)), (int(w_units * 0.55 * s), int(w_units * 0.14 * s)), 0, 0, 360, 1.0, -1)
    sh = cv2.GaussianBlur(sh, (0, 0), 3 * s)
    rgba[..., 3] = (sh * 150).astype(np.uint8)
    body = np.zeros((H_, W_), np.uint8)
    cv2.ellipse(body, (c[0], c[1] - int(w_units * 0.22 * s)), (int(w_units * 0.5 * s), int(w_units * 0.3 * s)), 0, 0, 360,
                255, -1, cv2.LINE_AA)
    m = body > 0
    rgba[m, :3] = (150, 148, 142)
    rgba[..., 3] = np.maximum(rgba[..., 3], body)
    ring = cv2.ellipse(np.zeros((H_, W_), np.uint8), (c[0], c[1] - int(w_units * 0.22 * s)),
                       (int(w_units * 0.5 * s), int(w_units * 0.3 * s)), 0, 0, 360, 255, int(2.2 * s), cv2.LINE_AA)
    rgba[ring > 0, :3] = (30, 24, 24)
    rgba[..., 3] = np.maximum(rgba[..., 3], ring)
    return Sprite("rock_placeholder", rgba, (c[0], c[1]), s)


def proof_frames():
    from PIL import Image
    OUT.mkdir(parents=True, exist_ok=True)
    a = ANCHORS["bar"]["rock_spot"]
    rock = Placed(rock_placeholder(a["rock_width_units"]), a["x"], a["y"], a["z"] - 1.0, tag="rock")
    cx, cy = aim(a["x"], a["y"] - 40.0, a["z"], 3.0)
    cam = clamp("bar", Camera(x=cx, y=cy, zoom=3.0, focus_z=a["z"], aperture=1.0))
    Image.fromarray(stage_frame("bar", 1.0, cam, extra=[rock])).save(OUT / "bar_top_3x.png", optimize=True)
    d = ANCHORS["desk"]["lamp_pool"]
    rock = Placed(rock_placeholder(d["rock_width_units"]), d["x"], d["y"], d["z"] - 1.0, tag="rock")
    cam = Camera(x=d["x"], y=d["y"] - 60, zoom=5.0, focus_z=0.0, aperture=3.0)
    Image.fromarray(stage_frame("desk", 1.0, clamp("desk", cam), extra=[rock], typing=0.0)).save(
        OUT / "desk_lamp_pool_5x.png", optimize=True)
    cam = Camera(x=0.0, y=0.0, zoom=1.0, focus_z=0.0, aperture=0.3)
    s = ANCHORS["desk"]["window_sill"]
    rock = Placed(rock_placeholder(70.0), s["x"], s["y"], s["z"] - 1.0, tag="rock")
    Image.fromarray(stage_frame("desk", 2.0, cam, extra=[rock], mode="sunset")).save(OUT / "desk_sunset.png", optimize=True)


if __name__ == "__main__":
    import sys
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    sets = sys.argv[2].split(",") if len(sys.argv) > 2 else ["bar", "desk"]
    for S in sets:
        t0 = time.perf_counter()
        if what == "owners":
            owners_overlay(S, sys.argv[3] if len(sys.argv) > 3 else OUT / f"{S}_owners.png")
        if what in ("all", "target"):
            print(S, "target_vs_code", target_vs_code(S), flush=True)
        if what in ("all", "layers"):
            layers_sheet(S)
            if S == "desk":
                layers_sheet(S, "sunset")
        print(S, what, f"{time.perf_counter() - t0:.1f}s", flush=True)
    if what in ("all", "proof"):
        proof_frames()
