"""The captain as a jointed cut-out rig built from ONE finished full-figure drawing (figure_oar.png).

    from toon.films.gen_test import figure_rig as fr
    pl = fr.pose(lean=4.0, shrug=0.6, root=(0, 0))          # -> list[Placed], like cast2.pose
    pl = fr.oar_idle(t) / oar_shrug(t) / chuckle(t) / let_go_arms_up(t) / point(t)
    uv run python -m toon.films.gen_test.figure_rig sheets     (writes films/gen-test/out/rig/*.png)
    uv run python -m toon.stage.render toon.films.gen_test.figure_rig   (rig_test.mp4: idle > shrug > let go)

How it is made (everything is redrawn by our own code; nothing is pasted from the picture)
-------------------------------------------------------------------------------------------
1. REGIONS. Each part is claimed by shapes drawn over the image in source pixels (polygons, discs,
   capsules), filtered by colour class (shirt / skin / trouser / wood / cream), painted in PAINT order.
   Ink goes to the FRONT-most part (draw ORDER) whose flat colour lies within 6 px, so an outline always
   belongs to the part in front. Limb chains (leg, forearm-hand) are cut on the bisector between bone
   segments and the part on top at a joint gets a disc there (rounded joint end).
2. FIT. toon.draw.fit.fit_image(image, part_map) cuts fills and blacks at part borders; strokes are then
   re-split point by point at part borders here (fit only labels a whole stroke).
3. COMPLETION. Where a part is hidden behind a part in front, its EXTENT (closing of what shows + hand-drawn
   hide shapes + joint discs, only where occluded) is filled: the hidden area is cloned from the part's own
   visible area with the offset that best continues the marks across the hole (FFT match of ink + plaid
   lines + fill colour on a band around the hole), in chunks peeled from the visible edge inward. Fills are
   re-vectorised, strokes and dots translated and clipped, and the hidden stretch of the extent outline gets
   a contour at the part's own measured contour width.
4. RIG. Sprites are drawn in the source orientation (rest pose = the drawing); bone rotations are deltas from
   it. FK through toon.draw.rig.Rig, two-bone IK for arms (onto the oar or to targets) and legs (feet planted),
   the oar a separate prop held (fists solved onto it) or free (thrown, spinning, falling).
5. HANDS. Open and pointing hands are authored here in the fitted fist's measured line widths, colours,
   crease/knuckle ticks, nails and hair ticks (marks cloned from the fist itself).
6. HEADS. pose(head=...) takes any registered head sprite; register_head(name, sprite) with its pivot on the
   neck joint (HEAD_PIVOT in source px) lets a later worker drop in other heads.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.signal import correlate

from toon.core import Camera, Placed, Sprite
from toon.draw import fit as F
from toon.draw import ink
from toon.draw.rig import Bone, Rig, dir_angle, ik2, rot
from toon.draw.svg import Canvas

HERE = Path(__file__).resolve()
ROOT = HERE.parents[4]                      # video-system/
FIGURE = ROOT / "films" / "gen-test" / "assets" / "figure_oar.png"
OUT = ROOT / "films" / "gen-test" / "out" / "rig"
CACHE = HERE.parents[3] / ".cache" / "figure_rig"
K = 0.65            # design units per source pixel (the figure stands ~1750 units tall)
SCALE = 1.3         # sprite pixels per source pixel  -> px_per_unit = SCALE / K = 2.0
PPU = SCALE / K

# ============================================================================ joints (source px)

J = {
    "waist": (840, 1300), "neck": (840, 790), "head": (850, 600),
    "shoulder_l": (545, 850), "elbow_l": (505, 1170), "wrist_l": (605, 1470), "knuckle_l": (735, 1610),
    "shoulder_r": (1060, 830), "elbow_r": (1290, 1150), "wrist_r": (1225, 935), "knuckle_r": (1140, 720),
    "hip_l": (740, 1440), "knee_l": (650, 1890), "ankle_l": (500, 2440), "toe_l": (340, 2620),
    "hip_r": (960, 1440), "knee_r": (1085, 1880), "ankle_r": (1147, 2440), "toe_r": (1390, 2580),
    "tail": (1045, 1330),
}
HEAD_PIVOT = J["head"]

# colour classes (nearest of these to each 3x3-median pixel; ink is L* < 34 as in fit.py)
CLASSES = {
    "shirt": ["#d79bcb", "#4444aa", "#9e72ba", "#e4bfd3"],
    "skin": ["#f78b6b"],
    "trouser": ["#b47742", "#cda175"],
    "wood": ["#ca7134"],
    "cream": ["#fbd99b", "#face77"],
    "wild": ["#ad4b36"],          # the dark red-brown second tone shared by skin, wood and cloth shadows
}
LINE_COLOURS = ("#4444aa", "#9e72ba")   # plaid lines

# draw order, back to front. Upper arms hang BEHIND the torso (their tops tuck under the shoulder line);
# the rolled cuffs are separate front pieces on the upper-arm bones so the forearms pass under them.
ORDER = ["upper_arm_r", "upper_arm_l", "neck", "torso", "foot_r", "shin_r", "thigh_r", "foot_l", "shin_l",
         "thigh_l", "hips", "tail", "belt", "head", "forearm_r", "cuff_r", "oar", "hand_r", "forearm_l",
         "cuff_l", "hand_l"]
RANK = {n: i for i, n in enumerate(ORDER)}


def P(*pts):
    return np.array(pts, float)


# ---- region shapes (source px). Polygons follow the outline on the outside where a part meets the
# background, and the ink line where two parts of the same colour meet.
SH = {
    "torso": P((540, 640), (1000, 560), (1110, 700), (1110, 1310), (1000, 1345), (620, 1345), (560, 1260),
               (540, 900)),
    "neck": P((690, 520), (1030, 480), (1030, 640), (980, 740), (900, 800), (780, 805), (690, 770), (650, 650)),
    "head": P((500, 0), (1440, 0), (1440, 470), (1095, 470), (1035, 540), (965, 585), (905, 598), (872, 640),
              (832, 700), (790, 748), (745, 722), (690, 670), (625, 618), (560, 590), (500, 520)),
    "beard": P((540, 430), (1015, 430), (1005, 560), (900, 700), (800, 800), (700, 770), (560, 650)),
    "belt_ext": P((625, 1282), (1000, 1276), (1002, 1352), (625, 1356)),
    "tail": P((1040, 1290), (1495, 1300), (1495, 1570), (1150, 1570), (1060, 1520), (1030, 1400)),
    "leg_l": P((530, 1350), (870, 1350), (870, 1660), (800, 1880), (740, 2050), (745, 2200), (640, 2235),
               (585, 2440), (590, 2560), (575, 2675), (260, 2675), (265, 2585), (415, 2470), (445, 2220),
               (430, 2060), (500, 1860), (540, 1600)),
    "leg_r": P((830, 1380), (1120, 1380), (1190, 1600), (1265, 1850), (1290, 2050), (1290, 2185), (1225, 2210),
               (1215, 2440), (1470, 2545), (1470, 2650), (1030, 2650), (1065, 2430), (1060, 2200), (1010, 2090),
               (960, 1900), (880, 1700)),
    "belt": P((615, 1265), (1075, 1260), (1080, 1345), (1015, 1370), (1005, 1430), (1085, 1590), (1075, 1650),
              (1000, 1610), (995, 1730), (895, 1735), (905, 1600), (915, 1430), (640, 1410)),
    "arm_l_sleeve": P((330, 760), (470, 740), (560, 745), (578, 770), (590, 840), (612, 880), (632, 930),
                      (648, 990), (655, 1040), (650, 1100), (662, 1130), (662, 1200), (645, 1250), (560, 1270),
                      (330, 1270)),
    "arm_l_skin": P((380, 1190), (660, 1190), (640, 1330), (700, 1420), (830, 1470), (840, 1740), (540, 1740),
                    (470, 1580), (400, 1450), (370, 1300)),
    "arm_r_sleeve": P((1062, 905), (1300, 925), (1425, 960), (1435, 1125), (1385, 1245), (1180, 1255),
                      (1085, 1215), (1055, 1100), (1050, 950)),
    "arm_r_skin": P((1060, 630), (1310, 630), (1335, 880), (1395, 980), (1385, 1185), (1185, 1185), (1165, 960),
                    (1060, 905)),
    "cuff_l_line": P((300, 1112), (420, 1096), (480, 1084), (560, 1093), (640, 1116), (700, 1128)),
    "cuff_r_line": P((1000, 1125), (1180, 1138), (1260, 1155), (1350, 1135), (1460, 1080)),
    "torso_ext": P((560, 760), (590, 850), (625, 920), (645, 990), (652, 1040), (650, 1100), (642, 1150), (630, 1200),
                   (622, 1250), (620, 1350),
                   (1090, 1350), (1095, 1200), (1098, 1000), (1092, 860), (1070, 760), (1010, 690), (950, 690),
                   (880, 760), (800, 760), (720, 700), (640, 700)),
    "neck_ext": P((680, 500), (1040, 470), (1030, 650), (980, 760), (890, 820), (780, 820), (690, 780), (640, 650)),
    "thigh_l_ext": P((640, 1400), (870, 1380), (860, 1660), (800, 1880), (740, 2010), (515, 2010), (486, 1870),
                     (530, 1720), (562, 1640), (600, 1540), (630, 1450)),
    "hips_ext": P((680, 1288), (1075, 1284), (1090, 1440), (1000, 1560), (900, 1620), (780, 1600), (690, 1580),
                  (612, 1525), (630, 1450), (650, 1360), (676, 1300)),
    "thigh_r_ext": P((840, 1400), (1100, 1380), (1150, 1500), (1190, 1600), (1250, 1850), (1200, 2000), (980, 2000),
                     (930, 1850), (870, 1700)),
    "tail_ext": P((1000, 1268), (1110, 1268), (1110, 1400), (1000, 1400)),
}
JOINT_R = {"knee_l": 140, "knee_r": 178, "ankle_l": 66, "ankle_r": 66, "wrist_l": 64, "wrist_r": 70,
           "hip_l": 150, "hip_r": 140}

# ============================================================================ raster helpers


def _poly_mask(shape, pts):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(pts)).astype(np.int32)], 1)
    return m.astype(bool)


def _disc_mask(shape, c, r):
    m = np.zeros(shape, np.uint8)
    cv2.circle(m, (int(round(c[0])), int(round(c[1]))), int(round(r)), 1, -1)
    return m.astype(bool)


def _hull_mask(shape, a, ra, b, rb):
    """Convex hull of two discs (a tapered capsule)."""
    pts = []
    for c, r in ((a, ra), (b, rb)):
        for t in np.linspace(0, 2 * np.pi, 48, endpoint=False):
            pts.append((c[0] + r * math.cos(t), c[1] + r * math.sin(t)))
    hull = cv2.convexHull(np.round(np.array(pts)).astype(np.int32))
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [hull], 1)
    return m.astype(bool)


def _below(shape, line):
    """Pixels below a polyline given left to right."""
    H, W = shape
    xs = np.arange(W)
    yl = np.interp(xs, line[:, 0], line[:, 1])
    return np.arange(H)[:, None] > yl[None, :]


def _seg_dist(X, Y, a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = b - a
    t = np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1]) / max(d @ d, 1e-9), 0, 1)
    return np.hypot(X - (a[0] + t * d[0]), Y - (a[1] + t * d[1]))


def _chain(shape, group, joints, tops):
    """Split a limb-group mask between consecutive bone segments (nearest segment), then give the part on
    top at each joint a disc there. joints: [j0, j1, ...] names; tops[i] = 0 if the proximal segment is on
    top at joint i+1 else 1. Returns one mask per segment."""
    H, W = shape
    Y, X = np.mgrid[0:H, 0:W]
    ys, xs = np.nonzero(group)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    Xs, Ys = X[y0:y1, x0:x1], Y[y0:y1, x0:x1]
    D = np.stack([_seg_dist(Xs, Ys, J[joints[i]], J[joints[i + 1]]) for i in range(len(joints) - 1)])
    lab = np.argmin(D, 0)
    g = group[y0:y1, x0:x1]
    for i, top in enumerate(tops):
        jn = joints[i + 1]
        r = JOINT_R.get(jn, 60)
        disc = np.hypot(Xs - J[jn][0], Ys - J[jn][1]) <= r
        seg = i if top == 0 else i + 1
        lab[disc & ((lab == i) | (lab == i + 1))] = seg
    out = []
    for i in range(len(joints) - 1):
        m = np.zeros(shape, bool)
        m[y0:y1, x0:x1] = g & (lab == i)
        out.append(m)
    return out


def _hex_rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float)


def _lab(rgb):
    from skimage import color as skcolor
    return skcolor.rgb2lab(np.clip(rgb / 255.0, 0, 1))


# ============================================================================ 1. the part map


def _src_hash() -> str:
    h = hashlib.sha1()
    for p in (FIGURE, Path(F.__file__)):
        h.update(Path(p).read_bytes())
    src = HERE.read_text()
    # only the data-building half of this file invalidates the fitted parts
    h.update(src.split("# " + "=" * 76 + " 4.")[0].encode())
    return h.hexdigest()[:16]


@lru_cache(maxsize=1)
def image():
    A = np.asarray(Image.open(FIGURE).convert("RGBA"))
    return A


def class_map(A):
    """Per-pixel colour class index into CLASS_NAMES (+ ink = len)."""
    names = list(CLASSES)
    cols, owner = [], []
    for i, n in enumerate(names):
        for c in CLASSES[n]:
            cols.append(_hex_rgb(c))
            owner.append(i)
    med = cv2.medianBlur(np.ascontiguousarray(A[..., :3]), 3).astype(float)
    lab = _lab(med)
    cl = _lab(np.array(cols)[None])[0]
    d = ((lab[..., None, :] - cl[None, None]) ** 2).sum(-1)
    near = np.argmin(d, -1)
    cls = np.asarray(owner)[near]
    inkm = F.ink_pixels(A[..., :3].astype(float))
    cls[inkm] = len(names)
    line = np.isin(near, [j for j, c in enumerate(sum((CLASSES[n] for n in names), [])) if c in LINE_COLOURS])
    return cls, inkm, line & ~inkm


def build_part_map():
    """-> (pm int32 H x W, names {id: part}). See the module docstring, step 1."""
    A = image()
    H, W = A.shape[:2]
    S = (H, W)
    matte = A[..., 3] >= 128
    cls, inkm, _ = class_map(A)
    CN = list(CLASSES)
    ci = {n: i for i, n in enumerate(CN)}

    def ok(*names):
        return np.isin(cls, [ci[n] for n in names] + [ci["wild"]])

    shirt, skin, trous, wood, cream = ok("shirt"), ok("skin"), ok("trouser"), ok("wood"), ok("cream")
    claims: list[tuple[str, np.ndarray]] = []
    claims.append(("torso", _poly_mask(S, SH["torso"]) & (shirt | skin)))
    claims.append(("neck", _poly_mask(S, SH["neck"]) & skin))
    claims.append(("tail", _poly_mask(S, SH["tail"]) & shirt))
    for side in ("r", "l"):
        g = _poly_mask(S, SH[f"leg_{side}"]) & (trous | skin)
        th, sh, ft = _chain(S, g, [f"hip_{side}", f"knee_{side}", f"ankle_{side}", f"toe_{side}"], [0, 0])
        claims += [(f"foot_{side}", ft), (f"shin_{side}", sh), (f"thigh_{side}", th)]
    Y, X = np.mgrid[0:H, 0:W]
    hips = np.zeros(S, bool)
    hips[1240:1440, 590:1100] = True
    hips |= _disc_mask(S, J["hip_l"], JOINT_R["hip_l"]) | _disc_mask(S, J["hip_r"], JOINT_R["hip_r"])
    claims.append(("hips", hips & trous & (_poly_mask(S, SH["leg_l"]) | _poly_mask(S, SH["leg_r"])
                                            | (Y < 1440))))
    claims.append(("belt", _poly_mask(S, SH["belt"]) & cream))
    claims.append(("head", (_poly_mask(S, SH["head"]) & ~ok("wood")) | (_poly_mask(S, SH["beard"]) & cream)))
    for side in ("r", "l"):
        sl = _poly_mask(S, SH[f"arm_{side}_sleeve"]) & shirt
        below = _below(S, SH[f"cuff_{side}_line"])
        claims.append((f"upper_arm_{side}", sl & ~below))
        claims.append((f"cuff_{side}", sl & below))
    oar = oar_corridor(S, pad=30) & wood
    for side in ("r", "l"):
        g = _poly_mask(S, SH[f"arm_{side}_skin"]) & skin
        fa, hd = _chain(S, g, [f"elbow_{side}", f"wrist_{side}", f"knuckle_{side}"], [1])
        claims.append((f"forearm_{side}", fa))
        if side == "r":
            claims.append(("oar", oar))
        claims.append((f"hand_{side}", hd))
    names = {i + 1: n for i, n in enumerate(ORDER)}
    pid = {n: i for i, n in names.items()}
    pm = np.zeros(S, np.int32)
    flat = matte & ~inkm
    for n, m in claims:
        pm[m & flat] = pid[n]
    blade = oar_corridor(S, pad=8) & ok("wood") & ~_poly_mask(S, SH["arm_l_skin"]) & ~_poly_mask(S, SH["arm_r_skin"])
    pm[blade & flat & (Y > 1700)] = pid["oar"]       # the blade edge's dark wood is the oar's, not a foot's
    # unclaimed flat pixels: nearest claimed flat pixel
    un = flat & (pm == 0)
    if un.any():
        _, (iy, ix) = ndi.distance_transform_edt(pm == 0, return_indices=True)
        pm[un] = pm[iy[un], ix[un]]
    # ink: the front-most part whose flat colour lies within 6 px
    ink_m = matte & inkm
    k6 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    pm_flat = pm.copy()
    best = np.zeros(S, np.int32)
    for n in ORDER:
        near = cv2.dilate((pm_flat == pid[n]).astype(np.uint8), k6).astype(bool)
        best[ink_m & near] = pid[n]
    pm[ink_m] = best[ink_m]
    left = ink_m & (pm == 0)
    if left.any():
        _, (iy, ix) = ndi.distance_transform_edt(pm == 0, return_indices=True)
        pm[left] = pm[iy[left], ix[left]]
    pm[~matte] = 0
    for i in names:
        lab_i, n_i = ndi.label(pm == i)
        if n_i > 1:
            sizes = ndi.sum(np.ones_like(lab_i), lab_i, range(1, n_i + 1))
            for k, sz in enumerate(sizes):
                if sz < 150:
                    pm[lab_i == k + 1] = -1
    fix = pm == -1
    if fix.any():
        _, (iy, ix) = ndi.distance_transform_edt(fix | (pm == 0), return_indices=True)
        pm[fix] = pm[iy[fix], ix[fix]]
        pm[fix & (pm <= 0)] = 0
    return pm, names


def oar_axis():
    """The oar's centre line from its wood pixels: (point, unit direction pointing down to the blade)."""
    A = image()
    cls, _, _ = class_map(A)
    wood = cls == list(CLASSES).index("wood")
    ys, xs = np.nonzero(wood)
    sel = (ys > 950) & (ys < 1950)
    pts = np.stack([xs[sel], ys[sel]], 1).astype(float)
    # robust line: shaft pixels only (discard the far tail of the distribution)
    c = pts.mean(0)
    u, s, vt = np.linalg.svd(pts - c, full_matrices=False)
    d = vt[0]
    if d[1] < 0:
        d = -d
    n = np.array([-d[1], d[0]])
    off = (pts - c) @ n
    keep = np.abs(off - np.median(off)) < 40
    c = pts[keep].mean(0)
    u, s, vt = np.linalg.svd(pts[keep] - c, full_matrices=False)
    d = vt[0] if vt[0][1] > 0 else -vt[0]
    # refine: the mid-points of the shaft's cross-sections, fitted with a line
    n = np.array([-d[1], d[0]])
    mids, widths = [], []
    for sv in range(-650, 800, 25):
        ext = []
        for sg in (1, -1):
            k = 0
            for o in range(0, 90):
                q = c + d * sv + n * o * sg
                x, y = int(q[0]), int(q[1])
                if not (0 <= x < wood.shape[1] and 0 <= y < wood.shape[0]):
                    break
                if wood[y, x]:
                    k = o
                elif o - k > 6:
                    break
            ext.append(k)
        if min(ext) > 12 and sum(ext) < 75:
            mids.append(c + d * sv + n * (ext[0] - ext[1]) / 2)
            widths.append(sum(ext) / 2)
    M = np.array(mids)
    c2 = M.mean(0)
    u, s, vt = np.linalg.svd(M - c2, full_matrices=False)
    d2 = vt[0] if vt[0][1] > 0 else -vt[0]
    oar_axis.half_width = float(np.median(widths))
    return c2, d2


@lru_cache(maxsize=1)
def _oar_geom():
    c, d = oar_axis()
    n = np.array([-d[1], d[0]])
    return c, d, n


@lru_cache(maxsize=1)
def oar_profile():
    """The oar's outline measured from its wood pixels: for each station s along the axis, the extent of the
    wood to either side (+ the outline). Stations hidden under a fist are interpolated from their neighbours."""
    A = image()
    cls, _, _ = class_map(A)
    wood = cls == list(CLASSES).index("wood")
    c, d, n = _oar_geom()
    H, W = wood.shape
    ss = np.arange(-1040, 1330, 6.0)
    ext = np.zeros((len(ss), 2))
    for i, sv in enumerate(ss):
        for j, sg in enumerate((1, -1)):
            k = 0
            for o in range(0, 175):
                q = c + d * sv + n * o * sg
                x, y = int(q[0]), int(q[1])
                if not (0 <= x < W and 0 <= y < H):
                    break
                if wood[y, x]:
                    k = o
                elif o - k > 9:
                    break
            ext[i, j] = k
    ok_ = (ext.min(1) > 6)
    for j in range(2):
        ext[:, j] = np.interp(ss, ss[ok_], ext[ok_, j])
        ext[:, j] = ndi.median_filter(ext[:, j], 5)
        ext[:, j] = ndi.gaussian_filter1d(ext[:, j], 1.5)
    keep = (ss >= ss[ok_].min()) & (ss <= ss[ok_].max())
    return ss[keep], ext[keep] + 3.0     # + the inner half of the ink outline


def oar_corridor(S, pad=0.0):
    """The oar's full outline as a mask: knob, shaft, blade (measured from the drawing, + pad)."""
    c, d, n = _oar_geom()
    ss, ext = oar_profile()
    L = [c + d * sv + n * (e[0] + pad) for sv, e in zip(ss, ext)]
    R = [c + d * sv - n * (e[1] + pad) for sv, e in zip(ss, ext)]
    ends = [c + d * (ss[0] - pad) , c + d * (ss[-1] + pad)]
    return _poly_mask(S, np.array([ends[0]] + L + [ends[1]] + R[::-1]))


# ============================================================================ 2. fit + stroke split


def _label_at(pm, x, y):
    H, W = pm.shape
    return pm[np.clip(np.round(y).astype(int), 0, H - 1), np.clip(np.round(x).astype(int), 0, W - 1)]


def _densify(P, Wd, step=2.0):
    P = np.asarray(P, float)
    Wd = np.asarray(Wd, float)
    if len(P) < 2:
        return P, Wd
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    n = max(2, int(s[-1] / step) + 1)
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], 1), np.interp(t, s, Wd)


def _simplify(P, Wd, tol=0.6):
    from skimage.measure import approximate_polygon
    if len(P) <= 3:
        return P, Wd
    Q = approximate_polygon(P, tol)
    # widths at the kept points
    idx = [int(np.argmin(np.linalg.norm(P - q, axis=1))) for q in Q]
    return Q, Wd[idx]


def split_strokes(strokes, pm, names, min_pts=4):
    """Re-split each fitted stroke at part borders (fit gives a stroke one part). Runs shorter than a few
    px are merged into their neighbour; each piece overlaps the next by one sample so nothing opens."""
    out = []
    for s in strokes:
        if s.closed:
            P = np.asarray(s.pts, float)
            lab = _label_at(pm, P[:, 0], P[:, 1])
            v, c = np.unique(lab[lab > 0], return_counts=True)
            s.part = names.get(int(v[np.argmax(c)]), s.part) if len(v) else s.part
            out.append(s)
            continue
        Pd, Wd = _densify(s.pts, s.widths, 2.0)
        lab = _label_at(pm, Pd[:, 0], Pd[:, 1])
        # fill background hits from neighbours, then majority-smooth (window 7)
        for i in range(len(lab)):
            if lab[i] == 0:
                lab[i] = lab[i - 1] if i else 0
        if (lab == 0).all():
            out.append(s)
            continue
        for i in range(len(lab) - 1, -1, -1):
            if lab[i] == 0:
                lab[i] = lab[i + 1]
        sm = lab.copy()
        for i in range(len(lab)):
            w = lab[max(0, i - 3):i + 4]
            v, c = np.unique(w, return_counts=True)
            sm[i] = v[np.argmax(c)]
        # merge short runs
        runs = []
        a = 0
        for i in range(1, len(sm) + 1):
            if i == len(sm) or sm[i] != sm[a]:
                runs.append([a, i, sm[a]])
                a = i
        changed = True
        while changed and len(runs) > 1:
            changed = False
            for k, (a, b, l) in enumerate(runs):
                if b - a < min_pts:
                    nb = runs[k - 1] if k > 0 else runs[k + 1]
                    nb_l = nb[2]
                    runs[k][2] = nb_l
                    changed = True
            merged = [runs[0]]
            for r in runs[1:]:
                if r[2] == merged[-1][2]:
                    merged[-1][1] = r[1]
                else:
                    merged.append(r)
            if len(merged) == len(runs):
                break
            runs = merged
        if len(runs) == 1:
            s.part = names.get(int(runs[0][2]), s.part)
            out.append(s)
            continue
        for a, b, l in runs:
            a2, b2 = max(0, a - 1), min(len(Pd), b + 1)
            Q, Wq = _simplify(Pd[a2:b2], Wd[a2:b2])
            if len(Q) < 2:
                continue
            out.append(F.Stroke(s.color, Q.tolist(), Wq.tolist(), False, names.get(int(l), "")))
    return out


# ============================================================================ 3. completion of hidden areas


@dataclass
class PartData:
    name: str
    fitted: F.Fitted                 # own + completed records, source px
    box: tuple                       # x0, y0, x1, y1 of the extent (source px)
    hidden_px: int = 0
    contour_w: float = 4.0
    offsets: list = field(default_factory=list)


def _flat_labels(A, f: F.Fitted):
    """Per pixel: index into the fit's FILL palette (ink pixels take their nearest flat colour)."""
    pal = [p["color"] for p in f.palette if p["kind"] == "fill"]
    cols = np.array([_hex_rgb(c) for c in pal])
    med = cv2.medianBlur(np.ascontiguousarray(A[..., :3]), 3).astype(float)
    lab = _lab(med)
    cl = _lab(cols[None])[0]
    d = ((lab[..., None, :] - cl[None, None]) ** 2).sum(-1)
    near = np.argmin(d, -1).astype(np.int32)
    inkm = F.ink_pixels(A[..., :3].astype(float))
    _, (iy, ix) = ndi.distance_transform_edt(inkm, return_indices=True)
    near = near[iy, ix]
    return near, pal


def _clip_polyline(P, Wd, mask, min_len=3):
    Pd, Wq = _densify(P, Wd, 1.5)
    H, W = mask.shape
    xi = np.clip(np.round(Pd[:, 0]).astype(int), 0, W - 1)
    yi = np.clip(np.round(Pd[:, 1]).astype(int), 0, H - 1)
    inside = mask[yi, xi] & (Pd[:, 0] >= 0) & (Pd[:, 0] < W) & (Pd[:, 1] >= 0) & (Pd[:, 1] < H)
    out = []
    a = None
    for i in range(len(inside) + 1):
        if i < len(inside) and inside[i]:
            if a is None:
                a = i
        elif a is not None:
            if i - a >= min_len:
                Q, Wr = _simplify(Pd[a:i], Wq[a:i])
                out.append((Q, Wr))
            a = None
    return out


def _corr(big, small):
    return correlate(big, small, mode="valid", method="fft")


def complete_part(name, f_part: F.Fitted, pm, pid, occluded, hide, A, flatlab, pal, cls_ink, cls_line,
                  donors=(), verbose=False, edge_with=None):
    """Fill what is hidden of one part (module docstring step 3). donors: [(mask, Fitted)] of other parts of
    the same material whose visible texture may also be cloned (a sleeve borrowing the shirt's plaid).
    Returns (PartData, hidden mask)."""
    H, W = pm.shape
    vis = pm == pid
    ink_hex = f_part.meta.get("ink", ink.INK)
    # ---- extent: what shows + closing across thin occluders + hand-drawn hide shapes, only where occluded,
    # smoothed so the new outline is a calm curve
    kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (71, 71))
    closed = cv2.morphologyEx(vis.astype(np.uint8), cv2.MORPH_CLOSE, kc).astype(bool)
    if name == "belt":   # the rope runs across: bridge it horizontally, following its own top and bottom
        closed = cv2.morphologyEx(vis.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 161), np.uint8)).astype(bool)
        hide = hide & closed
    elif hide.any():     # the hand-drawn guess is the authority; a small closing only evens out notches
        k41 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
        closed = cv2.morphologyEx(vis.astype(np.uint8), cv2.MORPH_CLOSE, k41).astype(bool)
        closed &= cv2.dilate(hide.astype(np.uint8), k41).astype(bool)
    cand = vis | ((closed | hide) & occluded)
    sm = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))).astype(bool)
    sm = cv2.morphologyEx(sm.astype(np.uint8), cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(bool) | vis
    ext_extra = sm & occluded & ~vis
    # keep only hidden pieces that touch the visible part by a real seam (no islands, no hair-thin bridges)
    lab_h0, n_h0 = ndi.label(ext_extra)
    touch = cv2.dilate(vis.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    ids, cnt = np.unique(lab_h0[touch & ext_extra], return_counts=True)
    keep = ids[(ids > 0) & (cnt >= 12)]
    hidden = np.isin(lab_h0, keep)
    ext = vis | hidden
    ext = vis | hidden
    ys, xs = np.nonzero(ext)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    bg_edge = ndi.distance_transform_edt(vis)
    cw = []
    for s in f_part.strokes:
        if s.color != ink_hex:
            continue
        Pp = np.asarray(s.pts)
        d = bg_edge[np.clip(Pp[:, 1].astype(int), 0, H - 1), np.clip(Pp[:, 0].astype(int), 0, W - 1)]
        if (d < 7).mean() > 0.6 and s.length > 30:
            cw.append(np.median(s.widths))
    contour_w = float(np.median(cw)) if len(cw) >= 3 else 4.6
    pd = PartData(name, f_part, box, int(hidden.sum()), contour_w)
    vals = flatlab[vis]
    cnt = np.bincount(vals, minlength=len(pal))
    own_cols = {pal[i] for i in np.nonzero(cnt > 0.03 * cnt.sum())[0]}
    line_cols = {p["color"] for p in f_part.palette if p["kind"] == "line"} | set(LINE_COLOURS)
    n_line = sum(1 for s_ in f_part.strokes if s_.color in line_cols)
    ok_col = own_cols | {ink_hex} | (line_cols if n_line >= 15 else set())
    fallback0 = int(np.bincount(vals, minlength=len(pal)).argmax())
    if not hidden.any() and edge_with is None:
        pd.fitted = F.Fitted(f_part.width, f_part.height, _recolour(f_part.fills, own_cols, pal[fallback0]),
                             list(f_part.blacks),
                             [s_ for s_ in f_part.strokes if s_.color in ok_col],
                             [d for d in f_part.dots if d.color in ok_col], f_part.palette, dict(f_part.meta))
        return pd, hidden

    def edge_of(m):
        return (ndi.distance_transform_edt(m) < 8) & m

    def interior_strokes(fz, m):
        dm = ndi.distance_transform_edt(m)
        out = []
        for s in fz.strokes:
            Pp = np.asarray(s.pts)
            d = dm[np.clip(Pp[:, 1].astype(int), 0, H - 1), np.clip(Pp[:, 0].astype(int), 0, W - 1)]
            if (d < 7).mean() > 0.5 and s.color == ink_hex and np.mean(s.widths) > 2.4 and name not in CLONE_OUTLINE:
                continue  # an outline: never cloned (except along a rope or a pole, where the offset runs with it)
            out.append(s)
        return out

    # the part's own colours (anything else under a few % is an anti-aliasing stray and is not cloned)
    src_strokes = [s for s in interior_strokes(f_part, vis) if s.color in ok_col or s.color == ink_hex]
    src_dots = [d for d in f_part.dots if d.color in ok_col]
    valid = vis & ~edge_of(vis) if name not in CLONE_OUTLINE else vis.copy()
    if valid.sum() < 200:
        valid = vis.copy()
    if name in SRC_COLOURS:   # e.g. the knee of a shin is trouser cloth: never clone the cuff or the skin there
        okc = [i for i, c in enumerate(pal) if c in SRC_COLOURS[name]]
        src_ok = cv2.erode(np.isin(flatlab, okc).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
        valid &= src_ok
    own_idx = [i for i, c in enumerate(pal) if c in own_cols]
    fallback = int(np.bincount(flatlab[vis], minlength=len(pal)).argmax())
    marks = ((cls_ink | cls_line) & valid).astype(np.float32)
    flat = np.where(vis, flatlab, -1)
    flat[vis & ~np.isin(flatlab, own_idx)] = fallback       # strays of a neighbour's colour are not cloned
    foreign = cv2.dilate((~np.isin(flatlab, own_idx)).astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
    for dm_, dz in donors:
        dv = dm_ & ~edge_of(dm_) & ~ext & ~foreign
        if name in SRC_COLOURS:
            dv &= src_ok
        valid |= dv
        marks[dv] = (cls_ink | cls_line)[dv]
        flat[dv] = flatlab[dv]
        def _in_dv(x, y):
            xi, yi = int(np.clip(round(x), 0, W - 1)), int(np.clip(round(y), 0, H - 1))
            return dv[yi, xi]
        src_strokes += [s for s in interior_strokes(dz, dm_) if s.color in ok_col and not s.closed
                        and all(_in_dv(x, y) for x, y in s.pts)]
        src_dots += [d for d in dz.dots if d.color in ok_col and _in_dv(d.x, d.y)]
    dist_in = ndi.distance_transform_edt(~vis)
    cell = 150 if donors else 90     # borrowed texture: bigger cells, fewer seams in the plaid
    Rmax = 300
    pad = Rmax + 60
    marksR = np.pad(marks, pad)
    validP = np.pad(valid, pad)
    flatP = np.pad(flat, pad, constant_values=-1)
    cloned_strokes, cloned_dots = [], []
    colours = [c for c in np.unique(flat[valid]) if c >= 0]

    def chunks_of(mask):
        out = []
        lab_h, nh = ndi.label(mask)
        for k in range(1, nh + 1):
            yy, xx = np.nonzero(lab_h == k)
            gy, gx = yy // cell, xx // cell
            for key in set(zip(gy.tolist(), gx.tolist())):
                sel = (gy == key[0]) & (gx == key[1])
                out.append((float(dist_in[yy[sel], xx[sel]].mean()), yy[sel], xx[sel]))
        out.sort(key=lambda c: c[0])
        return out

    todo = hidden.copy()
    for _round in range(4):
        if not todo.any():
            break
        for _, yy, xx in chunks_of(todo):
            if len(yy) < 6:
                flat[yy, xx] = fallback
                flatP[yy + pad, xx + pad] = fallback
                todo[yy, xx] = False
                continue
            cm = np.zeros((H, W), bool)
            cm[yy, xx] = True
            y0, y1, x0, x1 = yy.min(), yy.max() + 1, xx.min(), xx.max() + 1
            bw = 24
            by0, by1, bx0, bx1 = max(0, y0 - bw), min(H, y1 + bw), max(0, x0 - bw), min(W, x1 + bw)
            Cs = cm[by0:by1, bx0:bx1].astype(np.float32)
            near_c = ndi.binary_dilation(cm[by0:by1, bx0:bx1], iterations=bw)
            Bs = (near_c & validP[by0 + pad:by1 + pad, bx0 + pad:bx1 + pad]).astype(np.float32)
            R = Rmax if _round else int(min(Rmax, max(120, 2.0 * max(y1 - y0, x1 - x0))))
            gy0, gy1, gx0, gx1 = by0 + pad - R, by1 + pad + R, bx0 + pad - R, bx1 + pad + R
            Vg = validP[gy0:gy1, gx0:gx1].astype(np.float32)
            Mg = ndi.gaussian_filter(marksR[gy0:gy1, gx0:gx1], 1.5)
            Mb = Mg[R:-R, R:-R] * Bs
            cov = _corr(Vg, Cs) / max(Cs.sum(), 1)
            if Bs.sum() > 20:
                bval = _corr(Vg, Bs) / Bs.sum()
                A_ = _corr(Mg, Mb)
                Bv = _corr(Mg, Bs)
                dice = 2 * A_ / (Mb.sum() + Bv + 1e-3)
                Fg = flatP[gy0:gy1, gx0:gx1]
                Fb = Fg[R:-R, R:-R]
                agree = np.zeros_like(cov)
                for c in colours:
                    agree += _corr((Fg == c).astype(np.float32), ((Fb == c) * Bs).astype(np.float32))
                agree /= Bs.sum()
                score = (0.65 * dice + 0.35 * agree) if Mb.sum() > 15 else agree
                score = score * np.clip(bval, 0, 1)
            else:
                score = np.ones_like(cov) * 0.5
            vy, vx = np.mgrid[-R:R + 1, -R:R + 1]
            score = score * np.clip(cov, 0, 1) ** 3 - 0.0003 * np.hypot(vy, vx) / 10
            score[np.hypot(vy, vx) < 10] = -1
            iy, ix = np.unravel_index(int(np.argmax(score)), score.shape)
            v = (int(iy - R), int(ix - R))  # hidden pixel h takes the content of h + v
            sy, sx = yy + v[0], xx + v[1]
            got = validP[sy + pad, sx + pad]
            if cov[iy, ix] < 0.15 or _round == 3:
                got = np.ones_like(got) if cov[iy, ix] < 0.15 else got
            pd.offsets.append(((v if cov[iy, ix] >= 0.15 else None), float(cov[iy, ix]), int(got.sum())))
            gy_, gx_ = yy[got], xx[got]
            if cov[iy, ix] >= 0.15:
                src = flatP[sy[got] + pad, sx[got] + pad]
                flat[gy_, gx_] = np.where(src >= 0, src, fallback)
                marksR[gy_ + pad, gx_ + pad] = marksR[sy[got] + pad, sx[got] + pad]
                cg = np.zeros((H, W), bool)
                cg[gy_, gx_] = True
                clipm = cv2.dilate(cg.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                dx, dy = -v[1], -v[0]
                bx = (x0 - 4 + v[1], y0 - 4 + v[0], x1 + 4 + v[1], y1 + 4 + v[0])
                for s in src_strokes + cloned_strokes:
                    Pp = np.asarray(s.pts)
                    if (Pp[:, 0].max() < bx[0] or Pp[:, 0].min() > bx[2] or Pp[:, 1].max() < bx[1]
                            or Pp[:, 1].min() > bx[3]):
                        continue
                    for Q, Wq in _clip_polyline(Pp + [dx, dy], s.widths, clipm):
                        cloned_strokes.append(F.Stroke(s.color, Q.tolist(), Wq.tolist(), False, name))
                for d_ in src_dots + cloned_dots:
                    x, y = d_.x + dx, d_.y + dy
                    xi, yi = int(round(x)), int(round(y))
                    if 0 <= xi < W and 0 <= yi < H and cg[yi, xi]:
                        cloned_dots.append(F.Dot(x, y, d_.r, d_.color, name))
            else:
                flat[gy_, gx_] = fallback
            flatP[gy_ + pad, gx_ + pad] = flat[gy_, gx_]
            validP[gy_ + pad, gx_ + pad] = True
            todo[gy_, gx_] = False
    if todo.any():
        flat[todo] = fallback
    # ---- hidden fills, vectorised: base colour over the whole hidden area, then the other colours
    fills = []
    hid_d = cv2.dilate(hidden.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ext
    hv = flat[hidden]
    base = int(np.bincount(hv[hv >= 0]).argmax()) if (hv >= 0).any() else fallback
    rings = _rings(hid_d)
    if rings:
        fills.append(F.Fill(pal[base], rings, -2, name, float(hid_d.sum())))
    for c in np.unique(hv):
        if c < 0 or c == base:
            continue
        m = hidden & (flat == c)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
        if m.sum() < 25:
            continue
        m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & hid_d
        rings = _rings(m)
        if rings:
            fills.append(F.Fill(pal[c], rings, -1, name, float(m.sum())))
    # ---- the hidden stretch of the extent outline gets a contour at the part's own contour width
    contours = []
    cs, _ = cv2.findContours(ext.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    dist_vis = ndi.distance_transform_edt(~vis)
    if edge_with is not None:
        edge_near = cv2.dilate(edge_with.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        dist_own_ink = ndi.distance_transform_edt(~(cls_ink & vis))
        dist_any_ink = ndi.distance_transform_edt(~cls_ink)     # only where the drawing has a line there
    for c in (cs if name not in CLONE_OUTLINE else []):
        C = c[:, 0, :].astype(float)
        if len(C) < 20:
            continue
        C = np.stack([ndi.gaussian_filter1d(C[:, 0], 3, mode="wrap"),
                      ndi.gaussian_filter1d(C[:, 1], 3, mode="wrap")], 1)
        Cd = C[::3]
        xi = np.clip(np.round(Cd[:, 0]).astype(int), 0, W - 1)
        yi = np.clip(np.round(Cd[:, 1]).astype(int), 0, H - 1)
        flag = hidden[yi, xi] & (dist_vis[yi, xi] >= 2.0)
        if edge_with is not None:   # a real edge against a part behind, where the drawing has no ink of ours
            flag |= edge_near[yi, xi] & (dist_own_ink[yi, xi] > 5.0) & (dist_any_ink[yi, xi] < 4.0)
        if flag.all():
            contours.append(F.Stroke(ink_hex, Cd.tolist(), [contour_w] * len(Cd), True, name))
            continue
        k0 = int(np.argmin(flag))
        fl = np.roll(flag, -k0)
        Cr = np.roll(Cd, -k0, axis=0)
        a = None
        for i in range(len(fl) + 1):
            if i < len(fl) and fl[i]:
                a = i if a is None else a
            elif a is not None:
                seg = Cr[max(0, a - 3):min(len(Cr), i + 3)]
                if len(seg) >= 4:
                    contours.append(F.Stroke(ink_hex, seg.tolist(), [contour_w] * len(seg), False, name))
                a = None
    own_fills = _recolour(f_part.fills, own_cols, pal[fallback0])
    own_strokes = [s_ for s_ in f_part.strokes if s_.color in ok_col]
    own_dots = [d for d in f_part.dots if d.color in ok_col]
    f2 = F.Fitted(f_part.width, f_part.height, fills + own_fills, list(f_part.blacks),
                  cloned_strokes + own_strokes + contours, cloned_dots + own_dots,
                  f_part.palette, dict(f_part.meta))
    pd.fitted = f2
    if verbose:
        print(f"  {name}: hidden {int(hidden.sum())} px, {len(pd.offsets)} chunks, +{len(cloned_strokes)} strokes "
              f"+{len(cloned_dots)} dots +{len(contours)} contour runs (w {contour_w:.1f})")
    return pd, hidden


def _recolour(fills, own_cols, base):
    """A stray fill in a neighbour's colour (anti-aliasing at a part border) takes the part's own base colour
    instead of being dropped, so no hole opens where it was."""
    return [fl if (fl.color in own_cols or fl.area > 4000) else replace(fl, color=base) for fl in fills]


def _rings(m):
    if m.sum() < 10:
        return []
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = max(0, ys.min() - 2), ys.max() + 3, max(0, xs.min() - 2), xs.max() + 3
    return F._rings_from_mask(m[y0:y1, x0:x1], x0, y0, sigma=1.0, tol=0.45)


# parts of the same material whose visible texture a hidden area may borrow
DONORS = {"shin_l": ["thigh_l"], "shin_r": ["thigh_r"], "upper_arm_r": ["torso", "upper_arm_l"], "upper_arm_l": ["torso"], "neck": [], "hips": ["thigh_l", "thigh_r"],
          "forearm_r": ["forearm_l"], "forearm_l": ["forearm_r"]}


# borders with a part BEHIND that are real edges in the drawing (they get an outline where it has none)
EDGE_WITH = {"torso": ["upper_arm_l", "upper_arm_r"]}
CLONE_OUTLINE = ("belt",)
SRC_COLOURS = {"shin_l": ["#b47742"], "shin_r": ["#b47742"]}
SHIRT_PARTS = ("torso", "tail", "upper_arm_l", "upper_arm_r", "cuff_l", "cuff_r")


def hidden_masks():
    key = _src_hash()
    p = CACHE / f"hidden_{key}.npz"
    if not p.exists():
        build_parts()
    z = np.load(p)
    S = image().shape[:2]
    return {n: np.unpackbits(z[n])[:S[0] * S[1]].reshape(S).astype(bool) for n in z.files}


def hide_shapes(S):
    """Hand-drawn guesses of each part's hidden extent (only used where something covers the part)."""
    h = {n: np.zeros(S, bool) for n in ORDER}
    h["torso"] = _poly_mask(S, SH["torso_ext"])
    h["neck"] = _poly_mask(S, SH["neck_ext"])
    h["tail"] = _poly_mask(S, SH["tail_ext"])
    for s in ("l", "r"):
        h[f"upper_arm_{s}"] = _hull_mask(S, J[f"shoulder_{s}"], 100, J[f"elbow_{s}"], 95)
        h[f"forearm_{s}"] = _hull_mask(S, J[f"elbow_{s}"], 82, J[f"wrist_{s}"], JOINT_R[f"wrist_{s}"] - 4)
        trous = _poly_mask(S, SH["thigh_l_ext"]) | _poly_mask(S, SH["thigh_r_ext"]) | _poly_mask(S, SH["hips_ext"])
        h[f"thigh_{s}"] = _poly_mask(S, SH[f"thigh_{s}_ext"]) | (_disc_mask(S, J[f"hip_{s}"], JOINT_R[f"hip_{s}"] - 6) & trous)
        # the lower part of a joint continues up under the upper part's rounded end
        h[f"shin_{s}"] = _hull_mask(S, J[f"knee_{s}"], JOINT_R[f"knee_{s}"] - 6, J[f"ankle_{s}"], 50)
        h[f"foot_{s}"] = _hull_mask(S, J[f"ankle_{s}"], JOINT_R[f"ankle_{s}"] - 4, J[f"toe_{s}"], 40)
    h["oar"] = oar_corridor(S, pad=0)
    h["belt"] = _poly_mask(S, SH["belt_ext"])
    h["hips"] = _poly_mask(S, SH["hips_ext"]) | ((_disc_mask(S, J["hip_l"], JOINT_R["hip_l"] - 4)
                                                  | _disc_mask(S, J["hip_r"], JOINT_R["hip_r"] - 4))
                                                 & _below(S, P((0, 1290), (1520, 1290))) & trous)
    h["hips"] &= _below(S, P((0, 1298), (1520, 1302)))   # never above the rope's top edge
    return h


def build_parts(verbose=True) -> dict[str, PartData]:
    """Fit + split + complete (cached on disk by the hash of the image, fit.py and this half of the file)."""
    key = _src_hash()
    path = CACHE / f"parts_{key}.json"
    if path.exists():
        return _load_parts(path)
    t0 = time.perf_counter()
    A = image()
    pm, names = build_part_map()
    t1 = time.perf_counter()
    rank = {n: RANK[n] for n in ORDER}
    f = F.fit_image(FIGURE, part_map=pm, part_names=names, part_rank=rank, verbose=verbose)
    t2 = time.perf_counter()
    f.strokes = split_strokes(f.strokes, pm, names)
    pid0 = {n: i for i, n in names.items()}
    shirt_lab = np.where(np.isin(pm, [pid0[n] for n in SHIRT_PARTS]), pm, 0)
    _, (sy_, sx_) = ndi.distance_transform_edt(shirt_lab == 0, return_indices=True)
    line_cols = {p["color"] for p in f.palette if p["kind"] == "line"}
    for st_ in f.strokes:
        if st_.color in line_cols and st_.part not in SHIRT_PARTS:
            q = np.asarray(st_.pts)[len(st_.pts) // 2]
            yi, xi = int(np.clip(q[1], 0, pm.shape[0] - 1)), int(np.clip(q[0], 0, pm.shape[1] - 1))
            st_.part = names.get(int(shirt_lab[sy_[yi, xi], sx_[yi, xi]]), st_.part)
    for d_ in f.dots:
        if d_.color in line_cols and d_.part not in SHIRT_PARTS:
            yi, xi = int(np.clip(d_.y, 0, pm.shape[0] - 1)), int(np.clip(d_.x, 0, pm.shape[1] - 1))
            d_.part = names.get(int(shirt_lab[sy_[yi, xi], sx_[yi, xi]]), d_.part)
    flatlab, pal = _flat_labels(A, f)
    cls, inkm, line = class_map(A)
    S = pm.shape
    hs = hide_shapes(S)
    pid = {n: i for i, n in names.items()}
    parts = {}
    hidden = {}
    for n in ORDER:
        occl = np.isin(pm, [pid[m] for m in ORDER[RANK[n] + 1:]])
        donors = [(pm == pid[d], f.select(d)) for d in DONORS.get(n, ())]
        ew = np.isin(pm, [pid[m] for m in EDGE_WITH[n]]) if n in EDGE_WITH else None
        parts[n], hidden[n] = complete_part(n, f.select(n), pm, pid[n], occl, hs[n], A, flatlab, pal, inkm, line,
                                            donors, verbose, ew)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE / f"hidden_{key}.npz", **{n: np.packbits(m) for n, m in hidden.items()})
    t3 = time.perf_counter()
    meta = {"t_map": t1 - t0, "t_fit": t2 - t1, "t_complete": t3 - t2}
    if verbose:
        print(f"figure_rig: map {t1 - t0:.1f}s fit {t2 - t1:.1f}s complete {t3 - t2:.1f}s")
    CACHE.mkdir(parents=True, exist_ok=True)
    for old in CACHE.glob("*_*.*"):           # one fitted figure kept: drop stale builds
        if key not in old.name:
            old.unlink(missing_ok=True)
    _save_parts(path, parts, meta)
    np.save(CACHE / f"partmap_{key}.npy", pm)
    return _load_parts(path)


def _save_parts(path, parts, meta):
    d = {"meta": meta, "parts": {}}
    for n, p in parts.items():
        tmp = path.with_suffix(f".{n}.tmp")
        F.save(p.fitted, tmp)
        d["parts"][n] = {"fitted": json.loads(tmp.read_text()), "box": list(p.box), "hidden_px": p.hidden_px,
                         "contour_w": p.contour_w, "offsets": [[o[0], o[1], o[2]] for o in p.offsets]}
        tmp.unlink()
    path.write_text(json.dumps(d, separators=(",", ":")))


def _load_parts(path) -> dict[str, PartData]:
    d = json.loads(Path(path).read_text())
    out = {}
    for n, p in d["parts"].items():
        tmp = Path(path).with_suffix(f".{n}.tmp")
        tmp.write_text(json.dumps(p["fitted"]))
        fz = F.load(tmp)
        tmp.unlink()
        out[n] = PartData(n, fz, tuple(p["box"]), p["hidden_px"], p["contour_w"], p["offsets"])
    out["_meta"] = d.get("meta", {})
    return out


def part_map():
    key = _src_hash()
    p = CACHE / f"partmap_{key}.npy"
    if not p.exists():
        build_parts()
    return np.load(p)


# ============================================================================ 4. sprites

PIVOT = {
    "torso": "waist", "hips": "waist", "belt": "waist", "tail": "tail", "neck": "neck", "head": "head",
    "upper_arm_l": "shoulder_l", "cuff_l": "shoulder_l", "forearm_l": "elbow_l", "hand_l": "wrist_l",
    "upper_arm_r": "shoulder_r", "cuff_r": "shoulder_r", "forearm_r": "elbow_r", "hand_r": "wrist_r",
    "thigh_l": "hip_l", "shin_l": "knee_l", "foot_l": "ankle_l",
    "thigh_r": "hip_r", "shin_r": "knee_r", "foot_r": "ankle_r",
}


def _proj_axis(p):
    c, d, _ = _oar_geom()
    return c + d * ((np.asarray(p, float) - c) @ d)


GRIP_L = tuple(_proj_axis((690, 1575)))      # where the oar's axis runs through the lower fist
GRIP_R = tuple(_proj_axis((1185, 790)))      # ... and through the upper fist


def pivot_of(name):
    if name == "oar":
        return GRIP_L
    if name.startswith("hand_") and name.count("_") > 1:   # hand_l_open etc.
        name = name[:6]
    return J[PIVOT[name]]


def render_fitted(name: str, f: F.Fitted, pivot, box=None, pad=12.0) -> Sprite:
    """Draw a Fitted (source px) with the kit (fit.draw -> ink.stroke + rsvg) into a Sprite."""
    if box is None:
        xs, ys = [], []
        for fl in f.fills:
            for r in fl.rings:
                R = np.asarray(r)
                xs += [R[:, 0].min(), R[:, 0].max()]
                ys += [R[:, 1].min(), R[:, 1].max()]
        for s in f.strokes:
            Pp = np.asarray(s.pts)
            xs += [Pp[:, 0].min(), Pp[:, 0].max()]
            ys += [Pp[:, 1].min(), Pp[:, 1].max()]
        box = (min(xs), min(ys), max(xs), max(ys))
    cv = Canvas(box, scale=SCALE, pad=pad)
    F.draw(cv, f)
    sp = cv.sprite(name, pivot)
    return Sprite(name, sp.rgba, sp.pivot, PPU)


def _tf(f: F.Fitted, fn) -> F.Fitted:
    """Apply a point function (N x 2 -> N x 2, source px) to every record of a Fitted."""
    def P2(L):
        return fn(np.asarray(L, float)).tolist()
    fills = [F.Fill(fl.color, [P2(r) for r in fl.rings], fl.order, fl.part, fl.area) for fl in f.fills]
    blacks = [F.Black(b.color, [P2(r) for r in b.rings], b.part, b.area) for b in f.blacks]
    strokes = [F.Stroke(s.color, P2(s.pts), list(s.widths), s.closed, s.part) for s in f.strokes]
    D = fn(np.array([[d.x, d.y] for d in f.dots], float)) if f.dots else np.zeros((0, 2))
    dots = [F.Dot(float(p[0]), float(p[1]), d.r, d.color, d.part) for p, d in zip(D, f.dots)]
    return F.Fitted(f.width, f.height, fills, blacks, strokes, dots, f.palette, dict(f.meta))


# ---- wind: the hair streaming off the back of the skull and the shirt tail flap, as warps of the fitted
# data (the strokes keep their widths; only their paths move), pre-drawn at NW phases of one cycle
NW = 8


def hair_wind(phase: float):
    def fn(Pt):
        x, y = Pt[:, 0], Pt[:, 1]
        s = np.clip((x - 985.0) / 330.0, 0, 1) * (y < 500)
        ph = 2 * np.pi * phase - 2.4 * np.pi * s
        ph0 = -2.4 * np.pi * s                      # phase 0 is the drawing itself
        out = Pt.copy()
        out[:, 1] += 15.0 * s ** 1.6 * (np.sin(ph) - np.sin(ph0))
        out[:, 0] -= 9.0 * s ** 1.6 * 0.5 * (np.cos(ph) - np.cos(ph0))
        sl = np.clip((655.0 - x) / 95.0, 0, 1) * (y > 110) * (y < 360)      # the tuft on the far side
        out[:, 1] += 4.0 * sl ** 1.5 * (np.sin(2 * np.pi * phase + 1.3) - np.sin(1.3))
        return out
    return fn


def tail_wind(phase: float):
    def fn(Pt):
        x = Pt[:, 0]
        s = np.clip((x - 1050.0) / 440.0, 0, 1)
        ph = 2 * np.pi * phase - 2.6 * np.pi * s
        ph0 = -2.6 * np.pi * s
        out = Pt.copy()
        out[:, 1] += 24.0 * s ** 1.4 * (np.sin(ph) - np.sin(ph0))
        out[:, 0] -= 12.0 * s ** 1.5 * 0.5 * (np.cos(ph) - np.cos(ph0))
        return out
    return fn


# ============================================================================ 5. code-authored hands

def hand_stats(parts=None) -> dict:
    """What the fitted fists are made of: contour and interior line widths, skin and second-tone colours,
    stipple dots, hair-tick lengths. The open and pointing hands reuse these numbers exactly."""
    parts = parts or build_parts(verbose=False)
    out = {}
    fl, ticks, inner, dots = [], [], [], []
    for side in ("l", "r"):
        f = parts[f"hand_{side}"].fitted
        out[f"contour_w_{side}"] = parts[f"hand_{side}"].contour_w
        for x in f.fills:
            if x.order >= 0:
                fl.append((x.color, x.area))
        ink_hex = f.meta.get("ink", ink.INK)
        for s in f.strokes:
            if s.color == ink_hex and s.length < 26:
                ticks.append(s)
            elif s.color == ink_hex and s.length < 120:
                inner.append(np.median(s.widths))
        dots += f.dots
    area = {}
    for c, a in fl:
        area[c] = area.get(c, 0) + a
    cols = sorted(area, key=lambda c: -area[c])
    out["skin"] = cols[0]
    tot = sum(area.values())
    out["second"] = [c for c in cols[1:] if area[c] > 0.01 * tot][:2]
    out["contour_w"] = float(np.mean([out["contour_w_l"], out["contour_w_r"]]))
    out["inner_w"] = float(np.median(inner)) if inner else 3.0
    out["tick_w"] = float(np.median([np.median(s.widths) for s in ticks])) if ticks else 2.0
    out["tick_len"] = float(np.median([s.length for s in ticks])) if ticks else 12.0
    out["ticks"] = ticks
    out["dots"] = dots
    out["ink"] = parts["hand_l"].fitted.meta.get("ink", ink.INK)
    hand_area = sum(a for c, a in fl)
    out["tick_density"] = len(ticks) / max(hand_area, 1)
    out["dot_density"] = len(dots) / max(hand_area, 1)
    return out


def _lighten(hexc, k):
    c = _hex_rgb(hexc)
    c = c + (255 - c) * k
    return "#%02x%02x%02x" % tuple(int(round(v)) for v in c)


def _finger_poly(base, ang, length, w0, curl=0.0, n=3):
    """A chunky finger (the fist's sausage fingers) as a chain of n phalanges from `base` (local px), angle
    in deg (0 = down the hand, +v), width w0 tapering to 0.8*w0 with a slight swell at each knuckle.
    Returns (outline polygon, joint points, segment directions, widths at the joints)."""
    pts, dirs = [np.asarray(base, float)], []
    seg = [0.40, 0.33, 0.27][:n] if n == 3 else [0.55, 0.45]
    a = math.radians(ang)
    for k in range(n):
        d = np.array([math.sin(a), math.cos(a)])
        dirs.append(d)
        pts.append(pts[-1] + d * length * seg[k])
        a += math.radians(curl)
    pts = np.array(pts)
    ws = np.linspace(w0, 0.8 * w0, len(pts))
    ws[1:-1] *= 1.06
    L, R = [], []
    for i, p in enumerate(pts):
        if i == 0:
            d = dirs[0]
        elif i == len(pts) - 1:
            d = dirs[-1]
        else:
            d = dirs[i - 1] + dirs[i]
            d = d / np.linalg.norm(d)
        nrm = np.array([-d[1], d[0]])
        L.append(p + nrm * ws[i] / 2)
        R.append(p - nrm * ws[i] / 2)
    td = dirs[-1]
    tn = np.array([-td[1], td[0]])
    tip = [pts[-1] + (tn * math.cos(t) + td * math.sin(t) * 0.95) * ws[-1] / 2 for t in np.linspace(0, math.pi, 11)]
    poly = np.array(L + tip[1:-1] + R[::-1])
    return poly, pts, dirs, ws


def draw_hand(kind: str, side: str, stats=None, seed=0) -> F.Fitted:
    """An open splayed hand ('open') or a pointing hand ('point'), back of the hand to camera, in the fitted
    fist's own line widths, skin colour and marks: chunky sausage fingers in one continuous contour, doubled
    C-shaped crease ticks at every finger joint, knuckle arcs, pale outlined nails short of the tip (as on
    the toes), and hair ticks / stipple copied from the fist at the fist's density. Built in a local frame
    (u across, v down the hand from the wrist) and laid onto the rest forearm direction at the wrist."""
    st = stats or hand_stats()
    rng = np.random.default_rng(seed + (0 if side == "l" else 7))
    sg = 1.0 if side == "l" else -1.0     # thumb side: the two hands are mirror images
    if kind == "open":
        fingers = [(-66, 146, -22, 142, 48, 4), (-21, 160, -6, 156, 50, 4), (24, 156, 9, 146, 47, 4),
                   (66, 138, 25, 114, 42, 5)]
        thumb = (-84, 58, -60, 122, 52, 12)
        palm = np.array([(-62, -6), (62, -6), (86, 60), (92, 118), (78, 150), (30, 168), (-20, 172), (-66, 160),
                         (-92, 126), (-90, 60)], float)
    else:
        fingers = [(-60, 146, -4, 168, 48, 1)]
        thumb = (-80, 80, -26, 100, 52, 22)
        palm = np.array([(-62, -6), (62, -6), (86, 60), (90, 118), (80, 150), (30, 160), (-20, 162), (-66, 156),
                         (-90, 126), (-88, 60)], float)
    S = 4.0
    skin = st["skin"]
    ink_hex = st["ink"]
    cw = st["contour_w"]
    iw = st["inner_w"]
    tw = st["tick_w"]
    palm[:, 0] *= sg
    shapes = [palm]
    fingers_geo = []
    for (u, v, a, L, w, c) in fingers:
        poly, J_, D_, ws = _finger_poly((u * sg, v), a * sg, L, w, c * sg)
        shapes.append(poly)
        fingers_geo.append((J_, D_, ws))
    tu, tv, ta, tl, tw0, tc = thumb
    tpoly, TJ, TD, TW = _finger_poly((tu * sg, tv), ta * sg, tl, tw0, tc * sg, n=2)
    shapes.append(tpoly)
    curled = []
    if kind == "point":
        # three fingers folded into the palm, seen from the back: a row of short sausages under the knuckles
        for k, (u, w, h) in enumerate(((-14, 50, 64), (32, 48, 60), (72, 42, 50))):
            c = np.array([u * sg, 168 + 4 * k])
            knob = np.array([c + [w / 2 * math.cos(t), h / 2 * math.sin(t)] for t in np.linspace(0, 2 * math.pi, 32, endpoint=False)])
            shapes.append(knob)
            curled.append((c, w, h))
    allp = np.vstack(shapes)
    lo = allp.min(0) - 20
    hi = allp.max(0) + 20
    Wm, Hm = int((hi[0] - lo[0]) * S), int((hi[1] - lo[1]) * S)
    m = np.zeros((Hm, Wm), np.uint8)
    for sh in shapes:
        cv2.fillPoly(m, [np.round((sh - lo) * S).astype(np.int32)], 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    C = max(cs, key=len)[:, 0, :].astype(float) / S + lo
    C = np.stack([ndi.gaussian_filter1d(C[:, 0], 5, mode="wrap"), ndi.gaussian_filter1d(C[:, 1], 5, mode="wrap")], 1)[::5]
    fills, strokes, dots = [], [], []
    fills.append(F.Fill(skin, [C.tolist()], 0, "hand"))
    # outline: one continuous line, open across the wrist (skin over skin there)
    keep = C[:, 1] > 16
    k0 = int(np.argmin(keep))
    Cr = np.roll(C, -k0, axis=0)
    kr = np.roll(keep, -k0)
    idx = np.nonzero(kr)[0]
    seg = Cr[idx.min():idx.max() + 1]
    strokes.append(F.Stroke(ink_hex, seg.tolist(), [cw] * len(seg), False, "hand"))
    nail_fill = _lighten(skin, 0.38)

    def arc(c, d, half, bow, w):
        nrm = np.array([-d[1], d[0]])
        pts = [c + nrm * half * t + d * bow * (1 - t * t) for t in np.linspace(-1, 1, 5)]
        strokes.append(F.Stroke(ink_hex, np.array(pts).tolist(), [w] * 5, False, "hand"))

    for J_, D_, ws in fingers_geo + [(TJ, TD, TW)]:
        for i in range(1, len(J_) - 1):           # doubled crease ticks at each finger joint
            d = D_[i - 1] + D_[i]
            d /= np.linalg.norm(d)
            for off, half in ((-4.0, 0.30), (4.5, 0.22)):
                arc(J_[i] + d * off + np.array([-d[1], d[0]]) * ws[i] * 0.04 * rng.normal(), d, ws[i] * half, -3.5, tw)
        d = D_[-1]                                  # nail: pale, outlined, short of the tip
        nrm = np.array([-d[1], d[0]])
        cN = J_[-1] - d * ws[-1] * 0.40
        nl = np.array([cN + nrm * ws[-1] * 0.29 * math.cos(t) + d * ws[-1] * 0.34 * math.sin(t)
                       for t in np.linspace(0, 2 * math.pi, 18, endpoint=False)])
        fills.append(F.Fill(nail_fill, [nl.tolist()], 2, "hand"))
        strokes.append(F.Stroke(ink_hex, np.vstack([nl, nl[:1]]).tolist(), [tw] * (len(nl) + 1), True, "hand"))
    for J_, D_, ws in fingers_geo:                 # knuckle arcs on the back of the hand
        arc(J_[0] - D_[0] * 10, D_[0], ws[0] * 0.32, -6.0, iw)
    for c, w, h in curled:                         # the folded fingers: their lower outline and a crease
        lower = np.array([c + [w / 2 * math.cos(t), h / 2 * math.sin(t)] for t in np.linspace(0.15, math.pi - 0.15, 9)])
        strokes.append(F.Stroke(ink_hex, lower.tolist(), [cw * 0.9] * len(lower), False, "hand"))
        arc(c + [0, -h * 0.12], np.array([0.0, 1.0]), w * 0.28, -4.0, tw)
    if kind == "point":                             # the thumb lies over the folded fingers: its inner edge
        poly = tpoly
        inner = poly[len(poly) // 2:][::-1] if sg > 0 else poly[:len(poly) // 2]
        strokes.append(F.Stroke(ink_hex, inner[1:-1].tolist(), [cw * 0.9] * (len(inner) - 2), False, "hand"))
    for J_, D_, ws in fingers_geo[:4]:              # tendons fanning to the knuckles (the fist's fold weight)
        b = J_[0]
        p0 = np.array([b[0] * 0.35, 40.0])
        strokes.append(F.Stroke(ink_hex, [p0.tolist(), ((p0 + b) / 2 + [2.0 * sg, 0]).tolist(), (b - D_[0] * 34).tolist()],
                                [tw * 0.85] * 3, False, "hand"))
    # hair ticks and stipple: copies of the fist's own short marks at the fist's density, on the back of the hand
    palm32 = palm.astype(np.float32)
    inside = lambda q: (cv2.pointPolygonTest(palm32, (float(q[0]), float(q[1])), True) > 6  # noqa: E731
                        or (q[0] ** 2 + q[1] ** 2) < 56 ** 2)
    area_back = cv2.contourArea(palm32)
    n_t = int(st["tick_density"] * (area_back + 0.6 * math.pi * 56 ** 2) * 1.6)
    pool = st["ticks"]
    placed = tries = 0
    while placed < n_t and pool and tries < n_t * 30:
        tries += 1
        s_ = pool[rng.integers(len(pool))]
        Pp = np.asarray(s_.pts, float)
        c = np.array([rng.uniform(-80, 80), rng.uniform(-56, 150)])
        Q = Pp - Pp.mean(0) + c
        if all(inside(q) for q in Q):
            strokes.append(F.Stroke(s_.color, Q.tolist(), list(s_.widths), False, "hand"))
            placed += 1
    for _ in range(int(st["dot_density"] * area_back)):
        if not st["dots"]:
            break
        d = st["dots"][rng.integers(len(st["dots"]))]
        c = np.array([rng.uniform(-85, 85), rng.uniform(0, 160)])
        if inside(c):
            dots.append(F.Dot(float(c[0]), float(c[1]), d.r, d.color, "hand"))
    # wrist base: a disc as wide as the forearm's end, so a hand drawn over it hides the forearm's cut end
    base = np.array([[60 * math.cos(t), 60 * math.sin(t)] for t in np.linspace(0, 2 * math.pi, 40, endpoint=False)])
    fills.insert(0, F.Fill(skin, [base.tolist()], -1, "hand"))
    f = F.Fitted(0, 0, fills, [], strokes, dots, [], {"ink": ink_hex})
    wr = np.asarray(J[f"wrist_{side}"], float)
    el = np.asarray(J[f"elbow_{side}"], float)
    v = (wr - el) / np.linalg.norm(wr - el)
    u = np.array([-v[1], v[0]])
    return _tf(f, lambda Pt: wr + Pt[:, :1] * u + Pt[:, 1:2] * v)


# ============================================================================ 6. sprites

def _kit_hash():
    h = hashlib.sha1(_src_hash().encode())
    h.update(HERE.read_bytes())
    for m in (ink, F):
        h.update(Path(m.__file__).read_bytes())
    return h.hexdigest()[:16]


def _cached(fn):
    try:
        from toon.stage.spritecache import cached_sprite
    except ImportError:
        return fn
    return cached_sprite(fn)


@_cached
def _build_sprites(key: str) -> dict:
    parts = build_parts(verbose=False)
    sp = {}
    for n in ORDER:
        sp[n] = render_fitted(n, parts[n].fitted, pivot_of(n))
    for k in range(NW):
        ph = k / NW
        sp[f"head_w{k}"] = render_fitted(f"head_w{k}", _tf(parts["head"].fitted, hair_wind(ph)), pivot_of("head"))
        sp[f"tail_w{k}"] = render_fitted(f"tail_w{k}", _tf(parts["tail"].fitted, tail_wind(ph)), pivot_of("tail"))
    st = hand_stats(parts)
    for side in ("l", "r"):
        for kind in ("open", "point"):
            sp[f"hand_{side}_{kind}"] = render_fitted(f"hand_{side}_{kind}", draw_hand(kind, side, st), J[f"wrist_{side}"])
        sp[f"hand_{side}_grip"] = sp[f"hand_{side}"]
    return sp


_SP: dict = {}
HEADS: dict[str, str] = {"captain": "head"}   # head name -> sprite key (wind variants: key + "_w{k}")


def sprites() -> dict[str, Sprite]:
    if not _SP:
        _SP.update(_build_sprites(_kit_hash()))
    return _SP


def register_head(name: str, sprite: Sprite, wind_variants: list[Sprite] | None = None) -> None:
    """Drop in another head. The sprite's pivot must sit on the neck joint (HEAD_PIVOT in this drawing's
    source px, i.e. where the jaw meets the neck), drawn at PPU sprite px per design unit, in this figure's
    rest orientation. Optional wind_variants: NW sprites for the hair cycle."""
    sp = sprites()
    sp[f"head_{name}"] = sprite
    for k, s in enumerate(wind_variants or []):
        sp[f"head_{name}_w{k}"] = s
    HEADS[name] = f"head_{name}"


def head_from_fitted(name: str, f: F.Fitted, pivot_src) -> Sprite:
    """A head given as fitted data (source px of its own drawing) with its neck pivot -> a rig head sprite."""
    return render_fitted(f"head_{name}", f, pivot_src)


# ============================================================================ 7. the rig

def _u(p, q=(0.0, 0.0)):
    return ((np.asarray(p, float) - np.asarray(q, float)) * K)


def _bones():
    b = []

    def add(name, parent, joint, parent_joint, sprite=None):
        off = (0.0, 0.0) if parent is None else tuple(_u(J[joint], J[parent_joint]))
        b.append(Bone(name, parent, off, sprite if sprite is not None else name, RANK.get(sprite or name, 0)))
    add("hips", None, "waist", None)
    add("belt", "hips", "waist", "waist")
    add("torso", "hips", "waist", "waist")
    add("tail", "torso", "tail", "waist")
    add("neck", "torso", "neck", "waist")
    add("head", "neck", "head", "neck")
    for s in ("l", "r"):
        add(f"upper_arm_{s}", "torso", f"shoulder_{s}", "waist")
        add(f"cuff_{s}", f"upper_arm_{s}", f"shoulder_{s}", f"shoulder_{s}")
        add(f"forearm_{s}", f"upper_arm_{s}", f"elbow_{s}", f"shoulder_{s}")
        add(f"hand_{s}", f"forearm_{s}", f"wrist_{s}", f"elbow_{s}")
        add(f"thigh_{s}", "hips", f"hip_{s}", "waist")
        add(f"shin_{s}", f"thigh_{s}", f"knee_{s}", f"hip_{s}")
        add(f"foot_{s}", f"shin_{s}", f"ankle_{s}", f"knee_{s}")
    return b


BONES = _bones()
REST_DIR = {}
for _s in ("l", "r"):
    REST_DIR[f"upper_arm_{_s}"] = _u(J[f"elbow_{_s}"], J[f"shoulder_{_s}"])
    REST_DIR[f"forearm_{_s}"] = _u(J[f"wrist_{_s}"], J[f"elbow_{_s}"])
    REST_DIR[f"thigh_{_s}"] = _u(J[f"knee_{_s}"], J[f"hip_{_s}"])
    REST_DIR[f"shin_{_s}"] = _u(J[f"ankle_{_s}"], J[f"knee_{_s}"])
LEN = {k: float(np.linalg.norm(v)) for k, v in REST_DIR.items()}


def _rest_bend(a, m, b):
    a, m, b = (np.asarray(J[x], float) for x in (a, m, b))
    d1, d2 = b - a, m - a
    return float(np.sign(d1[0] * d2[1] - d1[1] * d2[0]))


BEND = {s: _rest_bend(f"shoulder_{s}", f"elbow_{s}", f"wrist_{s}") for s in ("l", "r")}
BEND.update({f"leg_{s}": _rest_bend(f"hip_{s}", f"knee_{s}", f"ankle_{s}") for s in ("l", "r")})


def _ik(a, target, l1, l2, sign):
    """Two-bone IK that keeps the middle joint on the same side as in the drawing."""
    for bend in (1, -1):
        a1, a2, mid = ik2(a, target, l1, l2, bend)
        d1 = np.asarray(target, float) - np.asarray(a, float)
        d2 = mid - np.asarray(a, float)
        if np.sign(d1[0] * d2[1] - d1[1] * d2[0]) == sign or abs(d1[0] * d2[1] - d1[1] * d2[0]) < 1e-6:
            return a1, a2, mid
    return a1, a2, mid


@dataclass
class Oar:
    """The oar prop. held=True: it rides with the body (rest pose + the torso's sway and the lower
    shoulder's lift) and both fists are solved onto it. held=False: x, y (world, the lower grip point) and
    rot (deg, clockwise from the drawing) place it freely (see oar_flight)."""
    held: bool = True
    x: float = 0.0
    y: float = 0.0
    rot: float = 0.0
    dx: float = 0.0       # extra shift / tilt while held
    dy: float = 0.0
    drot: float = 0.0


OAR_COM = tuple(np.asarray(_proj_axis((660, 1640)), float))   # balance point, a little below the lower grip


def oar_flight(t: float, g0, rot0: float, v=(-1500.0, -650.0), spin=140.0, gravity=2600.0) -> Oar:
    """A thrown oar t seconds after release: its balance point flies on a parabola while it spins about it.
    g0 = world position of the lower grip at release, rot0 its rotation then."""
    com_off = _u(OAR_COM, GRIP_L)
    com0 = np.asarray(g0, float) + rot(rot0) @ com_off
    com = com0 + np.asarray(v) * t + np.array([0.0, 0.5 * gravity * t * t])
    r = rot0 + spin * t
    g = com - rot(r) @ com_off
    return Oar(False, float(g[0]), float(g[1]), r)


_RIG: list = []


def rig() -> Rig:
    if not _RIG:
        _RIG.append(Rig(BONES, sprites()))
    return _RIG[0]


def rest_world(name: str, root=(0.0, 0.0)):
    """World position (design units) of a joint of the drawing when the waist sits at root."""
    return np.asarray(root, float) + _u(J[name], J["waist"])


def pose(head: str = "captain", wind: float = 0.0, lean: float = 0.0, head_tilt: float = 0.0,
         breath: float = 0.0, shrug: float = 0.0, shrug_r: float | None = None, shrug_lift: float = 38.0,
         chuckle: float = 0.0, hips=(0.0, 0.0), hips_rot: float = 0.0, hands=("grip", "grip"),
         reach: dict | None = None, hand_targets: dict | None = None, wrist: dict | None = None,
         oar: Oar | None = None, show_oar: bool = True, root=(0.0, 0.0), z: float = 0.0, tail: float | None = None,
         tail_rot: float = 0.0, feet: dict | None = None, angles: dict | None = None, order: dict | None = None,
         tag: str = "lead") -> list[Placed]:
    """Pose the captain; returns the flat Placed list (world units; the waist of the drawing sits at root).

    head        registered head name (HEADS; register_head adds more)
    wind        wind phase (cycles): hair streaming and shirt-tail flap (NW drawn phases)
    lean        torso rotation, deg clockwise (+ = top of the body back, away from where he faces)
    head_tilt   head rotation, deg clockwise (+ = chin up / head back); the neck takes 30%
    breath      breathing phase (cycles): chest rises, shoulders lift a little
    shrug       0..1 lifts the shoulders (shrug_r for the right one; default 0.7 x shrug), shrug_lift units
    chuckle     0..1 phase of a silent chuckle (chest, head and shoulders bounce three times)
    hips        (dx, dy) of the pelvis (weight shift); legs are solved with the feet planted
    hands       ('grip'|'open'|'point', same) for the (screen-left, screen-right) hands
    reach       {'l': (angle_deg, frac)}: free-hand wrist target from the shoulder, angle in screen space
                (0 = screen right, -90 = straight up, 180 = screen left), frac of the full arm length
    hand_targets {'l': (x, y)} world wrist targets (instead of reach); wrist {'l': deg} bends a free hand
    oar         Oar(); held -> the gripping fists are solved onto it; free -> placed where given
    feet        {'l': (dx, dy)} moves a planted foot; angles: extra local bone rotations; order: draw-order
                overrides {bone: order}
    """
    R = rig()
    sp = R.sprites
    angles = dict(angles or {})
    root = np.asarray(root, float)
    b = math.sin(2 * math.pi * breath)
    ch = math.sin(2 * math.pi * chuckle * 3) * (1 - abs(2 * chuckle - 1)) if chuckle else 0.0
    sr = 0.7 * shrug if shrug_r is None else shrug_r
    angles["hips"] = angles.get("hips", 0.0) + hips_rot
    angles["torso"] = angles.get("torso", 0.0) + lean + 0.35 * b - 0.6 * ch
    angles["neck"] = angles.get("neck", 0.0) + 0.3 * head_tilt
    angles["head"] = angles.get("head", 0.0) + 0.7 * head_tilt + 1.5 * ch - 0.25 * lean
    angles["tail"] = angles.get("tail", 0.0) + tail_rot
    offsets = {
        "torso": (0.0, -2.2 * b - 5.0 * ch),
        "neck": (0.0, -0.6 * b - 1.5 * ch),
        "upper_arm_l": (0.0, -shrug_lift * shrug - 2.0 * b - 4.0 * ch),
        "upper_arm_r": (0.0, -shrug_lift * sr - 2.0 * b - 4.0 * ch),
    }
    hip_root = root + np.asarray(hips, float)
    sol = R.solve(angles, hip_root, offsets=offsets)
    world: dict[str, float] = {}
    # ---- legs: feet planted where the drawing has them
    for s in ("l", "r"):
        H_ = sol[f"thigh_{s}"][0]
        A_ = rest_world(f"ankle_{s}", root) + np.asarray((feet or {}).get(s, (0.0, 0.0)), float)
        a1, a2, _ = _ik(H_, A_, LEN[f"thigh_{s}"], LEN[f"shin_{s}"], BEND[f"leg_{s}"])
        world[f"thigh_{s}"] = a1 - dir_angle(REST_DIR[f"thigh_{s}"])
        world[f"shin_{s}"] = a2 - dir_angle(REST_DIR[f"shin_{s}"])
        world[f"foot_{s}"] = angles.get(f"foot_{s}", 0.0)
    # ---- the oar
    oar = oar or Oar()
    if oar.held:
        # rides with the torso (as if leaning on it) and lifts with the lower shoulder
        tpos, tang = sol["torso"]
        gl_rest = _u(GRIP_L, J["waist"])
        g = tpos + rot(0.55 * tang) @ gl_rest + np.array([0.0, -0.8 * shrug_lift * shrug - 1.5 * b - 3.0 * ch])
        g = g + np.array([oar.dx, oar.dy])
        orot = 0.55 * tang + oar.drot
        oar = Oar(True, float(g[0]), float(g[1]), orot)
    grips = {"l": np.array([oar.x, oar.y]), "r": np.array([oar.x, oar.y]) + rot(oar.rot) @ _u(GRIP_R, GRIP_L)}
    gpts = {"l": GRIP_L, "r": GRIP_R}
    # ---- arms
    for i, s in enumerate(("l", "r")):
        kind = hands[i]
        S_ = sol[f"upper_arm_{s}"][0]
        if kind == "grip":
            th = oar.rot
            wr = grips[s] - rot(th) @ _u(gpts[s], J[f"wrist_{s}"])
        elif hand_targets and s in hand_targets:
            wr = root + np.asarray(hand_targets[s], float)
            th = None
        else:
            ang, frac = (reach or {}).get(s, (100.0 if s == "l" else 80.0, 0.9))
            a = math.radians(ang)
            wr = S_ + np.array([math.cos(a), math.sin(a)]) * frac * (LEN[f"upper_arm_{s}"] + LEN[f"forearm_{s}"])
            th = None
        a1, a2, _ = _ik(S_, wr, LEN[f"upper_arm_{s}"], LEN[f"forearm_{s}"], BEND[s])
        world[f"upper_arm_{s}"] = a1 - dir_angle(REST_DIR[f"upper_arm_{s}"])
        world[f"forearm_{s}"] = a2 - dir_angle(REST_DIR[f"forearm_{s}"])
        world[f"hand_{s}"] = th if th is not None else world[f"forearm_{s}"] + (wrist or {}).get(s, 0.0)
    sol = R.solve(angles, hip_root, world=world, offsets=offsets)
    # ---- sprites for this pose
    hk = HEADS.get(head, head)
    wk = int(math.floor((wind % 1.0) * NW)) % NW
    swap = {"head": f"{hk}_w{wk}" if f"{hk}_w{wk}" in sp else hk,
            "tail": f"tail_w{int(math.floor(((wind if tail is None else tail) % 1.0) * NW)) % NW}",
            "hand_l": f"hand_l_{hands[0]}", "hand_r": f"hand_r_{hands[1]}"}
    extra = []
    if show_oar:
        extra.append((RANK["oar"], Placed(sp["oar"], oar.x, oar.y, z, rotation=oar.rot, tag="prop")))
    if order:
        for n, o in order.items():
            R.bones[n].order = o
    pl = R.place(sol, z, swap=swap, extra=extra, tag=tag)
    if order:
        for n in order:
            R.bones[n].order = RANK.get(R.bones[n].sprite, 0)
    pose.last = {"oar": oar, "sol": sol}
    return pl


# ============================================================================ 8. presets

def _spring(tau, freq=16.0, damp=8.0):
    if tau <= 0:
        return 0.0
    return 1.0 - math.exp(-damp * tau) * math.cos(freq * tau)


def _snap(tau, rate=16.0):
    """0 -> 1 in a couple of frames with a settle and no overshoot (the house snap)."""
    if tau <= 0:
        return 0.0
    return 1.0 - math.exp(-rate * tau) * (1.0 + rate * tau)


def idle_kw(t: float) -> dict:
    """Breathing (3.6 s), a slow weight shift between the feet (5.2 s), the head drifting against it, and the
    wind in the hair and the shirt tail."""
    sw = math.sin(2 * math.pi * t / 5.2)
    sw2 = math.sin(2 * math.pi * t / 5.2 + 1.1)
    return dict(breath=t / 3.6, wind=t * 1.15, tail=t * 1.4 + 0.3, hips=(9.0 * sw, 3.0 + 2.5 * (1 - sw2)),
                lean=1.3 * sw, head_tilt=-1.6 * sw + 0.6 * math.sin(2 * math.pi * t / 2.9), tail_rot=1.5 * sw2)


def oar_idle(t: float = 0.0, root=(0.0, 0.0), z: float = 0.0, **kw) -> list[Placed]:
    return pose(root=root, z=z, **{**idle_kw(t), **kw})


def shrug_kw(t: float, t0: float = 0.25) -> dict:
    """A shrug: the shoulders snap up (2-3 frames), the head cocks and the chest leans in, hold ~0.8 s, settle."""
    up = _snap(t - t0)
    down = _snap(t - t0 - 0.9, 9.0)
    k = up * (1 - down)
    kw = idle_kw(t)
    kw.update(shrug=k, shrug_r=0.75 * k, head_tilt=kw["head_tilt"] - 9.0 * k, lean=kw["lean"] - 2.5 * k,
              hips=(kw["hips"][0], kw["hips"][1] + 4.0 * k))
    return kw


def oar_shrug(t: float = 0.0, root=(0.0, 0.0), z: float = 0.0, **kw) -> list[Placed]:
    return pose(root=root, z=z, **{**shrug_kw(t), **kw})


def chuckle_kw(t: float, dur: float = 1.2) -> dict:
    """A silent chuckle: three bounces of the chest, head and shoulders, the head tipped back a little."""
    kw = idle_kw(t)
    c = min(max(t / dur, 0.0), 1.0)
    env = math.sin(math.pi * c)
    kw.update(chuckle=c if 0 < c < 1 else 0.0, head_tilt=kw["head_tilt"] + 4.0 * env, lean=kw["lean"] + 1.5 * env,
              shrug=0.25 * env * (0.5 + 0.5 * math.sin(2 * math.pi * 3 * c)))
    return kw


def chuckle(t: float = 0.0, root=(0.0, 0.0), z: float = 0.0, **kw) -> list[Placed]:
    return pose(root=root, z=z, **{**chuckle_kw(t), **kw})


LETGO_T = 0.2     # release time inside let_go_arms_up


def _rest_reach(s):
    d = np.asarray(J[f"wrist_{s}"], float) - np.asarray(J[f"shoulder_{s}"], float)
    return math.degrees(math.atan2(d[1], d[0])), float(np.linalg.norm(d) * K / (LEN[f"upper_arm_{s}"] + LEN[f"forearm_{s}"]))


REST_REACH = {s: _rest_reach(s) for s in ("l", "r")}


def let_go_kw(t: float, t_rel: float = LETGO_T, root=(0.0, 0.0)) -> dict:
    """Hands leave the oar and both arms are thrown up and out, the body rocks back, the head goes back;
    the oar, let go, spins away and falls. A small anticipation dip before the release."""
    kw = idle_kw(t)
    pre = _snap(t - (t_rel - 0.16), 20.0) * (1 - _snap(t - t_rel, 22.0))     # anticipation: a dip
    k = _snap(t - t_rel, 18.0)
    sp_ = _spring(t - t_rel, 15.0, 7.0)
    k2 = k + 0.15 * (sp_ - k)                                                  # a touch of follow-through
    kw.update(hips=(kw["hips"][0] - 14.0 * k, kw["hips"][1] + 8.0 * pre + 6.0 * k), lean=kw["lean"] + 11.0 * k2 - 2.0 * pre,
              head_tilt=kw["head_tilt"] + 9.0 * k2, shrug=0.5 * k, shrug_r=0.45 * k)
    if t < t_rel:
        kw.update(hands=("grip", "grip"))
        kw["oar"] = Oar(dy=6.0 * pre)
        return kw
    # where the oar was at the release
    pose(root=root, **{**let_go_kw(t_rel - 1e-3, t_rel, root), "hands": ("grip", "grip")})
    o = pose.last["oar"]
    kw["oar"] = oar_flight(t - t_rel, (o.x, o.y), o.rot)
    a = _snap(t - t_rel, 14.0)
    lerp = lambda p, q: p + (q - p) * a  # noqa: E731
    kw.update(hands=("open", "open"),
              reach={"l": (lerp(REST_REACH["l"][0], 214.0 - 6 * (sp_ - k)), lerp(REST_REACH["l"][1], 0.96)),
                     "r": (lerp(REST_REACH["r"][0], -36.0 + 6 * (sp_ - k)), lerp(REST_REACH["r"][1], 0.95))},
              wrist={"l": -10.0 * a, "r": 10.0 * a})
    return kw


def let_go_arms_up(t: float = 0.6, root=(0.0, 0.0), z: float = 0.0, **kw) -> list[Placed]:
    return pose(root=root, z=z, **{**let_go_kw(t, root=root), **kw})


def point_kw(t: float, t0: float = 0.15) -> dict:
    """The screen-left arm swings out straight and points at the horizon (screen left, a little up); the
    other fist keeps the oar. The head turns into the point."""
    kw = idle_kw(t)
    a = _snap(t - t0, 14.0)
    kw.update(hands=("point" if a > 0.25 else "grip", "grip"),
              reach={"l": (REST_REACH["l"][0] + (186.0 - REST_REACH["l"][0]) * a,
                           REST_REACH["l"][1] + (0.985 - REST_REACH["l"][1]) * a)}, head_tilt=kw["head_tilt"] - 3.0 * a,
              lean=kw["lean"] - 3.0 * a, shrug=0.2 * a, wrist={"l": -6.0 * a})
    if a <= 0.25:
        kw["hands"] = ("grip", "grip")
        kw.pop("reach")
    return kw


def point(t: float = 0.6, root=(0.0, 0.0), z: float = 0.0, **kw) -> list[Placed]:
    return pose(root=root, z=z, **{**point_kw(t), **kw})


PRESETS = {"oar_idle": oar_idle, "oar_shrug": oar_shrug, "chuckle": chuckle, "let_go_arms_up": let_go_arms_up,
           "point": point}


# ============================================================================ 9. sheets (python -m ... sheets)

def composite(placed: list[Placed], size, center, zoom, bg=None) -> np.ndarray:
    """Straight-alpha RGBA composite of Placed sprites (a checking compositor; staging owns the real one)."""
    W, H = size
    acc = np.zeros((H, W, 4), np.float32)
    items = sorted(enumerate(placed), key=lambda t: (-t[1].z, t[0]))
    for _, p in items:
        s = p.sprite
        kk = 1.0 / s.px_per_unit
        Rm = rot(p.rotation) @ np.diag([p.scale_x * kk, p.scale_y * kk])
        M = zoom * Rm
        t = zoom * (np.array([p.x, p.y]) - np.asarray(center) - Rm @ np.asarray(s.pivot)) + np.array([W / 2, H / 2])
        prem = s.rgba.astype(np.float32) / 255.0
        prem[..., :3] *= prem[..., 3:4]
        f = math.sqrt(abs(np.linalg.det(M)))
        if f < 0.7:
            g = f / 0.9
            prem = cv2.resize(prem, None, fx=g, fy=g, interpolation=cv2.INTER_AREA)
            M = M / g
            t = zoom * (np.array([p.x, p.y]) - np.asarray(center)) + np.array([W / 2, H / 2]) - M @ (np.asarray(s.pivot) * g)
        A_ = np.hstack([M, t[:, None]]).astype(np.float32)
        w = cv2.warpAffine(prem, A_, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        a = w[..., 3:4] * p.opacity
        acc = acc * (1 - a) + w * p.opacity
    rgb = acc[..., :3] / np.maximum(acc[..., 3:4], 1e-6)
    out = np.dstack([rgb, acc[..., 3:4]])
    out = (np.clip(out, 0, 1) * 255).astype(np.uint8)
    if bg is not None:
        a = out[..., 3:4] / 255.0
        return (out[..., :3] * a + np.asarray(bg, float) * (1 - a)).astype(np.uint8)
    return out


COBALT = (31, 79, 184)


def _label(img, text, xy=(10, 8), size=28, color=(255, 255, 255)):
    from PIL import ImageDraw, ImageFont
    im = Image.fromarray(img) if isinstance(img, np.ndarray) else img
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
    except OSError:
        font = ImageFont.load_default()
    for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
        d.text((xy[0] + dx, xy[1] + dy), text, fill=(0, 0, 0), font=font)
    d.text(xy, text, fill=color, font=font)
    return np.array(im)


def rest_frame() -> np.ndarray:
    """The rig in the drawing's own pose, composited in the drawing's pixel frame (RGBA)."""
    A = image()
    H, W = A.shape[:2]
    pl = pose(oar=Oar(), hands=("grip", "grip"))
    c = rest_world("waist") + _u((W / 2, H / 2), J["waist"])
    return composite(pl, (W, H), c, 1.0 / K)


def sheet_target_vs_code(path):
    A = image()
    t0 = time.perf_counter()
    R_ = rest_frame()
    t_comp = time.perf_counter() - t0
    m = F.measure(A, R_)
    bg = np.asarray(COBALT, float)
    left = F.over(A, bg).astype(np.uint8)
    right = F.over(R_, bg).astype(np.uint8)
    diff = F.diff_image(m)
    H, W = A.shape[:2]
    gap = 24
    out = np.full((H + 120, 3 * W + 2 * gap, 3), 245, np.uint8)
    out[120:, :W] = left
    out[120:, W + gap:2 * W + gap] = right
    out[120:, 2 * W + 2 * gap:] = diff
    txt = (f"target (figure_oar.png)    |    assembled rig, rest pose (all {len(ORDER)} parts + oar, drawn by code)    |    "
           f"difference (red = ink lost, blue = ink added)")
    out = _label(out, txt, (20, 14), 34, (20, 20, 20))
    txt2 = (f"ink precision {m['ink_precision']:.4f}   ink recall {m['ink_recall']:.4f}   SSIM {m['ssim']:.4f}   "
            f"SSIM in figure {m['ssim_figure']:.4f}   colour error dE {m['dE']:.2f}   MAE {m['mae_rgb']:.2f}")
    out = _label(out, txt2, (20, 62), 34, (20, 20, 20))
    Image.fromarray(out).save(path)
    return m, t_comp


def sheet_parts(path):
    parts = build_parts(verbose=False)
    hid = hidden_masks()
    sp = sprites()
    tiles = []
    for n in ORDER + ["hand_l_open", "hand_r_open", "hand_l_point", "hand_r_point"]:
        s = sp[n]
        a = s.rgba.astype(float) / 255.0
        img = (a[..., :3] * a[..., 3:4] + np.asarray(COBALT) / 255.0 * (1 - a[..., 3:4]))
        img = (img * 255).astype(np.uint8).copy()
        if n in hid:   # outline the completed (hidden in the drawing) area in yellow
            box = parts[n].box
            pad = 12
            m = hid[n]
            if m.any():
                x0, y0 = box[0] - pad, box[1] - pad
                sub = m[max(0, y0):, max(0, x0):]
                Hs, Ws = img.shape[:2]
                mm = cv2.resize(sub.astype(np.uint8), None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
                mm = mm[:Hs, :Ws]
                full = np.zeros((Hs, Ws), np.uint8)
                oy, ox = int(round((max(0, y0) - y0) * SCALE)), int(round((max(0, x0) - x0) * SCALE))
                full[oy:oy + mm.shape[0], ox:ox + mm.shape[1]] = mm[:Hs - oy, :Ws - ox]
                cs, _ = cv2.findContours(full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(img, cs, -1, (255, 230, 0), 3)
        px, py = s.pivot
        cv2.drawMarker(img, (int(px), int(py)), (255, 30, 30), cv2.MARKER_CROSS, 40, 5)
        cv2.circle(img, (int(px), int(py)), 10, (255, 30, 30), 3)
        tiles.append((n, img))
    th = 520
    rows, row, wsum = [], [], 0
    for n, img in tiles:
        k = th / img.shape[0] if img.shape[0] > th else 1.0
        k = min(k, 700 / img.shape[1])
        im2 = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        canvas = np.full((th + 40, im2.shape[1] + 20, 3), 245, np.uint8)
        canvas[40:40 + im2.shape[0], 10:10 + im2.shape[1]] = im2
        canvas = _label(canvas, n, (12, 6), 26, (20, 20, 20))
        if wsum + canvas.shape[1] > 3600 and row:
            rows.append(row)
            row, wsum = [], 0
        row.append(canvas)
        wsum += canvas.shape[1]
    rows.append(row)
    Wt = max(sum(c.shape[1] for c in r) for r in rows)
    out = np.full((sum(th + 40 for _ in rows) + 70, Wt, 3), 245, np.uint8)
    out = _label(out, "parts alone, rest orientation. red cross = pivot; yellow outline = area hidden in the "
                      "drawing and completed in code (fills, marks and outline)", (16, 14), 32, (20, 20, 20))
    y = 70
    for r in rows:
        x = 0
        for c in r:
            out[y:y + c.shape[0], x:x + c.shape[1]] = c
            x += c.shape[1]
        y += th + 40
    Image.fromarray(out).save(path)


def _frame(pl, size=(900, 1240), zoom=0.56, center=(-40.0, -110.0), bg=COBALT):
    return composite(pl, size, center, zoom, bg)


def _silhouette(pl, size=(900, 1240), zoom=0.56, center=(-40.0, -110.0)):
    rgba = composite(pl, size, center, zoom)
    a = rgba[..., 3:4] / 255.0
    return (255 * (1 - a) * np.ones(3)).astype(np.uint8)


def sheet_poses(path):
    cols = []
    for name, fn in PRESETS.items():
        for t in ((0.4, 2.2) if name == "oar_idle" else (0.45, 1.1) if name in ("oar_shrug", "chuckle")
                  else (0.32, 1.0) if name == "let_go_arms_up" else (0.1, 0.8)):
            pl = fn(t)
            a = _frame(pl)
            b = _silhouette(pl)
            tile = np.hstack([a, b])
            tile = _label(tile, f"{name}  t={t:.2f}s", (12, 8), 30)
            cols.append(tile)
    rows = [np.hstack([cols[i], np.full((cols[i].shape[0], 16, 3), 245, np.uint8), cols[i + 1]])
            for i in range(0, len(cols), 2)]
    out = np.vstack([np.vstack([r, np.full((16, r.shape[1], 3), 245, np.uint8)]) for r in rows])
    Image.fromarray(out).save(path)


def sheet_let_go(path, n=8):
    ts = np.linspace(LETGO_T - 0.12, LETGO_T + 0.9, n)
    tiles = []
    for i, t in enumerate(ts):
        pl = let_go_arms_up(float(t))
        im = _frame(pl, size=(620, 1000), zoom=0.33, center=(-60.0, -60.0))
        tiles.append(_label(im, f"{i + 1}  t={t - LETGO_T:+.2f}s", (10, 8), 28))
    out = np.vstack([np.hstack(tiles[:n // 2]), np.hstack(tiles[n // 2:])])
    Image.fromarray(out).save(path)


def make_sheets():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    build_parts()
    t1 = time.perf_counter()
    sprites()
    t2 = time.perf_counter()
    m, tc = sheet_target_vs_code(OUT / "figure_target_vs_code.png")
    sheet_parts(OUT / "parts_exploded.png")
    sheet_poses(OUT / "poses.png")
    sheet_let_go(OUT / "let_go_sequence.png")
    t3 = time.perf_counter()
    tp = time.perf_counter()
    for i in range(24):
        oar_idle(i / 24)
    tpose = (time.perf_counter() - tp) / 24
    print({k: round(v, 4) for k, v in m.items() if isinstance(v, float)})
    print(f"parts {t1 - t0:.1f}s sprites {t2 - t1:.1f}s sheets {t3 - t2:.1f}s pose() {tpose * 1000:.1f} ms")


# ============================================================================ 10. rig_test film (stage module)
# uv run python -m toon.stage.render toon.films.gen_test.figure_rig      -> films/gen-test/out/rig/rig_test.mp4
# idle (0-2.6 s) > shrug + chuckle (2.6-4.7 s) > let go, arms up, the oar flung away (4.7-7.5 s), flat cobalt card.

fps = 24
total_frames = int(7.5 * fps)
out_path = OUT / "rig_test.mp4"
audio = None
FILM_ROOT = (0.0, 120.0)
T_SHRUG, T_CHUCKLE, T_RELEASE = 2.75, 3.55, 5.0


def film_kw(t: float) -> dict:
    if t < T_RELEASE - 0.3:
        kw = shrug_kw(t, T_SHRUG)
        c = (t - T_CHUCKLE) / 1.0
        if 0 < c < 1:
            env = math.sin(math.pi * c)
            kw.update(chuckle=c, head_tilt=kw["head_tilt"] + 4.0 * env, lean=kw["lean"] + 1.5 * env)
        return kw
    return let_go_kw(t - (T_RELEASE - LETGO_T), root=FILM_ROOT) | {k: v for k, v in idle_kw(t).items()
                                                                 if k in ("breath", "wind", "tail")}


def film_scene(i: int):
    t = i / fps
    return pose(root=FILM_ROOT, **film_kw(t))


def film_camera(i: int) -> Camera:
    t = i / fps
    push = 0.035 * min(1.0, t / 7.5)
    return Camera(x=0.0, y=-60.0, zoom=0.70 + push)


def prewarm():
    sprites()


def _timeline():
    from toon.stage import Shot, Timeline
    tl = Timeline(total_frames=total_frames)
    tl.add(Shot(0, total_frames, film_scene, film_camera, background=COBALT, name="rig test"))
    return tl


try:
    from toon.stage.finish import FinishParams as _FP
    timeline = _timeline()
    frame_spec = timeline.frame_spec
    shots = timeline.shot_ranges()
    finish = _FP(ink_soften_px=0.25, unsharp_amount=0.0, rim_amount=0.0, mottle_amount=0.006, mottle_size_px=40.0,
                 chroma_blur_px=0.0, saturation=1.0, warmth=0.0, black_lift=(0.0, 0.0, 0.0), bloom_threshold=0.92,
                 bloom_amount=0.06, vignette=0.08, grain_amount=0.008, grain_size_px=1.2)
except ImportError:   # the drawing side works without the stage
    pass


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "sheets":
    make_sheets()
