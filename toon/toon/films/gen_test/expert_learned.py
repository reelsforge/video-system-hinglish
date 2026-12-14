"""THE EXPERT, drawn in code from the learned kit (toon.draw.learned). No image of him exists.

    PYTHONPATH=. uv run python -m toon.films.gen_test.expert_learned      (writes out/learned/)

    from toon.films.gen_test import expert_learned as X
    f = X.expert("pursed")                       # Fitted, parts labelled like the captain
    rgba = X.compose({"eyes": "smug"}, base="deflated")   # mixes work as for the captain

Design (our own sketch, films/kontiki-full/out/design/sketch_expert.png, option A "bow-back"): a tall
narrow plank head (W/H 0.42), eye line 0.27, nose base 0.45, mouth 0.55, a long prow chin; small eyes
behind round pince-nez on a cord; slick black centre-parted hair as one solid black mass with a few
highlight strokes; thin sharp nose; tiny pursed mouth; no beard; a pipe; stiff white collar, dark frock
coat, gold waistcoat. Palette from palette_cast.png: skin #f09d9a, hair ink, coat #2e2430, gold #e9b532.

Every mark is a fitted mark from our captain drawings, placed by landmarks, warped, recoloured and
varied by the kit; only the head outline, the hair mass outline, clothes outlines and the props
(pince-nez, pipe) are authored here as geometry, drawn with the fitted line weights.
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from toon.draw import fit as F
from toon.draw import ink
from toon.draw import learned as L
from toon.films.gen_test import captain_fit as C

OUT = C.ROOT / "films" / "gen-test" / "out" / "learned"
EXPRS = ["pursed", "laughing", "lecture", "deflated"]

PAL = {
    "skin": "#f09d9a", "shade": "#c9666b", "blush": "#de6464", "eye_white": "#e4dcf0", "ink": "#170b08",
    "hair": "#170b08", "hair_hi": "#5d4f6e", "teeth": "#f4ead2", "tongue": "#e8707a", "mouth_red": "#c8484a",
    "gold": "#e9b532", "coat": "#2e2430", "coat_line": "#6a5a76", "collar": "#f6f1e6", "beard": "#f09d9a",
    "pipe": "#4a2a1c", "pipe_dark": "#2a160e", "glass": "#170b08",
}

# ---- proportions (canvas = the captain bust frame, 1744 x 2336 source px)
CX = 872.0
CROWN, CHIN = 112.0, 1472.0
HH = CHIN - CROWN                        # 1360 px
EYE_Y = CROWN + 0.27 * HH                # 479
NOSE_Y = CROWN + 0.45 * HH               # 724
MOUTH_Y = CROWN + 0.55 * HH              # 860
EYE_DX = 0.09 * HH                       # eye centres at CX -/+ 122
EAR_TOP, EAR_H = CROWN + 0.30 * HH, 0.15 * HH

OUTLINE = [(872, 110), (985, 120), (1072, 162), (1128, 238), (1152, 330), (1157, 410), (1144, 466), (1160, 540),
           (1166, 610), (1150, 700), (1146, 800), (1136, 920), (1118, 1060), (1094, 1180), (1066, 1262), (1060, 1300),
           (1014, 1386), (946, 1450), (872, 1476), (798, 1450), (730, 1386), (684, 1300), (678, 1262), (650, 1180),
           (626, 1060), (608, 920), (598, 800), (594, 700), (578, 610), (584, 540), (600, 466), (587, 410), (592, 330),
           (616, 238), (672, 162), (760, 120)]

HAIR = [(578, 470), (574, 350), (582, 252), (636, 156), (738, 96), (872, 72), (1006, 96), (1108, 156), (1162, 252),
        (1170, 350), (1166, 470), (1150, 476), (1140, 370), (1110, 296), (1052, 248), (962, 226), (900, 232),
        (872, 254), (844, 232), (782, 226), (692, 248), (634, 296), (604, 370), (594, 476)]
HAIR_COMB = [[(860, 92), (770, 120), (690, 170), (630, 250), (606, 340)],
             [(884, 92), (974, 120), (1054, 170), (1114, 250), (1138, 340)]]
HAIR_FLOWS = [[(872, 90), (760, 130), (660, 200), (600, 320)], [(872, 90), (984, 130), (1084, 200), (1144, 320)],
              [(872, 160), (780, 200), (680, 280)], [(872, 160), (964, 200), (1064, 280)]]


def _arc(cx, cy, rx, ry, a0, a1, n=24):
    t = np.radians(np.linspace(a0, a1, n))
    return np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], 1)


def _xf(f: F.Fitted, rot=0.0, dx=0.0, dy=0.0, about=(CX, 1500.0)) -> F.Fitted:
    if not (rot or dx or dy):
        return f
    R = L._rot(rot)
    a = np.asarray(about, float)
    return L.map_fitted(f, lambda P: (np.asarray(P, float) - a) @ R.T + a + [dx, dy])


# ------------------------------------------------------------------------------------------ props

def pince_nez(eye_dy=0.0, seed=0) -> F.Fitted:
    """Two round lenses, a sprung bridge and a cord, in the fitted interior line weight (~4.5 px)."""
    rng = np.random.default_rng(seed)
    s = []
    for cx in (CX - EYE_DX, CX + EYE_DX):
        R = 98 + rng.normal(0, 1)
        P = _arc(cx, EYE_Y + 4 + eye_dy, R, R * 0.97, 0, 360, 40)[:-1]
        s.append(F.Stroke(PAL["glass"], P.tolist(), [5.2] * len(P), True, "glasses"))
        g = _arc(cx, EYE_Y + 4 + eye_dy, R - 20, R - 20, 200, 232, 6)  # a glint on the glass
        s.append(F.Stroke("#ffffff", g.tolist(), [5.0, 5.5, 5.5, 5.5, 5.0, 4.0], False, "glasses"))
    br = np.array([[CX - EYE_DX + 92, EYE_Y - 22 + eye_dy], [CX - 12, EYE_Y - 44 + eye_dy], [CX + 12, EYE_Y - 44 + eye_dy],
                   [CX + EYE_DX - 92, EYE_Y - 22 + eye_dy]])
    s.append(F.Stroke(PAL["glass"], br.tolist(), [5.0, 5.6, 5.6, 5.0], False, "glasses"))
    cord = np.array([[CX + EYE_DX + 96, EYE_Y + 14 + eye_dy], [CX + EYE_DX + 110, EYE_Y + 160], [1108, 900],
                     [1096, 1160], [1066, 1420], [1010, 1560], [990, 1640]])
    s.append(F.Stroke(PAL["glass"], cord.tolist(), [3.2] * len(cord), False, "glasses"))
    return F.Fitted(1744, 2336, strokes=s)


def pipe(mouth=(CX + 26, MOUTH_Y + 4), rot=0.0, lift=0.0) -> F.Fitted:
    """A short straight briar: stem from the mouth corner down-left to a bowl, ink outlined."""
    a = np.asarray(mouth, float)
    # in the pipe's own frame: stem along -x, bowl at the end, bowl opening up
    stem = np.array([[0, -7], [-210, -9], [-210, 9], [0, 7]], float)
    bowl = np.array([[-200, -40], [-282, -40], [-286, 10], [-272, 44], [-240, 56], [-208, 44], [-196, 10]], float)
    rim = _arc(-241, -40, 43, 11, 0, 360, 24)[:-1]
    base_rot = 24.0 + rot

    R = L._rot(base_rot)
    tf = lambda P: (np.asarray(P, float) * [1, 1]) @ R.T + a + [0, -lift]  # noqa: E731
    f = F.Fitted(1744, 2336)
    f.blacks.append(L.black_poly(tf(stem), PAL["pipe_dark"], "pipe", smooth=False))
    f.fills.append(L.fill_poly(tf(bowl), PAL["pipe"], "pipe", 0))
    f.blacks.append(L.black_poly(tf(rim), PAL["pipe_dark"], "pipe"))
    band = np.array([[-200, -9.5], [-214, -9.5], [-214, 9.5], [-200, 9.5]])
    f.fills.append(L.fill_poly(tf(band), PAL["gold"], "pipe", 1, smooth=False))
    C2 = ink.catmull_rom(tf(bowl), True, 3.0)
    f.strokes.append(F.Stroke(PAL["ink"], C2[::3].tolist(), [5.4] * len(C2[::3]), True, "pipe"))
    hl = tf(np.array([[-270, -12], [-266, 18], [-254, 36]]))
    f.strokes.append(F.Stroke("#8a5a40", hl.tolist(), [5, 6, 4], False, "pipe"))
    return f


def body(seed=0) -> F.Fitted:
    """Neck, a tall stiff white wing collar, black cravat, gold waistcoat, dark frock coat (bust crop)."""
    f = F.Fitted(1744, 2336)
    ink_c = PAL["ink"]
    neck = [(786, 1360), (958, 1360), (968, 1620), (776, 1620)]
    f.fills.append(L.fill_poly(neck, PAL["skin"], "neck", 0, smooth=False))
    f.fills.append(L.fill_poly([(786, 1420), (958, 1420), (950, 1500), (872, 1530), (794, 1500)], PAL["shade"], "neck", 1))
    for P in ([(792, 1440), (786, 1560)], [(954, 1440), (962, 1560)]):
        f.strokes.append(F.Stroke(ink_c, np.asarray(P, float).tolist(), [6.6, 7.2], False, "neck"))
    coat = [(110, 2336), (150, 2000), (290, 1800), (520, 1680), (720, 1620), (1024, 1620), (1224, 1680), (1454, 1800),
            (1594, 2000), (1634, 2336)]
    f.fills.append(L.fill_poly(coat, PAL["coat"], "shirt", 0))
    vest = [(716, 1640), (1028, 1640), (1150, 2336), (594, 2336)]
    f.fills.append(L.fill_poly(vest, PAL["gold"], "shirt", 1, smooth=False))
    lap_l = [(716, 1628), (800, 1800), (742, 2336), (520, 2336), (520, 1880), (610, 1700)]
    lap_r = [(1028, 1628), (944, 1800), (1002, 2336), (1224, 2336), (1224, 1880), (1134, 1700)]
    f.fills.append(L.fill_poly(lap_l, PAL["coat"], "shirt", 2, smooth=False))
    f.fills.append(L.fill_poly(lap_r, PAL["coat"], "shirt", 2, smooth=False))
    collar_l = [(780, 1470), (872, 1530), (872, 1650), (770, 1700), (690, 1650), (720, 1540)]
    collar_r = [(964, 1470), (872, 1530), (872, 1650), (974, 1700), (1054, 1650), (1024, 1540)]
    f.fills.append(L.fill_poly(collar_l, PAL["collar"], "shirt", 3, smooth=False))
    f.fills.append(L.fill_poly(collar_r, PAL["collar"], "shirt", 3, smooth=False))
    tie = [(828, 1610), (916, 1610), (902, 1690), (960, 1770), (872, 1748), (784, 1770), (842, 1690)]
    f.blacks.append(L.black_poly(tie, ink_c, "shirt"))
    lines = ((collar_l, True, 6.6), (collar_r, True, 6.6), (lap_l[:4], False, 7.4), (lap_r[:4], False, 7.4),
             (coat[1:-1], False, 7.8), ([(594, 2336), (716, 1640)], False, 6.4), ([(1150, 2336), (1028, 1640)], False, 6.4))
    for poly, closed, w in lines:
        P = ink.catmull_rom(np.asarray(poly, float), closed, 6.0)
        P = P[:-1] if closed else P
        P = P[::2]
        f.strokes.append(F.Stroke(ink_c, P.tolist(), (w * (0.92 + 0.16 * np.sin(np.linspace(0, math.pi, len(P))))).tolist(),
                                  closed, "shirt"))
    for i, y in enumerate((1850, 1975, 2100, 2225)):
        c = _arc(872, y, 14, 14, 0, 360, 16)[:-1]
        f.fills.append(L.fill_poly(c, "#b8861a", "shirt", 4))
        f.strokes.append(F.Stroke(ink_c, c.tolist(), [4.2] * len(c), True, "shirt"))
    occ = L.Occupancy()
    occ.add_fitted(f)
    folds = L.cloth_folds(coat, [(380, 2000, 70, 240), (300, 2200, 80, 180), (1364, 2000, 110, 240), (1444, 2200, 100, 180),
                                 (560, 1800, 30, 160), (1184, 1800, 150, 160), (640, 2150, 95, 170), (1104, 2150, 85, 170),
                                 (470, 1880, 50, 150), (1274, 1880, 130, 150), (230, 2150, 75, 200), (1514, 2150, 105, 200),
                                 (420, 2280, 90, 120), (1324, 2280, 90, 120), (560, 2050, 85, 140), (1184, 2050, 95, 140)],
                          seed=seed, colour=PAL["coat_line"], part="shirt", occ=occ, scale=1.1)
    f.strokes += folds.strokes
    vfold = L.cloth_folds(vest, [(760, 1950, 80, 120), (990, 1950, 100, 120), (720, 2250, 85, 110), (1030, 2250, 95, 110)],
                          seed=seed + 1, colour=ink_c, part="shirt", occ=occ, scale=0.9)
    f.strokes += vfold.strokes
    ch = ink.catmull_rom(np.array([[700, 2060], [790, 2150], [872, 2160], [960, 2120]]), False, 8)
    f.strokes.append(F.Stroke("#b8861a", ch.tolist(), [5.0] * len(ch), False, "shirt"))
    return f


# ------------------------------------------------------------------------------------------ the head

def spec(expr: str = "pursed") -> dict:
    e = expr
    # his own eyes: small, round and pale behind the lenses (the captain's shock disc, shrunk and squashed),
    # hooded only for the lecture; the laugh squeezes them shut
    eye_tpl = {"pursed": "disc", "laughing": "squint", "lecture": "open_hooded", "deflated": "disc"}[e]
    eye_warp = {"pursed": {"sy": 0.78}, "laughing": {"sy": 0.9, "bend": 0.15}, "lecture": {"sy": 0.78},
                "deflated": {"sy": 0.7, "bend": -0.25, "taper": -0.3}}[e]
    eye_scale = {"disc": 0.36}.get(eye_tpl, 0.6)
    eye_detail = {"disc": 0.45}.get(eye_tpl, 0.24)
    feats = []
    for side, sgn in (("l", -1), ("r", 1)):
        feats.append(dict(template=f"eye.{eye_tpl}.{side}", part=f"eye_{side}", at=(CX + sgn * EYE_DX, EYE_Y),
                          scale=eye_scale, warp={**eye_warp, "sx": 0.85 * eye_warp.get("sx", 1.0)}, detail=eye_detail, seed=11 + sgn, drop_roles=("skin", "blush", "mouth_red", "tongue")))
        # brows: the captain's black wedge thinned to a line of brow, set higher in "lecture" on one side
        b_dy = {"pursed": 0, "laughing": -30, "lecture": (-84 if side == "r" else 6), "deflated": -24}[e]
        b_rot = {"pursed": 0, "laughing": 0, "lecture": (-8 if side == "r" else 4), "deflated": (-26 if side == "l" else 26)}[e]
        b_bend = {"pursed": 0.05, "laughing": 0.25, "lecture": (0.55 if side == "r" else -0.1), "deflated": -0.3}[e]
        feats.append(dict(template=f"brow.flat.{side}", part=f"brow_{side}", at=(CX + sgn * (EYE_DX + 8), EYE_Y - 112 + b_dy),
                          scale=0.6, rot=b_rot, warp={"sy": 0.55, "bend": b_bend}, detail=0.25, seed=21 + sgn,
                          keep_roles=("ink",)))
        # ears: the captain's ear, smaller and narrower, set on the plank's sides
        # ears: the captain's fuller (left) ear for both sides, the right one mirrored, smaller and narrower
        feats.append(dict(template="ear.l", part=f"ear_{side}", at=(CX + sgn * 322, EAR_TOP + EAR_H / 2 + 10),
                          scale=0.58, mirror=(side == "r"), warp={"sx": 0.9}, detail=0.55, seed=31 + sgn,
                          drop_roles=("hair", "beard", "own")))
    # the nose: the captain's long (shock) nose, thinned and sharpened
    feats.append(dict(template="nose.bulb", part="nose", at=(CX, NOSE_Y - 92), scale=0.52, warp={"sx": 0.52, "sy": 1.0, "taper": 0.35},
                      detail=0.6, seed=41, drop_roles=("beard", "teeth", "mouth_red", "skin", "blush", "tongue")))
    # the mouth
    if e == "laughing":
        # his laugh is the captain's grin re-cut: narrower, taller, no gold tooth (that is the captain's)
        feats.append(dict(template="mouth.grin", part="mouth", at=(CX, MOUTH_Y + 46), scale=0.33, warp={"sx": 0.72, "sy": 1.3, "bend": 0.1},
                          detail=0.8, seed=51, drop_roles=("beard", "hair", "skin", "own", "trousers"),
                          palette={"gold": PAL["teeth"]}))
    elif e != "pursed":
        mw = {"pursed": {"sx": 0.55, "pinch": 0.3, "bend": 0.0}, "lecture": {"sx": 0.8, "droop": -0.7, "bend": 0.15},
              "deflated": {"sx": 0.75, "bend": -0.6}}[e]
        feats.append(dict(template="mouth.closed", part="mouth", at=(CX, MOUTH_Y), scale=0.5, warp=mw, detail=0.9,
                          seed=52, drop_roles=("beard", "hair", "skin", "own", "trousers")))
    # nose-to-mouth folds and bags from the fitted wrinkle groups (thinned: he is younger)
    feats.append(dict(template="wrinkles.nasolabial.l", part="skin", at=(CX - 128, MOUTH_Y - 40), scale=0.75,
                      warp={"sx": 0.7, "sy": 1.1}, detail=0.5, seed=61))
    feats.append(dict(template="wrinkles.nasolabial.r", part="skin", at=(CX + 128, MOUTH_Y - 40), scale=0.75,
                      warp={"sx": 0.7, "sy": 1.1}, detail=0.4, seed=62))
    # cheek folds, crow's feet and the chin from the fitted groups, small and few (he is younger)
    for side, sgn in (("l", -1), ("r", 1)):
        feats.append(dict(template=f"wrinkles.cheek.{side}", part="skin", at=(CX + sgn * 232, 840), scale=0.55,
                          warp={"sx": 0.7}, detail=0.35, seed=81 + sgn))
    # (no crow's feet: the lenses sit there)
    shades = [  # hard-edged second tone, asymmetric (light from screen left), cut with corners like the
        # fitted ones: cheek hollow, the turned side plane of the long chin, socket beside the nose, under the jaw
        ([(616, 650), (652, 632), (676, 700), (670, 790), (650, 900), (628, 940), (620, 840)], "shade", "skin", False),
        ([(1152, 610), (1098, 596), (1070, 660), (1058, 760), (1060, 880), (1084, 960), (1104, 1040), (1132, 1000),
          (1146, 860)], "shade", "skin", False),
        ([(1114, 1040), (1134, 980), (1120, 1100), (1090, 1220), (1046, 1312), (994, 1386), (962, 1414), (990, 1340),
          (1040, 1250), (1080, 1150)], "shade", "skin", False),
        ([(900, 520), (932, 566), (930, 650), (906, 704), (898, 620)], "shade", "skin", False),
        ([(760, 1380), (872, 1418), (984, 1380), (956, 1426), (872, 1462), (788, 1426)], "shade", "skin", False),
        ([(602, 330), (640, 296), (648, 400), (630, 470), (606, 440)], "shade", "skin", False),
        ([(1142, 330), (1104, 296), (1096, 400), (1114, 470), (1138, 440)], "shade", "skin", False),
    ]
    forehead_lines = [[(700, 318), (786, 300), (872, 308), (958, 300), (1044, 318)]]
    sp = {
        "palette": PAL, "outline": OUTLINE, "contour_w": 7.8, "seed": 3,
        "contour_breaks": [(0.21, 0.245)],
        "shades": shades,
        "features": feats,
        "wrinkles": [dict(region=[(640, 250), (1100, 250), (1110, 380), (640, 380)], form_lines=forehead_lines,
                          spacing=32, n_rows=3, length=(50, 150),
                          gap=(26, 80), seed=7, amount={"pursed": 0.7, "laughing": 0.9, "lecture": 0.95, "deflated": 1.0}[e],
                          part="skin"),
                     # long form lines from the fitted wrinkle shapes: chin pad crease, cheek-to-jaw folds
                     dict(region=[(760, 930), (990, 930), (990, 1010), (760, 1010)],
                          form_lines=[[(808, 972), (872, 986), (936, 972)]], spacing=20, n_rows=1, length=(110, 140),
                          gap=(4, 8), seed=13, amount=1.0, part="skin"),
                     dict(region=[(640, 860), (800, 860), (820, 1340), (640, 1340)],
                          form_lines=[[(676, 900), (690, 1080), (740, 1260), (790, 1330)]], spacing=24, n_rows=1,
                          length=(140, 260), gap=(30, 70), seed=14, amount=1.0, part="skin", width=6.0),
                     dict(region=[(944, 860), (1104, 860), (1104, 1340), (924, 1340)],
                          form_lines=[[(1068, 900), (1054, 1080), (1004, 1260), (954, 1330)]], spacing=24, n_rows=1,
                          length=(140, 260), gap=(30, 70), seed=15, amount=1.0, part="skin", width=6.0)],
        "blush": [dict(centre=(CX - 150, MOUTH_Y - 160), rx=58, ry=34, n=38, seed=1, size_k=0.8),
                  dict(centre=(CX + 150, MOUTH_Y - 160), rx=58, ry=34, n=38, seed=2, size_k=0.8)],
        "hair": {"black": HAIR, "part_line": [(872, 82), (872, 160), (872, 236)], "part_w": 9,
                 "comb": dict(form_lines=HAIR_COMB, spacing=34, n_rows=2, length=(90, 210), gap=(30, 120), seed=5,
                              colour=PAL["hair_hi"], vocab_name="hair", amount=0.8)},
    }
    return sp


def _pucker(seed=0, n=8, r=(30, 50), centre=(CX, MOUTH_Y), size=1.0) -> F.Fitted:
    """A tiny pursed mouth: the captain's fitted nostril black, shrunk and turned, as the pucker hole, a
    small lip of mouth red around it, and pursing ticks radiating from it laid with fitted wrinkle shapes."""
    rng = np.random.default_rng(seed)
    K = L.kit()
    nose = K["nose.bulb"]
    blk = max(nose.fitted.blacks, key=lambda b: b.area)
    P0 = np.asarray(blk.rings[0], float)
    c0 = P0.mean(0)
    c = np.asarray(centre, float)
    ext = P0.max(0) - P0.min(0)
    k = 46.0 * size / max(ext)
    hole = (P0 - c0) @ L._rot(-62).T * [k * 1.25, k * 0.8] + c
    lip = _arc(c[0], c[1] + 2, 40 * size, 26 * size, 0, 360, 28)[:-1]
    lip = lip + rng.normal(0, 2.2, lip.shape)  # hand-cut, not a perfect oval
    out_f = [L.fill_poly(lip, PAL["mouth_red"], "mouth", 0)]
    out_b = [L.black_poly(hole, PAL["ink"], "mouth", smooth=False)]
    V = L.vocab("wrinkle")
    out = []
    for i in range(n):
        a = 2 * math.pi * (i + 0.5) / n + rng.normal(0, 0.12)
        if abs(math.sin(a)) < 0.25 and i % 2:   # fewer ticks at the corners
            continue
        A = c + np.array([math.cos(a), math.sin(a) * 0.68]) * r[0] * size
        B = c + np.array([math.cos(a), math.sin(a) * 0.68]) * (r[1] + rng.uniform(-6, 10)) * size
        P, w = L._lay(V[rng.integers(len(V))], A, B, 0.85)
        w = np.asarray(w) * np.linspace(1.0, 0.5, len(w))
        out.append(F.Stroke(PAL["ink"], P.tolist(), w.tolist(), False, "mouth"))
    ring = _arc(c[0], c[1] + 2, 40 * size, 26 * size, 0, 360, 28)[:-1]
    # upper lip line: a fitted mark along the top of the pucker
    out.append(L.mark_along([c + [-36 * size, -6 * size], c + [0, -20 * size], c + [36 * size, -6 * size]],
                            seed=seed + 7, width=5.0, colour=PAL["ink"], part="mouth", taper=(0.5, 0.5)))
    return F.Fitted(1744, 2336, fills=out_f, blacks=out_b, strokes=out)


def _pupils(look=(0.0, 0.0), size=30.0) -> F.Fitted:
    """Pupils for the small round eyes: the captain's fitted iris black, shrunk to a small disc."""
    K = L.kit()
    blk = max(K["eye.open_hooded.l"].fitted.blacks, key=lambda b: b.area)
    P0 = np.asarray(blk.rings[0], float)
    c0 = (P0.max(0) + P0.min(0)) / 2
    k = size / max(P0.max(0) - P0.min(0))
    f = F.Fitted(1744, 2336)
    for side, sgn in (("l", -1), ("r", 1)):
        c = np.array([CX + sgn * EYE_DX + look[0], EYE_Y + 4 + look[1]])
        f.blacks.append(L.black_poly((P0 - c0) * k + c, PAL["ink"], f"eye_{side}", smooth=False))
    return f


def _chin(seed=4) -> F.Fitted:
    """The prow chin's little 'v' cleft: two fitted wrinkle marks meeting at a point."""
    rng = np.random.default_rng(seed)
    V = L.vocab("wrinkle")
    out = []
    tip = np.array([CX, 1438.0])
    for sgn in (-1, 1):
        P, w = L._lay(V[rng.integers(len(V))], tip + [sgn * 30, -26], tip, 0.9)
        out.append(F.Stroke(PAL["ink"], P.tolist(), (np.asarray(w) * np.linspace(0.6, 1.0, len(w))).tolist(), False, "skin"))
    return F.Fitted(1744, 2336, strokes=out)


HEAD_PARTS = {"skin", "backing", "ear_l", "ear_r", "eye_l", "eye_r", "brow_l", "brow_r", "nose", "mouth", "hair",
              "glasses", "pipe"}


@lru_cache(maxsize=8)
def expert(expr: str = "pursed") -> F.Fitted:
    sp = spec(expr)
    b = body()
    sp["body"] = [b]
    f = L.build_head(sp)
    extra = []
    if expr == "pursed":
        extra.append(_pucker(1))
    if expr == "lecture":
        pass
    # pipe: + turns the bowl up (the laugh makes it jump, the lecture cocks it), - lets it droop
    pr = {"pursed": (0, 0), "laughing": (16, 30), "lecture": (12, 8), "deflated": (-40, -6)}[expr]
    extra.append(pipe(rot=pr[0], lift=pr[1]))
    extra.append(pince_nez(-10 if expr == "laughing" else 0))
    extra.append(_chin())
    if expr in ("pursed", "deflated"):
        extra.append(_pupils(look=(-10, 4) if expr == "pursed" else (0, 10)))
    # the nose's lit-side bridge: one long fitted mark from the brow down to the wing
    extra.append(F.Fitted(1744, 2336, strokes=[L.mark_along([(852, 440), (842, 560), (828, 668)], seed=12, width=6.2,
                                                            colour=PAL["ink"], part="nose", taper=(0.55, 0.9))]))
    f = L._merge(f, *extra)
    f.meta = {"ink": PAL["ink"], "built": True}
    # the head thrown back for the laugh: every head part turns and rises about the neck
    if expr == "laughing":
        head = F.Fitted(1744, 2336, [x for x in f.fills if x.part in HEAD_PARTS], [x for x in f.blacks if x.part in HEAD_PARTS],
                        [x for x in f.strokes if x.part in HEAD_PARTS], [x for x in f.dots if x.part in HEAD_PARTS])
        rest = F.Fitted(1744, 2336, [x for x in f.fills if x.part not in HEAD_PARTS], [x for x in f.blacks if x.part not in HEAD_PARTS],
                        [x for x in f.strokes if x.part not in HEAD_PARTS], [x for x in f.dots if x.part not in HEAD_PARTS])
        f = L._merge(_xf(head, rot=-5.0, dy=-24.0), rest)
        f.meta = {"ink": PAL["ink"], "built": True}
    return f


# his hair sits ON the skull (the captain's is behind it), so his layer order differs
ORDER = ["neck", "shirt", "ear_l", "ear_r", "backing", "skin", "nose", "eye_l", "eye_r", "brow_l", "brow_r",
         "mouth", "hair", "glasses", "pipe"]


def compose(state=None, base="pursed", moves=None, scale=C.SCALE, background=None):
    return C.compose(state or {}, base, moves, scale=scale, background=background, source=expert, order=ORDER)


def sprites(expr="pursed", state=None):
    return C.sprites(expr, state, source=expert, name="expert", order=ORDER)


# ------------------------------------------------------------------------------------------ sheets + measurements

def _label(img, text, xy=(14, 10), size=30):
    C._label(img, text, xy, size)


def kit_sheet(path):
    from PIL import Image, ImageDraw
    K = L.kit()
    tiles = []
    for k, t in K.items():
        im = Image.fromarray(L.render_template(t, scale=0.5)[..., :3])
        im.thumbnail((280, 280))
        tile = Image.new("RGB", (290, 330), (250, 250, 250))
        tile.paste(im, ((290 - im.size[0]) // 2, 44 + (280 - im.size[1]) // 2))
        d = ImageDraw.Draw(tile)
        d.text((8, 4), k, font=C._font(19), fill=(20, 20, 20))
        g = t.fitted
        d.text((8, 26), f"{t.kind} | f{len(g.fills)} b{len(g.blacks)} s{len(g.strokes)} d{len(g.dots)} | lm {len(t.landmarks)}",
               font=C._font(13), fill=(90, 90, 90))
        tiles.append(tile)
    cols = 8
    rows = (len(tiles) + cols - 1) // cols
    sh = Image.new("RGB", (cols * 294 + 4, rows * 334 + 60), (205, 205, 205))
    ImageDraw.Draw(sh).text((10, 12), "Learned kit: templates cut from the fitted captain (4 busts) and the fitted full figure",
                            font=C._font(30), fill=(20, 20, 20))
    for i, t in enumerate(tiles):
        sh.paste(t, (4 + (i % cols) * 294, 60 + (i // cols) * 334))
    sh.save(path)


def variation_sheet(path):
    """One eye, one nose and one mouth template, each warped six ways (plus seeded variation)."""
    from PIL import Image, ImageDraw
    from toon.draw.svg import Canvas
    K = L.kit()
    rows = [("eye.open_hooded.l", [{}, {"sx": 0.6}, {"sy": 1.6}, {"bend": 0.45}, {"taper": 0.8, "sy": 0.7},
                                   {"shear": 0.5, "sx": 1.3}]),
            ("nose.bulb", [{}, {"sx": 0.5, "sy": 1.25}, {"sx": 1.3, "sy": 0.7}, {"taper": 0.9}, {"shear": 0.35},
                           {"sx": 0.45, "taper": 0.5, "sy": 1.1}]),
            ("mouth.closed", [{}, {"sx": 0.45, "pinch": 0.4}, {"bend": 0.6}, {"bend": -0.6}, {"droop": -1.0},
                              {"sx": 1.4, "sy": 0.6}])]
    tile = 330
    sh = Image.new("RGB", (6 * (tile + 6) + 6, 3 * (tile + 40) + 60), (215, 215, 215))
    d = ImageDraw.Draw(sh)
    d.text((10, 12), "Variation: one fitted template per row, six warps at one scale per row (line weight kept in px; "
           "seeded variation on)", font=C._font(24), fill=(20, 20, 20))
    for r, (name, warps) in enumerate(rows):
        t = K[name]
        span = max(t.size) * 1.75 + 60
        for c, w in enumerate(warps):
            g = L.place(t, at=(0, 0), scale=1.0, warp=w, seed=c, drop_roles=("beard", "hair", "skin"))
            cv = Canvas((-span / 2, -span / 2, span / 2, span / 2), scale=tile / span, pad=0, background="#f1ece2")
            F.draw(cv, g)
            im = Image.fromarray(cv.render()[..., :3]).resize((tile, tile))
            x, y = 6 + c * (tile + 6), 60 + r * (tile + 40)
            sh.paste(im, (x, y + 34))
            d.text((x + 4, y + 8), f"{name} {w if w else '(as fitted)'}", font=C._font(13), fill=(30, 30, 30))
    sh.save(path)


def closeup(rgba_fn, crown, chin, cx, out_w=1080, out_h=1920, frac=0.56, bg=C.COBALT):
    """Render a source-frame head (rgba_fn(scale) -> RGBA in units) into a 1080x1920 close-up where the
    head height fills `frac` of the frame; returns (RGB image, k, ox, oy) with frame = src * k + o."""
    from PIL import Image
    k = frac * out_h / (chin - crown)
    rgba = rgba_fn(k * C.PPU_SRC)  # units -> px: source px * k
    im = Image.new("RGB", (out_w, out_h), bg)
    ox = out_w / 2 - cx * k
    oy = 0.40 * out_h - (crown + chin) / 2 * k
    p = Image.fromarray(rgba)
    im.paste(p, (int(round(ox)), int(round(oy))), p)
    return im, k, ox, oy


def _measure_funcs():
    import sys
    T = C.ROOT / "research" / "tools" / "strokes"

    def load(fname, fn):
        src = (T / fname).read_text()
        src = src[: src.index("res = {}")]
        g = {"__name__": "x"}
        argv = sys.argv
        sys.argv = [fname, str(T / "landmarks.json"), "/tmp", "/tmp", "/tmp/x.json"]
        exec(compile(src, fname, "exec"), g)  # noqa: S102
        sys.argv = argv
        return g[fn]
    return load("face_strokes.py", "analyse"), load("contour.py", "run"), load("face_colour.py", "run")


def measure_head(img_rgb, lm_src, k, ox, oy, name):
    """Run the reference study's measurements on a 1080x1920 close-up (downscaled to 720x1280 as the study)."""
    import cv2
    s = 720 / 1080
    im = cv2.cvtColor(np.asarray(img_rgb.resize((720, 1280))), cv2.COLOR_RGB2BGR)
    X = lambda x: int(round((x * k + ox) * s))  # noqa: E731
    Y = lambda y: int(round((y * k + oy) * s))  # noqa: E731
    lm = {"crown": Y(lm_src["crown"]), "chin": Y(lm_src["chin"]), "hx": [X(lm_src["hx"][0]), X(lm_src["hx"][1])],
          "eye_y": Y(lm_src["eye_y"]), "eyeL": [X(v) for v in lm_src["eyeL"]], "eyeR": [X(v) for v in lm_src["eyeR"]],
          "eye_h": lm_src["eye_h"] * k * s, "nose_base": Y(lm_src["nose_base"]), "nose_w": lm_src["nose_w"] * k * s,
          "mouth_y": Y(lm_src["mouth_y"]), "mouth_w": lm_src["mouth_w"] * k * s, "brow": lm_src.get("brow", 10),
          "jaw": lm_src["jaw"] * k * s, "ear_h": None, "ear_top": None, "neck": None, "beard": lm_src.get("beard", False)}
    if "skin_pt" in lm_src:
        lm["skin_pt"] = [int(X(lm_src["skin_pt"][0])), int(Y(lm_src["skin_pt"][1]))]
    fs, ct, fc = _measure_funcs()
    a = fs(im, lm, name)
    c = ct(im, lm)
    f = fc(im, lm)
    return dict(segments=a["n_strokes"], crossings_100=a["crossings_per_100"], end_mid=a["taper_end_over_mid_median"],
                pointed=a["share_pointed_end"], ink=a["ink_coverage_face"], coverage=a["coverage"],
                contour_over_interior=c["contour_over_interior"], solid_black=f["solid_black_share_of_ink"],
                second_tone=f["shade_share"], HH_px720=lm["chin"] - lm["crown"])


EXPERT_LM = {"crown": CROWN, "chin": CHIN, "hx": [560, 1184], "eye_y": EYE_Y, "eyeL": [CX - EYE_DX - 70, CX - EYE_DX + 70],
             "eyeR": [CX + EYE_DX - 70, CX + EYE_DX + 70], "eye_h": 40, "nose_base": NOSE_Y, "nose_w": 120,
             "mouth_y": MOUTH_Y, "mouth_w": 90, "brow": 10, "jaw": 520, "skin_pt": (700, 1150)}
CAPTAIN_LM = {"crown": 11, "chin": 1330, "hx": [150, 1430], "eye_y": 620, "eyeL": [523, 768], "eyeR": [879, 1093],
              "eye_h": 50, "nose_base": 1000, "nose_w": 400, "mouth_y": 1180, "mouth_w": 500, "brow": 150, "jaw": 1100,
              "beard": True, "skin_pt": (420, 860)}


def build_all(out: Path = OUT):
    import json
    import time
    from PIL import Image
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    kit_sheet(out / "kit_templates.png")
    variation_sheet(out / "variation_sheet.png")
    t_sheets = time.perf_counter() - t0
    heads = {}
    t1 = time.perf_counter()
    for e in EXPRS:
        heads[e] = compose({}, e, scale=0.5)
        F.save(expert(e), out / f"expert_{e}.json")
    t_heads = time.perf_counter() - t1
    w, h = heads["pursed"].shape[1], heads["pursed"].shape[0]
    card = Image.new("RGB", (4 * (w + 10) + 10, h + 70), C.COBALT)
    for i, e in enumerate(EXPRS):
        p = Image.fromarray(heads[e])
        card.paste(p, (10 + i * (w + 10), 60), p)
        _label(card, {"pursed": "pursed", "laughing": "laughing", "lecture": "smug lecture", "deflated": "deflated"}[e],
               (20 + i * (w + 10), 12), 36)
    card.save(out / "expert_heads.png")
    im, k, ox, oy = closeup(lambda s: compose({}, "pursed", scale=s), CROWN, CHIN, CX)
    im.save(out / "expert_closeup.png")
    # expert beside the fitted captain at the same scale (same source frame, same px per source px)
    a = compose({}, "pursed", scale=0.8)
    b = C.compose({}, "smug", scale=0.8)
    sbs = Image.new("RGB", (a.shape[1] * 2 + 30, a.shape[0] + 70), C.COBALT)
    for i, (x, lab) in enumerate(((a, "the expert (built from the kit)"), (b, "the captain (fitted from our drawing)"))):
        p = Image.fromarray(x)
        sbs.paste(p, (10 + i * (a.shape[1] + 10), 60), p)
        _label(sbs, lab, (20 + i * (a.shape[1] + 10), 12), 34)
    sbs.save(out / "expert_vs_captain.png")
    # measurements (the reference study's own functions) on 1080x1920 close-ups
    meas = {}
    for e in EXPRS:
        im_e, k, ox, oy = closeup(lambda s, e=e: compose({}, e, scale=s), CROWN, CHIN, CX)
        meas[f"expert_{e}"] = measure_head(im_e, EXPERT_LM, k, ox, oy, f"expert_{e}")
    im_c, k, ox, oy = closeup(lambda s: C.compose({}, "smug", scale=s), CAPTAIN_LM["crown"], CAPTAIN_LM["chin"], 820)
    meas["captain_fitted_smug"] = measure_head(im_c, CAPTAIN_LM, k, ox, oy, "captain_fitted")
    tgt = C.target("smug")
    im_t, k, ox, oy = closeup(lambda s: np.asarray(Image.fromarray(tgt).resize(
        (int(tgt.shape[1] * s / C.PPU_SRC), int(tgt.shape[0] * s / C.PPU_SRC)), Image.LANCZOS)),
        CAPTAIN_LM["crown"], CAPTAIN_LM["chin"], 820)
    meas["captain_target_smug"] = measure_head(im_t, CAPTAIN_LM, k, ox, oy, "captain_target")
    counts = {e: expert(e).counts() for e in EXPRS}
    (out / "expert_measurements.json").write_text(json.dumps({"measurements": meas, "record_counts": counts,
                                                              "timing_s": {"sheets": round(t_sheets, 1),
                                                                           "four_heads": round(t_heads, 1)}},
                                                             indent=1, default=float))
    cols = ["segments", "crossings_100", "end_mid", "pointed", "ink", "contour_over_interior", "solid_black", "second_tone"]
    lines = ["head," + ",".join(cols)] + [k_ + "," + ",".join(f"{v[c]:.3f}" if isinstance(v[c], float) else str(v[c])
                                                               for c in cols) for k_, v in meas.items()]
    (out / "expert_measurements.csv").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("counts", counts, "sheets", round(t_sheets, 1), "heads", round(t_heads, 1))


if __name__ == "__main__":
    build_all()
