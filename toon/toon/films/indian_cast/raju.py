"""Raju: an original code-drawn Indian founder/narrator built with toon.draw.character.

Supports multiple expressions ("neutral", "blink", "idea", "grin", "shock"),
three views ("front", "34", "profile"), a Bone-rigged body ("stand", "point",
"think", "celebrate"), and both bust() and pose() placement APIs for films.

    from toon.films.indian_cast import raju as R
    pl = R.bust("idea", "34", x=0, y=-150, z=40, scale=0.95, t=t)
    pl = R.pose("grin", "front", mode="point", x=0, y=500, z=0, scale=1.0, t=t)
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from toon.core import Placed, Sprite
from toon.draw import character as ch
from toon.draw import kit
from toon.draw.ink import blob
from toon.draw.kit import Pen
from toon.draw.rig import Bone
from toon.draw.svg import Canvas

A = ch.A
EXPRESSIONS = ("neutral", "blink", "idea", "grin", "shock")
VIEWS_LIST = ("front", "34", "profile")

PALETTE = {
    "INK": "#170b08",
    "SKIN": "#e3936b",
    "SKIN_SHADE": "#ba5e3e",
    "SKIN_LIGHT": "#f5b592",
    "NOSE": "#d47452",
    "WHITE": "#d9d2ee",
    "IRIS": "#3b2010",
    "LIP": "#b85046",
    "HAIR": "#24140e",
    "KURTA": "#f4b942",
    "KURTA_SHADE": "#cc8d24",
    "VEST": "#2a4f6e",
    "VEST_SHADE": "#1b354d",
    "RIM": "#f5b592",
}

SHELL = {
    "crown": -220, "chin": 230, "mouth_y": 138, "depth": 0.86, "roundness": 2.4,
    "right": [(-220, 0), (-212, 54), (-188, 102), (-148, 134), (-90, 144), (-20, 152), (60, 166), (130, 164),
              (186, 132), (218, 66), (230, 0)],
    "left": [(-220, 0), (-210, 58), (-184, 106), (-144, 136), (-88, 146), (-20, 154), (60, 168), (130, 166),
             (186, 134), (218, 68), (230, 0)],
    "lumps": [(1, -56, 11, 9), (-1, -56, 11, 9), (0, 68, 11, 13), (-1, -168, 8, 14)],
    "relief": [(68, 22, 9, 28, 20), (-68, 22, 9, 28, 20)],
}

MASTER = """
eR.white  F WHITE s : 32 -28, 45 -38, 60 -42, 75 -40, 88 -33, 86 -28, 75 -21, 58 -19, 43 -21
eR.iris   I eR.white s : 60 -30 11.5
eR.pupil  E INK s : 60 -30 5.5 5.5
eR.lid    L 8.0 s : 30 -28, 45 -38.5, 60 -42.5, 75 -40.5, 88 -33, 100 -29
eR.lo1    L 3.0 s : 39 -22, 52 -19, 60 -18.5
eR.lo2    L 3.0 s : 66 -18.5, 77 -20, 86 -25
eR.crease L 4.0 s : 38 -48, 58 -54, 77 -51, 90 -42
eR.bag    L 3.6 s : 45 -10, 60 -7, 77 -10
eR.cf1    P 2.6 s : 101 -34, 112 -38
eR.cf2    P 2.6 s : 102 -26, 114 -25

eL.white  F WHITE s : -32 -28, -45 -37, -60 -41, -75 -39, -88 -33, -86 -28, -75 -21, -58 -19, -43 -21
eL.iris   I eL.white s : -60 -30 11.5
eL.pupil  E INK s : -60 -30 5.5 5.5
eL.lid    L 8.0 s : -30 -28, -45 -37.5, -60 -41.5, -75 -39.5, -88 -33, -101 -29
eL.lo1    L 3.0 s : -39 -22, -52 -19, -60 -18.5
eL.lo2    L 3.0 s : -66 -18.5, -77 -20, -86 -25
eL.crease L 4.0 s : -38 -47, -58 -53, -77 -50, -90 -41
eL.bag    L 3.6 s : -45 -9, -60 -6, -77 -9

bR F INK s : 28 -63, 56 -72, 86 -68, 108 -57, 101 -68, 86 -78, 58 -83, 33 -74
bL F INK s : -28 -61, -56 -70, -86 -66, -108 -55, -101 -66, -86 -76, -58 -81, -33 -72

n.skin   F SKIN n : -8 -18, -12 8, -22 38, -30 58, -23 75, 0 81, 23 75, 30 58, 22 38, 12 8, 8 -18
n.tip    F NOSE n : -25 48, -30 60, -23 75, 0 81, 23 75, 30 60, 25 48, 0 42
n.cres   F SKIN_SHADE n : -23 75, 0 81, 23 75, 13 70, 0 72, -13 70
n.out    L 5.0 n : -30 58, -23 75, 0 81, 23 75, 30 58, 24 44
n.bridge L 4.0 n : 10 -14, 13 14, 20 36
n.hookR  H 9.0 n : 21 56, 31 64, 29 74, 17 77
n.hookL  H 9.0 n : -21 56, -31 64, -29 74, -17 77
n.nosR   E INK n : 12 73 8 4.5
n.nosL   E INK n : -12 73 8 4.5

nlR L 4.0 s : 34 68, 50 90, 62 115
nlL L 4.0 s : -34 68, -50 90, -62 115

m.lower F LIP s : -26 144, 0 141, 26 143, 12 154, -14 153
m.line  L 4.6 s : -44 139, -16 144, 16 143, 44 136
m.cR    L 2.8 s : 44 136, 51 143
m.cL    L 2.8 s : -44 139, -50 146
m.chin  L 3.4 s : -18 176, 0 180, 18 176

cR.f1 L 3.4 s : 56 14, 76 22, 98 20
cR.v1 L 2.6 s : 108 30, 109 42
cL.f1 L 3.4 s : -56 14, -76 22, -98 20
cL.v1 L 2.6 s : -108 30, -109 42
fh1 L 3.8 s : -66 -112, -28 -116, 12 -115
fh2 L 3.8 s : 22 -114, 56 -110, 80 -104
"""

VIEWS = {
    "34": {
        "text": """
eR.white  F WHITE s : 30 -28, 45 -39, 62 -43, 79 -41, 92 -33, 90 -28, 77 -20, 58 -18, 41 -20
eR.iris   I eR.white s : 58 -30 12.5
eR.pupil  E INK s : 58 -30 6.0 6.0
eR.lid    L 8.0 s : 28 -28, 45 -39.5, 62 -43.5, 79 -41.5, 92 -33, 105 -29
n.bridge  L 4.5 n : -10 -14, -13 14, -20 36
""",
        "drop": ["eL.bag", "cL.v1", "nlL"],
    },
    "profile": {
        "drop": [
            "eL.white", "eL.iris", "eL.pupil", "eL.lid", "eL.lo1", "eL.lo2",
            "eL.crease", "eL.bag", "bL", "n.hookL", "n.nosL", "cL.f1", "cL.v1", "nlL", "m.cL",
        ],
    },
}

EDITS = {
    "blink": {
        "drop": ["eR.white", "eR.iris", "eR.pupil", "eL.white", "eL.iris", "eL.pupil",
                 "eR.lo1", "eR.lo2", "eL.lo1", "eL.lo2"],
        "text": """
eR.lid L 8.0 s : 30 -28, 50 -24, 70 -24, 90 -28, 100 -29
eL.lid L 8.0 s : -30 -28, -50 -24, -70 -24, -90 -28, -101 -29
""",
    },
    "idea": {
        "shift": {"bR": (0, -18), "bL": (0, 6), "m.cR": (4, -6)},
        "text": """
eL.lid L 8.5 s : -30 -32, -45 -34, -60 -35, -75 -34, -88 -31, -101 -29
m.line L 4.6 s : -40 142, -12 144, 18 140, 48 130
""",
    },
    "grin": {
        "drop": ["m.line", "m.lower", "m.cR", "m.cL"],
        "shift": {"bR": (0, -12), "bL": (0, -12)},
        "text": """
eR.lo1 L 3.5 s : 38 -25, 55 -29, 76 -27, 88 -24
eL.lo1 L 3.5 s : -38 -25, -55 -29, -76 -27, -88 -24
""",
    },
    "shock": {
        "drop": ["eR.white", "eR.iris", "eR.pupil", "eR.lid", "eR.lo1", "eR.lo2", "eR.crease",
                 "eL.white", "eL.iris", "eL.pupil", "eL.lid", "eL.lo1", "eL.lo2", "eL.crease",
                 "m.line", "m.lower", "m.cR", "m.cL"],
        "shift": {"bR": (0, -28), "bL": (0, -28), "fh1": (0, -12), "fh2": (0, -12)},
    },
}

EXPRS = {
    "neutral": {},
    "blink": {},
    "idea": {},
    "grin": {"open_grin": True},
    "shock": {"disc": True, "drop": 38.0, "pinch": 0.1},
}


def extra(pen, V, f, view):
    """Side-parted hair mass, thick Indian moustache, and open/shock mouths."""
    # Hair mass crowning the head
    hair = A((-162, -92), (-154, -182), (-96, -238), (-12, -252), (82, -238), (150, -184),
             (162, -92), (132, -138), (64, -162), (-18, -158), (-82, -142), (-132, -128))
    H = blob(V(hair, z=0), pen.rng, 0.9, 1.4, 34)
    pen.flat(H, PALETTE["HAIR"])
    pen.line(np.vstack([H, H[:2]]), 2.2, taper=(0.15, 0.15), tip=0.85, swell=0.25, wobble=0.2)
    # Hair part & swoop highlight lines
    pen.line(V(A((-64, -236), (-20, -206), (36, -186)), z=0), 1.8, color="#4a2e22", taper=(0.2, 0.2), tip=0.8)
    pen.line(V(A((-90, -210), (-40, -184), (10, -172)), z=0), 1.6, color="#4a2e22", taper=(0.2, 0.2), tip=0.8)

    # Thick expressive Indian moustache sitting below nose and above mouth
    mus_dy = -4.0 if f.get("open_grin") else (6.0 if f.get("disc") else 0.0)
    mus = A((-62, 118 + mus_dy), (-42, 92 + mus_dy), (-14, 88 + mus_dy), (0, 93 + mus_dy),
            (14, 88 + mus_dy), (42, 92 + mus_dy), (62, 118 + mus_dy),
            (46, 126 + mus_dy), (20, 112 + mus_dy), (0, 108 + mus_dy), (-20, 112 + mus_dy), (-46, 126 + mus_dy))
    M = blob(V(mus, dz=18), pen.rng, 0.8, 1.2, 28)
    pen.flat(M, PALETTE["HAIR"])
    pen.line(np.vstack([M, M[:2]]), 1.8, taper=(0.1, 0.1), tip=0.9, swell=0.2)

    if f.get("open_grin"):
        top = A((-50, 134), (-22, 130), (0, 129), (22, 130), (50, 134))
        bot = A((-50, 134), (-28, 168), (0, 178), (28, 168), (50, 134))
        ch.open_mouth(pen, V, top, bot, n_upper=6, n_lower=4, lip=PALETTE["LIP"])
    elif f.get("disc"):
        for side in (1, -1):
            if V.facing(side * 60, -30) > 0.15:
                ch.shock_eye(pen, V, side * 60.0, -34.0, 31.0, PALETTE["WHITE"])
        top = A((-34, 140), (-17, 132), (0, 130), (17, 132), (34, 140))
        bot = A((-34, 140), (-20, 170), (0, 178), (20, 170), (34, 140))
        ch.open_mouth(pen, V, top, bot, n_upper=6, n_lower=3, lip=PALETTE["LIP"])


def torso():
    cv = Canvas((-165, -430, 165, 25), scale=2.0, pad=8)
    pen = Pen(cv, "raju", "torso")
    # Mustard kurta base
    C = pen.shape(A((-118, -400), (118, -400), (140, -190), (128, 0), (-128, 0), (-140, -190)),
                  PALETTE["KURTA"], 2.2)
    pen.split(C, A((-165, -420), (-50, -420), (-30, 20), (-165, 20)), PALETTE["KURTA_SHADE"])
    # Indigo Nehru vest panels
    for sx in (-1, 1):
        V_pts = A((sx * 18, -396), (sx * 114, -398), (sx * 134, -190), (sx * 124, -4), (sx * 18, -4))
        V_poly = pen.shape(V_pts, PALETTE["VEST"], 2.1)
        if sx < 0:
            pen.split(V_poly, A((-165, -410), (-45, -410), (-30, 10), (-165, 10)), PALETTE["VEST_SHADE"])
    # Kurta mandarin collar
    pen.shape(A((-42, -412), (42, -412), (36, -372), (-36, -372)), PALETTE["KURTA"], 2.0)
    # Vest pocket & pocket square
    pen.line(A((44, -295), (96, -295)), 2.2)
    pen.shape(A((50, -295), (68, -318), (90, -295)), "#fbf1dd", 1.8)
    return cv


def arm():
    cv = Canvas((-44, -12, 44, 305), scale=2.0, pad=8)
    pen = Pen(cv, "raju", "arm")
    pen.shape(A((-32, 0), (32, 0), (24, 290), (-24, 290)), PALETTE["KURTA"], 2.0)
    return cv


def hand():
    return ch.draw_hand(PALETTE, True, "open", scale=2.0)


BONES = [
    Bone("hips", None, (0, 0), None, 0),
    Bone("torso", "hips", (0, 0), "torso", 2),
    Bone("head", "torso", (0, -400), "head_neutral", 4),
    Bone("arm_r", "torso", (108, -380), "arm", 5),
    Bone("hand_r", "arm_r", (0, 290), "hand", 6, scale=0.8),
    Bone("arm_l", "torso", (-108, -380), "arm", 1),
    Bone("hand_l", "arm_l", (0, 290), "hand", 1, scale=0.8),
]


DESIGN = {
    "name": "raju",
    "palette": PALETTE,
    "shell": SHELL,
    "master": MASTER,
    "views": VIEWS,
    "yaws": {"front": 0.0, "34": -36.0, "profile": -78.0},
    "edits": EDITS,
    "exprs": EXPRS,
    "head_box": (-260, -300, 300, 300),
    "neck_pivot": (0.0, 215.0),
    "nose_dz": lambda y: np.interp(np.asarray(y, float), [-30, 0, 40, 64, 82], [0, 18, 40, 46, 24]),
    "extra_draw": extra,
    "parts": {"torso": (torso, (0, 0)), "arm": (arm, (0, 0)), "hand": (hand, (0, 0))},
    "bones": BONES,
    "rim_pairs": [
        (PALETTE["SKIN"], PALETTE["SKIN_SHADE"]),
        (PALETTE["KURTA"], PALETTE["KURTA_SHADE"]),
        (PALETTE["VEST"], PALETTE["VEST_SHADE"]),
    ],
}

RAJU = ch.Character(DESIGN)
DESIGN["presets"] = {
    "stand": lambda t=0.0, root=(0.0, 0.0), rim=False: RAJU.pose(
        "neutral", "front", angles={"arm_r": 12 + 3 * math.sin(t * 2.2), "arm_l": -12 - 3 * math.sin(t * 2.2)},
        root=root, rim=rim),
    "point": lambda t=0.0, root=(0.0, 0.0), rim=False: RAJU.pose(
        "idea", "34", angles={"arm_r": -125 + 6 * math.sin(t * 4.0), "arm_l": -14}, root=root, rim=rim),
    "think": lambda t=0.0, root=(0.0, 0.0), rim=False: RAJU.pose(
        "idea", "34", angles={"arm_r": -145 + 2 * math.sin(t * 2.0), "arm_l": -18}, root=root, rim=rim),
    "look_down": lambda t=0.0, root=(0.0, 0.0), rim=False: RAJU.pose(
        "neutral", "34", angles={"head": 10, "arm_r": 16, "arm_l": -16}, root=root, rim=rim),
    "celebrate": lambda t=0.0, root=(0.0, 0.0), rim=False: RAJU.pose(
        "grin", "front", angles={"arm_r": -145 + 12 * math.sin(t * 6.0), "arm_l": 145 - 12 * math.sin(t * 6.0)},
        root=root, rim=rim),
}

BUST_POINTS = {
    "crown": (0.0, -240.0),
    "eye_l": (-60.0, -30.0),
    "eye_r": (60.0, -30.0),
    "nose": (0.0, 58.0),
    "mouth": (0.0, 140.0),
    "chin": (0.0, 230.0),
}


@lru_cache(maxsize=None)
def _head_sprite(expr: str, view: str, rim: bool = False) -> Sprite:
    cv = RAJU.draw_head(expr, view, scale=1.0)
    rgba = cv.render()
    h, w = rgba.shape[:2]
    sp = Sprite(f"raju_head_{expr}_{view}", rgba, (w * 0.5, h * 0.5), px_per_unit=1.0)
    if rim:
        sp = ch.rim_variant(sp, DESIGN["rim_pairs"], PALETTE["RIM"])
    return sp


@lru_cache(maxsize=2)
def _torso_sprite(rim: bool = False) -> Sprite:
    cv = torso()
    rgba = cv.render()
    px, py = cv.to_px(0.0, -400.0)
    sp = Sprite("raju_torso", rgba, (px, py), px_per_unit=cv.scale)
    if rim:
        sp = ch.rim_variant(sp, DESIGN["rim_pairs"], PALETTE["RIM"])
    return sp


def bust_point(name: str, *, x: float = 0.0, y: float = 0.0, scale: float = 1.0, rot: float = 0.0) -> tuple[float, float]:
    """World (x, y) of a named feature ('crown', 'eye_l', 'eye_r', 'nose', 'mouth', 'chin') on the bust."""
    lx, ly = BUST_POINTS[name]
    r = math.radians(rot)
    c, s = math.cos(r), math.sin(r)
    return (x + scale * (c * lx - s * ly), y + scale * (s * lx + c * ly))


def bust_bounds(x: float = 0.0, y: float = 0.0, scale: float = 1.0) -> tuple[float, float, float, float]:
    """Approximate world bounding box (x0, y0, x1, y1) of Raju's bust."""
    return (x - 280.0 * scale, y - 300.0 * scale, x + 280.0 * scale, y + 630.0 * scale)


def blink_state(t: float, times: list[float], fps: int = 24) -> str | None:
    """Return 'blink' for 2 frames starting at each time in `times`, else None."""
    f = int(round(t * fps))
    for tm in times:
        f0 = int(round(tm * fps))
        if f0 <= f < f0 + 2:
            return "blink"
    return None


def bust(expr: str = "neutral", view: str = "front", *, x: float = 0.0, y: float = 0.0, z: float = 0.0,
         scale: float = 1.0, rot: float = 0.0, t: float = 0.0, rim: bool = False, tag: str = "raju") -> list[Placed]:
    """Place Raju's bust (head + Nehru-vest torso) with subtle breathing sway."""
    breath = 1.0 + 0.004 * math.sin(2 * math.pi * t / 3.4)
    sway = rot + 0.5 * math.sin(2 * math.pi * t / 4.2)
    return [
        Placed(_torso_sprite(rim), x, y + 205.0 * scale, z + 1.0, rotation=sway * 0.4,
               scale_x=scale * breath, scale_y=scale * breath, tag=tag),
        Placed(_head_sprite(expr, view, rim), x, y, z, rotation=sway,
               scale_x=scale, scale_y=scale, tag=tag),
    ]


def pose(mode: str = "stand", *, x: float = 0.0, y: float = 0.0, z: float = 0.0,
         scale: float = 1.0, t: float = 0.0, rim: bool = False, tag: str = "raju_fig") -> list[Placed]:
    """Place Raju's full bone-rigged figure (hips at x, y)."""
    fn = DESIGN["presets"][mode]
    placed = fn(t=t, root=(0.0, 0.0), rim=rim)
    return [
        Placed(p.sprite, x + p.x * scale, y + p.y * scale, z + p.z * 0.01,
               rotation=p.rotation, scale_x=p.scale_x * scale, scale_y=p.scale_y * scale,
               opacity=p.opacity, blend=p.blend, tag=tag)
        for p in placed
    ]


def prewarm() -> None:
    for rim in (False, True):
        _torso_sprite(rim)
        for e in EXPRESSIONS:
            for v in VIEWS_LIST:
                _head_sprite(e, v, rim)
