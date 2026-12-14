"""A complete, minimal example character built with toon.draw.character: "the cook".

Run it:  cd toon && PYTHONPATH=. uv run python -m toon.draw.character_example
It writes example_cook_heads.png (three expressions x three views) and example_cook_pose.png into the
scratch folder given by TOON_SCRATCH (default: the current directory).

Read toon/draw/character.py first (the docstring is the how-to). This file shows the minimum a new
character needs: a design dict (palette, shell, authored strokes, view overrides, expression edits,
expression flags, a generated extra (cap + open mouth), body parts, bones and one preset). It is
deliberately small (about 60 authored strokes); a lead needs 170-250 on the skin.
"""
from __future__ import annotations

import math
import os

import numpy as np

from toon.draw import character as ch
from toon.draw import kit
from toon.draw.ink import blob
from toon.draw.kit import Pen
from toon.draw.rig import Bone
from toon.draw.svg import Canvas

A = ch.A

# ---- 1. palette: one skin with ONE darker, more saturated second tone; colour names used in the strokes
PALETTE = {
    "INK": "#170b08",
    "SKIN": "#f2958a",        # pink family, saturation <= 0.5
    "SKIN_SHADE": "#d9655c",  # Lab L -20, chroma +8
    "SKIN_LIGHT": "#fdb3a6",
    "NOSE": "#ea7d72",
    "WHITE": "#d9d2ee",       # lilac-grey eye whites
    "LIP": "#cf5c56",
    "CAP": "#f4e7c6",
    "CAP_SHADE": "#d8c7a0",
    "RIM": "#f0a070",
}

# ---- 2. the shell: a pear-shaped head (type B: narrow skull, heavy jowls). Front coordinates, crown -220,
# chin 230, x to the character's left = screen right. Lumps make the silhouette readable.
SHELL = {
    "crown": -220, "chin": 230, "mouth_y": 140, "depth": 0.86, "roundness": 2.4,
    "right": [(-220, 0), (-212, 50), (-190, 96), (-150, 126), (-90, 136), (-20, 146), (60, 168), (130, 172),
              (190, 140), (222, 70), (230, 0)],
    "left": [(-220, 0), (-210, 56), (-186, 100), (-146, 130), (-90, 138), (-20, 148), (60, 170), (130, 174),
             (190, 142), (222, 72), (230, 0)],
    "lumps": [(1, -58, 10, 9), (-1, -58, 10, 9), (0, 70, 12, 14), (-1, -170, 8, 16)],
    "relief": [(70, 20, 9, 30, 22), (-70, 20, 9, 30, 22)],
}

# ---- 3. the master, frontal, written by hand feature by feature (eyes, nose, mouth, cheeks, forehead)
MASTER = """
eR.white  F WHITE s : 34 -27, 46 -36, 60 -40, 74 -38, 86 -32, 84 -28, 74 -22, 58 -20, 44 -22
eR.iris   I eR.white s : 60 -29 11
eR.lid    L 7.5 s : 32 -27, 46 -36.5, 60 -40.5, 74 -38.5, 86 -32, 98 -28
eR.lo1    L 3 s : 40 -23, 52 -20, 60 -19.5
eR.lo2    L 3 s : 65 -19.5, 76 -21, 84 -25
eR.crease L 4 s : 40 -46, 58 -52, 76 -49, 88 -41
eR.bag    L 3.6 s : 46 -10, 60 -7, 76 -10
eR.cf1    P 2.6 s : 100 -34, 110 -38
eR.cf2    P 2.6 s : 101 -26, 112 -25
eL.white  F WHITE s : -34 -27, -46 -35, -60 -39, -74 -38, -86 -33, -84 -28, -74 -22, -58 -20, -44 -22
eL.iris   I eL.white s : -60 -29 11
eL.lid    L 7.5 s : -32 -27, -46 -35.5, -60 -39.5, -74 -38.5, -86 -33, -99 -29
eL.lo1    L 3 s : -40 -23, -52 -20, -60 -19.5
eL.lo2    L 3 s : -65 -19.5, -76 -21, -84 -25
eL.crease L 4 s : -40 -45, -58 -51, -76 -48, -88 -40
eL.bag    L 3.6 s : -46 -9, -60 -6, -76 -9
bR F INK s : 30 -62, 56 -68, 84 -66, 104 -58, 98 -66, 86 -74, 60 -78, 36 -72
bL F INK s : -30 -60, -56 -66, -84 -64, -104 -56, -98 -64, -86 -72, -60 -76, -36 -70
n.skin   F SKIN n : -8 -16, -12 10, -22 40, -30 60, -24 76, 0 82, 24 76, 30 60, 22 40, 12 10, 8 -16
n.tip    F NOSE n : -26 50, -30 62, -24 76, 0 82, 24 76, 30 62, 26 50, 0 44
n.cres   F SKIN_SHADE n : -24 76, 0 82, 24 76, 14 72, 0 74, -14 72
n.out    L 5 n : -30 60, -24 76, 0 82, 24 76, 30 60, 24 46
n.bridge L 4 n : 10 -12, 13 14, 20 38
n.hookR  H 9 n : 22 58, 32 66, 30 76, 18 78
n.hookL  H 9 n : -22 58, -32 66, -30 76, -18 78
n.nosR   E INK n : 12 75 8 4.5
n.nosL   E INK n : -12 75 8 4.5
nlR L 4 s : 34 70, 50 92, 62 118
nlL L 4 s : -34 70, -50 92, -62 118
m.lower F LIP s : -26 146, 0 143, 26 145, 12 156, -14 155
m.line  L 4.5 s : -46 142, -16 145, 16 144, 46 139
m.cR    L 2.6 s : 46 139, 52 146
m.chin  L 3.4 s : -18 176, 0 180, 18 176
cR.f1 L 3.4 s : 56 14, 76 22, 98 20
cR.v1 L 2.6 s : 108 30, 109 42
cR.v2 L 2.6 s : 118 40, 119 52
cL.f1 L 3.4 s : -56 14, -76 22, -98 20
cL.v1 L 2.6 s : -108 30, -109 42
cL.v2 L 2.6 s : -118 40, -119 52
fh1 L 4 s : -70 -110, -30 -114, 10 -114
fh2 L 4 s : 20 -113, 56 -110, 80 -104
fh3 L 3.6 s : -50 -132, -6 -135, 40 -132
"""

# ---- 4. views: overrides (re-placed strokes) and drops, per view
VIEWS = {
    "34": {"text": """
eR.white  F WHITE s : 32 -27, 46 -38, 62 -42, 78 -40, 90 -33, 88 -28, 76 -21, 58 -19, 42 -21
eR.iris   I eR.white s : 58 -29 12.5
eR.lid    L 7.5 s : 30 -27, 46 -38.5, 62 -42.5, 78 -40.5, 90 -33, 104 -28
n.bridge  L 4.5 n : -10 -12, -13 14, -20 38
""", "drop": ["eL.bag", "cL.v2", "nlL"]},
    "profile": {"drop": ["eL.white", "eL.iris", "eL.lid", "eL.lo1", "eL.lo2", "eL.crease", "eL.bag", "bL", "n.hookL",
                         "n.nosL", "cL.f1", "cL.v1", "cL.v2", "nlL"]},
}

# ---- 5. expressions as edits of the master, plus flags for generated parts
EDITS = {
    "blink": {"drop": ["eR.white", "eR.iris", "eL.white", "eL.iris", "eR.lo1", "eR.lo2", "eL.lo1", "eL.lo2"],
              "text": """
eR.lid L 7.5 s : 32 -27, 50 -24, 70 -24, 88 -28, 98 -28
eL.lid L 7.5 s : -32 -27, -50 -24, -70 -24, -88 -28, -99 -29
"""},
    "shock": {"drop": ["eR.white", "eR.iris", "eR.lid", "eR.lo1", "eR.lo2", "eR.crease", "eL.white", "eL.iris", "eL.lid",
                       "eL.lo1", "eL.lo2", "eL.crease", "m.line", "m.lower", "m.cR"],
              "shift": {"bR": (0, -30), "bL": (0, -30), "fh1": (0, -14), "fh2": (0, -14), "fh3": (0, -14)}},
}
EXPRS = {"neutral": {}, "blink": {}, "shock": {"disc": True, "drop": 40.0, "pinch": 0.1}}


def extra(pen, V, f, view):
    """Generated parts drawn after the authored strokes: the cap and, for shock, disc eyes and an open mouth."""
    # cook's cap: a flat cream shape on the crown with one fold line and a stipple of dots
    cap = A((-150, -150), (-120, -232), (0, -262), (120, -232), (150, -150), (60, -170), (-60, -170))
    C = blob(V(cap, z=0), pen.rng, 1.0, 1.5, 30)
    pen.flat(C, PALETTE["CAP"])
    with pen.cv.clipped(ch.path_d(C) if hasattr(ch, "path_d") else kit.path_d(C)):
        pen.flat(V(A((40, -270), (160, -270), (160, -140), (60, -160)), z=0), PALETTE["CAP_SHADE"])
    pen.line(np.vstack([C, C[:2]]), 1.8, taper=(0.1, 0.1), tip=0.85, swell=0.25, wobble=0.2)
    pen.line(V(A((-60, -240), (-20, -220), (10, -180)), z=0), 1.7, taper=(0.1, 0.1), tip=0.85)
    if f.get("disc"):
        for side in (1, -1):
            if V.facing(side * 60, -30) > 0.15:
                ch.shock_eye(pen, V, side * 60.0, -34.0, 32.0, PALETTE["WHITE"])
        top = A((-34, 140), (-17, 132), (0, 130), (17, 132), (34, 140))
        bot = A((-34, 140), (-20, 168), (0, 176), (20, 168), (34, 140))
        ch.open_mouth(pen, V, top, bot, n_upper=6, n_lower=3, lip=PALETTE["LIP"])


# ---- 6. body: parts are drawing functions returning a Canvas, with pivots; bones hang them together
def torso():
    cv = Canvas((-150, -420, 150, 20), scale=2.0, pad=8)
    pen = Pen(cv, "cook", "torso")
    C = pen.shape(A((-110, -400), (110, -400), (130, -200), (120, 0), (-120, 0), (-130, -200)), PALETTE["CAP"], 2.0)
    pen.split(C, A((-160, -420), (-60, -420), (-40, 20), (-160, 20)), PALETTE["CAP_SHADE"])
    for x in (-40, 30):  # 3-5 long folds on the chest, 2-4 per panel
        pen.line(A((x, -330), (x + 10, -220), (x - 4, -90)), 1.8, taper=(0.3, 0.4), tip=0.6)
    return cv


def arm():
    cv = Canvas((-40, -10, 40, 300), scale=2.0, pad=8)
    pen = Pen(cv, "cook", "arm")
    pen.shape(A((-30, 0), (30, 0), (24, 290), (-24, 290)), PALETTE["CAP"], 2.0)
    return cv


def hand():
    return ch.draw_hand(PALETTE, True, "open", scale=2.0)


BONES = [
    Bone("hips", None, (0, 0), None, 0),
    Bone("torso", "hips", (0, 0), "torso", 2),
    Bone("head", "torso", (0, -400), "head_neutral", 4),
    Bone("arm", "torso", (100, -380), "arm", 5),
    Bone("hand", "arm", (0, 290), "hand", 6, scale=0.8),
]


def landmarks(c, expr, view, info):
    """Landmarks for Character.measure (720x1280 frame px), computed from the design."""
    s, x0, y0 = info["s"], info["x0"], info["y0"]
    V = c.view(expr, view)
    k = 720 / 1080

    def X(x, y, dz=0.0):
        p = V(np.array([[x, y]]), dz=dz)[0]
        return ((p[0] - x0) * s * k, (p[1] - y0) * s * k)
    sil = V.silhouette()
    return dict(crown=X(0, -220)[1], chin=X(0, 230)[1], hx=[int((sil[:, 0].min() - x0) * s * k),
                int((sil[:, 0].max() - x0) * s * k)], eye_y=X(0, -30)[1], eyeL=[X(-86, -30)[0], X(-34, -30)[0]],
                eyeR=[X(34, -30)[0], X(86, -30)[0]], eye_h=12 * s * k, nose_base=X(0, 78)[1],
                nose_w=abs(X(30, 70, 30)[0] - X(-30, 70, 30)[0]), mouth_y=X(0, 142)[1], mouth_w=92 * s * k,
                skin_pt=[int(X(90, 20)[0]), int(X(90, 20)[1])], beard=False)


DESIGN = {
    "name": "cook",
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
    "rim_pairs": [(PALETTE["SKIN"], PALETTE["SKIN_SHADE"]), (PALETTE["CAP"], PALETTE["CAP_SHADE"])],
    "landmarks": landmarks,
}
COOK = ch.Character(DESIGN)
DESIGN["presets"] = {
    "wave": lambda t=0.0, root=(0.0, 0.0): COOK.pose("neutral", "34", angles={"arm": -150 + 20 * math.sin(t * 6)},
                                                    root=root),
}


def main():
    from PIL import Image
    from toon.draw.rig import preview
    out = os.environ.get("TOON_SCRATCH", ".")
    ims = [Image.fromarray(COOK.draw_head(e, v, scale=1.0).render()) for e in ("neutral", "blink", "shock")
           for v in ("front", "34", "profile")]
    W = sum(i.width for i in ims)
    o = Image.new("RGB", (W, max(i.height for i in ims)), (31, 79, 184))
    x = 0
    for i in ims:
        o.paste(i, (x, 0), i)
        x += i.width
    o.save(os.path.join(out, "example_cook_heads.png"))
    Image.fromarray(preview(COOK.presets["wave"](0.3), (700, 1100), (0, -400), 0.8)).save(
        os.path.join(out, "example_cook_pose.png"))
    print("cook: measure(neutral, front) =", {k: (round(v, 3) if isinstance(v, float) else v)
                                              for k, v in COOK.measure("neutral", "front").items()})


if __name__ == "__main__":
    main()
