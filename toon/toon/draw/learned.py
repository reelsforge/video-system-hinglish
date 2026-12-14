"""The learned kit: our own fitted drawings turned into a library the code draws NEW characters from.

Nothing here is traced from a picture of the new character. The vocabulary (every stroke shape, width
profile, black mass, flat shape and dot) comes from fits of our own finished captain drawings
(`toon.films.gen_test.captain_fit`: four busts, and the full figure `figure_oar.png`); the code places,
warps, recolours and recombines it.

    from toon.draw import learned as L
    kit = L.kit()                                   # {name: Template}, built once and cached as JSON
    eye = L.place(kit["eye.open_hooded.l"], at=(700, 460), scale=0.5, warp={"sy": 1.2}, seed=3,
                  palette={"skin": "#f09d9a"}, part="eye_l")          # -> fit.Fitted in canvas px
    head = L.build_head(spec)                       # a whole head, same data format as a fit

Templates
---------
A Template is a fitted feature in a LOCAL frame (source px of the captain, centred on the feature),
with named landmarks (l, r, t, b, c for all; eye: inner, outer, pupil, lid; nose: tip, wing_l,
wing_r; mouth: corner_l, corner_r; ear: top, lobe) and the palette ROLE of every colour (skin, shade,
blush, eye_white, hair, beard, cloth, cloth_line, gold, teeth, tongue, mouth_dark, ink).

place(template, ...)
--------------------
  at, scale, rot (deg), mirror           similarity placement of the local frame
  warp = {sx, sy, taper, bend, shear, pinch}
                                          smooth shape warp in the template's normalised frame
                                          (u, v in [-1, 1]): narrower, taller, tapering top/bottom,
                                          arched (bend > 0 lifts the ends), sheared, pinched at the middle
  landmarks = {name: (x, y)}             then a smooth thin-plate warp that moves those landmarks there
  line_scale                              stroke widths x this (NOT x the warp: line weight stays in px)
  detail                                  0..1 keeps the heaviest/longest marks first (small features keep
                                          their main lines, not every tick)
  seed, jitter                            seeded variation: a smooth sideways drift of each stroke, small
                                          length/angle/width changes, dot drop-out; two uses never clone
  palette = {role: hex}                   recolour by role

Synthesisers (the fitted marks are the vocabulary)
--------------------------------------------------
  wrinkle_field(region, form_lines, spacing, ...)   furrows along form lines at the fitted spacing,
                                                     shapes sampled + warped from fitted wrinkles, never crossing
  hair_fill(shape, flows, ...)                       dashes from the fitted beard / moustache / hair strokes along
                                                     authored flows, density rising toward the edge
  stipple(centre, rx, ry, ...)                       blush dots with the fitted size / spacing / irregular outline
  plaid(shape, ...) / cloth_folds(shape, ...)        check lines and folds from the fitted shirt / trousers
  arm_hair(shape, ...)                               ticks from the fitted forearms

Head builder
------------
  build_head(spec) -> Fitted with parts labelled like the captain (skin, backing, ear_l, ear_r, eye_l,
  eye_r, brow_l, brow_r, nose, mouth, moustache, beard, hair, neck, shirt, plus 'prop'), so
  captain_fit.compose(..., source=...) mixes and moves it.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from toon.draw import fit as F
from toon.draw import ink

ROOT = Path(__file__).resolve().parents[3]
KIT_PATH = ROOT / "films" / "gen-test" / "out" / "learned" / "kit.json"
FIG_FIT = ROOT / "films" / "gen-test" / "out" / "learned" / "figure_oar.fit.json"

# the captain's paints and their roles (fits snap their own colours to these within dE 16)
ROLE_REFS = {
    "skin": ["#fa8169", "#fc846b", "#fc8267", "#f78b6b"], "shade": ["#bd4231", "#c53d2f", "#bd4737", "#ad4b36", "#ca7134"],
    "blush": ["#d13a2c", "#c03628", "#bf2f25", "#e04a3c"], "eye_white": ["#d69ec6", "#eabfe4"],
    "hair": ["#fcd86f", "#fdd876", "#fcdb6b", "#face77"], "beard": ["#fce2a0", "#fcde9a", "#fcde98", "#fbd99b"],
    "cloth": ["#d69ec6", "#d79bcb", "#dca0c8"], "cloth_line": ["#2f3ca4", "#1a2da8", "#4444aa", "#1b30a7"],
    "gold": ["#faa304", "#e8a50a", "#fcb304"], "teeth": ["#fce2bb", "#fcde9a"], "tongue": ["#f17187", "#f46059"],
    "mouth_red": ["#dd4e3f"], "ink": ["#32180e", "#29140b", "#2f160a", "#241810", "#2b170c"],
    "trousers": ["#b47742", "#cda175"], "sweat": ["#cbe4f7"],
}


def _lab1(h):
    return F._lab(F._rgb(h)[None, None])[0, 0]


_REF_LAB = [(r, _lab1(h)) for r, hs in ROLE_REFS.items() for h in hs]


def role_of(hexcol: str, part: str = "", max_de: float = 16.0) -> str:
    lab = _lab1(hexcol)
    best = min(_REF_LAB, key=lambda t: float(np.linalg.norm(t[1] - lab)))
    d = float(np.linalg.norm(best[1] - lab))
    if d > max_de:
        # dark marks are ink (tinted ink stays ink); anything else keeps its own colour
        return "ink" if lab[0] < 35 else "own"
    r = best[0]
    if r in ("eye_white", "cloth"):
        r = "cloth" if part in ("shirt",) else "eye_white"
    return r


# ------------------------------------------------------------------------------------------ templates

@dataclass
class Template:
    name: str
    kind: str
    fitted: F.Fitted          # records in local coords (origin = feature centre)
    landmarks: dict           # name -> [x, y] local
    size: tuple               # (w, h) of the ink/shape bbox
    roles: dict               # colour hex -> role
    source: str = ""
    meta: dict = field(default_factory=dict)


def _all_points(f: F.Fitted) -> np.ndarray:
    P = [np.asarray(r, float) for x in f.fills for r in x.rings] + \
        [np.asarray(r, float) for b in f.blacks for r in b.rings] + [np.asarray(s.pts, float) for s in f.strokes] + \
        [np.array([[d.x, d.y]]) for d in f.dots]
    return np.vstack(P) if P else np.zeros((1, 2))


def map_fitted(f: F.Fitted, fn, wk: float = 1.0, part: str | None = None) -> F.Fitted:
    """Apply a point map fn((N,2))->(N,2) to every record; stroke widths and dot radii x wk."""
    fills = [F.Fill(x.color, [fn(np.asarray(r, float)).tolist() for r in x.rings], x.order, part or x.part, x.area)
             for x in f.fills]
    blacks = [F.Black(b.color, [fn(np.asarray(r, float)).tolist() for r in b.rings], part or b.part, b.area)
              for b in f.blacks]
    strokes = [F.Stroke(s.color, fn(np.asarray(s.pts, float)).tolist(), [w * wk for w in s.widths], s.closed, part or s.part)
               for s in f.strokes]
    dots = []
    for d in f.dots:
        c = fn(np.array([[d.x, d.y]]))[0]
        pts = fn(np.asarray(d.pts, float)).tolist() if d.pts else None
        dots.append(F.Dot(float(c[0]), float(c[1]), d.r * wk, d.color, part or d.part, pts))
    return F.Fitted(f.width, f.height, fills, blacks, strokes, dots, f.palette, dict(f.meta))


def _merge(*fs: F.Fitted, width=1744, height=2336) -> F.Fitted:
    out = F.Fitted(width, height)
    for f in fs:
        if f is None:
            continue
        out.fills += f.fills
        out.blacks += f.blacks
        out.strokes += f.strokes
        out.dots += f.dots
    return out


def _bbox_in(f: F.Fitted, box) -> F.Fitted:
    """Records whose centre lies in box (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box

    def inside(P):
        c = np.asarray(P, float).reshape(-1, 2).mean(0)
        return x0 <= c[0] <= x1 and y0 <= c[1] <= y1
    return F.Fitted(f.width, f.height, [x for x in f.fills if inside(np.vstack(x.rings))],
                    [b for b in f.blacks if inside(np.vstack(b.rings))], [s for s in f.strokes if inside(s.pts)],
                    [d for d in f.dots if inside([[d.x, d.y]])], f.palette, dict(f.meta))


def _filter(f: F.Fitted, strokes=None, fills=True, blacks=True, dots=True) -> F.Fitted:
    return F.Fitted(f.width, f.height, f.fills if fills else [], f.blacks if blacks else [],
                    f.strokes if strokes is None else strokes, f.dots if dots else [], f.palette, dict(f.meta))


def make_template(name, kind, f: F.Fitted, source="", extra_lm=None, centre=None) -> Template:
    P = _all_points(_filter(f, fills=False)) if (f.strokes or f.blacks) else _all_points(f)
    lo, hi = P.min(0), P.max(0)
    c = np.asarray(centre, float) if centre is not None else (lo + hi) / 2
    loc = map_fitted(f, lambda Q: Q - c)
    lm = {"l": [lo[0] - c[0], (lo[1] + hi[1]) / 2 - c[1]], "r": [hi[0] - c[0], (lo[1] + hi[1]) / 2 - c[1]],
          "t": [0.0, lo[1] - c[1]], "b": [0.0, hi[1] - c[1]], "c": [0.0, 0.0]}
    for k, v in (extra_lm or {}).items():
        lm[k] = [float(v[0] - c[0]), float(v[1] - c[1])]
    roles = {}
    for x in loc.fills + loc.blacks + loc.strokes + loc.dots:
        roles.setdefault(x.color, role_of(x.color, x.part))
    return Template(name, kind, loc, lm, (float(hi[0] - lo[0]), float(hi[1] - lo[1])), roles, source)


def _eye_lm(f: F.Fitted):
    ws = [x for x in f.fills if role_of(x.color) == "eye_white"]
    out = {}
    if ws:
        W = np.vstack([np.vstack(x.rings) for x in ws])
        out["eye_l"] = W[W[:, 0].argmin()]
        out["eye_r"] = W[W[:, 0].argmax()]
        out["lid"] = W[W[:, 1].argmin()]
    bl = sorted(f.blacks, key=lambda b: -b.area)
    if bl:
        B = np.vstack(bl[0].rings)
        out["pupil"] = B.mean(0)
    if "eye_l" not in out and f.strokes:  # closed eye: the longest stroke is the lid
        s = max(f.strokes, key=lambda s: s.length)
        P = np.asarray(s.pts)
        out["eye_l"], out["eye_r"] = P[P[:, 0].argmin()], P[P[:, 0].argmax()]
        out["lid"] = P[P[:, 1].argmin()]
    return out


def _mouth_lm(f: F.Fitted):
    P = _all_points(_filter(f, fills=False, dots=False))
    return {"corner_l": P[P[:, 0].argmin()], "corner_r": P[P[:, 0].argmax()]}


def _nose_lm(f: F.Fitted):
    out = {}
    bl = sorted(f.blacks, key=lambda b: -b.area)[:2]
    if len(bl) == 2:
        cs = sorted([np.vstack(b.rings).mean(0) for b in bl], key=lambda c: c[0])
        out["nostril_l"], out["nostril_r"] = cs
    P = _all_points(_filter(f, fills=False, dots=False))
    out["tip"] = P[P[:, 1].argmax()]
    return out


def _split_strokes_by(f: F.Fitted, pred) -> F.Fitted:
    return F.Fitted(f.width, f.height, [], [], [s for s in f.strokes if pred(s)], [], f.palette, dict(f.meta))


def build_kit(save: bool = True) -> dict:
    """Cut the captain fits (and the figure fit) into named templates."""
    from toon.films.gen_test import captain_fit as C
    caps = {e: C.fitted(e) for e in C.EXPRS}
    T = {}

    def part(e, p):
        return caps[e].select({p})

    eye_states = {"smug": "open_hooded", "blink": "closed", "grin": "squint", "shock": "disc"}
    for e, st in eye_states.items():
        for side in ("l", "r"):
            g = part(e, f"eye_{side}")
            T[f"eye.{st}.{side}"] = make_template(f"eye.{st}.{side}", "eye", g, e, _eye_lm(g))
    for e, st in (("smug", "flat"), ("shock", "arched")):
        for side in ("l", "r"):
            T[f"brow.{st}.{side}"] = make_template(f"brow.{st}.{side}", "brow", part(e, f"brow_{side}"), e)
    for e, st in (("smug", "bulb"), ("shock", "long")):
        g = part(e, "nose")
        T[f"nose.{st}"] = make_template(f"nose.{st}", "nose", g, e, _nose_lm(g))
    for side in ("l", "r"):
        g = part("smug", f"ear_{side}")
        P = _all_points(_filter(g, fills=False))
        T[f"ear.{side}"] = make_template(f"ear.{side}", "ear", g, "smug",
                                         {"top": P[P[:, 1].argmin()], "lobe": P[P[:, 1].argmax()]})
    for e, st in (("smug", "closed"), ("grin", "grin"), ("shock", "shock")):
        g = part(e, "mouth")
        if st == "closed":  # the closed mouth: lips and the line, without the moustache hair hanging into it
            g = F.Fitted(g.width, g.height, [x for x in g.fills if role_of(x.color) != "beard"], g.blacks,
                         [s for s in g.strokes if s.length > 60 and np.asarray(s.pts)[:, 1].mean() > 1170], g.dots)
        T[f"mouth.{st}"] = make_template(f"mouth.{st}", "mouth", g, e, _mouth_lm(g))
    T["moustache"] = make_template("moustache", "moustache", part("smug", "moustache"), "smug")
    T["beard"] = make_template("beard", "beard", part("smug", "beard"), "smug")
    hair = part("smug", "hair")
    T["hair.locks.l"] = make_template("hair.locks.l", "hair", _bbox_in(hair, (0, 0, 600, 2336)), "smug")
    T["hair.locks.r"] = make_template("hair.locks.r", "hair", _bbox_in(hair, (1000, 0, 1744, 2336)), "smug")
    # wrinkle groups by region (smug skin and eye strokes, by where they sit)
    skin = part("smug", "skin")
    eyes = caps["smug"].select({"eye_l", "eye_r"})
    groups = {
        "forehead": (skin, (330, 60, 1250, 395)),
        "crows_feet.l": (eyes, (360, 560, 480, 760)), "crows_feet.r": (eyes, (1130, 570, 1240, 780)),
        "bags.l": (eyes, (440, 650, 760, 810)), "bags.r": (eyes, (880, 660, 1200, 810)),
        "nasolabial.l": (skin, (430, 760, 640, 1150)), "nasolabial.r": (skin, (1030, 760, 1260, 1150)),
        "cheek.l": (skin, (200, 700, 440, 1250)), "cheek.r": (skin, (1220, 700, 1330, 1250)),
        "neck": (part("smug", "neck"), (300, 1400, 1300, 2336)),
        "chin": (part("grin", "skin"), (500, 1550, 1150, 1700)),
    }
    for k, (src, box) in groups.items():
        g = _bbox_in(src, box)
        g = F.Fitted(g.width, g.height, [], [], [s for s in g.strokes if s.length < 420], [], g.palette)
        if g.strokes:
            T[f"wrinkles.{k}"] = make_template(f"wrinkles.{k}", "wrinkles", g, "smug")
    sh = part("smug", "shirt")
    T["collar"] = make_template("collar", "collar", _bbox_in(sh, (200, 1950, 1500, 2336)), "smug")
    # the figure: hands, forearms (hair ticks), feet, trouser folds
    if FIG_FIT.exists():
        fig = F.load(FIG_FIT)
        figboxes = {"hand.grip_top": (1070, 680, 1340, 950), "hand.grip_low": (490, 1450, 810, 1710),
                    "forearm.r": (1150, 900, 1420, 1220), "forearm.l": (410, 1200, 650, 1560),
                    "foot.l": (280, 2410, 570, 2650), "foot.r": (1050, 2370, 1430, 2610),
                    "folds.trousers": (560, 1700, 1300, 2100)}
        for k, box in figboxes.items():
            g = _bbox_in(fig, box)
            if k == "folds.trousers":
                g = F.Fitted(g.width, g.height, [], g.blacks, g.strokes, [], g.palette)
            T[k] = make_template(k, k.split(".")[0], g, "figure_oar")
    if save:
        KIT_PATH.parent.mkdir(parents=True, exist_ok=True)
        d = {k: {"name": t.name, "kind": t.kind, "fitted": asdict(t.fitted), "landmarks": t.landmarks,
                 "size": t.size, "roles": t.roles, "source": t.source} for k, t in T.items()}
        KIT_PATH.write_text(json.dumps(d, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))
    return T


@lru_cache(maxsize=1)
def kit(rebuild: bool = False) -> dict:
    if KIT_PATH.exists() and not rebuild:
        d = json.loads(KIT_PATH.read_text())
        out = {}
        for k, v in d.items():
            fd = v["fitted"]
            f = F.Fitted(fd["width"], fd["height"], [F.Fill(**r) for r in fd["fills"]], [F.Black(**r) for r in fd["blacks"]],
                         [F.Stroke(**r) for r in fd["strokes"]], [F.Dot(**r) for r in fd["dots"]], fd.get("palette", []),
                         fd.get("meta", {}))
            out[k] = Template(v["name"], v["kind"], f, v["landmarks"], tuple(v["size"]), v["roles"], v["source"])
        return out
    return build_kit()


# ------------------------------------------------------------------------------------------ warps

def param_warp(size, sx=1.0, sy=1.0, taper=0.0, bend=0.0, shear=0.0, pinch=0.0, droop=0.0):
    """A smooth warp of the local frame. u, v = x / (w/2), y / (h/2).
    taper > 0 narrows the top; bend > 0 lifts the ends (smile / arch); pinch > 0 narrows the middle
    height; droop > 0 pulls the outer ends down on the +x side only (one-sided)."""
    hw, hh = max(size[0] / 2, 1.0), max(size[1] / 2, 1.0)

    def fn(P):
        P = np.asarray(P, float)
        u, v = P[:, 0] / hw, P[:, 1] / hh
        x = P[:, 0] * sx * (1 - taper * v * 0.5)
        y = P[:, 1] * sy * (1 - pinch * np.exp(-u * u * 2.0)) - bend * hh * sy * (u * u) + droop * hh * sy * np.clip(u, 0, None) ** 2
        x = x + shear * y
        return np.stack([x, y], 1)
    return fn


def tps(src: np.ndarray, dst: np.ndarray, smooth: float = 0.0):
    """Thin-plate spline map that sends src points to dst (identity far away is not guaranteed; pass
    anchor points that should stay put in src/dst too)."""
    from scipy.interpolate import RBFInterpolator
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if len(src) < 3:
        d = (dst - src).mean(0)
        return lambda P: np.asarray(P, float) + d
    r = RBFInterpolator(src, dst - src, kernel="thin_plate_spline", smoothing=smooth)
    return lambda P: np.asarray(P, float) + r(np.asarray(P, float))


def _rot(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def place(t: Template, at=(0.0, 0.0), scale=1.0, rot=0.0, mirror=False, warp: dict | None = None,
          landmarks: dict | None = None, line_scale: float = 1.0, detail: float = 1.0, seed: int | None = None,
          jitter: float = 0.8, palette: dict | None = None, part: str | None = None, keep_roles=None,
          drop_roles=(), width=1744, height=2336) -> F.Fitted:
    """Place a template on the canvas (see the module docstring). Returns a Fitted in canvas px."""
    rng = np.random.default_rng(seed) if seed is not None else None
    f = t.fitted
    # ---- detail: keep the heaviest / longest marks
    strokes = list(f.strokes)
    if detail < 1.0 and strokes:
        # heaviest/longest first; a fat short mark is a pupil or a blob, never pruned
        score = np.array([s.length * (np.mean(s.widths) ** 0.5) + (1e6 if np.mean(s.widths) >= 9 else 0) for s in strokes])
        k = max(1, int(round(len(strokes) * detail)))
        keep = set(np.argsort(-score)[:k].tolist())
        strokes = [s for i, s in enumerate(strokes) if i in keep]
    dots = list(f.dots)
    if detail < 1.0 and dots:  # keep the biggest dots (pupils, highlights) first
        dots = sorted(dots, key=lambda d: -d.r)[: max(1, int(round(len(dots) * detail)))]
    fills, blacks = list(f.fills), list(f.blacks)
    if keep_roles is not None or drop_roles:
        def ok(c):
            r = t.roles.get(c, role_of(c))
            return (keep_roles is None or r in keep_roles) and r not in drop_roles
        fills = [x for x in fills if ok(x.color)]
        blacks = [x for x in blacks if ok(x.color)]
        strokes = [x for x in strokes if ok(x.color)]
        dots = [x for x in dots if ok(x.color)]
    g = F.Fitted(width, height, fills, blacks, strokes, dots)
    # ---- seeded variation on the local shapes
    if rng is not None and jitter > 0:
        g = _vary(g, rng, jitter)
    # ---- warp chain: mirror, shape warp, similarity, landmark TPS
    W = param_warp(t.size, **(warp or {}))
    R = _rot(rot)
    sgn = -1.0 if mirror else 1.0
    at = np.asarray(at, float)

    def base(P):
        P = np.asarray(P, float).copy()
        P[:, 0] *= sgn
        return (W(P) * scale) @ R.T + at
    fn = base
    if landmarks:
        names = [k for k in landmarks if k in t.landmarks]
        src = base(np.array([t.landmarks[k] for k in names], float))
        dst = np.array([landmarks[k] for k in names], float)
        # anchors on a ring around the feature keep the far field still
        lo = base(np.array([[-t.size[0], -t.size[1]], [t.size[0], -t.size[1]], [t.size[0], t.size[1]],
                            [-t.size[0], t.size[1]]], float) * 0.9)
        m = tps(np.vstack([src, lo]), np.vstack([dst, lo]))
        fn = lambda P: m(base(P))  # noqa: E731
    out = map_fitted(g, fn, wk=line_scale, part=part)
    if palette:
        recolour(out, palette, t.roles)
    return out


def _vary(g: F.Fitted, rng, jitter: float) -> F.Fitted:
    """Smooth, seeded variation: every stroke drifts sideways by a low-frequency wave, turns a little
    about its middle and changes length by a few per cent; dots move and change size; a few ticks drop."""
    strokes = []
    for s in g.strokes:
        P = np.asarray(s.pts, float)
        if len(P) >= 2:
            c = P.mean(0)
            a = math.radians(rng.normal(0, 2.0))
            k = 1 + rng.normal(0, 0.05)
            P = (P - c) @ _rot(math.degrees(a)).T * k + c
            d = ink.arclen(P)
            Lt = max(d[-1], 1e-6)
            T = np.gradient(P, axis=0)
            N = np.stack([-T[:, 1], T[:, 0]], 1) / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
            ph, fr = rng.uniform(0, 2 * math.pi), rng.uniform(0.6, 1.4)
            amp = jitter * min(1.0, Lt / 40.0)
            P = P + N * (amp * np.sin(ph + fr * math.pi * d / Lt))[:, None]
            if len(s.pts) <= 4 and Lt < 25 and rng.uniform() < 0.06:
                continue  # an occasional tick left out
        w = [x * (1 + rng.normal(0, 0.04)) for x in s.widths]
        strokes.append(F.Stroke(s.color, P.tolist(), w, s.closed, s.part))
    dots = []
    for d in g.dots:
        if rng.uniform() < 0.08:
            continue
        dx, dy = rng.normal(0, 0.8, 2)
        k = 1 + rng.normal(0, 0.12)
        pts = ((np.asarray(d.pts) - [d.x, d.y]) * k + [d.x + dx, d.y + dy]).tolist() if d.pts else None
        dots.append(F.Dot(d.x + dx, d.y + dy, d.r * k, d.color, d.part, pts))
    return F.Fitted(g.width, g.height, g.fills, g.blacks, strokes, dots, g.palette, g.meta)


def recolour(f: F.Fitted, palette: dict, roles: dict | None = None) -> F.Fitted:
    roles = roles or {}
    for x in f.fills + f.blacks + f.strokes + f.dots:
        r = roles.get(x.color) or role_of(x.color, x.part)
        if r == "ink" and "ink" in palette:
            # ink keeps its tint relation: the main ink becomes the new ink; tinted ink stays tinted
            if np.linalg.norm(_lab1(x.color) - _lab1("#32180e")) < 14:
                x.color = palette["ink"]
        elif r in palette:
            x.color = palette[r]
    return f


# ------------------------------------------------------------------------------------------ occupancy

class Occupancy:
    """Raster of where ink already is, so synthesised marks never cross (lines end at T-junctions)."""

    def __init__(self, width=1744, height=2336, k=0.5):
        self.k = k
        self.im = Image.new("L", (int(width * k) + 1, int(height * k) + 1), 0)
        self.d = ImageDraw.Draw(self.im)

    def add(self, s: F.Stroke, pad=2.0):
        P = np.asarray(s.pts) * self.k
        w = max(1, int(round((np.mean(s.widths) + 2 * pad) * self.k)))
        self.d.line([tuple(p) for p in P], fill=255, width=w)

    def add_fitted(self, f: F.Fitted, pad=2.0):
        for s in f.strokes:
            self.add(s, pad)
        for b in f.blacks:
            for r in b.rings:
                self.d.polygon([tuple(p) for p in np.asarray(r) * self.k], fill=255)

    def hits(self, s: F.Stroke, pad=1.0) -> bool:
        P = ink.resample(np.asarray(s.pts, float), 2.0) * self.k
        A = np.asarray(self.im)
        ij = np.round(P).astype(int)
        ij[:, 0] = np.clip(ij[:, 0], 0, A.shape[1] - 1)
        ij[:, 1] = np.clip(ij[:, 1], 0, A.shape[0] - 1)
        return bool((A[ij[:, 1], ij[:, 0]] > 0).any())


def _inside(poly, P):
    return ink.inside(np.asarray(poly, float), np.atleast_2d(P))


# ------------------------------------------------------------------------------------------ vocabularies

def _norm_stroke(s: F.Stroke):
    """A stroke as a shape: chord along +x from 0 to 1, sideways wiggle in chord units, widths."""
    P = np.asarray(s.pts, float)
    a, b = P[0], P[-1]
    ch = b - a
    L = float(np.linalg.norm(ch))
    if L < 1e-6:
        return None
    ex = ch / L
    ey = np.array([-ex[1], ex[0]])
    Q = np.stack([(P - a) @ ex / L, (P - a) @ ey / L], 1)
    return {"q": Q, "w": np.asarray(s.widths, float), "len": L, "color": s.color}


@lru_cache(maxsize=8)
def vocab(name: str) -> list:
    """Normalised stroke shapes from the kit: 'wrinkle', 'beard', 'hair', 'arm_hair', 'fold'."""
    K = kit()
    src = {"wrinkle": [k for k in K if k.startswith("wrinkles.") and "neck" not in k],
           "neck": ["wrinkles.neck"], "beard": ["beard", "moustache"], "hair": ["hair.locks.l", "hair.locks.r"],
           "arm_hair": ["forearm.r", "forearm.l"], "fold": ["folds.trousers"]}[name]
    out = []
    for k in src:
        if k not in K:
            continue
        for s in K[k].fitted.strokes:
            if name in ("beard", "arm_hair") and s.length > 90:
                continue
            if name == "wrinkle" and not (25 < s.length < 300):
                continue
            n = _norm_stroke(s)
            lim = 0.12 if name == "hair" else 0.45  # hair: the calmer strands only
            if n is not None and np.abs(n["q"][:, 1]).max() < lim:
                out.append(n)
    return out


def _lay(nv, A, B, width_k=1.0, bow=1.0):
    """Put a normalised stroke shape between points A and B."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    ch = B - A
    L = np.linalg.norm(ch)
    ex = ch / max(L, 1e-9)
    ey = np.array([-ex[1], ex[0]])
    Q = nv["q"]
    P = A + np.outer(Q[:, 0] * L, ex) + np.outer(Q[:, 1] * L * bow, ey)
    return P, nv["w"] * width_k


# ------------------------------------------------------------------------------------------ synthesisers

def _curve_point(C, s):
    d = ink.arclen(C)
    s = np.clip(s, 0, d[-1])
    x, y = np.interp(s, d, C[:, 0]), np.interp(s, d, C[:, 1])
    i = min(len(C) - 2, int(np.searchsorted(d, s, side="right") - 1))
    t = C[i + 1] - C[i]
    t = t / max(np.linalg.norm(t), 1e-9)
    return np.array([x, y]), t


def wrinkle_field(region, form_lines, spacing=28.0, n_rows=4, length=(60, 160), gap=(10, 50), width=None,
                  seed=0, occ: Occupancy | None = None, colour="#32180e", part="skin", amount=1.0,
                  vocab_name="wrinkle", taper_rows=True, check=True) -> F.Fitted:
    """Furrows laid along form lines. Each form line is copied n_rows times at `spacing` (the fitted
    forehead spacing is ~0.03 HH), each copy is cut into marks of fitted lengths with gaps, every mark
    takes the shape and width profile of a fitted wrinkle, scaled to its length; marks that would
    touch existing ink are dropped (no crossings). `amount` (0..1) thins the field for younger faces."""
    rng = np.random.default_rng(seed)
    V = vocab(vocab_name)
    occ = occ or Occupancy()
    out = []
    for fl in form_lines:
        C0 = ink.catmull_rom(np.asarray(fl, float), False, 2.0)
        N = ink.normals(C0)
        for r in range(n_rows):
            off = (r - (n_rows - 1) / 2) * spacing + rng.normal(0, spacing * 0.12)
            C = C0 + N * off
            Ltot = ink.arclen(C)[-1]
            s = rng.uniform(0, gap[1])
            while s < Ltot - length[0] * 0.5:
                Lm = rng.uniform(*length)
                if taper_rows:  # outer rows shorter, as in the fitted forehead
                    Lm *= 1 - 0.35 * abs(r - (n_rows - 1) / 2) / max(1, n_rows / 2)
                if rng.uniform() > amount:
                    s += Lm + rng.uniform(*gap)
                    continue
                e = min(Ltot, s + Lm)
                pts_c = np.array([_curve_point(C, q)[0] for q in np.linspace(s, e, 8)])
                nv = V[rng.integers(len(V))]
                # follow the form curve and add the fitted mark's own wiggle sideways
                d = ink.arclen(pts_c)
                Q = nv["q"]
                x = np.clip(Q[:, 0], 0, 1) * d[-1]
                base = np.stack([np.interp(x, d, pts_c[:, 0]), np.interp(x, d, pts_c[:, 1])], 1)
                T = np.gradient(base, axis=0)
                Nn = np.stack([-T[:, 1], T[:, 0]], 1) / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
                P = base + Nn * (Q[:, 1] * d[-1] * 0.6)[:, None]
                w = nv["w"] * (width / np.median(nv["w"]) if width else 1.0)
                st = F.Stroke(colour, P.tolist(), w.tolist(), False, part)
                if _inside(region, P).all() and (not check or not occ.hits(st)):
                    occ.add(st, pad=spacing * 0.18)
                    out.append(st)
                s = e + rng.uniform(*gap)
    return F.Fitted(1744, 2336, strokes=out)


def mark_along(curve, vocab_name="wrinkle", seed=0, width=None, colour="#32180e", part="skin", wiggle=0.6,
               taper=(1.0, 1.0)) -> F.Stroke:
    """One fitted mark laid along an authored curve (a nose bridge, a lid crease): the curve gives the
    path, the sampled fitted mark gives the wiggle and the width profile."""
    rng = np.random.default_rng(seed)
    V = vocab(vocab_name)
    nv = V[rng.integers(len(V))]
    C = ink.catmull_rom(np.asarray(curve, float), False, 2.0)
    d = ink.arclen(C)
    Q = nv["q"]
    x = np.clip(Q[:, 0], 0, 1) * d[-1]
    base = np.stack([np.interp(x, d, C[:, 0]), np.interp(x, d, C[:, 1])], 1)
    T = np.gradient(base, axis=0)
    N = np.stack([-T[:, 1], T[:, 0]], 1) / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    P = base + N * (Q[:, 1] * d[-1] * wiggle * 0.25)[:, None]
    w = nv["w"] * (width / np.median(nv["w"]) if width else 1.0)
    w = w * np.interp(np.linspace(0, 1, len(w)), [0, 0.5, 1], [taper[0], 1.0, taper[1]])
    return F.Stroke(colour, P.tolist(), w.tolist(), False, part)


def _flow_dir(p, flows):
    best, bd = None, 1e18
    acc = np.zeros(2)
    for fl in flows:
        C = ink.catmull_rom(np.asarray(fl, float), False, 4.0)
        d = np.linalg.norm(C - p, axis=1)
        i = int(d.argmin())
        t = C[min(i + 1, len(C) - 1)] - C[max(i - 1, 0)]
        t = t / max(np.linalg.norm(t), 1e-9)
        wgt = 1.0 / (d[i] + 20.0) ** 2
        if acc @ t < 0:
            t = -t
        acc = acc + t * wgt
        if d[i] < bd:
            bd, best = d[i], t
    n = np.linalg.norm(acc)
    return acc / n if n > 1e-9 else (best if best is not None else np.array([0, 1.0]))


def hair_fill(shape, flows, n=200, length=(18, 45), seed=0, occ: Occupancy | None = None, colour="#32180e",
              part="hair", vocab_name="beard", edge_boost=2.5, width_k=1.0, min_gap=10.0) -> F.Fitted:
    """Dashes inside `shape` along authored `flows`, sampled from the fitted beard / moustache / hair
    strokes, with density rising toward the edge (x edge_boost), never touching each other."""
    rng = np.random.default_rng(seed)
    V = vocab(vocab_name)
    occ = occ or Occupancy()
    poly = np.asarray(shape, float)
    lo, hi = poly.min(0), poly.max(0)
    out = []
    tries = 0
    edge = ink.catmull_rom(poly, True, 4.0)
    depth_scale = 0.25 * min(hi - lo)
    while len(out) < n and tries < n * 30:
        tries += 1
        p = rng.uniform(lo, hi)
        if not _inside(poly, p)[0]:
            continue
        de = np.min(np.linalg.norm(edge - p, axis=1))
        pr = (1 + (edge_boost - 1) * math.exp(-de / max(depth_scale * 0.35, 1))) / edge_boost
        if rng.uniform() > pr:
            continue
        t = _flow_dir(p, flows)
        nv = V[rng.integers(len(V))]
        Lm = rng.uniform(*length)
        A = p - t * Lm / 2
        B = p + t * Lm / 2
        P, w = _lay(nv, A, B, width_k, bow=rng.choice([-1, 1]))
        st = F.Stroke(colour, P.tolist(), w.tolist(), False, part)
        if not _inside(poly, P).all() or occ.hits(st):
            continue
        occ.add(st, pad=min_gap / 2)
        out.append(st)
    return F.Fitted(1744, 2336, strokes=out)


def _blush_dots():
    K = kit()
    ds = [d for t in ("eye.open_hooded.l", "eye.open_hooded.r") for d in K[t].fitted.dots
          if role_of(d.color) in ("blush", "shade", "own") and d.color != K[t].fitted.meta.get("ink")]
    return ds


def stipple(centre, rx, ry, n=90, colour="#d65050", seed=0, part="skin", size_k=1.0) -> F.Fitted:
    """A blush oval of dots with the fitted dot sizes and irregular outlines (density falls off
    toward the rim; minimum spacing ~ the fitted nearest-neighbour spacing)."""
    rng = np.random.default_rng(seed)
    src = _blush_dots() or [F.Dot(0, 0, 3.0, colour)]
    out = []
    pts = []
    tries = 0
    min_d = 2.6 * np.median([d.r for d in src]) * size_k
    while len(out) < n and tries < n * 40:
        tries += 1
        a, r = rng.uniform(0, 2 * math.pi), math.sqrt(rng.uniform())
        if rng.uniform() > 1.15 - r:
            continue
        p = np.array([centre[0] + rx * r * math.cos(a), centre[1] + ry * r * math.sin(a)])
        if pts and np.min(np.linalg.norm(np.asarray(pts) - p, axis=1)) < min_d:
            continue
        d = src[rng.integers(len(src))]
        k = size_k * (1 - 0.35 * r)
        shp = ((np.asarray(d.pts) - [d.x, d.y]) * k + p).tolist() if d.pts else None
        out.append(F.Dot(float(p[0]), float(p[1]), d.r * k, colour, part, shp))
        pts.append(p)
    return F.Fitted(1744, 2336, dots=out)


def plaid(shape, spacing=60.0, angle=8.0, colour="#2f3ca4", width=4.0, seed=0, part="shirt") -> F.Fitted:
    """Check lines across a shape (the fitted shirt's line colour, width and wobble)."""
    rng = np.random.default_rng(seed)
    poly = np.asarray(shape, float)
    lo, hi = poly.min(0), poly.max(0)
    c = (lo + hi) / 2
    R = _rot(angle)
    out = []
    span = np.linalg.norm(hi - lo)
    for axis in (0, 1):
        for k in np.arange(-span / 2, span / 2, spacing):
            line = np.array([[k, t] for t in np.linspace(-span / 2, span / 2, 40)])
            if axis:
                line = line[:, ::-1]
            P = line @ R.T + c
            P = P + rng.normal(0, 1.2, P.shape)
            ins = _inside(poly, P)
            run = []
            for p, i in zip(P, ins):
                if i:
                    run.append(p)
                elif len(run) >= 2:
                    out.append(F.Stroke(colour, np.asarray(run).tolist(), [width] * len(run), False, part))
                    run = []
                else:
                    run = []
            if len(run) >= 2:
                out.append(F.Stroke(colour, np.asarray(run).tolist(), [width] * len(run), False, part))
    return F.Fitted(1744, 2336, strokes=out)


def cloth_folds(shape, anchors, seed=0, colour=None, part="shirt", scale=1.0, occ=None) -> F.Fitted:
    """Fold marks from the fitted trousers placed at anchor points (x, y, angle deg, length px)."""
    rng = np.random.default_rng(seed)
    V = vocab("fold")
    occ = occ or Occupancy()
    out = []
    for (x, y, ang, Lm) in anchors:
        for _ in range(6):
            nv = V[rng.integers(len(V))]
            t = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
            P, w = _lay(nv, np.array([x, y]) - t * Lm / 2, np.array([x, y]) + t * Lm / 2, scale)
            st = F.Stroke(colour or nv["color"], P.tolist(), w.tolist(), False, part)
            if _inside(shape, P).all() and not occ.hits(st):
                occ.add(st)
                out.append(st)
                break
    return F.Fitted(1744, 2336, strokes=out)


def arm_hair(shape, flows, n=60, seed=0, occ=None, colour="#32180e", part="skin") -> F.Fitted:
    return hair_fill(shape, flows, n=n, length=(10, 22), seed=seed, occ=occ, colour=colour, part=part,
                     vocab_name="arm_hair", edge_boost=1.6, width_k=0.8, min_gap=8.0)


# ------------------------------------------------------------------------------------------ head builder

def contour_strokes(poly, width=7.5, colour="#32180e", part="skin", breaks=(), seed=0) -> list:
    """The head outline as a few long pen strokes (the fitted contour weight, ~1.15x interior), with
    optional breaks [(s0, s1)] in arc-length fractions (lit side), each piece with blunt ends and a
    gentle swell like the fitted contours."""
    rng = np.random.default_rng(seed)
    C = ink.catmull_rom(np.asarray(poly, float), True, 3.0)
    d = ink.arclen(C)
    Lt = d[-1]
    cuts = sorted(set([0.0, 1.0] + [b for br in breaks for b in br]))
    out = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if any(abs(a - br[0]) < 1e-9 and abs(b - br[1]) < 1e-9 for br in breaks):
            continue
        sel = (d >= a * Lt) & (d <= b * Lt)
        P = C[sel][::4]
        if len(P) < 2:
            continue
        s = np.linspace(0, 1, len(P))
        w = width * (0.92 + 0.16 * np.sin(math.pi * s) + rng.normal(0, 0.03, len(P)))
        out.append(F.Stroke(colour, P.tolist(), w.tolist(), False, part))
    return out


def fill_poly(poly, colour, part, order=0, smooth=True) -> F.Fill:
    P = ink.catmull_rom(np.asarray(poly, float), True, 3.0)[:-1] if smooth else np.asarray(poly, float)
    if ink.polygon_area(P) < 0:
        P = P[::-1]
    return F.Fill(colour, [P.tolist()], order, part, float(abs(ink.polygon_area(P))))


def black_poly(poly, colour, part, smooth=True) -> F.Black:
    P = ink.catmull_rom(np.asarray(poly, float), True, 2.0)[:-1] if smooth else np.asarray(poly, float)
    if ink.polygon_area(P) < 0:
        P = P[::-1]
    return F.Black(colour, [P.tolist()], part, float(abs(ink.polygon_area(P))))


def build_head(spec: dict) -> F.Fitted:
    """Assemble a head from a spec (see expert_learned.py for a full example):
      outline: polygon (canvas px); palette: {role: hex}; contour_w; contour_breaks
      shades: [(polygon, role)]        hard-edged second-tone shapes
      features: [{template, part, at, scale, rot, mirror, warp, landmarks, detail, seed, keep_roles, drop_roles}]
      hair: {black: polygon, part_line: polyline, highlights: {...hair_fill args}} or {fill: polygon, ...}
      wrinkles: [{region, form_lines, ...wrinkle_field args}]
      blush: [{centre, rx, ry, n}]
      body: [Fitted]  (neck, collar, clothes, props: already built records)
    Returns a Fitted whose records carry captain part names."""
    pal = spec["palette"]
    ink_c = pal.get("ink", "#32180e")
    occ = Occupancy()
    recs = []
    outline = spec["outline"]
    skin = F.Fitted(1744, 2336, fills=[fill_poly(outline, pal["skin"], "skin", 0)])
    backing = F.Fitted(1744, 2336, fills=[fill_poly(outline, pal["skin"], "backing", -1)])
    recs += [skin, backing]
    shades = [fill_poly(sh[0], pal.get(sh[1], pal["shade"]), sh[2] if len(sh) > 2 else "skin", 1,
                        smooth=sh[3] if len(sh) > 3 else True) for sh in spec.get("shades", [])]
    recs.append(F.Fitted(1744, 2336, fills=shades))
    K = kit()
    feats = []
    for ft in spec.get("features", []):
        t = K[ft["template"]]
        g = place(t, at=ft.get("at", (0, 0)), scale=ft.get("scale", 1.0), rot=ft.get("rot", 0.0),
                  mirror=ft.get("mirror", False), warp=ft.get("warp"), landmarks=ft.get("landmarks"),
                  line_scale=ft.get("line_scale", 1.0), detail=ft.get("detail", 1.0), seed=ft.get("seed"),
                  jitter=ft.get("jitter", 0.8), palette={**pal, **ft.get("palette", {})}, part=ft["part"], keep_roles=ft.get("keep_roles"),
                  drop_roles=ft.get("drop_roles", ()))
        if ft.get("clip"):  # keep only marks inside a polygon (e.g. a mouth's lip colour inside the face)
            g = _clip(g, ft["clip"])
        feats.append(g)
        occ.add_fitted(g, pad=6.0)
    for b in spec.get("body", []):
        occ.add_fitted(b, pad=4.0)
    cont = contour_strokes(outline, spec.get("contour_w", 7.5), ink_c, "skin", spec.get("contour_breaks", ()),
                           seed=spec.get("seed", 0))
    for s in cont:
        occ.add(s, pad=6.0)
    recs.append(F.Fitted(1744, 2336, strokes=cont))
    recs += feats
    for wf in spec.get("wrinkles", []):
        args = {k: v for k, v in wf.items() if k not in ("region", "form_lines")}
        args.setdefault("colour", ink_c)
        recs.append(wrinkle_field(wf["region"], wf["form_lines"], occ=occ, **args))
    for bl in spec.get("blush", []):
        recs.append(stipple(bl["centre"], bl["rx"], bl["ry"], bl.get("n", 80), pal.get("blush", "#d65050"),
                            bl.get("seed", 0), "skin", bl.get("size_k", 1.0)))
    hair = spec.get("hair")
    if hair:
        if "black" in hair:
            hb = F.Fitted(1744, 2336, blacks=[black_poly(hair["black"], pal.get("hair", ink_c), "hair")])
            if hair.get("part_line") is not None:
                P = np.asarray(hair["part_line"], float)
                hb.strokes.append(F.Stroke(pal["skin"], P.tolist(), list(np.linspace(hair.get("part_w", 7), 2.5, len(P))),
                                           False, "hair"))
            recs.append(hb)
            occh = Occupancy()
            if hair.get("comb"):  # slick hair: lifted comb lines laid along the hair flow like furrows
                cb = dict(hair["comb"])
                fl = cb.pop("form_lines")
                recs.append(wrinkle_field(hair["black"], fl, occ=occh, part="hair", **cb))
            if hair.get("highlights"):
                hl = dict(hair["highlights"])
                recs.append(hair_fill(hair["black"], occ=occh, part="hair", **hl))
        if "fill" in hair:
            recs.append(F.Fitted(1744, 2336, fills=[fill_poly(hair["fill"], pal["hair"], "hair", 0)]))
            recs.append(hair_fill(hair["fill"], hair["flows"], occ=Occupancy(), part="hair", colour=ink_c,
                                  **hair.get("dash", {})))
    recs += spec.get("body", [])
    out = _merge(*recs)
    out.meta = {"ink": ink_c, "built": True}
    return out


def _clip(g: F.Fitted, poly) -> F.Fitted:
    keep = lambda P: _inside(poly, np.asarray(P, float).reshape(-1, 2).mean(0))[0]  # noqa: E731
    return F.Fitted(g.width, g.height, [x for x in g.fills if keep(np.vstack(x.rings))],
                    [b for b in g.blacks if keep(np.vstack(b.rings))], [s for s in g.strokes if keep(s.pts)],
                    [d for d in g.dots if keep([[d.x, d.y]])], g.palette, g.meta)


def render_template(t: Template, pad=20, scale=1.0, bg="#e9e4da") -> np.ndarray:
    from toon.draw.svg import Canvas
    g = t.fitted
    P = _all_points(g)
    lo, hi = P.min(0) - pad, P.max(0) + pad
    cv = Canvas((lo[0], lo[1], hi[0], hi[1]), scale=scale, pad=0, background=bg)
    F.draw(cv, g)
    return cv.render()
