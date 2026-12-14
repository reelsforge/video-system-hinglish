"""PROTOTYPE: the captain's head built as a 3D form model and drawn as ink that follows the forms.

    uv run python -m toon.films.whale_test.cast_form        (writes the form_* sheets)

Not used by the film. The 2D cast in cast.py is unchanged. Skin is a trial hot pink.
Head coordinates: x to the captain's left (screen right at yaw 0), y down, z out of the face;
the eye line is y = 0.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

from toon.draw import form as F
from toon.draw import kit
from toon.draw.ink import catmull_rom, path_d, blob, sub_curve
from toon.draw.kit import Guard, Pen
from toon.draw.svg import Canvas
from toon.films.whale_test.palette import COBALT, CREAM, DEEP, GOLD, INK, LILAC

PINK = "#e2698a"
PINK_SHADE = "#b8476f"
PINK_LIGHT = "#f59ab3"

W_CONTOUR = 2.4
W_INNER = 1.9
W_WRINKLE = 1.8
W_TICK = 1.35
W_FINE = 0.95


@dataclass
class FExpr:
    name: str
    open: float = 0.62
    closed: bool = False
    disc: bool = False
    lower_lift: float = 0.0
    look: tuple = (0.0, 0.15)
    brow: tuple = (0.0, 0.0)   # lift of the (captain's right, left) brow in units
    mouth: str = "closed"
    drop: float = 0.0
    cheek: float = 0.0
    mus_lift: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    forehead: float = 0.0      # forehead skin pushed up (raised brows)


FEXPRS = {
    "neutral": FExpr("neutral"),
    "blink": FExpr("blink", closed=True),
    "half_lid": FExpr("half_lid", open=0.38),
    "smug": FExpr("smug", open=0.45, lower_lift=0.3, look=(-0.6, 0.3), brow=(-4, 16), mouth="smirk", cheek=0.4,
                  pitch=9.0, roll=-7.0, forehead=0.4),
    "grin": FExpr("grin", open=0.36, lower_lift=0.55, brow=(5, 5), mouth="grin", drop=18, cheek=1.0, mus_lift=12,
                  forehead=0.3),
    "shock": FExpr("shock", disc=True, brow=(24, 24), mouth="shock", drop=70, mus_lift=6, forehead=1.0,
                   pitch=-4.0),
}


def A(*p):
    return np.asarray(p, float)


# ============================================================================ the model

def captain_model(e: FExpr) -> F.FormModel:
    dr = e.drop
    ch = e.cheek
    P = F.Prim
    prims = [
        # skull: a big lumpy cranium
        P((0, -95, -15), (168, 178, 162), "skin", k=0),
        P((85, -190, 10), (60, 50, 60), "skin", k=40),
        P((-95, -165, 25), (55, 50, 55), "skin", k=40),
        P((30, -215, -40), (60, 45, 60), "skin", k=40),
        P((150, -60, 30), (30, 60, 50), "skin", k=30),
        P((162, -125, 0), (40, 52, 50), "skin", k=36),
        P((-160, -95, 10), (40, 56, 50), "skin", k=36),
        # brow ridge and face
        P((0, -28, 122), (112, 24, 34), "skin", k=28),
        P((0, 45, 55), (138, 110, 110), "skin", k=50),
        P((84, 22 - ch * 10, 108), (44, 30, 38), "skin", k=26),
        P((-84, 22 - ch * 10, 108), (44, 30, 38), "skin", k=26),
        # heavy jowls, jaw and chin (dragged down by a jaw drop)
        P((98, 118 + dr * 0.45, 70), (58, 66 + dr * 0.2, 56), "skin", k=34),
        P((-98, 118 + dr * 0.45, 70), (58, 66 + dr * 0.2, 56), "skin", k=34),
        P((0, 150 + dr * 0.8, 86), (80, 54, 60), "skin", k=34),
        P((0, 186 + dr, 96), (46, 36, 42), "skin", k=26),
        # neck
        P((0, 230 + dr * 0.3, -55), (80, 90, 70), "skin", k=40),
        # ears
        P((168, 10, -8), (15, 42, 28), "skin", "ear", k=8),
        P((-168, 10, -8), (15, 42, 28), "skin", "ear", k=8),
        # eye sockets
        P((44, 2, 132), (28, 15, 20), "skin", op="sub", k=10),
        P((-44, 2, 132), (28, 15, 20), "skin", op="sub", k=10),
    ]
    # the long beaky nose: a bridge chain, a hanging bulb, two wings
    root, tip = A(0, -8, 140), A(0, 120, 282)
    for i, u in enumerate(np.linspace(0, 1, 7)):
        c = root + (tip - root) * u + A(0, -10 * math.sin(math.pi * u), 0)  # slight hump
        prims.append(P(tuple(c), (15 + 7 * u, 15 + 7 * u, 15 + 7 * u), "skin", "nose", k=14))
    prims += [P((0, 132, 266), (32, 30, 30), "skin", "nose", k=14),
              P((28, 126, 204), (21, 16, 19), "skin", "nose", k=10),
              P((-28, 126, 204), (21, 16, 19), "skin", "nose", k=10)]
    # beard: a soft mass hanging from the jaw, and the mustache over the lip
    prims += [
        P((0, 205 + dr * 0.9, 108), (132, 100 + dr * 0.25, 66), "beard", k=0),
        P((0, 285 + dr, 90), (92, 86, 56), "beard", k=34),
        P((96, 150 + dr * 0.5, 82), (52, 70, 50), "beard", k=30),
        P((-96, 150 + dr * 0.5, 82), (52, 70, 50), "beard", k=30),
        P((0, 156 - e.mus_lift, 196), (70, 16, 28), "beard", "mustache", k=12),
        P((56, 170 - e.mus_lift, 180), (38, 22, 26), "beard", "mustache", k=12),
        P((-56, 170 - e.mus_lift, 180), (38, 22, 26), "beard", "mustache", k=12),
        P((86, 192 - e.mus_lift * 0.5, 158), (18, 26, 20), "beard", "mustache", k=10),
        P((-86, 192 - e.mus_lift * 0.5, 158), (18, 26, 20), "beard", "mustache", k=10),
    ]
    # hair: a shell behind and around the bald dome, broken into wind-blown clumps
    prims += [P((10, -108, -40), (204, 186, 172), "hair", k=0),
              P((0, -40, 150), (196, 205, 178), "hair", op="sub", k=20)]
    up = 1.0 if e.disc else 0.0
    rng = np.random.default_rng(7)
    for ang in np.linspace(-175, 5, 15):
        a = math.radians(ang + rng.uniform(-5, 5))
        base = A(10, -110, -40) + A(math.cos(a) * 185, math.sin(a) * 165, rng.uniform(-60, 20))
        d = A(math.cos(a), math.sin(a), -0.1) * (1 + up * 0.5) + A(1.1 * (1 - up), 0.1, 0)
        d = d / np.linalg.norm(d)
        L = rng.uniform(60, 110) * (1 + up * 0.25)
        # a pointed clump: three masses getting thinner toward the tip, bending with the wind
        for j, (u, rr) in enumerate(((0.15, 24), (0.5, 16), (0.82, 8))):
            dj = d + A(0, 0.25 * j * (1 - up), 0)
            c = base + dj / np.linalg.norm(dj) * L * u
            prims.append(P(tuple(c), (rr, L * 0.32, rr * 1.1), "hair", k=18, R=F.axis_R(dj)))
    return F.FormModel(prims)


SKIN_LABELS = ["skin", "nose", "ear"]


# ============================================================================ drawing

LIGHT = np.array([-0.72, -0.5, 0.48])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def draw_form_head(name: str, yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0,
                   box=(-340, -400, 380, 560), scale: float = 2.0, background: str | None = None,
                   step: float = 1.6, frame_box=None) -> Canvas:
    e = FEXPRS[name]
    model = captain_model(e)
    cam = F.Cam(yaw=yaw, pitch=pitch + e.pitch, roll=roll + e.roll)
    buf = F.render(model, cam, box, step)
    cv = Canvas(frame_box or box, scale=scale, pad=0, background=background)
    pen = Pen(cv, "captain_form", name)
    nc = buf.ncam
    ndl = (nc @ LIGHT)
    ndv = nc[..., 2]

    skin = buf.is_label(*SKIN_LABELS)
    hair = buf.is_label("hair")
    beard = buf.is_label("beard")
    mus = buf.is_label("mustache")
    regions = {k: F.mask_paths(buf, m) for k, m in
               (("all", buf.mask), ("skin", skin), ("hair", hair), ("beard", beard), ("mustache", mus),
                ("skinonly", buf.is_label("skin")))}

    # ---- flat fills: the whole figure in skin, the materials on top
    pen.reseed("fills")
    cv.fill(F.region_d(regions["all"]), PINK, rule="evenodd")
    cv.fill(F.region_d(regions["hair"]), GOLD, rule="evenodd")
    cv.fill(F.region_d(regions["beard"]), CREAM, rule="evenodd")
    cv.fill(F.region_d(regions["mustache"]), CREAM, rule="evenodd")
    # ---- one hard light: a flat shade shape per material, a pale rim on the lit edge
    for m, col, op in ((skin & (ndl < 0.02), PINK_SHADE, 1.0), (beard & (ndl < 0.0), LILAC, 1.0),
                       (mus & (ndl < -0.1), LILAC, 1.0), (hair & (ndl < 0.0), PINK_SHADE, 0.4)):
        cv.fill(F.region_d(F.mask_paths(buf, m, min_area=120, blur=2.0)), col, op, rule="evenodd")
    rim = skin & (ndl > 0.25) & (ndv < 0.32)
    cv.fill(F.region_d(F.mask_paths(buf, rim, min_area=60, blur=1.5)), PINK_LIGHT, rule="evenodd")

    pen.guard = Guard()
    # ---- silhouette and inner contours (occluding edges, material boundaries, the nose wings)
    pen.reseed("contour")
    for poly in regions["all"]:
        pen.outline(poly, W_CONTOUR, pieces=max(4, int(len(poly) / 60)), gap_p=0.1)
    E = F.depth_edges(buf, 10.0)
    E |= F.label_edges(buf, ["hair"], SKIN_LABELS)
    E |= F.label_edges(buf, SKIN_LABELS, ["beard", "mustache"])
    E |= F.label_edges(buf, ["mustache"], ["beard"])
    E |= F.label_edges(buf, ["ear"], ["skin"])
    nose_low = F.label_edges(buf, ["nose"], ["skin"]) & (buf.pos[..., 1] > 70)
    E |= nose_low
    E &= ~(buf.mask & ~cv_erode(buf.mask, 3))  # not on the silhouette (drawn above)
    for ch in F.edge_chains(buf, E, 8.0):
        pen.line(ch, W_INNER * pen.rng.uniform(0.85, 1.1), taper=(0.25, 0.3))

    clip_skin = F.region_d(regions["skin"])
    # ---- eyes, bags, crow's feet, brows
    eyes = {}
    with cv.clipped(clip_skin, rule="evenodd"):
        for s, side in ((1, 1), (-1, -1)):
            pen.reseed("eye", s)
            fr = F.local_frame(model, (s * 44, 2, 160), ["skin"])
            tr, facing, vis = F.decal(buf, fr)
            eyes[s] = fr
            if facing < 0.12:
                continue
            with cv.group(tr):
                if e.disc:
                    kit.eye(pen, (0, -3), 46, 44, disc=True, look=(0, 0), side=side, w=W_INNER, white=LILAC,
                            pupil_r=1.7, lid=PINK, lid_shade=PINK_SHADE)
                else:
                    kit.eye(pen, (0, 0), 46, 20, open_=e.open, look=(e.look[0] * side, e.look[1]), closed=e.closed,
                            side=side, w=W_INNER, white=LILAC, lid=PINK, lid_shade=PINK_SHADE,
                            lower_lift=e.lower_lift, tilt=-4 * side, iris_r=20 * 0.55, highlight=CREAM)
        _brows(pen, model, buf, e)
    _wrinkles(pen, model, buf, e, eyes)
    _nose_marks(pen, model, buf, e)
    pen.guard = None
    _hair_strands(pen, model, buf, e, regions)
    _beard_strands(pen, model, buf, e, regions)
    _mouth(pen, model, buf, e, regions)
    _ear_marks(pen, model, buf)
    return cv


def cv_erode(mask, r):
    import cv2
    return cv2.erode(mask.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool)


def _draw_runs(pen, runs, w, guard=True, **kw):
    kw.setdefault("taper", (0.3, 0.35))
    for r in runs:
        pen.line(r, w * pen.rng.uniform(0.85, 1.1), guard=guard, smooth=True, **kw)


def _brows(pen, model, buf, e):
    for s, side, lift in ((1, 1, e.brow[1]), (-1, -1, e.brow[0])):
        pen.reseed("brow", s)
        fr = F.local_frame(model, (s * 46, -30 - lift, 170), ["skin"])
        tr, facing, vis = F.decal(buf, fr)
        if facing < 0.12:
            continue
        P = A((-30, 6), (-12, -4), (12, -6), (32, 2)) * [side, 1]
        with pen.cv.group(tr):
            for off in (-3.0, 1.0, 5.0):
                kit.dash_row(pen, P + [0, off], 16, (7.0, 13.0), -30 * side, 2.4, jitter=1.2, spread=10, along=0.3,
                             color=GOLD, opacity=1.0)
            for off in (-2.0, 3.0):
                kit.dash_row(pen, P + [0, off], 14, (5.0, 11.0), -30 * side, W_TICK, jitter=1.2, spread=12, along=0.3)


def _wrinkles(pen, model, buf, e, eyes):
    """Every wrinkle is a curve in head coordinates: snapped to the skin, projected, hidden parts removed,
    and drawn through the Guard so none crosses another."""
    G = ["skin"]
    rng = pen.rng
    pen.reseed("forehead")
    # forehead furrows that follow the skull right round into the temples
    for i in range(11):
        y = -56 - i * 13 - e.forehead * (8 + 2 * i)
        xs = np.linspace(-165, 165, 23)
        pts = np.stack([xs, y + rng.normal(0, 1.8, len(xs)) - 6 * np.cos(xs / 120), np.full(len(xs), 240.0)], 1)
        P = model.snap(pts, G)
        cuts = np.sort(rng.uniform(0.05, 0.95, 4))
        b = np.r_[0, cuts, 1]
        for a0, a1 in zip(b[:-1], b[1:]):
            if rng.uniform() < 0.18 or a1 - a0 < 0.05:
                continue
            seg = P[int(a0 * (len(P) - 1)): int(a1 * (len(P) - 1)) + 1]
            if len(seg) < 2:
                continue
            _draw_runs(pen, F.surface_curves(model, buf, seg, G, SKIN_LABELS), W_WRINKLE * 0.9)
    # frown lines and the brow ridge ledge
    for x in (-10, 0, 10):
        _draw_runs(pen, F.surface_curves(model, buf, A((x, -60 - e.forehead * 12, 200), (x * 1.3, -34, 200)), G,
                                         SKIN_LABELS), W_WRINKLE)
    for s, lift in ((1, e.brow[1]), (-1, e.brow[0])):
        pts = np.stack([s * np.linspace(15, 95, 9), -46 - lift - 6 * np.sin(np.linspace(0, 3.1, 9)),
                        np.full(9, 200.0)], 1)
        _draw_runs(pen, F.surface_curves(model, buf, pts, G, SKIN_LABELS), W_INNER * 0.9)
        if e.disc:
            for k in (1, 2):
                pts2 = pts + A(0, -10 * k, 0)
                _draw_runs(pen, F.surface_curves(model, buf, pts2, G, SKIN_LABELS), W_WRINKLE * 0.8)
    # around each eye: stacked bags, socket arcs that link into cells, crow's feet
    for s, fr in eyes.items():
        pen.reseed("eyewr", s)
        rings = []
        for k in range(1, 4):
            rx, ry = 26 + 6 * k, 11 + 5.5 * k - e.cheek * 2
            a0 = rng.uniform(30, 60)
            a1 = rng.uniform(110, 150)
            t = np.radians(np.linspace(a0, a1, 14))
            pts2 = np.stack([rx * np.cos(t) + 3 * s, ry * np.sin(t) + 3], 1)
            rings.append(pts2)
            _draw_runs(pen, F.surface_curves(model, buf, F.to_surface(model, fr, pts2, G), G, SKIN_LABELS),
                       W_WRINKLE * (1.0 - 0.06 * k))
        for k in range(len(rings) - 1):  # links between neighbouring rings
            for _ in range(2):
                i = int(rng.integers(3, 11))
                seg = np.stack([rings[k][i], rings[k + 1][min(13, i + int(rng.integers(-1, 2)))]])
                _draw_runs(pen, F.surface_curves(model, buf, F.to_surface(model, fr, seg, G), G, SKIN_LABELS,
                                                 min_len=3), W_WRINKLE * 0.75)
        for k in range(2):  # hood arcs above
            rx, ry = 30 + 7 * k, 16 + 6 * k
            t = np.radians(np.linspace(-150, -30, 12))
            pts2 = np.stack([rx * np.cos(t), ry * np.sin(t) - 2], 1)
            _draw_runs(pen, F.surface_curves(model, buf, F.to_surface(model, fr, pts2, G), G, SKIN_LABELS),
                       W_WRINKLE * 0.85)
        for ang in np.linspace(-35, 35, 5 + int(e.cheek * 2)):
            a = math.radians(ang + rng.uniform(-6, 6))
            d = np.array([math.cos(a) * s, math.sin(a)])
            p0 = np.array([30 * s, 0]) + d * 4
            pts2 = np.stack([p0, p0 + d * rng.uniform(10, 18)])
            _draw_runs(pen, F.surface_curves(model, buf, F.to_surface(model, fr, pts2, G), G, SKIN_LABELS,
                                             min_len=3), W_WRINKLE * 0.85)
    # nose-to-jowl folds, cheek balls, temples, neck
    for s in (1, -1):
        pen.reseed("folds", s)
        fold = A((s * 40, 116 - e.cheek * 6, 200), (s * 62, 136 - e.cheek * 8, 180), (s * 80, 160, 150),
                 (s * 92, 190 + e.drop * 0.4, 130))
        _draw_runs(pen, F.surface_curves(model, buf, fold, G, SKIN_LABELS), W_INNER)
        fr = F.local_frame(model, (s * 92, 62 - e.cheek * 12, 150), G)
        for k in range(5):
            rx, ry = 20 + 8 * k, 15 + 7 * k
            t = np.radians(np.linspace(190, 340, 14))
            pts2 = np.stack([rx * np.cos(t), ry * np.sin(t) + 30], 1)
            _draw_runs(pen, F.surface_curves(model, buf, F.to_surface(model, fr, pts2, G), G, SKIN_LABELS),
                       W_WRINKLE * 0.85)
        fr = F.local_frame(model, (s * 160, -50, 60), G)
        for k in range(3):
            t = np.radians(np.linspace(60, 120, 8) + (0 if s > 0 else 180))
            pts2 = np.stack([(20 + 9 * k) * np.cos(t) * s, (40 + 9 * k) * np.sin(t) - 40], 1)
            _draw_runs(pen, F.surface_curves(model, buf, F.to_surface(model, fr, pts2, G), G, SKIN_LABELS),
                       W_WRINKLE * 0.8)
    pen.reseed("cheekfield")
    for s in (1, -1):
        for k in range(7):
            y0 = 30 + k * 13 + rng.uniform(-3, 3) - e.cheek * 8
            x0 = s * (52 + rng.uniform(0, 20))
            pts = A((x0, y0, 220), (x0 + s * 30, y0 - 4 + k, 220), (x0 + s * 58, y0 + 2 + 2 * k, 220))
            _draw_runs(pen, F.surface_curves(model, buf, pts, G, SKIN_LABELS), W_WRINKLE * 0.8)
    for y in (232, 248, 266):
        pts = np.stack([np.linspace(-80, 80, 15), np.full(15, y + e.drop * 0.3), np.full(15, 200.0)], 1)
        _draw_runs(pen, F.surface_curves(model, buf, pts, G, SKIN_LABELS), W_WRINKLE * 0.9)
    # pores and sun spots
    pen.reseed("pores")
    P3, P2 = F.sample_surface(model, buf, 110, rng, G, ["skin", "nose"])
    for p in P2:
        r = rng.uniform(0.5, 1.0)
        kit.dots(pen, np.array([p + [-r, -r], p + [r, -r], p + [r, r], p + [-r, r]]), 1, r=(r, r * 1.2), min_dist=0)


def _nose_marks(pen, model, buf, e):
    G = ["skin"]
    pen.reseed("nose")
    for s in (1, -1):
        fr = F.local_frame(model, (s * 16, 142, 250), G)
        tr, facing, vis = F.decal(buf, fr)
        if facing > 0.1:
            with pen.cv.group(tr):
                pen.flat(blob(A((-7, -2), (0, -4), (7, -1), (2, 3), (-5, 3)), pen.rng, 0.2, 0.5, 6), INK)
    for y in (-6, 4, 14):  # root wrinkles
        _draw_runs(pen, F.surface_curves(model, buf, A((-14, y, 200), (0, y - 2, 200), (14, y, 200)), G, ["nose"],
                                         min_len=3), W_FINE * 1.3)
    for (y, x) in ((40, 6), (66, -8), (84, 10)):  # peeling flakes on the bridge
        fr = F.local_frame(model, (x, y, 220), G)
        tr, facing, vis = F.decal(buf, fr)
        if facing > 0.25 and vis:
            with pen.cv.group(tr):
                Fl = blob(A((-5, -1), (0, -3), (5, -1), (3, 2), (-3, 2)), pen.rng, 0.2, 0.3, 5)
                pen.flat(Fl, PINK_LIGHT)
                pen.line(Fl[:len(Fl) // 2 + 2], W_FINE * 1.1, taper=(0.3, 0.3))


def _ear_marks(pen, model, buf):
    for s in (1, -1):
        fr = F.local_frame(model, (s * 190, 10, -8), ["skin"])
        pts2 = A((-6, -28), (4, -20), (6, 0), (2, 22), (-6, 28))
        _draw_runs(pen, F.surface_curves(model, buf, F.to_surface(model, fr, pts2 * [1, 1], ["skin"], snap=False),
                                         None, ["ear"], snap=False, tol=8), W_INNER, guard=False)


def _hair_strands(pen, model, buf, e, regions):
    pen.reseed("hair")
    rng = pen.rng
    up = 1.0 if e.disc else 0.0
    wind_cam = np.array([1.0, 0.1, 0.0])
    wind = wind_cam @ buf.cam.R  # camera -> model
    crown = A(10, -150, -40)

    def flow(p):
        out = (p - crown)
        out = out / np.linalg.norm(out)
        return out * (0.6 + up) + wind * (1 - up) * 0.9
    seeds, _ = F.sample_surface(model, buf, 130, rng, ["hair"], ["hair"])
    with pen.cv.clipped(F.region_d(regions["hair"]), rule="evenodd"):
        for r in F.grow_strands(model, buf, seeds, flow, lambda: rng.uniform(40, 90), 6, ["hair"], ["hair"],
                                lift=0.5, rng=rng):
            pen.line(r, W_TICK * rng.uniform(0.8, 1.1), taper=(0.2, 0.6))
    # flyaways off the hair silhouette, blown by the wind
    for poly in regions["hair"]:
        for i in rng.choice(len(poly), size=min(10, len(poly)), replace=False):
            p = poly[i]
            pts = kit._trace(p, lambda q: -15 + rng.uniform(-20, 20), rng.uniform(25, 55), 6, 10, rng.uniform(0, 6),
                             both=False)
            pen.line(pts, W_FINE * 1.1, taper=(0.15, 0.7))


def _beard_strands(pen, model, buf, e, regions):
    pen.reseed("beard")
    rng = pen.rng
    down = np.array([0.15, 1.0, 0.25])

    def flow(p):
        return down + np.array([p[0] * 0.002, 0, 0])
    for lab, n, L in (("beard", 170, (35, 80)), ("mustache", 45, (14, 30))):
        seeds, _ = F.sample_surface(model, buf, n, rng, ["beard"], [lab])
        fl = flow if lab == "beard" else (lambda p: np.array([np.sign(p[0]) * 0.8, 1.0, 0.2]))
        with pen.cv.clipped(F.region_d(regions[lab]), rule="evenodd"):
            for r in F.grow_strands(model, buf, seeds, fl, lambda: rng.uniform(*L), 6, ["beard"], [lab], lift=0.5,
                                    rng=rng, wave=0.3):
                pen.line(r, W_TICK * rng.uniform(0.8, 1.1), taper=(0.2, 0.6))
    # a fine wispy fringe along the lower edges of beard and mustache
    for lab, n in (("beard", 150), ("mustache", 40)):
        for poly in regions[lab]:
            low = poly[poly[:, 1] > np.percentile(poly[:, 1], 35 if lab == "beard" else 50)]
            if len(low) == 0:
                continue
            for i in rng.choice(len(low), size=min(n, len(low)), replace=False):
                p = low[i] + [0, -2]
                pts = kit._trace(p, lambda q: 90 + rng.uniform(-30, 30) + (q[0] - p[0]) * 0, rng.uniform(8, 28), 6,
                                 10, rng.uniform(0, 6), both=False)
                pen.line(pts, W_FINE * rng.uniform(0.85, 1.1), taper=(0.15, 0.7),
                         color=GOLD if rng.uniform() < 0.15 else None, opacity=1.0 if rng.uniform() < 0.15 else None)


def _mouth(pen, model, buf, e, regions):
    pen.reseed("mouth")
    fr = F.local_frame(model, (0, 210 - e.mus_lift * 0.6 + e.drop * 0.3, 220), ["beard"])
    tr, facing, vis = F.decal(buf, fr)
    if facing < 0.1:
        return
    cv = pen.cv
    with cv.clipped(F.region_d(regions["beard"]), rule="evenodd"), cv.group(tr):
        if e.mouth in ("closed", "smirk"):
            sm = 1.0 if e.mouth == "smirk" else 0.0
            lip = A((-46, -2), (-20, 0), (10, -2 - sm * 5), (40, -6 - sm * 12), (20, 8), (-12, 12), (-40, 8))
            C = pen.shape(lip, PINK_SHADE, W_INNER * 0.9, jitter=0.3, pieces=2, gap_p=0.3)
            pen.line(A((-50, -2), (-16, 1), (14, -2 - sm * 5), (46, -8 - sm * 14)), W_INNER, taper=(0.3, 0.3))
            return
        if e.mouth == "grin":
            w, h = 150, 60
            top = A((-w / 2, -4), (-w / 4, -12), (0, -14), (w / 4, -12), (w / 2, -6))
            bot = A((-w / 2, -4), (-w / 4, h * 0.75), (0, h), (w / 4, h * 0.75), (w / 2, -6))
            nup, nlo = 11, 10
        else:
            w, h = 86, 110
            top = A((-w / 2, 0), (-w / 4, -14), (0, -16), (w / 4, -14), (w / 2, 0))
            bot = A((-w / 2, 0), (-w / 3, h * 0.7), (0, h), (w / 3, h * 0.7), (w / 2, 0))
            nup, nlo = 8, 7
        T = catmull_rom(top, False, 1.0)
        B = catmull_rom(bot, False, 1.0)
        rim = np.vstack([T + [0, -4], (B * [1.06, 1.0] + [0, 8])[::-1]])
        pen.flat(blob(rim, pen.rng, 0.3, 1.0, 15), PINK_SHADE)
        Cm = blob(np.vstack([T, B[::-1]]), pen.rng, 0.3, 1.0, 15)
        pen.flat(Cm, DEEP)
        with cv.clipped(path_d(Cm)):
            tg = A((-w * 0.32, h * 0.95), (-w * 0.2, h * 0.55), (0, h * 0.5), (w * 0.2, h * 0.55), (w * 0.32, h * 0.95))
            pen.flat(blob(tg, pen.rng, 0.3, 1.0, 10), PINK)
            pen.line(A((0, h * 0.6), (1, h * 0.8)), W_TICK, taper=(0.4, 0.5))
            ut = T[3:-3] + [0, -4]
            ub = T[3:-3] + np.stack([np.zeros(len(T) - 6), 18 * (0.6 + 0.4 * np.sin(np.linspace(0, math.pi, len(T) - 6)))], 1)
            kit.teeth_row(pen, ut, ub, nup, CREAM, W_TICK, gap_at=(nup // 2 + 1,), gold_at=(nup // 2 - 1,), gold=GOLD,
                          gum=PINK_SHADE, gum_depth=0.25, shade=LILAC)
            k = len(B) // 6
            lt = B[k:-k] + [0, 4]
            lb = B[k:-k] - np.stack([np.zeros(len(B) - 2 * k), 14 * (0.6 + 0.4 * np.sin(np.linspace(0, math.pi, len(B) - 2 * k)))], 1)
            kit.teeth_row(pen, lt, lb, nlo, CREAM, W_TICK, gap_at=(2,), shade=LILAC)
        pen.outline(Cm, W_INNER * 1.1, pieces=3, gap_p=0.0)


# ============================================================================ sheets

OUT = Path(__file__).resolve().parents[4] / "films" / "whale-test" / "out" / "sheets"


def _hex(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def head_image(name, yaw, scale=1.0, pitch=0.0):
    cv = draw_form_head(name, yaw=yaw, pitch=pitch, scale=scale, background=COBALT)
    return Image.fromarray(cv.render()).convert("RGB")


def closeup(name, yaw, centre=(0.0, 20.0), width=430.0):
    h = width * 1920 / 1080
    fb = (centre[0] - width / 2, centre[1] - h / 2, centre[0] + width / 2, centre[1] + h / 2)
    cv = draw_form_head(name, yaw=yaw, box=(-340, -420, 380, 600), scale=1080 / width, background=COBALT,
                        frame_box=fb)
    return Image.fromarray(cv.render()).convert("RGB").resize((1080, 1920), Image.LANCZOS)


def _row(ims, pad=30, bg=COBALT):
    W = sum(i.width for i in ims) + pad * (len(ims) + 1)
    H = max(i.height for i in ims) + 2 * pad
    o = Image.new("RGB", (W, H), _hex(bg))
    x = pad
    for i in ims:
        o.paste(i, (x, pad))
        x += i.width + pad
    return o


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    turn = _row([head_image("neutral", y, 1.0) for y in (-60, -30, 0, 30, 60)])
    turn.save(OUT / "form_head_turn.png")
    names = ["neutral", "blink", "half_lid", "smug", "grin", "shock"]
    r1 = _row([head_image(n, -30, 0.8) for n in names])
    r2 = _row([head_image(n, 0, 0.8) for n in names])
    o = Image.new("RGB", (max(r1.width, r2.width), r1.height + r2.height), _hex(COBALT))
    o.paste(r1, (0, 0))
    o.paste(r2, (0, r1.height))
    o.save(OUT / "form_heads.png")
    closeup("smug", 0).save(OUT / "form_closeup_front.png")
    c34 = closeup("smug", -30, centre=(-10.0, 20.0))
    c34.save(OUT / "form_closeup_34.png")
    twod = Image.open(OUT / "captain_closeup_smug.png").convert("RGB")
    _row([c34, twod], pad=20, bg="#ffffff").save(OUT / "form_vs_2d.png")
    print(f"form sheets in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
