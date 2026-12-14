"""Props for the whale test, drawn with the ink kit: gulls, spray, foam, sun, clouds, the deck surge,
drips, the hanging lantern and fish, the captain's cast shadow.

Every prop is its own Sprite (or a few animation states of one), drawn once and cached. The posing
helpers (gull_flock, spray, drips_fall, ...) are deterministic: the same t gives the same Placed list.

    from toon.films.whale_test import props
    props.sprites()["gull_up"]                         # raw sprites
    props.gull_flock(t, centre=(1800, -7600), z=420)   # Placed list
    props.spray(t, t0=0.4, origin=(-900, 1100), z=-40)

Shared drawing helpers (Lod, ell, W_* weights) live here and are reused by sets.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from toon.core import Placed, Sprite
from toon.draw import kit
from toon.draw.ink import blob, catmull_rom, lerp, offset_closed, path_d, rotate, seeded
from toon.draw.kit import Pen
from toon.draw.svg import Canvas
from toon.films.whale_test.palette import (COBALT, CREAM, DEEP, GOLD, INK, LILAC, SKIN_LIGHT, SKIN_SHADE,
                                           SKY, VIOLET)

# base line weights in design units (close LOD); a Lod multiplies them
W_C = 3.4   # contour
W_F = 2.4   # feature lines, seams
W_T = 1.6   # ticks, grain
W_X = 0.9   # finest marks (dark red, see-through)


@dataclass(frozen=True)
class Lod:
    """Level of detail. k multiplies every line weight and mark size, dens multiplies mark counts,
    ppu is the raster scale (sprite pixels per design unit)."""
    name: str
    k: float
    dens: float
    ppu: float


CLOSE = Lod("close", 1.0, 1.0, 1.0)
FAR = Lod("far", 5.5, 0.22, 0.3)


def A(*pts) -> np.ndarray:
    return np.asarray(pts, float)


def ell(c, rx, ry, n=28, rot=0.0, a0=0.0, a1=360.0, closed=True) -> np.ndarray:
    t = np.radians(np.linspace(a0, a1, n, endpoint=not closed))
    P = np.stack([c[0] + rx * np.cos(t), c[1] + ry * np.sin(t)], 1)
    return rotate(P, rot, c) if rot else P


def rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def smooth(a: float, b: float, x: float) -> float:
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


def hsh(*k) -> float:
    """Deterministic uniform [0, 1) from names."""
    return float(seeded(*k).uniform())


# ====================================================================== gulls

GULL_STATES = ("up", "mid", "down", "glide")
GULL_PIVOT = (0.0, 0.0)  # body centre


def _wing(pen: Pen, shoulder, arm_ang, hand_ang, arm=70.0, hand=95.0, chord=34.0, near=True):
    """A gull wing from the shoulder: arm to the wrist, hand to the tip, black tip, lilac underside."""
    s = np.asarray(shoulder, float)
    a = math.radians(arm_ang)
    wr = s + arm * np.array([math.cos(a), math.sin(a)])
    h = math.radians(hand_ang)
    tip = wr + hand * np.array([math.cos(h), math.sin(h)])
    # leading edge s -> wr -> tip, trailing edge back with feathers
    d1 = np.array([-math.sin(a), math.cos(a)])
    d2 = np.array([-math.sin(h), math.cos(h)])
    side = 1.0
    lead = [s + d1 * -4, lerp(s, wr, 0.5) + d1 * -7, wr + d1 * -5, lerp(wr, tip, 0.5) + d2 * -3, tip]
    trail = [tip, lerp(wr, tip, 0.62) + d2 * chord * 0.55 * side, wr + d1 * chord * side,
             lerp(s, wr, 0.45) + d1 * chord * 1.05 * side, s + d1 * chord * 0.9]
    poly = np.vstack([lead, trail])
    C = blob(poly, pen.rng, 0.6, 1.0, 14)
    pen.flat(C, CREAM if near else LILAC)
    # black primaries at the tip
    tipzone = np.vstack([lerp(wr, tip, 0.55) + d2 * -20, tip + d2 * -10 + (tip - wr) * 0.2,
                         tip + d2 * 30, lerp(wr, tip, 0.5) + d2 * 40])
    pen.split(C, tipzone, INK)
    if near:
        pen.split(C, np.vstack([s + d1 * chord * 0.55, wr + d1 * chord * 0.6, wr + d1 * chord * 2, s + d1 * chord * 2]),
                  LILAC)
    pen.outline(C, W_F, pieces=2, gap_p=0.1)
    # feather ticks on the trailing edge
    for u in np.linspace(0.15, 0.8, 5):
        p = lerp(trail[1], trail[3], u)
        pen.line([p, p + (np.asarray(trail[1]) - np.asarray(trail[3])) * 0.04 + d1 * -9], W_X * 1.4, taper=(0.3, 0.6))
    return C


def draw_gull(state: str) -> Canvas:
    """A gull in three-quarter flight, heading screen-left, wingspan about 300 units."""
    cv = Canvas((-170, -170, 170, 150), scale=2.0, pad=6)
    pen = Pen(cv, "gull", state)
    arms = {"up": (-125, -100), "mid": (-178, -170), "down": (150, 120), "glide": (-160, 175)}
    far_arms = {"up": (-60, -80), "mid": (-12, 0), "down": (40, 70), "glide": (-25, 10)}
    a1, h1 = arms[state]
    a2, h2 = far_arms[state]
    pen.reseed("farwing")
    _wing(pen, (8, -6), a2, h2, 60, 82, 26, near=False)
    pen.reseed("body")
    body = A((-62, -4), (-40, -16), (0, -14), (40, -8), (78, -4), (96, 4), (70, 10), (20, 16), (-30, 14), (-58, 8))
    C = pen.shape(body, CREAM, W_C, jitter=0.5, pieces=2)
    pen.split(C, A((-80, 4), (110, 2), (110, 30), (-80, 30)), LILAC)
    # tail (fan) and head with gold beak
    pen.shape(A((70, -6), (104, -14), (110, 4), (98, 12), (72, 8)), LILAC, W_F, jitter=0.3, pieces=1)
    head = pen.shape(ell((-62, -10), 18, 15, 16), CREAM, W_F, jitter=0.3, pieces=2)
    pen.split(head, A((-90, -2), (-40, -6), (-40, 20), (-90, 20)), LILAC)
    pen.shape(A((-78, -10), (-104, -6), (-110, -2), (-96, -2), (-78, -2)), GOLD, W_T, jitter=0.2, pieces=1)
    kit.dots(pen, A((-70, -15), (-66, -15), (-66, -11), (-70, -11)), 1, r=(1.8, 2.2), color=INK, min_dist=0, opacity=1)
    pen.reseed("nearwing")
    if state == "down":
        _wing(pen, (-6, 2), a1, h1, 70, 95, 34)
    else:
        _wing(pen, (-6, -4), a1, h1, 70, 95, 34)
    pen.line(A((-20, 12), (10, 18), (40, 14)), W_X * 1.3, taper=(0.4, 0.4))
    return cv


# ====================================================================== spray, foam, drips

def draw_drop(i: int) -> Canvas:
    """A water drop (teardrop) with a pale glint; i picks the size/shape variant. Pivot = centre."""
    r = (7.0, 11.0, 16.0)[i % 3]
    cv = Canvas((-r * 2, -r * 3.2, r * 2, r * 2), scale=3.0, pad=4)
    pen = Pen(cv, "drop", i)
    pts = A((0, -r * 2.6), (r * 0.55, -r * 0.9), (r, 0), (r * 0.7, r * 0.75), (0, r), (-r * 0.7, r * 0.75),
            (-r, 0), (-r * 0.55, -r * 0.9))
    C = pen.shape(pts, SKY, W_T * (0.9 + 0.15 * i), jitter=0.15, pieces=1, gap_p=0)
    pen.split(C, A((-r * 2, 0), (r * 2, -r * 0.4), (r * 2, r * 2), (-r * 2, r * 2)), COBALT, opacity=0.55)
    pen.flat(ell((r * 0.3, -r * 0.35), r * 0.22, r * 0.32, 10), CREAM)
    return cv


def draw_fleck(i: int) -> Canvas:
    """A spray fleck: a short streak of foam with two satellite dots. Pivot = centre."""
    cv = Canvas((-40, -20, 40, 20), scale=3.0, pad=4)
    pen = Pen(cv, "fleck", i)
    L = 20 + 8 * i
    C = pen.shape(A((-L, 0), (-L * 0.2, -5), (L * 0.6, -3), (L, 0), (L * 0.3, 5), (-L * 0.5, 3)), CREAM, W_T,
                  jitter=0.4, pieces=1)
    pen.split(C, A((-L, 1), (L, 1), (L, 10), (-L, 10)), SKY)
    kit.dots(pen, A((L * 0.6, -14), (L * 1.1, -14), (L * 1.1, -6), (L * 0.6, -6)), 1, r=(2, 3), color=CREAM,
             min_dist=0, opacity=1)
    kit.dots(pen, A((-L * 1.2, 6), (-L * 0.8, 6), (-L * 0.8, 12), (-L * 1.2, 12)), 1, r=(1.5, 2.5), color=CREAM,
             min_dist=0, opacity=1)
    return cv


FOAM_STATES = 3


def draw_foam(state: int, lod: Lod = CLOSE) -> Canvas:
    """A foam burst: 0 = a low crown just breaking, 1 = full splash, 2 = collapsing lace.
    About 360 units wide. Pivot = (0, 0), the water surface at the burst's foot."""
    k = lod.k
    cv = Canvas((-260, -360, 260, 80), scale=max(0.5, lod.ppu * 2), pad=10)
    pen = Pen(cv, "foam", state, lod.name, k=k)
    rng = pen.rng
    hgt = (150, 300, 110)[state]
    wid = (150, 200, 230)[state]
    # main crown: lobed cream mass
    base = A((-wid, 30), (-wid * 0.8, -hgt * 0.35), (-wid * 0.4, -hgt * 0.8), (0, -hgt), (wid * 0.45, -hgt * 0.75),
             (wid * 0.85, -hgt * 0.3), (wid, 30))
    C0 = blob(base, rng, 3, 2.0, 60)
    # crown edge made of round puffs (foam, not spikes)
    tops = C0[C0[:, 1] < (-hgt * 0.15)]
    pen.flat(C0, CREAM)
    puffs = []
    for p in tops[:: max(1, len(tops) // 9)]:
        rr = rng.uniform(16, 34) * (0.8 + 0.4 * (state == 1))
        P_ = blob(ell(p, rr, rr * 0.85, 14), rng, 0.8, 1, 20)
        pen.flat(P_, CREAM)
        puffs.append(P_)
    C = C0
    if state == 2:  # collapsing: holes of cobalt through the lace
        for p in kit.scatter(offset_closed(C, 25), 7, rng, 30):
            pen.flat(blob(ell(p, rng.uniform(9, 20), rng.uniform(6, 12), 10), rng, 1.0, 1.0, 20), COBALT)
    pen.outline(C, W_F, pieces=5, gap_p=0.35)
    for P_ in puffs:
        pen.line(P_[len(P_) // 2:][::2], W_T, taper=(0.3, 0.3))
    kit.ticks(pen, offset_closed(C, 14), int(28 * max(lod.dens, 0.3)), (5 * k ** 0.5, 10 * k ** 0.5),
              lambda p: -70 + 0.3 * p[0], W_T * 0.8, spread=25)
    # droplets thrown up
    for i in range((5, 11, 4)[state]):
        a = math.radians(-90 + rng.uniform(-70, 70))
        rr = hgt * rng.uniform(0.9, 1.25)
        p = np.array([math.cos(a) * rr * 0.9, -abs(math.sin(a)) * rr - 10])
        s = rng.uniform(5, 12)
        D = blob(ell(p, s, s * 1.2, 10), rng, 0.6, 0.8, 10)
        pen.flat(D, CREAM)
        pen.outline(D, W_T * 0.9, pieces=1, gap_p=0.0)
    # foam skirt on the water
    sk = blob(A((-wid * 1.15, 20), (0, 4), (wid * 1.15, 20), (wid * 0.9, 46), (0, 52), (-wid * 0.9, 46)), rng, 2, 1.5)
    pen.flat(sk, CREAM)
    pen.split(sk, A((-400, 34), (400, 30), (400, 90), (-400, 90)), SKY)
    pen.broken(sk[: len(sk) // 2], W_T, pieces=3, gap=0.1)
    return cv


# ====================================================================== sun and clouds

def draw_sun(lod: Lod = FAR) -> Canvas:
    """The sun with a soft stepped halo (flat rings of falling opacity, no gradient). Radius 420
    units, halo out to 1500. Pivot = centre. Meant to sit far back (z ~ 25000)."""
    k = lod.k
    R = 420.0
    cv = Canvas((-1550, -1550, 1550, 1550), scale=lod.ppu, pad=10)
    pen = Pen(cv, "sun", lod.name, k=k)
    for i, (rr, op) in enumerate(((1500, 0.10), (1180, 0.13), (900, 0.17), (680, 0.22), (540, 0.3))):
        pen.reseed("halo", i)
        pen.flat(blob(ell((0, 0), rr, rr, 60), pen.rng, rr * 0.02, 20, 400), CREAM, op)
    pen.reseed("disc")
    C = blob(ell((0, 0), R, R, 60), pen.rng, 6, 8, 300)
    pen.flat(C, "#fff3d6")
    pen.split(C, ell((-120, 130), R * 0.95, R * 0.9, 40), CREAM)
    pen.split(C, ell((-210, 230), R * 0.8, R * 0.75, 40), GOLD, opacity=0.55)
    pen.outline(C, W_T, pieces=5, gap_p=0.4)
    return cv


CLOUD_SPECS = {  # name: (width, height, lobes, seed)
    "cloud_a": (3600, 1300, 7, 1),
    "cloud_b": (2600, 1000, 5, 2),
    "cloud_c": (4400, 900, 9, 3),
}


def draw_cloud(name: str, lod: Lod = FAR) -> Canvas:
    """A trade-wind cumulus: lobed cream top, flat lilac underside split off by a hard edge, broken
    ink outline, a few ticks. Pivot = centre of the flat base."""
    w, h, lobes, sd = CLOUD_SPECS[name]
    k = lod.k
    cv = Canvas((-w * 0.62, -h * 1.25, w * 0.62, h * 0.25), scale=lod.ppu, pad=20)
    pen = Pen(cv, "cloud", name, lod.name, k=k)
    rng = pen.rng
    # silhouette: scalloped top made of overlapping round puffs (cusps between them), flat-ish base
    xs = np.linspace(-w * 0.42, w * 0.42, lobes)
    circ = []
    for i, x in enumerate(xs):
        env = math.sin(math.pi * (i + 0.5) / lobes)
        r = (w / lobes) * rng.uniform(0.75, 1.05) * (0.8 + 0.6 * env)
        top = h * (0.35 + 0.65 * env) * rng.uniform(0.85, 1.1)
        circ.append((x + rng.uniform(-0.15, 0.15) * w / lobes, -top + r, r))
    X = np.linspace(-w * 0.5, w * 0.5, 160)
    Y = np.full_like(X, 0.0)
    for cx, cy, r in circ:
        d = np.clip(r * r - (X - cx) ** 2, 0, None)
        yy = np.where(d > 0, cy - np.sqrt(d), 1e9)
        Y = np.minimum(Y, yy)
    Y = np.minimum(Y, -h * 0.08 * np.cos(np.linspace(-1.4, 1.4, len(X))))
    pts = np.vstack([np.stack([X, Y], 1), A((w * 0.48, h * 0.04), (0, h * 0.09), (-w * 0.48, h * 0.04))])
    C = blob(pts, rng, h * 0.012, 6, w * 0.1)
    xs = np.array([c[0] for c in circ])
    pen.flat(C, CREAM)
    # underside in shade: a run of overlapping flat ellipses along the base, so the shade's top edge is a
    # row of soft scallops that follows the puffs (no straight band); the sun side (right) is shaded less
    nb = max(3, lobes - 1)
    xs_ = np.sort(rng.uniform(-w * 0.5, w * 0.5, nb))
    for j, x in enumerate(xs_):
        right = (x / w + 0.5)
        ry = h * rng.uniform(0.18, 0.5) * (1.2 - 0.55 * right)
        rx = w / nb * rng.uniform(0.6, 1.5)
        pen.split(C, ell((x, h * rng.uniform(-0.02, 0.08)), rx, ry, 22, rot=rng.uniform(-6, 6)), LILAC)
    # inner shade cupped under the bigger puffs (left, away from the sun)
    for cx, cy, r in circ:
        if cx < w * 0.15 and r > w / lobes * 0.8 and rng.uniform() < 0.7:
            pen.split(C, ell((cx + r * 0.25, cy + r * 0.95), r * 0.75, r * 0.32, 14, rot=-8), LILAC)
    # reflected sky light along the very bottom: a thin scalloped band
    for j, x in enumerate(np.linspace(-w * 0.5, w * 0.5, nb + 2)):
        pen.split(C, ell((x, h * 0.1), w / nb * 0.7, h * rng.uniform(0.07, 0.11), 14), SKY, opacity=0.9)
    pen.outline(C, W_F, pieces=7, gap_p=0.35)
    # inner lobe lines: short arcs
    for cx, cy, r in circ[1:-1]:  # inner puff edges: a few short, uneven arcs inside the mass
        if rng.uniform() < 0.4:
            a0 = rng.uniform(190, 220)
            pen.line(ell((cx + r * 0.3, cy + r * rng.uniform(0.3, 0.6)), r * 0.7, r * 0.6, 7, a0=a0,
                         a1=a0 + rng.uniform(45, 80), closed=False), W_T, taper=(0.4, 0.5))
    kit.ticks(pen, offset_closed(C, h * 0.08), int(30 * lod.dens), (h * 0.02 * k ** 0.3, h * 0.04 * k ** 0.3), -8,
              W_X * 1.5, spread=12)
    return cv


# ====================================================================== surge (Set B)

SURGE_STATES = 5
SURGE_PIVOT = (0.0, 0.0)  # centre of the gap between the two logs, at the log-top line


def _puff_crown(pen: Pen, rng, pts, size, n, wet=True):
    """A white scalloped foam crown along the points: one merged mass of overlapping puffs (cream, with a
    sky-blue shaded underside), its top edge drawn as small scallops in a light navy line."""
    puffs = []
    for p in pts[:: max(1, len(pts) // n)]:
        rr = rng.uniform(0.7, 1.2) * size
        puffs.append((p + [rng.uniform(-0.3, 0.3) * rr, rr * 0.15], rr))
    for c, rr in puffs:
        pen.flat(blob(ell(c, rr * 1.3, rr, 16), rng, 0.8, 1.0, 20), CREAM)
    if wet:
        for c, rr in puffs:
            pen.flat(blob(ell(c + [rr * 0.25, rr * 0.75], rr * 1.15, rr * 0.38, 12), rng, 0.6, 1.0, 20), SKY, 0.9)
    for c, rr in puffs:
        pen.line(ell(c, rr * 1.3, rr, 9, a0=200, a1=340, closed=False), W_T, color="#2a4a8a", opacity=1.0,
                 taper=(0.3, 0.3))


def draw_surge(state: int) -> Canvas:
    """Water surging up between two logs, for Set B (gap ~170 units; the logs' tops at y = 0).
    0 = low: a dark pool deep in the gap
    1 = rising: a glassy cobalt dome pushing up out of the gap, foam starting at its crown
    4 = peak: the water heaves up as a broad column ~ 850 units tall, a foam crown, droplets thrown
    2 = spill: the column collapses outward, sheets of water and foam slide over both log tops
    3 = drain: a thin film running back into the gap in rivulets, beads hanging off the edges
    Pivot (0, 0) = middle of the gap on the log-top line."""
    cv = Canvas((-560, -1000, 560, 220), scale=1.5, pad=8)
    pen = Pen(cv, "surge2", state)
    rng = pen.rng
    if state == 0:
        C = pen.shape(A((-80, 70), (-30, 58), (30, 60), (80, 72), (60, 100), (-60, 100)), COBALT, W_F, jitter=1)
        pen.split(C, A((-90, 82), (90, 78), (90, 120), (-90, 120)), DEEP, opacity=0.45)
        pen.broken(A((-70, 66), (0, 60), (72, 68)), W_T, pieces=3, gap=0.15, color=CREAM)
        return cv
    if state == 1:
        body = A((-120, 90), (-110, 20), (-70, -90), (-10, -150), (60, -130), (110, -40), (125, 90))
    elif state == 4:
        body = A((-200, 90), (-140, 0), (-130, -220), (-175, -430), (-235, -580), (-170, -720), (-60, -800),
                 (40, -815), (150, -740), (225, -590), (170, -440), (135, -230), (150, 0), (215, 90))
    elif state == 2:
        body = A((-520, 60), (-440, 0), (-300, -60), (-200, -200), (-110, -380), (0, -450), (110, -360), (210, -190),
                 (320, -50), (460, 10), (540, 60), (300, 95), (0, 110), (-300, 95))
    else:
        body = A((-400, 30), (-260, 8), (-120, 0), (0, -6), (130, 2), (270, 10), (420, 34), (250, 60), (0, 70), (-250, 60))
    C = blob(body, rng, 14.0 if state in (4, 2) else 2.0, 1.5, 110 if state in (4, 2) else 60)
    if state == 4:  # spray tongues licking up off the crown
        C, _ = kit.lobed(C, rng, size=(20, 60), width=(40, 80), start=0.3, end=0.62, flow=lambda p: -90 + 0.15 * p[0],
                         hook=0.3)
    pen.flat(C, COBALT)
    # internal light and dark shapes, so the water reads at any blur: a shaded left flank (DEEP), lighter
    # glassy ribbons rising through it (SKY), a darker pocket low in the middle, and a translucent light rim
    pen.split(C, blob(A((-600, -1000), (-50, -1000), (-120, -600), (-70, -300), (-110, 0), (-60, 200), (-600, 200)), rng, 8,
                       3, 200), DEEP, opacity=0.35)
    if state in (1, 4, 2):
        top_y = C[:, 1].min()
        for j, (x0, wd, op) in enumerate(((60, 70, 0.75), (-20, 34, 0.45), (120, 26, 0.55), (-120, 22, 0.35))):
            yy = np.linspace(110, top_y * 0.92, 9)
            xs = x0 + 22 * np.sin(yy / 110 + j) * (1 + 0.5 * (state == 2))
            rib = np.vstack([np.stack([xs - wd * 0.5, yy], 1), np.stack([xs[::-1] + wd * 0.5, yy[::-1]], 1)])
            pen.split(C, blob(rib, rng, 3, 2, 80), SKY, opacity=op)
        pen.split(C, blob(ell((-10, top_y * 0.35), 60, -top_y * 0.18, 16), rng, 4, 2, 60), DEEP, opacity=0.3)
        rim = path_d(C) + path_d(offset_closed(C, -16)[::-1])
        pen.cv.fill(rim, SKY, 0.55, rule="evenodd")
    rim_col = "#13306f"
    pen.outline(C, W_F, pieces=6, gap_p=0.35, color=rim_col, opacity=1.0)
    top = C[C[:, 1] < C[:, 1].min() * (0.82 if state == 4 else 0.55)] if state in (4, 1) else C[C[:, 1] < -20]
    top = top[np.argsort(top[:, 0])]
    if state == 1:
        _puff_crown(pen, rng, top, 22, 4)
    elif state == 4:
        _puff_crown(pen, rng, top, 50, 8)
        base = C[C[:, 1] > 40]
        _puff_crown(pen, rng, base[np.argsort(base[:, 0])], 30, 6)
        for i in range(26):  # droplets thrown off the crown
            a = math.radians(-90 + rng.uniform(-80, 80))
            d = rng.uniform(80, 320)
            p = np.array([math.cos(a) * d * 1.2, -760 + math.sin(a) * d])
            r_ = rng.uniform(6, 16)
            D = pen.shape(ell(p, r_, r_ * 1.25, 10), SKY if i % 3 else CREAM, W_T * 0.9, jitter=0.4, pieces=1)
            pen.flat(ell(p + [r_ * 0.3, -r_ * 0.35], r_ * 0.25, r_ * 0.3, 6), CREAM)
    elif state == 2:
        _puff_crown(pen, rng, top, 34, 12)
        for side in (-1, 1):  # sheets running off over the log tops
            for j in range(4):
                x0 = side * rng.uniform(220, 480)
                pen.line(A((x0, 20), (x0 + side * 30, 60), (x0 + side * 50, 96)), W_F, color=CREAM, opacity=1.0,
                         taper=(0.2, 0.7))
        for i in range(14):
            a = math.radians(-90 + rng.uniform(-80, 80))
            p = np.array([math.cos(a) * rng.uniform(150, 480), -420 + math.sin(a) * rng.uniform(40, 200)])
            r_ = rng.uniform(5, 12)
            pen.shape(ell(p, r_, r_ * 1.3, 10), SKY, W_T * 0.9, jitter=0.4, pieces=1)
    else:  # drain-back: rivulets running toward the gap, beads on the edges, the pool refilling
        for x0 in (-330, -230, -140, 150, 250, 350):
            pen.line(A((x0, 22), (x0 * 0.7, 50), (x0 * 0.3, 88)), W_F, taper=(0.2, 0.6), color=COBALT)
            pen.line(A((x0, 22), (x0 * 0.7, 50), (x0 * 0.3, 88)), W_T * 0.8, taper=(0.3, 0.6))
        kit.dash_row(pen, A((-380, 18), (0, 4), (380, 18)), 16, (10, 22), 8, W_T, jitter=4, color=CREAM)
        for x0 in (-300, -120, 140, 320):
            pen.shape(ell((x0, 40), 7, 10, 8), SKY, W_T * 0.8, jitter=0.2, pieces=1)
        pen.flat(ell((0, 92), 80, 16, 16), COBALT)
    kit.dots(pen, offset_closed(C, 14), {1: 6, 4: 22, 2: 20, 3: 8}[state], r=(2.5, 5), color=CREAM, min_dist=16,
             opacity=1.0)
    return cv


# ====================================================================== lantern, fish, shadow

LANTERN_PIVOT = (0.0, 0.0)  # the hook it swings from


def draw_lantern(lod: Lod = CLOSE) -> Canvas:
    """A tin storm lantern hanging from a cord. Pivot (0, 0) = the hook; it hangs down +y about 330."""
    k = lod.k
    cv = Canvas((-110, -10, 110, 340), scale=max(lod.ppu * 2, 0.6), pad=10)
    pen = Pen(cv, "lantern", lod.name, k=k)
    pen.line(A((0, 0), (2, 40), (0, 70)), W_F)
    pen.line(ell((0, 82), 16, 14, 10, a0=180, a1=360, closed=False), W_F, taper=(0.1, 0.1))
    top = pen.shape(A((-50, 110), (-30, 82), (30, 82), (50, 110)), GOLD, W_C, jitter=0.4, pieces=1)
    pen.split(top, A((-60, 70), (-5, 70), (-10, 120), (-60, 120)), VIOLET)
    glass = pen.shape(A((-46, 112), (46, 112), (54, 210), (46, 270), (-46, 270), (-54, 210)), CREAM, W_C, jitter=0.6,
                      pieces=2)
    pen.split(glass, A((-80, 100), (-14, 100), (-24, 300), (-80, 300)), LILAC)
    pen.flat(blob(ell((2, 210), 16, 30, 14), pen.rng, 0.8, 1), GOLD)
    pen.flat(ell((2, 216), 7, 14, 10), "#fff6ea")
    for x in (-34, 34):
        pen.line(A((x, 112), (x * 1.15, 200), (x, 270)), W_F, taper=(0.2, 0.2))
    base = pen.shape(A((-58, 268), (58, 268), (52, 300), (-52, 300)), GOLD, W_C, jitter=0.4, pieces=1)
    pen.split(base, A((-70, 260), (-10, 260), (-16, 320), (-70, 320)), VIOLET)
    kit.dots(pen, A((-40, 276), (40, 276), (40, 296), (-40, 296)), 4, r=(1.5, 2.5), min_dist=12)
    # star glint on the tin
    g = np.array([34, 122])
    for a, ln in ((0, 22), (90, 22), (45, 9), (135, 9)):
        d = np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
        pen.line([g - d * ln, g + d * ln], W_T, color="#fff6ea", taper=(0.5, 0.5))
    return cv


FISH_PIVOT = (0.0, 0.0)


def draw_fish_string(lod: Lod = CLOSE) -> Canvas:
    """Three flying fish drying on a cord, hung by their tails. Pivot (0, 0) = the knot at the top."""
    k = lod.k
    cv = Canvas((-150, -10, 150, 520), scale=max(lod.ppu * 2, 0.6), pad=10)
    pen = Pen(cv, "fish", lod.name, k=k)
    pen.line(A((0, 0), (-4, 60), (0, 120)), W_F)
    for i, (dx, y0, ang) in enumerate(((-60, 120, 14), (8, 140, -4), (70, 116, -16))):
        pen.reseed("fish", i)
        pen.line(A((0, 116), (dx * 0.5, y0 - 6), (dx, y0)), W_T)
        body = A((0, 0), (14, 30), (20, 110), (12, 230), (0, 270), (-12, 230), (-20, 110), (-14, 30))
        body = rotate(body + [dx, y0 + 20], ang, (dx, y0))
        C = pen.shape(body, CREAM, W_F, jitter=0.4, pieces=2)
        pen.split(C, rotate(A((dx - 40, y0), (dx + 2, y0), (dx + 2, y0 + 300), (dx - 40, y0 + 300)), ang, (dx, y0)),
                  COBALT)
        tail = rotate(A((dx, y0 + 22), (dx - 26, y0 - 6), (dx, y0 + 6), (dx + 26, y0 - 6)), ang, (dx, y0))
        pen.shape(tail, SKY, W_T, jitter=0.3, pieces=1)
        # the long pectoral 'wings' folded down the side
        fin = rotate(A((dx + 14, y0 + 220), (dx + 44, y0 + 120), (dx + 36, y0 + 70), (dx + 18, y0 + 110)), ang, (dx, y0))
        pen.shape(fin, SKY, W_T, jitter=0.3, pieces=1)
        eye = rotate(A((dx + 2, y0 + 250)), ang, (dx, y0))[0]
        pen.flat(ell(eye, 6, 6, 10), CREAM)
        pen.flat(ell(eye, 3, 3, 8), INK)
        kit.dash_row(pen, rotate(A((dx - 8, y0 + 60), (dx - 8, y0 + 210)), ang, (dx, y0)), 8, (4, 7), 70, W_X * 1.4)
    return cv


def draw_captain_shadow() -> Canvas:
    """The captain's cast shadow on the deck: a flat violet shape thrown to screen-left by the
    sun on the right. Pivot (0, 0) = between his feet. Place it just behind him (z ~ +5)."""
    cv = Canvas((-1300, -200, 260, 140), scale=1.0, pad=8)
    pen = Pen(cv, "capshadow")
    sh = A((140, 10), (60, 50), (-120, 60), (-420, 40), (-700, 10), (-980, -40), (-1180, -110), (-1240, -60),
           (-1060, 30), (-760, 90), (-420, 110), (-120, 100), (120, 70))
    pen.flat(blob(sh, pen.rng, 6, 3, 120), VIOLET)
    return cv


# ====================================================================== registry

@lru_cache(maxsize=None)
def sprites() -> dict[str, Sprite]:
    sp: dict[str, Sprite] = {}
    for s in GULL_STATES:
        sp[f"gull_{s}"] = draw_gull(s).sprite(f"gull_{s}", GULL_PIVOT)
    for i in range(3):
        sp[f"drop_{i}"] = draw_drop(i).sprite(f"drop_{i}", (0, 0))
        sp[f"fleck_{i}"] = draw_fleck(i).sprite(f"fleck_{i}", (0, 0))
    for s in range(FOAM_STATES):
        sp[f"foam_{s}"] = draw_foam(s).sprite(f"foam_{s}", (0, 0))
        sp[f"foam_far_{s}"] = draw_foam(s, FAR).sprite(f"foam_far_{s}", (0, 0))
    sp["sun"] = draw_sun().sprite("sun", (0, 0))
    for n in CLOUD_SPECS:
        sp[n] = draw_cloud(n).sprite(n, (0, 0))
    for s in range(SURGE_STATES):
        sp[f"surge_{s}"] = draw_surge(s).sprite(f"surge_{s}", SURGE_PIVOT)
    sp["lantern"] = draw_lantern().sprite("lantern", LANTERN_PIVOT)
    sp["lantern_far"] = draw_lantern(FAR).sprite("lantern_far", LANTERN_PIVOT)
    sp["fish"] = draw_fish_string().sprite("fish", FISH_PIVOT)
    sp["fish_far"] = draw_fish_string(FAR).sprite("fish_far", FISH_PIVOT)
    sp["captain_shadow"] = draw_captain_shadow().sprite("captain_shadow", (0, 0))
    return sp


# ====================================================================== posing helpers

def gull_frame(t: float, phase: float = 0.0, rate: float = 3.2, glide_every: float = 2.6) -> str:
    """Wing state for time t: flap cycle up-mid-down-mid at `rate` Hz, with glides between bursts."""
    c = (t * 1.0 + phase * glide_every) % glide_every
    if c > glide_every * 0.6:
        return "glide"
    f = int((t * rate + phase) * 4) % 4
    return ("up", "mid", "down", "mid")[f]


def gull_flock(t: float, centre=(0.0, 0.0), z: float = 400.0, n: int = 5, radius: float = 900.0,
               size: float = 1.0, scatter_t0: float | None = None, scatter_speed: float = 2600.0,
               seed: str = "flock", tag: str = "prop") -> list[Placed]:
    """A loose flock wheeling round `centre` (world, at depth z). Each gull drifts on its own slow
    loop and flaps; after `scatter_t0` seconds every gull flaps fast and bursts outward (they
    scatter), shrinking slightly as they climb away. Deterministic in t."""
    sp = sprites()
    out = []
    for i in range(n):
        r = seeded(seed, i)
        ph = r.uniform(0, 1)
        rad = radius * r.uniform(0.35, 1.0)
        w = r.uniform(0.12, 0.25) * (1 if r.uniform() < 0.6 else -1)
        a0 = r.uniform(0, 2 * math.pi)
        a = a0 + w * t
        x = centre[0] + rad * math.cos(a) * 1.4
        y = centre[1] + rad * math.sin(a) * 0.45 + 60 * math.sin(t * 0.9 + ph * 6)
        s = size * r.uniform(0.7, 1.15)
        rate = 3.0 + r.uniform(-0.4, 0.4)
        heading = -math.sin(a) * w * 1.4  # dx/dt sign
        flip = 1.0 if heading <= 0 else -1.0  # drawn facing left
        rotd = 6 * math.cos(a)
        if scatter_t0 is not None and t > scatter_t0:
            ts = t - scatter_t0
            ang = r.uniform(-160, -20)
            d = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
            dist = scatter_speed * (ts + 0.6 * ts * ts) * r.uniform(0.7, 1.3)
            x += d[0] * dist
            y += d[1] * dist
            rate = 6.0
            flip = 1.0 if d[0] <= 0 else -1.0
            rotd = (ang + 90) * 0.25 * -flip
            s *= 1.0 + 0.35 * min(1.0, ts)
        st = gull_frame(t, ph, rate, 99.0 if scatter_t0 is not None and t > scatter_t0 else 2.6)
        out.append(Placed(sp[f"gull_{st}"], x, y, z + i * 2.0, rotation=rotd, scale_x=s * flip, scale_y=s, tag=tag))
    return out


def spray(t: float, t0: float, origin, z: float, n: int = 14, power: float = 900.0, spread: float = 70.0,
          up_angle: float = -90.0, size: float = 1.0, life: float = 0.9, seed: str = "spray") -> list[Placed]:
    """A burst of spray flecks and drops thrown from `origin` at time t0, falling under gravity."""
    if t < t0:
        return []
    sp = sprites()
    ts = t - t0
    out = []
    for i in range(n):
        r = seeded(seed, i)
        lt = life * r.uniform(0.6, 1.1)
        if ts > lt:
            continue
        a = math.radians(up_angle + r.uniform(-spread, spread))
        v = power * r.uniform(0.5, 1.1)
        x = origin[0] + math.cos(a) * v * ts
        y = origin[1] + math.sin(a) * v * ts + 0.5 * 2600 * ts * ts
        key = f"fleck_{i % 3}" if i % 2 else f"drop_{i % 3}"
        vy = math.sin(a) * v + 2600 * ts
        rot = math.degrees(math.atan2(vy, math.cos(a) * v)) if key.startswith("fleck") else 0.0
        s = size * r.uniform(0.8, 1.6) * (1.0 - 0.3 * ts / lt)
        out.append(Placed(sp[key], x, y, z, rotation=rot, scale_x=s, scale_y=s, opacity=1.0 - smooth(0.7, 1.0, ts / lt),
                          tag="prop"))
    return out


def spray_stream(t: float, origin, z: float, every: float = 0.35, **kw) -> list[Placed]:
    """Continuous spray: a new small burst every `every` seconds (deterministic)."""
    out = []
    base = kw.pop("seed", "stream")
    k0 = int(t / every)
    for k in range(max(0, k0 - 3), k0 + 1):
        out += spray(t, k * every, origin, z, seed=f"{base}{k}", **kw)
    return out


def foam_burst(t: float, t0: float, pos, z: float, size: float = 1.0, far: bool = False, period: float = 0.0
               ) -> list[Placed]:
    """A foam burst at pos: state 0 -> 1 -> 2 over ~0.5 s from t0, then fades. period > 0 repeats it."""
    if period > 0 and t >= t0:
        t = t0 + (t - t0) % period
    if t < t0:
        return []
    ts = t - t0
    st = 0 if ts < 0.12 else 1 if ts < 0.3 else 2
    op = 1.0 - smooth(0.45, 0.75, ts)
    if op <= 0:
        return []
    key = f"foam_far_{st}" if far else f"foam_{st}"
    return [Placed(sprites()[key], pos[0], pos[1], z, scale_x=size, scale_y=size, opacity=op, tag="prop")]


def surge_state(t: float, period: float = 2.2) -> tuple[str, float]:
    """Surge cycle for Set B: low -> rising -> peak (surge_4) -> spill -> draining -> low.
    Returns (sprite key, phase 0..1). The spill (surge_2) still covers phase 0.5..0.62."""
    p = (t % period) / period
    if p < 0.3:
        s = 0
    elif p < 0.38:
        s = 1
    elif p < 0.5:
        s = 4
    elif p < 0.62:
        s = 2
    elif p < 0.85:
        s = 3
    else:
        s = 0
    return f"surge_{s}", p


def drips_fall(t: float, anchors, z: float, period: float = 0.9, fall: float = 260.0, size: float = 1.0,
               seed: str = "drips") -> list[Placed]:
    """Drips forming and falling from each anchor point (world), staggered, repeating."""
    sp = sprites()
    out = []
    for i, a in enumerate(anchors):
        ph = hsh(seed, i)
        u = ((t / period) + ph) % 1.0
        if u < 0.45:  # swelling on the edge
            s = size * (0.4 + 0.6 * u / 0.45)
            out.append(Placed(sp["drop_0"], a[0], a[1] + 6 * s, z, scale_x=s * 0.9, scale_y=s * 1.1, tag="prop"))
        else:
            v = (u - 0.45) / 0.55
            out.append(Placed(sp["drop_1"], a[0], a[1] + fall * v * v, z, scale_x=size * 0.8, scale_y=size * 1.2,
                              opacity=1.0 - smooth(0.8, 1.0, v), tag="prop"))
    return out


def swing(t: float, amp: float = 6.0, period: float = 2.4, phase: float = 0.0) -> float:
    """Pendulum angle (degrees) for a hanging prop."""
    return amp * math.sin(2 * math.pi * (t / period + phase))
