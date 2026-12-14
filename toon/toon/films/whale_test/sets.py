"""The three sets of the whale test, drawn with the ink kit in depth layers.

    from toon.films.whale_test import sets
    placed = sets.set_a(t, cam)          # Set A: the raft at sea (C1, C3, C4, C6)
    placed = sets.set_b(t, cam)          # Set B: deck-level insert along the logs (C2)
    placed = sets.set_c(t, cam, shadow=p) # Set C: high angle over the deck edge, the shadow (C5)
    sets.ANCHORS_A / ANCHORS_B / ANCHORS_C   named world points (+ z) for the director
    sets.safe_bounds("a", zoom)          camera-centre limits per layer at a zoom (no edge shows)

`cam` (a toon.core.Camera, optional) lets a set pick its level of detail from cam.zoom, cull sea
tiles that are off screen and pin lens-attached foreground pieces to the frame. Without it you get
everything at the close LOD with full sea coverage and no lens-attached foreground.

Conventions are toon.core's: world units are output pixels at zoom 1 on the subject plane, positions
are "as seen from the rest camera" (zoom 1, centred at 0, 0), z > 0 is farther. The captain stands
with his rig root at ANCHORS_A["captain_root"] (z = 0).

Light: sun high to the right. Lit surfaces warm (gold / cream), shade blue-violet (VIOLET) or lilac on
cream, the sea cobalt with green-black (DEEP) troughs and cream foam.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from toon.core import HEIGHT, WIDTH, Camera, Placed, Sprite
from toon.draw import kit
from toon.draw.ink import blob as _blob, catmull_rom, lerp, offset_closed, path_d, resample, rotate, seeded, sub_curve
from toon.draw.kit import Pen, tick_at
from toon.draw.svg import Canvas
from toon.films.whale_test import props
from toon.films.whale_test.palette import (COBALT, CREAM, DEEP, GOLD, INK, LILAC, SKIN, SKIN_LIGHT, SKIN_SHADE,
                                           SKY, VIOLET)
from toon.films.whale_test.props import CLOSE, FAR, W_C, W_F, W_T, W_X, A, Lod, ell, hsh, smooth


def dense(poly, per_edge: int = 10) -> np.ndarray:
    """Insert points along every edge of a closed polygon so the kit's Catmull-Rom smoothing keeps
    straight edges straight and corners crisp (a 4-point box otherwise balloons into an oval)."""
    P_ = np.asarray(poly, float)
    if len(P_) > 40:
        return P_
    out = []
    for i in range(len(P_)):
        a, b = P_[i], P_[(i + 1) % len(P_)]
        for t_ in np.linspace(0, 1, per_edge, endpoint=False):
            out.append(a + (b - a) * t_)
    return np.asarray(out)


def blob(pts, rng=None, jitter=0.8, spacing=1.5, wavelength=30.0):
    return _blob(dense(pts), rng, jitter, spacing, wavelength)


def darker(hex_color: str, amount: float = 0.35, warm: float = 0.0) -> str:
    """The local fill darkened by `amount` (set line colour: navy on blue, brown on wood, dark cream on cloth).
    warm pushes it a little toward red-brown (for wood)."""
    r, g, b = (int(hex_color.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
    f = 1.0 - amount
    r, g, b = r * f, g * f, b * f
    if warm:
        r, g, b = r + 30 * warm, g - 4 * warm, b - 12 * warm
    return "#%02x%02x%02x" % tuple(int(max(0, min(255, v))) for v in (r, g, b))


WOOD_LINE = darker(GOLD, 0.5, warm=0.7)      # brown line on gold wood
WOOD_SHADE_LINE = darker(VIOLET, 0.35)        # line inside the violet shade
CLOTH_LINE = darker(CREAM, 0.45)              # darker cream on the sail
LILAC_LINE = darker(LILAC, 0.38)
NAVY_LINE = darker(COBALT, 0.4)               # navy on the sea
THATCH_LINE = darker(GOLD, 0.45, warm=1.0)
MAST_LINE = darker(SKIN_SHADE, 0.38)


class SPen(Pen):
    """Pen whose shapes keep straight edges (see dense), with an optional set line colour: while `tint` is
    set, every line drawn without an explicit colour uses it instead of the sepia character ink (sets are
    drawn with coloured lines; near-black ink is kept for characters, props and the nearest key contours)."""
    tint: str | None = None

    def shape(self, pts, *a, **kw):
        return super().shape(dense(pts), *a, **kw)

    def line(self, pts, w: float = 1.4, color: str | None = None, opacity: float | None = None, **kw) -> None:
        if color is None and self.tint is not None:
            color = self.tint
            if opacity is None:
                opacity = 1.0
        super().line(pts, w, color, opacity, **kw)

    def inked(self, tint: str | None):
        """Context manager: draw with this line colour (None = sepia ink) inside the block."""
        pen = self

        class _C:
            def __enter__(self_):
                self_.old = pen.tint
                pen.tint = tint
                return pen

            def __exit__(self_, *exc):
                pen.tint = self_.old
        return _C()


# ---------------------------------------------------------------------- lens (shared with toon.stage)
try:
    from toon.stage import lens as _lens

    def layer_scale(z, zoom):
        return _lens.layer_scale(z, zoom)

    def pan_factor(z, zoom):
        return _lens.pan_factor(z, zoom)
except Exception:  # staging being edited: same formulas, local copy
    def layer_scale(z, zoom):
        d = 1000.0 / zoom ** 0.35 + z
        return None if d < 60 else zoom ** 0.65 * (1000.0 + z) / d

    def pan_factor(z, zoom):
        d = 1000.0 / zoom ** 0.35 + z
        return None if d < 60 else zoom ** 0.65 * 1000.0 / d


def _cam_offset(cam: Camera) -> tuple[float, float]:
    """The screen-space offset staging adds after the lens: shake + pan_offset (orbit counter-pan)."""
    sh = getattr(cam, "shake", (0.0, 0.0)) or (0.0, 0.0)
    po = getattr(cam, "pan_offset", (0.0, 0.0)) or (0.0, 0.0)
    return float(sh[0]) + float(po[0]), float(sh[1]) + float(po[1])


def screen_of(x, y, z, cam: Camera, offset: bool = False):
    """Screen position (px, 1080 x 1920 frame, no roll) of a world point at depth z. offset=True also
    applies the camera's shake and pan_offset, exactly as staging does."""
    m, p = layer_scale(z, cam.zoom), pan_factor(z, cam.zoom)
    ox, oy = _cam_offset(cam) if offset else (0.0, 0.0)
    return m * x - p * cam.x + WIDTH / 2 + ox, m * y - p * cam.y + HEIGHT / 2 + oy


def world_at(sx, sy, z, cam: Camera, offset: bool = False):
    """Inverse of screen_of: the world point at depth z that lands on screen pixel (sx, sy). offset=True
    removes the camera's shake and pan_offset first (what you want when pinning things to the frame)."""
    m, p = layer_scale(z, cam.zoom), pan_factor(z, cam.zoom)
    ox, oy = _cam_offset(cam) if offset else (0.0, 0.0)
    return (sx - ox - WIDTH / 2 + p * cam.x) / m, (sy - oy - HEIGHT / 2 + p * cam.y) / m


def visible_rect(z, cam: Camera, margin: float = 40.0):
    """World rectangle at depth z that is on screen (shake and pan_offset included; roll padded)."""
    pad = margin + (abs(getattr(cam, "roll", 0.0)) * 20.0)
    x0, y0 = world_at(-pad, -pad, z, cam, offset=True)
    x1, y1 = world_at(WIDTH + pad, HEIGHT + pad, z, cam, offset=True)
    return x0, y0, x1, y1


# ---------------------------------------------------------------------- layers

@dataclass
class Layer:
    """One depth layer of a set: a sprite (or a few states) at a fixed z, placed at (x, y)."""
    name: str
    z: float
    sprite: Sprite
    x: float = 0.0
    y: float = 0.0
    tag: str = "set"

    def extent(self, x=None, y=None):
        s = self.sprite
        h, w = s.rgba.shape[:2]
        k = 1.0 / s.px_per_unit
        x = self.x if x is None else x
        y = self.y if y is None else y
        return (x - s.pivot[0] * k, y - s.pivot[1] * k, x + (w - s.pivot[0]) * k, y + (h - s.pivot[1]) * k)


def _cv(box, lod: Lod, pad=12.0, ppu=None):
    return Canvas(box, scale=ppu if ppu is not None else lod.ppu, pad=pad)


def _n(n, lod: Lod) -> int:
    return max(0, int(round(n * lod.dens)))


def _mk(lod: Lod) -> float:
    """Mark-size multiplier for a LOD (marks grow a little slower than line weight)."""
    return lod.k ** 0.85


# ====================================================================== the sea band (tileable)

@dataclass(frozen=True)
class BandSpec:
    name: str
    z: float
    crest_y: float        # world y of the crest baseline (rest view)
    W: float              # tile width (world units)
    H: float              # strip height below the crest
    amp: float            # swell height
    swells: int           # swell crests per tile (integer: the tile wraps)
    lod: Lod
    speed: float = 60.0   # sideways drift, units / s (+ = right)
    bob: float = 20.0     # vertical bob amplitude
    bob_period: float = 3.4
    foam: float = 1.0     # foam amount
    seed: int = 0


def _crest_fn(spec: BandSpec):
    """Periodic (wraps every W) but irregular swell profile: a few long swells of uneven height, with a slow
    modulation that lets parts of the band go almost flat (so the band never reads as one even row)."""
    r = seeded("crest2", spec.name, spec.seed)
    n1 = spec.swells
    W = spec.W
    harm = [(n1, 1.0), (n1 + int(r.integers(1, 3)), r.uniform(0.3, 0.55)), (2 * n1 + int(r.integers(1, 4)), r.uniform(0.12, 0.25))]
    ph = r.uniform(0, 2 * math.pi, 6)
    nm = int(r.integers(1, 3))

    def f(x):
        x = np.asarray(x, float)
        y = np.zeros_like(x)
        for j, (n, a) in enumerate(harm):
            y += a * ((1 + np.cos(2 * math.pi * n * x / W + ph[j])) / 2) ** (2.4 if j == 0 else 1.5)
        mod = 0.22 + 0.78 * ((1 + np.sin(2 * math.pi * nm * x / W + ph[4])) / 2) ** 1.3
        return -spec.amp * y / 1.4 * mod
    xs = np.linspace(0, W, int(W / 20), endpoint=False)
    ys = f(xs)
    pk = [i for i in range(len(xs)) if ys[i] < ys[i - 1] and ys[i] <= ys[(i + 1) % len(xs)] and ys[i] < -spec.amp * 0.18]
    peaks = sorted(float(xs[i]) for i in pk)
    return f, peaks


def draw_band(spec: BandSpec) -> Canvas:
    """A wide tileable strip of swell: a few long swells of uneven height, broad flat trough shapes of varying
    size in DEEP, foam and ripple marks clustered on the crests (the body below stays calm), crest ink on
    only some swells. Local coords: x in [0, W] (wraps), crest baseline at y = 0, strip to y = H."""
    L = spec.lod
    k = _mk(L)
    W, H, amp = spec.W, spec.H, spec.amp
    cv = Canvas((-40.0, -amp * 1.6 - 60 * k, W + 40.0, H), scale=L.ppu, pad=0)
    pen = SPen(cv, "band", spec.name, spec.seed, L.name, k=L.k)
    f, peaks = _crest_fn(spec)
    if not peaks:
        peaks = [W * 0.3]
    xs = np.linspace(-W * 0.04, W * 1.04, int(W / 25) + 2)
    top = np.stack([xs, f(xs)], 1)
    body = np.vstack([top, [[W * 1.04, H + 10], [-W * 0.04, H + 10]]])
    pen.flat(body, COBALT)

    def copies(x, reach):
        out = [0.0]
        if x < reach:
            out.append(W)
        if x > W - reach:
            out.append(-W)
        return out

    sw = W / max(1, spec.swells)
    # broad trough shapes: flat DEEP lenses lying in the swell, top edge parallel to the crest above it,
    # widths from a quarter to one and a half swells, a few well apart (never a row of equal shapes)
    nt = max(2, int(len(peaks) * 1.2))
    for i in range(nt):
        r = seeded("trough", spec.name, spec.seed, i)
        cx = (i + r.uniform(0.1, 0.9)) * W / nt
        wd = sw * r.uniform(0.22, 0.6)
        dep = amp * r.uniform(0.25, 0.6) + 10 * k
        th = amp * r.uniform(1.0, 2.4) + min(H, 4000) * r.uniform(0.06, 0.16)
        for dx in copies(cx, wd * 1.1):
            xx = np.linspace(cx - wd, cx + wd, 16)
            yt = f(xx) * 0.75 + dep
            env = np.sin(np.linspace(0, math.pi, 16)) ** 0.5
            topl = np.stack([xx + dx, yt + (1 - env) * th * 0.25], 1)
            skew = np.linspace(-0.25, 0.25, 16) * wd * 0.4
            botl = np.stack([(xx + skew)[::-1] + dx, (yt + th * env * (0.8 + 0.2 * np.cos(np.linspace(0, 3, 16))))[::-1]], 1)
            pen.flat(blob(np.vstack([topl, botl]), seeded("troughb", spec.name, i), 1.0 * k, 3, 600), DEEP, 0.26)
    # no ink on the water: the lit face of some swells is a lighter blue shape (SKY over cobalt) with a hard
    # curved edge, and a few long soft light streaks run along the swell
    for i, px in enumerate(peaks):
        r = seeded("lit", spec.name, spec.seed, i)
        if r.uniform() > 0.7:
            continue
        a = px + sw * r.uniform(-0.05, 0.05)
        b = px + sw * r.uniform(0.25, 0.5)
        for dx in copies(px, sw):
            xx = np.linspace(a, b, 14)
            yt = f(xx) + 3 * k
            env = np.sin(np.linspace(0, math.pi, 14)) ** 0.8
            botl = yt[::-1] + (amp * r.uniform(0.35, 0.7) + 10 * k) * env[::-1]
            pen.flat(blob(np.vstack([np.stack([xx + dx, yt], 1), np.stack([xx[::-1] + dx, botl], 1)]),
                          seeded("litb", spec.name, i), 0.6 * k, 3, 400), SKY, 0.28)
        for q in range(int(r.integers(1, 3))):
            x = px + r.uniform(-0.3, 0.5) * sw
            ln = sw * r.uniform(0.15, 0.35)
            dyy = amp * r.uniform(0.3, 0.9) + 8 * k
            for dx in copies(x, ln):
                xx = np.linspace(x - ln / 2, x + ln / 2, 8)
                pen.reseed("streak", i, q)
                pen.line(np.stack([xx + dx, f(xx) * 0.8 + dyy], 1), W_T * 1.3, color=SKY, opacity=0.9, taper=(0.5, 0.5))
    # marks clustered on the crests: foam lace and ticks hugging the swell, light ripples just below it;
    # each crest gets its own amount (some busy, some bare)
    for i, px in enumerate(peaks):
        r = seeded("cl", spec.name, spec.seed, i)
        busy = r.uniform() ** 1.6
        n = int((6 + 30 * busy) * L.dens)
        for j in range(n):
            x = px + r.normal(0, sw * 0.14)
            dyy = abs(r.normal(0, amp * 0.45)) + 8 * k
            y = float(f(np.array([x]))[0]) + dyy
            kind = r.uniform()
            ln = r.uniform(22, 60) * k ** 0.7 * (1.0 - 0.3 * min(1.0, dyy / (amp + 1)))
            for dx in copies(x, ln + 40):
                pen.reseed("cl", i, j)
                p = np.array([x + dx, y])
                if kind < 0.42:  # foam lace following the swell
                    xx = np.linspace(x - ln, x + ln, 5)
                    pen.line(np.stack([xx + dx, f(xx) + dyy * 0.7 + 4 * k], 1), W_T * 1.1, color=CREAM, opacity=1.0,
                             taper=(0.4, 0.4))
                elif kind < 0.8:  # light ripple
                    pen.line([p - [ln / 2, 0], p + [0, -ln * 0.12], p + [ln / 2, 0]], W_T, color=SKY, opacity=1.0,
                             taper=(0.45, 0.45))
                else:  # white ticks on the water
                    tick_at(pen, p, r.uniform(-15, 10), ln * 0.4, W_T * 0.9, 0.2, color=CREAM, opacity=1.0)
        if busy > 0.75 and spec.foam > 0.5 and spec.z < 1000:  # a whitecap: a short row of flat foam puffs
            for dx in copies(px, sw):
                pen.reseed("cap2", i)
                for j, xq in enumerate(np.linspace(px - sw * 0.04, px + sw * 0.08, 4)):
                    rx = min(sw * 0.03, 70 * k ** 0.6) * pen.rng.uniform(0.7, 1.1)
                    ry = rx * 0.32
                    cy_ = float(f(np.array([xq]))[0]) + ry * 0.5
                    F_ = _blob(ell((xq + dx, cy_), rx, ry, 14), pen.rng, 0.4 * k, 1.5, 30)
                    pen.flat(F_, CREAM)
                    pen.split(F_, ell((xq + dx + rx * 0.2, cy_ + ry * 0.8), rx * 1.2, ry * 0.7, 12), SKY)
    # the calm body: a sparse scatter of long, faint ripples
    nb = _n(int(W * min(H, 3000.0) / (8000.0 * k ** 1.6)), L)
    for i in range(nb):
        r = seeded("body", spec.name, spec.seed, i)
        x = r.uniform(0, W)
        y = r.uniform(amp * 0.8, min(H, 3000.0) * 0.8)
        ln = r.uniform(30, 90) * k ** 0.7
        for dx in copies(x, ln):
            pen.reseed("body", i)
            p = np.array([x + dx, y])
            pen.line([p - [ln / 2, 0], p + [0, -ln * 0.05], p + [ln / 2, 0]], W_T * 1.1, color=SKY, opacity=0.85,
                     taper=(0.5, 0.5))
            if i % 3 != 2:  # its shaded underside: a short darker-blue arc just below (a coloured line, not ink)
                q_ = p + [ln * 0.1, 7 * k ** 0.7]
                pen.line([q_ - [ln * 0.35, 0], q_ + [0, ln * 0.08], q_ + [ln * 0.35, 0]], W_T * 1.1, color=NAVY_LINE,
                         opacity=0.9, taper=(0.5, 0.5))
    return cv


@lru_cache(maxsize=None)
def band_sprite(spec: BandSpec) -> Sprite:
    return draw_band(spec).sprite(f"band_{spec.name}_{spec.lod.name}", (0, 0))


def place_band(spec: BandSpec, t: float, cam: Camera | None, x_range, opacity=1.0, sprite=None) -> list[Placed]:
    """Tiled copies of a band covering x_range (world, at its z), scrolled and bobbing for time t."""
    sp = sprite or band_sprite(spec)
    off = (spec.speed * t) % spec.W
    bob = spec.bob * math.sin(2 * math.pi * t / spec.bob_period + spec.seed * 1.3)
    y = spec.crest_y + bob
    x0, x1 = x_range
    if cam is not None:
        r = visible_rect(spec.z, cam, 80)
        x0, x1 = max(x0, r[0]), min(x1, r[2])
        if r[3] < y - spec.amp * 2 or r[1] > y + spec.H:
            return []
    k0 = math.floor((x0 - off) / spec.W) - 1
    k1 = math.floor((x1 - off) / spec.W) + 1
    out = []
    for k in range(k0, k1 + 1):
        out.append(Placed(sp, off + k * spec.W - 2.0 * (k - k0) * 0, y, spec.z, opacity=opacity,
                          tag=f"sea:{spec.name}"))
    return out


# ====================================================================== SET A: the raft at sea

# oblique projection of the raft: u along the logs (stern 0 -> bow), v across the beam (port 0 -> starboard),
# h up from the deck top. The camera sits high off the starboard quarter, sun high on the right.
A_O = np.array([-900.0, 1060.0])
A_U = np.array([0.30, -0.22])
A_V = np.array([0.97, -0.03])
LOG_R = 165.0
N_LOGS = 9
BEAM = N_LOGS * 2 * LOG_R
U_JOIN = 1450.0          # deck_near / deck_far split, hidden under a cross lashing
U_CABIN = (1600.0, 3400.0)
V_CABIN = (850.0, 2450.0)
U_MAST = 4200.0
U_SAIL = 4350.0

Z_A = {
    "sky": 30000.0, "sun": 25000.0, "cloud_far": 20000.0, "cloud_mid": 16000.0, "cloud_near": 13000.0,
    "far_sea": 9000.0, "shafts": 12000.0, "reflection": 370.0, "sail": 280.0, "deck_far": 170.0, "mast": 150.0, "cabin": 120.0, "props_cabin": 118.0,
    "deck_near": 30.0, "captain_shadow": 6.0, "captain": 0.0, "stern": -20.0,
}


def P(u, v, h=0.0) -> np.ndarray:
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    h = np.asarray(h, float)
    x = A_O[0] + u * A_U[0] + v * A_V[0]
    y = A_O[1] + u * A_U[1] + v * A_V[1] - h
    return np.stack(np.broadcast_arrays(x, y), -1)


def Pq(*uvh) -> np.ndarray:
    """Polygon from (u, v, h) triples."""
    return np.array([P(*q) for q in uvh])


_UH = A_U / np.linalg.norm(A_U)
_N = np.array([-_UH[1], _UH[0]])  # perpendicular to the log axis on screen (points down-right)
if _N[1] < 0:
    _N = -_N


@lru_cache(maxsize=None)
def _logs():
    """(v centre, stern u, bow u) of the nine logs: the middle ones are longest (a blunt bow)."""
    r = seeded("logs")
    out = []
    for i in range(N_LOGS):
        v = LOG_R + 2 * LOG_R * i
        u0 = r.uniform(-50, 70)
        u1 = 6250 - 900 * ((i - 4) / 4) ** 2 + r.uniform(-120, 80)
        out.append((v, u0, u1))
    return out


def log_band(v, ua, ub, r=LOG_R):
    """Screen polygon of a log's cylinder between u = ua and ub (cabinet view: a band along U)."""
    ca, cb = P(ua, v, -r), P(ub, v, -r)
    return np.array([ca - _N * r, cb - _N * r, cb + _N * r, ca + _N * r])


def _sky_bounds():
    return dict(x=(-1500.0, 4500.0), y=(-5000.0, 1500.0), zoom=(0.06, 4.0))


# reference cameras for Set A (the director may use them as starting points)
A_CAMS = {
    "ecu_head": Camera(x=-20.0, y=-1000.0, zoom=2.3),         # C1 start / C4 area (head fills the frame)
    "mcu_oar": Camera(x=-180.0, y=-560.0, zoom=0.85),        # C3: both hands on the oar, sail behind
    "full_figure": Camera(x=200.0, y=-500.0, zoom=0.55),     # captain head to toe on the stern
    "film_c1_end": Camera(x=60.0, y=-120.0, zoom=0.22),      # the animator's current C1 end framing
    "wide_end": Camera(x=1500.0, y=-2300.0, zoom=0.12),      # recommended C1 end: small raft, huge sea
    "vast": Camera(x=1700.0, y=-2600.0, zoom=0.075),         # even smaller raft
}
A_WIDE_REF = A_CAMS["wide_end"]


def _y_for_screen(z, sy, cam):
    return world_at(WIDTH / 2, sy, z, cam)[1]


HORIZON_Y = None  # filled below


@lru_cache(maxsize=None)
def _horizon_y():
    return _y_for_screen(Z_A["far_sea"], 0.15 * HEIGHT, A_WIDE_REF)


# ---------------------------------------------------------------------- texture helpers for wood

def bark_rim(pen: Pen, C, lod: Lod, w=W_C):
    """Bark round a log end: a rough band of skin-shade with flakes and ticks."""
    k = _mk(lod)
    inner = offset_closed(C, -14 * k)
    rim = path_d(C) + path_d(inner[::-1])
    pen.cv.fill(rim, SKIN_SHADE, rule="evenodd")
    kit.dots(pen, C, _n(14, lod), r=(1.5 * k, 3.5 * k), color=INK, min_dist=10 * k,
             weight=lambda P_: (~kit.inside(inner, P_)).astype(float), opacity=0.9)


def end_grain(pen: Pen, c, rx, ry, lod: Lod, rings=5, shade=True, wet=0.0):
    """A sawn log end: pale face, bark rim, broken growth rings round an off-centre pith, radial
    checks, the far side in lilac shade cut off by a hard diagonal."""
    k = _mk(lod)
    c = np.asarray(c, float)
    C = blob(ell(c, rx, ry, 36, rot=pen.rng.uniform(-8, 8)), pen.rng, 1.6 * k, 2, 90)
    pen.flat(C, CREAM)
    if shade:  # light from upper right: lower-left of the face in shade
        d = np.array([0.75, -0.66])
        nrm = np.array([0.66, 0.75])
        off = pen.rng.uniform(-0.15, 0.1) * rx
        Rg = np.array([c - d * 3 * rx + nrm * off - nrm * 0.1 * rx, c + d * 3 * rx + nrm * off + nrm * 0.25 * rx,
                       c + d * 3 * rx + nrm * 3 * rx, c - d * 3 * rx + nrm * 3 * rx])
        pen.split(C, Rg, LILAC)
    if wet > 0:  # wet lower band: darker flat patch with a ragged top
        y0 = c[1] + ry * (1 - 2 * wet)
        xs = np.linspace(c[0] - rx * 1.2, c[0] + rx * 1.2, 9)
        top = np.stack([xs, y0 + pen.rng.uniform(-8, 8, 9) * k], 1)
        pen.split(C, np.vstack([top, [[c[0] + rx * 1.2, c[1] + ry * 1.3], [c[0] - rx * 1.2, c[1] + ry * 1.3]]]),
                  VIOLET, opacity=0.55)
    pith = c + pen.rng.uniform(-0.18, 0.18, 2) * np.array([rx, ry])
    for j in range(1, rings + 1):
        f = j / (rings + 1.2)
        R = ell(pith, rx * f * pen.rng.uniform(0.95, 1.05), ry * f, 30, rot=pen.rng.uniform(0, 40))
        R = lerp(R, ell(c, rx * f, ry * f, 30), f * 0.6)
        a = int(pen.rng.integers(0, 30))
        R = np.roll(R, a, 0)
        seg = R[: int(len(R) * pen.rng.uniform(0.55, 0.9))]
        pen.broken(seg, W_X * 1.3 if j < rings else W_T, pieces=2 + j // 2, gap=0.12)
    pen.flat(ell(pith, 3 * k, 2.5 * k, 8), INK)
    for j in range(int(pen.rng.integers(2, 4))):  # radial checks (cracks)
        a = pen.rng.uniform(0, 360)
        st = pith + np.array([math.cos(math.radians(a)), math.sin(math.radians(a))]) * rx * 0.12
        kit.cracks(pen, st, a, rx * pen.rng.uniform(0.45, 0.75), W_T, branches=1)
    bark_rim(pen, C, lod)
    pen.outline(C, W_C, pieces=3, gap_p=0.1)
    return C


def grain_along(pen: Pen, poly, axis_deg, lod: Lod, n, length=(18, 46), w=W_T, knots=1):
    k = _mk(lod)
    kit.wood_grain(pen, poly, axis_deg, _n(n, lod), (length[0] * k ** 0.7, length[1] * k ** 0.7), w,
                   knots=knots if lod.dens > 0.5 else 0)


def grain_lines(pen: Pen, start, end, nrm, offsets, lod: Lod, piece=(40.0, 110.0), gap=(12.0, 40.0), w=W_T * 1.25,
                rng=None, wobble=3.0):
    """Wood grain as long thin lines laid along a board (2-4 per board), each broken into short pieces with
    gaps so it never reads as hatching; every piece is one mark. Drawn in the pen's current line colour."""
    rng = rng if rng is not None else pen.rng
    k = _mk(lod)
    start, end, nrm = np.asarray(start, float), np.asarray(end, float), np.asarray(nrm, float)
    L = float(np.linalg.norm(end - start))
    if L < 1:
        return
    d = (end - start) / L
    for o in offsets:
        s_ = rng.uniform(0, piece[1])
        ph = rng.uniform(0, 6.3)
        while s_ < L:
            pl = rng.uniform(*piece) * k ** 0.8
            e_ = min(L, s_ + pl)
            if e_ - s_ > 8 * k:
                ss = np.linspace(s_, e_, 4)
                off = o + wobble * k * np.sin(ss / 90.0 + ph)
                pts = start + d * ss[:, None] + nrm * off[:, None]
                pen.line(pts, w * rng.uniform(0.8, 1.15), taper=(0.35, 0.35), wobble=0.2)
            s_ = e_ + rng.uniform(*gap) * k ** 0.8


def nail_dots(pen: Pen, pts, lod: Lod, color=None, r=2.6):
    """Nail or peg heads: small dark dots (two per board end)."""
    k = _mk(lod)
    for p in np.atleast_2d(pts):
        rr = r * k ** 0.7 * pen.rng.uniform(0.85, 1.15)
        pen.cv.fill(path_d(ell(p, rr * 1.1, rr * 0.9, 8)), color or darker(GOLD, 0.65, warm=0.5), 1.0)


def rope_across(pen: Pen, pts, lod: Lod, width=30.0, fill=CREAM):
    k = _mk(lod)
    kit.rope_turns(pen, pts, width=width * max(1.0, k * 0.55), pitch=width * 0.55 * max(1.0, k * 0.55), w=W_T,
                   fill=fill)


def wrap_turns(pen: Pen, v, u, lod: Lod, turns=3, r=LOG_R, width=28.0, over_side=False):
    """Individual rope turns wrapped round one log at u: each turn bows across the log's top."""
    k = _mk(lod)
    wd = width * max(1.0, k * 0.5)
    for t_ in range(turns):
        uu = u + (t_ - (turns - 1) / 2) * wd * 1.05
        a = P(uu, v - r * 0.98, -r * 0.2)
        b = P(uu, v + r * (1.0 if over_side else 0.98), -r * (1.15 if over_side else 0.2))
        mid = P(uu, v, 0) + np.array([0, -6])
        rope_across(pen, np.array([a, lerp(a, mid, 0.5) + [0, -8], mid, lerp(mid, b, 0.5) + [0, -4], b]), lod,
                    width=width)


# ---------------------------------------------------------------------- Set A drawings

def _deck_mats(pen: Pen, lod: Lod, ua, ub):
    """The split-bamboo deck between ua and ub: panels of strips along the logs, node ticks, gaps,
    worn pale strips, panel seams; a lit/shade read from the sun on the right."""
    k = _mk(lod)
    u0 = max(ua, 650.0)
    vs = (60.0, BEAM - 60.0)
    base = Pq((u0, vs[0], 30), (ub, vs[0], 30), (ub, vs[1], 30), (u0, vs[1], 30))
    C = blob(base, pen.rng, 1.2 * k, 3, 200)
    pen.flat(C, GOLD)
    # strips: one wood tone; texture is the seams, grain lines (2-3 per strip), nodes and peg dots
    v = vs[0]
    r = seeded("mats", lod.name)
    axis = Pq((u0, 0, 30), (ub, 0, 30))
    while v < vs[1] - 20:
        wv = r.uniform(70, 110)
        with pen.inked(darker(GOLD, 0.6, warm=0.6)):  # seam between strips, in pieces
            segs = int(max(1, (ub - u0) / 520))
            for s_i in range(segs):
                a = u0 + (ub - u0) * s_i / segs + r.uniform(10, 60)
                b = u0 + (ub - u0) * (s_i + 1) / segs - r.uniform(10, 60)
                if b - a > 60 and r.uniform() < 0.9:
                    pen.line(Pq((a, v + wv, 30), (lerp(a, b, 0.5), v + wv + r.uniform(-4, 4), 30), (b, v + wv, 30)),
                             W_T if lod.dens > 0.5 else W_F, taper=(0.3, 0.3))
        with pen.inked(WOOD_LINE):
            if lod.dens > 0.5:  # grain: 2-3 long thin broken lines along the strip
                for q in range(int(r.integers(2, 4))):
                    vv = v + wv * (q + 1) / 4 + r.uniform(-6, 6)
                    grain_lines(pen, P(u0 + 20, vv, 30), P(ub - 20, vv, 30), np.zeros(2), [0.0], lod, rng=r,
                                piece=(50, 140), gap=(15, 45))
            nn = _n(int((ub - u0) / 200), lod)  # bamboo nodes: double ticks across the strip
            for j in range(nn):
                uu = r.uniform(u0 + 40, ub - 40)
                for dd in (0, 14 * k):
                    pen.line(Pq((uu + dd, v + wv * 0.15, 30), (uu + dd + 3, v + wv * 0.5, 30), (uu + dd, v + wv * 0.85, 30)),
                             W_X * 1.4, taper=(0.4, 0.4))
        v += wv
    # panel seams across the deck (mats laid in panels, seams inked) with pegs either side
    for uu in np.arange(u0 + 900, ub - 200, 1250):
        kit.plank_seam(pen, P(uu, vs[0], 30), P(uu + 20, vs[1], 30), W_F)
        for vv in np.arange(vs[0] + 120, vs[1], 260):
            nail_dots(pen, [P(uu - 25, vv, 30), P(uu + 45, vv + 20, 30)], lod)
    _ = axis
    with pen.inked(darker(GOLD, 0.55, warm=0.6)):
        pen.outline(C, W_F, pieces=6, gap_p=0.15)
    # the deck mat's front edge (its thickness) where it starts, at the stern end
    if ua <= 650:
        edge = Pq((u0, vs[0], 30), (u0, vs[1], 30), (u0, vs[1], 0), (u0, vs[0], 0))
        E = pen.shape(edge, GOLD, W_F, jitter=0.5 * k)
        pen.split(E, Pq((u0, vs[0], 14), (u0, vs[1], 14), (u0, vs[1], -10), (u0, vs[0], -10)), VIOLET)
        for vv in np.arange(vs[0] + 40, vs[1], 90 * max(1, k * 0.5)):
            pen.line(ell(P(u0, vv, 16), 14 * k ** 0.6, 9 * k ** 0.6, 7, a0=200, a1=340, closed=False), W_X * 1.5,
                     taper=(0.3, 0.3))
    return C


def _log_tops(pen: Pen, lod: Lod, ua, ub, water_side=True):
    """The nine logs' cylinders between ua and ub, left (far) to right (near): gold with a violet groove
    shadow, bark streaks, grain ticks, knots; the starboard log's side face down into the water."""
    k = _mk(lod)
    logs = _logs()
    outs = []
    for i, (v, u0, u1) in enumerate(logs):
        a, b = max(ua, u0), min(ub, u1)
        if b <= a:
            continue
        pen.reseed("log", i, int(ua))
        Bd = log_band(v, a, b)
        if ub >= u1:  # rounded bow end
            cb = P(u1, v, -LOG_R)
            cap = ell(cb, LOG_R * 0.55, LOG_R, 16, rot=math.degrees(math.atan2(_UH[1], _UH[0])), a0=-90, a1=90,
                      closed=False)
            Bd = np.vstack([Bd[:1], cap[::-1] if np.linalg.norm(cap[0] - Bd[1]) > np.linalg.norm(cap[-1] - Bd[1])
                            else cap, Bd[3:]])
        C = blob(Bd, pen.rng, 1.5 * k, 2, 160)
        pen.flat(C, GOLD)
        ca = P(a, v, -LOG_R)
        cb = P(b, v, -LOG_R)
        # groove shadow (cast by the next log to the right) and, on the last log, the side face in shade
        s0 = -0.18 * LOG_R if i < N_LOGS - 1 else 0.28 * LOG_R
        pen.split(C, np.array([ca + _N * s0 - _UH * 400, cb + _N * s0 + _UH * 400, cb + _N * 3 * LOG_R + _UH * 400,
                               ca + _N * 3 * LOG_R - _UH * 400]), VIOLET)
        r = seeded("bark", i, int(ua))
        ang = math.degrees(math.atan2(_UH[1], _UH[0]))
        s_top = (s0 if i < N_LOGS - 1 else 0.28 * LOG_R)
        with pen.cv.clipped(path_d(C)):
            with pen.inked(WOOD_LINE):
                # long grain lines along the lit top of the log, 3-4 of them, in short pieces
                nl = 4 if lod.dens > 0.5 else 2
                offs = np.linspace(-0.88 * LOG_R, s_top - 0.12 * LOG_R, nl) + r.uniform(-6, 6, nl)
                grain_lines(pen, ca, cb, _N, offs, lod, rng=r)
                # knots: small eyes with the grain swirling round them; cracks
                for j in range(_n(int((b - a) / 380) + 1, lod)):
                    p = P(r.uniform(a, b), v, -LOG_R) - _N * r.uniform(0.3, 0.75) * LOG_R
                    pen.line(ell(p, 14 * k ** 0.6, 7 * k ** 0.6, 9, a0=0, a1=330, rot=ang, closed=False), W_T)
                    pen.line(ell(p, 28 * k ** 0.6, 13 * k ** 0.6, 9, a0=30, a1=300, rot=ang, closed=False), W_X * 1.4)
                    nail_dots(pen, p, lod, r=2.2)
                for j in range(_n(int((b - a) / 500) + 1, lod)):
                    kit.cracks(pen, P(r.uniform(a, b), v, -LOG_R) - _N * r.uniform(0.2, 0.7) * LOG_R,
                               ang + r.uniform(-10, 10), r.uniform(60, 140), W_X * 1.5, branches=1)
                grain_along(pen, offset_closed(C, 10 * k), ang, lod, int((b - a) / 70), knots=0)
            with pen.inked(WOOD_SHADE_LINE):  # one or two grain lines inside the groove shade too
                grain_lines(pen, ca, cb, _N, [s_top + 0.25 * LOG_R, s_top + 0.55 * LOG_R], lod, rng=r)
        with pen.inked(None if i == N_LOGS - 1 else darker(GOLD, 0.55, warm=0.6)):
            pen.outline(C, W_C, pieces=None, gap_p=0.12)
        outs.append(C)
        if i == N_LOGS - 1 and water_side:
            # water along the starboard side: the log sits deep, waterline ragged, foam lace
            rw = seeded("sidewater", int(ua))
            us = np.linspace(a, b, max(6, int((b - a) / 160)))
            wl = np.array([P(uu, v, -LOG_R) + _N * (0.45 + 0.12 * math.sin(uu / 210.0 + 1)) * LOG_R for uu in us])
            wl += rw.uniform(-6, 6, wl.shape) * k
            lo = wl[::-1] + _N * LOG_R * 2.2
            Wt = np.vstack([wl, lo])
            pen.flat(Wt, COBALT)
            pen.split(Wt, np.vstack([wl + _N * 40, lo]), DEEP, opacity=0.3)
            kit.dash_row(pen, wl + _N * 12, _n(int((b - a) / 50), lod) + 2, (10 * k, 24 * k), 8, W_T, jitter=6 * k,
                         color=CREAM, opacity=1.0)
            kit.dots(pen, np.vstack([wl + _N * 10, (wl + _N * 70)[::-1]]), _n(int((b - a) / 80), lod), r=(2 * k, 4 * k),
                     color=CREAM, min_dist=14 * k, opacity=1.0)
    return outs


def draw_a_stern(lod: Lod) -> Canvas:
    """z -20: the stern face of the raft (nine sawn log ends with rings, bark, checks, wet bands, rope
    bindings) and the front prong of the oar crutch."""
    k = _mk(lod)
    cv = _cv((-1300, -300, 2150, 1480), lod, 16)
    pen = SPen(cv, "A", "stern", lod.name, k=lod.k)
    for i, (v, u0, u1) in enumerate(_logs()):
        pen.reseed("end", i)
        c = P(u0, v, -LOG_R)
        end_grain(pen, c, LOG_R * 0.9, LOG_R, lod, rings=4 + i % 3, wet=0.38 + 0.06 * math.sin(i * 1.7))
        # three turns of rope bound round the log just behind its end (visible as bands on the face top)
        if i % 2 == 0:
            pen.reseed("bind", i)
            for t_ in range(3):
                cc = c + np.array([0, -LOG_R * 0.98 + t_ * 0.0]) + _UH * (30 + 30 * t_) * 0
            arc = ell(c, LOG_R * 0.98, LOG_R * 1.02, 12, a0=200, a1=340, closed=False) + [0, -4]
            rope_across(pen, arc, lod, width=26)
    # front prong of the oar crutch (the oar rests in the fork, between this prong and the back one)
    pen.reseed("crutch_front")
    prong = A((-628, 95), (-598, 60), (-578, -40), (-560, -125), (-536, -118), (-552, -30), (-570, 70), (-590, 120))
    C = pen.shape(prong, SKIN_SHADE, W_C, jitter=0.6 * k, pieces=2)
    pen.split(C, A((-640, -200), (-562, -200), (-585, 200), (-640, 200)), VIOLET)
    grain_along(pen, offset_closed(C, 5 * k), 75, lod, 8)
    for yy in (70, 96, 122):
        rope_across(pen, A((-708, yy + 6), (-650, yy + 14), (-584, yy)), lod, width=24)
    return cv


def draw_a_deck_near(lod: Lod) -> Canvas:
    """z 30: the stern third of the raft round the captain: log tops, the bamboo deck's front edge, the
    oar crutch post, a crate, a coil of rope, the cross lashing that hides the join to the far deck."""
    k = _mk(lod)
    cv = _cv((-1350, -260, 2900, 1420), lod, 16)
    pen = SPen(cv, "A", "deck_near", lod.name, k=lod.k)
    _log_tops(pen, lod, -100, U_JOIN + 60)
    pen.reseed("mats")
    _deck_mats(pen, lod, 0, U_JOIN + 60)
    # lashings: individual turns round each log near the stern, a cross lashing at the join
    for i, (v, u0, u1) in enumerate(_logs()):
        pen.reseed("wrap", i)
        wrap_turns(pen, v, u0 + 170, lod, turns=3, over_side=(i == N_LOGS - 1))
    pen.reseed("cross")
    for j, uu in enumerate((U_JOIN - 10, U_JOIN + 30)):
        pts = [P(uu, -20, 0)]
        for v in np.linspace(0, BEAM, 2 * N_LOGS + 1)[1:]:
            pts.append(P(uu, v, 34 + 10 * math.sin(v / 150)))
        pts.append(P(uu, BEAM + 15, -LOG_R * 0.9))
        rope_across(pen, np.array(pts), lod, width=40)
    # oar crutch post (back prong + post) standing on the stern
    pen.reseed("crutch")
    post = A((-690, 120), (-650, 70), (-605, 110), (-612, 400), (-598, 980), (-560, 1040), (-740, 1046), (-700, 980),
             (-690, 400))
    C = pen.shape(post, SKIN_SHADE, W_C, jitter=1.0 * k, pieces=4)
    pen.split(C, A((-760, 0), (-662, 0), (-668, 1100), (-760, 1100)), VIOLET)
    grain_along(pen, offset_closed(C, 8 * k), 92, lod, 40, knots=2)
    back = A((-700, 110), (-686, 70), (-704, -30), (-722, -122), (-746, -114), (-728, -30), (-712, 100))
    Cb = pen.shape(back, SKIN_SHADE, W_C, jitter=0.6 * k, pieces=2)
    pen.split(Cb, A((-780, -200), (-722, -200), (-708, 200), (-780, 200)), VIOLET)
    # a worn hollow in the crotch where the oar rubs, and the post's lashing to the deck
    pen.flat(ell((-652, 78), 34, 14, 12), DEEP)
    for yy in (880, 920, 960):
        rope_across(pen, A((-730, yy), (-650, yy + 12), (-570, yy)), lod, width=26)
    # crate (lit top and right face, violet left face), with plank seams and rope handle
    pen.reseed("crate")
    cu, cv_, s = 720.0, 2150.0, 420.0
    top = Pq((cu, cv_, 380), (cu + s, cv_, 380), (cu + s, cv_ + s, 380), (cu, cv_ + s, 380))
    front = Pq((cu, cv_, 30), (cu, cv_ + s, 30), (cu, cv_ + s, 380), (cu, cv_, 380))
    side = Pq((cu, cv_ + s, 30), (cu + s, cv_ + s, 30), (cu + s, cv_ + s, 380), (cu, cv_ + s, 380))
    shadow = Pq((cu - 40, cv_ - 260, 30), (cu + s, cv_ - 260, 30), (cu + s, cv_, 30), (cu, cv_, 30))
    pen.flat(blob(shadow, pen.rng, 3, 3), VIOLET, 0.75)
    Ct = pen.shape(top, GOLD, W_C, jitter=0.8 * k)
    Cf = pen.shape(front, GOLD, W_C, jitter=0.8 * k)
    pen.split(Cf, Pq((cu, cv_ - 100, 0), (cu, cv_ + s * 0.45, 0), (cu, cv_ + s * 0.2, 500), (cu, cv_ - 100, 500)),
              VIOLET)
    Cs = pen.shape(side, GOLD, W_C, jitter=0.8 * k)
    pen.split(Cs, Pq((cu - 20, cv_ + s, 330), (cu + s + 20, cv_ + s, 330), (cu + s + 20, cv_ + s, 400),
                     (cu - 20, cv_ + s, 400)), VIOLET, opacity=0.8)
    for hh in (150, 260):
        kit.plank_seam(pen, P(cu, cv_ + 10, hh), P(cu, cv_ + s - 10, hh), W_F)
        kit.plank_seam(pen, P(cu + 10, cv_ + s, hh), P(cu + s - 10, cv_ + s, hh), W_F)
    with pen.inked(WOOD_LINE):  # grain: 2-3 long thin lines per plank, nail heads at the plank ends
        r = seeded("crate_grain")
        for (h0_, h1_) in ((40, 150), (150, 260), (260, 370)):
            for q in range(int(r.integers(2, 4))):
                hh = lerp(h0_, h1_, (q + 1) / 4)
                grain_lines(pen, P(cu, cv_ + 15, hh), P(cu, cv_ + s - 15, hh), np.zeros(2), [0.0], lod, rng=r,
                            piece=(40, 110), gap=(10, 30))
                grain_lines(pen, P(cu + 15, cv_ + s, hh), P(cu + s - 15, cv_ + s, hh), np.zeros(2), [0.0], lod, rng=r,
                            piece=(40, 110), gap=(10, 30))
            nail_dots(pen, [P(cu, cv_ + 25, h0_ + 25), P(cu, cv_ + s - 25, h0_ + 25), P(cu + 25, cv_ + s, h0_ + 25),
                            P(cu + s - 25, cv_ + s, h0_ + 25)], lod)
        for q in range(4):
            uu = cu + s * (q + 0.5) / 4
            grain_lines(pen, P(uu, cv_ + 10, 380), P(uu, cv_ + s - 10, 380), np.zeros(2), [0.0], lod, rng=r)
    pen.line(np.array([P(cu + s * 0.3, cv_ + s, 250), P(cu + s * 0.5, cv_ + s, 200) + [0, 18], P(cu + s * 0.7, cv_ + s, 250)]),
             W_C, taper=(0.2, 0.2))
    # coil of rope on the deck
    pen.reseed("coil")
    cc = P(900, 1500, 40)
    for j in range(5):
        rr = 150 - j * 24
        rope_across(pen, ell(cc + [j * 3, -j * 6], rr * 1.25, rr * 0.55, 30, a0=0, a1=330, closed=False), lod,
                    width=24)
    rope_across(pen, np.array([cc + [150, 10], cc + [260, 40], cc + [330, 20]]), lod, width=24)
    # gourd of water lashed by the crate
    pen.reseed("gourd")
    g = P(980, 2700, 40)
    G = pen.shape(np.vstack([ell(g + [0, -90], 80, 85, 18)[:10], ell(g + [0, -220], 40, 48, 12)[5:12]]), SKIN, W_C,
                  jitter=0.8 * k)
    pen.split(G, np.array([g + [-200, -400], g + [-20, -400], g + [10, 50], g + [-200, 50]]), SKIN_SHADE)
    pen.flat(ell(g + [30, -130], 12, 22, 10), SKIN_LIGHT)
    return cv


def _cabin(pen: Pen, lod: Lod):
    """The bamboo cabin with a thatched roof: aft gable wall with a doorway, woven starboard wall, two
    roof slopes of banana-leaf thatch; a cast shadow on the deck to the left."""
    k = _mk(lod)
    ua, ub = U_CABIN
    va, vb = V_CABIN
    hw, hr = 1400.0, 2150.0
    vr = (va + vb) / 2
    ov = 190.0
    pen.tint = WOOD_LINE
    # cast shadow on the deck (sun high on the right): a hard-edged violet parallelogram to the left
    sh = Pq((ua - 60, va, 32), (ub, va, 32), (ub - 300, va - 900, 32), (ua - 200, va - 700, 32))
    pen.flat(blob(sh, pen.rng, 4 * k, 4, 200), VIOLET, 0.7)
    # starboard wall (lit): woven matting
    sw = Pq((ua, vb, 0), (ub, vb, 0), (ub, vb, hw), (ua, vb, hw))
    Cs = pen.shape(sw, GOLD, W_C, jitter=1.0 * k, pieces=4)
    pen.split(Cs, Pq((ua - 50, vb, hw - 260), (ub + 50, vb, hw - 420), (ub + 50, vb, hw + 50), (ua - 50, vb, hw + 50)),
              VIOLET)
    kit.weave(pen, offset_closed(Cs, 10 * k), step=34 * max(1, k * 0.6), angle=-36, w=W_X * 1.4, length=10 * k ** 0.7,
              keep=0.6 if lod.dens > 0.5 else 0.25)
    for uu in np.linspace(ua + 300, ub - 200, 3):  # wall posts
        pst = Pq((uu, vb + 5, 0), (uu + 70, vb + 5, 0), (uu + 70, vb + 5, hw), (uu, vb + 5, hw))
        Cp = pen.shape(pst, GOLD, W_F, jitter=0.6 * k)
        pen.split(Cp, Pq((uu, vb + 5, -50), (uu + 25, vb + 5, -50), (uu + 25, vb + 5, hw + 50), (uu, vb + 5, hw + 50)),
                  VIOLET)
        for hh in np.linspace(200, hw - 100, 4):
            pen.line(Pq((uu, vb + 5, hh), (uu + 70, vb + 5, hh + 5)), W_X * 1.4, taper=(0.3, 0.3))
    # aft gable wall: vertical bamboo canes with nodes
    gw = Pq((ua, va, 0), (ua, vb, 0), (ua, vb, hw), (ua, vr, hr - 80), (ua, va, hw))
    Cg = pen.shape(gw, GOLD, W_C, jitter=1.0 * k, pieces=4)
    pen.split(Cg, Pq((ua, va - 50, -40), (ua, va + 330, -40), (ua, va + 120, hr), (ua, va - 50, hr)), VIOLET)
    r = seeded("canes", lod.name)
    step = 78 * max(1.0, k * 0.5)
    for vv in np.arange(va + step, vb - 20, step):
        htop = hw + (hr - 80 - hw) * (1 - abs(vv - vr) / (vb - vr))
        nseg = 3
        for s_ in range(nseg):
            h0 = htop * s_ / nseg + r.uniform(15, 40)
            h1 = htop * (s_ + 1) / nseg - r.uniform(15, 40)
            pen.line(Pq((ua, vv, h0), (ua, vv + r.uniform(-3, 3), (h0 + h1) / 2), (ua, vv, h1)), W_T, taper=(0.2, 0.2))
            if lod.dens > 0.5:  # grain inside each cane: a thin broken line, and a peg dot at the joint
                grain_lines(pen, P(ua, vv - step * 0.5, h0 + 20), P(ua, vv - step * 0.5, h1 - 20), np.zeros(2), [0.0],
                            lod, rng=r, piece=(60, 160), gap=(20, 50), w=W_X * 1.3)
                nail_dots(pen, P(ua, vv - step * 0.5, h1 + 12), lod, r=2.2)
            hn = h1 + 20
            pen.line(Pq((ua, vv - step * 0.85, hn), (ua, vv - step * 0.4, hn + 6), (ua, vv - 4, hn)), W_X * 1.4,
                     taper=(0.4, 0.4))
    # doorway: dark, with a rolled mat hanging at the top
    d0, d1 = vr - 330, vr + 270
    door = Pq((ua, d0, 0), (ua, d1, 0), (ua, d1, 1050), (ua, d0, 1050))
    with pen.inked(None):
        Cd = pen.shape(door, DEEP, W_C, jitter=1.2 * k, pieces=3)
    pen.split(Cd, Pq((ua, d0 + 300, -20), (ua, d1 + 20, -20), (ua, d1 + 20, 1100), (ua, d0 + 120, 1100)), VIOLET,
              opacity=0.5)
    mat = Pq((ua, d0 - 30, 1080), (ua, d1 + 30, 1080), (ua, d1 + 30, 940), (ua, d0 - 30, 960))
    Cm = pen.shape(mat, CREAM, W_C, jitter=1.0 * k)
    pen.split(Cm, Pq((ua, d0 - 60, 900), (ua, d1 + 60, 900), (ua, d1 + 60, 1000), (ua, d0 - 60, 1010)), LILAC)
    kit.weave(pen, Cm, step=24 * max(1, k * 0.6), angle=0, w=W_X * 1.3, length=8 * k ** 0.7, keep=0.7)
    # roof: banana-leaf thatch on a gable. Port slope in shade (violet), starboard slope lit (gold);
    # straw rows as staggered dash rows, a hanging fringe along the eaves, the thatch's cut thickness at the gable.
    eh = hw - 90
    ridge_a, ridge_b = (ua - 170, vr, hr), (ub + 170, vr, hr)
    pe_a, pe_b = (ua - 190, va - ov, eh), (ub + 190, va - ov, eh)
    se_a, se_b = (ua - 190, vb + ov, eh), (ub + 190, vb + ov, eh)
    pen.tint = THATCH_LINE
    for nm, (ea, eb), base, row_col in (("port", (pe_a, pe_b), VIOLET, GOLD), ("stbd", (se_a, se_b), GOLD, SKIN_SHADE)):
        pen.reseed("roof", nm)
        poly = Pq(ridge_a, ridge_b, eb, ea)
        C = blob(poly, pen.rng, 1.5 * k, 3, 200)
        pen.flat(C, base)
        if nm == "stbd":  # the lower part of the lit slope turns away: a hard band of skin shade
            pen.split(C, Pq((ua - 400, lerp(vr, vb + ov, 0.72), lerp(hr, eh, 0.72)),
                            (ub + 400, lerp(vr, vb + ov, 0.62), lerp(hr, eh, 0.62)), (ub + 400, vb + 600, eh - 400),
                            (ua - 400, vb + 600, eh - 400)), SKIN_SHADE, opacity=0.5)
        else:  # sun catches the top of the shaded slope near the ridge
            pen.split(C, Pq((ua - 400, vr + 50, hr + 50), (ub + 400, vr + 50, hr + 50),
                            (ub + 400, lerp(vr, va - ov, 0.22), lerp(hr, eh, 0.22)),
                            (ua - 400, lerp(vr, va - ov, 0.3), lerp(hr, eh, 0.3))), GOLD, opacity=0.9)
        rows = max(3, int(7 * max(0.45, lod.dens)))
        for j in range(1, rows + 1):
            f_ = (j - 0.3) / rows
            v_ = lerp(vr, ea[1], f_)
            hh = lerp(hr, eh, f_)
            r_ = seeded("rows", nm, j)
            ofs = r_.uniform(0, 120)
            path = Pq((ua - 120 + ofs, v_, hh), (ub + 120, v_, hh))
            kit.dash_row(pen, path, int((ub - ua) / 50 * max(lod.dens, 0.3)), (18 * k ** 0.7, 34 * k ** 0.7),
                         80 if nm == "stbd" else 100, W_T, jitter=5 * k, color=row_col if j % 2 else None,
                         opacity=1.0 if j % 2 else None)
        pen.outline(C, W_C, pieces=5, gap_p=0.1)
        # eave fringe: straw ends hanging past the eave
        eave = Pq(ea, eb)
        kit.dash_row(pen, eave, int((ub - ua) / 26 * max(lod.dens, 0.35)), (24 * k ** 0.7, 46 * k ** 0.7), 88 if nm == "port"
                     else 95, W_T, jitter=4 * k, along=0.1, color=base if False else None)
    # thatch thickness at the aft gable: a lit gold band under both roof edges, straw ends as ticks
    pen.reseed("gable_thatch")
    th = 210.0
    for (e,) in ((pe_a,), (se_a,)):
        top = Pq(ridge_a, e)
        bot = top + np.array([0, th])
        bandp = np.vstack([top, bot[::-1]])
        Cb = pen.shape(bandp, GOLD, W_F, jitter=1.0 * k, pieces=2)
        pen.split(Cb, np.vstack([top + [0, th * 0.55], bot[::-1] + [0, 40]]), SKIN_SHADE, opacity=0.6)
        for q in np.linspace(0.04, 0.96, max(6, int(26 * max(lod.dens, 0.3)))):
            p = lerp(top[0], top[1], q) + [0, th * 0.5]
            tick_at(pen, p, 90 + seeded("st", q).uniform(-10, 10), th * 0.7, W_X * 1.5, 0.1)
    # shadow of the overhang on the gable wall: a hard violet wedge under the thatch band
    pen.split(Cg, Pq((ua, va - 50, hw - 330), (ua, vr, hr - 80 - 330), (ua, vb + 50, hw - 420), (ua, vb + 50, hr + 200),
                     (ua, va - 50, hr + 200)), VIOLET)
    # ridge pole end poking out, lashed
    rp = P(*ridge_a)
    pen.shape(ell(rp, 34, 30, 12), SKIN_SHADE, W_C, jitter=0.5)
    pen.flat(ell(rp + [4, -3], 18, 16, 10), CREAM)
    return dict(lantern=P(ua - 140, va + 320, hw - 120), fish=P(ua - 140, vb - 240, hw - 140))


def _mast_legs(pen: Pen, lod: Lod, hmax=None):
    """The two-legged mast (an A-frame of hardwood poles) with grain, lashings at the head and feet."""
    k = _mk(lod)
    feet = ((U_MAST, 260.0), (U_MAST, BEAM - 260.0))
    apex = (U_MAST + 40, BEAM / 2, 6600.0)
    outs = []
    for j, (uu, vv) in enumerate(feet):
        pen.reseed("leg", j)
        a = P(uu, vv, 0)
        b = P(*apex)
        if hmax is not None:
            b = lerp(a, b, hmax / apex[2])
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]])
        r0, r1 = 62.0, 44.0
        poly = np.array([a - n * r0, lerp(a, b, 0.5) - n * (r0 + r1) / 2 * 1.04, b - n * r1, b + n * r1,
                         lerp(a, b, 0.5) + n * (r0 + r1) / 2 * 1.04, a + n * r0])
        C = pen.shape(poly, SKIN_SHADE, W_C, jitter=1.2 * k, pieces=None)
        side = -1 if n[0] > 0 else 1  # shade on the left of each pole
        pen.split(C, np.array([a + n * side * 6, b + n * side * 4, b + n * side * 200, a + n * side * 200]), VIOLET)
        with pen.inked(MAST_LINE):
            grain_lines(pen, a, b, n, [-r0 * 0.5, -r0 * 0.1, r0 * 0.3], lod, piece=(80, 220), gap=(20, 60))
            grain_along(pen, offset_closed(C, 8 * k), math.degrees(math.atan2(d[1], d[0])), lod,
                        int(np.linalg.norm(b - a) / 60), knots=3)
        # foot block lashed to the deck
        fb = np.array([a + n * 110 + d * -30, a - n * 110 + d * -30, a - n * 90 + d * 120, a + n * 90 + d * 120])
        Cf = pen.shape(fb, GOLD, W_C, jitter=1.0 * k)
        pen.split(Cf, np.array([a + d * 40 - n * 200, a + d * 40 + n * 200, a + d * 200 + n * 200,
                                a + d * 200 - n * 200]), VIOLET)
        for t_ in range(4):
            q = a + d * (40 + t_ * 24)
            rope_across(pen, np.array([q - n * 70, q + d * 6, q + n * 70]), lod, width=24)
        outs.append((a, b, n, d))
    return outs, apex


def draw_a_deck_far(lod: Lod) -> Canvas:
    """z 170: the forward two-thirds of the deck and logs, the water along the starboard side, the feet of
    the mast's lashing blocks (the legs themselves are on the mast layer)."""
    k = _mk(lod)
    cv = _cv((-700, -800, 4300, 1250), lod, 16)
    pen = SPen(cv, "A", "deck_far", lod.name, k=lod.k)
    _log_tops(pen, lod, U_JOIN - 150, 7000)
    pen.reseed("mats")
    _deck_mats(pen, lod, U_JOIN - 150, 5700)
    # forward lashings across the deck and a second crossbeam rope
    for j, uu in enumerate((3000.0, 5200.0)):
        pen.reseed("fwdlash", j)
        pts = [P(uu, -20, 0)] + [P(uu, v, 34 + 10 * math.sin(v / 150)) for v in np.linspace(0, BEAM, 2 * N_LOGS + 1)[1:]]
        pts.append(P(uu, BEAM + 15, -LOG_R * 0.9))
        rope_across(pen, np.array(pts), lod, width=34)
    # bananas and a coconut pile near the bow (life on deck)
    pen.reseed("bow_stuff")
    c = P(5000, 1100, 40)
    for j in range(6):
        p = c + np.array([j * 46 - 110, -(j % 2) * 30])
        Cn = pen.shape(ell(p, 44, 40, 14), SKIN_SHADE, W_C, jitter=0.8 * k)
        pen.split(Cn, ell(p + [-20, 14], 40, 36, 14), VIOLET)
        pen.flat(ell(p + [10, -12], 7, 6, 8), INK)
    return cv


def draw_a_cabin(lod: Lod) -> Canvas:
    """z 120: the bamboo cabin with its thatched roof and its shadow on the deck."""
    cv = _cv((-700, -2200, 2900, 900), lod, 16)
    pen = SPen(cv, "A", "cabin", lod.name, k=lod.k)
    _cabin(pen, lod)
    return cv


def draw_a_mast(lod: Lod) -> Canvas:
    """z 150: the A-frame mast, its head lashing, shrouds to both sides and the sheets from the sail."""
    k = _mk(lod)
    cv = _cv((-300, -6900, 3600, 450), lod, 16, ppu=lod.ppu * 0.75)
    pen = SPen(cv, "A", "mast", lod.name, k=lod.k)
    legs, apex = _mast_legs(pen, lod)
    ap = P(*apex)
    pen.reseed("head")
    for t_ in range(6):  # head lashing: rope turns where the legs cross
        q = ap + np.array([0, 60 + t_ * 26])
        rope_across(pen, np.array([q - [80, 10], q + [0, 8], q + [80, -10]]), lod, width=26)
    # shrouds (to both sides, a little aft) and halyard block
    pen.reseed("shrouds")
    for vv in (-30.0, BEAM + 30.0):
        foot = P(U_MAST - 300, vv, -40)
        top = ap + np.array([0, 40])
        sag = lerp(top, foot, 0.5) + np.array([-20, 0])
        pen.line(np.array([top, sag, foot]), W_F, taper=(0.05, 0.05))
        pen.line(np.array([top, sag, foot]) + [4, 2], W_X, taper=(0.1, 0.1))
        # deadeye lashing at the foot
        pen.shape(ell(foot, 26, 32, 10), SKIN_SHADE, W_F, jitter=0.4)
    # sheets from the sail's lower corners down to the deck aft of the mast
    for (va, vf) in ((-450.0, 100.0), (BEAM + 450.0, BEAM - 100.0)):
        top = P(U_SAIL, va, 1000)
        foot = P(U_MAST - 650, vf, 20)
        sag = lerp(top, foot, 0.5) + np.array([0, 60])
        pen.line(np.array([top, sag, foot]), W_F, taper=(0.05, 0.05))
    # pennant at the masthead (wind from astern blows it forward/right)
    pen.reseed("pennant")
    pt = ap + np.array([0, -10])
    fl = np.array([pt, pt + [300, -60], pt + [560, 10], pt + [300, 40], pt + [0, 80]])
    Cp = pen.shape(fl, SKIN_SHADE, W_F, jitter=2)
    pen.split(Cp, np.array([pt + [-10, 30], pt + [600, -20], pt + [600, 120], pt + [-10, 120]]), VIOLET)
    return cv


def _sail_pt(v, h, belly=700.0, bow=None):
    """A point on the bellied sail: the cloth is pushed forward (+u) most in the middle, and (drawing licence)
    bowed sideways on screen so the vertical seams read as long curves round the belly."""
    s = (v - (-500)) / (BEAM + 1000)
    t = (h - 1000) / 4950
    e = math.sin(math.pi * np.clip(s, 0, 1)) * math.sin(math.pi * np.clip(t * 0.85 + 0.12, 0, 1))
    b = belly * e
    bow = belly * 0.5 if bow is None else bow
    q = P(U_SAIL + b, v, h)
    return q + np.array([1.0, 0.12]) * bow * math.sin(math.pi * np.clip(s, 0, 1)) ** 0.7 * \
        math.sin(math.pi * np.clip(t, 0, 1)) * (1.0 - 0.6 * s)


def draw_a_sail(lod: Lod, breath: int = 0) -> Canvas:
    """z 280: the big cream square sail on its yard: seams with stitch rows, patches, reef ticks, bolt
    rope edges, a wind belly in two flat tones split by a hard curve. breath 0/1 = two belly states."""
    k = _mk(lod)
    belly = 760.0 if breath == 0 else 880.0
    cv = _cv((-900, -6500, 4300, -300), lod, 16, ppu=lod.ppu * 0.7)
    pen = SPen(cv, "A", "sail", lod.name, k=lod.k)
    pen.tint = CLOTH_LINE
    va, vb, h0, h1 = -500.0, BEAM + 500.0, 1000.0, 5950.0
    ns = 24

    def edge_v(v, h, n=ns):
        return np.array([_sail_pt(vv, hh, belly) for vv, hh in zip(np.atleast_1d(v) * np.ones(n), np.atleast_1d(h) * np.ones(n))])

    top = np.array([_sail_pt(v, h1, belly) for v in np.linspace(va, vb, ns)])
    right = np.array([_sail_pt(vb - 60 * math.sin(math.pi * t_), h, belly) for t_, h in
                      zip(np.linspace(0, 1, ns), np.linspace(h1, h0, ns))])
    bot = np.array([_sail_pt(v, h0 + 260 * math.sin(math.pi * (v - va) / (vb - va)), belly) for v in np.linspace(vb, va, ns)])
    left = np.array([_sail_pt(va + 60 * math.sin(math.pi * t_), h, belly) for t_, h in
                     zip(np.linspace(0, 1, ns), np.linspace(h0, h1, ns))])
    outline = np.vstack([top, right[1:], bot[1:], left[1:-1]])
    pen.reseed("cloth")
    C = blob(outline, pen.rng, 2.0 * k, 3, 300)
    pen.flat(C, CREAM)
    # designed shade: a crescent down the luff (left), its edge a long curve that follows the belly, and a
    # pocket under the yard whose lower edge sags in scallops between the yard lashings (slack cloth)
    cutvh = [(1500, h1 + 300), (1050, 5000), (650, 4000), (520, 3000), (700, 2000), (1200, h0 + 150), (1500, h0 - 400)]
    cut = np.array([_sail_pt(v, h, belly) for v, h in cutvh])
    cut = catmull_rom(cut, False, 30)
    far_left = np.array([_sail_pt(va - 700, h0 - 500, belly), _sail_pt(va - 700, h1 + 400, belly)])
    pen.split(C, np.vstack([cut, far_left]), LILAC)
    lash = np.linspace(va, vb, 11)
    pocket = [_sail_pt(va - 200, h1 + 300, belly)]
    for j in range(len(lash) - 1):
        for u_ in np.linspace(0, 1, 7)[:-1]:
            vv = lerp(lash[j], lash[j + 1], u_)
            sag = 150 + 210 * math.sin(math.pi * u_) * (0.8 + 0.4 * ((j * 37) % 5) / 5)
            pocket.append(_sail_pt(vv, h1 - sag, belly))
    pocket += [_sail_pt(vb + 200, h1 - 150, belly), _sail_pt(vb + 200, h1 + 300, belly)]
    pen.split(C, np.array(pocket), LILAC)
    pen.split(C, np.array(pocket) + [0, -110], VIOLET, opacity=0.3)
    # panel seams: long curves round the belly, each in two or three long tapered pieces, stitch rows beside
    for j, vv in enumerate(np.linspace(va, vb, 9)[1:-1]):
        pen.reseed("seam", j)
        hs = np.linspace(h1 - 60, h0 + 60 + 230 * math.sin(math.pi * (vv - va) / (vb - va)), 16)
        line = np.array([_sail_pt(vv + 10 * math.sin(h / 700 + j), h, belly) for h in hs])
        pen.broken(line, W_F, pieces=3, gap=0.03)
        if lod.dens > 0.5:
            kit.dash_row(pen, line + [-16, 0], 40, (6, 10), 70, W_X * 1.2, jitter=1.5)
    # folds: tension folds fanning down from the yard lashings, strain folds running in from the two clews,
    # slack folds lying along the foot
    for j, vv in enumerate(lash[1:-1]):
        pen.reseed("yfold", j)
        if pen.rng.uniform() < 0.35:
            continue
        hh = pen.rng.uniform(500, 1000)
        dv = pen.rng.uniform(-120, 120)
        fold = np.array([_sail_pt(vv, h1 - 40, belly), _sail_pt(vv + dv * 0.5, h1 - hh * 0.5, belly),
                         _sail_pt(vv + dv, h1 - hh, belly)])
        pen.line(fold, W_T * 1.2, taper=(0.15, 0.85))
    for side, (cvv, cdir) in enumerate(((va + 40, 1), (vb - 40, -1))):
        for j in range(2):
            pen.reseed("cfold", side, j)
            ln = pen.rng.uniform(700, 1200)
            ang = 0.45 + 0.4 * j
            pts = []
            for u_ in (0.12, 0.45, 0.75, 1.0):
                bend = 180 * math.sin(math.pi * u_) * (1 if j else -1)
                pts.append(_sail_pt(cvv + cdir * (ln * u_ * math.cos(ang) + bend * 0.3), h0 + 80 + ln * u_ * math.sin(ang)
                                    + bend, belly))
            pen.line(np.array(pts), W_T * 1.2, taper=(0.15, 0.9))
    for j in range(3):
        pen.reseed("ffold", j)
        v0 = pen.rng.uniform(va + 300, (va + vb) / 2)
        v1 = v0 + pen.rng.uniform(900, 1800)
        hh = h0 + 200 + 130 * j + 230 * math.sin(math.pi * ((v0 + v1) / 2 - va) / (vb - va))
        foldp = np.array([_sail_pt(vv, hh + 40 * math.sin(math.pi * (vv - v0) / (v1 - v0)), belly)
                          for vv in np.linspace(v0, v1, 8)])
        pen.broken(foldp, W_T * 1.1, pieces=2, gap=0.08)
    # patches: stitched squares in a different cream / gold tone
    for j, (pv, ph, pw, phh, col) in enumerate(((300, 2400, 420, 520, GOLD), (2300, 3900, 380, 300, CREAM),
                                                (1500, 1500, 300, 260, CREAM))):
        pen.reseed("patch", j)
        Pp = np.array([_sail_pt(pv, ph, belly), _sail_pt(pv + pw, ph + 30, belly), _sail_pt(pv + pw + 10, ph - phh, belly),
                       _sail_pt(pv - 10, ph - phh - 20, belly)])
        Cp = pen.shape(Pp, col, W_F, jitter=1.0 * k)
        if col != CREAM:
            pen.split(Cp, Pp + [-900, 0], LILAC, opacity=0.6) if pv < 900 else None
        kit.dash_row(pen, np.vstack([offset_closed(Cp, 14 * k)[::3], offset_closed(Cp, 14 * k)[:1]]),
                     int(30 * max(lod.dens, 0.3)), (6 * k ** 0.7, 11 * k ** 0.7), 80, W_X * 1.3, jitter=1)
    # cloth texture: a loose scatter of weave ticks and a few weather stains, never a flat empty field
    kit.weave(pen, offset_closed(C, 40 * k), step=70 * k ** 0.7, angle=-8, w=W_X * 1.3, length=10 * k ** 0.7,
              keep=0.16 if lod.dens > 0.5 else 0.08)
    for j in range(_n(9, lod) + 1):
        pen.reseed("stain", j)
        c_ = _sail_pt(pen.rng.uniform(va + 300, vb - 300), pen.rng.uniform(h0 + 500, h1 - 700), belly)
        pen.flat(blob(ell(c_, pen.rng.uniform(40, 110), pen.rng.uniform(20, 50), 12), pen.rng, 4, 3), LILAC, 0.6)
    # reef points: short tie ticks in a row under the yard
    hr_ = h1 - 600
    for j, vv in enumerate(np.linspace(va + 150, vb - 150, _n(22, lod) + 2)):
        p = _sail_pt(vv, hr_, belly)
        pen.reseed("reef", j)
        pen.line(np.array([p + [0, -14], p + [4, 6], p + [-3, 30]]), W_T, taper=(0.2, 0.6))
    # bolt rope along the edges
    pen.outline(C, W_C, pieces=8, gap_p=0.08)
    kit.dash_row(pen, np.vstack([right, bot]), _n(80, lod), (8 * k ** 0.7, 14 * k ** 0.7), 50, W_X * 1.3, jitter=2,
                 along=0.0)
    # the yard across the top, with lashings
    pen.tint = MAST_LINE
    pen.reseed("yard")
    ya, yb = _sail_pt(va - 250, h1 + 40, 0), _sail_pt(vb + 250, h1 + 40, 0)
    ya, yb = P(U_SAIL, va - 250, h1 + 40), P(U_SAIL, vb + 250, h1 + 40)
    d = (yb - ya) / np.linalg.norm(yb - ya)
    n = np.array([-d[1], d[0]])
    Y = pen.shape(np.array([ya - n * 38, lerp(ya, yb, 0.5) - n * 46, yb - n * 34, yb + n * 34, lerp(ya, yb, 0.5) + n * 46,
                            ya + n * 38]), SKIN_SHADE, W_C, jitter=1.0 * k)
    pen.split(Y, np.array([ya + n * 6, yb + n * 6, yb + n * 100, ya + n * 100]), VIOLET)
    grain_along(pen, offset_closed(Y, 6 * k), math.degrees(math.atan2(d[1], d[0])), lod, 60)
    for j, vv in enumerate(np.linspace(va, vb, 11)):
        p = P(U_SAIL, vv, h1 + 40)
        pen.reseed("ylash", j)
        with pen.inked(None):
            rope_across(pen, np.array([p - n * 60 - d * 10, p + d * 4, p + n * 60 + d * 10]), lod, width=20)
    return cv


def draw_a_far_sea(lod: Lod = FAR) -> Canvas:
    """z 9000: the open sea from the horizon down: a pale haze line at the horizon, rows of distant wave
    dashes getting denser and smaller toward it, a glitter path under the sun."""
    hy = _horizon_y()
    x0, x1 = -9000.0, 13000.0
    y1 = hy + 26000.0
    ppu = 0.2
    cv = Canvas((x0, hy - 60, x1, y1), scale=ppu, pad=0)
    pen = SPen(cv, "A", "farsea", k=6.0)
    pen.flat(A((x0 - 10, hy), (x1 + 10, hy), (x1 + 10, y1 + 10), (x0 - 10, y1 + 10)), COBALT)
    # haze band just under the horizon (flat sky-blue, two hard steps)
    pen.flat(A((x0, hy), (x1, hy), (x1, hy + 140), (x0, hy + 160)), SKY, 0.55)
    pen.flat(A((x0, hy + 140), (x1, hy + 160), (x1, hy + 380), (x0, hy + 360)), SKY, 0.22)
    r = seeded("farsea2")
    for i in range(170):  # clusters of distant swell lines: a few dashes in a loose row, smaller toward the horizon
        u = r.uniform() ** 1.8
        y0 = hy + 90 + u * 9000
        xc = r.uniform(x0, x1)
        n = int(r.integers(2, 6))
        for j in range(n):
            ln = (60 + 380 * u) * r.uniform(0.5, 1.2)
            x = xc + j * ln * r.uniform(0.9, 1.6)
            y = y0 + r.uniform(-1, 1) * (8 + 60 * u)
            col = SKY if r.uniform() < 0.75 else DEEP
            pen.line([[x - ln / 2, y], [x, y - ln * 0.04], [x + ln / 2, y]], (3.5 + 10 * u) / 6.0, color=col,
                     opacity=1.0 if col != DEEP else 0.55, taper=(0.45, 0.45))
    for i in range(160):  # big trough shapes lower down
        y = hy + 2500 + r.uniform() * 20000
        x = r.uniform(x0, x1)
        wd = r.uniform(800, 2600)
        pen.flat(blob(A((x - wd, y), (x, y - wd * 0.1), (x + wd, y), (x, y + wd * 0.12)), r, 30, 200, 2000), DEEP, 0.18)
    return cv


def draw_a_sky(lod: Lod = FAR) -> Canvas:
    """z 30000: flat pale sky (no gradient), a few faint high wisps."""
    hy = _horizon_y()
    x0, x1, y0 = -30000.0, 34000.0, -60000.0
    cv = Canvas((x0, y0, x1, hy + 1500), scale=0.03, pad=0)
    pen = SPen(cv, "A", "sky", k=40.0)
    pen.flat(A((x0 - 10, y0 - 10), (x1 + 10, y0 - 10), (x1 + 10, hy + 1510), (x0 - 10, hy + 1510)), SKY)
    r = seeded("wisps")
    for i in range(40):
        x = r.uniform(x0, x1)
        y = hy - 2000 - r.uniform() * 30000
        ln = r.uniform(3000, 9000)
        pen.line([[x - ln / 2, y], [x, y - ln * 0.05], [x + ln / 2, y + ln * 0.02]], 2.0, color=CREAM, opacity=0.8,
                 taper=(0.5, 0.5))
    return cv


@lru_cache(maxsize=None)
def _sun_pos():
    return world_at(0.80 * WIDTH, 0.055 * HEIGHT, Z_A["sun"], A_WIDE_REF)


# ---------------------------------------------------------------------- Set A sea bands

CLOSE_BAND_ZMAX = 8000.0


@lru_cache(maxsize=None)
def _a_band_specs(lod_close: bool) -> tuple:
    """Swell bands behind (z > 0) and in front of (z < 0) the raft. Each band's crest is solved so that
    at the 'vast' wide reference camera the bands step evenly from the raft to the horizon."""
    ref = A_WIDE_REF
    far = [  # (z, target screen y at the vast wide, amp, swells per tile, tile W): irregular steps
        (7000, 0.213, 90, 5, 28000), (4800, 0.229, 120, 4, 25000), (3500, 0.252, 160, 5, 22000),
        (2600, 0.276, 210, 4, 20000), (1900, 0.309, 260, 4, 18000), (1400, 0.338, 300, 3, 16000),
        (1050, 0.377, 330, 4, 15000), (800, 0.412, 360, 3, 14000), (600, 0.462, 380, 3, 13000),
        (460, 0.497, 380, 3, 12500), (380, 0.535, 380, 3, 12000),
    ]
    near = [  # in front of the raft: crests in the rest view (hull in the water) and on down
        (-60, None, 1255.0, 170, 4, 9000), (-120, None, 1950.0, 300, 3, 9500), (-180, None, 2800.0, 380, 4, 10000),
        (-250, None, 3900.0, 450, 3, 12000), (-330, None, 5400.0, 520, 3, 13000), (-430, None, 7600.0, 600, 3, 14000),
    ]
    specs = []
    for i, (z, sy, amp, sws, W) in enumerate(far):
        sy = 0.15 + (sy - 0.19) * (0.62 - 0.15) / (0.535 - 0.19)
        cy = _y_for_screen(z, sy * HEIGHT, ref)
        specs.append((z, cy, amp, sws, W))
    for z, _, cy, amp, sws, W in near:
        specs.append((z, cy, amp, sws, W))
    out = []
    for i, (z, cy, amp, sws, W) in enumerate(specs):
        # strip height: down to a little below the next nearer band's crest in the reference wide
        nxt = specs[i + 1] if i + 1 < len(specs) else None
        if nxt is not None:
            sy_next = screen_of(0, nxt[1], nxt[0], ref)[1]
            y_at = _y_for_screen(z, sy_next + 0.04 * HEIGHT, ref)
            H = max(600.0, y_at - cy) * 1.6
        else:
            H = 9000.0
        if lod_close:
            if z > CLOSE_BAND_ZMAX:
                continue
            if z <= 1400:
                kc = 1.0 if z <= 460 else (0.85 if z <= 800 else 0.7)
                lod = Lod("bclose2", kc, 0.9, 0.5)
            else:  # far swells seen in the mid shots: marks a little bigger, raster lighter
                lod = Lod("bmid", 1.6 + z / 7000.0, 0.8, 0.3)
            H = min(H, 2600.0) if z > 0 else H
        else:
            # far LOD: line width chosen in screen px at the wide reference, falling off toward the horizon
            mref = layer_scale(z, ref.zoom)
            depth = min(1.0, max(0.0, (z - 380.0) / 6600.0)) ** 0.5 if z > 0 else 0.0
            px = 2.6 - 1.5 * depth
            kf = max(2.0, px / (mref * W_T))
            lod = Lod("bfar2" if z <= 380 else "bwide2", kf, 0.55 - 0.3 * depth, 0.16 if z <= 380 else 0.12)
        out.append(BandSpec(name=f"a{i}", z=float(z), crest_y=float(cy), W=float(W), H=float(min(H, 16000)),
                            amp=float(amp), swells=sws, lod=lod, speed=(40 + 30 * (i % 3)) * (-1 if i % 2 else 1),
                            bob=amp * 0.18, bob_period=3.0 + 0.4 * i, foam=1.0 if z < 1500 else 0.6, seed=i))
    return tuple(out)


# ---------------------------------------------------------------------- Set A assembly

@lru_cache(maxsize=None)
def a_layers(lod_name: str = "close") -> dict[str, Layer]:
    lod = CLOSE if lod_name == "close" else FAR
    t0 = time.perf_counter()
    L = {}
    L["stern"] = Layer("stern", Z_A["stern"], draw_a_stern(lod).sprite(f"A_stern_{lod.name}", (0, 0)))
    L["deck_near"] = Layer("deck_near", Z_A["deck_near"], draw_a_deck_near(lod).sprite(f"A_deck_near_{lod.name}", (0, 0)))
    L["deck_far"] = Layer("deck_far", Z_A["deck_far"], draw_a_deck_far(lod).sprite(f"A_deck_far_{lod.name}", (0, 0)))
    L["cabin"] = Layer("cabin", Z_A["cabin"], draw_a_cabin(lod).sprite(f"A_cabin_{lod.name}", (0, 0)))
    L["mast"] = Layer("mast", Z_A["mast"], draw_a_mast(lod).sprite(f"A_mast_{lod.name}", (0, 0)))
    L["sail"] = Layer("sail", Z_A["sail"], draw_a_sail(lod, 0).sprite(f"A_sail0_{lod.name}", (0, 0)))
    L["sail_b"] = Layer("sail_b", Z_A["sail"], draw_a_sail(lod, 1).sprite(f"A_sail1_{lod.name}", (0, 0)))
    if lod_name == "close":
        L["far_sea"] = Layer("far_sea", Z_A["far_sea"], draw_a_far_sea().sprite("A_far_sea", (0, 0)))
        L["sky"] = Layer("sky", Z_A["sky"], draw_a_sky().sprite("A_sky", (0, 0)))
    a_layers.timing = getattr(a_layers, "timing", {})
    a_layers.timing[lod_name] = time.perf_counter() - t0
    return L


@lru_cache(maxsize=None)
def _cabin_hooks():
    pen = Pen(Canvas((0, 0, 1, 1)), "x")
    ua, va, vb, hw = U_CABIN[0], V_CABIN[0], V_CABIN[1], 1400.0
    return dict(lantern=P(ua - 140, va + 320, hw - 120), fish=P(ua - 140, vb - 240, hw - 140))


def lod_mix(zoom: float) -> float:
    """Weight of the close LOD at a camera zoom (1 = close only, 0 = far only)."""
    return smooth(0.30, 0.46, zoom)


def set_a(t: float, cam: Camera | None = None, sail_breath: bool = True, gulls: bool = True,
          scatter_t0: float | None = None, light: bool | dict = False) -> list[Placed]:
    """Every Set A layer posed for time t (seconds). Pass the frame's camera to get the LOD crossfade,
    sea-tile culling and the lens-attached foreground rope. Deterministic in (t, cam)."""
    zoom = cam.zoom if cam is not None else 1.0
    wc = lod_mix(zoom)
    out: list[Placed] = []
    base = a_layers("close")
    # sky, sun, clouds
    out.append(Placed(base["sky"].sprite, 0, 0, Z_A["sky"], tag="set:sky"))
    sx, sy = _sun_pos()
    out.append(Placed(props.sprites()["sun"], sx, sy, Z_A["sun"], tag="prop:sun"))
    for name, zk, (fx, fy), spd in (("cloud_c", "cloud_far", (0.12, 0.07), 30.0), ("cloud_a", "cloud_mid", (0.45, 0.10), 55.0),
                                    ("cloud_b", "cloud_near", (0.88, 0.125), 80.0)):
        z = Z_A[zk]
        cx, cy = world_at(fx * WIDTH, fy * HEIGHT, z, A_WIDE_REF)
        out.append(Placed(props.sprites()[name], cx + spd * t, cy, z, tag="prop:cloud"))
    out.append(Placed(base["far_sea"].sprite, 0, 0, Z_A["far_sea"], tag="set:far_sea"))
    # swell bands
    env = _sky_bounds()
    for spec in _a_band_specs(False):
        if spec.z <= CLOSE_BAND_ZMAX and wc >= 0.999:
            continue
        xr = (env["x"][0] - 30000, env["x"][1] + 30000)
        out += place_band(spec, t, cam, xr, opacity=1.0)
    if wc > 0.001:
        for spec in _a_band_specs(True):
            xr = (env["x"][0] - 30000, env["x"][1] + 30000)
            out += place_band(spec, t, cam, xr, opacity=wc if wc < 0.999 else 1.0)
    # the raft: far LOD underneath, close LOD over it (crossfade), each layer at its own z
    sail_key = "sail_b" if (sail_breath and (t % 2.6) > 1.3) else "sail"
    order = (sail_key, "deck_far", "mast", "cabin", "deck_near", "stern")
    for lname, wgt in (("far", 1.0 - wc), ("close", wc)):
        if wgt <= 0.001:
            continue
        Ls = a_layers(lname)
        for key in order:
            Ly = Ls[key]
            op = 1.0 if lname == "far" or wc >= 0.999 else wgt
            out.append(Placed(Ly.sprite, Ly.x, Ly.y, Ly.z, opacity=op, tag=f"set:{key}"))
    # life on the raft: lantern and fish swinging under the cabin eave, gulls round the masthead
    hooks = _cabin_hooks()
    lk = "lantern" if wc > 0.5 else "lantern_far"
    fk = "fish" if wc > 0.5 else "fish_far"
    out.append(Placed(props.sprites()[lk], *hooks["lantern"], Z_A["props_cabin"], rotation=props.swing(t, 7, 2.2),
                      scale_x=1.6, scale_y=1.6, tag="prop:lantern"))
    out.append(Placed(props.sprites()[fk], *hooks["fish"], Z_A["props_cabin"], rotation=props.swing(t, 5, 2.7, 0.3),
                      scale_x=1.5, scale_y=1.5, tag="prop:fish"))
    if gulls:
        out += gull_flock_a(t, scatter_t0)
    # captain's cast shadow (place it whether or not he is drawn; harmless under him)
    out.append(Placed(props.sprites()["captain_shadow"], *ANCHORS_A["captain_feet"][:2], Z_A["captain_shadow"],
                      opacity=0.75, tag="prop:captain_shadow"))
    # foam where the swell slaps the stern, and round the oar blade
    for i, (v, u0, u1) in enumerate(_logs()):
        if i % 3 == 1:
            p = P(u0, v, -LOG_R * 1.4)
            out += props.foam_burst(t, 0.3 * i, (p[0], p[1]), -40, size=1.2, period=2.4, far=wc < 0.5)
    bx, by = ANCHORS_A["oar_blade"][:2]
    out += props.foam_burst(t, 0.0, (bx, by + 40), -30, size=1.4, period=1.7, far=wc < 0.5)
    if cam is not None and zoom > 0.7:
        out += a_foreground(t, cam, opacity=smooth(0.7, 1.0, zoom))
    if light:
        out += a_light(t, cam, **(light if isinstance(light, dict) else {}))
    return out


# ---------------------------------------------------------------------- Set A light for depth (optional)

def _soft_sprite(cv: Canvas, name: str, pivot, soften_px: float) -> Sprite:
    """Rasterise a canvas, then soften its alpha edge (light shapes are soft-edged, not inked)."""
    import cv2
    sp = cv.sprite(name, pivot)
    a = sp.rgba.astype(np.float32)
    a[..., 3] = cv2.GaussianBlur(a[..., 3], (0, 0), soften_px)
    return Sprite(name, np.clip(a, 0, 255).astype(np.uint8), sp.pivot, sp.px_per_unit)


@lru_cache(maxsize=None)
def light_shaft_sprite(i: int) -> Sprite:
    """One low-angle sun shaft: a long pale wedge, narrow at the sun end (pivot), soft-edged. Points +y."""
    r = seeded("shaft", i)
    L = 1000.0
    w0, w1 = r.uniform(30, 60), r.uniform(150, 280)
    cv = Canvas((-w1, 0, w1, L), scale=0.5, pad=40)
    pen = SPen(cv, "A", "shaft", i)
    pen.flat(A((-w0, 220), (w0, 220), (w1, L), (w1 * 0.3, L * 1.02), (-w1, L)), CREAM)
    return _soft_sprite(cv, f"A_shaft2_{i}", (0, 0), 14)


@lru_cache(maxsize=None)
def glint_sprite(i: int) -> Sprite:
    """A sparkle on the water: a small square glint (turned 45 degrees on odd i) with four short rays, for
    add blending. Pivot = centre."""
    cv = Canvas((-40, -40, 40, 40), scale=3.0, pad=4)
    pen = SPen(cv, "A", "glint2", i)
    sq = A((-6, -6), (6, -6), (6, 6), (-6, 6))
    if i % 2:
        sq = rotate(sq, 45)
    pen.flat(sq, "#fff6ea")
    for a_, ln, w in ((0, 30, 2.2), (90, 30, 2.2)):
        d = np.array([math.cos(math.radians(a_ + 45 * (i % 2))), math.sin(math.radians(a_ + 45 * (i % 2)))])
        pen.line(np.array([-d * ln, d * ln]), w, color="#fff6ea", opacity=1.0, taper=(0.5, 0.5))
    return cv.sprite(f"A_glint2_{i}", (0, 0))


@lru_cache(maxsize=None)
def reflection_sprite(state: int) -> Sprite:
    """The sun's path on the sea: a column of broken horizontal dashes, sparse and thin at the top (the
    horizon end, pivot) and wider and bolder toward the viewer. 1000 units long; two shimmer states."""
    cv = Canvas((-420, 0, 420, 1000), scale=1.0, pad=8)
    pen = SPen(cv, "A", "reflection2", state)
    r = seeded("refl2", state)
    for i in range(260):  # fine horizontal light streaks, denser and longer toward the viewer
        u = r.uniform() ** 1.2
        y = u * 980 + 6
        half = 22 + 360 * u ** 1.1
        x = r.normal(0, half * 0.42)
        if abs(x) > half:
            continue
        ln = (14 + 110 * u) * r.uniform(0.5, 1.4)
        col = "#fff6ea" if r.uniform() < 0.7 else GOLD
        pen.line(np.array([[x - ln / 2, y], [x, y - ln * 0.03], [x + ln / 2, y]]), 2.0 + 6.0 * u, color=col,
                 opacity=1.0, taper=(0.4, 0.4))
    for i in range(30):  # square sparkle glints in the path
        u = r.uniform() ** 1.2
        y = u * 980 + 6
        x = r.normal(0, (22 + 360 * u) * 0.3)
        q = (4 + 10 * u) * r.uniform(0.7, 1.2)
        pen.flat(rotate(A((-q, -q), (q, -q), (q, q), (-q, q)) + [x, y], 45 * (i % 2), (x, y)), "#fff6ea")
    return cv.sprite(f"A_reflection_{state}", (0, 0))


def a_light(t: float, cam: Camera | None = None, shafts: bool = True, glints: bool = True, reflection: bool = True,
            strength: float = 1.0) -> list[Placed]:
    """Optional daylight-for-depth layers for Set A, all 'add' blended and soft:
    shafts      low-angle sun shafts fanning down from the sun through the clouds onto the far sea (z 12000)
    reflection  the sun's glittering path on the sea, from the horizon toward the raft (z 370, in front of
                the far swells, behind the raft), shimmering between two states
    glints      a field of sparkle glints on the water toward the sun that twinkle on and off over time
    Placed relative to where the sun sits on screen for `cam` (default: the wide reference), so they stay
    under it through the pull-out. strength scales every opacity. Deterministic in (t, cam)."""
    cam = cam or A_WIDE_REF
    out: list[Placed] = []
    sx, sy = screen_of(*_sun_pos(), Z_A["sun"], cam, offset=True)
    hy = screen_of(0, _horizon_y(), Z_A["far_sea"], cam, offset=True)[1]
    if shafts:
        z = Z_A["shafts"]
        m = layer_scale(z, cam.zoom)
        L_px = max(80.0, hy - sy) * 1.25
        for i, (ang, wob) in enumerate(((22, 0.0), (36, 1.3), (50, 2.1), (63, 0.7))):
            a_ = ang + 1.5 * math.sin(2 * math.pi * t / 7.0 + wob)
            wx, wy = world_at(sx, sy, z, cam, offset=True)
            op = strength * (0.22 + 0.06 * math.sin(2 * math.pi * t / 5.0 + wob * 2))
            sc = L_px / 1000.0 / m
            out.append(Placed(light_shaft_sprite(i), wx, wy, z, rotation=a_, scale_x=sc * 1.4, scale_y=sc,
                              opacity=op, blend="add", tag="light:shaft"))
    if reflection or glints:
        z = Z_A["reflection"]
        m = layer_scale(z, cam.zoom)
        top = hy + 2.0
        length_px = max(200.0, min(HEIGHT * 0.55, HEIGHT - top))
        if reflection:
            st = int(t * 7) % 2
            wx, wy = world_at(sx + 6 * math.sin(t * 3.1), top, z, cam, offset=True)
            sc = length_px / 1000.0 / m
            out.append(Placed(reflection_sprite(st), wx, wy, z, scale_x=sc * (0.8 + 0.25 * cam.zoom ** 0.3),
                              scale_y=sc, opacity=min(1.0, 1.0 * strength), blend="add", tag="light:reflection"))
        if glints:
            for i in range(40):
                r = seeded("glint", i)
                u = r.uniform() ** 1.3
                gy = top + u * length_px
                half = (14 + 330 * u ** 1.2) * length_px / 1000.0 * 1.6
                gx = sx + r.normal(0, half * 0.5)
                period = r.uniform(0.35, 0.8)
                ph = (t / period + r.uniform()) % 1.0
                if ph > 0.35:  # each glint is lit for about a third of its own cycle, then gone
                    continue
                wx, wy = world_at(gx, gy, z, cam, offset=True)
                size = (0.5 + 1.3 * u) * r.uniform(0.7, 1.2) / m * max(0.4, min(1.0, cam.zoom * 4))
                out.append(Placed(glint_sprite(i % 4), wx, wy, z - 1, rotation=10 * i, scale_x=size, scale_y=size,
                                  opacity=strength * math.sin(math.pi * ph / 0.35), blend="add", tag="light:glint"))
    return out


def gull_flock_a(t: float, scatter_t0: float | None = None) -> list[Placed]:
    return props.gull_flock(t, centre=tuple(P(U_MAST, BEAM / 2, 7600)), z=420.0, n=5, radius=1400.0, size=3.2,
                            scatter_t0=scatter_t0, seed="flockA")


@lru_cache(maxsize=None)
def _fg_rope_sprite() -> Sprite:
    """A hanging stay rope with a frayed whipping and a wooden block, drawn big: lens-attached foreground."""
    cv = Canvas((-200, -2400, 300, 200), scale=0.8, pad=12)
    pen = SPen(cv, "A", "fgrope", k=2.0)
    kit.rope_turns(pen, A((0, -2400), (40, -1600), (70, -800), (60, -120)), width=60, pitch=36, w=W_T, fill=CREAM)
    B = pen.shape(A((10, -160), (150, -170), (170, 60), (20, 80)), SKIN_SHADE, W_C, jitter=2)
    pen.split(B, A((-50, -60), (220, -80), (220, 200), (-50, 200)), VIOLET)
    pen.flat(ell((90, -40), 26, 26, 12), DEEP)
    kit.strands(pen, A((30, 70), (130, 70), (140, 190), (20, 190)), 18, 95, (30, 60), W_T, min_dist=10)
    return cv.sprite("A_fg_rope", (60, -1200))


def a_foreground(t: float, cam: Camera, opacity: float = 1.0) -> list[Placed]:
    """Lens-attached foreground: a stay rope hanging across the left edge of frame at z -450 (it will be
    blurred by the lens). Pinned to the frame so it is always where the composition wants it."""
    z = -450.0
    sx, sy = 0.06 * WIDTH, 0.42 * HEIGHT
    wx, wy = world_at(sx + 25 * math.sin(t * 0.8), sy, z, cam, offset=True)
    m = layer_scale(z, cam.zoom)
    s = 1.6 / max(m, 0.2)
    return [Placed(_fg_rope_sprite(), wx, wy, z, rotation=-8 + 2 * math.sin(t * 1.1), scale_x=s, scale_y=s,
                   opacity=opacity, tag="set:fg_rope")]


def _a_anchors() -> dict:
    feet = (-90.0, 962.0, 0.0)
    oar_grip = (-360.0, -470.0)  # the film's OAR_C3 grip (C3, C4, C6), relative to the captain root
    ang = math.radians(32.0)
    u = np.array([-math.sin(ang), math.cos(ang)])
    lock = np.array(oar_grip) + u * 560.0
    blade = np.array(oar_grip) + u * 1700.0
    return {
        "captain_root": (0.0, 0.0, 0.0),
        "captain_feet": feet,
        "oarlock": (float(lock[0]), float(lock[1]), 0.0),
        "oar_blade": (float(blade[0]), float(blade[1]), 0.0),
        "captain_head": (10.0, -965.0, 0.0),
        "focus_captain": (0.0, -900.0, 0.0),
        "focus_cabin": tuple(P(U_CABIN[0], 1650, 900)) + (Z_A["cabin"],),
        "focus_sail": tuple(_sail_pt(1500, 3500, 700.0, 0.0)) + (Z_A["sail"],),
        "masthead": tuple(P(U_MAST + 40, BEAM / 2, 6600)) + (Z_A["mast"],),
        "stern_centre": tuple(P(0, BEAM / 2, -LOG_R)) + (Z_A["stern"],),
        "raft_centre": tuple(P(3000, BEAM / 2, 0)) + (Z_A["deck_far"],),
        "horizon_y": (0.0, float(_horizon_y()), Z_A["far_sea"]),
    }


ANCHORS_A = _a_anchors()
SKY_RGB_A = props.rgb(SKY)


# ====================================================================== bounds (no edge shows)

def layer_extents(placed: list[Placed]) -> dict[str, tuple]:
    """World extents of each tagged layer group (union of its placed sprites, rotation ignored)."""
    out: dict[str, list] = {}
    for p in placed:
        s = p.sprite
        h, w = s.rgba.shape[:2]
        k = 1.0 / s.px_per_unit
        sx, sy = abs(p.scale_x), abs(p.scale_y)
        if p.scale_x >= 0:
            x0, x1 = p.x - s.pivot[0] * k * sx, p.x + (w - s.pivot[0]) * k * sx
        else:
            x0, x1 = p.x - (w - s.pivot[0]) * k * sx, p.x + s.pivot[0] * k * sx
        y0, y1 = p.y - s.pivot[1] * k * sy, p.y + (h - s.pivot[1]) * k * sy
        key = p.tag
        e = out.setdefault(key, [x0, y0, x1, y1, p.z])
        e[0], e[1], e[2], e[3] = min(e[0], x0), min(e[1], y0), max(e[2], x1), max(e[3], y1)
    return {k: tuple(v) for k, v in out.items()}


def cam_range(ext, z, zoom, margin=30.0):
    """Camera-centre range (x0, x1, y0, y1) for which a layer with world extents ext at depth z covers
    the whole frame at this zoom; None if it cannot (layer smaller than the frame)."""
    m, p = layer_scale(z, zoom), pan_factor(z, zoom)
    if m is None:
        return None
    hw, hh = WIDTH / 2 + margin, HEIGHT / 2 + margin
    xmin, xmax = (m * ext[0] + hw) / p, (m * ext[2] - hw) / p
    ymin, ymax = (m * ext[1] + hh) / p, (m * ext[3] - hh) / p
    if xmin > xmax or ymin > ymax:
        return None
    return (xmin, xmax, ymin, ymax)


# ====================================================================== SET B: deck-level insert (C2)
# A perspective view from just behind the stern, a little above the log tops, looking forward along the
# logs. Raft coords: a across (starboard +), l along (stern 0, forward +), Y up from the log tops.

B_F = 900.0
B_HY = -880.0        # horizon on screen (rest view): the lens is shifted up, like a camera tilted down
B_EYE = 440.0
B_CAM = (900.0, -560.0)   # (a, l) of the camera
B_YAW = math.radians(10.0)
B_WATER = -215.0     # water level (logs float deep)

Z_B = {"sky": 9000.0, "far_sea": 5000.0, "deck_far": 650.0, "deck_mid": 260.0, "feet": 60.0, "logs_near": -70.0,
       "surge": -78.0, "drips": -90.0, "water_near": -140.0, "knot": -200.0}


def QB(a, l, Y=0.0):
    """Project raft coords to the Set B rest-view screen (design units)."""
    a = np.asarray(a, float) - B_CAM[0]
    l = np.asarray(l, float) - B_CAM[1]
    X = math.cos(B_YAW) * a - math.sin(B_YAW) * l
    D = math.sin(B_YAW) * a + math.cos(B_YAW) * l
    D = np.maximum(D, 40.0)
    Y = np.asarray(Y, float)
    return np.stack(np.broadcast_arrays(X * B_F / D, B_HY + (B_EYE - Y) * B_F / D), -1)


def DB(a, l):
    return math.sin(B_YAW) * (a - B_CAM[0]) + math.cos(B_YAW) * (l - B_CAM[1])


def _hull(P_):
    P_ = sorted(map(tuple, np.asarray(P_, float)))
    if len(P_) < 3:
        return np.asarray(P_)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P_:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(P_):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return np.asarray(lo[:-1] + up[:-1])


def _b_circle(a, l, r=LOG_R, n=40, th0=0.0, th1=360.0):
    th = np.radians(np.linspace(th0, th1, n))
    return QB(a + r * np.cos(th), l, -r + r * np.sin(th))


def _b_log(pen: Pen, lod: Lod, i, la, lb, end_face=False, water=True):
    """One log from la to lb in perspective: gold body, violet shade on the side away from the sun, bark
    strips, grain ticks sized by distance, the near end sawn (rings) if end_face."""
    v, u0, u1 = _logs()[i]
    a = v - BEAM / 2
    la = max(la, u0)
    lb = min(lb, u1)
    if lb <= la:
        return None
    pen.reseed("Blog", i, int(la))
    k = _mk(lod)
    near, far = _b_circle(a, la), _b_circle(a, lb)
    body = blob(_hull(np.vstack([near, far])), pen.rng, 1.2 * k, 2, 200)
    pen.flat(body, GOLD)
    sh = _hull(np.vstack([_b_circle(a, la, th0=150, th1=230, n=20), _b_circle(a, lb, th0=150, th1=230, n=20)]))
    pen.split(body, sh, VIOLET)
    lit = _hull(np.vstack([_b_circle(a, la, LOG_R * 0.98, th0=55, th1=80, n=6),
                           _b_circle(a, lb, LOG_R * 0.98, th0=55, th1=80, n=6)]))
    _ = lit
    r = seeded("Bbark", i, int(la))
    with pen.cv.clipped(path_d(body)):
        # long grain lines along the log top (4 of them), broken into pieces, converging with the log
        for th_deg in (45.0, 62.0, 80.0, 98.0, 115.0, 132.0):
            th_ = math.radians(th_deg + r.uniform(-5, 5))
            p0 = QB(a + LOG_R * math.cos(th_), la, -LOG_R + LOG_R * math.sin(th_))
            p1 = QB(a + LOG_R * math.cos(th_), lb, -LOG_R + LOG_R * math.sin(th_))
            sc_ = min(1.6, B_F / DB(a, la))
            grain_lines(pen, p0, p1, np.zeros(2), [0.0], lod, rng=r, piece=(30 * sc_, 90 * sc_), gap=(10 * sc_, 30 * sc_),
                        w=max(0.8, W_X * 1.6 * sc_))
        # grain ticks: scattered on the top in 3D, sized by distance (perspective texture)
        for j in range(int((lb - la) / 9 * lod.dens)):
            th = math.radians(r.uniform(18, 165))
            ll = r.uniform(la, lb)
            p = QB(a + LOG_R * math.cos(th), ll, -LOG_R + LOG_R * math.sin(th))
            q = QB(a + LOG_R * math.cos(th), ll + 40, -LOG_R + LOG_R * math.sin(th))
            d = q - p
            s_ = B_F / DB(a, ll)
            ang = math.degrees(math.atan2(d[1], d[0]))
            tick_at(pen, p, ang + r.uniform(-4, 4), r.uniform(14, 40) * s_, max(0.7, W_T * min(1.6, s_)), 0.08)
        for j in range(int((lb - la) / 700) + (1 if lod.dens > 0.5 else 0)):  # knots and cracks
            ll = r.uniform(la, lb)
            s_ = B_F / DB(a, ll)
            p = QB(a + r.uniform(-60, 60), ll, 0)
            pen.line(ell(p, 9 * s_, 4 * s_, 9, a0=0, a1=330, closed=False), max(0.8, W_T * min(1.6, s_)))
            kit.cracks(pen, p + [12 * s_, 0], -150 + r.uniform(-20, 20), 50 * s_, max(0.7, W_T * min(1.3, s_)), 1)
        # wet sheen: flat lighter patches on the near part of the log (water just washed over)
        if end_face:
            for j in range(3):
                th = math.radians(r.uniform(60, 125))
                l0 = la + r.uniform(20, 260)
                c_ = QB(a + LOG_R * math.cos(th), l0, -LOG_R + LOG_R * math.sin(th))
                s_ = B_F / DB(a, l0)
                pen.flat(blob(ell(c_, r.uniform(20, 55) * s_, r.uniform(5, 10) * s_, 12), r, 1, 2), CREAM, 0.75)
    with pen.inked(pen.tint and darker(GOLD, 0.55, warm=0.6)):
        pen.outline(body, W_C * (1.3 if end_face else 1.0), pieces=None, gap_p=0.12)
    if end_face:
        D0 = DB(a, la)
        s_ = B_F / D0
        c = QB(a, la, -LOG_R)
        sub = Lod("bend", k=min(2.2, max(1.0, s_ * 0.9)), dens=1.0, ppu=lod.ppu)
        end_grain(pen, c, LOG_R * s_ * 0.97, LOG_R * s_, sub, rings=6, wet=0.42)
    return body


def _rope_wrap(pen: Pen, pts: np.ndarray, width: float, w_ink: float):
    """One turn of rope wrapped round a log, as seen: a band that is full width where it crosses the top
    and thins to nothing where it turns away round the sides; lilac on its shaded lower edge, a violet
    contact shadow on the wood just below it, twist ticks that shrink with the band, inked edges."""
    P_ = catmull_rom(np.asarray(pts, float), False, 2.0)
    n = len(P_)
    if n < 3:
        return
    u = np.linspace(0, 1, n)
    hw = width / 2 * (0.12 + 0.88 * np.sin(math.pi * u) ** 0.6)
    T = np.gradient(P_, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-6)
    N_ = np.stack([-T[:, 1], T[:, 0]], 1)
    if N_[n // 2, 1] < 0:
        N_ = -N_
    up, lo = P_ - N_ * hw[:, None], P_ + N_ * hw[:, None]
    shadow = np.vstack([lo, (lo + N_ * (hw * 0.7 + 2)[:, None])[::-1]])
    pen.flat(shadow, VIOLET, 0.8)
    band = np.vstack([up, lo[::-1]])
    pen.flat(band, CREAM)
    pen.split(band, np.vstack([P_ + N_ * (hw * 0.25)[:, None], (lo + N_ * 4)[::-1]]), LILAC)
    pen.line(up, w_ink, taper=(0.3, 0.3))
    pen.line(lo, w_ink * 1.15, taper=(0.3, 0.3))
    step = max(3, int(width * 0.55 / 2.0))
    for i in range(step // 2, n - 1, step):
        a, b = up[i] + T[i] * hw[i] * 0.5, lo[i] - T[i] * hw[i] * 0.5
        pen.line(np.array([a, (a + b) / 2 + N_[i] * 0.5, b]), w_ink * 0.75, taper=(0.35, 0.35))


def _b_wrap_turns(pen: Pen, a, l, s_, turns=3, width=30.0, th=(22.0, 158.0)):
    """`turns` tight turns of rope round the log at a, starting at l, laid side by side."""
    for t_ in range(turns):
        ll = l + t_ * width * 0.95
        th_ = np.radians(np.linspace(th[0], th[1], 18))
        arc = QB(a + LOG_R * 1.04 * np.cos(th_), ll, -LOG_R + LOG_R * 1.04 * np.sin(th_))
        _rope_wrap(pen, arc, width * B_F / DB(a, ll), max(0.9, W_T * min(1.8, s_)))


def _b_lashing(pen: Pen, lod: Lod, l, i0=0, i1=N_LOGS - 1, width=32.0, turns=1):
    """A lashing across logs i0..i1 at l: on each log the rope crosses the top and dives into the groove
    either side (it is hidden there), so it reads as rope bound round logs, not as a row of hoops."""
    for i in range(i0, i1 + 1):
        a = _logs()[i][0] - BEAM / 2
        s_ = B_F / max(60.0, DB(a, l))
        pen.reseed("lash", i, int(l))
        _b_wrap_turns(pen, a, l, s_, turns=turns, width=width, th=(30.0, 150.0))


def draw_b_logs_near(lod: Lod) -> Canvas:
    """z -70: the stern ends of the nearest logs, huge, with rings and checks, wet, bound with rope turns."""
    cv = _cv((-1300, -700, 1300, 1300), lod, 16, ppu=1.2)
    pen = SPen(cv, "B", "near", k=1.0)
    vis = [i for i in range(N_LOGS) if DB(_logs()[i][0] - BEAM / 2, _logs()[i][1]) > 330]
    vis.sort(key=lambda i: -DB(_logs()[i][0] - BEAM / 2, _logs()[i][1]))  # far first
    for i in vis:
        v, u0, u1 = _logs()[i]
        _b_log(pen, lod, i, u0, u0 + 235, end_face=False)
        # three tight turns of rope bound round the log just behind its end
        pen.reseed("Bbind", i)
        a = v - BEAM / 2
        _b_wrap_turns(pen, a, u0 + 150, B_F / DB(a, u0 + 150), turns=3, width=30.0)
        D0 = DB(a, u0)
        s_ = B_F / D0
        pen.reseed("Bend", i)
        sub = Lod("bend", k=min(2.2, max(1.0, s_ * 0.9)), dens=1.0, ppu=lod.ppu)
        end_grain(pen, QB(a, u0, -LOG_R), LOG_R * s_ * 0.97, LOG_R * s_, sub, rings=6, wet=0.3)
    return cv


def draw_b_deck_mid(lod: Lod) -> Canvas:
    """z 260: the log tops receding from the stern ends, a cross lashing hiding the join to the far deck."""
    cv = _cv((-1900, -760, 1900, 700), lod, 16, ppu=1.0)
    pen = SPen(cv, "B", "mid", k=1.0)
    pen.tint = WOOD_LINE
    for i in range(N_LOGS):
        _b_log(pen, lod, i, _logs()[i][1] + 200, 1700)
    pen.tint = None
    pen.reseed("Blash")
    _b_lashing(pen, lod, 1660, width=36, turns=2)
    _b_lashing(pen, lod, 760, width=30, turns=1)
    return cv


def draw_b_deck_far(lod: Lod) -> Canvas:
    """z 650: the rest of the raft toward the bow: log tops under a split-bamboo deck, the cabin's aft
    wall and thatch, the sail's foot. Seen small and far; mostly soft under the lens."""
    cv = _cv((-2200, -1500, 1500, -200), lod, 16, ppu=1.0)
    pen = SPen(cv, "B", "far", k=1.0)
    pen.tint = WOOD_LINE
    for i in range(N_LOGS):
        _b_log(pen, lod, i, 1640, 6500, water=False)
    # bamboo deck mat from l=2100 forward: one wood tone, strips as seams with node ticks
    a0, a1 = -BEAM / 2 + 40, BEAM / 2 - 40
    mat = np.array([QB(a0, 2100, 30), QB(a1, 2100, 30), QB(a1, 5600, 30), QB(a0, 5600, 30)])
    C = pen.shape(mat, GOLD, W_F, jitter=0.5)
    r = seeded("Bmat")
    for a_ in np.arange(a0 + 90, a1, 95):
        pen.broken(np.array([QB(a_, 2120, 30), QB(a_, 3500, 30), QB(a_, 5500, 30)]), W_X * 1.4, pieces=3, gap=0.08)
        for q in range(3):
            ll = r.uniform(2150, 3200)
            s_ = B_F / DB(a_, ll)
            p = QB(a_ + 47, ll, 30)
            pen.line(np.array([p - [40 * s_, 0], p + [40 * s_, 0]]), max(0.7, W_X * 1.4 * min(1.5, s_ * 2)),
                     taper=(0.4, 0.4))
    ua, ub = U_CABIN
    va, vb = V_CABIN[0] - BEAM / 2, V_CABIN[1] - BEAM / 2
    vr = (va + vb) / 2
    # the cabin's cast shadow on the deck, to the left
    pen.flat(blob(np.array([QB(va - 50, ua - 20, 31), QB(vr, ua - 20, 31), QB(va - 700, ua + 900, 31),
                            QB(va - 900, ua + 400, 31)]), r, 2, 3), VIOLET, 0.7)
    # mast legs and shrouds rising behind the cabin
    pen.tint = MAST_LINE
    for j, a_ in enumerate((-BEAM / 2 + 260, BEAM / 2 - 260)):
        pen.reseed("Bleg", j)
        apex_a = 0.0
        leg = np.array([QB(a_ - 60, U_MAST, 0), QB(a_ + 60, U_MAST, 0), QB(lerp(a_, apex_a, 0.6) + 40, U_MAST, 4000),
                        QB(lerp(a_, apex_a, 0.6) - 40, U_MAST, 4000)])
        Cl = pen.shape(leg, SKIN_SHADE, W_F, jitter=0.5)
        pen.split(Cl, leg + np.array([[-8, 0], [-60, 0], [-50, 0], [-6, 0]]), VIOLET)
        for t_ in range(3):
            q = QB(a_, U_MAST, 140 + 40 * t_)
            pen.line(np.array([q - [14, 0], q + [0, 3], q + [14, 0]]), W_T, taper=(0.3, 0.3))
    for a_ in (-BEAM / 2 - 30, BEAM / 2 + 30):
        pen.line(np.array([QB(a_, U_MAST - 300, 0), QB(a_ * 0.3, U_MAST, 5000)]), W_T, taper=(0.05, 0.4))
    # the sail: its lower half, bellied, with a crescent of shade, long curved seams, foot folds, sheets
    pen.tint = CLOTH_LINE
    pen.reseed("Bsail")
    sv0, sv1, sh0, sh1 = -BEAM / 2 - 500, BEAM / 2 + 500, 1000.0, 5200.0

    def sp(v, h):
        e = math.sin(math.pi * (v - sv0) / (sv1 - sv0))
        return QB(v + 90 * e * math.sin(math.pi * min(1, (h - sh0) / (sh1 - sh0))), U_SAIL + 500 * e, h)
    top = np.array([sp(v, sh1) for v in np.linspace(sv0, sv1, 12)])
    right = np.array([sp(sv1, h) for h in np.linspace(sh1, sh0, 8)])
    foot = np.array([sp(v, sh0 + 220 * math.sin(math.pi * (v - sv0) / (sv1 - sv0))) for v in np.linspace(sv1, sv0, 12)])
    left = np.array([sp(sv0, h) for h in np.linspace(sh0, sh1, 8)])
    Csail = blob(np.vstack([top, right[1:], foot[1:], left[1:-1]]), pen.rng, 1.0, 2, 300)
    pen.flat(Csail, CREAM)
    cut = catmull_rom(np.array([sp(v, h) for v, h in ((300, sh1 + 200), (-300, 4000), (-700, 2800), (-400, sh0 - 200))]),
                      False, 10)
    pen.split(Csail, np.vstack([cut, [sp(sv0 - 900, sh0 - 300), sp(sv0 - 900, sh1 + 300)]]), LILAC)
    for j, vv in enumerate(np.linspace(sv0, sv1, 8)[1:-1]):
        seam = np.array([sp(vv, h) for h in np.linspace(sh1, sh0 + 200 * math.sin(math.pi * (vv - sv0) / (sv1 - sv0)), 8)])
        pen.broken(seam, W_X * 1.6, pieces=2, gap=0.05)
    for j in range(2):
        f0 = sv0 + 600 + 900 * j
        pen.broken(np.array([sp(v, sh0 + 260 + 120 * j + 60 * math.sin(math.pi * (v - f0) / 1200)) for v in
                             np.linspace(f0, f0 + 1200, 6)]), W_X * 1.6, pieces=2, gap=0.1)
    pen.outline(Csail, W_F, pieces=5, gap_p=0.1)
    for v_, a_ in ((sv0, -BEAM / 2 + 100), (sv1, BEAM / 2 - 100)):
        pen.line(np.array([sp(v_, sh0), QB(a_, U_MAST - 650, 20)]), W_T, taper=(0.05, 0.3))
    # cabin aft (gable) wall: bamboo canes with nodes, the overhang's scalloped shadow, a dark doorway with a
    # rolled mat, a lantern hook; the gable thatch as a thick straw band with a hanging fringe
    pen.tint = WOOD_LINE
    pen.reseed("Bcabin")
    wall = np.array([QB(va, ua, 0), QB(vb, ua, 0), QB(vb, ua, 1400), QB(vr, ua, 2000), QB(va, ua, 1400)])
    Cw = pen.shape(wall, GOLD, W_F, jitter=0.6)
    sc_pts = [QB(va - 60, ua, 1300)]
    for q, vv in enumerate(np.linspace(va, vb, 9)):
        sc_pts.append(QB(vv, ua, 1210 + 70 * (q % 2) + (vr - abs(vv - vr)) * 0.35 * 0))
    sc_pts += [QB(vb + 60, ua, 1300), QB(vb + 60, ua, 2300), QB(va - 60, ua, 2300)]
    pen.split(Cw, np.array(sc_pts), VIOLET)
    pen.split(Cw, np.array([QB(va - 50, ua, -50), QB(va + 300, ua, -50), QB(va + 120, ua, 1500), QB(va - 50, ua, 1500)]),
              VIOLET)
    for a_ in np.arange(va + 75, vb, 75):
        hmax = 1400 + (2000 - 1400) * max(0.0, 1 - abs(a_ - vr) / (vb - vr))
        for q in range(3):
            h0_, h1_ = hmax * q / 3 + 30, hmax * (q + 1) / 3 - 30
            pen.line(np.array([QB(a_, ua, h0_), QB(a_, ua, h1_)]), W_X * 1.5, taper=(0.2, 0.2))
            pen.line(np.array([QB(a_ - 30, ua, h1_ + 25), QB(a_ + 30, ua, h1_ + 25)]), W_X * 1.2, taper=(0.4, 0.4))
    door = np.array([QB(-230, ua, 0), QB(330, ua, 0), QB(330, ua, 1000), QB(-230, ua, 1000)])
    with pen.inked(None):
        pen.shape(door, DEEP, W_F, jitter=0.5)
    matr = np.array([QB(-260, ua, 1040), QB(360, ua, 1040), QB(360, ua, 930), QB(-260, ua, 940)])
    Cm = pen.shape(matr, CREAM, W_T, jitter=0.4)
    pen.split(Cm, matr + [0, 8], LILAC)
    for (e0, e1) in (((va - 220, ua - 150, 1300), (vr, ua - 150, 2160)), ((vr, ua - 150, 2160), (vb + 220, ua - 150, 1300))):
        tp = np.array([QB(*e0), QB(*e1)])
        bt = tp + np.array([0, 70])
        Cb = pen.shape(np.vstack([tp, bt[::-1]]), GOLD, W_F, jitter=0.5)
        pen.split(Cb, np.vstack([tp + [0, 38], bt[::-1] + [0, 20]]), SKIN_SHADE, opacity=0.5)
        kit.dash_row(pen, np.vstack([lerp(tp[0], tp[1], 0.03), lerp(tp[0], tp[1], 0.97)]) + [0, 66], 34, (10, 20), 80,
                     W_X * 1.5, jitter=3, along=0.0)
    return cv


def draw_b_knot(lod: Lod = CLOSE) -> Canvas:
    """z -200: a big lashing knot on a rope end, filling a corner; it will be thrown out of focus."""
    cv = Canvas((-420, -420, 420, 420), scale=1.2, pad=12)
    pen = SPen(cv, "B", "knot", k=2.4)
    for j, (c, rx, ry, a0, a1) in enumerate((((0, 0), 230, 170, 20, 340), ((-40, 20), 170, 220, 100, 430),
                                             ((60, -30), 150, 120, -60, 250))):
        pen.reseed("loop", j)
        kit.rope_turns(pen, ell(c, rx, ry, 26, a0=a0, a1=a1, closed=False), width=70, pitch=40, w=W_T, fill=CREAM)
    kit.rope_turns(pen, A((-400, 300), (-250, 160), (-120, 60)), width=72, pitch=40, w=W_T, fill=CREAM)
    kit.rope_turns(pen, A((140, 80), (300, 260), (420, 420)), width=72, pitch=40, w=W_T, fill=CREAM)
    kit.strands(pen, A((300, 260), (430, 260), (430, 430), (300, 430)), 14, 45, (20, 40), W_T, min_dist=8)
    return cv


@lru_cache(maxsize=None)
def _b_band_specs() -> tuple:
    """Swell bands right of the raft and in front of the stern, crests on the water plane in perspective."""
    out = []
    for i, (D, amp, sws, W) in enumerate(((7000, 26, 12, 9000), (3500, 40, 10, 7000), (1900, 60, 9, 6000),
                                          (1200, 80, 7, 5000))):
        z = 1000.0 * D / 900.0 - 1000.0
        y = B_HY + (B_EYE - B_WATER) * B_F / D
        out.append(BandSpec(name=f"b{i}", z=z, crest_y=y, W=W, H=900.0, amp=amp, swells=sws,
                            lod=Lod("bB", 0.8 + D / 6000, 0.9, 0.5), speed=40.0 * (1 if i % 2 else -1), bob=amp * 0.3,
                            bob_period=2.6 + 0.3 * i, seed=20 + i))
    # in front of the stern: the water the log ends sit in (crest across the ends' lower half)
    out.append(BandSpec(name="b_front", z=Z_B["water_near"], crest_y=float(QB(_logs()[7][0] - BEAM / 2, _logs()[7][1], B_WATER)[1]), W=3000.0,
                        H=1200.0, amp=70.0, swells=4, lod=Lod("bB", 1.4, 1.0, 0.8), speed=55.0, bob=45.0,
                        bob_period=2.2, seed=31))
    return tuple(out)


@lru_cache(maxsize=None)
def b_layers() -> dict[str, Layer]:
    t0 = time.perf_counter()
    L = {}
    L["logs_near"] = Layer("logs_near", Z_B["logs_near"], draw_b_logs_near(CLOSE).sprite("B_logs_near", (0, 0)))
    L["deck_mid"] = Layer("deck_mid", Z_B["deck_mid"], draw_b_deck_mid(CLOSE).sprite("B_deck_mid", (0, 0)))
    L["deck_far"] = Layer("deck_far", Z_B["deck_far"], draw_b_deck_far(CLOSE).sprite("B_deck_far", (0, 0)))
    L["knot"] = Layer("knot", Z_B["knot"], draw_b_knot().sprite("B_knot", (0, 0)))
    b_layers.timing = time.perf_counter() - t0
    return L


@lru_cache(maxsize=None)
def _b_sky_sea():
    hy = B_HY
    cv = Canvas((-9000, -16000, 9000, hy + 400), scale=0.04, pad=0)
    pen = SPen(cv, "B", "sky", k=20)
    pen.flat(A((-9100, -16100), (9100, -16100), (9100, hy + 500), (-9100, hy + 500)), SKY)
    sky = cv.sprite("B_sky", (0, 0))
    cv = Canvas((-9000, hy - 20, 9000, hy + 9000), scale=0.3, pad=0)
    pen = SPen(cv, "B", "farsea", k=3)
    pen.flat(A((-9100, hy), (9100, hy), (9100, hy + 9100), (-9100, hy + 9100)), COBALT)
    pen.flat(A((-9100, hy), (9100, hy), (9100, hy + 30), (-9100, hy + 34)), SKY, 0.6)
    r = seeded("Bfar")
    for i in range(500):
        u = r.uniform() ** 2
        y = hy + 20 + u * 1500
        x = r.uniform(-9000, 9000)
        ln = 20 + 120 * u
        pen.line([[x - ln / 2, y], [x, y - ln * 0.05], [x + ln / 2, y]], 1.0 + 2 * u, color=SKY if r.uniform() < 0.7 else CREAM,
                 opacity=1.0, taper=(0.45, 0.45))
    return sky, cv.sprite("B_far_sea", (0, 0))


def set_b(t: float, cam: Camera | None = None) -> list[Placed]:
    """Every Set B layer posed for time t: bands scrolling, the surge cycling between the two nearest logs,
    drips off the log ends, the knot creaking. The captain's feet are NOT included (see ANCHORS_B and
    feet_b())."""
    Ls = b_layers()
    sky, far = _b_sky_sea()
    out = [Placed(sky, 0, 0, Z_B["sky"], tag="set:sky"), Placed(far, 0, 0, Z_B["far_sea"], tag="set:far_sea")]
    for spec in _b_band_specs():
        out += place_band(spec, t, cam, (-12000, 12000))
    for key in ("deck_far", "deck_mid", "logs_near"):
        Ly = Ls[key]
        out.append(Placed(Ly.sprite, 0, 0, Ly.z, tag=f"set:{key}"))
    # surge between logs 7 and 8 near their stern ends
    key, ph = props.surge_state(t)
    sx, sy = ANCHORS_B["surge"][:2]
    out.append(Placed(props.sprites()[key], sx, sy, Z_B["surge"], scale_x=0.75, scale_y=0.75, tag="prop:surge"))
    if key in ("surge_4", "surge_2", "surge_3"):  # spray thrown off the crown at the peak, falling back
        out += props.spray(t, math.floor(t / 2.2) * 2.2 + 0.4 * 2.2, (sx, sy - 560), Z_B["surge"] - 2, n=16,
                           power=1100, spread=60, size=1.1, life=1.1, seed=f"bsurge{math.floor(t / 2.2)}")
    out += props.drips_fall(t, ANCHORS_B["drip_points"], Z_B["drips"], size=1.1, fall=420)
    if key in ("surge_2", "surge_3"):  # the drain-back: water streaming off the log ends' lower rims
        extra = [(x + dx, y + 10) for (x, y) in ANCHORS_B["drip_points"] for dx in (-40, 35)]
        out += props.drips_fall(t, extra, Z_B["drips"] - 1, period=0.5, size=0.9, fall=380, seed="drain")
    kx, ky = ANCHORS_B["knot"][:2]
    creak = 1.5 * math.sin(2 * math.pi * t / 2.2) + (2.5 * math.exp(-8 * ((t % 2.2) - 1.0) ** 2))
    out.append(Placed(Ls["knot"].sprite, kx, ky, Z_B["knot"], rotation=creak, tag="set:knot"))
    return out


def feet_b(t: float = 0.0) -> list[Placed]:
    """The captain's bare feet at the right edge of the insert, from the cast's leg sprites (needs cast)."""
    from toon.films.whale_test import cast
    sp = cast.build_sprites()
    fx, fy, fz = ANCHORS_B["feet"]
    s = ANCHORS_B["feet_scale"]
    out = []
    for key, dx, dy in (("leg_far", -150.0, -30.0), ("leg_near", 40.0, 0.0)):
        # the sole sits about 922 units below the hip pivot in the leg sprite (rig FEET_Y 962 - hip 40)
        out.append(Placed(sp[key], fx + dx * s, fy + dy * s - 922 * s, fz, scale_x=s, scale_y=s, tag="lead:feet"))
    return out


def _b_anchors():
    i7, i8 = N_LOGS - 2, N_LOGS - 1
    v7, u7, _ = _logs()[i7]
    v8, u8, _ = _logs()[i8]
    a7, a8 = v7 - BEAM / 2, v8 - BEAM / 2
    groove = QB((a7 + a8) / 2, max(u7, u8) + 30, -70)
    drips = []
    for i in (i7, i8):
        v, u0, _ = _logs()[i]
        a = v - BEAM / 2
        for th in (210, 250, 300):
            drips.append(tuple(QB(a + LOG_R * math.cos(math.radians(th)), u0, -LOG_R - LOG_R * math.sin(math.radians(th)) * -1)))
    feet_pt = QB(600, 700, 0)
    s_feet = B_F / DB(600, 700)
    return {
        "surge": (float(groove[0]), float(groove[1]), Z_B["surge"]),
        "drip_points": [tuple(map(float, d)) for d in drips],
        "knot": (-330.0, 640.0, Z_B["knot"]),
        "feet": (float(feet_pt[0]), float(feet_pt[1]), Z_B["feet"]),
        "feet_scale": float(s_feet),
        "feet_root": (float(feet_pt[0]), float(feet_pt[1]) - 962.0 * float(s_feet), Z_B["feet"]),
        "focus_knot": (-330.0, 640.0, Z_B["knot"]),
        "focus_log_ends": (float(QB(a8, u8, -LOG_R)[0]), float(QB(a8, u8, -LOG_R)[1]), Z_B["logs_near"]),
        "focus_far_log_ends": (float(QB(0, 3000, 0)[0]), float(QB(0, 3000, 0)[1]), Z_B["deck_far"]),
        "horizon_y": (0.0, B_HY, Z_B["far_sea"]),
    }


ANCHORS_B = _b_anchors()
B_CAMS = {
    "start": Camera(x=-60.0, y=-120.0, zoom=1.0, focus_z=Z_B["knot"], aperture=1.0),
    "end": Camera(x=60.0, y=-180.0, zoom=1.08, focus_z=Z_B["deck_far"], aperture=1.0),
}


# ====================================================================== SET C: from above (C5)
# Looking down past the captain's back at the raft's outer log and the open water beside it. The raft
# edge runs from the bottom right up to the top left; open water on the upper right, where the shadow
# comes in from the corner and slides under the logs.

C_EDGE_P0 = np.array([1110.0, 2100.0])          # a point on the outer side of the outer log
C_EDGE_D = np.array([-0.633, -0.774])            # along the logs (toward the top left)
C_EDGE_N = np.array([0.774, -0.633])             # out of the raft, toward the open water
Z_C = {"bed": 900.0, "caustics": 600.0, "shark": 520.0, "tint": 320.0, "darken": 315.0, "surface": 300.0,
       "raft": 50.0, "gulls": 160.0,
       "captain": 0.0}


def RC(s, w):
    """Raft-local (s along the edge, w inward from the outer side) to Set C world."""
    s = np.asarray(s, float)
    w = np.asarray(w, float)
    return C_EDGE_P0 + s[..., None] * C_EDGE_D - w[..., None] * C_EDGE_N


def _rc_poly(s0, s1, w0, w1, n=12):
    ss = np.linspace(s0, s1, n)
    return np.vstack([RC(ss, np.full(n, w0)), RC(ss[::-1], np.full(n, w1))])


def draw_c_raft(lod: Lod = CLOSE) -> Canvas:
    """z 50: the raft's edge from above: six logs with bark, grain and knots, their lit tops and violet
    groove shade, the wet outer side, rope lashings with individual turns over the outer log and rope
    ends trailing in the water, the bamboo deck further in."""
    k = 1.7
    s0, s1 = -900.0, 5200.0
    cv = Canvas((-2600, -2800, 1700, 2900), scale=0.75, pad=10)
    pen = SPen(cv, "C", "raft", k=k)
    pen.tint = WOOD_LINE
    ang = math.degrees(math.atan2(C_EDGE_D[1], C_EDGE_D[0]))
    # outer side of the outer log, seen at a slant: wet violet band with sheen and a foam waterline
    pen.reseed("side")
    side = _rc_poly(s0, s1, -70, 10, 30)
    pen.flat(blob(side, pen.rng, 2, 3, 200), VIOLET)
    for j in range(16):
        r = seeded("sheen", j)
        ss = r.uniform(s0, s1)
        pen.flat(blob(_rc_poly(ss, ss + r.uniform(80, 260), -50, -25, 6), r, 2, 2), CREAM, 0.7)
    for j in range(6):
        wj = LOG_R + 2 * LOG_R * j
        pen.reseed("Clog", j)
        poly = _rc_poly(s0 - 40 * j, s1 + 60 * j, wj - LOG_R, wj + LOG_R, 30)
        C = blob(poly, pen.rng, 1.5, 3, 300)
        pen.flat(C, GOLD)
        # shade on the inward side, with a ragged hard edge (bark and knots break it)
        rr_ = seeded("Cshade", j)
        ss = np.linspace(s0 - 500, s1 + 500, 40)
        edge_w = wj + 85 + rr_.uniform(-18, 18, 40)
        pen.split(C, np.vstack([RC(ss, edge_w), RC(ss[::-1], np.full(40, wj + LOG_R + 40))]), VIOLET)
        r = seeded("Cbark", j)
        with pen.cv.clipped(path_d(C)):
            # long grain lines along each log (3-4), knots with nail-dark eyes
            grain_lines(pen, RC(s0 - 100, wj), RC(s1 + 100, wj), -C_EDGE_N, [-130, -95, -60, -25, 15, 50], lod, rng=r,
                        piece=(40, 120), gap=(15, 45), w=W_T * 1.2)
            with pen.inked(WOOD_SHADE_LINE):
                grain_lines(pen, RC(s0 - 100, wj), RC(s1 + 100, wj), -C_EDGE_N, [120], lod, rng=r, piece=(60, 180),
                            gap=(20, 60), w=W_T)
            P_ = kit.scatter(C, int(160 * lod.dens), pen.rng, 20)
            for p in P_:
                tick_at(pen, p, ang + pen.rng.uniform(-4, 4), pen.rng.uniform(22, 60), W_T * 1.2, 0.08)
            for q in range(5):
                p = RC(r.uniform(s0, s1), wj + r.uniform(-90, 60))
                pen.line(ell(p, 20, 10, 9, a0=0, a1=330, rot=ang, closed=False), W_F)
                pen.line(ell(p, 30, 16, 9, a0=20, a1=300, rot=ang, closed=False), W_T)
                kit.cracks(pen, p + C_EDGE_D * 26, ang + r.uniform(-15, 15), 160, W_T, 1)
        with pen.inked(None if j == 0 else darker(GOLD, 0.55, warm=0.6)):
            pen.outline(C, W_C, gap_p=0.1)
    # bamboo deck further in (over logs 4 and 5)
    pen.reseed("Cdeck")
    D_ = blob(_rc_poly(s0 - 200, s1 + 400, 4 * 2 * LOG_R - 40, 6 * 2 * LOG_R + 200, 20), pen.rng, 1.5, 3, 300)
    pen.flat(D_, GOLD)
    r = seeded("Cstrips")
    w = 4 * 2 * LOG_R
    while w < 6 * 2 * LOG_R + 200:
        wd = r.uniform(70, 105)
        _ = r.uniform()
        for q in range(4):
            a_ = s0 + (s1 - s0) * q / 4 + r.uniform(20, 80)
            pen.line(np.array([RC(a_, w + wd), RC(a_ + (s1 - s0) / 4 - 120, w + wd)]), W_T, taper=(0.3, 0.3))
        for q in range(int(7 * lod.dens)):
            a_ = r.uniform(s0, s1)
            for dd in (0, 16):
                pen.line(np.array([RC(a_ + dd, w + wd * 0.15), RC(a_ + dd + 3, w + wd * 0.85)]), W_X * 1.4,
                         taper=(0.4, 0.4))
        w += wd
    edge = blob(_rc_poly(s0 - 200, s1 + 400, 4 * 2 * LOG_R - 40, 4 * 2 * LOG_R - 5, 20), pen.rng, 1, 3, 200)
    pen.flat(edge, GOLD)
    pen.split(edge, _rc_poly(s0 - 600, s1 + 600, 4 * 2 * LOG_R - 22, 4 * 2 * LOG_R + 10, 6), VIOLET)
    pen.outline(D_, W_C, gap_p=0.1)
    # lashings: a rope across all logs every ~1100 units, three turns over the outer log, an end trailing
    for q, ss in enumerate((-300.0, 900.0, 2100.0, 3300.0, 4500.0)):
        pen.reseed("Clash", q)
        path = [RC(ss, 6 * 2 * LOG_R + 100)]
        for j in range(5, -1, -1):
            wj = LOG_R + 2 * LOG_R * j
            path += [RC(ss + 6 * math.sin(j), wj + LOG_R * 0.9), RC(ss, wj), RC(ss - 6, wj - LOG_R * 0.9)]
        path.append(RC(ss, -60))
        pen.tint = None
        kit.rope_turns(pen, np.array(path), width=40, pitch=26, w=W_T, fill=CREAM)
        for t_ in (1, 2, 3):
            kit.rope_turns(pen, np.array([RC(ss + t_ * 46, 2 * LOG_R + 20), RC(ss + t_ * 46 + 4, LOG_R),
                                          RC(ss + t_ * 46, -55)]), width=38, pitch=24, w=W_T, fill=CREAM)
        if q % 2 == 0:  # loose end trailing in the water
            tail = np.array([RC(ss + 40, -60), RC(ss + 140, -260), RC(ss + 360, -380), RC(ss + 620, -420)])
            kit.rope_turns(pen, tail, width=30, pitch=22, w=W_T, fill=CREAM)
            kit.strands(pen, np.array([RC(ss + 600, -380), RC(ss + 700, -380), RC(ss + 700, -470), RC(ss + 600, -470)]),
                        8, ang + 180, (20, 40), W_T, min_dist=8)
    # waterline foam along the outer side
    pen.reseed("Cfoam")
    wl = RC(np.linspace(s0, s1, 60), np.full(60, -75.0))
    kit.dash_row(pen, wl, 120, (14, 30), 6, W_T, jitter=10, color=CREAM, opacity=1.0)
    kit.dots(pen, np.vstack([RC(np.linspace(s0, s1, 20), np.full(20, -60.0)),
                             RC(np.linspace(s1, s0, 20), np.full(20, -160.0))]), 120, r=(3, 7), color=CREAM,
             min_dist=14, opacity=1.0)
    return cv


def draw_c_surface() -> Canvas:
    """z 300: the water surface marks only (transparent elsewhere): light ripples, foam ticks and lace
    in bands that echo the raft edge, star glints. Sits over the semi-transparent tint."""
    cv = Canvas((-3000, -4200, 3600, 4200), scale=0.5, pad=0)
    pen = SPen(cv, "C", "surface", k=2.0)
    r = seeded("Csurf")
    for i in range(3600):
        x, y = r.uniform(-3000, 3600), r.uniform(-4200, 4200)
        # distance out from the raft edge: foam is busier near it
        dist = float(np.dot(np.array([x, y]) - C_EDGE_P0, C_EDGE_N))
        if dist < -200:
            continue
        near = math.exp(-max(dist, 0) / 700.0)
        kind = r.uniform()
        ln = r.uniform(26, 70)
        ang = math.degrees(math.atan2(C_EDGE_D[1], C_EDGE_D[0])) + r.uniform(-25, 25)
        p = np.array([x, y])
        if kind < 0.55:
            a = math.radians(ang)
            t = np.array([math.cos(a), math.sin(a)])
            nrm = np.array([-t[1], t[0]])
            pen.line([p - t * ln / 2, p + nrm * ln * 0.14, p + t * ln / 2], W_T, color=SKY, opacity=1.0,
                     taper=(0.45, 0.45))
            q_ = p + nrm * 9
            pen.line([q_ - t * ln * 0.35, q_ + nrm * ln * 0.1, q_ + t * ln * 0.35], W_T, color=NAVY_LINE, opacity=0.9,
                     taper=(0.45, 0.45))
        elif kind < 0.55 + 0.35 * near:
            tick_at(pen, p, ang, ln * 0.5, W_T, 0.2, color=CREAM, opacity=1.0)
        elif kind < 0.97:  # swirling light line
            a0 = r.uniform(0, 360)
            pen.line(ell(p, ln * 0.6, ln * 0.4, 8, a0=a0, a1=a0 + r.uniform(140, 260), rot=ang, closed=False), W_T,
                     color=SKY, opacity=0.9, taper=(0.4, 0.5))
        else:
            for a_, l_ in ((0, 26), (90, 26), (45, 10), (135, 10)):
                d_ = np.array([math.cos(math.radians(a_)), math.sin(math.radians(a_))])
                pen.line([p - d_ * l_, p + d_ * l_], W_T, color="#fff6ea", opacity=1.0, taper=(0.5, 0.5))
    # white foam masses along the raft's edge: scalloped lit edges (overlapping puffs), a sky-blue shade
    # underneath, swirls of light line trailing off them
    for j in range(9):
        rr = seeded("foammass", j)
        s_c = -1500 + j * 900 + rr.uniform(-200, 200)
        off = rr.uniform(60, 260)
        ln = rr.uniform(280, 700)
        qs = np.linspace(-ln / 2, ln / 2, 9)
        cen = [RC(s_c + q, -off - 40 * math.sin(q / 120)) for q in qs]
        th = rr.uniform(40, 80) * np.sin(np.linspace(0.15, math.pi - 0.15, 9)) ** 0.6
        outer = [np.asarray(c) + C_EDGE_N * t_ for c, t_ in zip(cen, th)]
        inner = [np.asarray(c) - C_EDGE_N * t_ * 0.6 for c, t_ in zip(cen, th)]
        M_ = _blob(np.vstack([outer, inner[::-1]]), rr, 4, 3, 120)
        pen.flat(M_, CREAM)
        pen.split(M_, np.vstack([inner, [np.asarray(c) + C_EDGE_N * 4 for c in cen][::-1]]), SKY, opacity=0.8)
        for c, t_ in zip(outer[1:-1], th[1:-1]):  # scalloped lit edge on the water side
            rad = rr.uniform(16, 30)
            pen.flat(_blob(ell(c, rad, rad * 0.8, 12), rr, 1, 2, 30), CREAM)
        for q in range(3):
            c = cen[rr.integers(0, len(cen))]
            a0 = rr.uniform(0, 360)
            pen.line(ell(np.asarray(c) + C_EDGE_N * rr.uniform(60, 160), rr.uniform(50, 110), rr.uniform(30, 60), 10,
                         a0=a0, a1=a0 + 220, closed=False), W_T * 1.2, color=CREAM, opacity=0.9, taper=(0.3, 0.6))
    # foam lace bands roughly parallel to the edge (where the swell has slapped the logs)
    for j, off in enumerate((120.0, 330.0, 700.0)):
        rr = seeded("lace", j)
        ss = np.linspace(-3000, 6000, 80)
        pts = RC(ss, np.full(80, -off)) + rr.uniform(-25, 25, (80, 2))
        for q in range(0, 78, 3):
            if rr.uniform() < 0.6 - 0.15 * j:
                pen.line(pts[q:q + 3], W_T * 1.2, color=CREAM, opacity=1.0, taper=(0.4, 0.4))
    return cv


SHARK_STATES = (-1.0, 0.0, 1.0)
SHARK_LEN = 3600.0


def _shark_outline(sway: float) -> tuple[np.ndarray, callable]:
    """Top view of a whale shark, head toward +x, centred at 0. sway bends the rear body sideways."""
    L = SHARK_LEN

    def bend(P_):
        P_ = np.asarray(P_, float).copy()
        u = np.clip((L * 0.15 - P_[:, 0]) / (L * 0.65), 0, None)
        P_[:, 1] += sway * 420.0 * u ** 2
        # the head counter-turns a touch
        h = np.clip((P_[:, 0] - L * 0.2) / (L * 0.3), 0, None)
        P_[:, 1] -= sway * 40.0 * h
        return P_

    xs = np.array([L * 0.5, L * 0.46, L * 0.35, L * 0.2, L * 0.0, -L * 0.2, -L * 0.33, -L * 0.38])
    hw = np.array([250, 300, 335, 340, 300, 190, 75, 60])
    upper = np.stack([xs, -hw], 1)
    lower = np.stack([xs[::-1], hw[::-1]], 1)
    front = np.array([[L * 0.52, -150], [L * 0.53, 0], [L * 0.52, 150]])
    # caudal fin from above: a forked, swept shape behind the stalk
    tail = np.array([[-L * 0.38, -60], [-L * 0.43, -180], [-L * 0.5, -260], [-L * 0.47, -60], [-L * 0.5, 40],
                     [-L * 0.44, 120], [-L * 0.38, 60]])
    body = np.vstack([front[1:], upper[::-1][::-1][0:0], upper[::-1] * [1, 1]])
    body = np.vstack([front[2:], lower[::-1][::-1][0:0]])
    outline = np.vstack([front[1:2], upper[1:], tail, lower[:-1], front[2:]])
    return bend(outline), bend


def draw_c_shark(sway: float) -> Canvas:
    """The shadow: a whale shark seen from above through the water, green-black with faint rows of pale
    spots and stripes, pectoral fins, two dorsal fins, a forked tail, and a wider dark halo of shadowed
    water round it. Pivot (0, 0) = mid body; head toward +x."""
    cv = Canvas((-2300, -1350, 2300, 1350), scale=0.4, pad=10)
    pen = SPen(cv, "C", "shark", f"{sway:+.0f}", k=3.0)
    O, bend = _shark_outline(sway)
    L = SHARK_LEN
    pen.reseed("halo")
    halo = _blob(bend(np.vstack([ell((L * 0.05, 0), L * 0.62, 950, 40)])), pen.rng, 40, 20, 1200)
    pen.flat(halo, DEEP, 0.22)
    pen.flat(_blob(bend(ell((L * 0.05, 0), L * 0.56, 650, 40)), pen.rng, 30, 20, 1000), DEEP, 0.22)
    for side in (-1, 1):  # pectoral fins, swept back
        fin = bend(np.array([[L * 0.27, side * 280], [L * 0.21, side * 640], [L * 0.15, side * 730], [L * 0.12, side * 670],
                             [L * 0.12, side * 300]]))
        pen.flat(_blob(fin, pen.rng, 6, 5, 200), DEEP, 0.92)
        fin2 = bend(np.array([[-L * 0.2, side * 160], [-L * 0.25, side * 330], [-L * 0.28, side * 300],
                              [-L * 0.27, side * 150]]))
        pen.flat(_blob(fin2, pen.rng, 4, 5, 200), DEEP, 0.92)
    C = _blob(O, pen.rng, 6, 6, 400)
    pen.flat(C, DEEP, 0.92)
    # dorsal fins (seen from above as long slivers along the spine), slightly lighter
    for x0, x1, w in ((L * 0.02, -L * 0.14, 70), (-L * 0.24, -L * 0.3, 40)):
        d = bend(np.array([[x0, 0], [(x0 + x1) / 2, -w], [x1, 0], [(x0 + x1) / 2, w * 0.6]]))
        pen.flat(_blob(d, pen.rng, 2, 4, 100), COBALT, 0.45)
    # pale markings: lengthwise stripes and rows of spots, faint
    with pen.cv.clipped(path_d(C)):
        for yy in (-220, -120, 0, 120, 220):
            xs = np.linspace(-L * 0.36, L * 0.4, 20)
            pen.line(bend(np.stack([xs, yy * (1 - np.clip((-xs - L * 0.1) / (L * 0.4), 0, 0.7))], 1)), 4.0, color=LILAC,
                     opacity=0.18, taper=(0.3, 0.3))
        r = seeded("spots")
        for xx in np.arange(-L * 0.34, L * 0.5, 95):
            for yy in np.arange(-300, 310, 90):
                if r.uniform() < 0.7:
                    p = bend(np.array([[xx + r.uniform(-20, 20) + (yy % 180) * 0.25, yy + r.uniform(-15, 15)]]))[0]
                    rr = r.uniform(13, 24) * (0.7 if xx > L * 0.35 else 1)
                    pen.flat(ell(p, rr, rr * 0.85, 8), LILAC, 0.5)
    # mouth line and eyes at the front corners
    m = bend(np.array([[L * 0.5, -200], [L * 0.525, 0], [L * 0.5, 200]]))
    pen.line(m, 7.0, color=DEEP, opacity=1.0)
    for side in (-1, 1):
        e = bend(np.array([[L * 0.44, side * 255]]))[0]
        pen.flat(ell(e, 16, 12, 8), LILAC, 0.5)
    return cv


@lru_cache(maxsize=None)
def c_layers() -> dict[str, Layer]:
    t0 = time.perf_counter()
    L = {}
    L["raft"] = Layer("raft", Z_C["raft"], draw_c_raft().sprite("C_raft", (0, 0)))
    L["surface"] = Layer("surface", Z_C["surface"], draw_c_surface().sprite("C_surface", (0, 0)))
    cv = Canvas((-5000, -6000, 5000, 6000), scale=0.02, pad=0)
    cv.fill(path_d(A((-5100, -6100), (5100, -6100), (5100, 6100), (-5100, 6100))), COBALT)
    L["tint"] = Layer("tint", Z_C["tint"], cv.sprite("C_tint", (0, 0)))
    cv = Canvas((-5500, -6500, 5500, 6500), scale=0.08, pad=0)
    pen = SPen(cv, "C", "bed", k=12)
    pen.flat(A((-5600, -6600), (5600, -6600), (5600, 6600), (-5600, 6600)), COBALT)
    r = seeded("caustic")
    for i in range(900):  # faint caustic cells of light on the depths: short bent ticks
        p = np.array([r.uniform(-5500, 5500), r.uniform(-6500, 6500)])
        a_ = r.uniform(0, 2 * math.pi)
        d_ = np.array([math.cos(a_), math.sin(a_)]) * r.uniform(60, 140)
        pen.line(np.array([p - d_, p + np.array([-d_[1], d_[0]]) * 0.3, p + d_]), 0.5, color=SKY, opacity=0.25,
                 taper=(0.4, 0.4))
    L["bed"] = Layer("bed", Z_C["bed"], cv.sprite("C_bed", (0, 0)))
    for i, sw in enumerate(SHARK_STATES):
        L[f"shark_{i}"] = Layer(f"shark_{i}", Z_C["shark"], draw_c_shark(sw).sprite(f"C_shark_{i}", (0, 0)))
    c_layers.timing = time.perf_counter() - t0
    return L


C_SHARK_PATH = (np.array([3000.0, -3700.0]), np.array([600.0, 100.0]), np.array([-2700.0, 2700.0]))


def shark_pose(progress: float, t: float = 0.0):
    """(x, y, rotation, sprite index) of the shadow for progress 0..1 along its pass (in from the top-right
    corner, under the raft, out past the bottom-left), with a slow tail sway in time t."""
    p = min(1.0, max(0.0, progress))
    a, b, c = C_SHARK_PATH
    pos = (1 - p) ** 2 * a + 2 * (1 - p) * p * b + p * p * c
    vel = 2 * (1 - p) * (b - a) + 2 * p * (c - b)
    rot = math.degrees(math.atan2(vel[1], vel[0]))
    ph = (t / 2.4) % 1.0
    idx = (1, 2, 1, 0)[int(ph * 4) % 4]
    return float(pos[0]), float(pos[1]), rot, idx


def shadow_darkness(progress: float) -> float:
    """How dark the water goes as the shadow passes (0..1): builds as it slides in beside the raft, peaks
    while it is under the logs, eases as it leaves."""
    p = min(1.0, max(0.0, progress))
    return smooth(0.18, 0.55, p) * (1.0 - 0.6 * smooth(0.85, 1.0, p))


def set_c(t: float, cam: Camera | None = None, shadow: float = 0.5, scatter_t0: float | None = 0.6,
          tint: float = 0.5, darken: float | None = None, caustics: bool = True) -> list[Placed]:
    """Every Set C layer for time t. `shadow` is the shark's progress 0..1 (0 = off the top-right corner,
    ~0.45 = right beside the raft, 0.7 = under the logs, 1 = gone past the bottom-left). `tint` is the
    opacity of the water over the shadow. Gulls over the water scatter at scatter_t0 seconds.
    darken: the darkening pass (water under and round the shadow goes deeper, surface marks dim);
    None = automatic from `shadow` (shadow_darkness), 0 = off. caustics: faint light ripples on the
    depths, hidden wherever the shadow lies over them."""
    Ls = c_layers()
    dk = shadow_darkness(shadow) if darken is None else max(0.0, min(1.0, darken))
    out = [Placed(Ls["bed"].sprite, 0, 0, Z_C["bed"], tag="set:bed")]
    if caustics:
        cx = 60 * math.sin(2 * math.pi * t / 4.0)
        cy = 40 * math.cos(2 * math.pi * t / 5.0)
        ci = int(t * 6) % 3
        out.append(Placed(c_caustics()[ci], cx, cy, Z_C["caustics"], opacity=0.5 * (1 - 0.5 * dk), blend="add",
                          tag="set:caustics"))
    x, y, rot, idx = shark_pose(shadow, t)
    out.append(Placed(Ls[f"shark_{idx}"].sprite, x, y, Z_C["shark"], rotation=rot, tag="set:shadow"))
    out.append(Placed(Ls["tint"].sprite, 0, 0, Z_C["tint"], opacity=min(0.9, tint + 0.15 * dk), tag="set:tint"))
    if dk > 0.002:  # the water round the shadow goes deeper: a broad soft-edged dark that rides with it
        out.append(Placed(c_dark_halo(), x, y, Z_C["darken"], rotation=rot, opacity=0.5 * dk, tag="set:darken"))
    # the surface marks drift slowly with the swell and dim as the water darkens
    dx = 18 * math.sin(2 * math.pi * t / 3.1)
    dy = 12 * math.sin(2 * math.pi * t / 2.3 + 1)
    out.append(Placed(Ls["surface"].sprite, dx, dy, Z_C["surface"], opacity=1.0 - 0.55 * dk, tag="set:surface"))
    out.append(Placed(Ls["raft"].sprite, 0, 0.0 + 6 * math.sin(2 * math.pi * t / 2.6), Z_C["raft"],
                      rotation=0.25 * math.sin(2 * math.pi * t / 3.3), tag="set:raft"))
    out += props.gull_flock(t, centre=(700.0, -900.0), z=Z_C["gulls"], n=4, radius=500, size=1.6,
                            scatter_t0=scatter_t0, scatter_speed=1500.0, seed="flockC")
    # small slaps of foam lace along the outer log, each fading in and out on its own beat
    for i in range(5):
        ph = (t / 1.7 + hsh("slap", i)) % 1.0
        p = RC(200 + 900 * i + 150 * math.sin(i), -95)
        out.append(Placed(c_slap(i % 2), float(p[0]), float(p[1]), Z_C["raft"] - 2,
                          rotation=math.degrees(math.atan2(C_EDGE_D[1], C_EDGE_D[0])),
                          opacity=math.sin(math.pi * ph) ** 2, tag="set:slap"))
    return out


@lru_cache(maxsize=None)
def c_slap(i: int) -> Sprite:
    """A thin slap of foam lace against the log (a short broken cream line with a few dots), along +x."""
    cv = Canvas((-260, -40, 260, 40), scale=1.0, pad=8)
    pen = SPen(cv, "C", "slap", i, k=1.6)
    xs = np.linspace(-240, 240, 9)
    ys = 10 * np.sin(xs / 60 + i) + 6
    pen.broken(np.stack([xs, ys], 1), W_T, pieces=3, gap=0.12, color=CREAM, opacity=1.0)
    pen.broken(np.stack([xs * 0.7, ys * 0.5 + 22], 1), W_T * 0.8, pieces=2, gap=0.2, color=CREAM, opacity=1.0)
    kit.dots(pen, A((-200, 18), (200, 18), (200, 36), (-200, 36)), 6, r=(2, 4), color=CREAM, min_dist=20, opacity=1)
    return cv.sprite(f"C_slap_{i}", (0, 0))


@lru_cache(maxsize=None)
def c_dark_halo() -> Sprite:
    """The darkening pass: a broad green-black shape round the shadow (shark-aligned, head toward +x), with
    stepped flat edges (three nested shapes) rather than a gradient."""
    L = SHARK_LEN
    cv = Canvas((-L * 0.95, -1500, L * 0.95, 1500), scale=0.15, pad=10)
    pen = SPen(cv, "C", "darkhalo", k=8)
    for j, (sx, sy, op) in enumerate(((0.92, 1450, 0.35), (0.78, 1150, 0.35), (0.64, 850, 0.4))):
        pen.reseed("dh", j)
        pen.flat(_blob(ell((L * 0.05, 0), L * sx, sy, 40), pen.rng, 60, 40, 2400), DEEP, op)
    return cv.sprite("C_dark_halo", (0, 0))


@lru_cache(maxsize=None)
def c_caustics() -> list[Sprite]:
    """Faint caustic light on the depths: a loose net of bent pale lines, three states that shuffle."""
    out = []
    for st in range(3):
        cv = Canvas((-4200, -5200, 4200, 5200), scale=0.12, pad=0)
        pen = SPen(cv, "C", "caustic", st, k=6)
        r = seeded("caustic2", st)
        for i in range(700):
            p = np.array([r.uniform(-4200, 4200), r.uniform(-5200, 5200)])
            pts = [p]
            a_ = r.uniform(0, 2 * math.pi)
            for q in range(3):
                a_ += r.uniform(-1.2, 1.2)
                pts.append(pts[-1] + np.array([math.cos(a_), math.sin(a_)]) * r.uniform(50, 120))
            pen.line(np.array(pts), 0.5, color=SKY, opacity=0.55, taper=(0.4, 0.4))
        out.append(cv.sprite(f"C_caustics_{st}", (0, 0)))
    return out


ANCHORS_C = {
    "captain_root": (60.0, 1700.0, 0.0),    # cast.pose(back=True, root=...): head and shoulders low in frame
    "focus_shoulder": (300.0, 1250.0, 0.0),
    "focus_raft_edge": tuple(map(float, RC(1500.0, 150.0))) + (Z_C["raft"],),
    "focus_shadow": (600.0, -400.0, Z_C["shark"]),
    "focus_surface": (600.0, -400.0, Z_C["surface"]),
}
C_CAMS = {
    "start": Camera(x=60.0, y=200.0, zoom=0.62, focus_z=0.0, aperture=0.8),
    "end": Camera(x=0.0, y=250.0, zoom=0.8, focus_z=Z_C["shark"], aperture=0.8),
}


# ====================================================================== safe camera bounds

def coverage_layers(name: str) -> list[tuple[str, float, tuple]]:
    """The layers that must fill the frame for each set (label, z, world extents x0, y0, x1, y1).
    Set A / B: the sky above the horizon and the far sea below it (the background colour is SKY, so a
    sliver between them never shows). Set C: the sea bed and the water tint."""
    if name == "a":
        L = a_layers("close")
        return [("sky", Z_A["sky"], L["sky"].extent()), ("far_sea", Z_A["far_sea"], L["far_sea"].extent())]
    if name == "b":
        sky, far = _b_sky_sea()
        return [("sky", Z_B["sky"], Layer("s", Z_B["sky"], sky).extent()),
                ("far_sea", Z_B["far_sea"], Layer("f", Z_B["far_sea"], far).extent())]
    L = c_layers()
    return [("bed", Z_C["bed"], L["bed"].extent()), ("tint", Z_C["tint"], L["tint"].extent())]


def safe_bounds(name: str, zoom: float, margin: float = 30.0) -> dict:
    """Camera-centre limits at a zoom so that no edge of the set shows (roll 0; keep `margin` px of slack
    for shake). Returns {layer: (x0, x1, y0, y1) or None, 'camera': combined (x0, x1, y0, y1)}.
    For A and B the top limit comes from the sky and the bottom limit from the far sea."""
    out = {}
    for lab, z, ext in coverage_layers(name):
        out[lab] = cam_range(ext, z, zoom, margin)
    if name in ("a", "b"):
        s, f = out["sky"], out["far_sea"]
        if s and f:
            out["camera"] = (max(s[0], f[0]), min(s[1], f[1]), s[2], f[3])
        else:
            out["camera"] = None
    else:
        b, t = out["bed"], out["tint"]
        out["camera"] = (max(b[0], t[0]), min(b[1], t[1]), max(b[2], t[2]), min(b[3], t[3])) if b and t else None
    return out


def horizon_check(zooms=(0.06, 0.1, 0.22, 0.5, 1.0, 2.5, 4.0), xs=(-1500, 4500), ys=(-5000, 1500)) -> list:
    """Every (camera, band) where a Set A swell band's crest would show above the horizon on screen."""
    bad = []
    hy = _horizon_y()
    for zm in zooms:
        for cx in xs:
            for cy in ys:
                cam = Camera(x=cx, y=cy, zoom=zm)
                h = screen_of(0, hy, Z_A["far_sea"], cam)[1]
                for spec in _a_band_specs(False):
                    c = screen_of(0, spec.crest_y - spec.amp * 1.3, spec.z, cam)[1]
                    if c < h - 2 and -50 < h < HEIGHT + 50:
                        bad.append((zm, cx, cy, spec.name, round(c), round(h)))
    return bad
