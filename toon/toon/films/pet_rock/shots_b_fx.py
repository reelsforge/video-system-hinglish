"""Small code-drawn sprites the second half (shots_b) needs on top of the asset modules: flat cards with a soft
light, a dust puff, phone ring arcs, the living-room wall with a TV-shaped hole, a wedge under the ramp, a
counter top seen from above. Everything is drawn in code (numpy / toon.draw.svg), cached in memory, built by
prewarm() before the renderer forks."""
from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np

from toon.core import Sprite
from toon.draw.svg import Canvas
from toon.films.pet_rock.props_kit import ellipse_d, outlined, poly_d, rrect_d, svg_path
from toon.films.pet_rock.props import TV_SCREEN

TV_R = 74.0                      # the TV screen hole's corner radius (props tv_frame)

INK = "#331709"


def _hex(c: str) -> np.ndarray:
    c = c.lstrip("#")
    return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], np.float32)


@lru_cache(maxsize=None)
def card(name: str, base: str, glow: str, w: float = 1500.0, h: float = 2500.0, gx: float = 0.5, gy: float = 0.42,
         gr: float = 0.45, vignette: float = 0.35, ppu: float = 0.3) -> Sprite:
    """A flat colour card w x h units (pivot at its centre) with a soft radial light at (gx, gy) of radius gr
    (fractions of the width) and a darkened rim. Low resolution: it is all gradients."""
    W, H = int(w * ppu), int(h * ppu)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.hypot(xx / W - gx, (yy / H - gy) * H / W) / gr
    g = np.exp(-d * d * 1.6)[..., None]
    b, gl = _hex(base), _hex(glow)
    rgb = b * (1 - g) + gl * g
    v = np.hypot((xx / W - 0.5) * 2, (yy / H - 0.5) * 2) / math.sqrt(2)
    rgb *= (1.0 - vignette * np.clip(v, 0, 1) ** 2)[..., None]
    rgba = np.dstack([np.clip(rgb, 0, 255), np.full((H, W), 255, np.float32)]).astype(np.uint8)
    return Sprite(f"sb_card_{name}", rgba, (W / 2, H / 2), ppu)


@lru_cache(maxsize=None)
def puff() -> Sprite:
    """A soft round dust puff, 80 units across at scale 1 (pivot at its centre)."""
    n = 96
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    r = np.hypot(xx - n / 2, yy - n / 2) / (n / 2)
    a = np.clip(1 - r, 0, 1) ** 1.6
    rgba = np.zeros((n, n, 4), np.uint8)
    rgba[..., :3] = (236, 214, 178)
    rgba[..., 3] = (a * 255).astype(np.uint8)
    return Sprite("sb_puff", rgba, (n / 2, n / 2), n / 80.0)


@lru_cache(maxsize=None)
def ring_arcs() -> Sprite:
    """Three cartoon ring arcs (a phone ringing off screen), opening toward the lower left; pivot = the arcs'
    common centre (the bell, off the corner)."""
    cv = Canvas((-215, -10, 10, 215), scale=2.0, pad=4)
    for k, r in enumerate((90.0, 140.0, 190.0)):
        a0, a1 = math.radians(100), math.radians(170)
        p0 = (r * math.cos(a0), r * math.sin(a0))
        p1 = (r * math.cos(a1), r * math.sin(a1))
        d = f"M{p0[0]:.1f},{p0[1]:.1f} A{r:.1f},{r:.1f} 0 0 1 {p1[0]:.1f},{p1[1]:.1f}"
        svg_path(cv, d, stroke=INK, w=22.0 - 3 * k)
        svg_path(cv, d, stroke="#ffe21a", w=12.0 - 2 * k)
    return cv.sprite("sb_ring_arcs", (0.0, 0.0))


# the living-room wall around the TV (S23): 1970s plum with a faint stripe and a printed dot, a skirting board
# and a gold carpet below the TV legs. Pivot = the TV screen centre; units = the TV's own units (scale with it).
WALL, WALL2, WALL_DOT = "#71467c", "#7b5088", "#9a6aa3"
CARPET, CARPET2, SKIRT = "#fb8821", "#e0741a", "#4a2a3e"


@lru_cache(maxsize=None)
def tv_wall(floor_y: float = 410.0, w: float = 2000.0, h: float = 3200.0, ppu: float = 0.7, grow: float = 34.0) -> Sprite:
    W, H = int(w * ppu), int(h * ppu)
    cx, cy = W / 2, H * 0.40
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ux, uy = (xx - cx) / ppu, (yy - cy) / ppu          # units from the screen centre
    rgb = np.empty((H, W, 3), np.float32)
    rgb[:] = _hex(WALL)
    stripe = ((ux + 4000) % 120.0) < 60.0
    rgb[stripe] = _hex(WALL2)
    # a small printed diamond in the middle of every other stripe
    dx = np.abs(((ux + 4000) % 120.0) - 30.0)
    dy = np.abs(((uy + 4000) % 90.0) - 45.0)
    dot = (dx + dy < 9.0) & stripe
    rgb[dot] = _hex(WALL_DOT)
    # a warm lamp-lit falloff on the wall, darker toward the corners
    lit = np.exp(-((ux / 900.0) ** 2 + ((uy + 120) / 1300.0) ** 2))
    rgb *= (0.78 + 0.26 * lit)[..., None]
    floor = uy >= floor_y
    t = np.clip((uy - floor_y) / 900.0, 0, 1)
    carpet = _hex(CARPET) * (1 - t[..., None]) + _hex(CARPET2) * t[..., None]
    rgb[floor] = carpet[floor] * (0.8 + 0.2 * lit[floor])[..., None]
    sk = (uy >= floor_y - 34) & (uy < floor_y)
    rgb[sk] = _hex(SKIRT)
    # a soft shadow the cabinet throws on the wall (offset down-right), hole cut after
    sh = np.exp(-(np.maximum(np.abs(ux - 40) - 470, 0) ** 2 + np.maximum(np.abs(uy - 30) - 340, 0) ** 2) / (2 * 60.0 ** 2))
    rgb *= (1.0 - 0.35 * sh * (uy < floor_y))[..., None]
    a = np.full((H, W), 255, np.uint8)
    hw, hh = TV_SCREEN[0] / 2 + grow, TV_SCREEN[1] / 2 + grow
    r = TV_R + grow
    qx = np.maximum(np.abs(ux) - (hw - r), 0)
    qy = np.maximum(np.abs(uy) - (hh - r), 0)
    inside = np.hypot(qx, qy) - r
    a = (np.clip(inside * ppu + 0.5, 0, 1) * 255).astype(np.uint8)
    rgba = np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), a])
    return Sprite("sb_tv_wall", rgba, (cx, cy), ppu)


@lru_cache(maxsize=None)
def wedge() -> Sprite:
    """A pink pencil eraser lying on its side, 92 x 34 units, pivot = its base centre (props the ramp up)."""
    cv = Canvas((-50, -40, 50, 4), scale=5.0, pad=3)
    outlined(cv, rrect_d(-46, -34, 46, 0, 9), "#f0939a", INK, 3.4)
    svg_path(cv, rrect_d(-38, -30, 30, -22, 4), fill="#f8c2c4", opacity=0.9)
    svg_path(cv, poly_d([(-46, -10), (46, -10)], closed=False), stroke="#c86a74", w=2.0)
    return cv.sprite("sb_wedge", (0.0, 0.0))


@lru_cache(maxsize=None)
def counter_top(w: float = 1500.0, h: float = 2500.0, ppu: float = 0.5) -> Sprite:
    """The store counter's polished wood seen from straight above (S21 insert): long grain, a soft sheen."""
    W, H = int(w * ppu), int(h * ppu)
    rng = np.random.default_rng(11)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    base = _hex("#8a4f2c")
    wav = np.zeros((H, W), np.float32)
    for k in range(9):
        f, ph, amp = rng.uniform(0.004, 0.02), rng.uniform(0, 6.3), rng.uniform(3, 14)
        wav += np.sin(xx / ppu * f * 0.3 + ph) * amp
    grain = np.sin((yy / ppu + wav) * 0.11) * 0.5 + 0.5
    grain2 = np.sin((yy / ppu + wav * 1.7) * 0.031 + 1.0) * 0.5 + 0.5
    rgb = base[None, None] * (0.84 + 0.12 * grain[..., None] + 0.1 * grain2[..., None])
    sheen = np.exp(-(((xx / W - 0.62) * 2.2) ** 2 + ((yy / H - 0.35) * 3.0) ** 2))
    rgb += sheen[..., None] * np.array([60, 45, 30], np.float32)
    v = np.hypot((xx / W - 0.5) * 2, (yy / H - 0.5) * 2) / math.sqrt(2)
    rgb *= (1.0 - 0.4 * np.clip(v, 0, 1) ** 2)[..., None]
    rgba = np.dstack([np.clip(rgb, 0, 255), np.full((H, W), 255, np.float32)]).astype(np.uint8)
    return Sprite("sb_counter_top", rgba, (W / 2, H / 2), ppu)


@lru_cache(maxsize=None)
def glow(name: str, color=(255, 214, 150), r_px: int = 160) -> Sprite:
    """A soft additive glow disc (pivot centre), 2 * r_px units across at scale 1."""
    n = 2 * r_px
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    d = np.hypot(xx - r_px, yy - r_px) / r_px
    a = np.exp(-d * d * 3.0) * np.clip(1 - d, 0, 1)
    rgba = np.zeros((n, n, 4), np.uint8)
    rgba[..., :3] = color
    rgba[..., 3] = (a * 255).astype(np.uint8)
    return Sprite(f"sb_glow_{name}", rgba, (r_px, r_px), 1.0)


def prewarm() -> None:
    puff()
    ring_arcs()
    tv_wall()
    wedge()
    counter_top()
