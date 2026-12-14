"""Light as shape: rim light from alpha, soft light shafts with dust motes, star-flare glints with a
pop, and localised bloom. Everything returns ordinary Sprites / Placed so it composites (and gets
depth of field) like any other layer. Pixel sizes are at 1080 wide (output px at zoom 1).

    lit = rim_light_placed(head_placed, direction=(1, -0.4))          # cream line + warm glow
    shaft = light_shaft(width=420, length=2300, angle=24)
    placed += [Placed(shaft, x, y, z=300, blend="add", opacity=shaft_opacity(i))]
    placed += dust_motes(i, box=(-400, -600, 300, 900), z=280, seed=2)
    placed += glint(i, t0=word_frame, x=..., y=..., z=-6)               # star flare pop
    placed += [bloom_placed(lamp_placed)]                                 # local glow on a light
"""
from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache

import cv2
import numpy as np

from ..core import Placed, Sprite
from .anim import fbm1d, noise1d
from .timebase import fps

CREAM_YELLOW = (255, 238, 170)
WARM_GLOW = (255, 150, 80)


def _rgba(color, alpha: np.ndarray) -> np.ndarray:
    out = np.zeros(alpha.shape + (4,), np.uint8)
    out[..., 0], out[..., 1], out[..., 2] = color
    out[..., 3] = np.clip(alpha * 255 + 0.5, 0, 255).astype(np.uint8)
    return out


_RIM: dict = {}


def rim_light(sprite: Sprite, direction=(1.0, -0.5), line_px: float = 5.0, glow_px: float = 12.0,
              line_color=CREAM_YELLOW, glow_color=WARM_GLOW, glow_strength: float = 0.85,
              outside: bool = True) -> tuple[Sprite, Sprite]:
    """Derive a rim from a sprite's alpha. `direction` points TOWARD the light (screen space, y down).
    Returns (line, glow): the line is a 4-6 px cream-yellow band hugging the lit edge just OUTSIDE
    the ink outline (as in the reference; outside=False puts it inside the silhouette), drawn with
    blend="normal" right after the sprite; the glow is a 9-15 px warm spill across that edge
    (blend="add"). Cached per sprite."""
    key = (id(sprite.rgba), tuple(direction), line_px, glow_px, line_color, glow_color, glow_strength, outside)
    if key in _RIM and _RIM[key][0] is sprite.rgba:
        return _RIM[key][1]
    k = sprite.px_per_unit
    a = sprite.rgba[..., 3].astype(np.float32) / 255.0
    dx, dy = direction
    n = math.hypot(dx, dy) or 1.0
    ox, oy = dx / n * line_px * k, dy / n * line_px * k
    sg = 1.0 if outside else -1.0
    # outside: pixels whose neighbour one line-width AWAY from the light is inside the shape
    M = np.float32([[1, 0, sg * ox], [0, 1, sg * oy]])
    shifted = cv2.warpAffine(a, M, (a.shape[1], a.shape[0]), flags=cv2.INTER_LINEAR, borderValue=0)
    line = np.clip(shifted - a, 0, 1) if outside else np.clip(a - shifted, 0, 1)
    line = cv2.GaussianBlur(line, (0, 0), 0.6 * k)
    if not outside:
        line *= a
    glow = cv2.GaussianBlur(line, (0, 0), glow_px * k * 0.5)
    glow = np.clip(glow / max(glow.max(), 1e-4), 0, 1) * glow_strength
    out = (Sprite(sprite.name + "_rim", _rgba(line_color, np.clip(line * 1.4, 0, 1)), sprite.pivot, k),
           Sprite(sprite.name + "_rimglow", _rgba(glow_color, glow), sprite.pivot, k))
    _RIM[key] = (sprite.rgba, out)
    return out


def rim_light_placed(p: Placed, direction=(1.0, -0.5), opacity: float = 1.0, **kw) -> list[Placed]:
    """Rim line + glow Placed copies that follow `p` exactly (insert them right after p)."""
    line, glow = rim_light(p.sprite, direction, **kw)
    return [replace(p, sprite=line, opacity=p.opacity * opacity, blend="normal", tag=p.tag + ":rim"),
            replace(p, sprite=glow, opacity=p.opacity * opacity, blend="add", z=p.z - 0.01, tag=p.tag + ":rimglow")]


@lru_cache(maxsize=32)
def light_shaft(width: float = 420.0, length: float = 2300.0, spread: float = 1.6, softness: float = 0.18,
                color=(255, 236, 196), strength: float = 0.55, falloff: float = 0.6, ppu: float = 0.5) -> Sprite:
    """A soft translucent beam (use blend="add"). The pivot is the top centre (the window); it
    widens by `spread` along `length` and fades by `falloff`. Rotate with Placed.rotation."""
    w_end = width * spread
    W, H = int(w_end * ppu * (1 + 2 * softness)) + 8, int(length * ppu) + 8
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    v = yy / H
    half = (width + (w_end - width) * v) * ppu / 2
    cx = W / 2
    d = np.abs(xx - cx) / np.maximum(half, 1)
    edge = np.clip((1 + softness - d) / (2 * softness), 0, 1)
    edge = edge * edge * (3 - 2 * edge)
    a = edge * (1 - falloff * v) * strength * np.clip(v * 12, 0, 1)
    return Sprite(f"shaft_{int(width)}", _rgba(color, a), (W / 2, 0), ppu)


def shaft_opacity(i: int, base: float = 0.85, amount: float = 0.15, seed: int = 0) -> float:
    """Slow breathing of a shaft's strength (clouds passing)."""
    return base + amount * fbm1d(i / fps() * 0.25, seed)


def shaft_drift(i: int, amp_deg: float = 1.2, seed: int = 0) -> float:
    """Slow rotation drift for a shaft, degrees."""
    return amp_deg * fbm1d(i / fps() * 0.12, seed + 3)


@lru_cache(maxsize=4)
def _mote_sprite(radius_px: float = 3.0) -> Sprite:
    R = int(radius_px * 4) + 2
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32)
    a = np.exp(-(xx * xx + yy * yy) / (2 * (radius_px * 2 * 0.6) ** 2))
    return Sprite("mote", _rgba((255, 246, 220), a), (R, R), 2.0)


def dust_motes(i: int, box=(-300, -600, 300, 900), z: float = 250.0, n: int = 26, seed: int = 0,
               shaft_angle_deg: float | None = None, brightness: float = 0.8) -> list[Placed]:
    """Dust motes drifting slowly inside `box` (world units at depth z), twinkling, add blend.
    If shaft_angle_deg is given, motes only show near the shaft's centre line through the box."""
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = box
    s = i / fps()
    out = []
    for k in range(n):
        px, py = rng.uniform(x0, x1), rng.uniform(y0, y1)
        sp = rng.uniform(4, 14)
        x = x0 + (px - x0 + 8 * noise1d(s * 0.3, seed + k) * 4 + s * sp * 0.6) % (x1 - x0)
        y = y0 + (py - y0 + s * sp) % (y1 - y0)
        tw = 0.5 + 0.5 * math.sin(s * rng.uniform(1.5, 4.0) + rng.uniform(0, 6.28))
        op = brightness * tw * rng.uniform(0.4, 1.0)
        if shaft_angle_deg is not None:
            a = math.radians(shaft_angle_deg)
            cxl = (x0 + x1) / 2 + math.tan(a) * (y - y0)
            op *= max(0.0, 1 - abs(x - cxl) / ((x1 - x0) * 0.35))
        if op > 0.02:
            sc = rng.uniform(0.6, 1.4)
            out.append(Placed(_mote_sprite(), x, y, z=z + rng.uniform(-40, 40), scale_x=sc, scale_y=sc,
                              opacity=op, blend="add", tag="mote"))
    return out


@lru_cache(maxsize=8)
def star_flare(size_px: float = 70.0, rays: int = 4, color=(255, 248, 220)) -> Sprite:
    """A star-flare glint: thin tapered rays plus a soft core (add blend)."""
    k = 2.0
    R = int(size_px * k)
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32)
    r = np.sqrt(xx * xx + yy * yy) / R
    th = np.arctan2(yy, xx)
    a = np.zeros_like(r)
    lines = max(1, rays // 2)  # each line through the centre makes two opposite rays
    for j in range(lines):
        ang = j * math.pi / lines
        d = np.abs(np.sin(th - ang)) * r * R
        ray = np.exp(-(d / (1.2 * k + 3.0 * k * (1 - r))) ** 2) * np.clip(1 - r, 0, 1) ** 1.5
        a = np.maximum(a, ray)
    a = np.maximum(a, np.exp(-(r * 6) ** 2))  # core
    a += 0.35 * np.exp(-(r * 2.2) ** 2)       # halo
    return Sprite(f"flare_{int(size_px)}", _rgba(color, np.clip(a, 0, 1)), (R, R), k)


def glint(i: int, t0: int, x: float, y: float, z: float = 0.0, size_px: float = 70.0, hold_frames: int = 6,
          rotate_deg: float = 25.0) -> list[Placed]:
    """Pop a star-flare glint at frame t0: scale 0 -> 1.35 -> 1 over 3 frames, slow spin, hold,
    then fade over 4 frames. Returns [] outside its life."""
    k = i - t0
    if k < 0 or k > 3 + hold_frames + 4:
        return []
    pops = [0.35, 1.35, 1.1, 1.0]
    sc = pops[k] if k < len(pops) else 1.0
    op = 1.0 if k <= 3 + hold_frames else max(0.0, 1 - (k - 3 - hold_frames) / 4)
    sp = star_flare(size_px)
    return [Placed(sp, x, y, z=z - 0.5, rotation=rotate_deg * k / (hold_frames + 7), scale_x=sc, scale_y=sc,
                   opacity=op, blend="add", tag="glint")]


_BLOOM: dict = {}


def bloom_sprite(sprite: Sprite, threshold: float = 0.75, radius_px: float = 24.0, strength: float = 0.8,
                 tint=(255, 220, 170)) -> Sprite:
    """Localised bloom for a light, lamp, gold or rim glow: blur the bright parts of `sprite`
    into a soft additive halo (draw it with blend="add" just in front of the sprite)."""
    key = (id(sprite.rgba), threshold, radius_px, strength, tint)
    if key in _BLOOM and _BLOOM[key][0] is sprite.rgba:
        return _BLOOM[key][1]
    k = sprite.px_per_unit
    pad = int(radius_px * k * 2)
    rgba = cv2.copyMakeBorder(sprite.rgba, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
    f = rgba.astype(np.float32) / 255.0
    lum = (f[..., 0] * 0.299 + f[..., 1] * 0.587 + f[..., 2] * 0.114) * f[..., 3]
    m = np.clip((lum - threshold) / (1 - threshold + 1e-6), 0, 1)
    g = cv2.GaussianBlur(m, (0, 0), radius_px * k * 0.5)
    g = np.clip(g / max(g.max(), 1e-4), 0, 1) * strength
    out = Sprite(sprite.name + "_bloom", _rgba(tint, g), (sprite.pivot[0] + pad, sprite.pivot[1] + pad), k)
    _BLOOM[key] = (sprite.rgba, out)
    return out


def bloom_placed(p: Placed, opacity: float = 1.0, **kw) -> Placed:
    return replace(p, sprite=bloom_sprite(p.sprite, **kw), blend="add", opacity=p.opacity * opacity,
                   z=p.z - 0.01, tag=p.tag + ":bloom")
