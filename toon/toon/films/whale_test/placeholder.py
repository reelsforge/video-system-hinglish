"""Stand-in set layers for the whale test, used until sets.py / props.py land (and as a fallback).

Flat palette cards only: sky, cobalt sea with moving ripple dashes, a nine-log raft, a sail,
deck-level logs and a rope knot for the insert, a top-down sea and raft edge with the whale-shark
shadow for the high angle, gulls and spray. Owned by the staging/animation worker.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from toon.core import Sprite
from toon.films.whale_test.palette import COBALT, CREAM, DEEP, GOLD, INK, SKY, SKIN_SHADE, VIOLET
from toon.stage.spritecache import cached_sprite


def rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _sp(name, im, pivot, ppu, soften=0.7):
    import cv2
    a = np.asarray(im.convert("RGBA")).astype(np.float32) / 255.0
    a[..., :3] *= a[..., 3:4]
    if soften:
        a = cv2.GaussianBlur(a, (0, 0), soften)
    rgbv = a[..., :3] / np.maximum(a[..., 3:4], 1e-4)
    out = np.dstack([np.clip(rgbv, 0, 1), a[..., 3:4]])
    return Sprite(name, (out * 255 + 0.5).astype(np.uint8), pivot, ppu)


def _dashes(d, box, n, seed, length, w, color, angle=0.0, jitter=0.2):
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = box
    for _ in range(n):
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        a = angle + rng.normal(0, jitter)
        L = length * rng.uniform(0.5, 1.4)
        d.line([(x, y), (x + L * math.cos(a), y + L * math.sin(a))], fill=color, width=w)


@cached_sprite
def sky() -> Sprite:
    W, H = 900, 700  # ppu 0.1 -> 9000 x 7000 units
    y = np.linspace(0, 1, H)[:, None, None]
    top, bot = np.array((128, 180, 226), float), np.array(rgb(SKY), float) * 1.03
    arr = np.clip(top * (1 - y) + bot * y, 0, 255) * np.ones((1, W, 1))
    im = Image.fromarray(arr.astype(np.uint8)).convert("RGBA")
    halo = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(halo).ellipse([600, 130, 720, 250], fill=(255, 248, 220, 170))
    im = Image.alpha_composite(im, halo.filter(ImageFilter.GaussianBlur(16)))
    ImageDraw.Draw(im).ellipse([637, 167, 683, 213], fill=(255, 246, 214, 255))
    return _sp("ph_sky", im, (W / 2, H), 0.1, soften=0)


@cached_sprite
def sea() -> Sprite:
    """Cobalt sea from the horizon down, 12000 x 9000 units at ppu 0.12. Pivot: horizon centre."""
    W, H = 1440, 1080
    im = Image.new("RGBA", (W, H), rgb(COBALT) + (255,))
    d = ImageDraw.Draw(im)
    d.line([(0, 1), (W, 1)], fill=rgb(INK), width=2)
    # swell bands: two flat tones split by hard edges
    for k in range(9):
        y = 30 + k * k * 13
        d.polygon([(0, y), (W, y + 8), (W, y + 18 + k * 3), (0, y + 12 + k * 2)], fill=(28, 70, 166, 255))
    return _sp("ph_sea", im, (W / 2, 0), 0.12, soften=0.5)


@cached_sprite
def ripples(seed: int = 0) -> Sprite:
    """Light ripple dashes (sky colour) over the sea; scroll it for moving water."""
    W, H = 1440, 1080
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(seed)
    for _ in range(900):
        y = rng.uniform(4, H) ** 1.0
        L = 4 + 30 * (y / H) * rng.uniform(0.5, 1.4)
        x = rng.uniform(0, W)
        d.line([(x, y), (x + L, y - L * 0.05)], fill=rgb(SKY) + (210,), width=max(1, int(1 + 2 * y / H)))
    return _sp("ph_ripples", im, (W / 2, 0), 0.12, soften=0.4)


@cached_sprite
def raft() -> Sprite:
    """Nine lashed logs seen from the side/three-quarter, 1900 x 380 units at ppu 1. Pivot: deck
    top centre (feet stand here)."""
    W, H = 1900, 380
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    wood, dark = (176, 112, 62), (126, 76, 44)
    d.polygon([(40, 0), (W - 40, 0), (W, 120), (0, 120)], fill=wood + (255,), outline=rgb(INK) + (255,))
    for k in range(9):  # log ends along the front edge
        cx = 100 + k * (W - 200) / 8
        d.ellipse([cx - 95, 110, cx + 95, 300], fill=wood + (255,), outline=rgb(INK) + (255,), width=6)
        d.ellipse([cx - 55, 150, cx + 55, 260], outline=dark + (255,), width=4)
        d.ellipse([cx - 20, 190, cx + 20, 220], outline=dark + (255,), width=3)
    for k in range(10):
        x = 60 + k * (W - 120) / 9
        d.line([(x, 4), (x + (x - W / 2) * 0.06, 118)], fill=rgb(INK) + (255,), width=4)
    for k in (3, 6):  # rope turns
        x = 100 + k * (W - 200) / 8
        for j in range(4):
            d.rounded_rectangle([x - 60 + j * 30, 100, x - 40 + j * 30, 300], 8, fill=rgb(CREAM) + (255,),
                                outline=rgb(INK) + (255,), width=3)
    d.rectangle([0, 300, W, H], fill=(255, 255, 255, 0))
    # water slapping along the bottom
    for k in range(14):
        x = k * W / 13
        d.ellipse([x - 70, 270, x + 70, 330], fill=rgb(CREAM) + (230,))
    return _sp("ph_raft", im, (W / 2, 0), 1.0)


@cached_sprite
def sail() -> Sprite:
    """Mast and cream square sail, 1400 x 3400 units at ppu 0.5. Pivot: mast foot."""
    W, H = 700, 1700
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([330, 0, 370, H], fill=(150, 96, 56, 255), outline=rgb(INK) + (255,), width=3)
    sail_pts = [(60, 140), (660, 120), (690, 1060), (40, 1090)]
    d.polygon(sail_pts, fill=rgb(CREAM) + (255,), outline=rgb(INK) + (255,), width=4)
    d.polygon([(360, 130), (660, 120), (690, 1060), (360, 1075)], fill=rgb(VIOLET)[:3] + (90,))
    d.polygon(sail_pts, outline=rgb(INK) + (255,), width=4)
    for k in range(6):
        y = 220 + k * 150
        d.line([(70, y), (680, y - 6)], fill=(200, 180, 150, 255), width=2)
    d.ellipse([290, 470, 410, 590], outline=(214, 70, 50, 255), width=10)  # a sun mark
    return _sp("ph_sail", im, (350, H), 0.5)


@cached_sprite
def spray(seed: int = 0) -> Sprite:
    W, H = 120, 120
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(seed)
    for _ in range(7):
        x, y, r = rng.uniform(25, 95), rng.uniform(25, 95), rng.uniform(5, 14)
        d.ellipse([x - r, y - r, x + r, y + r], fill=(250, 248, 240, 235))
    return _sp("ph_spray", im, (60, 60), 1.0)


@cached_sprite
def gull(wing: int = 0) -> Sprite:
    W, H = 160, 80
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    lift = (-24, 0, 18)[wing]
    d.line([(8, 40 + lift), (50, 30 + lift // 2), (80, 44)], fill=rgb(INK) + (255,), width=7)
    d.line([(80, 44), (110, 30 + lift // 2), (152, 40 + lift)], fill=rgb(INK) + (255,), width=7)
    d.ellipse([72, 38, 90, 52], fill=rgb(CREAM) + (255,), outline=rgb(INK) + (255,), width=3)
    return _sp("ph_gull", im, (80, 44), 1.0)


# ---------------------------------------------------------------- set B (deck insert)

@cached_sprite
def log_side(length: int = 2400, dia: int = 300, seed: int = 0) -> Sprite:
    """One log lying across the frame, seen from deck level, ppu 1. Pivot: centre."""
    W, H = length, dia
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    wood = (176, 112, 62)
    d.rounded_rectangle([0, 0, W - 1, H - 1], radius=H // 2, fill=wood + (255,), outline=rgb(INK) + (255,), width=7)
    d.rounded_rectangle([0, int(H * 0.58), W - 1, H - 1], radius=H // 2, fill=(126, 76, 44, 255))
    d.rounded_rectangle([0, 0, W - 1, H - 1], radius=H // 2, outline=rgb(INK) + (255,), width=7)
    _dashes(d, (H // 2, 20, W - H // 2, H * 0.55), 160, seed, 50, 3, rgb(INK) + (255,), angle=0.0, jitter=0.08)
    d.ellipse([W - H, 0, W - 1, H - 1], fill=(206, 150, 92, 255), outline=rgb(INK) + (255,), width=7)  # cut end
    for r in (0.32, 0.2, 0.08):
        c = (W - H / 2, H / 2)
        d.ellipse([c[0] - H * r, c[1] - H * r, c[0] + H * r, c[1] + H * r], outline=(126, 76, 44, 255), width=4)
    return _sp(f"ph_log_{seed}", im, (W / 2, H / 2), 1.0)


@cached_sprite
def water_gap(length: int = 2600) -> Sprite:
    W, H = length, 220
    im = Image.new("RGBA", (W, H), rgb(COBALT) + (255,))
    d = ImageDraw.Draw(im)
    _dashes(d, (0, 10, W, H - 10), 220, 3, 40, 4, rgb(SKY) + (255,), jitter=0.1)
    return _sp("ph_water_gap", im, (W / 2, H / 2), 1.0)


@cached_sprite
def surge() -> Sprite:
    """White water that surges up between two logs. Pivot: bottom centre."""
    W, H = 900, 360
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(5)
    d.polygon([(0, H), (120, 160), (260, 210), (400, 60), (520, 170), (680, 90), (820, 200), (W, H)],
              fill=rgb(SKY) + (255,), outline=rgb(INK) + (255,))
    for _ in range(30):
        x, y, r = rng.uniform(80, 820), rng.uniform(40, 220), rng.uniform(8, 22)
        d.ellipse([x - r, y - r, x + r, y + r], fill=rgb(CREAM) + (255,), outline=rgb(INK) + (255,), width=3)
    return _sp("ph_surge", im, (W / 2, H), 1.0)


@cached_sprite
def knot() -> Sprite:
    W, H = 700, 520
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for k, (rx, ry) in enumerate([(320, 220), (250, 170), (180, 120), (110, 74)]):
        d.ellipse([350 - rx, 260 - ry, 350 + rx, 260 + ry], fill=rgb(CREAM) + (255,) if k % 2 == 0 else (222, 204, 160, 255),
                  outline=rgb(INK) + (255,), width=9)
    _dashes(d, (80, 80, 620, 440), 140, 12, 34, 5, (77, 20, 10, 255), angle=0.8, jitter=0.3)
    return _sp("ph_knot", im, (350, 260), 1.0)


@cached_sprite
def rope(taut: bool = False) -> Sprite:
    W, H = 1800, 160
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    sag = 0 if taut else 70
    pts = [(x, 40 + sag * math.sin(math.pi * x / W)) for x in range(0, W + 1, 30)]
    d.line(pts, fill=rgb(INK) + (255,), width=34)
    d.line(pts, fill=rgb(CREAM) + (255,), width=24)
    for x in range(0, W, 40):
        y = 40 + sag * math.sin(math.pi * x / W)
        d.line([(x - 8, y - 10), (x + 8, y + 10)], fill=(120, 90, 60, 255), width=4)
    return _sp(f"ph_rope_{int(taut)}", im, (0, 40), 1.0)


# ---------------------------------------------------------------- set C (high angle)

@cached_sprite
def sea_top() -> Sprite:
    """Sea seen from above, 7000 x 9000 units at ppu 0.15, with ripple dashes. Pivot: centre."""
    W, H = 1050, 1350
    im = Image.new("RGBA", (W, H), rgb(COBALT) + (255,))
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(9)
    for _ in range(700):
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        L = rng.uniform(6, 20)
        d.line([(x, y), (x + L, y + rng.normal(0, 1.5))], fill=rgb(SKY) + (200,), width=2)
    return _sp("ph_sea_top", im, (W / 2, H / 2), 0.15, soften=0.4)


@cached_sprite
def raft_top() -> Sprite:
    """Raft deck edge from above: nine logs side by side, 2000 x 1500 units at ppu 0.6. Pivot: centre."""
    W, H = 1200, 900
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for k in range(9):
        y = k * H / 9
        d.rounded_rectangle([0, y + 2, W - 1, y + H / 9 - 2], radius=40, fill=(176, 112, 62, 255),
                            outline=rgb(INK) + (255,), width=5)
        d.rectangle([0, y + H / 9 * 0.6, W - 1, y + H / 9 - 4], fill=(126, 76, 44, 255))
    for x in (260, 940):
        d.rectangle([x, 0, x + 34, H], fill=rgb(CREAM) + (255,), outline=rgb(INK) + (255,), width=3)
    return _sp("ph_raft_top", im, (W / 2, H / 2), 0.6)


@cached_sprite
def whale_shadow() -> Sprite:
    """The whale-shark shadow under the water: a vast soft green-black shape. Pivot: centre."""
    W, H = 900, 1500  # ppu 0.3 -> 3000 x 5000 units
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    d.ellipse([120, 150, 780, 1150], fill=255)
    d.polygon([(450, 1100), (300, 1450), (450, 1330), (600, 1450)], fill=255)  # tail
    d.polygon([(130, 560), (0, 760), (200, 700)], fill=255)  # fins
    d.polygon([(770, 560), (900, 760), (700, 700)], fill=255)
    a = np.asarray(im.filter(ImageFilter.GaussianBlur(30)), np.float32) / 255.0 * 0.85
    rgba = np.zeros((H, W, 4), np.uint8)
    rgba[..., :3] = rgb(DEEP)
    rgba[..., 3] = (a * 255).astype(np.uint8)
    return Sprite("ph_whale_shadow", rgba, (W / 2, H / 2), 0.3)


@cached_sprite
def card(color: str = "#000000", w: int = 64, h: int = 64) -> Sprite:
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[..., :3] = rgb(color)
    rgba[..., 3] = 255
    return Sprite(f"ph_card_{color}", rgba, (w / 2, h / 2), 0.01)


GOLD_RGB = rgb(GOLD)
SKIN_SHADE_RGB = rgb(SKIN_SHADE)
