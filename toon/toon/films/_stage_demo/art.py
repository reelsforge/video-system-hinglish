"""Placeholder art for the staging demo: flat-colour cards with ink outlines, drawn with Pillow.

Not the production look (that is toon.draw); just enough edges, ticks and texture to judge camera,
depth of field, whips and the finish.
"""
from __future__ import annotations

import math
from functools import lru_cache  # noqa: F401

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from toon.core import Sprite
from toon.stage.spritecache import cached_sprite

INK = (23, 11, 8)
INK_FINE = (77, 20, 10)
SKIN = (240, 122, 106)
SKIN_SHADE = (205, 88, 84)
SKIN_LIGHT = (252, 160, 140)
LILAC = (214, 200, 240)
CREAM = (244, 232, 204)
COBALT = (46, 78, 170)
COBALT_DARK = (34, 56, 128)
SKY = (168, 204, 232)
SKY_TOP = (120, 168, 220)
GOLD = (236, 180, 60)
GREEN = (92, 150, 96)
GREEN_FAR = (126, 172, 140)
WALL = (122, 118, 190)
WALL_SHADE = (92, 88, 160)
WOOD = (150, 96, 58)
WOOD_DARK = (112, 68, 40)
STRAW = (222, 184, 118)


def _to_sprite(name, im: Image.Image, pivot, ppu, soften=0.8):
    """Pillow draws without anti-aliasing; a sub-pixel blur in premultiplied space hides the
    stair-steps (placeholder art only; toon.draw rasterises anti-aliased SVG)."""
    import cv2
    a = np.asarray(im.convert("RGBA")).astype(np.float32) / 255.0
    a[..., :3] *= a[..., 3:4]
    if soften > 0:
        a = cv2.GaussianBlur(a, (0, 0), soften)
    rgb = a[..., :3] / np.maximum(a[..., 3:4], 1e-4)
    out = np.dstack([np.clip(rgb, 0, 1), a[..., 3:4]])
    return Sprite(name=name, rgba=(out * 255 + 0.5).astype(np.uint8), pivot=pivot, px_per_unit=ppu)


def _lumpy(cx, cy, rx, ry, n=90, amp=0.035, seed=0, k=(3, 5, 7)):
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 2 * math.pi, len(k))
    pts = []
    for i in range(n):
        a = 2 * math.pi * i / n
        r = 1 + sum(amp / (j + 1) * math.sin(kk * a + ph[j]) for j, kk in enumerate(k))
        pts.append((cx + rx * r * math.cos(a), cy + ry * r * math.sin(a)))
    return pts


def _ink_line(d, pts, w, fill=INK):
    """Tapered polyline: width swells in the middle and ends in points."""
    n = len(pts)
    for i in range(n - 1):
        u = (i + 0.5) / (n - 1)
        ww = max(1, int(round(w * (0.35 + 0.65 * math.sin(math.pi * u)))))
        d.line([pts[i], pts[i + 1]], fill=fill, width=ww)
        d.ellipse([pts[i + 1][0] - ww / 2, pts[i + 1][1] - ww / 2, pts[i + 1][0] + ww / 2, pts[i + 1][1] + ww / 2], fill=fill)


def _arc_pts(cx, cy, rx, ry, a0, a1, n=12):
    return [(cx + rx * math.cos(math.radians(a0 + (a1 - a0) * i / (n - 1))),
             cy + ry * math.sin(math.radians(a0 + (a1 - a0) * i / (n - 1)))) for i in range(n)]


def _ticks(d, box, n, seed, length=14, w=4, fill=INK_FINE, angle=None):
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = box
    for _ in range(n):
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        a = rng.uniform(0, math.pi) if angle is None else angle + rng.normal(0, 0.25)
        L = length * rng.uniform(0.6, 1.3)
        _ink_line(d, [(x, y), (x + L * 0.5 * math.cos(a), y + L * 0.5 * math.sin(a)), (x + L * math.cos(a), y + L * math.sin(a))], w, fill)


@cached_sprite
def head(expr: str = "neutral") -> Sprite:
    """Big lumpy head, 600 x 720 design units at 2x. Pivot at the neck."""
    W, H = 1240, 1440
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    cx, cy = 620, 700
    # ears
    for sx in (-1, 1):
        ear = _lumpy(cx + sx * 520, cy + 40, 90, 140, n=40, amp=0.06, seed=3 + sx)
        d.polygon(ear, fill=SKIN_SHADE, outline=INK, width=9)
    # head mass
    pts = _lumpy(cx, cy, 520, 620, amp=0.045, seed=1)
    d.polygon(pts, fill=SKIN, outline=INK, width=10)
    # light side highlight and shade (two flat tones split by a hard edge)
    shade = [(cx + 120, cy - 600), (cx + 540, cy - 300), (cx + 540, cy + 500), (cx + 260, cy + 600)]
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).polygon(pts, fill=255)
    sh = Image.new("RGBA", (W, H), SKIN_SHADE + (255,))
    sm = Image.new("L", (W, H), 0)
    ImageDraw.Draw(sm).polygon(shade, fill=255)
    im.paste(sh, (0, 0), Image.fromarray(np.minimum(np.asarray(sm), np.asarray(mask.filter(ImageFilter.MinFilter(25))))))
    d = ImageDraw.Draw(im)
    d.line(pts + [pts[0]], fill=INK, width=10)
    # hair tuft
    hair = [(cx - 420, cy - 380), (cx - 300, cy - 640), (cx - 120, cy - 560), (cx - 20, cy - 700), (cx + 120, cy - 590),
            (cx + 300, cy - 660), (cx + 400, cy - 420), (cx + 200, cy - 520), (cx, cy - 480), (cx - 220, cy - 520)]
    d.polygon(hair, fill=CREAM, outline=INK, width=8)
    # forehead furrows: rows of short tapered strokes
    for row in range(4):
        y = cy - 330 + row * 46
        for seg in range(4):
            x0 = cx - 300 + seg * 160 + (row % 2) * 40
            _ink_line(d, [(x0, y + 6), (x0 + 50, y - 4), (x0 + 110, y + 4)], 6)
    # eyes
    ey = cy - 90
    for sx in (-1, 1):
        ex = cx + sx * 190
        if expr == "shock":
            d.ellipse([ex - 110, ey - 110, ex + 110, ey + 110], fill=LILAC, outline=INK, width=9)
            d.ellipse([ex - 12, ey - 12, ex + 12, ey + 12], fill=INK)
        elif expr == "blink":
            _ink_line(d, _arc_pts(ex, ey - 10, 105, 30, 10, 170), 12)
        else:
            d.chord([ex - 105, ey - 55, ex + 105, ey + 55], 190, 350, fill=None)
            d.ellipse([ex - 100, ey - 40, ex + 100, ey + 45], fill=LILAC)
            d.ellipse([ex - 28, ey - 30, ex + 28, ey + 30], fill=INK)
            d.ellipse([ex - 8, ey - 18, ex + 4, ey - 6], fill=LILAC)
            # hooded lid: thick lash line across the top
            d.pieslice([ex - 112, ey - 70, ex + 112, ey + 20], 180, 360, fill=SKIN_SHADE)
            _ink_line(d, _arc_pts(ex, ey - 5, 108, 42, 185, 355), 13)
        # bags under the eyes, crow's feet
        _ink_line(d, _arc_pts(ex, ey + 40, 90, 40, 20, 160), 6, INK_FINE)
        _ink_line(d, _arc_pts(ex, ey + 70, 80, 40, 30, 150), 5, INK_FINE)
        for k in range(3):
            x = ex + sx * 120
            _ink_line(d, [(x, ey - 10 + k * 22), (x + sx * 40, ey - 18 + k * 30)], 5, INK_FINE)
        # brows
        by = ey - (170 if expr == "shock" else 120)
        _ink_line(d, [(ex - 110 * sx, by + 20), (ex, by - 10), (ex + 110 * sx, by + (0 if expr == "shock" else 25))], 16)
    # nose: long beak
    nose = [(cx - 20, cy - 60), (cx + 40, cy + 40), (cx + 120, cy + 150), (cx + 90, cy + 200), (cx - 10, cy + 200),
            (cx - 80, cy + 170), (cx - 60, cy + 120)]
    d.polygon(nose, fill=SKIN_LIGHT, outline=INK, width=9)
    d.ellipse([cx - 40, cy + 165, cx - 5, cy + 190], fill=INK)
    d.ellipse([cx + 30, cy + 165, cx + 65, cy + 190], fill=INK)
    # nose-to-jowl folds
    for sx in (-1, 1):
        _ink_line(d, [(cx + sx * 150, cy + 120), (cx + sx * 200, cy + 260), (cx + sx * 190, cy + 380)], 9)
    # mouth
    my = cy + 330
    if expr == "shock":
        d.ellipse([cx - 120, my - 70, cx + 120, my + 190], fill=(60, 14, 16), outline=INK, width=10)
        for k in range(6):
            x = cx - 95 + k * 38
            d.rectangle([x, my - 50, x + 30, my - 15], fill=CREAM, outline=INK, width=3)
        d.chord([cx - 80, my + 80, cx + 80, my + 200], 180, 360, fill=(214, 96, 110))
    else:
        _ink_line(d, [(cx - 150, my), (cx - 60, my + 22), (cx + 40, my + 18), (cx + 150, my - 10)], 12)
        _ink_line(d, [(cx - 60, my + 70), (cx, my + 82), (cx + 60, my + 70)], 6, INK_FINE)
    # stubble / pores
    _ticks(d, (cx - 300, cy + 260, cx + 300, cy + 520), 90, seed=9, length=12, w=4, angle=math.pi / 2)
    _ticks(d, (cx - 350, cy - 250, cx + 350, cy + 60), 30, seed=10, length=10, w=3)
    return _to_sprite(f"head_{expr}", im, (cx, cy + 560), 2.0)


@cached_sprite
def body() -> Sprite:
    W, H = 1640, 3200
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    pts = [(620, 40), (1020, 40), (1250, 200), (1520, 600), (1600, 3180), (40, 3180), (120, 600), (390, 200)]
    d.polygon(pts, fill=COBALT, outline=INK, width=10)
    d.polygon([(820, 60), (1020, 40), (1250, 200), (1520, 600), (1600, 3180), (1100, 3180)], fill=COBALT_DARK)
    d.line(pts + [pts[0]], fill=INK, width=10)
    # collar
    d.polygon([(560, 50), (820, 260), (1080, 50), (1000, 20), (820, 160), (640, 20)], fill=CREAM, outline=INK, width=8)
    # cloth fold ticks, buttons
    _ticks(d, (300, 500, 1400, 2300), 50, seed=4, length=40, w=6, fill=INK, angle=math.pi / 2)
    for k in range(5):
        d.ellipse([800, 420 + k * 300, 850, 470 + k * 300], fill=GOLD, outline=INK, width=5)
    return _to_sprite("body", im, (820, 60), 2.0)


@cached_sprite
def sky() -> Sprite:
    W, H = 900, 760  # ppu 0.15 -> 6000 x 5067 units
    y = np.linspace(0, 1, H)[:, None, None]
    top, bot = np.array(SKY_TOP, float), np.array(SKY, float)
    arr = (top * (1 - y) + bot * y) * np.ones((1, W, 1))
    im = Image.fromarray(arr.astype(np.uint8)).convert("RGBA")
    d = ImageDraw.Draw(im)
    halo = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(halo).ellipse([560, 170, 680, 290], fill=(255, 246, 214, 150))
    im = Image.alpha_composite(im, halo.filter(ImageFilter.GaussianBlur(18)))
    d = ImageDraw.Draw(im)
    d.ellipse([595, 205, 645, 255], fill=(255, 244, 210, 255))
    return _to_sprite("sky", im, (W / 2, H / 2), 0.15)


@cached_sprite
def cloud() -> Sprite:
    W, H = 480, 180
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for (x, y, r) in [(110, 110, 60), (190, 80, 75), (280, 95, 65), (360, 115, 50), (230, 125, 55)]:
        d.ellipse([x - r, y - r, x + r, y + r], fill=CREAM, outline=INK_FINE, width=3)
    for (x, y, r) in [(110, 110, 57), (190, 80, 72), (280, 95, 62), (360, 115, 47), (230, 125, 52)]:
        d.ellipse([x - r, y - r, x + r, y + r], fill=CREAM)
    return _to_sprite("cloud", im, (W / 2, H / 2), 0.5)


@cached_sprite
def hills() -> Sprite:
    W, H = 2400, 420  # ppu 0.4 -> 6000 x 1050 units
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    xs = np.arange(0, W + 1, 8)
    for layer, (col, base, amp, f, seed) in enumerate([(GREEN_FAR, 120, 60, 0.004, 1), (GREEN, 200, 70, 0.006, 2)]):
        ph = seed * 1.7
        ys = base - amp * (np.sin(xs * f + ph) * 0.7 + np.sin(xs * f * 2.3 + ph * 2) * 0.3)
        poly = list(zip(xs.tolist(), ys.tolist())) + [(W, H), (0, H)]
        d.polygon(poly, fill=col)
        d.line(list(zip(xs.tolist(), ys.tolist())), fill=INK, width=3)
    _ticks(d, (0, 220, W, H), 260, seed=5, length=8, w=2, fill=(60, 100, 60), angle=-math.pi / 2)
    return _to_sprite("hills", im, (W / 2, 0), 0.4)


@cached_sprite
def wall() -> Sprite:
    """Brick wall with an arched window, 2400 x 1600 units at ppu 0.6."""
    W, H = 1440, 960
    im = Image.new("RGBA", (W, H), WALL + (255,))
    d = ImageDraw.Draw(im)
    d.polygon([(0, 0), (520, 0), (180, H), (0, H)], fill=WALL_SHADE)
    bh = 36
    for r in range(H // bh + 1):
        y = r * bh
        d.line([(0, y), (W, y)], fill=(70, 62, 120), width=3)
        off = (r % 2) * 45
        for x in range(-off, W, 90):
            d.line([(x, y), (x, y + bh)], fill=(70, 62, 120), width=3)
    # arched window (lit sky through it)
    wx0, wx1, wy0, wy1 = 860, 1080, 140, 520
    d.rectangle([wx0, wy0 + 110, wx1, wy1], fill=(255, 236, 196))
    d.pieslice([wx0, wy0, wx1, wy0 + 220], 180, 360, fill=(255, 236, 196))
    d.arc([wx0 - 14, wy0 - 14, wx1 + 14, wy0 + 234], 180, 360, fill=INK, width=8)
    d.line([(wx0 - 7, wy0 + 110), (wx0 - 7, wy1)], fill=INK, width=8)
    d.line([(wx1 + 7, wy0 + 110), (wx1 + 7, wy1)], fill=INK, width=8)
    d.line([(wx0 - 20, wy1 + 6), (wx1 + 20, wy1 + 6)], fill=INK, width=12)
    d.line([(0, 2), (W, 2)], fill=INK, width=6)
    return _to_sprite("wall", im, (W / 2, H), 0.6)


@cached_sprite
def shaft() -> Sprite:
    """Soft translucent beam of light (add blend)."""
    W, H = 600, 900  # ppu 0.4 -> 1500 x 2250 units
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).polygon([(60, 0), (190, 0), (560, H), (250, H)], fill=255)
    a = np.asarray(im.filter(ImageFilter.GaussianBlur(22)), np.float32) / 255.0
    fade = np.linspace(1.0, 0.35, H)[:, None]
    a = a * fade * 0.62
    rgba = np.zeros((H, W, 4), np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = 255, 236, 190
    rgba[..., 3] = (a * 255).astype(np.uint8)
    return Sprite("shaft", rgba, (60, 0), 0.4)


@cached_sprite
def floor() -> Sprite:
    W, H = 1800, 700  # ppu 0.4 -> 4500 x 1750 units
    im = Image.new("RGBA", (W, H), STRAW + (255,))
    d = ImageDraw.Draw(im)
    d.line([(0, 2), (W, 2)], fill=INK, width=4)
    _ticks(d, (0, 0, W, H), 900, seed=7, length=18, w=2, fill=(160, 112, 60))
    d.polygon([(900, 0), (1250, 0), (1750, H), (1100, H)], fill=(238, 206, 148))  # lit patch
    _ticks(d, (900, 0, 1700, H), 200, seed=8, length=18, w=2, fill=(176, 130, 72))
    return _to_sprite("floor", im, (W / 2, 0), 0.4)


@cached_sprite
def post() -> Sprite:
    """Foreground wooden post with rope bands, 170 x 3400 units at ppu 1."""
    W, H = 170, 3400
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([10, 0, W - 10, H], fill=WOOD, outline=INK, width=6)
    d.rectangle([W // 2 + 10, 3, W - 13, H], fill=WOOD_DARK)
    _ticks(d, (20, 0, W - 20, H), 140, seed=11, length=40, w=3, fill=INK, angle=math.pi / 2)
    for y in (1300, 2100):
        for k in range(5):
            yy = y + k * 26
            d.rounded_rectangle([0, yy, W, yy + 24], radius=10, fill=CREAM, outline=INK, width=4)
    return _to_sprite("post", im, (W / 2, 0), 1.0)


@cached_sprite
def knot() -> Sprite:
    """Coiled rope knot prop (near object for the focus pull)."""
    W, H = 520, 420
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for k, (rx, ry) in enumerate([(240, 180), (190, 140), (140, 100), (90, 64)]):
        d.ellipse([260 - rx, 220 - ry, 260 + rx, 220 + ry], fill=CREAM if k % 2 == 0 else (222, 204, 160), outline=INK, width=8)
    _ticks(d, (60, 80, 460, 380), 70, seed=12, length=26, w=5, fill=INK_FINE, angle=0.8)
    return _to_sprite("knot", im, (260, 400), 2.0)


@cached_sprite
def crate() -> Sprite:
    """A gold-banded crate far back: the far focus target."""
    W, H = 400, 360
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([10, 10, W - 10, H - 10], fill=WOOD, outline=INK, width=8)
    for x in (110, 200, 290):
        d.line([(x, 14), (x, H - 14)], fill=WOOD_DARK, width=6)
    d.rectangle([10, 60, W - 10, 100], fill=GOLD, outline=INK, width=6)
    d.rectangle([10, 260, W - 10, 300], fill=GOLD, outline=INK, width=6)
    d.ellipse([170, 150, 230, 210], fill=GOLD, outline=INK, width=6)
    d.ellipse([186, 166, 200, 180], fill=(255, 250, 230))  # glint
    return _to_sprite("crate", im, (W / 2, H), 1.0)


@cached_sprite
def shadow() -> Sprite:
    """Soft blue-violet contact shadow (multiply blend)."""
    W, H = 900, 260
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).ellipse([40, 40, W - 40, H - 40], fill=255)
    a = np.asarray(im.filter(ImageFilter.GaussianBlur(26)), np.float32) / 255.0 * 0.85
    rgba = np.zeros((H, W, 4), np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = 110, 96, 168
    rgba[..., 3] = (a * 255).astype(np.uint8)
    return Sprite("shadow", rgba, (W / 2, H / 2), 1.0)
