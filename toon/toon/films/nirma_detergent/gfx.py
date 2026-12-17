"""Code-drawn 2D SVG graphics for nirma-detergent: yellow Nirma packet, Rs. 13 Surf box, bicycle wheel,
lab beaker, backyard bucket, badges, fluttering Rs. notes, and custom Hinglish end card."""
from __future__ import annotations

import math
import numpy as np

from toon.core import HEIGHT, WIDTH, Placed, Sprite
from toon.draw.svg import Canvas
from toon.films.pet_rock.props_kit import (
    cached,
    clamp01,
    ease_out_back,
    ellipse_d,
    fit_size,
    outlined,
    poly_d,
    put,
    rrect_d,
    spans_d,
    svg_path,
    text_d,
)

INK = "#331709"
W_OUT = 3.4
CREAM = "#fbf1dd"
PAPER = "#fbddb9"
YELLOW = "#ffe21a"
NIRMA_YELLOW = "#ffd400"
RED = "#cd2f27"
BLUE = "#1c7ed6"
END_BG = "#f4e4c4"


def _pop(t: float, dur: float = 0.22) -> float:
    return ease_out_back(t / dur) if 0.0 <= t < dur else (1.0 if t >= dur else 0.0)


@cached
def nirma_packet_sprite() -> Sprite:
    """Iconic yellow Nirma detergent packet (240 x 300 world units, pivot centre)."""
    w, h = 240.0, 300.0
    x0, y0 = -w / 2, -h / 2
    cv = Canvas((x0 - 14, y0 - 14, w + 28, h + 28), scale=3.0, pad=0)

    with cv.group("translate(6,8)"):
        svg_path(cv, rrect_d(x0, y0, x0 + w, y0 + h, 14), fill=INK, opacity=0.22)

    # Yellow pouch body + crimp top/bottom
    outlined(cv, rrect_d(x0, y0, x0 + w, y0 + h, 14), NIRMA_YELLOW, INK, W_OUT)
    svg_path(cv, rrect_d(x0 + 8, y0 + 18, x0 + w - 8, y0 + h - 18, 8), stroke=INK, w=1.4, opacity=0.35)
    for yy in (y0 + 14, y0 + h - 14):
        svg_path(cv, poly_d([(x0 + 12, yy), (x0 + w - 12, yy)], closed=False), stroke=INK, w=2.0, dash="6,5")

    # Red swoosh/ribbon across middle
    outlined(cv, rrect_d(x0 + 14, -46, x0 + w - 14, 34, 8), RED, INK, 2.6)
    d_brand, _ = text_d("NIRMA", "rounded", 50.0, 0.0, -7.0)
    svg_path(cv, d_brand, stroke=INK, w=5.0)
    svg_path(cv, d_brand, fill="#ffffff", rule="evenodd")

    # Top subtitle + bottom price tag
    d_top, _ = text_d("WASHING POWDER", "futura_bold", 15.0, 0.0, y0 + 56.0)
    svg_path(cv, d_top, fill=INK)

    outlined(cv, rrect_d(-74, 58, 74, 108, 10), CREAM, INK, 2.4)
    d_pr, _ = text_d("Rs. 3 / KG", "rockwell_bold", 24.0, 0.0, 83.0)
    svg_path(cv, d_pr, fill=RED, rule="evenodd")
    return cv.sprite("nirma_packet", (0.0, 0.0))


def nirma_packet(x: float, y: float, z: float = 0.0, scale: float = 1.0, rot: float = 0.0,
                 t: float = 1.0) -> list[Placed]:
    if t < 0:
        return []
    s = scale * (0.55 + 0.45 * _pop(t, 0.22))
    return [Placed(nirma_packet_sprite(), x, y, z, rotation=rot, scale_x=s, scale_y=s,
                   opacity=clamp01(t / 0.06 + 0.35), tag="gfx:nirma_packet")]


@cached
def surf_box_sprite() -> Sprite:
    """Blue-and-white luxury detergent box (280 x 320 units, pivot centre)."""
    w, h = 280.0, 320.0
    x0, y0 = -w / 2, -h / 2
    cv = Canvas((x0 - 14, y0 - 14, w + 28, h + 28), scale=3.0, pad=0)
    with cv.group("translate(7,9)"):
        svg_path(cv, rrect_d(x0, y0, x0 + w, y0 + h, 10), fill=INK, opacity=0.24)
    outlined(cv, rrect_d(x0, y0, x0 + w, y0 + h, 10), BLUE, INK, W_OUT)
    outlined(cv, rrect_d(x0 + 18, y0 + 22, x0 + w - 18, y0 + 150, 8), "#ffffff", INK, 2.4)
    d_b, _ = text_d("SURF", "futura_bold", 56.0, 0.0, y0 + 86.0)
    svg_path(cv, d_b, fill=BLUE, rule="evenodd")
    outlined(cv, rrect_d(-90, 34, 90, 106, 10), RED, INK, 2.6)
    d_p, _ = text_d("Rs. 13 / KG", "rockwell_bold", 26.0, 0.0, 70.0)
    svg_path(cv, d_p, fill="#ffffff", rule="evenodd")
    return cv.sprite("surf_box", (0.0, 0.0))


def surf_box(x: float, y: float, z: float = 0.0, scale: float = 1.0, rot: float = 0.0,
             t: float = 1.0) -> list[Placed]:
    if t < 0:
        return []
    s = scale * (0.55 + 0.45 * _pop(t, 0.22))
    return [Placed(surf_box_sprite(), x, y, z, rotation=rot, scale_x=s, scale_y=s,
                   opacity=clamp01(t / 0.06 + 0.35), tag="gfx:surf_box")]


@cached
def cycle_wheel_sprite() -> Sprite:
    """Code-drawn bicycle wheel (radius 130 units, pivot centre)."""
    R = 130.0
    cv = Canvas((-R - 18, -R - 18, 2 * R + 36, 2 * R + 36), scale=3.0, pad=0)
    svg_path(cv, ellipse_d(0, 0, R, R), stroke=INK, w=16.0)
    svg_path(cv, ellipse_d(0, 0, R, R), stroke="#3b3532", w=9.0)
    svg_path(cv, ellipse_d(0, 0, R - 13, R - 13), stroke="#d8cbb8", w=5.0)
    svg_path(cv, ellipse_d(0, 0, R - 16, R - 16), stroke=INK, w=2.0)
    for k in range(12):
        ang = math.radians(k * 30.0)
        x2, y2 = (R - 16) * math.cos(ang), (R - 16) * math.sin(ang)
        svg_path(cv, poly_d([(0, 0), (x2, y2)], closed=False), stroke="#b0a494", w=2.2)
    outlined(cv, ellipse_d(0, 0, 18, 18), "#d8cbb8", INK, 2.8)
    outlined(cv, ellipse_d(0, 0, 7, 7), RED, INK, 2.0)
    return cv.sprite("nirma_cycle_wheel", (0.0, 0.0))


def cycle_wheel(x: float, y: float, z: float = 0.0, scale: float = 1.0, rot: float = 0.0,
                t: float = 0.0, spin_dps: float = 220.0) -> list[Placed]:
    return [Placed(cycle_wheel_sprite(), x, y, z, rotation=rot + t * spin_dps,
                   scale_x=scale, scale_y=scale, tag="gfx:cycle_wheel")]


@cached
def beaker_sprite() -> Sprite:
    """Chemical lab beaker with detergent foam (220 x 260 units, pivot centre)."""
    cv = Canvas((-120, -140, 240, 280), scale=3.0, pad=0)
    body = poly_d([(-70, -90), (70, -90), (88, 96), (-88, 96)])
    outlined(cv, body, "#e3f2fd", INK, W_OUT)
    liq = poly_d([(-78, -6), (78, -6), (86, 92), (-86, 92)])
    svg_path(cv, liq, fill="#74c0fc", opacity=0.75)
    for bx, by, br in [(-38, -10, 18), (-10, -16, 22), (24, -12, 19), (48, -6, 14)]:
        outlined(cv, ellipse_d(bx, by, br, br * 0.75), "#ffffff", INK, 2.0)
    for yy in (-30, 10, 50):
        svg_path(cv, poly_d([(-50, yy), (-24, yy)], closed=False), stroke=INK, w=2.2)
    outlined(cv, rrect_d(-82, -102, 82, -84, 6), "#d0ebff", INK, 2.8)
    return cv.sprite("nirma_beaker", (0.0, 0.0))


def beaker_prop(x: float, y: float, z: float = 0.0, scale: float = 1.0, rot: float = 0.0,
                t: float = 1.0) -> list[Placed]:
    s = scale * (0.9 + 0.1 * _pop(t, 0.2))
    return [Placed(beaker_sprite(), x, y, z, rotation=rot, scale_x=s, scale_y=s, tag="gfx:beaker")]


@cached
def bucket_sprite() -> Sprite:
    """Backyard galvanised bucket full of white detergent foam (280 x 270 units, pivot centre)."""
    cv = Canvas((-150, -145, 300, 290), scale=3.0, pad=0)
    with cv.group("translate(6,8)"):
        svg_path(cv, poly_d([(-105, -50), (105, -50), (80, 110), (-80, 110)]), fill=INK, opacity=0.22)
    for bx, by, br in [(-62, -62, 34), (-16, -78, 42), (34, -70, 38), (68, -54, 28)]:
        outlined(cv, ellipse_d(bx, by, br, br * 0.8), "#ffffff", INK, 2.8)
    outlined(cv, poly_d([(-105, -50), (105, -50), (80, 110), (-80, 110)]), "#b8c0c8", INK, W_OUT)
    svg_path(cv, poly_d([(-92, -30), (92, -30)], closed=False), stroke=INK, w=2.2, opacity=0.55)
    svg_path(cv, poly_d([(-84, 30), (84, 30)], closed=False), stroke=INK, w=2.2, opacity=0.55)
    outlined(cv, rrect_d(-112, -58, 112, -42, 6), "#ced4da", INK, 2.8)
    return cv.sprite("nirma_bucket", (0.0, 0.0))


def bucket_prop(x: float, y: float, z: float = 0.0, scale: float = 1.0, rot: float = 0.0,
                t: float = 1.0) -> list[Placed]:
    s = scale * (0.6 + 0.4 * _pop(t, 0.22))
    return [Placed(bucket_sprite(), x, y, z, rotation=rot, scale_x=s, scale_y=s, tag="gfx:bucket")]


@cached
def badge_sprite(label: str, sub: str = "", bg: str = YELLOW, fg: str = INK) -> Sprite:
    w, h = 320.0, 112.0 if not sub else 142.0
    x0, y0 = -w / 2, -h / 2
    cv = Canvas((x0 - 12, y0 - 12, w + 24, h + 24), scale=3.0, pad=0)
    with cv.group("translate(5,6)"):
        svg_path(cv, rrect_d(x0, y0, x0 + w, y0 + h, 10), fill=INK, opacity=0.28)
    outlined(cv, rrect_d(x0, y0, x0 + w, y0 + h, 10), bg, INK, W_OUT)
    svg_path(cv, rrect_d(x0 + 8, y0 + 8, x0 + w - 8, y0 + h - 8, 6), stroke=INK, w=1.6)
    sz = min(46.0, fit_size(label, "rounded", w - 36.0, 46.0))
    d1, _ = text_d(label, "rounded", sz, 0.0, -14.0 if sub else 0.0)
    svg_path(cv, d1, fill=fg, rule="evenodd")
    if sub:
        sz2 = min(22.0, fit_size(sub, "futura_bold", w - 36.0, 22.0))
        d2, _ = text_d(sub, "futura_bold", sz2, 0.0, 28.0)
        svg_path(cv, d2, fill=fg, rule="evenodd")
    return cv.sprite(f"nirma_badge_{label}_{sub}_{bg}", (0.0, 0.0))


def badge(label: str, sub: str, x: float, y: float, z: float = 0.0, scale: float = 1.0,
          rot: float = 0.0, t: float = 1.0, bg: str = YELLOW, fg: str = INK) -> list[Placed]:
    if t < 0:
        return []
    s = scale * (0.45 + 0.55 * _pop(t, 0.2))
    return [Placed(badge_sprite(label, sub, bg, fg), x, y, z, rotation=rot,
                   scale_x=s, scale_y=s, opacity=clamp01(t / 0.06 + 0.35), tag="gfx:badge")]


@cached
def rupee_note_sprite() -> Sprite:
    """Warm saffron-cream Rs. banknote (no U+20B9 font glyph, safe across all OS fonts)."""
    w, h = 150.0, 70.0
    cv = Canvas((-w - 4, -h - 4, 2 * w + 8, 2 * h + 8), scale=3.0, pad=2)
    outlined(cv, rrect_d(-w, -h, w, h, 8), "#f8d49a", INK, 2.8)
    svg_path(cv, rrect_d(-w + 10, -h + 10, w - 10, h - 10, 4), stroke="#9e5e1f", w=2.4)
    outlined(cv, ellipse_d(0, 0, 42, 42), "#fff3d6", "#9e5e1f", 2.2)
    d, _ = text_d("Rs.", "rockwell_bold", 38.0, 0.0, 2.0)
    svg_path(cv, d, fill="#9e5e1f", rule="evenodd")
    return cv.sprite("nirma_rupee_note", (0.0, 0.0))


def rupee_notes(t: float, seed: int = 1969, n: int = 18, x: float = 0.0, y: float = 0.0,
                scale: float = 1.0, width: float = 1200.0, height: float = 2100.0,
                depths=(-120.0, 0.0, 120.0, 280.0)) -> list[Placed]:
    rng = np.random.default_rng(seed)
    sp = rupee_note_sprite()
    out = []
    for i in range(n):
        x0 = rng.uniform(-width / 2, width / 2)
        ph = rng.uniform(0, height)
        v = rng.uniform(220, 380)
        z = float(depths[i % len(depths)])
        s = rng.uniform(0.55, 0.95) * scale
        amp, fx, p1 = rng.uniform(30, 80), rng.uniform(0.5, 1.1), rng.uniform(0, 6.3)
        ff, p2, r0 = rng.uniform(0.7, 1.5), rng.uniform(0, 6.3), rng.uniform(-35, 35)
        yy = y - height / 2 + ((ph + t * v) % height)
        xx = x + x0 + amp * math.sin(2 * math.pi * fx * t + p1)
        rot = r0 + 26 * math.sin(2 * math.pi * fx * t + p1 + 1.1)
        fl = math.cos(2 * math.pi * ff * t + p2)
        f = fl if abs(fl) > 0.08 else math.copysign(0.08, fl or 1.0)
        out.append(Placed(sp, xx, yy, z, rotation=rot, scale_x=s * f, scale_y=s, tag="gfx:notes"))
    return out


@cached
def end_card_bg() -> Sprite:
    cv = Canvas((0, 0, WIDTH, HEIGHT), scale=1.0, pad=0)
    svg_path(cv, rrect_d(0, 0, WIDTH, HEIGHT, 0), fill=END_BG)
    rng = np.random.default_rng(1969)
    for _ in range(140):
        xx, yy = rng.uniform(0, WIDTH), rng.uniform(0, HEIGHT)
        svg_path(cv, ellipse_d(xx, yy, rng.uniform(0.8, 2.2), rng.uniform(0.8, 2.2)), fill="#d9c49c", opacity=0.5)
    svg_path(cv, rrect_d(46, 46, WIDTH - 46, HEIGHT - 46, 18), stroke=INK, w=6.0)
    svg_path(cv, rrect_d(62, 62, WIDTH - 62, HEIGHT - 62, 12), stroke=INK, w=2.0)
    return cv.sprite("nirma_end_bg", (0.0, 0.0))


def _split_line(line: str):
    words = line.split()
    h = max(1, len(words) // 2)
    return [" ".join(words[:h]), " ".join(words[h:])] if len(words) > 1 else [line]


@cached
def end_line_sprite(line: str, size: float) -> Sprite:
    parts = _split_line(line)
    cv = Canvas((-500, -size * 1.4, 500, size * 1.4), scale=2.0, pad=0)
    for row, txt in enumerate(parts):
        yy = (row - (len(parts) - 1) / 2.0) * size * 1.12
        words = txt.split(" ")
        if row == len(parts) - 1 and len(words) > 1:
            spans = [(" ".join(words[:-1]) + " ", INK), (words[-1], "#a8361f")]
        elif row == len(parts) - 1:
            spans = [(txt, "#a8361f")]
        else:
            spans = [(txt, INK)]
        out, _ = spans_d(spans, "rockwell_bold", size, 0.0, yy)
        for d, col in out:
            svg_path(cv, d, fill=col, rule="evenodd")
    return cv.sprite(f"nirma_end_{line}", (0.0, 0.0))


def end_card(line1: str = "Product wahi.", line2: str = "Keemat aur bharosa naya.",
             t: float = 2.0, x: float = WIDTH / 2, y: float = HEIGHT / 2,
             z: float = 0.0, scale: float = 1.0) -> list[Placed]:
    if t < 0:
        return []
    out = [Placed(end_card_bg(), x - WIDTH / 2 * scale, y - HEIGHT / 2 * scale, z,
                  scale_x=scale, scale_y=scale, opacity=clamp01(t / 0.25), fixed=True, tag="gfx:end")]
    size = min(fit_size(p, "rockwell_bold", 840.0, 96.0) for L in (line1, line2) for p in _split_line(L))
    for i, (line, t0, icon) in enumerate(((line1, 0.2, "packet"), (line2, 1.0, "wheel"))):
        u = (t - t0) / 0.35
        if u < 0:
            continue
        e = ease_out_back(u, 1.4)
        op = clamp01(u * 3)
        dy = -90.0 * (1 - e)
        cy = y + scale * (-420.0 + i * 740.0 + dy)
        if icon == "packet":
            out.append(Placed(nirma_packet_sprite(), x, cy - 20 * scale, z,
                              scale_x=0.95 * scale, scale_y=0.95 * scale, opacity=op, fixed=True, tag="gfx:end"))
        else:
            out.append(Placed(cycle_wheel_sprite(), x, cy - 10 * scale, z,
                              scale_x=0.95 * scale, scale_y=0.95 * scale, opacity=op, fixed=True, tag="gfx:end"))
        out.append(Placed(end_line_sprite(line, round(size, 1)), x, cy + 270 * scale, z,
                          scale_x=scale, scale_y=scale, opacity=op, fixed=True, tag="gfx:end"))
    return out
