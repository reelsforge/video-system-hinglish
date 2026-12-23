"""Code-drawn 2D SVG graphics for fevicol-bond: boiling saresh pot, broken & bonded wood joints,
chemical resin beaker, white resin drop, iconic Fevicol dabba, 30g collapsible tube, drifting tubes,
badges, and custom Hinglish end card."""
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
    rrect_d,
    spans_d,
    svg_path,
    text_d,
)

INK = "#331709"
W_OUT = 3.4
CREAM = "#fbf1dd"
YELLOW = "#ffd400"
FEV_BLUE = "#145da0"
FEV_RED = "#d62828"
WOOD_A = "#c68b59"
WOOD_B = "#9c6644"
END_BG = "#f4e4c4"


def _pop(t: float, dur: float = 0.22) -> float:
    return ease_out_back(t / dur) if 0.0 <= t < dur else (1.0 if t >= dur else 0.0)


@cached
def saresh_pot_sprite() -> Sprite:
    """Dark boiling pot of smelly animal-fat saresh glue over red embers (260 x 260 units)."""
    cv = Canvas((-145, -145, 290, 290), scale=3.0, pad=0)
    # Glowing embers below pot
    for ex, ey, er, col in [(-55, 102, 24, "#e8590c"), (0, 108, 30, "#f76707"), (55, 102, 24, "#d9480f")]:
        outlined(cv, ellipse_d(ex, ey, er, er * 0.52), col, INK, 2.2)
    # Dark cauldron body
    pot = poly_d([(-95, -45), (95, -45), (78, 86), (-78, 86)])
    outlined(cv, pot, "#3b322c", INK, W_OUT)
    outlined(cv, rrect_d(-104, -56, 104, -38, 8), "#4c4038", INK, 3.0)
    # Thick brownish-yellow bubbling glue rim & bubbles
    outlined(cv, ellipse_d(0, -48, 86, 18), "#a67c37", INK, 2.6)
    for bx, by, br in [(-44, -60, 16), (-6, -70, 20), (34, -58, 15)]:
        outlined(cv, ellipse_d(bx, by, br, br * 0.78), "#c99e4c", INK, 2.2)
    # Wavy green stink fumes
    for sx in (-48, 0, 48):
        fume = poly_d([(sx, -82), (sx - 10, -102), (sx + 10, -120), (sx - 4, -138)], closed=False)
        svg_path(cv, fume, stroke="#74b816", w=5.0, opacity=0.75)
    return cv.sprite("fev_saresh_pot", (0.0, 0.0))


def saresh_pot(x: float, y: float, z: float = 0.0, scale: float = 1.0, rot: float = 0.0,
               t: float = 1.0) -> list[Placed]:
    if t < 0:
        return []
    s = scale * (0.75 + 0.25 * _pop(t, 0.22))
    wob = rot + 1.5 * math.sin(t * 7.0)
    return [Placed(saresh_pot_sprite(), x, y, z, rotation=wob, scale_x=s, scale_y=s,
                   opacity=clamp01(t / 0.08 + 0.35), tag="gfx:saresh_pot")]


@cached
def wood_joint_sprite(broken: bool = False) -> Sprite:
    """Two wooden blocks either snapped apart (broken=True) or locked by white Fevicol seam."""
    cv = Canvas((-185, -110, 370, 220), scale=3.0, pad=0)
    if broken:
        with cv.group("translate(-14,8) rotate(-9)"):
            outlined(cv, rrect_d(-138, -58, -12, 58, 6), WOOD_A, INK, W_OUT)
            svg_path(cv, poly_d([(-110, -24), (-40, -20)], closed=False), stroke=WOOD_B, w=3.0)
            svg_path(cv, poly_d([(-118, 20), (-36, 26)], closed=False), stroke=WOOD_B, w=3.0)
        with cv.group("translate(14,10) rotate(9)"):
            outlined(cv, rrect_d(12, -58, 138, 58, 6), WOOD_A, INK, W_OUT)
            svg_path(cv, poly_d([(36, -22), (112, -16)], closed=False), stroke=WOOD_B, w=3.0)
            svg_path(cv, poly_d([(42, 22), (118, 18)], closed=False), stroke=WOOD_B, w=3.0)
        # Jagged crack flash
        crack = poly_d([(-6, -68), (8, -22), (-10, 8), (10, 42), (-4, 72)], closed=False)
        svg_path(cv, crack, stroke=FEV_RED, w=6.0)
    else:
        with cv.group("translate(6,8)"):
            svg_path(cv, rrect_d(-148, -58, 148, 58, 8), fill=INK, opacity=0.22)
        outlined(cv, rrect_d(-148, -58, 148, 58, 8), WOOD_A, INK, W_OUT)
        for yy in (-28, 0, 28):
            svg_path(cv, poly_d([(-128, yy), (-18, yy + 3)], closed=False), stroke=WOOD_B, w=2.8)
            svg_path(cv, poly_d([(18, yy - 2), (128, yy + 2)], closed=False), stroke=WOOD_B, w=2.8)
        # Clean white Fevicol bond seam down center
        outlined(cv, rrect_d(-10, -64, 10, 64, 5), "#ffffff", INK, 2.8)
        outlined(cv, rrect_d(-6, -54, 6, 54, 3), "#e7f5ff", FEV_BLUE, 1.4)
    return cv.sprite(f"fev_wood_joint_{'broken' if broken else 'solid'}", (0.0, 0.0))


def wood_joint(broken: bool = False, x: float = 0.0, y: float = 0.0, z: float = 0.0,
               scale: float = 1.0, rot: float = 0.0, t: float = 1.0) -> list[Placed]:
    if t < 0:
        return []
    s = scale * (0.6 + 0.4 * _pop(t, 0.2))
    return [Placed(wood_joint_sprite(broken), x, y, z, rotation=rot, scale_x=s, scale_y=s,
                   opacity=clamp01(t / 0.06 + 0.35), tag="gfx:wood_joint")]


@cached
def resin_beaker_sprite() -> Sprite:
    """Chemical lab flask filled with clean white synthetic resin (220 x 260 units)."""
    cv = Canvas((-120, -140, 240, 280), scale=3.0, pad=0)
    body = poly_d([(-42, -96), (42, -96), (86, 94), (-86, 94)])
    outlined(cv, body, "#e7f5ff", INK, W_OUT)
    liq = poly_d([(-60, 4), (60, 4), (82, 88), (-82, 88)])
    outlined(cv, liq, "#ffffff", FEV_BLUE, 2.2)
    for bx, by, br in [(-30, 26, 9), (8, 42, 12), (34, 18, 8)]:
        outlined(cv, ellipse_d(bx, by, br, br), "#d0ebff", FEV_BLUE, 1.6)
    outlined(cv, rrect_d(-52, -108, 52, -90, 6), "#d0ebff", INK, 2.8)
    return cv.sprite("fev_resin_beaker", (0.0, 0.0))


def resin_beaker(x: float, y: float, z: float = 0.0, scale: float = 1.0, rot: float = 0.0,
                 t: float = 1.0) -> list[Placed]:
    if t < 0:
        return []
    s = scale * (0.75 + 0.25 * _pop(t, 0.22))
    return [Placed(resin_beaker_sprite(), x, y, z, rotation=rot, scale_x=s, scale_y=s, tag="gfx:resin_beaker")]


@cached
def resin_drop_sprite() -> Sprite:
    """Glossy pure-white synthetic adhesive droplet (200 x 240 units)."""
    cv = Canvas((-110, -130, 220, 260), scale=3.0, pad=0)
    drop = poly_d([(0, -105), (48, -28), (76, 36), (62, 86), (0, 106), (-62, 86), (-76, 36), (-48, -28)])
    with cv.group("translate(6,8)"):
        svg_path(cv, drop, fill=INK, opacity=0.20)
    outlined(cv, drop, "#ffffff", INK, W_OUT)
    svg_path(cv, ellipse_d(-26, 20, 16, 34), fill="#e7f5ff", opacity=0.9)
    svg_path(cv, ellipse_d(-30, 8, 7, 18), fill="#ffffff")
    return cv.sprite("fev_resin_drop", (0.0, 0.0))


def resin_drop(x: float, y: float, z: float = 0.0, scale: float = 1.0, rot: float = 0.0,
               t: float = 1.0) -> list[Placed]:
    if t < 0:
        return []
    s = scale * (0.55 + 0.45 * _pop(t, 0.22))
    return [Placed(resin_drop_sprite(), x, y, z, rotation=rot, scale_x=s, scale_y=s, tag="gfx:resin_drop")]


@cached
def fevicol_dabba_sprite() -> Sprite:
    """Iconic yellow-and-blue Fevicol container with bold red FEVICOL banner (240 x 300 units)."""
    w, h = 230.0, 285.0
    x0, y0 = -w / 2, -h / 2
    cv = Canvas((x0 - 16, y0 - 16, w + 32, h + 32), scale=3.0, pad=0)
    with cv.group("translate(6,8)"):
        svg_path(cv, rrect_d(x0, y0 + 26, x0 + w, y0 + h, 18), fill=INK, opacity=0.24)
    # Yellow cylindrical body
    outlined(cv, rrect_d(x0, y0 + 24, x0 + w, y0 + h, 18), YELLOW, INK, W_OUT)
    # Blue cap + lower blue stripe
    outlined(cv, rrect_d(x0 + 18, y0 - 4, x0 + w - 18, y0 + 42, 12), FEV_BLUE, INK, W_OUT)
    outlined(cv, rrect_d(x0 + 4, y0 + h - 46, x0 + w - 4, y0 + h - 4, 12), FEV_BLUE, INK, 2.6)
    # Iconic twin-arch bond emblem in blue above banner
    for sx in (-1, 1):
        arch = poly_d([(sx * 10, -34), (sx * 46, -54), (sx * 64, -22), (sx * 36, -12)], closed=True)
        outlined(cv, arch, FEV_BLUE, INK, 2.2)
    # Bold red FEVICOL banner
    outlined(cv, rrect_d(x0 + 10, -6, x0 + w - 10, 62, 10), FEV_RED, INK, 2.8)
    d_brand, _ = text_d("FEVICOL", "rounded", 42.0, 0.0, 28.0)
    svg_path(cv, d_brand, stroke=INK, w=4.5)
    svg_path(cv, d_brand, fill="#ffffff", rule="evenodd")
    d_sub, _ = text_d("STRONG ADHESIVE", "futura_bold", 15.0, 0.0, y0 + h - 25.0)
    svg_path(cv, d_sub, fill="#ffffff")
    return cv.sprite("fev_dabba", (0.0, 0.0))


def fevicol_dabba(x: float, y: float, z: float = 0.0, scale: float = 1.0, rot: float = 0.0,
                  t: float = 1.0) -> list[Placed]:
    if t < 0:
        return []
    s = scale * (0.55 + 0.45 * _pop(t, 0.22))
    return [Placed(fevicol_dabba_sprite(), x, y, z, rotation=rot, scale_x=s, scale_y=s,
                   opacity=clamp01(t / 0.06 + 0.35), tag="gfx:fevicol_dabba")]


@cached
def fevicol_tube_sprite() -> Sprite:
    """Classic 1970 30-gram Fevicol squeeze tube (150 x 300 units, pivot centre)."""
    cv = Canvas((-95, -165, 190, 330), scale=3.0, pad=0)
    with cv.group("translate(6,8)"):
        svg_path(cv, poly_d([(-58, -110), (58, -110), (42, 95), (-42, 95)]), fill=INK, opacity=0.22)
    # Crimped top tail
    outlined(cv, rrect_d(-64, -126, 64, -104, 4), "#e9ecef", INK, 2.6)
    # White/blue tapered tube body
    body = poly_d([(-58, -104), (58, -104), (40, 88), (-40, 88)])
    outlined(cv, body, "#ffffff", INK, W_OUT)
    outlined(cv, poly_d([(-52, -72), (52, -72), (46, -12), (-46, -12)]), FEV_BLUE, INK, 2.4)
    outlined(cv, poly_d([(-48, -6), (48, -6), (44, 34), (-44, 34)]), FEV_RED, INK, 2.4)
    d_t, _ = text_d("FEVICOL", "futura_bold", 20.0, 0.0, -42.0)
    svg_path(cv, d_t, fill="#ffffff", rule="evenodd")
    d_g, _ = text_d("30g", "rounded", 26.0, 0.0, 14.0)
    svg_path(cv, d_g, fill="#ffffff", rule="evenodd")
    # Red conical nozzle cap pointing down
    outlined(cv, poly_d([(-22, 88), (22, 88), (10, 134), (-10, 134)]), FEV_RED, INK, 2.8)
    return cv.sprite("fev_tube_30g", (0.0, 0.0))


def fevicol_tube(x: float, y: float, z: float = 0.0, scale: float = 1.0, rot: float = 0.0,
                 t: float = 1.0) -> list[Placed]:
    if t < 0:
        return []
    s = scale * (0.55 + 0.45 * _pop(t, 0.22))
    return [Placed(fevicol_tube_sprite(), x, y, z, rotation=rot, scale_x=s, scale_y=s,
                   opacity=clamp01(t / 0.06 + 0.35), tag="gfx:fevicol_tube")]


def drifting_tubes(t: float, seed: int = 1970, n: int = 14, x: float = 0.0, y: float = 0.0,
                   scale: float = 0.42, width: float = 1100.0, height: float = 1400.0,
                   depths=(-100.0, 20.0, 140.0, 260.0)) -> list[Placed]:
    rng = np.random.default_rng(seed)
    sp = fevicol_tube_sprite()
    out = []
    for i in range(n):
        x0 = rng.uniform(-width / 2, width / 2)
        ph = rng.uniform(0, height)
        v = rng.uniform(180, 320)
        z = float(depths[i % len(depths)])
        s = rng.uniform(0.75, 1.15) * scale
        amp, fx, p1 = rng.uniform(25, 65), rng.uniform(0.5, 1.0), rng.uniform(0, 6.3)
        r0 = rng.uniform(-30, 30)
        yy = y - height / 2 + ((ph + t * v) % height)
        xx = x + x0 + amp * math.sin(2 * math.pi * fx * t + p1)
        rot = r0 + 22 * math.sin(2 * math.pi * fx * t + p1 + 0.9)
        out.append(Placed(sp, xx, yy, z, rotation=rot, scale_x=s, scale_y=s, tag="gfx:tubes"))
    return out


@cached
def badge_sprite(label: str, sub: str = "", bg: str = YELLOW, fg: str = INK) -> Sprite:
    w, h = 330.0, 112.0 if not sub else 142.0
    x0, y0 = -w / 2, -h / 2
    cv = Canvas((x0 - 12, y0 - 12, w + 24, h + 24), scale=3.0, pad=0)
    with cv.group("translate(5,6)"):
        svg_path(cv, rrect_d(x0, y0, x0 + w, y0 + h, 10), fill=INK, opacity=0.28)
    outlined(cv, rrect_d(x0, y0, x0 + w, y0 + h, 10), bg, INK, W_OUT)
    svg_path(cv, rrect_d(x0 + 8, y0 + 8, x0 + w - 8, y0 + h - 8, 6), stroke=INK, w=1.6)
    sz = min(44.0, fit_size(label, "rounded", w - 36.0, 44.0))
    d1, _ = text_d(label, "rounded", sz, 0.0, -14.0 if sub else 0.0)
    svg_path(cv, d1, fill=fg, rule="evenodd")
    if sub:
        sz2 = min(22.0, fit_size(sub, "futura_bold", w - 36.0, 22.0))
        d2, _ = text_d(sub, "futura_bold", sz2, 0.0, 28.0)
        svg_path(cv, d2, fill=fg, rule="evenodd")
    return cv.sprite(f"fev_badge_{label}_{sub}_{bg}", (0.0, 0.0))


def badge(label: str, sub: str, x: float, y: float, z: float = 0.0, scale: float = 1.0,
          rot: float = 0.0, t: float = 1.0, bg: str = YELLOW, fg: str = INK) -> list[Placed]:
    if t < 0:
        return []
    s = scale * (0.45 + 0.55 * _pop(t, 0.2))
    return [Placed(badge_sprite(label, sub, bg, fg), x, y, z, rotation=rot,
                   scale_x=s, scale_y=s, opacity=clamp01(t / 0.06 + 0.35), tag="gfx:badge")]


@cached
def end_card_bg() -> Sprite:
    cv = Canvas((0, 0, WIDTH, HEIGHT), scale=1.0, pad=0)
    svg_path(cv, rrect_d(0, 0, WIDTH, HEIGHT, 0), fill=END_BG)
    rng = np.random.default_rng(1959)
    for _ in range(140):
        xx, yy = rng.uniform(0, WIDTH), rng.uniform(0, HEIGHT)
        svg_path(cv, ellipse_d(xx, yy, rng.uniform(0.8, 2.2), rng.uniform(0.8, 2.2)), fill="#d9c49c", opacity=0.5)
    svg_path(cv, rrect_d(46, 46, WIDTH - 46, HEIGHT - 46, 18), stroke=INK, w=6.0)
    svg_path(cv, rrect_d(62, 62, WIDTH - 62, HEIGHT - 62, 12), stroke=INK, w=2.0)
    return cv.sprite("fev_end_bg", (0.0, 0.0))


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
    return cv.sprite(f"fev_end_{line}", (0.0, 0.0))


def end_card(line1: str = "Dukaandaar nahi.", line2: str = "Ustaad ko apna brand banao.",
             t: float = 2.0, x: float = WIDTH / 2, y: float = HEIGHT / 2,
             z: float = 0.0, scale: float = 1.0) -> list[Placed]:
    if t < 0:
        return []
    out = [Placed(end_card_bg(), x - WIDTH / 2 * scale, y - HEIGHT / 2 * scale, z,
                  scale_x=scale, scale_y=scale, opacity=clamp01(t / 0.25), fixed=True, tag="gfx:end")]
    size = min(fit_size(p, "rockwell_bold", 840.0, 96.0) for L in (line1, line2) for p in _split_line(L))
    for i, (line, t0, icon) in enumerate(((line1, 0.2, "dabba"), (line2, 1.0, "tube"))):
        u = (t - t0) / 0.35
        if u < 0:
            continue
        e = ease_out_back(u, 1.4)
        op = clamp01(u * 3)
        dy = -90.0 * (1 - e)
        cy = y + scale * (-420.0 + i * 740.0 + dy)
        if icon == "dabba":
            out.append(Placed(fevicol_dabba_sprite(), x, cy - 20 * scale, z,
                              scale_x=0.95 * scale, scale_y=0.95 * scale, opacity=op, fixed=True, tag="gfx:end"))
        else:
            out.append(Placed(fevicol_tube_sprite(), x, cy - 10 * scale, z,
                              scale_x=0.88 * scale, scale_y=0.88 * scale, opacity=op, fixed=True, tag="gfx:end"))
        out.append(Placed(end_line_sprite(line, round(size, 1)), x, cy + 270 * scale, z,
                          scale_x=scale, scale_y=scale, opacity=op, fixed=True, tag="gfx:end"))
    return out
