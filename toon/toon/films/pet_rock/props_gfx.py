"""Pet Rock graphics drawn by code (section B of props): flat fills, the fitted props' sepia-black outline at
the same weight (3.4 units, the rock sheet's 6 px line at the rock's scale), colours sampled from the drawings
(cardboard, straw, page cream, rock greys, the leash red, the bowl blue, the cat's yellow), type set as vector
outlines in system faces: Rockwell / American Typewriter / Futura Condensed for 1970s print, Arial Rounded
Bold for signs and title cards (the caption face).

All functions are re-exported by toon.films.pet_rock.props; see each docstring for pivot and natural size.
"""
from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np

from toon.core import HEIGHT, WIDTH, Placed, Sprite
from toon.draw import fit as F
from toon.draw.svg import Canvas
from toon.films.pet_rock import props_fit as PF
from toon.films.pet_rock.props_kit import (Xf, cached, clamp01, ease_inout, ease_out, ease_out_back, ellipse_d,
                                           fit_size, gradient, outlined, poly_d, put, rrect_d, spans_d, svg_path,
                                           text_d, text_width)
from toon.stage import light

INK = "#331709"
W_OUT = 3.4                      # outline weight in units (= the fitted rock's line at natural size)
CREAM, PAPER, NEWSPRINT = "#fbf1dd", "#fbddb9", "#efe6d2"
RED, RED_D, GOLD, GOLD_D = "#cd2f27", "#9e2a20", "#f9be54", "#d9891c"
GREEN, GREEN_D, GREEN_L = "#4f8f3a", "#2f5a2a", "#cfe0b4"
CARD, CARD_D, CARD_IN = "#dd9462", "#bb7246", "#a35d36"
WOOD, WOOD_D, WOOD_L = "#8a5a32", "#6a4122", "#b07a48"
YELLOW_CAP, CAP_INK = "#ffe21a", "#1a0d07"


def _P():
    from toon.films.pet_rock import props
    return props


def _sprite(cv: Canvas, name: str) -> Sprite:
    return cv.sprite(name, (0.0, 0.0))


def _pop(t: float, dur: float = 0.25) -> float:
    return ease_out_back(t / dur) if t < dur else 1.0


# ============================================================================================ title cards

@cached
def year_card_sprite(text: str, size: float) -> Sprite:
    d, (x0, y0, x1, y1) = text_d(text, "rounded", size, 0.0, 0.0)
    cv = Canvas((x0 - 30, y0 - 30, x1 + 40, y1 + 44), scale=2.0, pad=0)
    with cv.group("translate(7,10)"):
        svg_path(cv, d, fill=CAP_INK, stroke=CAP_INK, w=size * 0.16, rule="evenodd", opacity=0.45)
    svg_path(cv, d, stroke=CAP_INK, w=size * 0.16)
    svg_path(cv, d, fill=YELLOW_CAP, rule="evenodd")
    # a thin highlight inside the top of the letters, a printed-card sheen
    with cv.clipped(d, rule="evenodd"):
        svg_path(cv, rrect_d(x0 - 10, y0 - 10, x1 + 10, y0 + (y1 - y0) * 0.22, 2), fill="#fff6b0", opacity=0.55)
    return _sprite(cv, f"pr_year_{text}")


def year_card(text: str = "1975", x: float = WIDTH / 2, y: float = 360.0, z: float = 0.0, scale: float = 1.0,
              rot: float = 0.0, t: float = 1.0, size: float | None = None) -> list[Placed]:
    """A big caption-like title card ("1975", "APRIL 1975"): Arial Rounded Bold, caption yellow, dark outline
    and drop shadow. SCREEN-FIXED: x, y in output px (centre of the text). Natural size: em 250 px, shrunk to
    fit 900 px wide. t = seconds since it appeared: a 0.25 s overshoot pop (nothing before t = 0)."""
    if t < 0:
        return []
    size = size or round(fit_size(text, "rounded", 900.0, 250.0), 1)
    s = scale * (0.55 + 0.45 * _pop(t))
    return [Placed(year_card_sprite(text, size), x, y, z, rotation=rot, scale_x=s, scale_y=s,
                   opacity=clamp01(t / 0.08 + 0.3), fixed=True, tag="gfx:year_card")]


# ============================================================================================ shop sign, tag, cards

@cached
def price_sign_sprite(text: str) -> Sprite:
    cv = Canvas((-190, -20, 190, 300), scale=4.0, pad=4)
    for sx in (-1, 1):
        svg_path(cv, poly_d([(0, 0), (sx * 128, 96)], closed=False), stroke=INK, w=4.6)
        svg_path(cv, poly_d([(0, 0), (sx * 128, 96)], closed=False), stroke="#d8c8a8", w=1.8)
        outlined(cv, ellipse_d(sx * 128, 100, 7, 7), "#c9c2b8", INK, 2.4)
    outlined(cv, rrect_d(-172, 100, 172, 282, 20), RED, INK, W_OUT)
    svg_path(cv, rrect_d(-156, 116, 156, 266, 12), stroke=PAPER, w=4.0)
    svg_path(cv, rrect_d(-160, 104, 160, 120, 6), fill="#e2574e", opacity=0.6)
    size = fit_size(text, "rockwell_bold", 264.0, 140.0)
    d, _ = text_d(text, "rockwell_bold", size, 0, 192)
    svg_path(cv, d, stroke=INK, w=7.0)
    svg_path(cv, d, fill=PAPER, rule="evenodd")
    outlined(cv, ellipse_d(0, 0, 9, 9), "#8f8a84", INK, 2.6)
    return _sprite(cv, f"pr_price_{text}")


def price_sign(text: str = "$3.95", x: float = 0.0, y: float = 0.0, z: float = 0.0, scale: float = 1.0,
               rot: float = 0.0, t: float = 0.0, sway: float = 2.5) -> list[Placed]:
    """A hanging shop price sign: red board, cream rule, the price in Rockwell Bold, on two strings from a nail.
    Pivot: the nail it hangs from. Natural size 350 x 290 units. Swings `sway` degrees (t-driven)."""
    a = rot + sway * math.sin(2 * math.pi * t / 1.9) * (0.6 + 0.4 * math.cos(2 * math.pi * t / 5.3))
    return [put(price_sign_sprite(text), Xf(x, y, z, scale, a), tag="gfx:price_sign")]


TAG_SHAPE = [(-14, -30), (150, -30), (150, 30), (-14, 30), (-34, 12), (-34, -12)]


@cached
def price_tag_sprite(text: str) -> Sprite:
    cv = Canvas((-40, -36, 156, 36), scale=5.0, pad=3)
    body = poly_d(TAG_SHAPE)
    hole = ellipse_d(-12, 0, 5.5, 5.5)
    outlined(cv, body + hole, "#f1d6a4", INK, 2.6, rule="evenodd")
    svg_path(cv, ellipse_d(-12, 0, 9.5, 9.5), stroke="#fbf1dd", w=4.0)
    svg_path(cv, ellipse_d(-12, 0, 11.6, 11.6), stroke=INK, w=1.0, opacity=0.7)
    svg_path(cv, ellipse_d(-12, 0, 5.5, 5.5), stroke=INK, w=1.4)
    if text:
        size = fit_size(text, "typewriter_bold", 118.0, 52.0)
        d, _ = text_d(text, "typewriter_bold", size, 72, 1)
        svg_path(cv, d, fill=INK, rule="evenodd")
    return _sprite(cv, f"pr_tag_{text}")


@cached
def tag_string_sprite() -> Sprite:
    cv = Canvas((-4, -4, 70, 40), scale=5.0, pad=2)
    d = "M0,0 C18,12 36,28 58,30"
    svg_path(cv, d, stroke=INK, w=3.0)
    svg_path(cv, d, stroke="#efe6d8", w=1.4)
    outlined(cv, ellipse_d(0, 0, 3.2, 3.2), "#efe6d8", INK, 1.2)
    return _sprite(cv, "pr_tag_string")


def price_tag(text: str = "1¢", x: float = 0.0, y: float = 0.0, z: float = 0.0, scale: float = 1.0,
              rot: float = 0.0, t: float = 0.0, flip: float = 0.0, back: str = "") -> list[Placed]:
    """A manila string tag ("1¢" in American Typewriter Bold). Pivot: the string's tied end (tie it to the
    rock). Natural size 190 x 70 units (string 58 + tag 184). flip 0..1 turns the tag over about its string
    axis (at flip > 0.5 its back shows, carrying `back`, e.g. "$3.95")."""
    X = Xf(x, y, z, scale, rot + 2.0 * math.sin(2 * math.pi * t / 2.3))
    c = math.cos(math.pi * clamp01(flip))
    sp = price_tag_sprite(text) if c >= 0 else price_tag_sprite(back)
    return [put(tag_string_sprite(), X, tag="gfx:tag"),
            put(sp, X, 58.0 + 12.0, 30.0, rot=6.0, sy=max(abs(c), 0.04), tag="gfx:tag")]


@cached
def command_card_sprite(word: str) -> Sprite:
    cv = Canvas((-150, -240, 150, 4), scale=4.0, pad=4)
    for sx in (-1, 1):   # the little easel's legs and the ledge
        outlined(cv, poly_d([(sx * 70, -60), (sx * 84, -60), (sx * 112, 0), (sx * 96, 0)]), WOOD, INK, 2.8)
    outlined(cv, poly_d([(0, -150), (10, -150), (24, -2), (12, -2)]), WOOD_D, INK, 2.4)
    outlined(cv, rrect_d(-134, -226, 134, -50, 14), CREAM, INK, W_OUT)
    with cv.clipped(rrect_d(-134, -226, 134, -50, 14)):
        svg_path(cv, rrect_d(-140, -232, 140, -202, 0), fill=RED)
        svg_path(cv, poly_d([(-140, -202), (140, -202)], closed=False), stroke=INK, w=2.0)
    svg_path(cv, rrect_d(-134, -226, 134, -50, 14), stroke=INK, w=W_OUT)
    outlined(cv, rrect_d(-146, -58, 146, -40, 4), WOOD_L, INK, 2.8)
    size = fit_size(word, "rounded", 210.0, 112.0)
    d, _ = text_d(word, "rounded", size, 0, -124)
    svg_path(cv, d, fill=INK, rule="evenodd")
    return _sprite(cv, f"pr_cmd_{word}")


def command_card(word: str = "SIT", x: float = 0.0, y: float = 0.0, z: float = 0.0, scale: float = 1.0,
                 rot: float = 0.0, t: float = 1.0) -> list[Placed]:
    """A training flash card (Arial Rounded Bold on cream, a red band) on a little wooden stand.
    Pivot: base centre (on the floor). Natural size 300 x 240 units. t = seconds since it popped in: overshoot
    scale pop and a damped wobble (nothing before t = 0)."""
    if t < 0:
        return []
    s = _pop(t, 0.22)
    wob = 7.0 * math.exp(-6.0 * t) * math.sin(20.0 * t)
    return [put(command_card_sprite(word), Xf(x, y, z, scale * max(s, 0.01), rot + wob), tag="gfx:card")]


TICK_PTS = np.array([(-46.0, -2.0), (-16.0, 30.0), (50.0, -46.0)])
TICK_STATES = 12


@cached
def tick_sprite(state: int) -> Sprite:
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(TICK_PTS, axis=0), axis=1))]
    want = L[-1] * state / TICK_STATES
    pts = [TICK_PTS[0]]
    for i in range(1, len(TICK_PTS)):
        if L[i] <= want:
            pts.append(TICK_PTS[i])
        else:
            u = (want - L[i - 1]) / (L[i] - L[i - 1])
            pts.append(TICK_PTS[i - 1] + u * (TICK_PTS[i] - TICK_PTS[i - 1]))
            break
    cv = Canvas((-62, -62, 66, 46), scale=4.0, pad=2)
    d = poly_d(pts, closed=False)
    svg_path(cv, d, stroke=INK, w=25.0)
    svg_path(cv, d, stroke=GREEN, w=16.0)
    svg_path(cv, d, stroke="#8cc46a", w=5.0, extra='transform="translate(-2,-3)"', opacity=0.8)
    return _sprite(cv, f"pr_tick{state}")


def tick(k: float = 1.0, x: float = 0.0, y: float = 0.0, z: float = 0.0, scale: float = 1.0, rot: float = 0.0,
         t: float = 0.0) -> list[Placed]:
    """A fat green tick drawn on: k 0..1 is how much of the stroke is laid (draw it on over 3 frames with
    k = frames_since_start / 3). Pivot: centre. Natural size 125 x 105 units."""
    st = int(round(clamp01(k) * TICK_STATES))
    if st <= 0:
        return []
    return [put(tick_sprite(st), Xf(x, y, z, scale, rot), tag="gfx:tick")]


def _star_pts(R=48.0, r=21.0, n=5):
    return [((R if i % 2 == 0 else r) * math.sin(math.pi * i / n), -(R if i % 2 == 0 else r) * math.cos(math.pi * i / n))
            for i in range(2 * n)]


@cached
def gold_star_sprite() -> Sprite:
    cv = Canvas((-54, -54, 54, 50), scale=5.0, pad=2)
    d = poly_d(_star_pts())
    svg_path(cv, d, fill=GOLD_D, stroke=GOLD_D, w=6.0, extra='transform="translate(1.5,2.5)"')
    outlined(cv, d, GOLD, INK, 2.8)
    svg_path(cv, poly_d(_star_pts(30, 13)), fill="#fbd884", opacity=0.9)
    svg_path(cv, poly_d([(-20, -14), (-6, -32), (-2, -28), (-15, -10)]), fill="#fff8e0", opacity=0.9)
    return _sprite(cv, "pr_gold_star")


def gold_star(k: float = 1.0, x: float = 0.0, y: float = 0.0, z: float = 0.0, scale: float = 1.0,
              rot: float = 0.0, t: float = 0.0, tilt: float = 0.85) -> list[Placed]:
    """A gold star sticker pressed on: k 0..1 (0..0.45 slaps on with an overshoot squash, then a shine).
    Pivot: centre. Natural size 100 x 96 units (tilt squashes it onto a floor)."""
    if k <= 0:
        return []
    e = ease_out_back(k / 0.45, 2.4)
    sq = 1.0 + 0.25 * math.exp(-8 * k) * math.sin(16 * k)
    X = Xf(x, y, z, scale, rot - 14.0 * (1 - min(1.0, k / 0.45)))
    out = [put(gold_star_sprite(), X, sx=e * sq, sy=e * tilt / sq, tag="gfx:star")]
    if 0.45 < k < 1.0:
        u = (k - 0.45) / 0.55
        fl = light.star_flare(40.0)
        out.append(put(fl, X, 18.0, -22.0, sx=math.sin(math.pi * u), sy=math.sin(math.pi * u), blend="add",
                       opacity=0.9, tag="gfx:star"))
    return out


@cached
def flower_sprite() -> Sprite:
    cv = Canvas((-120, -46, 40, 50), scale=5.0, pad=2)
    stem = "M-8,6 C-40,22 -70,26 -112,20"
    svg_path(cv, stem, stroke=INK, w=8.0)
    svg_path(cv, stem, stroke="#5e8c3a", w=4.2)
    leaf = "M-60,24 C-62,40 -44,46 -36,36 C-44,32 -52,28 -60,24 Z"
    outlined(cv, leaf, "#6f9e44", INK, 2.2)
    with cv.group("scale(1,0.72)"):
        for i in range(12):
            a = 360.0 * i / 12
            svg_path(cv, ellipse_d(0, -20, 7.5, 18), fill="#fbf6ec", stroke=INK, w=2.0,
                     extra=f'transform="rotate({a:.1f})"')
        outlined(cv, ellipse_d(0, 0, 11, 11), GOLD, INK, 2.2)
        svg_path(cv, ellipse_d(-3, -3, 4, 4), fill="#fbd884")
    return _sprite(cv, "pr_flower")


def flower(x: float = 0.0, y: float = 0.0, z: float = 0.0, scale: float = 1.0, rot: float = 0.0,
           t: float = 0.0) -> list[Placed]:
    """A tiny daisy laid on its side (to rest on the rock). Pivot: the flower head's centre.
    Natural size 150 x 80 units (stem trailing left)."""
    return [put(flower_sprite(), Xf(x, y, z, scale, rot), tag="gfx:flower")]


# ============================================================================================ order form, stamp

FORM_W, FORM_H = 430.0, 560.0
FORM_LINES = [("ITEM", "Pet Rock (boxed)"), ("QTY", ""), ("PRICE", "$3.95 each"), ("SHIP", "1975")]


@cached
def order_form_sprite() -> Sprite:
    w, h = FORM_W / 2, FORM_H / 2
    cv = Canvas((-w - 8, -h - 8, w + 10, h + 12), scale=3.0, pad=2)
    svg_path(cv, rrect_d(-w + 6, -h + 8, w + 6, h + 8, 3), fill="#000000", opacity=0.18)
    outlined(cv, rrect_d(-w, -h, w, h, 3), "#fbf6ea", INK, W_OUT)
    d, _ = text_d("ORDER FORM", "typewriter_bold", fit_size("ORDER FORM", "typewriter_bold", 300, 50), 0, -h + 52)
    svg_path(cv, d, fill=INK, rule="evenodd")
    svg_path(cv, poly_d([(-w + 26, -h + 86), (w - 26, -h + 86)], closed=False), stroke=INK, w=2.4)
    svg_path(cv, poly_d([(-w + 26, -h + 93), (w - 26, -h + 93)], closed=False), stroke=INK, w=1.0)
    y = -h + 140
    for lab, val in FORM_LINES:
        dl, bb = text_d(lab + ":", "typewriter_bold", 24, -w + 30, y, anchor="ls")
        svg_path(cv, dl, fill="#5a4a3e", rule="evenodd")
        if val:
            dv, _ = text_d(val, "typewriter", 30, -w + 150, y, anchor="ls")
            svg_path(cv, dv, fill="#24324e", rule="evenodd")
        else:   # quantity: a hand-written pen flourish, a run of loops and a swash, "lots" with no number
            x0 = -w + 152
            loops = f"M{x0},{y - 2} "
            for j in range(5):
                xx = x0 + j * 30
                loops += (f"C{xx + 10},{y - 10} {xx + 26},{y - 34} {xx + 18},{y - 38} "
                          f"C{xx + 8},{y - 40} {xx + 10},{y - 8} {xx + 30},{y - 2} ")
            loops += f"C{x0 + 170},{y + 4} {x0 + 190},{y - 6} {x0 + 205},{y - 14}"
            svg_path(cv, loops, stroke="#24324e", w=2.6)
            svg_path(cv, f"M{x0 - 4},{y + 3} C{x0 + 60},{y + 12} {x0 + 140},{y + 2} {x0 + 214},{y - 6}",
                     stroke="#24324e", w=2.2)
        svg_path(cv, poly_d([(-w + 140, y + 8), (w - 30, y + 8)], closed=False), stroke="#9c958c", w=1.4)
        y += 58
    for k in range(4):   # small print
        yy = y + 18 + k * 15
        svg_path(cv, rrect_d(-w + 30, yy, w - 30 - (80 if k == 3 else 0), yy + 4.5, 2), fill="#c2b8aa")
    sig = "M30,230 C50,206 64,240 82,214 C96,196 104,236 122,220 C136,208 150,226 176,214"
    svg_path(cv, poly_d([(10, 238), (190, 238)], closed=False), stroke="#9c958c", w=1.4)
    svg_path(cv, sig, stroke="#24324e", w=2.6)
    return _sprite(cv, "pr_order_form")


@cached
def stamp_impression_sprite(word: str) -> Sprite:
    size = fit_size(word, "rockwell_bold", 250.0, 72.0)
    d, (x0, y0, x1, y1) = text_d(word, "rockwell_bold", size, 0, 0)
    bx0, by0, bx1, by1 = x0 - 24, y0 - 22, x1 + 24, y1 + 22
    cv = Canvas((bx0 - 8, by0 - 8, bx1 + 8, by1 + 8), scale=4.0, pad=0)
    col = "#c8322a"
    svg_path(cv, rrect_d(bx0, by0, bx1, by1, 10), stroke=col, w=6.0)
    svg_path(cv, rrect_d(bx0 + 9, by0 + 9, bx1 - 9, by1 - 9, 6), stroke=col, w=2.4)
    svg_path(cv, d, fill=col, rule="evenodd")
    rgba = cv.render().copy()
    # rubber-stamp texture: ink dropouts and a lighter, uneven pressure across the impression
    H, W = rgba.shape[:2]
    rng = np.random.default_rng(11)
    n = cv2.GaussianBlur(rng.random((H, W)).astype(np.float32), (0, 0), 2.2)
    n = (n - n.mean()) / (n.std() + 1e-6)
    big = cv2.GaussianBlur(rng.random((H // 8 + 1, W // 8 + 1)).astype(np.float32), (0, 0), 3.0)
    big = cv2.resize((big - big.mean()) / (big.std() + 1e-6), (W, H))
    keep = np.clip(1.25 - 0.55 * np.clip(-n - 0.9, 0, 3) - 0.18 * np.clip(-big, 0, 3), 0.0, 1.0)
    keep[(n < -1.9)] = 0.0
    rgba[..., 3] = (rgba[..., 3] * np.clip(keep * 0.92, 0, 1)).astype(np.uint8)
    return Sprite(f"pr_stamp_imp_{word}", rgba, cv.to_px(0.0, 0.0), 4.0)


STAMP_AT = (40.0, 150.0)


def order_form(x: float = 0.0, y: float = 0.0, z: float = 0.0, scale: float = 1.0, rot: float = 0.0,
               t: float = 0.0, stamped: float = 0.0, word: str = "ORDERED") -> list[Placed]:
    """A typed department-store order form (500 Pet Rocks at $3.95). Pivot: the sheet's centre.
    Natural size 430 x 560 units. stamped 0..1: 0 = clean; > 0 the red rubber-stamp impression ORDERED is on
    the sheet (it lands slightly big and settles over the first 0.25), at STAMP_AT, turned -11 degrees."""
    X = Xf(x, y, z, scale, rot)
    out = [put(order_form_sprite(), X, tag="gfx:form")]
    if stamped > 0:
        s = 1.0 + 0.1 * (1.0 - ease_out(stamped / 0.25))
        out.append(put(stamp_impression_sprite(word), X, *STAMP_AT, rot=-11.0, sx=s, sy=s, blend="multiply",
                       opacity=0.95, tag="gfx:stamp_imp"))
    return out


@cached
def stamp_sprite() -> Sprite:
    cv = Canvas((-100, -232, 100, 4), scale=4.0, pad=4)
    outlined(cv, rrect_d(-82, -22, 82, 0, 4), "#b3352a", INK, W_OUT)
    outlined(cv, rrect_d(-94, -74, 94, -20, 8), WOOD_L, INK, W_OUT)
    for yy in (-60, -46, -34):
        svg_path(cv, f"M-80,{yy} C-40,{yy - 4} 10,{yy + 4} 80,{yy - 2}", stroke=WOOD, w=1.4)
    outlined(cv, poly_d([(-20, -74), (20, -74), (14, -150), (-14, -150)]), WOOD, INK, W_OUT)
    outlined(cv, ellipse_d(0, -184, 50, 42), WOOD_L, INK, W_OUT)
    svg_path(cv, ellipse_d(-16, -198, 16, 10), fill="#d9a070", opacity=0.9)
    svg_path(cv, poly_d([(-94, -64), (94, -64)], closed=False), stroke=WOOD_D, w=2.0)
    return _sprite(cv, "pr_stamp")


def stamp(x: float = 0.0, y: float = 0.0, z: float = 0.0, scale: float = 1.0, rot: float = 0.0,
          t: float = 0.0, press: float = 0.0) -> list[Placed]:
    """The rubber stamp: wooden knob, neck and block on a red rubber face. Pivot: the centre of the rubber
    face (put it on the paper to stamp). Natural size 190 x 230 units. press 0..1 squashes it on impact."""
    s = 1.0 - 0.08 * clamp01(press)
    return [put(stamp_sprite(), Xf(x, y, z, scale, rot), sx=1.0 + 0.04 * clamp01(press), sy=s, tag="gfx:stamp")]


# ============================================================================================ newspaper

NEWS_W, NEWS_H = 620.0, 820.0
MASTHEAD = "THE BAYSIDE HERALD"


@cached
def newspaper_sprite(headline: str) -> Sprite:
    w, h = NEWS_W / 2, NEWS_H / 2
    cv = Canvas((-w - 6, -h - 6, w + 12, h + 14), scale=2.5, pad=2)
    svg_path(cv, rrect_d(-w + 8, -h + 10, w + 8, h + 10, 2), fill="#000000", opacity=0.2)
    outlined(cv, rrect_d(-w, -h, w, h, 2), NEWSPRINT, INK, W_OUT)
    m = 26.0
    d, _ = text_d(MASTHEAD, "bodoni_bold", fit_size(MASTHEAD, "bodoni_bold", 2 * w - 2 * m, 62), 0, -h + 56)
    svg_path(cv, d, fill="#1d1612", rule="evenodd")
    for yy, ww in ((-h + 96, 3.4), (-h + 103, 1.2), (-h + 128, 1.2)):
        svg_path(cv, poly_d([(-w + m, yy), (w - m, yy)], closed=False), stroke="#1d1612", w=ww, cap="butt")
    for txt, xx, anc in (("1975", -w + m, "ls"), ("LATE EDITION", w - m - text_width("LATE EDITION", "typewriter_bold", 17), "ls"),
                         ("15¢", 0.0, "ms")):
        dd, _ = text_d(txt, "typewriter_bold", 17, xx, -h + 122, anchor=anc)
        svg_path(cv, dd, fill="#1d1612", rule="evenodd")
    # the headline: one line if it sets big enough, else two
    words = headline.split()
    one = fit_size(headline, "futura_xcond", 2 * w - 2 * m, 150)
    lines = [headline] if one >= 110 or len(words) < 2 else None
    if lines is None:
        best = min(range(1, len(words)), key=lambda k: abs(len(" ".join(words[:k])) - len(" ".join(words[k:]))))
        lines = [" ".join(words[:best]), " ".join(words[best:])]
    size = min(fit_size(L, "futura_xcond", 2 * w - 2 * m, 150) for L in lines)
    y = -h + 140 + size * 0.62
    for L in lines:
        dd, bb = text_d(L, "futura_xcond", size, 0, y)
        svg_path(cv, dd, fill="#1d1612", rule="evenodd")
        y += size * 0.86
    y0 = y - size * 0.3 + 10
    svg_path(cv, poly_d([(-w + m, y0), (w - m, y0)], closed=False), stroke="#1d1612", w=1.4, cap="butt")
    # picture box with the rock, a caption, three columns of grey text
    px0, px1, py0, py1 = -w + m, 30.0, y0 + 16, y0 + 16 + 230
    outlined(cv, rrect_d(px0, py0, px1, py1, 1), "#d8d0c2", "#1d1612", 2.2)
    with cv.clipped(rrect_d(px0, py0, px1, py1, 1)):
        svg_path(cv, rrect_d(px0, py0 + 150, px1, py1, 0), fill="#c4baa9")
        P = _P()
        gr = P._rock_geo()
        kr = 0.52
        cx, cy = (px0 + px1) / 2, py0 + 166
        svg_path(cv, ellipse_d(cx, cy - 2, 118, 14), fill="#8e8476", opacity=0.6)
        with cv.group(f"translate({cx:.2f},{cy - gr['H0'] * kr:.2f}) scale({kr:.4f})"):
            with cv.group(f"translate({-gr['c'][0] * gr['K']:.3f},{-gr['c'][1] * gr['K']:.3f}) scale({gr['K']:.6f})"):
                F.draw(cv, P._rock_f())
    rng = np.random.default_rng(3)

    def column(x0, x1, ya, yb, head=False):
        yy = ya
        if head:
            svg_path(cv, rrect_d(x0, yy, x0 + (x1 - x0) * 0.8, yy + 11, 2), fill="#3a332e")
            yy += 22
        while yy < yb:
            L = (x1 - x0) * (rng.uniform(0.85, 1.0) if rng.random() < 0.85 else rng.uniform(0.3, 0.6))
            svg_path(cv, rrect_d(x0, yy, x0 + L, yy + 4.6, 1.5), fill="#968d82")
            yy += 11.5 if rng.random() < 0.9 else 20
    column(px0, px1, py1 + 10, py1 + 34)
    column(48.0, w - m, py0, h - 24, head=True)
    column(px0, px0 + 132, py1 + 48, h - 24, head=True)
    column(px0 + 150, px1, py1 + 48, h - 24)
    svg_path(cv, poly_d([(39.0, py0), (39.0, h - 24)], closed=False), stroke="#1d1612", w=1.0)
    return _sprite(cv, f"pr_news_{headline}")


def newspaper(headline: str = "PET ROCK MANIA", x: float = 0.0, y: float = 0.0, z: float = 0.0,
              scale: float = 1.0, rot: float = 0.0, t: float = 0.0, spin: float = 1.0) -> list[Placed]:
    """A front page: masthead, dateline, the headline in Futura Condensed ExtraBold, a picture of the rock,
    dummy grey text columns. Pivot: the page centre. Natural size 620 x 820 units.
    spin 0..1: the classic spinning page: 2.5 turns and a tiny size at 0, landing flat and full size at 1."""
    e = ease_out(clamp01(spin), 3.0)
    s = scale * (0.05 + 0.95 * e)
    return [put(newspaper_sprite(headline), Xf(x, y, z, s, rot + 900.0 * (1.0 - e)), tag="gfx:newspaper")]


# ============================================================================================ TV cabinet

TV_SCREEN = (640.0, 480.0)
TV_R = 74.0


def _tv_hole_d(grow=0.0):
    w, h = TV_SCREEN[0] / 2 + grow, TV_SCREEN[1] / 2 + grow
    return rrect_d(-w, -h, w, h, TV_R + grow)


@cached
def tv_sprite(layer: str) -> Sprite:
    """'cabinet' (wood, bezel, knobs, grille; the screen is a hole), 'glare' (add), 'shade' (multiply)."""
    if layer == "cabinet":
        X0, Y0, X1, Y1 = -392.0, -318.0, 566.0, 318.0
        cv = Canvas((X0 - 6, Y0 - 6, X1 + 6, Y1 + 96), scale=2.0, pad=2)
        for lx in (X0 + 60, X1 - 70):
            outlined(cv, poly_d([(lx - 18, Y1 - 4), (lx + 18, Y1 - 4), (lx + 10, Y1 + 84), (lx - 6, Y1 + 84)]),
                     WOOD_D, INK, W_OUT)
        body = rrect_d(X0, Y0, X1, Y1, 34)
        outlined(cv, body + _tv_hole_d(26), WOOD, INK, W_OUT, rule="evenodd")
        with cv.clipped(body + _tv_hole_d(26), rule="evenodd"):
            rng = np.random.default_rng(5)
            for k in range(26):
                yy = Y0 + 12 + k * 24 + rng.uniform(-4, 4)
                a = rng.uniform(4, 12)
                svg_path(cv, f"M{X0},{yy:.1f} C{X0 + 300},{yy - a:.1f} {X0 + 600},{yy + a:.1f} {X1},{yy - a / 2:.1f}",
                         stroke=WOOD_D, w=1.6, opacity=0.55)
        svg_path(cv, rrect_d(X0 + 14, Y0 + 14, X1 - 14, Y1 - 14, 24), stroke=WOOD_L, w=3.0, opacity=0.8)
        outlined(cv, _tv_hole_d(26) + _tv_hole_d(0), "#2b2522", INK, 2.4, rule="evenodd")
        svg_path(cv, _tv_hole_d(13), stroke="#4a403b", w=2.0)
        # control panel: two knobs with tick rings, the speaker grille, a brass name plate
        px = 452.0
        for ky, ang in ((-200.0, -30.0), (-82.0, 50.0)):
            for i in range(12):
                a = math.radians(i * 30)
                svg_path(cv, poly_d([(px + 44 * math.cos(a), ky + 44 * math.sin(a)),
                                     (px + 52 * math.cos(a), ky + 52 * math.sin(a))], closed=False),
                         stroke="#e8d8b8", w=2.0)
            outlined(cv, ellipse_d(px, ky, 36, 36), "#d8cfc0", INK, W_OUT)
            outlined(cv, ellipse_d(px, ky, 22, 22), "#b9ad9c", INK, 2.0)
            a = math.radians(ang)
            svg_path(cv, poly_d([(px, ky), (px + 30 * math.sin(a), ky - 30 * math.cos(a))], closed=False),
                     stroke=INK, w=4.0)
        outlined(cv, rrect_d(px - 56, 0, px + 56, 236, 12), "#5a3a20", INK, W_OUT)
        for k in range(11):
            yy = 18 + k * 20
            svg_path(cv, poly_d([(px - 44, yy), (px + 44, yy)], closed=False), stroke="#2e1c10", w=6.0)
            svg_path(cv, poly_d([(px - 44, yy + 5), (px + 44, yy + 5)], closed=False), stroke="#7a5432", w=1.6)
        outlined(cv, rrect_d(px - 44, 256, px + 44, 282, 4), GOLD, INK, 2.0)
        return _sprite(cv, "pr_tv_cabinet")
    w, h = TV_SCREEN[0] / 2, TV_SCREEN[1] / 2
    ppu = 1.0
    W, H = int(2 * w * ppu), int(2 * h * ppu)
    m = np.zeros((H, W), np.uint8)
    cv2.rectangle(m, (0, 0), (W - 1, H - 1), 1, -1)
    r = int(TV_R * ppu)
    m[:] = 0
    cv2.rectangle(m, (r, 0), (W - r, H), 1, -1)
    cv2.rectangle(m, (0, r), (W, H - r), 1, -1)
    for cx, cy in ((r, r), (W - r, r), (r, H - r), (W - r, H - r)):
        cv2.circle(m, (cx, cy), r, 1, -1)
    din = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    rgba = np.zeros((H, W, 4), np.uint8)
    if layer == "shade":     # the tube's dark curved rim
        a = np.clip(1.0 - din / (60 * ppu), 0, 1) ** 1.6 * 0.55 * m
        rgba[..., :3] = (20, 14, 12)
    else:                    # a soft curved reflection, upper left
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        u = (xx / W - 0.28) / 0.34
        v = (yy / H - 0.22) / 0.16
        band = np.exp(-((v + 0.35 * u * u) ** 2) * 3.0) * np.exp(-(u ** 2) * 1.2)
        a = np.clip(band, 0, 1) * 0.5 * m
        rgba[..., :3] = (255, 250, 240)
    rgba[..., 3] = (a * 255).astype(np.uint8)
    return Sprite(f"pr_tv_{layer}", rgba, (W / 2, H / 2), ppu)


def tv_frame(x: float = 0.0, y: float = 0.0, z: float = -1.0, scale: float = 1.0, rot: float = 0.0,
             t: float = 0.0, glare: float = 1.0) -> list[Placed]:
    """A 1970s wooden TV cabinet to put IN FRONT of a scene: the rounded screen is a hole (TV_SCREEN =
    640 x 480 units), with the tube's dark rim (multiply) and a glass glare (add). Pivot: the screen centre.
    Natural size 960 x 720 units (cabinet 958 x 636 plus legs)."""
    X = Xf(x, y, z, scale, rot)
    return [put(tv_sprite("shade"), X, blend="multiply", tag="gfx:tv"),
            put(tv_sprite("glare"), X, blend="add", opacity=0.35 * glare, tag="gfx:tv"),
            put(tv_sprite("cabinet"), X, tag="gfx:tv")]


# ============================================================================================ mechanical counter

CW, CH, CGAP, CPITCH = 70.0, 104.0, 10.0, 112.0
WHEEL_Q = 8                      # sub-positions per digit


def _counter_dims(digits):
    w = digits * CW + (digits - 1) * CGAP
    return w, w / 2 + 34, CH / 2 + 26, CH / 2 + 52


def _window_xs(digits):
    w = digits * CW + (digits - 1) * CGAP
    return [-w / 2 + i * (CW + CGAP) for i in range(digits)]


@cached
def counter_case_sprite(digits: int, layer: str) -> Sprite:
    """'back' (the housing) or 'front' (the face plate with windows, commas, cylinder shading)."""
    w, hx, top, bot = _counter_dims(digits)
    cv = Canvas((-hx - 8, -top - 8, hx + 12, bot + 14), scale=3.0, pad=2)
    wins = "".join(rrect_d(x0, -CH / 2, x0 + CW, CH / 2, 8) for x0 in _window_xs(digits))
    if layer == "back":
        svg_path(cv, rrect_d(-hx + 6, -top + 8, hx + 6, bot + 8, 18), fill="#000000", opacity=0.25)
        outlined(cv, rrect_d(-hx, -top, hx, bot, 18), "#3a3330", INK, W_OUT)
        return _sprite(cv, f"pr_counter_back{digits}")
    plate = rrect_d(-hx + 10, -top + 10, hx - 10, bot - 10, 12)
    outlined(cv, plate + wins, "#7b6e6e", INK, 2.6, rule="evenodd")
    svg_path(cv, rrect_d(-hx + 16, -top + 14, hx - 16, -top + 22, 4), fill="#b0a3a2", opacity=0.8)
    shade = gradient(cv, f"cs{digits}", [(0, "#000000", 0.75), (0.28, "#000000", 0.0), (0.72, "#000000", 0.0),
                                         (1, "#000000", 0.8)])
    for x0 in _window_xs(digits):
        svg_path(cv, rrect_d(x0, -CH / 2, x0 + CW, CH / 2, 8), fill=shade)
        svg_path(cv, rrect_d(x0, -CH / 2, x0 + CW, CH / 2, 8), stroke=INK, w=2.6)
        svg_path(cv, rrect_d(x0 + 6, -CH / 2 + 6, x0 + CW - 6, -CH / 2 + 14, 3), fill="#ffffff", opacity=0.18)
    xs = _window_xs(digits)
    for i in range(1, digits):
        if (digits - i) % 3 == 0:
            gx = xs[i] - CGAP / 2
            cd, _ = text_d(",", "rockwell_bold", 64, gx, CH / 2 + 8, anchor="ms")
            svg_path(cv, cd, stroke=INK, w=3.0)
            svg_path(cv, cd, fill="#f2e8d4", rule="evenodd")
    for sx in (-1, 1):
        for sy in (-1, 1):
            outlined(cv, ellipse_d(sx * (hx - 22), sy * (top - 22) if sy < 0 else bot - 22, 5, 5), "#b0a3a2", INK, 1.4)
    return _sprite(cv, f"pr_counter_front{digits}")


@cached
def counter_wheel_sprite(q: int) -> Sprite:
    """One digit window's wheel at position q / WHEEL_Q digits (q < 10 * WHEEL_Q); q = -1: a blurred spin."""
    cv = Canvas((-CW / 2, -CH / 2, CW / 2, CH / 2), scale=4.0, pad=0)
    win = rrect_d(-CW / 2, -CH / 2, CW / 2, CH / 2, 8)
    svg_path(cv, win, fill="#1d1917")
    with cv.clipped(win):
        if q < 0:
            for k in range(9):
                d, _ = text_d(str(k), "futura_bold", 78, 0, -CPITCH + k * 26)
                svg_path(cv, d, fill="#f2e8d4", rule="evenodd", opacity=0.16)
            for x in (-14, 0, 14):
                svg_path(cv, poly_d([(x, -CH), (x, CH)], closed=False), stroke="#f2e8d4", w=5, opacity=0.12)
        else:
            dgt, frac = divmod(q, WHEEL_Q)
            off = -frac / WHEEL_Q * CPITCH
            for k, yy in ((dgt % 10, off), ((dgt + 1) % 10, off + CPITCH), ((dgt + 9) % 10, off - CPITCH)):
                d, _ = text_d(str(k), "futura_bold", 78, 0, yy)
                svg_path(cv, d, fill="#f2e8d4", rule="evenodd")
    return _sprite(cv, f"pr_wheel{q}")


def counter(value: float = 0.0, digits: int = 7, x: float = 0.0, y: float = 0.0, z: float = 0.0,
            scale: float = 1.0, rot: float = 0.0, t: float = 0.0, rate: float = 0.0) -> list[Placed]:
    """A mechanical odometer counter: each digit wheel rolls like the real thing (the units wheel turns
    continuously, each higher wheel rolls over only while the one below passes 9 -> 0). Commas printed under
    the windows every three digits. Pivot: centre. Natural size digits x 80 + 58 units wide, 182 tall
    (7 digits: 618 x 182). rate: value per second; wheels faster than ~10 digits per second show as a blur."""
    X = Xf(x, y, z, scale, rot)
    v = max(0.0, float(value))
    out = [put(counter_case_sprite(digits, "back"), X, tag="gfx:counter")]
    xs = _window_xs(digits)
    for i in range(digits):
        p = 10 ** i
        dgt = int(v // p) % 10
        if i == 0:
            frac = v - math.floor(v)
        else:
            low = v % p
            frac = max(0.0, low - (p - 1))
        speed = abs(rate) / p
        q = -1 if speed > 10.0 else (dgt * WHEEL_Q + int(frac * WHEEL_Q)) % (10 * WHEEL_Q)
        if v >= 10 ** digits:
            q = 9 * WHEEL_Q
        out.append(put(counter_wheel_sprite(q), X, xs[digits - 1 - i] + CW / 2, 0.0, tag="gfx:counter"))
    out.append(put(counter_case_sprite(digits, "front"), X, tag="gfx:counter"))
    return out


# ============================================================================================ money

NOTE_W, NOTE_H = 300.0, 140.0


@cached
def banknote_sprite() -> Sprite:
    w, h = NOTE_W / 2, NOTE_H / 2
    cv = Canvas((-w - 4, -h - 4, w + 4, h + 4), scale=3.0, pad=2)
    outlined(cv, rrect_d(-w, -h, w, h, 6), GREEN_L, INK, 2.8)
    svg_path(cv, rrect_d(-w + 10, -h + 10, w - 10, h - 10, 4), stroke="#3f6b3a", w=3.0)
    svg_path(cv, rrect_d(-w + 16, -h + 16, w - 16, h - 16, 3), stroke="#3f6b3a", w=1.0)
    for k in range(7):
        svg_path(cv, ellipse_d(0, 0, 54 + k * 6, 44 + k * 3), stroke="#7ea36a", w=0.9)
    outlined(cv, ellipse_d(0, 0, 42, 46), "#e2ecd0", "#3f6b3a", 2.4)
    d, _ = text_d("$", "rockwell_bold", 66, 0, 2)
    svg_path(cv, d, fill="#3f6b3a", rule="evenodd")
    for sx in (-1, 1):
        for sy in (-1, 1):
            cx, cy = sx * (w - 34), sy * (h - 30)
            outlined(cv, ellipse_d(cx, cy, 17, 17), "#e2ecd0", "#3f6b3a", 1.8)
            dd, _ = text_d("1", "rockwell_bold", 26, cx, cy)
            svg_path(cv, dd, fill="#3f6b3a", rule="evenodd")
        svg_path(cv, rrect_d(sx * 66 - 26 if sx > 0 else -92, -6, sx * 66 + 26 if sx > 0 else -40, 6, 3),
                 fill="#7ea36a", opacity=0.8)
    return _sprite(cv, "pr_banknote")


def banknote(x: float = 0.0, y: float = 0.0, z: float = 0.0, scale: float = 1.0, rot: float = 0.0,
             t: float = 0.0, flip: float = 1.0) -> list[Placed]:
    """A cartoon dollar note (no real design: a green-framed note with a $ medallion and corner 1s).
    Pivot: centre. Natural size 300 x 140 units. flip = horizontal squash (cos of its turn, -1..1)."""
    f = flip if abs(flip) > 0.05 else math.copysign(0.05, flip or 1.0)
    return [put(banknote_sprite(), Xf(x, y, z, scale, rot), sx=f, tag="gfx:note")]


def banknotes(t: float, seed: int = 0, n: int = 22, x: float = 0.0, y: float = 0.0, scale: float = 1.0,
              width: float = 1300.0, height: float = 2300.0, depths=(-160.0, -40.0, 0.0, 140.0, 380.0),
              speed: float = 1.0) -> list[Placed]:
    """Notes fluttering down across the frame at several depths (z; at rest each depth appears at its design
    size, the camera's parallax and depth of field do the rest). The field is `width` x `height` units centred
    on (x, y) and wraps, so it runs forever. Deterministic in (t, seed)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        x0 = rng.uniform(-width / 2, width / 2)
        ph = rng.uniform(0, height)
        v = rng.uniform(230, 400) * speed
        z = float(depths[i % len(depths)])
        s = rng.uniform(0.6, 1.0) * scale
        amp, fx, p1 = rng.uniform(30, 90), rng.uniform(0.5, 1.1), rng.uniform(0, 6.3)
        ff, p2, r0 = rng.uniform(0.7, 1.6), rng.uniform(0, 6.3), rng.uniform(-40, 40)
        yy = y - height / 2 + ((ph + t * v) % height)
        xx = x + x0 + amp * math.sin(2 * math.pi * fx * t + p1)
        rot = r0 + 28 * math.sin(2 * math.pi * fx * t + p1 + 1.2)
        fl = math.cos(2 * math.pi * ff * t + p2)
        out += banknote(xx, yy, z, s, rot, flip=fl)
        out[-1].scale_y *= 0.82 + 0.18 * math.cos(2 * math.pi * ff * t + p2 + 0.8)
        out[-1].tag = "gfx:notes"
    return out


@cached
def coin_sprite() -> Sprite:
    cv = Canvas((-40, -40, 40, 40), scale=6.0, pad=2)
    outlined(cv, ellipse_d(0, 0, 36, 36), "#c8794a", INK, 2.8)
    svg_path(cv, ellipse_d(0, 0, 30, 30), stroke="#9a5530", w=2.0)
    svg_path(cv, "M-26,-12 A28,28 0 0 1 10,-27", stroke="#efb88a", w=3.0)
    d, _ = text_d("1¢", "rockwell_bold", 30, 0, 1)
    svg_path(cv, d, fill="#8a4a28", rule="evenodd")
    with cv.group("translate(-1,-1)"):
        svg_path(cv, d, fill="#e6a274", rule="evenodd", opacity=0.6)
    return _sprite(cv, "pr_coin")


def coin(x: float = 0.0, y: float = 0.0, z: float = 0.0, scale: float = 1.0, rot: float = 0.0, t: float = 0.0,
         tilt: float = 0.0) -> list[Placed]:
    """A copper one-cent coin (1¢ embossed). Pivot: centre. Natural size 72 units across.
    tilt degrees: 0 = face on, 90 = edge on (squashed vertically, e.g. a coin lying on the bar seen low)."""
    c = max(0.08, abs(math.cos(math.radians(tilt))))
    return [put(coin_sprite(), Xf(x, y, z, scale, rot), sy=c, tag="gfx:coin")]


# ============================================================================================ gift wrap

WRAP_SCHEMES = [(RED, "#3f7a4a", "#fbf1dd"), ("#2f6a48", RED, "#fbf1dd"), ("#2a4f8f", "#fbf1dd", GOLD)]
WRAP_SPLIT = [(1414, -20), (1400, 90), (1430, 170), (1398, 260), (1426, 350), (1396, 440), (1430, 530),
              (1402, 620), (1428, 710), (1404, 800), (1420, 900)]


@lru_cache(maxsize=1)
def _box_silhouette():
    """The closed box's outline ring (source px), from the drawing's matte, holes closed, grown 5 px (the paper)."""
    A = PF.target("rock")
    m = np.zeros(A.shape[:2], np.uint8)
    m[:950, 1000:] = (A[:950, 1000:, 3] >= 128)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)[:, 0, :].astype(float)
    return cv2.approxPolyDP(c.astype(np.float32).reshape(-1, 1, 2), 1.0, True)[:, 0, :]


def _cb():
    g = _P()._cb_geo()
    return g["K"], g["piv"]


def _lu(pts):
    K, piv = _cb()
    return (np.asarray(pts, float) - piv) * K


def _pattern(cv, x0, y0, x1, y1, scheme, seed):
    base, c1, c2 = WRAP_SCHEMES[scheme % len(WRAP_SCHEMES)]
    svg_path(cv, rrect_d(x0, y0, x1, y1, 0), fill=base)
    step = 74.0
    rng = np.random.default_rng(seed)
    j = 0
    for yy in np.arange(y0 - step, y1 + step, step * 0.8):
        off = (j % 2) * step / 2
        for xx in np.arange(x0 - step + off, x1 + step, step):
            if (int(xx // step) + j) % 2 == 0:
                tr = [(xx, yy - 22), (xx + 16, yy + 6), (xx + 6, yy + 6), (xx + 18, yy + 22), (xx - 18, yy + 22),
                      (xx - 6, yy + 6), (xx - 16, yy + 6)]
                svg_path(cv, poly_d(tr), fill=c1)
                svg_path(cv, rrect_d(xx - 3, yy + 22, xx + 3, yy + 30, 1), fill="#6a3a1c")
            else:
                pts = [(xx + 11 * math.sin(math.pi * i / 5) * (1 if i % 2 == 0 else 0.45),
                        yy - 11 * math.cos(math.pi * i / 5) * (1 if i % 2 == 0 else 0.45)) for i in range(10)]
                svg_path(cv, poly_d(pts), fill=c2)
            svg_path(cv, ellipse_d(xx + step / 2, yy + rng.uniform(-6, 6), 3, 3), fill=c2, opacity=0.9)
        j += 1


@cached
def wrap_piece_sprite(side: str, scheme: int, seed: int) -> Sprite:
    """'left' / 'right' half of the paper (split along a torn zigzag), or 'bow'. Pivot: the piece's own
    centre (see WRAP_PIVOT)."""
    K, _ = _cb()
    if side == "bow":
        cv = Canvas((-70, -60, 70, 50), scale=4.0, pad=3)
        for sx in (-1, 1):
            outlined(cv, f"M0,0 C{sx * 20},-50 {sx * 70},-50 {sx * 62},-10 C{sx * 56},14 {sx * 24},10 0,0 Z", GOLD, INK, 2.6)
            outlined(cv, f"M{sx * 4},4 L{sx * 30},46 L{sx * 20},40 L{sx * 14},48 L{sx * 0},8 Z", GOLD, INK, 2.2)
            svg_path(cv, f"M{sx * 8},-6 C{sx * 22},-30 {sx * 44},-34 {sx * 50},-16", stroke=GOLD_D, w=2.0)
        outlined(cv, ellipse_d(0, 0, 12, 10), GOLD_D, INK, 2.4)
        return _sprite(cv, "pr_wrap_bow")
    sil = _lu(_box_silhouette())
    zig = _lu(WRAP_SPLIT)
    far = 4000.0
    if side == "whole":   # the uncut paper, shown until the tear starts
        half = np.array([[-far, -far], [far, -far], [far, far], [-far, far]])
    elif side == "left":   # each half runs 6 units past the tear, so no box shows between them before the rip
        zg = zig + [6.0, 0.0]
        half = np.vstack([zg, [[-far, zig[-1][1]], [-far, zig[0][1]]]])
    else:
        zg = zig - [6.0, 0.0]
        half = np.vstack([zg, [[far, zig[-1][1]], [far, zig[0][1]]]])
    x0, y0 = sil.min(0) - 10
    x1, y1 = sil.max(0) + 10
    piv = _wrap_pivots()[side]
    cv = Canvas((x0 - piv[0], y0 - piv[1], x1 - piv[0], y1 - piv[1]), scale=2.0, pad=4)
    sd = poly_d(sil)
    hd = poly_d(half)
    with cv.group(f"translate({-piv[0]:.2f},{-piv[1]:.2f})"):
        with cv.clipped(hd):
            with cv.clipped(sd):
                _pattern(cv, x0, y0, x1, y1, scheme, seed)
                side_face = _lu([(1698, 350), (1700, 40), (1960, 240), (1960, 640), (1698, 772)])
                svg_path(cv, poly_d(side_face), fill="#000000", opacity=0.24)
                roof = _lu([(1100, 0), (1700, 0), (1698, 350), (1110, 312)])
                svg_path(cv, poly_d(roof), fill="#ffffff", opacity=0.10)
                for band in ([(1396, 20), (1436, 22), (1436, 760), (1396, 752)],
                             [(1100, 520), (1698, 566), (1698, 600), (1100, 554)],
                             [(1698, 566), (1960, 470), (1960, 504), (1698, 600)]):
                    outlined(cv, poly_d(_lu(band)), GOLD, INK, 2.0)
                for a, b in (((1130, 312), (1698, 350)), ((1698, 350), (1698, 760)), ((1698, 350), (1940, 262))):
                    svg_path(cv, poly_d(_lu([a, b]), closed=False), stroke=INK, w=W_OUT * 0.8, opacity=0.8)
                if side != "whole":
                    edge = zig + ([6.0, 0.0] if side == "left" else [-6.0, 0.0])
                    svg_path(cv, poly_d(edge, closed=False), stroke="#fbf6ec", w=9.0)
                    svg_path(cv, poly_d(edge, closed=False), stroke=INK, w=1.6, opacity=0.7)
            svg_path(cv, sd, stroke=INK, w=W_OUT * 1.3)
    return _sprite(cv, f"pr_wrap_{side}{scheme}")


WRAP_PIVOT = {}


def _wrap_pivots():
    if not WRAP_PIVOT:
        WRAP_PIVOT.update({"left": tuple(_lu([(1270, 470)])[0]), "right": tuple(_lu([(1680, 430)])[0]),
                           "bow": tuple(_lu([(1416, 36)])[0]), "whole": (0.0, 0.0)})
    return WRAP_PIVOT


def wrapping_paper(k: float = 0.0, x: float = 0.0, y: float = 0.0, z: float = -0.5, scale: float = 1.0,
                   rot: float = 0.0, t: float = 0.0, seed: int = 0) -> list[Placed]:
    """Christmas paper wrapped round box_closed (same x, y, scale: place it over box_closed), with a gold
    ribbon and bow. k 0..1 rips it away in two snaps: a tremble, the bow pops off (k 0.12), the left half tears
    away (snap at k 0.15), the right half (snap at k 0.5); gone at k = 1. seed picks the paper (0 red with
    green trees and cream stars, 1 green, 2 blue). Pivot: the box's base centre. Natural size = the box + 5 units."""
    _wrap_pivots()
    X = Xf(x, y, z, scale, rot)
    out = []
    jit = 2.5 * math.sin(97.0 * k) if k < 0.15 else 0.0
    if k < 0.15:   # before the first snap the paper is one piece (it trembles)
        out.append(put(wrap_piece_sprite("whole", seed, seed), X, jit, 0.0, tag="gfx:wrap"))
    for side, k0, dur, dirx in (("left", 0.15, 0.4, -1.0), ("right", 0.5, 0.45, 1.0)):
        u = (k - k0) / dur
        if u >= 1 or k < 0.15:
            continue
        u = max(0.0, u)
        e = ease_out(u, 2.0)
        px, py = WRAP_PIVOT[side]
        dx = dirx * 900.0 * e + jit
        dy = -420.0 * e + 900.0 * u * u
        out.append(put(wrap_piece_sprite(side, seed, seed), X, px + dx, py + dy, rot=dirx * 75.0 * e,
                       sx=1 + 0.08 * e, sy=1 + 0.08 * e, tag="gfx:wrap"))
    u = (k - 0.12) / 0.45
    if u < 1:
        u = max(0.0, u)
        bx, by = WRAP_PIVOT["bow"]
        out.append(put(wrap_piece_sprite("bow", 0, 0), X, bx + 260 * u + jit, by - 700 * u + 600 * u * u,
                       rot=240 * u, sx=1.6, sy=1.6, opacity=1 - max(0.0, u - 0.7) / 0.3, tag="gfx:wrap"))
    return out


# ============================================================================================ cardboard fold

def _cb_box_geo():
    B0, B1, B2 = np.array([1132.0, 688.0]), np.array([1698.0, 760.0]), np.array([1940.0, 625.0])
    B3 = B0 + (B2 - B1)
    up = {0: np.array([-2.0, -376.0]), 1: np.array([0.0, -410.0]), 2: np.array([0.0, -363.0]), 3: np.array([0.0, -334.0])}
    return [B0, B1, B2, B3], up


def _quad(a, b, va, vb):
    return [a, b, b + vb, a + va]


def _bil(q, u, v):
    a, b, c, d = map(np.asarray, q)
    return (1 - v) * ((1 - u) * a + u * b) + v * ((1 - u) * d + u * c)


@cached
def fold_sprite(state: int) -> Sprite:
    """Cardboard net states 0..3 (flat sheet, walls rising, walls up with the roof panels standing, roof
    folding in), in box_closed's local units. Pivot: box_closed's base centre."""
    B, up = _cb_box_geo()
    dvec, wvec = B[3] - B[0], B[1] - B[0]
    a = {0: 0.0, 1: 50.0, 2: 90.0, 3: 90.0}[state]
    ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
    # flat directions: each wall lies outward from its base edge
    flat = {"front": -dvec * 1.15, "back": dvec * 1.15, "right": wvec / np.linalg.norm(wvec) * 300.0,
            "left": -wvec / np.linalg.norm(wvec) * 300.0}
    walls = {"front": (0, 1), "right": (1, 2), "back": (3, 2), "left": (0, 3)}
    cv = Canvas((-1100, -1300, 1100, 700), scale=1.0, pad=0)
    K, piv = _cb()

    def L(p):
        return (np.asarray(p, float) - piv) * K
    ink = W_OUT * 1.4 / 1.0
    quads = {}
    for name, (i, j) in walls.items():
        vi = ca * flat[name] + sa * up[i]
        vj = ca * flat[name] + sa * up[j]
        quads[name] = _quad(B[i], B[j], vi, vj)
    # roof panels on the front and back walls' top edges; handle panels on top of them
    roofs = {}
    for name in ("front", "back"):
        q = quads[name]
        top_a, top_b = q[3], q[2]
        out_dir = flat[name] / np.linalg.norm(flat[name])
        if state <= 1:
            r = (top_a - q[0]) / max(np.linalg.norm(top_a - q[0]), 1e-6) * 150.0
        elif state == 2:
            r = np.array([0.0, -150.0])
        else:
            inward = dvec / np.linalg.norm(dvec) * (1 if name == "front" else -1)
            r = np.array([0.0, -150.0]) * 0.5 + inward * 150.0 * 0.866
        roofs[name] = _quad(top_a, top_b, r, r)
        h = (np.array([0.0, -110.0]) if state >= 2 else r / np.linalg.norm(r) * 110.0)
        roofs[name + "_handle"] = _quad(top_a + r + (top_b - top_a) * 0.12, top_b + r - (top_b - top_a) * 0.12, h, h)
    floor = [B[0], B[1], B[2], B[3]]
    face = {"front": CARD if state >= 1 else CARD, "right": CARD_D, "back": CARD_IN if state >= 1 else CARD,
            "left": CARD_IN if state >= 1 else CARD}
    order = ["floor", "back", "back_r", "left", "right", "front", "front_r"]
    if state == 0:
        order = ["floor", "back", "left", "right", "front", "back_r", "front_r"]
    for nm in order:
        if nm == "floor":
            outlined(cv, poly_d(L(floor)), CARD_IN if state else CARD, INK, ink)
            continue
        if nm.endswith("_r"):
            base = nm[:-2]
            for key in (base, base + "_handle"):
                q = roofs[key]
                col = CARD if base == "front" else (CARD_IN if state in (1, 2) else CARD)
                outlined(cv, poly_d(L(q)), col, INK, ink)
                if key.endswith("_handle"):
                    hc = _bil(q, 0.5, 0.6)
                    hu = (q[1] - q[0]) * 0.16
                    hv = (q[3] - q[0]) * 0.13
                    hole = [hc - hu - hv, hc + hu - hv, hc + hu + hv, hc - hu + hv]
                    outlined(cv, poly_d(L(hole)), "#5a3018", INK, ink * 0.8)
                svg_path(cv, poly_d(L([q[0], q[1]]), closed=False), stroke=INK, w=ink * 0.6, dash="8,6",
                         opacity=0.8)
            continue
        q = quads[nm]
        outlined(cv, poly_d(L(q)), face[nm], INK, ink)
        svg_path(cv, poly_d(L([q[0], q[1]]), closed=False), stroke=INK, w=ink * 0.6, dash="8,6", opacity=0.8)
        holes = {"front": [(0.18, 0.55), (0.38, 0.55), (0.61, 0.55), (0.83, 0.55)], "right": [(0.36, 0.55), (0.73, 0.55)],
                 "back": [], "left": []}[nm]
        for u, v in holes:
            c = _bil(q, u, v)
            du = (q[1] - q[0]) * 0.045
            dv = (q[3] - q[0]) * 0.065
            ring = [c + du * math.cos(t) + dv * math.sin(t) for t in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
            svg_path(cv, poly_d(L(ring)), fill="#2a140a")
        # a couple of the drawing's hatch marks
        for u in (0.1, 0.86):
            p0, p1 = _bil(q, u, 0.2), _bil(q, u + 0.04, 0.32)
            svg_path(cv, poly_d(L([p0, p1]), closed=False), stroke=INK, w=1.6, opacity=0.8)
    rgba = cv.render()
    ys, xs = np.nonzero(rgba[..., 3])
    y0, y1, x0, x1 = max(0, ys.min() - 2), ys.max() + 3, max(0, xs.min() - 2), xs.max() + 3
    px, py = cv.to_px(0.0, 0.0)
    # redraw at the sprite resolution, cropped
    cv2_ = Canvas((x0 + cv.x0, y0 + cv.y0, x1 + cv.x0, y1 + cv.y0), scale=2.0, pad=0)
    cv2_._body, cv2_._defs = cv._body, cv._defs
    sp = cv2_.sprite(f"pr_fold{state}", (0.0, 0.0))
    _ = (px, py)
    return sp


def cardboard_flat(k: float = 0.0, x: float = 0.0, y: float = 0.0, z: float = 0.0, scale: float = 1.0,
                   rot: float = 0.0, t: float = 0.0) -> list[Placed]:
    """A flat die-cut cardboard sheet (air holes punched, fold lines dashed) that folds into box_closed over
    k 0..1 in five held states: flat, walls rising, walls up with the roof panels standing, roof folding in,
    then the fitted closed box itself. Each new state lands with a small squash. Pivot and frame: exactly
    box_closed's (base centre), so the last state IS box_closed(x, y, scale=scale)."""
    st = min(4, int(clamp01(k) * 5))
    f = clamp01(k) * 5 - st
    sq = 1.0 + 0.05 * (1 - min(1.0, f * 4)) if st > 0 else 1.0
    X = Xf(x, y, z, scale, rot)
    if st == 4:
        return [put(_P().box_closed_sprite(2.0), X, sx=1 / sq ** 0.5, sy=sq, tag="gfx:fold")]
    return [put(fold_sprite(st), X, sx=1 / sq ** 0.5, sy=sq, tag="gfx:fold")]


@cached
def hole_bits_sprite(kind: str) -> Sprite:
    cv = Canvas((-30, -30, 30, 30), scale=6.0, pad=2)
    if kind == "hole":
        outlined(cv, ellipse_d(0, 0, 20, 20), "#2a140a", INK, 2.0)
        svg_path(cv, "M-14,-8 A16,16 0 0 1 8,-15", stroke="#5a3018", w=2.4)
    elif kind == "chad":
        outlined(cv, ellipse_d(0, 0, 19, 17), CARD, INK, 2.4)
        svg_path(cv, "M-8,-4 L4,-10", stroke=INK, w=1.2)
    else:
        for i in range(6):
            a = math.radians(i * 60 + 15)
            svg_path(cv, poly_d([(22 * math.cos(a), 22 * math.sin(a)), (29 * math.cos(a), 29 * math.sin(a))],
                                closed=False), stroke=INK, w=2.6)
    return _sprite(cv, f"pr_hole_{kind}")


def air_hole_pop(k: float = 1.0, x: float = 0.0, y: float = 0.0, z: float = -0.2, scale: float = 1.0,
                 rot: float = 0.0, t: float = 0.0, r: float = 21.0) -> list[Placed]:
    """An air hole punched through the box: the dark hole pops open (overshoot), burst ticks flash, the
    cardboard disc flies out and drops. k 0..1. Pivot: the hole's centre (box_holes() gives the closed box's
    holes). Natural size: hole radius r (21 units = the box's holes at scale 1), the disc travels ~120."""
    if k <= 0:
        return []
    X = Xf(x, y, z, scale, rot)
    s = r / 20.0
    out = [put(hole_bits_sprite("hole"), X, sx=s * ease_out_back(k / 0.25, 2.5), sy=s * ease_out_back(k / 0.25, 2.5),
               tag="gfx:hole")]
    if k < 0.45:
        u = k / 0.45
        out.append(put(hole_bits_sprite("burst"), X, sx=s * (0.8 + 0.6 * u), sy=s * (0.8 + 0.6 * u), opacity=1 - u,
                       tag="gfx:hole"))
    u = (k - 0.05) / 0.95
    if 0 < u < 1:
        out.append(put(hole_bits_sprite("chad"), X, 40 * u, -70 * u + 260 * u * u, rot=380 * u,
                       sx=s * (1 + 0.4 * u), sy=s * (1 + 0.4 * u) * abs(math.cos(6 * u)) + 0.1, tag="gfx:hole"))
    return out


# ============================================================================================ end card

END_BG = "#f4e4c4"


@cached
def end_card_bg() -> Sprite:
    cv = Canvas((0, 0, WIDTH, HEIGHT), scale=1.0, pad=0)
    svg_path(cv, rrect_d(0, 0, WIDTH, HEIGHT, 0), fill=END_BG)
    rng = np.random.default_rng(2)
    for _ in range(140):   # a little print speckle
        x, y = rng.uniform(0, WIDTH), rng.uniform(0, HEIGHT)
        svg_path(cv, ellipse_d(x, y, rng.uniform(0.8, 2.2), rng.uniform(0.8, 2.2)), fill="#d9c49c", opacity=0.5)
    svg_path(cv, rrect_d(46, 46, WIDTH - 46, HEIGHT - 46, 18), stroke=INK, w=6.0)
    svg_path(cv, rrect_d(62, 62, WIDTH - 62, HEIGHT - 62, 12), stroke=INK, w=2.0)
    return _sprite(cv, "pr_end_bg")


def _split_line(line: str):
    words = line.split()
    if " is " in f" {line} ":
        i = words.index("is")
        return [" ".join(words[:i]), " ".join(words[i:])]
    h = len(words) // 2
    return [" ".join(words[:h]), " ".join(words[h:])]


@cached
def end_line_sprite(line: str, size: float) -> Sprite:
    parts = _split_line(line)
    cv = Canvas((-500, -size * 1.3, 500, size * 1.3), scale=2.0, pad=0)
    for row, txt in enumerate(parts):
        yy = (row - 0.5) * size * 1.08
        words = txt.split(" ")
        if row == len(parts) - 1:
            spans = [(" ".join(words[:-1]) + " ", INK), (words[-1], "#a8361f")]
        else:
            spans = [(txt, INK)]
        out, _ = spans_d(spans, "rockwell_bold", size, 0.0, yy)
        for d, col in out:
            svg_path(cv, d, fill=col, rule="evenodd")
    return _sprite(cv, f"pr_end_{line}")


def end_card(line1: str = "Your product is the rock.", line2: str = "Your brand is the box.", t: float = 2.0,
             x: float = WIDTH / 2, y: float = HEIGHT / 2, z: float = 0.0, scale: float = 1.0,
             rot: float = 0.0) -> list[Placed]:
    """The closing card, SCREEN-FIXED (x, y = the card's centre in output px, default the frame centre): a
    cream 1970s print card with a double rule, line 1 under a small rock and line 2 under a small closed box,
    in Rockwell Bold with the last word in red. t = seconds since the card began: the card fades up (0.25 s),
    line 1 lands at 0.2 s, line 2 at 1.1 s (each drops in with an overshoot). Natural size 1080 x 1920 px."""
    if t < 0:
        return []
    P = _P()
    out = [Placed(end_card_bg(), x - WIDTH / 2 * scale, y - HEIGHT / 2 * scale, z, scale_x=scale, scale_y=scale,
                  opacity=clamp01(t / 0.25), fixed=True, tag="gfx:end")]
    size = min(fit_size(p, "rockwell_bold", 860.0, 104.0) for L in (line1, line2) for p in _split_line(L))
    for i, (line, t0, icon) in enumerate(((line1, 0.2, "rock"), (line2, 1.1, "box"))):
        u = (t - t0) / 0.35
        if u < 0:
            continue
        e = ease_out_back(u, 1.4)
        op = clamp01(u * 3)
        dy = -90.0 * (1 - e)
        cy = y + scale * (-430.0 + i * 760.0 + dy)
        if icon == "rock":
            sp = P.rock_sprite(5.0)
            k = 300.0 / P.ROCK_W * scale
            out.append(Placed(sp, x, cy - 40 * scale, z, scale_x=k, scale_y=k, opacity=op, fixed=True, tag="gfx:end"))
        else:
            sp = P.box_closed_sprite(2.0)
            g = P._cb_geo()
            k = 300.0 / ((g["box"][2] - g["box"][0]) * g["K"]) * scale
            out.append(Placed(sp, x, cy + 110 * scale, z, scale_x=k, scale_y=k, opacity=op, fixed=True, tag="gfx:end"))
        out.append(Placed(end_line_sprite(line, round(size, 1)), x, cy + 300 * scale, z, scale_x=scale,
                          scale_y=scale, opacity=op, fixed=True, tag="gfx:end"))
    return out


# ============================================================================================ prewarm

def prewarm_gfx() -> None:
    for txt in ("1975", "APRIL 1975"):
        year_card_sprite(txt, round(fit_size(txt, "rounded", 900.0, 250.0), 1))
    price_sign_sprite("$3.95")
    price_tag_sprite("1¢")
    price_tag_sprite("$3.95")
    price_tag_sprite("")
    tag_string_sprite()
    for w in ("SIT", "STAY"):
        command_card_sprite(w)
    for s in range(1, TICK_STATES + 1):
        tick_sprite(s)
    gold_star_sprite()
    flower_sprite()
    order_form_sprite()
    stamp_impression_sprite("ORDERED")
    stamp_sprite()
    newspaper_sprite("PET ROCK MANIA")
    for L in ("cabinet", "glare", "shade"):
        tv_sprite(L)
    for d in (7,):
        counter_case_sprite(d, "back")
        counter_case_sprite(d, "front")
    for q in range(-1, 10 * WHEEL_Q):
        counter_wheel_sprite(q)
    banknote_sprite()
    coin_sprite()
    for side in ("left", "right", "whole"):
        wrap_piece_sprite(side, 0, 0)
    wrap_piece_sprite("bow", 0, 0)
    for s in range(4):
        fold_sprite(s)
    for kd in ("hole", "chad", "burst"):
        hole_bits_sprite(kd)
    end_card_bg()
    size = min(fit_size(p, "rockwell_bold", 860.0, 104.0) for L in ("Your product is the rock.", "Your brand is the box.")
               for p in _split_line(L))
    for L in ("Your product is the rock.", "Your brand is the box."):
        end_line_sprite(L, round(size, 1))


__all__ = ["year_card", "price_sign", "price_tag", "command_card", "tick", "gold_star", "flower", "order_form",
           "stamp", "newspaper", "tv_frame", "counter", "banknote", "banknotes", "coin", "wrapping_paper",
           "cardboard_flat", "air_hole_pop", "end_card", "TV_SCREEN", "NEWS_W", "NEWS_H", "FORM_W", "FORM_H",
           "STAMP_AT", "TICK_STATES"]
