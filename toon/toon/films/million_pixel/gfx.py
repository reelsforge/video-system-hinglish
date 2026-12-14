"""Code-drawn 2D graphics for million-pixel: retro 2005 browser pixel grid, badges, blog cards, eBay auction card."""
from __future__ import annotations

import numpy as np

from toon.core import Placed, Sprite
from toon.draw.svg import Canvas
from toon.films.pet_rock.props_kit import (
    cached,
    clamp01,
    ease_out_back,
    put,
    rrect_d,
    svg_path,
    text_d,
    fit_size,
)

INK = "#331709"
W_OUT = 3.4
CREAM = "#fbf1dd"
PAPER = "#fbddb9"
YELLOW = "#ffe21a"
RED = "#cd2f27"
BLUE = "#1c7ed6"

AD_PALETTE = [
    "#ff5a36", "#ffe21a", "#2f9e44", "#1c7ed6", "#ae3ec9",
    "#f76707", "#0ca678", "#e64980", "#4263eb", "#f08c00",
]


def _pop(t: float, dur: float = 0.22) -> float:
    return ease_out_back(t / dur) if 0.0 <= t < dur else (1.0 if t >= dur else 0.0)


@cached
def pixel_grid_sprite(filled_blocks: int, highlight_first: bool = False) -> Sprite:
    """Retro 2005 browser window containing a 10x10 block grid (380x420 world units, pivot centre)."""
    w, h = 380.0, 420.0
    x0, y0 = -w / 2, -h / 2
    cv = Canvas((x0 - 14, y0 - 14, w + 28, h + 28), scale=3.0, pad=0)

    # Drop shadow
    with cv.group("translate(6,8)"):
        svg_path(cv, rrect_d(x0, y0, x0 + w, y0 + h, 10), fill=INK, opacity=0.22)

    # Browser outer frame
    svg_path(cv, rrect_d(x0, y0, x0 + w, y0 + h, 10), fill=CREAM, stroke=INK, w=W_OUT)
    # Title bar
    svg_path(cv, rrect_d(x0, y0, x0 + w, y0 + 44, 10), fill="#d8cbb8", stroke=INK, w=W_OUT)
    for idx, col in enumerate(["#cd2f27", "#f9be54", "#4f8f3a"]):
        cx = x0 + 20 + idx * 18
        cy = y0 + 22
        svg_path(cv, f"M{cx-5},{cy}a5,5 0 1,0 10,0a5,5 0 1,0 -10,0", fill=col, stroke=INK, w=1.6)

    d_title, _ = text_d("MILLIONDOLLARHOMEPAGE", "futura_bold", 14.0, 22.0, y0 + 22.0)
    svg_path(cv, d_title, fill=INK)

    # Grid area (340 x 340)
    gx0, gy0, gs = x0 + 20.0, y0 + 60.0, 340.0
    svg_path(cv, rrect_d(gx0, gy0, gx0 + gs, gy0 + gs, 2), fill="#ffffff", stroke=INK, w=2.4)

    cell = gs / 10.0
    # Deterministic order of blocks
    rng = np.random.default_rng(2005)
    order = rng.permutation(100)
    if highlight_first:
        # Ensure centre-ish block is first
        order = np.array([44] + [int(k) for k in order if k != 44])

    for idx in range(min(filled_blocks, 100)):
        b = int(order[idx])
        r, c = divmod(b, 10)
        bx, by = gx0 + c * cell + 1.2, gy0 + r * cell + 1.2
        bw = cell - 2.4
        col = YELLOW if (highlight_first and idx == 0) else AD_PALETTE[(b * 7 + idx) % len(AD_PALETTE)]
        svg_path(cv, rrect_d(bx, by, bx + bw, by + bw, 1.5), fill=col, stroke=INK, w=1.2)
        if highlight_first and idx == 0:
            svg_path(cv, rrect_d(bx - 2, by - 2, bx + bw + 2, by + bw + 2, 2.0), stroke=RED, w=2.6)

    # Light grid lines
    lines = []
    for k in range(1, 10):
        px = gx0 + k * cell
        py = gy0 + k * cell
        lines.append(f"M{px:.1f},{gy0:.1f}V{gy0+gs:.1f}M{gx0:.1f},{py:.1f}H{gx0+gs:.1f}")
    svg_path(cv, "".join(lines), stroke="#b8ab98", w=1.0, opacity=0.7)

    return cv.sprite(f"mp_grid_{filled_blocks}_{int(highlight_first)}", (0.0, 0.0))


def pixel_grid(filled_blocks: int, x: float, y: float, z: float = 0.0, scale: float = 1.0,
               rot: float = 0.0, highlight_first: bool = False, t: float = 1.0) -> list[Placed]:
    s = scale * (0.9 + 0.1 * _pop(t, 0.18))
    return [Placed(pixel_grid_sprite(filled_blocks, highlight_first), x, y, z,
                   rotation=rot, scale_x=s, scale_y=s, tag="gfx:pixel_grid")]


@cached
def badge_sprite(label: str, sub: str = "", bg: str = YELLOW, fg: str = INK) -> Sprite:
    w, h = 300.0, 110.0 if not sub else 138.0
    x0, y0 = -w / 2, -h / 2
    cv = Canvas((x0 - 12, y0 - 12, w + 24, h + 24), scale=3.0, pad=0)
    with cv.group("translate(5,6)"):
        svg_path(cv, rrect_d(x0, y0, x0 + w, y0 + h, 10), fill=INK, opacity=0.28)
    svg_path(cv, rrect_d(x0, y0, x0 + w, y0 + h, 10), fill=bg, stroke=INK, w=W_OUT)
    svg_path(cv, rrect_d(x0 + 8, y0 + 8, x0 + w - 8, y0 + h - 8, 6), stroke=INK, w=1.6)
    sz = min(46.0, fit_size(label, "rounded", w - 36.0, 46.0))
    d1, _ = text_d(label, "rounded", sz, 0.0, -14.0 if sub else 0.0)
    svg_path(cv, d1, fill=fg)
    if sub:
        sz2 = min(22.0, fit_size(sub, "futura_bold", w - 36.0, 22.0))
        d2, _ = text_d(sub, "futura_bold", sz2, 0.0, 28.0)
        svg_path(cv, d2, fill=fg)
    return cv.sprite(f"mp_badge_{label}_{sub}_{bg}", (0.0, 0.0))


def badge(label: str, sub: str, x: float, y: float, z: float = 0.0, scale: float = 1.0,
          rot: float = 0.0, t: float = 1.0, bg: str = YELLOW, fg: str = INK) -> list[Placed]:
    if t < 0:
        return []
    s = scale * (0.45 + 0.55 * _pop(t, 0.2))
    return [Placed(badge_sprite(label, sub, bg, fg), x, y, z, rotation=rot,
                   scale_x=s, scale_y=s, opacity=clamp01(t / 0.06 + 0.35), tag="gfx:badge")]


@cached
def blog_card_sprite(site: str, title: str, col: str) -> Sprite:
    w, h = 290.0, 104.0
    x0, y0 = -w / 2, -h / 2
    cv = Canvas((x0 - 10, y0 - 10, w + 20, h + 20), scale=3.0, pad=0)
    with cv.group("translate(4,5)"):
        svg_path(cv, rrect_d(x0, y0, x0 + w, y0 + h, 8), fill=INK, opacity=0.22)
    svg_path(cv, rrect_d(x0, y0, x0 + w, y0 + h, 8), fill=CREAM, stroke=INK, w=W_OUT)
    svg_path(cv, rrect_d(x0 + 12, y0 + 12, x0 + 68, y0 + 36, 4), fill=col, stroke=INK, w=1.6)
    d_s, _ = text_d(site, "futura_bold", 14.0, x0 + 40, y0 + 24)
    svg_path(cv, d_s, fill="#ffffff")
    sz = min(24.0, fit_size(title, "rockwell_bold", w - 32.0, 24.0))
    d_t, _ = text_d(title, "rockwell_bold", sz, 0.0, 14.0)
    svg_path(cv, d_t, fill=INK)
    return cv.sprite(f"mp_blog_{site}_{title}", (0.0, 0.0))


def blog_cards(x: float, y: float, z: float = 0.0, scale: float = 1.0, t: float = 1.0) -> list[Placed]:
    items = [
        ("BLOG", "1 MILLION PIXELS?!", BLUE, -28.0, -76.0, -3.5, 0.0),
        ("FORUM", "GENIUS OR CRAZY?", "#f76707", 24.0, 8.0, 2.5, 0.16),
        ("LINK", "$1 A PIXEL VIRAL", "#2f9e44", -12.0, 92.0, -1.8, 0.32),
    ]
    out: list[Placed] = []
    for idx, (site, title, col, dx, dy, rot, delay) in enumerate(items):
        dt = t - delay
        if dt < 0:
            continue
        s = scale * (0.5 + 0.5 * _pop(dt, 0.18))
        out.append(Placed(blog_card_sprite(site, title, col), x + dx * scale, y + dy * scale,
                          z - idx * 2.0, rotation=rot, scale_x=s, scale_y=s,
                          opacity=clamp01(dt / 0.06 + 0.35), tag="gfx:blog"))
    return out
