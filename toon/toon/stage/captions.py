"""Burned-in captions: bold rounded yellow with a dark outline, lower middle of the frame.

Drawn AFTER the finish so the text stays crisp. Each chunk enters over 2 frames (20 % opacity
at 92 % scale, then 60 % at 97 %, then full) and exits on a hard cut. Never wider than max_width_frac of the frame (shrinks, then
wraps to two lines as a last resort).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..core import HEIGHT, WIDTH, Caption
from ..fonts import font as _font

ROUNDED_BOLD = ""                       # empty = the logical font "rounded_bold" (Arial Rounded MT Bold), see toon.fonts


@dataclass(frozen=True)
class CaptionStyle:
    font_path: str = ROUNDED_BOLD       # a font file, or "" for toon.fonts "rounded_bold"
    size_px: float = 90.0               # font size; Arial Rounded Bold caps = 0.74 em -> 67 px caps (6.2 % of width)
    fill: str = "#ffe21a"
    outline: str = "#1a0d07"
    outline_px: float = 5.0
    embolden_px: float = 0.0            # thicken the glyphs themselves (stroked in the fill colour) before the outline
    shadow_px: float = 4.0              # soft dark drop under the outline, 0 = off
    shadow_alpha: float = 0.5
    y_frac: float = 0.79                # vertical centre of the text block, fraction of frame height
    max_width_frac: float = 0.78
    entry_alpha: tuple[float, ...] = (0.20, 0.60)   # measured 2-frame entry, then 100 %; hard-cut exit
    entry_scale: tuple[float, ...] = (0.92, 0.97)
    tracking: float = 0.0


DEFAULT_CAPTION_STYLE = CaptionStyle()


def _hex(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


@lru_cache(maxsize=256)
def caption_image(text: str, style: CaptionStyle, scale: float) -> np.ndarray:
    """RGBA float32 (premultiplied) image of the caption, tightly cropped."""
    max_w = WIDTH * scale * style.max_width_frac
    size = style.size_px * scale
    lines = [text]
    for attempt in range(12):
        fp, fi = (style.font_path, 0) if style.font_path else _font("rounded_bold")
        font = ImageFont.truetype(fp, max(8, int(round(size))), index=fi)
        k_ = size / (style.size_px * scale) * scale
        bw = int(round(style.embolden_px * k_))
        sw = max(1, int(round(style.outline_px * k_))) + bw
        widths = [font.getbbox(ln, stroke_width=sw)[2] - font.getbbox(ln, stroke_width=sw)[0] for ln in lines]
        if max(widths) <= max_w:
            break
        if size > style.size_px * scale * 0.72:
            size *= 0.94
        elif len(lines) == 1 and " " in text:
            words = text.split()
            best = min(range(1, len(words)), key=lambda k: abs(len(" ".join(words[:k])) - len(" ".join(words[k:]))))
            lines = [" ".join(words[:best]), " ".join(words[best:])]
            size = style.size_px * scale
        else:
            size *= 0.94
    asc, desc = font.getmetrics()
    line_h = int((asc + desc) * 1.02)
    pad = sw + int(style.shadow_px * scale) + 4
    W = int(max(widths)) + 2 * pad
    H = line_h * len(lines) + 2 * pad
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    ds = ImageDraw.Draw(shadow)
    oc = _hex(style.outline)
    for k, ln in enumerate(lines):
        bb = font.getbbox(ln, stroke_width=sw)
        x = (W - (bb[2] - bb[0])) / 2 - bb[0]
        y = pad + k * line_h
        if style.shadow_px > 0:
            o = style.shadow_px * scale
            ds.text((x + o * 0.4, y + o), ln, font=font, fill=oc + (255,), stroke_width=sw, stroke_fill=oc + (255,))
        d.text((x, y), ln, font=font, fill=oc + (255,), stroke_width=sw, stroke_fill=oc + (255,))
        d.text((x, y), ln, font=font, fill=_hex(style.fill) + (255,), stroke_width=bw, stroke_fill=_hex(style.fill) + (255,))
    a = np.asarray(im, np.float32) / 255.0
    if style.shadow_px > 0:
        from PIL import ImageFilter
        s = np.asarray(shadow.filter(ImageFilter.GaussianBlur(style.shadow_px * scale * 0.6)), np.float32) / 255.0
        s[..., 3] *= style.shadow_alpha
    else:
        s = np.zeros_like(a)
    # premultiply and put text over its shadow
    pa = a.copy()
    pa[..., :3] *= pa[..., 3:4]
    ps = s.copy()
    ps[..., :3] *= ps[..., 3:4]
    return pa + ps * (1 - pa[..., 3:4])


def burn_captions(frame: np.ndarray, captions: list[Caption], index: int, style: CaptionStyle = DEFAULT_CAPTION_STYLE,
                  scale: float = 1.0) -> None:
    """Composite the active caption chunk(s) onto an RGB uint8 frame in place."""
    H, W = frame.shape[:2]
    for c in captions:
        if not (c.start_frame <= index < c.end_frame):
            continue
        k = index - c.start_frame
        op, sc = (style.entry_alpha[k], style.entry_scale[k]) if k < len(style.entry_alpha) else (1.0, 1.0)
        img = caption_image(c.text, style, round(scale * sc, 4))
        h, w = img.shape[:2]
        x0 = int(round(W / 2 - w / 2))
        yf = c.y if getattr(c, "y", None) is not None else style.y_frac
        y0 = int(round(H * yf - h / 2))
        xs0, ys0 = max(0, x0), max(0, y0)
        xs1, ys1 = min(W, x0 + w), min(H, y0 + h)
        if xs1 <= xs0 or ys1 <= ys0:
            continue
        src = img[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0] * op
        dst = frame[ys0:ys1, xs0:xs1].astype(np.float32) / 255.0
        dst = src[..., :3] + dst * (1 - src[..., 3:4])
        frame[ys0:ys1, xs0:xs1] = (np.clip(dst, 0, 1) * 255 + 0.5).astype(np.uint8)


def caption_band(text: str | None, style: CaptionStyle = DEFAULT_CAPTION_STYLE, scale: float = 1.0) -> tuple[float, float]:
    """(width, height) in output px of the caption block (a 3-word worst case if text is None)."""
    if text is None:
        return WIDTH * scale * style.max_width_frac, style.size_px * scale * 1.45
    img = caption_image(text, style, scale)
    return float(img.shape[1]), float(img.shape[0])


def clear_caption_y(boxes, text: str | None = None, style: CaptionStyle = DEFAULT_CAPTION_STYLE, scale: float = 1.0,
                    default: float | None = None, lo: float = 0.55, hi: float = 0.92, margin_px: float = 14.0) -> float:
    """Pick the caption centre height (fraction of frame height) in [lo, hi] nearest `default`
    (0.79) whose caption block does not overlap any keep-clear box (x0, y0, x1, y1 in output px:
    faces, hands). If no height in range is clear (a face filling the frame), keeps `default`:
    captions stay in the lower middle rather than jumping to the top."""
    default = style.y_frac if default is None else default
    W, H = WIDTH * scale, HEIGHT * scale
    bw, bh = caption_band(text, style, scale)
    bx0, bx1 = W / 2 - bw / 2 - margin_px, W / 2 + bw / 2 + margin_px
    cands = sorted({round(min(hi, max(lo, default + d * 0.01)), 3) for d in range(-80, 81)},
                   key=lambda y: (abs(y - default), -y))
    best, best_ov = default, float("inf")
    for y in cands:
        cy = y * H
        by0, by1 = cy - bh / 2 - margin_px, cy + bh / 2 + margin_px
        ov = 0.0
        for b in boxes or ():
            if b is None:
                continue
            ix = max(0.0, min(bx1, b[2]) - max(bx0, b[0]))
            iy = max(0.0, min(by1, b[3]) - max(by0, b[1]))
            ov += ix * iy
        if ov == 0.0:
            return y
    return default
