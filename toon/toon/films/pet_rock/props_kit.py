"""Shared kit for the Pet Rock props: a disk sprite cache under films/pet-rock/fit/props/cache, placement of
local parts under a parent transform, SVG shape helpers, and type set as vector outlines (system fonts).

    from toon.films.pet_rock.props_kit import cached, Xf, put, text_d, rrect_d, poly_d, ellipse_d, svg_path

Text: `text_d(text, font, size)` renders the string with PIL at high resolution and traces it back into
closed SVG rings (even-odd), so type is drawn by rsvg like every other shape: crisp at any px_per_unit,
transformable, outlined with the film's ink. `size` is the font em size in design units.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from toon.core import Placed, Sprite
from toon.fonts import font as font_file
from toon.stage import spritecache as SC

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FITDIR = ROOT / "films" / "pet-rock" / "fit" / "props"
CACHE = FITDIR / "cache"

# prop font name -> logical font (toon.fonts finds the file: macOS, Windows via WSL, Linux, or video-system/fonts/)
FONTS = {
    "rockwell": "slab", "rockwell_bold": "slab_bold",
    "typewriter": "typewriter", "typewriter_bold": "typewriter_bold", "typewriter_cond_bold": "typewriter_cond_bold",
    "rounded": "rounded_bold",
    "futura_bold": "geometric_bold", "futura_xcond": "geometric_xcond",
    "bodoni_bold": "didone_bold",
}

# ------------------------------------------------------------------------------------------ cache

_VERSION: dict = {}


def version(src_file: str = "") -> str:
    """Hash of the builder's own source file, this kit, the fitting module and the fit data: an edit to any
    of them invalidates that builder's cached sprites (and only those)."""
    if src_file not in _VERSION:
        h = hashlib.sha1()
        for p in [Path(src_file)] if src_file else []:
            h.update(p.read_bytes())
        for p in (HERE / "props_kit.py", HERE / "props_fit.py"):
            h.update(p.read_bytes())
        for p in sorted(FITDIR.glob("*.parts.json")):
            h.update(str(p.stat().st_size).encode() + p.name.encode())
        _VERSION[src_file] = h.hexdigest()[:12]
    return _VERSION[src_file]


def cached(fn):
    """Memory + disk cache for a sprite builder (returns a Sprite or a list/tuple/dict of Sprites).
    Entries are written atomically (temp file + rename, spritecache's own writer), so the renderer's
    forked workers and parallel builders never read half a file."""
    mem: dict = {}
    import inspect
    src = inspect.getsourcefile(fn) or ""

    @functools.wraps(fn)
    def wrapper(*args):
        key = repr(args)
        if key in mem:
            return mem[key]
        h = hashlib.sha1(f"{fn.__module__}.{fn.__qualname__}|{key}|{version(src)}".encode()).hexdigest()[:20]
        CACHE.mkdir(parents=True, exist_ok=True)
        base = CACHE / f"{fn.__name__}_{h}"
        if Path(f"{base}.json").exists():
            try:
                mem[key] = SC._load(base)
                return mem[key]
            except Exception:  # noqa: BLE001  corrupt entry: rebuild
                pass
        obj = fn(*args)
        try:
            SC._prune(CACHE, fn.__name__, key, keep=base.name)
            SC._save(base, obj, key)
            obj = SC._load(base)
        except OSError:
            pass
        mem[key] = obj
        return obj

    wrapper.cache_clear = mem.clear
    return wrapper


# ------------------------------------------------------------------------------------------ placement

@dataclass
class Xf:
    """A parent transform: local units -> world (pivot at x, y; uniform scale; rotation in degrees cw)."""
    x: float
    y: float
    z: float = 0.0
    s: float = 1.0
    rot: float = 0.0

    def at(self, lx: float, ly: float) -> tuple[float, float]:
        r = math.radians(self.rot)
        c, s = math.cos(r), math.sin(r)
        return self.x + self.s * (c * lx - s * ly), self.y + self.s * (s * lx + c * ly)


def put(sp: Sprite, X: Xf, lx: float = 0.0, ly: float = 0.0, rot: float = 0.0, sx: float = 1.0, sy: float = 1.0,
        tag: str = "prop", **kw) -> Placed:
    """Place a sprite whose pivot sits at local (lx, ly) of the parent X."""
    x, y = X.at(lx, ly)
    return Placed(sp, x, y, X.z, rotation=X.rot + rot, scale_x=X.s * sx, scale_y=X.s * sy, tag=tag, **kw)


def ease_out_back(t: float, k: float = 1.70158) -> float:
    t = min(1.0, max(0.0, t)) - 1.0
    return 1.0 + (k + 1.0) * t ** 3 + k * t ** 2


def ease_out(t: float, p: float = 3.0) -> float:
    t = min(1.0, max(0.0, t))
    return 1.0 - (1.0 - t) ** p


def ease_inout(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def clamp01(t: float) -> float:
    return min(1.0, max(0.0, t))


# ------------------------------------------------------------------------------------------ svg shapes

def _f(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


def poly_d(pts, closed: bool = True) -> str:
    P = np.asarray(pts, float)
    if len(P) == 0:
        return ""
    s = "M" + " L".join(f"{_f(x)},{_f(y)}" for x, y in P)
    return s + ("Z" if closed else "")


def rrect_d(x0, y0, x1, y1, r) -> str:
    r = min(r, (x1 - x0) / 2, (y1 - y0) / 2)
    return (f"M{_f(x0 + r)},{_f(y0)} H{_f(x1 - r)} A{_f(r)},{_f(r)} 0 0 1 {_f(x1)},{_f(y0 + r)} V{_f(y1 - r)} "
            f"A{_f(r)},{_f(r)} 0 0 1 {_f(x1 - r)},{_f(y1)} H{_f(x0 + r)} A{_f(r)},{_f(r)} 0 0 1 {_f(x0)},{_f(y1 - r)} "
            f"V{_f(y0 + r)} A{_f(r)},{_f(r)} 0 0 1 {_f(x0 + r)},{_f(y0)} Z")


def ellipse_d(cx, cy, rx, ry) -> str:
    return (f"M{_f(cx - rx)},{_f(cy)} A{_f(rx)},{_f(ry)} 0 1 0 {_f(cx + rx)},{_f(cy)} "
            f"A{_f(rx)},{_f(ry)} 0 1 0 {_f(cx - rx)},{_f(cy)} Z")


def svg_path(cv, d: str, fill: str | None = None, stroke: str | None = None, w: float = 0.0,
             opacity: float = 1.0, rule: str = "nonzero", cap: str = "round", join: str = "round",
             dash: str | None = None, extra: str = "") -> None:
    """A raw SVG path on a toon.draw.svg Canvas (fill and / or a stroked line of width w units)."""
    if not d:
        return
    a = [f'd="{d}"', f'fill="{fill or "none"}"']
    if rule == "evenodd":
        a.append('fill-rule="evenodd"')
    if stroke and w > 0:
        a += [f'stroke="{stroke}"', f'stroke-width="{_f(w)}"', f'stroke-linecap="{cap}"', f'stroke-linejoin="{join}"']
        if dash:
            a.append(f'stroke-dasharray="{dash}"')
    if opacity < 1:
        a.append(f'opacity="{opacity:.3f}"')
    cv.raw(f"<path {' '.join(a)} {extra}/>")


def outlined(cv, d: str, fill: str, ink: str, w: float, rule: str = "nonzero", opacity: float = 1.0) -> None:
    """Flat fill with the film's ink outline centred on its edge."""
    svg_path(cv, d, fill=fill, rule=rule, opacity=opacity)
    svg_path(cv, d, stroke=ink, w=w, opacity=opacity)


def gradient(cv, gid: str, stops, x1=0, y1=0, x2=0, y2=1) -> str:
    """A linear gradient (objectBoundingBox) in the canvas defs; stops = [(offset, colour, opacity)]."""
    s = "".join(f'<stop offset="{o}" stop-color="{c}" stop-opacity="{a}"/>' for o, c, a in stops)
    cv._defs.append(f'<linearGradient id="{gid}" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}">{s}</linearGradient>')
    return f"url(#{gid})"


# ------------------------------------------------------------------------------------------ type as outlines

@functools.lru_cache(maxsize=512)
def _glyphs(text: str, font: str, px: int):
    """Trace `text` set in `font` at `px` pixels per em -> (rings in px, ink bbox, advance, ascent)."""
    path, idx = font_file(FONTS[font])
    fnt = ImageFont.truetype(path, px, index=idx)
    asc, desc = fnt.getmetrics()
    adv = fnt.getlength(text)
    pad = px // 4
    W = int(adv + 2 * pad + px)
    H = int(asc + desc + 2 * pad)
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).text((pad, pad), text, font=fnt, fill=255)
    A = np.asarray(im)
    m = (A >= 128).astype(np.uint8)
    cs, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    rings = []
    for c in cs:
        if len(c) < 3:
            continue
        P = c[:, 0, :].astype(float)
        # light smoothing along the traced pixel edge, then simplify (keeps serifs and corners)
        if len(P) > 8:
            from scipy.ndimage import gaussian_filter1d
            P = np.stack([gaussian_filter1d(P[:, 0], 0.8, mode="wrap"), gaussian_filter1d(P[:, 1], 0.8, mode="wrap")], 1)
        P = cv2.approxPolyDP(P.astype(np.float32).reshape(-1, 1, 2), 0.35, True)[:, 0, :]
        if len(P) >= 3:
            rings.append(P - [pad, pad] + 0.5)
    ys, xs = np.nonzero(m)
    bbox = (xs.min() - pad, ys.min() - pad, xs.max() + 1 - pad, ys.max() + 1 - pad) if len(xs) else (0, 0, 0, 0)
    return rings, bbox, adv, asc


def text_d(text: str, font: str, size: float, x: float = 0.0, y: float = 0.0, anchor: str = "mm",
           px: int = 400) -> tuple[str, tuple]:
    """SVG path d (even-odd) of `text` at em `size` units. anchor: 'mm' centres the INK box on (x, y),
    'ms' centres horizontally with the baseline at y, 'ls' left/baseline. Returns (d, ink bbox in units)."""
    rings, (bx0, by0, bx1, by1), adv, asc = _glyphs(text, font, px)
    k = size / px
    if anchor == "mm":
        ox, oy = x - (bx0 + bx1) / 2 * k, y - (by0 + by1) / 2 * k
    elif anchor == "ms":
        ox, oy = x - adv / 2 * k, y - asc * k
    else:
        ox, oy = x, y - asc * k
    d = "".join(poly_d(R * k + [ox, oy]) for R in rings)
    return d, (bx0 * k + ox, by0 * k + oy, bx1 * k + ox, by1 * k + oy)


def text_width(text: str, font: str, size: float, px: int = 400) -> float:
    """Ink width of the set text in units."""
    _, (bx0, _, bx1, _), _, _ = _glyphs(text, font, px)
    return (bx1 - bx0) * size / px


def fit_size(text: str, font: str, max_w: float, max_size: float) -> float:
    w = text_width(text, font, 100.0)
    return min(max_size, max_w / max(w, 1e-6) * 100.0)


def spans_d(spans, font: str, size: float, x: float, y: float, px: int = 400):
    """A line made of coloured spans [(text, colour), ...] centred on x with the ink centred on y.
    Returns [(d, colour), ...] and the line's ink bbox."""
    path, idx = font_file(FONTS[font])
    fnt = ImageFont.truetype(path, px, index=idx)
    full = "".join(t for t, _ in spans)
    _, (bx0, by0, bx1, by1), adv, asc = _glyphs(full, font, px)
    k = size / px
    ox = x - (bx0 + bx1) / 2 * k
    oy = y - (by0 + by1) / 2 * k
    out = []
    pre = ""
    for t, col in spans:
        dx = fnt.getlength(pre) * k
        rings, _, _, _ = _glyphs(t, font, px)
        out.append(("".join(poly_d(R * k + [ox + dx, oy]) for R in rings), col))
        pre += t
    return out, (bx0 * k + ox, by0 * k + oy, bx1 * k + ox, by1 * k + oy)


def soft_ellipse(name: str, w: float, h: float, color=(60, 40, 32), alpha: float = 0.5, ppu: float = 1.0,
                 power: float = 1.6) -> Sprite:
    """A soft elliptical blob (contact shadows) with straight alpha, pivot at its centre."""
    W, H = max(8, int(w * ppu)), max(8, int(h * ppu))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.hypot((xx + 0.5 - W / 2) / (W / 2), (yy + 0.5 - H / 2) / (H / 2))
    a = np.clip(1 - r, 0, 1) ** power * alpha
    rgba = np.zeros((H, W, 4), np.uint8)
    rgba[..., :3] = color
    rgba[..., 3] = (a * 255).astype(np.uint8)
    return Sprite(name, rgba, (W / 2, H / 2), ppu)


def json_dump(path: Path, obj) -> None:
    tmp = Path(f"{path}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(path)
