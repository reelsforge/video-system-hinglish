"""Storyboard-rough drawing kit: grey-blue sketch line on cream paper, three flat grey tones, one accent.

Everything returns SVG fragments (strings) in local design units; `raster()` turns a fragment into a
core.Sprite through rsvg-convert, cached on disk by content hash. Lines are wobbly double passes
drawn with SVG strokes (fine for boards; the production ink rule does not apply to roughs).
"""
from __future__ import annotations

import hashlib
import io
import math
import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from toon.core import Sprite

PAPER = "#f3ecda"
LINE = "#44526c"       # grey-blue sketch line
T1 = "#e2ddd0"         # light tone (lit surfaces)
T2 = "#b9bcc0"         # mid tone
T3 = "#7f8794"         # dark tone (shadow)
T4 = "#4f5868"         # night / deepest
SKIN = "#efe6d6"
WHITE = "#fbf8ef"
ACCENT = "#e5542b"     # the one accent: where the eye goes
CHALK = "#eef0ea"

CACHE = Path(os.environ.get("KB_CACHE", "/private/tmp/claude-501/-Users-vivek-Desktop-Editing-Work/"
                            "17256e99-00ad-45f7-917c-c1adbdaefe17/scratchpad/board/cache"))


def rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


# ------------------------------------------------------------------ geometry helpers

def _rng(*key) -> np.random.Generator:
    h = hashlib.md5(repr([round(float(k), 1) if isinstance(k, (int, float)) else k for k in key]).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def ell(cx, cy, rx, ry, rot=0.0, n=36, a0=0.0, a1=360.0):
    r = math.radians(rot)
    c, s = math.cos(r), math.sin(r)
    out = []
    for k in range(n + (0 if a1 - a0 >= 360 else 1)):
        a = math.radians(a0 + (a1 - a0) * k / n)
        x, y = rx * math.cos(a), ry * math.sin(a)
        out.append((cx + x * c - y * s, cy + x * s + y * c))
    return out


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def xf(pts, dx=0.0, dy=0.0, s=1.0, rot=0.0, sx=None, sy=None, ox=0.0, oy=0.0):
    """Scale/rotate about (ox, oy) then translate."""
    r = math.radians(rot)
    c, si = math.cos(r), math.sin(r)
    sx = s if sx is None else sx
    sy = s if sy is None else sy
    out = []
    for x, y in pts:
        x, y = (x - ox) * sx, (y - oy) * sy
        out.append((ox + x * c - y * si + dx, oy + x * si + y * c + dy))
    return out


def _resample(pts, closed, step):
    P = list(pts) + ([pts[0]] if closed else [])
    out = [P[0]]
    for a, b in zip(P, P[1:]):
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        n = max(1, int(L / step))
        for k in range(1, n + 1):
            out.append((a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n))
    return out[:-1] if closed else out


def _smooth_d(pts, closed=False):
    """Catmull-Rom through pts -> cubic bezier path data."""
    if len(pts) < 2:
        return ""
    P = list(pts)
    n = len(P)
    d = [f"M{P[0][0]:.1f},{P[0][1]:.1f}"]
    rng_ = range(n) if closed else range(n - 1)
    for i in rng_:
        p0 = P[(i - 1) % n] if (closed or i > 0) else P[i]
        p1, p2 = P[i], P[(i + 1) % n]
        p3 = P[(i + 2) % n] if (closed or i + 2 < n) else P[(i + 1) % n]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        d.append(f"C{c1[0]:.1f},{c1[1]:.1f} {c2[0]:.1f},{c2[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}")
    if closed:
        d.append("Z")
    return "".join(d)


def _fill_d(pts):
    """Closed smooth path that stays on the polygon (resampled first so Catmull-Rom cannot balloon)."""
    return _smooth_d(_resample(list(pts), True, 18.0), True)


def _wobble(pts, closed, amp, step, rng):
    R = _resample(pts, closed, step)
    if len(R) < 2:
        return R
    out = []
    ph = rng.uniform(0, 6.28, 3)
    for k, (x, y) in enumerate(R):
        a, b = R[max(0, k - 1)], R[min(len(R) - 1, k + 1)]
        tx, ty = b[0] - a[0], b[1] - a[1]
        L = math.hypot(tx, ty) or 1.0
        nx, ny = -ty / L, tx / L
        o = amp * (0.6 * math.sin(k * 0.9 + ph[0]) + 0.4 * math.sin(k * 2.3 + ph[1])) + rng.normal(0, amp * 0.25)
        out.append((x + nx * o, y + ny * o))
    return out


# ------------------------------------------------------------------ marks

def stroke(pts, w=4.0, col=LINE, closed=False, amp=1.6, passes=2, op=0.9, step=26.0, cap="round"):
    """A sketchy line: `passes` wobbly strokes, the second thinner and fainter, slightly overshooting."""
    if len(pts) < 2:
        return ""
    rng = _rng("s", *[c for p in pts[:6] for c in p], len(pts), w)
    out = []
    for k in range(passes):
        P = list(pts)
        if not closed and k == 1 and len(P) >= 2:  # overshoot the ends a little, like a quick pencil pass
            (x0, y0), (x1, y1) = P[0], P[1]
            L = math.hypot(x1 - x0, y1 - y0) or 1
            P[0] = (x0 - (x1 - x0) / L * w * 1.5, y0 - (y1 - y0) / L * w * 1.5)
        W_ = _wobble(P, closed, amp * (1 + k * 0.6), step, rng)
        d = _smooth_d(W_, closed)
        out.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{w * (1 - 0.45 * k):.2f}" '
                   f'stroke-linecap="{cap}" stroke-linejoin="round" opacity="{op * (1 - 0.35 * k):.2f}"/>')
    return "".join(out)


def blob(pts, fill=T1, w=4.0, col=LINE, line=True, op=1.0, amp=1.4, smooth=True, extra=""):
    """Filled shape (smoothed, no wobble) plus a sketchy outline."""
    d = _fill_d(pts) if smooth else "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + "Z"
    s = f'<path d="{d}" fill="{fill}" opacity="{op:.2f}" {extra}/>' if fill and fill != "none" else ""
    if line:
        s += stroke(pts, w, col, closed=True, amp=amp)
    return s


def poly(pts, fill=T1, w=4.0, col=LINE, line=True, op=1.0, amp=1.4):
    return blob(pts, fill, w, col, line, op, amp, smooth=False)


def tube(pts, width, fill=T1, w=4.0, col=LINE):
    """A limb: outlined thick round-capped stroke."""
    d = _smooth_d(pts, False) if len(pts) > 2 else "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    return (f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{width + 2 * w:.1f}" stroke-linecap="round" '
            f'stroke-linejoin="round" opacity="0.9"/>'
            f'<path d="{d}" fill="none" stroke="{fill}" stroke-width="{width:.1f}" stroke-linecap="round" '
            f'stroke-linejoin="round"/>')


def dot(x, y, r, fill=LINE, op=1.0):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{fill}" opacity="{op:.2f}"/>'


def text(x, y, s, size=120, fill=ACCENT, font="Arial Rounded MT Bold", anchor="middle", outline=LINE, ow=8.0,
         rot=0.0, weight="bold", op=1.0, spacing=0.0):
    s = s.replace("&", "&amp;")
    tr = f' transform="rotate({rot:.1f} {x:.1f} {y:.1f})"' if rot else ""
    base = (f'x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{size:.0f}" font-weight="{weight}" '
            f'text-anchor="{anchor}" letter-spacing="{spacing:.1f}"{tr} opacity="{op:.2f}"')
    o = (f'<text {base} fill="none" stroke="{outline}" stroke-width="{ow:.1f}" stroke-linejoin="round">{s}</text>'
         if outline else "")
    return o + f'<text {base} fill="{fill}">{s}</text>'


def group(body, dx=0.0, dy=0.0, rot=0.0, s=1.0, sx=None, sy=None, op=1.0):
    sx = s if sx is None else sx
    sy = s if sy is None else sy
    return (f'<g transform="translate({dx:.1f},{dy:.1f}) rotate({rot:.2f}) scale({sx:.4f},{sy:.4f})" '
            f'opacity="{op:.2f}">{body}</g>')


_CLIP = [0]


def clipped(clip_pts, body):
    """Draw `body` clipped to a smooth shape (used for flat shadow tones inside a form)."""
    _CLIP[0] += 1
    cid = f"c{hashlib.md5((repr(clip_pts[:4]) + body[:80]).encode()).hexdigest()[:10]}"
    return (f'<clipPath id="{cid}"><path d="{_fill_d(clip_pts)}"/></clipPath>'
            f'<g clip-path="url(#{cid})">{body}</g>')


def shade(shape_pts, dx, dy, fill=T2, op=0.85):
    """Flat shadow tone: the shape offset by (dx, dy), clipped to the shape (a hard-edged core shadow)."""
    off = [(x + dx, y + dy) for x, y in shape_pts]
    inv = rect(-5000, -5000, 5000, 5000)
    # shadow = shape minus the offset shape: draw a big tone rect clipped to the shape, then cover with the
    # offset shape's complement via even-odd path
    d = "M-5000,-5000 H5000 V5000 H-5000 Z" + _fill_d(off)
    return clipped(shape_pts, f'<path d="{d}" fill="{fill}" fill-rule="evenodd" opacity="{op:.2f}"/>')


def ticks(x0, y0, x1, y1, n, length=14, ang=0.0, col=LINE, w=2.5, seed=0, op=0.6):
    """Scattered short marks (wood grain, water, sand)."""
    rng = _rng("t", x0, y0, x1, y1, n, seed)
    out = []
    for _ in range(n):
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        a = math.radians(ang + rng.normal(0, 8))
        L = length * rng.uniform(0.6, 1.3)
        out.append(stroke([(x, y), (x + L * math.cos(a), y + L * math.sin(a))], w, col, passes=1, amp=0.4, op=op))
    return "".join(out)


def ripple_field(x0, y0, x1, y1, n, size=60, col=LINE, w=3.0, seed=0, op=0.5):
    """Water: short flat arcs."""
    rng = _rng("r", x0, y0, x1, y1, n, seed)
    out = []
    for _ in range(n):
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        L = size * rng.uniform(0.5, 1.4)
        out.append(stroke([(x - L / 2, y), (x, y - L * 0.12), (x + L / 2, y)], w, col, passes=1, amp=0.5, op=op))
    return "".join(out)


def arrow(x0, y0, x1, y1, col=ACCENT, w=10.0, head=40.0, op=1.0):
    a = math.atan2(y1 - y0, x1 - x0)
    hx1, hy1 = x1 - head * math.cos(a - 0.45), y1 - head * math.sin(a - 0.45)
    hx2, hy2 = x1 - head * math.cos(a + 0.45), y1 - head * math.sin(a + 0.45)
    return (stroke([(x0, y0), (x1, y1)], w, col, passes=1, amp=0.8, op=op) +
            stroke([(hx1, hy1), (x1, y1), (hx2, hy2)], w, col, passes=1, amp=0.4, op=op))


# ------------------------------------------------------------------ raster

def svg_doc(body: str, box, ppu: float) -> str:
    x0, y0, x1, y1 = box
    W, H = int(math.ceil((x1 - x0) * ppu)), int(math.ceil((y1 - y0) * ppu))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
            f'viewBox="{x0:.1f} {y0:.1f} {x1 - x0:.1f} {y1 - y0:.1f}">{body}</svg>')


_MEM: dict[str, Sprite] = {}


def raster(name: str, body: str, box, ppu: float = 1.0, crop: bool = True) -> Sprite:
    """SVG fragment in local units -> Sprite with its pivot at local (0, 0). Disk + memory cached."""
    doc = svg_doc(body, box, ppu)
    key = hashlib.sha1((doc + f"|{ppu}|{crop}").encode()).hexdigest()[:20]
    if key in _MEM:
        return _MEM[key]
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{key}.npz"
    rgba = None
    if f.exists():
        try:
            z = np.load(f)
            rgba, off = z["rgba"], tuple(z["off"])
        except Exception:
            rgba = None
    if rgba is None:
        png = subprocess.run(["rsvg-convert", "-f", "png"], input=doc.encode(), capture_output=True, check=True).stdout
        rgba = np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))
        off = (0, 0)
        if crop:
            a = rgba[..., 3]
            ys, xs = np.nonzero(a > 2)
            if len(xs):
                cx0, cx1 = max(0, xs.min() - 2), min(a.shape[1], xs.max() + 3)
                cy0, cy1 = max(0, ys.min() - 2), min(a.shape[0], ys.max() + 3)
                rgba = rgba[cy0:cy1, cx0:cx1]
                off = (int(cx0), int(cy0))
            else:
                rgba = rgba[:4, :4] * 0
        rgba = np.ascontiguousarray(rgba)
        tmp = f.with_name(f"{key}.{os.getpid()}.{id(rgba)}.tmp.npz")
        np.savez(tmp, rgba=rgba, off=np.array(off))
        os.replace(tmp, f)
    x0, y0 = box[0], box[1]
    piv = (-x0 * ppu - off[0], -y0 * ppu - off[1])
    sp = Sprite(name=name, rgba=rgba, pivot=piv, px_per_unit=ppu)
    _MEM[key] = sp
    return sp
