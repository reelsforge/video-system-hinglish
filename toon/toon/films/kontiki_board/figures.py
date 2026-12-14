"""Rough cast and props for the Kon-Tiki boards: simple volumes with clear heads, eyelines, hands and
expression marks. Every function returns an SVG fragment in local design units (y grows down).

figure(kind, x, y, s, ...) puts the feet at (x, y) with s = design units per head height.
"""
from __future__ import annotations

import math

from .rough import (ACCENT, LINE, SKIN, T1, T2, T3, T4, WHITE, blob, dot, ell, group, poly, rect, shade, stroke,
                    ticks, tube)

# eyes, brows, mouth
EXPR = {
    "neutral": ("dot", "flat", "line"), "blink": ("shut", "flat", "line"), "half": ("half", "flat", "line"),
    "shock": ("disc", "high", "shock"), "smug": ("half", "smug", "smug"), "grin": ("dot", "high", "grin"),
    "relief": ("happy", "worry", "smile"), "worried": ("dot", "worry", "wavy"), "grief": ("shut", "worry", "frown"),
    "wonder": ("wide", "high", "o"), "laugh": ("happy", "high", "laugh"), "determined": ("dot", "angry", "grit"),
    "strain": ("squint", "angry", "grit"), "cheerful": ("happy", "flat", "smile"), "startled": ("disc", "high", "o"),
    "deflated": ("droop", "sad", "purse"), "pursed": ("dot", "flat", "purse"), "lecture": ("half", "smug", "talk"),
    "exhausted": ("droop", "sad", "open"), "content": ("happy", "flat", "smile"), "side_up": ("side", "worry", "frown"),
    "wince": ("squint", "worry", "grit"), "gulp": ("wide", "worry", "line"), "spit": ("squint", "angry", "o"),
    "delight": ("happy", "high", "grin"), "shout": ("dot", "angry", "open"), "smugtalk": ("half", "smug", "talk"),
}


# ------------------------------------------------------------------ face marks

def eye(x, y, r, kind, look=(0.0, 0.0), w=3.5):
    lx, ly = look
    if kind in ("dot", "side"):
        k = 0.55 if kind == "dot" else 0.9
        return (dot(x + lx * r * k, y + ly * r * k, r * 0.55, LINE) +
                stroke([(x - r * 1.1, y - r * 0.5), (x, y - r * 1.0), (x + r * 1.1, y - r * 0.5)], w, passes=1))
    if kind == "shut":
        return stroke([(x - r * 1.1, y), (x, y + r * 0.35), (x + r * 1.1, y)], w * 1.2, passes=1)
    if kind == "happy":
        return stroke([(x - r * 1.1, y + r * 0.2), (x, y - r * 0.6), (x + r * 1.1, y + r * 0.2)], w * 1.2, passes=1)
    if kind == "half":
        return (dot(x + lx * r * 0.5, y + r * 0.25, r * 0.5, LINE) +
                stroke([(x - r * 1.2, y - r * 0.05), (x + r * 1.2, y - r * 0.05)], w * 1.3, passes=1))
    if kind == "droop":
        return (dot(x + lx * r * 0.5, y + r * 0.35, r * 0.45, LINE) +
                stroke([(x - r * 1.2, y - r * 0.25), (x + r * 1.2, y + r * 0.15)], w * 1.2, passes=1))
    if kind == "disc":
        R = r * 1.9
        return blob(ell(x, y, R, R * 1.05), WHITE, w) + dot(x + lx * R * 0.4, y + ly * R * 0.4, r * 0.35, LINE)
    if kind == "wide":
        R = r * 1.3
        return blob(ell(x, y, R, R * 1.1), WHITE, w * 0.9) + dot(x + lx * R * 0.45, y + ly * R * 0.45, r * 0.55, LINE)
    if kind == "squint":
        return stroke([(x - r * 1.1, y - r * 0.5), (x + r * 0.9, y), (x - r * 1.1, y + r * 0.5)], w * 1.2, passes=1)
    return ""


def brow(x, y, r, kind, side, w=5.0):
    # side: -1 = screen-left eye, +1 = screen-right eye. inner end is toward the centre (-side direction)
    L = r * 1.5
    inner, outer = (x - side * L, y), (x + side * L, y)
    dy_in, dy_out = {"flat": (0, 0), "high": (-r * 0.8, -r * 0.8), "worry": (-r * 1.0, r * 0.2),
                     "angry": (r * 0.7, -r * 0.4), "sad": (-r * 0.2, r * 0.6), "none": None,
                     "smug": ((-r * 1.0, -r * 1.2) if side > 0 else (0, 0))}.get(kind, (0, 0)) or (0, 0)
    if kind == "none":
        return ""
    return stroke([(inner[0], inner[1] + dy_in), (x, y - r * 0.25 + (dy_in + dy_out) / 2),
                   (outer[0], outer[1] + dy_out)], w, passes=2, amp=0.8)


def mouth(x, y, mw, kind, tooth=False, w=4.0):
    h = mw * 0.5
    if kind == "line":
        return stroke([(x - mw / 2, y), (x + mw / 2, y + 2)], w, passes=1)
    if kind == "smile":
        return stroke([(x - mw / 2, y - h * 0.2), (x, y + h * 0.35), (x + mw / 2, y - h * 0.2)], w, passes=1)
    if kind == "frown":
        return stroke([(x - mw / 2, y + h * 0.3), (x, y - h * 0.15), (x + mw / 2, y + h * 0.3)], w, passes=1)
    if kind == "smug":
        return stroke([(x - mw / 2, y + 2), (x + mw * 0.15, y + 1), (x + mw / 2, y - h * 0.45)], w, passes=1)
    if kind == "wavy":
        return stroke([(x - mw / 2, y), (x - mw / 4, y - h * 0.2), (x, y), (x + mw / 4, y - h * 0.2), (x + mw / 2, y)],
                      w, passes=1, step=8)
    if kind == "purse":
        return blob(ell(x, y, mw * 0.12, mw * 0.1), T3, w * 0.8)
    if kind == "o":
        return blob(ell(x, y, mw * 0.2, mw * 0.26), T4, w)
    if kind == "talk":
        return blob(ell(x, y, mw * 0.28, mw * 0.14), T4, w)
    if kind == "open":
        return blob(ell(x, y + h * 0.1, mw * 0.32, mw * 0.3), T4, w)
    if kind in ("grin", "laugh"):
        hh = h * (1.1 if kind == "laugh" else 0.8)
        pts = [(x - mw / 2, y - hh * 0.15), (x + mw / 2, y - hh * 0.15), (x + mw * 0.3, y + hh * 0.7),
               (x, y + hh * 0.95), (x - mw * 0.3, y + hh * 0.7)]
        s = blob(pts, T4, w)
        s += poly([(x - mw * 0.38, y - hh * 0.13), (x + mw * 0.38, y - hh * 0.13), (x + mw * 0.34, y + hh * 0.12),
                   (x - mw * 0.34, y + hh * 0.12)], WHITE, w * 0.5)
        if tooth:
            s += poly(rect(x + mw * 0.05, y - hh * 0.13, x + mw * 0.2, y + hh * 0.16), ACCENT, w * 0.6)
        return s
    if kind == "shock":
        s = blob(ell(x, y + h * 0.5, mw * 0.3, mw * 0.55), T4, w)
        if tooth:
            s += poly(rect(x + mw * 0.02, y - h * 0.05, x + mw * 0.16, y + h * 0.18), ACCENT, w * 0.6)
        return s
    if kind == "grit":
        return (poly(rect(x - mw / 2, y - h * 0.25, x + mw / 2, y + h * 0.25), WHITE, w) +
                stroke([(x - mw / 2, y), (x + mw / 2, y)], w * 0.6, passes=1))
    return ""


def face(cx, cy, u, expr, look, eye_dx, eye_y, mouth_y, mouth_w, d=0.0, tooth=False, r=0.05, mouth_kind=None):
    """Eyes, brows and mouth. d = turn (-1..1): features shift and the far eye shrinks."""
    ek, bk, mk = EXPR.get(expr, EXPR["neutral"])
    mk = mouth_kind or mk
    s = ""
    for side in (-1, 1):
        far = (side * d) < 0
        k = 0.8 if (far and d) else 1.0
        ex = cx + (side * eye_dx * (0.8 if far and d else 1.0) + d * 0.1) * u
        ey = cy + eye_y * u
        s += eye(ex, ey, r * u * k, ek, look, w=max(2.5, u * 0.012))
        s += brow(ex, ey - r * u * 2.1, r * u * k, bk, side, w=max(3.5, u * 0.02))
    s += mouth(cx + d * 0.08 * u, cy + mouth_y * u, mouth_w * u, mk, tooth, w=max(3.0, u * 0.014))
    return s


# ------------------------------------------------------------------ heads (u = head height, centre cx, cy)

def head_captain(cx, cy, u, expr="neutral", view="front", look=(0, 0), tooth_accent=False, extra=""):
    d = {"front": 0.0, "r": 0.6, "l": -0.6, "back": 0.0}[view]
    w = max(3.5, u * 0.016)
    s = ""
    # wind-swept fringe (behind), swept to screen right
    s += blob([(cx - 0.36 * u, cy - 0.22 * u), (cx - 0.5 * u, cy - 0.12 * u), (cx - 0.45 * u, cy + 0.0 * u),
               (cx - 0.36 * u, cy + 0.02 * u)], T2, w)
    s += blob([(cx + 0.3 * u, cy - 0.3 * u), (cx + 0.75 * u, cy - 0.38 * u), (cx + 0.62 * u, cy - 0.24 * u),
               (cx + 0.8 * u, cy - 0.16 * u), (cx + 0.6 * u, cy - 0.08 * u), (cx + 0.72 * u, cy + 0.0 * u),
               (cx + 0.38 * u, cy + 0.02 * u)], T2, w)
    skull = ell(cx + d * 0.03 * u, cy - 0.06 * u, 0.4 * u, 0.48 * u)
    ear_x = [-1, 1] if view in ("front", "back") else ([-1] if d > 0 else [1])
    for e in ear_x:
        s += blob(ell(cx + e * 0.4 * u - d * 0.1 * u, cy + 0.02 * u, 0.065 * u, 0.1 * u), SKIN, w)
    s += blob(skull, SKIN, w * 1.2)
    s += shade(skull, -0.1 * u if d >= 0 else 0.1 * u, -0.06 * u, T1, 1.0)
    if view == "back":
        s += blob([(cx - 0.33 * u, cy + 0.2 * u), (cx, cy + 0.45 * u), (cx + 0.33 * u, cy + 0.2 * u),
                   (cx + 0.3 * u, cy + 0.38 * u), (cx, cy + 0.55 * u), (cx - 0.3 * u, cy + 0.38 * u)], WHITE, w)
        return s + extra
    for k in range(3):  # forehead furrows, broken
        yy = cy - (0.36 - 0.06 * k) * u
        s += stroke([(cx + (d * 0.1 - 0.17) * u, yy), (cx + (d * 0.1 - 0.02) * u, yy - 0.01 * u)], w * 0.6, passes=1, op=0.6)
        s += stroke([(cx + (d * 0.1 + 0.03) * u, yy - 0.01 * u), (cx + (d * 0.1 + 0.16) * u, yy)], w * 0.6, passes=1, op=0.6)
    ek, bk, mk = EXPR.get(expr, EXPR["neutral"])
    # beard (spade) and moustache
    bx = cx + d * 0.1 * u
    beard = [(bx - 0.34 * u, cy + 0.1 * u), (bx - 0.37 * u, cy + 0.36 * u), (bx - 0.18 * u, cy + 0.62 * u),
             (bx, cy + 0.8 * u), (bx + 0.18 * u, cy + 0.62 * u), (bx + 0.37 * u, cy + 0.36 * u), (bx + 0.34 * u, cy + 0.1 * u),
             (bx + 0.15 * u, cy + 0.3 * u), (bx - 0.15 * u, cy + 0.3 * u)]
    jaw = 0.12 * u if mk in ("shock", "laugh", "open") else 0.0
    beard = [(x, y + (jaw if y > cy + 0.3 * u else 0)) for x, y in beard]
    s += blob(beard, WHITE, w)
    s += ticks(bx - 0.28 * u, cy + 0.38 * u + jaw, bx + 0.28 * u, cy + 0.66 * u + jaw, 9, 0.06 * u, 90, w=w * 0.5, seed=3)
    # drooping nose
    s += blob(ell(cx + d * 0.15 * u, cy + 0.14 * u, 0.085 * u, 0.115 * u, rot=-d * 15), SKIN, w)
    s += dot(cx + d * 0.15 * u - 0.035 * u, cy + 0.22 * u, 0.017 * u) + dot(cx + d * 0.15 * u + 0.035 * u, cy + 0.22 * u, 0.017 * u)
    must = [(bx - 0.04 * u, cy + 0.25 * u), (bx - 0.26 * u, cy + 0.27 * u), (bx - 0.33 * u, cy + 0.42 * u),
            (bx - 0.2 * u, cy + 0.36 * u), (bx, cy + 0.33 * u), (bx + 0.2 * u, cy + 0.36 * u), (bx + 0.33 * u, cy + 0.42 * u),
            (bx + 0.26 * u, cy + 0.27 * u), (bx + 0.04 * u, cy + 0.25 * u)]
    s += blob(must, WHITE, w)
    s += blob(ell(bx, cy + 0.485 * u + jaw * 0.5, 0.15 * u, 0.06 * u), T2, 0, line=False, op=0.9)  # lip pocket: reads at phone size
    s += face(cx, cy, u, expr, look, 0.15, -0.04, 0.48 + jaw / u * 0.5, 0.27, d=d, tooth=True, r=0.048)
    # gold hoop
    ex = cx + (0.42 if d <= 0 else -0.38) * u
    s += f'<circle cx="{ex:.1f}" cy="{cy + 0.12 * u:.1f}" r="{0.035 * u:.1f}" fill="none" stroke="{T3}" stroke-width="{w:.1f}"/>'
    return s + extra


def _capsule(cx, cy, w, h):
    r = w / 2
    pts = ell(cx, cy - h / 2 + r, r, r, a0=180, a1=360, n=14)
    pts += [(cx + r, cy + h / 2 - r * 0.6), (cx + r * 0.6, cy + h / 2), (cx - r * 0.6, cy + h / 2), (cx - r, cy + h / 2 - r * 0.6)]
    return pts


def _plank(cx, cy, u, d=0.0):
    """The expert's plank head (approved sketch A): W/H 0.42, flat sides, prow chin."""
    w = 0.21 * u
    top = cy - 0.5 * u
    pts = ell(cx, top + w, w, w * 0.9, a0=180, a1=360, n=12)
    pts += [(cx + w, cy + 0.2 * u), (cx + w * 0.8, cy + 0.38 * u), (cx + w * 0.25 + d * 0.06 * u, cy + 0.5 * u),
            (cx - w * 0.2 + d * 0.06 * u, cy + 0.5 * u), (cx - w * 0.85, cy + 0.36 * u), (cx - w, cy + 0.2 * u)]
    return pts


def head_expert(cx, cy, u, expr="pursed", view="front", look=(0, 0), nez="on", pipe="up"):
    """Plank head: crown 0, eye 0.27, nose base 0.45, mouth 0.55 (fractions of head height)."""
    d = {"front": 0.0, "r": 0.5, "l": -0.5, "back": 0.0}[view]
    w = max(3.5, u * 0.016)
    hd = _plank(cx, cy, u, d)
    s = ""
    for e in (-1, 1):  # ears, top 0.30, h 0.15
        s += blob(ell(cx + e * 0.22 * u, cy - 0.12 * u, 0.04 * u, 0.075 * u), SKIN, w)
    s += blob(hd, SKIN, w * 1.2) + shade(hd, -0.07 * u, 0, T1, 1.0)
    # slick dark hair cap with a straight side part
    s += blob([(cx - 0.215 * u, cy - 0.22 * u), (cx - 0.22 * u, cy - 0.4 * u), (cx - 0.1 * u, cy - 0.5 * u),
               (cx + 0.12 * u, cy - 0.5 * u), (cx + 0.22 * u, cy - 0.4 * u), (cx + 0.215 * u, cy - 0.27 * u),
               (cx + 0.06 * u, cy - 0.38 * u), (cx - 0.12 * u, cy - 0.36 * u)], T4, w)
    s += stroke([(cx - 0.04 * u, cy - 0.5 * u), (cx - 0.05 * u, cy - 0.38 * u)], w * 0.9, col=SKIN, passes=1)
    if view == "back":
        return s
    s += face(cx, cy, u, expr, look, 0.085, -0.23, 0.05, 0.13, d=d, r=0.03)
    nx = cx + d * 0.08 * u
    s += stroke([(nx - 0.01 * u, cy - 0.2 * u), (nx + 0.03 * u, cy - 0.06 * u), (nx - 0.03 * u, cy - 0.04 * u)], w, passes=1)
    s += stroke([(cx - 0.05 * u + d * 0.05 * u, cy + 0.42 * u), (cx + 0.05 * u + d * 0.05 * u, cy + 0.43 * u)], w * 0.7, passes=1)  # prow dimple
    ly = cy - 0.23 * u
    if nez == "on":
        for sd in (-1, 1):
            s += f'<circle cx="{cx + sd * 0.085 * u + d * 0.1 * u:.1f}" cy="{ly:.1f}" r="{0.055 * u:.1f}" fill="{WHITE}" fill-opacity="0.25" stroke="{LINE}" stroke-width="{w:.1f}"/>'
        s += stroke([(cx + 0.14 * u, ly), (cx + 0.24 * u, cy - 0.05 * u), (cx + 0.2 * u, cy + 0.45 * u)], w * 0.5, passes=1)
    elif nez == "slip":
        ly = cy - 0.1 * u
        for sd in (-1, 1):
            s += f'<ellipse cx="{nx + sd * 0.08 * u:.1f}" cy="{ly + sd * 0.025 * u:.1f}" rx="{0.05 * u:.1f}" ry="{0.042 * u:.1f}" fill="none" stroke="{LINE}" stroke-width="{w:.1f}"/>'
    elif nez == "off":
        ly = cy + 0.62 * u
        s += stroke([(cx + 0.2 * u, cy - 0.2 * u), (cx + 0.24 * u, cy + 0.3 * u), (cx + 0.1 * u, ly)], w * 0.5, passes=1)
        for sd in (-1, 1):
            s += f'<circle cx="{cx + 0.1 * u + sd * 0.06 * u:.1f}" cy="{ly + 0.04 * u:.1f}" r="{0.045 * u:.1f}" fill="none" stroke="{LINE}" stroke-width="{w:.1f}"/>'
    if pipe:
        mx, my = cx + d * 0.08 * u + 0.04 * u, cy + 0.06 * u
        if pipe == "up":
            s += stroke([(mx, my), (mx + 0.2 * u, my + 0.06 * u)], w * 1.6, passes=1)
            s += poly([(mx + 0.17 * u, my - 0.08 * u), (mx + 0.27 * u, my - 0.08 * u), (mx + 0.26 * u, my + 0.09 * u),
                       (mx + 0.18 * u, my + 0.09 * u)], T4, w)
            s += stroke([(mx + 0.22 * u, my - 0.12 * u), (mx + 0.2 * u, my - 0.22 * u), (mx + 0.24 * u, my - 0.32 * u)],
                        w * 0.7, col=T3, passes=1)
        elif pipe == "jump":
            s += stroke([(mx, my), (mx + 0.18 * u, my - 0.12 * u)], w * 1.6, passes=1)
            s += poly([(mx + 0.15 * u, my - 0.27 * u), (mx + 0.25 * u, my - 0.29 * u), (mx + 0.25 * u, my - 0.12 * u),
                       (mx + 0.16 * u, my - 0.1 * u)], T4, w)
        else:
            s += stroke([(mx, my), (mx + 0.1 * u, my + 0.2 * u)], w * 1.6, passes=1)
            s += poly([(mx + 0.06 * u, my + 0.2 * u), (mx + 0.16 * u, my + 0.18 * u), (mx + 0.18 * u, my + 0.34 * u),
                       (mx + 0.08 * u, my + 0.36 * u)], T4, w)
    return s


def head_big(cx, cy, u, expr="cheerful", view="front", look=(0, 0)):
    """Pin head with a flat-top (approved sketch): small, tall-ish, on a huge egg body."""
    d = {"front": 0.0, "r": 0.5, "l": -0.5, "back": 0.0}[view]
    w = max(3.5, u * 0.018)
    hd = [(cx - 0.3 * u, cy - 0.38 * u), (cx + 0.3 * u, cy - 0.38 * u), (cx + 0.36 * u, cy + 0.1 * u), (cx + 0.3 * u, cy + 0.38 * u),
          (cx, cy + 0.5 * u), (cx - 0.3 * u, cy + 0.38 * u), (cx - 0.36 * u, cy + 0.1 * u)]
    s = ""
    for e in (-1, 1):
        s += blob(ell(cx + e * 0.37 * u, cy + 0.02 * u, 0.07 * u, 0.1 * u), SKIN, w)
    s += blob(hd, SKIN, w * 1.2) + shade(hd, -0.1 * u, 0, T1, 1.0)
    s += poly([(cx - 0.31 * u, cy - 0.36 * u), (cx - 0.29 * u, cy - 0.52 * u), (cx + 0.29 * u, cy - 0.52 * u),
               (cx + 0.31 * u, cy - 0.36 * u)], T4, w)  # flat-top
    if view == "back":
        return s
    s += face(cx, cy, u, expr, look, 0.13, -0.08, 0.27, 0.26, d=d, r=0.055)
    s += blob(ell(cx + d * 0.12 * u, cy + 0.08 * u, 0.08 * u, 0.065 * u), SKIN, w)
    s += ticks(cx - 0.25 * u, cy + 0.33 * u, cx + 0.25 * u, cy + 0.45 * u, 8, 0.03 * u, 90, w=w * 0.5, seed=5)
    return s


def head_wiry(cx, cy, u, expr="neutral", view="front", look=(0, 0)):
    """Inverted-egg skull under a rolled watch cap, jug ears straight out, pointed chin (approved sketch A)."""
    d = {"front": 0.0, "r": 0.5, "l": -0.5, "back": 0.0}[view]
    w = max(3.5, u * 0.018)
    s = ""
    for e in (-1, 1):
        s += blob(ell(cx + e * 0.36 * u, cy - 0.03 * u, 0.13 * u, 0.15 * u, rot=e * 10), SKIN, w)
        s += stroke(ell(cx + e * 0.37 * u, cy - 0.03 * u, 0.06 * u, 0.08 * u, a0=200 if e > 0 else -20,
                        a1=340 if e > 0 else 120, n=8), w * 0.6, passes=1)
    hd = [(cx - 0.27 * u, cy - 0.3 * u), (cx + 0.27 * u, cy - 0.3 * u), (cx + 0.26 * u, cy + 0.05 * u),
          (cx + 0.12 * u, cy + 0.36 * u), (cx + d * 0.04 * u, cy + 0.5 * u), (cx - 0.12 * u, cy + 0.36 * u), (cx - 0.26 * u, cy + 0.05 * u)]
    s += blob(hd, SKIN, w * 1.2) + shade(hd, -0.07 * u, 0, T1, 1.0)
    cap = ell(cx, cy - 0.3 * u, 0.29 * u, 0.24 * u, a0=180, a1=360, n=16)
    s += blob(cap + [(cx + 0.29 * u, cy - 0.28 * u), (cx - 0.29 * u, cy - 0.28 * u)], T3, w)
    s += ticks(cx - 0.22 * u, cy - 0.5 * u, cx + 0.22 * u, cy - 0.36 * u, 10, 0.03 * u, -40, col=T4, seed=8)
    s += poly(rect(cx - 0.3 * u, cy - 0.33 * u, cx + 0.3 * u, cy - 0.2 * u), T2, w)
    s += "".join(stroke([(cx + k * 0.05 * u, cy - 0.32 * u), (cx + k * 0.05 * u, cy - 0.22 * u)], w * 0.5, passes=1)
                 for k in range(-5, 6))
    if view == "back":
        return s
    s += face(cx, cy, u, expr, look, 0.11, -0.08, 0.23, 0.16, d=d, r=0.05)
    s += blob(ell(cx + d * 0.1 * u, cy + 0.08 * u, 0.05 * u, 0.07 * u), SKIN, w)
    return s


def head_extra(cx, cy, u, expr="neutral", view="front", look=(0, 0), hat="bowler"):
    d = {"front": 0.0, "r": 0.5, "l": -0.5, "back": 0.0}[view]
    w = max(3.5, u * 0.018)
    hd = ell(cx, cy, 0.38 * u, 0.46 * u)
    s = blob(hd, SKIN, w * 1.2) + shade(hd, -0.09 * u, 0, T1, 1.0)
    if hat == "bowler":
        s += blob(ell(cx, cy - 0.32 * u, 0.3 * u, 0.22 * u, a0=180, a1=360, n=14) + [(cx + 0.3 * u, cy - 0.3 * u)], T4, w)
        s += poly(rect(cx - 0.46 * u, cy - 0.32 * u, cx + 0.46 * u, cy - 0.26 * u), T4, w)
    elif hat == "straw":
        s += blob(ell(cx, cy - 0.3 * u, 0.62 * u, 0.1 * u), T1, w)
        s += poly(rect(cx - 0.28 * u, cy - 0.52 * u, cx + 0.28 * u, cy - 0.3 * u), T1, w)
    elif hat == "bandana":
        s += blob(ell(cx, cy - 0.25 * u, 0.4 * u, 0.25 * u, a0=180, a1=360, n=14), T2, w)
        s += blob([(cx + 0.36 * u, cy - 0.28 * u), (cx + 0.6 * u, cy - 0.2 * u), (cx + 0.38 * u, cy - 0.15 * u)], T2, w)
    elif hat == "bald":
        pass
    if view == "back":
        return s
    s += face(cx, cy, u, expr, look, 0.13, -0.02, 0.26, 0.2, d=d, r=0.05)
    s += blob(ell(cx + d * 0.12 * u, cy + 0.1 * u, 0.06 * u, 0.07 * u), SKIN, w)
    return s


HEADS = {"captain": head_captain, "expert": head_expert, "big": head_big, "wiry": head_wiry, "extra": head_extra}

# kind: head scale, neck, torso h, shoulder w, waist w, leg length, limb width, shirt fill
BUILD = {
    "captain": (1.0, 0.05, 1.45, 1.3, 1.1, 1.5, 0.3, T2),
    "expert": (0.9, 0.3, 1.75, 0.75, 0.55, 2.05, 0.19, T3),
    "big": (0.62, 0.0, 2.75, 2.2, 2.4, 1.15, 0.5, WHITE),
    "wiry": (0.78, 0.5, 1.15, 1.25, 0.45, 1.5, 0.15, T1),
    "extra": (1.0, 0.08, 1.5, 1.1, 1.0, 1.5, 0.27, T2),
}

ARMS = {"down": (0.15, 1.35), "hip": (0.5, 0.85), "up": (0.35, -1.35), "wave": (0.8, -1.1), "out": (1.35, 0.1),
        "fwd": (0.85, 0.55), "point": (1.55, -0.45), "reach": (1.4, -0.15), "chest": (-0.35, 0.7),
        "haul": (0.75, -0.7), "knee": (0.35, 1.55), "over": (0.2, -1.5), "flail": (1.1, -0.9), "pat": (1.0, 1.25)}

LEGS = {"stand": (1.0, (0.22, 0.75), (0.26, 1.0)), "wide": (0.97, (0.42, 0.7), (0.6, 0.97)),
        "kneel": (0.62, (0.45, 0.62), (0.05, 0.62)), "crouch": (0.78, (0.55, 0.45), (0.35, 0.78)),
        "sit": (0.28, (0.7, -0.05), (0.95, 0.28)), "run": (0.95, (0.5, 0.55), (0.3, 0.95)),
        "lift": (0.97, (0.35, 0.45), (0.3, 0.7))}


def _ik(sx, sy, hx, hy, L, bend):
    dx, dy = hx - sx, hy - sy
    d = math.hypot(dx, dy) or 1.0
    if d > 2 * L * 0.999:
        hx, hy = sx + dx / d * 2 * L * 0.999, sy + dy / d * 2 * L * 0.999
        d = 2 * L * 0.999
    h = math.sqrt(max(0.0, L * L - (d / 2) ** 2))
    mx, my = (sx + hx) / 2, (sy + hy) / 2
    nx, ny = -dy / d, dx / d
    return (mx + nx * h * bend, my + ny * h * bend), (hx, hy)


def hand(x, y, r, kind="fist", ang=0.0, w=3.5):
    s = blob(ell(x, y, r, r * 0.9), SKIN, w)
    if kind == "point":
        a = math.radians(ang)
        s += tube([(x, y), (x + r * 1.7 * math.cos(a), y + r * 1.7 * math.sin(a))], r * 0.45, SKIN, w * 0.8)
    else:
        for k in (-1, 0, 1):
            s += stroke([(x + k * r * 0.4, y - r * 0.2), (x + k * r * 0.4, y + r * 0.5)], w * 0.6, passes=1, op=0.7)
    return s


def figure(kind, x, y, s, expr="neutral", view="front", look=(0, 0), arms=("down", "down"), legs="stand",
           rot=0.0, head_rot=0.0, hands=("fist", "fist"), shirt=None, accent_head=False, info=None, **hk):
    """A rough figure with feet at (x, y), s units per head height. `arms` = (screen-left, screen-right) presets
    or (dx, dy) hand offsets from the shoulder in head units (screen-right arm convention: +x is outward)."""
    hs, neck, th, sw, ww, LL, lw, fill = BUILD[kind]
    fill = shirt or fill
    w = max(3.5, s * 0.018)
    hip_frac, knee, foot = LEGS[legs] if isinstance(legs, str) else legs
    hip_y = y - LL * s * hip_frac
    sh_y = hip_y - th * s
    out = ""
    # legs
    for side in (-1, 1):
        kx, ky = x + side * knee[0] * s * 0.55, hip_y + knee[1] * LL * s
        fx, fy = x + side * foot[0] * s * 0.55, hip_y + foot[1] * LL * s
        if legs == "sit" or legs == "kneel":
            kx, fx = x + knee[0] * s * 0.6 + side * 0.12 * s, x + foot[0] * s * 0.6 + side * 0.12 * s
        out += tube([(x + side * ww * s * 0.25, hip_y), (kx, ky), (fx, fy)], lw * s * 1.1, T3 if kind != "big" else T2, w)
        out += blob(ell(fx + side * 0.08 * s, fy, 0.17 * s, 0.08 * s), T4, w)
    # torso
    if kind == "big":
        cy = (sh_y + hip_y) / 2
        torso = [(px, py + (0.12 * th * s if py > cy else 0.0) * ((py - cy) / (th * s / 2)) ** 2) for px, py in
                 ell(x, cy - 0.05 * th * s, ww * s / 2, th * s / 2 * 0.98, n=40)]
        body = blob(torso, fill, w * 1.2)
        stripes = "".join(stroke([(x - ww * s, cy + k * 0.22 * s), (x + ww * s, cy + k * 0.22 * s)], 0.07 * s, T3, passes=1, op=1)
                          for k in range(-4, 5))
        from .rough import clipped
        body += clipped(torso, stripes) + shade(torso, -0.25 * s, -0.1 * s, T2, 0.6)
    else:
        fd = {"r": 1.0, "l": -1.0}.get(view, 0.0)
        mid = sh_y + 0.45 * th * s
        if kind == "expert":  # bow-back: pigeon chest pushed forward, belly tucked (reverse C)
            torso = [(x - sw * s / 2, sh_y + 0.05 * s), (x + sw * s / 2, sh_y + 0.05 * s),
                     (x + sw * s / 2 + (0.2 if fd >= 0 else 0.05) * s, mid), (x + ww * s / 2 + 0.08 * fd * s, hip_y),
                     (x - ww * s / 2 + 0.08 * fd * s, hip_y), (x - sw * s / 2 - (0.2 if fd <= 0 else 0.05) * s, mid)]
        elif kind == "wiry":  # coat-hanger: a straight wide shoulder line over a thin trunk
            torso = [(x - sw * s / 2, sh_y), (x + sw * s / 2, sh_y), (x + sw * s / 2 - 0.08 * s, sh_y + 0.12 * s),
                     (x + 0.3 * s, sh_y + 0.3 * s), (x + ww * s / 2, hip_y), (x - ww * s / 2, hip_y),
                     (x - 0.3 * s, sh_y + 0.3 * s), (x - sw * s / 2 + 0.08 * s, sh_y + 0.12 * s)]
        else:
            torso = [(x - sw * s / 2, sh_y + 0.05 * s), (x + sw * s / 2, sh_y + 0.05 * s), (x + ww * s / 2, hip_y), (x - ww * s / 2, hip_y)]
        body = blob(torso, fill, w * 1.2, smooth=kind != "wiry") + shade(torso, -0.18 * s, 0, T3 if fill != T3 else T4, 0.45)
        if kind == "expert" and view != "back":
            body += poly([(x - 0.18 * s, sh_y + 0.05 * s), (x + 0.18 * s, sh_y + 0.05 * s), (x + 0.2 * s, hip_y - 0.2 * s),
                          (x - 0.2 * s, hip_y - 0.2 * s)], T1, w)  # waistcoat
            body += poly([(x - 0.18 * s, sh_y - 0.05 * s), (x, sh_y + 0.2 * s), (x - 0.02 * s, sh_y + 0.02 * s)], WHITE, w * 0.8)
            body += poly([(x + 0.18 * s, sh_y - 0.05 * s), (x, sh_y + 0.2 * s), (x + 0.02 * s, sh_y + 0.02 * s)], WHITE, w * 0.8)
            body += "".join(dot(x, sh_y + (0.4 + 0.3 * k) * s, 0.03 * s) for k in range(4))
        if kind == "captain" and view != "back":
            body += blob(ell(x, sh_y + 0.08 * s, sw * s * 0.32, 0.12 * s), T1, w)  # rolled collar
        if kind == "expert":
            body += poly(rect(x - 0.13 * s, sh_y - 0.3 * s, x + 0.13 * s, sh_y + 0.04 * s), WHITE, w)  # stiff collar
    out += body
    # neck + head
    hu = hs * s
    nk_top = sh_y - neck * s
    if neck > 0.05 and kind != "expert":
        out += tube([(x, sh_y + 0.05 * s), (x, nk_top)], (0.12 if kind == "wiry" else 0.16) * s, SKIN, w)
        if kind == "wiry":
            out += dot(x + 0.02 * s, sh_y - neck * s * 0.45, 0.05 * s, T2)  # Adam's apple
    hcx, hcy = x, nk_top - 0.42 * hu
    hfn = HEADS[kind]
    kw = dict(hk)
    if kind == "captain":
        kw["tooth_accent"] = accent_head
    head = hfn(hcx, hcy, hu, expr=expr, view=view, look=look, **kw)
    if head_rot:
        head = f'<g transform="rotate({head_rot:.1f} {hcx:.1f} {hcy + 0.4 * hu:.1f})">{head}</g>'
    # arms (drawn over the torso; hands last)
    L = 0.78 * s * (1.15 if kind == "expert" else 1.0)
    arm_s = ""
    hand_s = ""
    pos = {}
    for k, side in enumerate((-1, 1)):
        a = arms[k]
        off = ARMS[a] if isinstance(a, str) else a
        absolute = isinstance(a, tuple) and len(a) == 3
        sx_, sy_ = x + side * (sw * s / 2 - lw * s * 0.4), sh_y + lw * s * 0.6
        if kind == "big":
            sx_ = x + side * ww * s * 0.44
            sy_ = sh_y + 0.55 * s
        hx, hy = (a[1], a[2]) if absolute else (sx_ + side * off[0] * s, sy_ + off[1] * s)
        if absolute:
            off = (0, (hy - sy_) / s)
        el, hpos = _ik(sx_, sy_, hx, hy, L, bend=side * (1 if off[1] < 0.2 else -1))
        arm_s += tube([(sx_, sy_), el, hpos], lw * s, fill if kind != "big" else SKIN, w)
        hk_ = hands[k]
        ang = math.degrees(math.atan2(hpos[1] - el[1], hpos[0] - el[0]))
        hand_s += hand(hpos[0], hpos[1], 0.13 * s * (1.4 if kind == "big" else 1.0), hk_, ang, w)
        pos["hand_l" if side < 0 else "hand_r"] = hpos
    out += arm_s + head + hand_s
    pos["head"] = (hcx, hcy)
    pos["hip"] = (x, hip_y)
    if info is not None:
        info.update(pos)
    if rot:
        out = f'<g transform="rotate({rot:.1f} {x:.1f} {hip_y:.1f})">{out}</g>'
    return out


# ------------------------------------------------------------------ creatures

def parrot(x, y, s, fill=ACCENT, wings="folded", look=(0.0, 0.3), facing=1):
    """Hunched parrot (approved sketch): bowed body, low head, spiky crest, hooded eye, big hooked beak. Feet at (x, y)."""
    w = max(3.5, s * 0.03)
    f = facing
    body = ell(x - f * 0.04 * s, y - 0.4 * s, 0.28 * s, 0.38 * s, rot=f * 28)
    out = blob([(x - f * 0.12 * s, y - 0.18 * s), (x - f * 0.38 * s, y + 0.3 * s), (x - f * 0.2 * s, y + 0.34 * s)], fill, w)
    if wings == "up":
        for sd in (-1, 1):
            out += blob([(x, y - 0.55 * s), (x + sd * 0.7 * s, y - 1.1 * s), (x + sd * 0.55 * s, y - 0.8 * s),
                         (x + sd * 0.8 * s, y - 0.8 * s), (x + sd * 0.2 * s, y - 0.4 * s)], fill, w)
    out += blob(body, fill, w * 1.2)
    hx, hy = x + f * 0.2 * s, y - 0.68 * s
    for k in range(4):  # crest spikes
        out += blob([(hx - f * (0.12 - 0.06 * k) * s, hy - 0.16 * s), (hx - f * (0.1 - 0.06 * k) * s, hy - 0.32 * s),
                     (hx - f * (0.06 - 0.06 * k) * s, hy - 0.16 * s)], fill, w * 0.8)
    out += blob(ell(hx, hy, 0.22 * s, 0.19 * s), fill, w)
    out += blob([(hx + f * 0.12 * s, hy - 0.08 * s), (hx + f * 0.4 * s, hy - 0.02 * s), (hx + f * 0.34 * s, hy + 0.26 * s),
                 (hx + f * 0.26 * s, hy + 0.12 * s), (hx + f * 0.12 * s, hy + 0.1 * s)], T1, w)  # big hooked beak
    ex, ey = hx + f * 0.02 * s, hy - 0.02 * s
    out += blob(ell(ex, ey, 0.065 * s, 0.065 * s), WHITE, w * 0.7) + dot(ex + look[0] * 0.03 * s, ey + 0.01 * s + look[1] * 0.02 * s, 0.028 * s)
    out += blob([(ex - 0.08 * s, ey - 0.08 * s), (ex + 0.08 * s, ey - 0.08 * s), (ex + 0.08 * s, ey), (ex - 0.08 * s, ey + 0.005 * s)], fill, w)  # hooded lid
    if wings == "folded":
        out += blob(ell(x - f * 0.08 * s, y - 0.38 * s, 0.15 * s, 0.28 * s, rot=f * 30), fill, w)
    for sd in (-1, 1):
        out += stroke([(x + sd * 0.07 * s, y - 0.05 * s), (x + sd * 0.1 * s, y + 0.05 * s)], w * 1.3, passes=1)
    return out


def feather(x, y, s, rot=0.0, fill=ACCENT):
    pts = [(0, -s / 2), (s * 0.16, -s * 0.2), (s * 0.12, s * 0.3), (0, s / 2), (-s * 0.12, s * 0.3), (-s * 0.16, -s * 0.2)]
    return group(blob(pts, fill, 3.5) + stroke([(0, -s / 2), (0, s / 2)], 2.5, passes=1), x, y, rot)


def gull(x, y, s, flap=0.0):
    a = s * (0.25 + 0.2 * flap)
    return stroke([(x - s, y - a * 0.4), (x - s * 0.45, y - a), (x, y), (x + s * 0.45, y - a), (x + s, y - a * 0.4)], max(3, s * 0.12), passes=1, amp=0.4)


def fin(x, y, s, facing=1, fill=T3):
    f = facing
    return blob([(x - f * 0.5 * s, y), (x - f * 0.1 * s, y - s), (x + f * 0.05 * s, y - 0.95 * s), (x + f * 0.45 * s, y)], fill, 4)


def shark(x, y, s, rot=0.0, face="shock", fill=T2):
    """Side-on shark, centred at (x, y), length s, nose to screen right before rotation."""
    w = max(4, s * 0.012)
    b = [(-0.5 * s, 0), (-0.3 * s, -0.12 * s), (0.2 * s, -0.14 * s), (0.5 * s, -0.02 * s), (0.45 * s, 0.06 * s),
         (0.1 * s, 0.12 * s), (-0.3 * s, 0.08 * s)]
    o = blob([(-0.45 * s, 0), (-0.62 * s, -0.2 * s), (-0.55 * s, 0), (-0.62 * s, 0.18 * s)], fill, w)
    o += blob(b, fill, w * 1.2)
    o += blob([(0.0, -0.13 * s), (0.08 * s, -0.3 * s), (0.15 * s, -0.13 * s)], fill, w)
    o += blob([(0.0, 0.1 * s), (0.1 * s, 0.22 * s), (0.14 * s, 0.1 * s)], fill, w)
    o += poly([(0.12 * s, 0.03 * s), (0.45 * s, 0.03 * s), (0.42 * s, 0.07 * s), (0.12 * s, 0.1 * s)], WHITE, w * 0.6)
    for k in range(3):
        o += stroke([(0.18 * s + k * 0.035 * s, -0.06 * s), (0.17 * s + k * 0.035 * s, 0.02 * s)], w * 0.7, passes=1)
    if face == "shock":
        o += blob(ell(0.34 * s, -0.06 * s, 0.045 * s, 0.05 * s), WHITE, w) + dot(0.35 * s, -0.06 * s, 0.012 * s)
        o += blob(ell(0.44 * s, 0.05 * s, 0.03 * s, 0.045 * s), T4, w * 0.7)
    else:
        o += dot(0.34 * s, -0.05 * s, 0.015 * s)
    return group(o, x, y, rot)


def whale_back(cx, cy, w_, h_, spots=True, fill=T3, out_col=ACCENT):
    w = 6.0
    pts = ell(cx, cy, w_ / 2, h_ / 2)
    o = blob(pts, fill, w, col=out_col)
    if spots:
        from .rough import _rng
        rng = _rng("ws", cx, cy, w_, h_)
        sp = ""
        for _ in range(int(w_ * h_ / 5000)):
            px, py = rng.uniform(cx - w_ / 2, cx + w_ / 2), rng.uniform(cy - h_ / 2, cy + h_ / 2)
            sp += dot(px, py, rng.uniform(6, 14), WHITE, 0.9)
        from .rough import clipped
        o += clipped(pts, sp)
    return o


def flying_fish(x, y, s, rot=0.0):
    o = blob([(-0.5 * s, 0), (0, -0.15 * s), (0.5 * s, 0), (0, 0.13 * s)], T2, 3.5)
    o += blob([(-0.1 * s, -0.05 * s), (-0.3 * s, -0.55 * s), (0.15 * s, -0.08 * s)], T1, 3)
    o += blob([(-0.45 * s, 0), (-0.7 * s, -0.18 * s), (-0.62 * s, 0), (-0.7 * s, 0.16 * s)], T2, 3)
    o += dot(0.35 * s, -0.03 * s, 0.04 * s)
    return group(o, x, y, rot)


# ------------------------------------------------------------------ props and craft

def raft_side(x, y, L, mast=True, sail=True, cabin=True, broken=False, logs_fill=T2, sail_fill=T1):
    """Side view; (x, y) = centre of the waterline, L = length."""
    w = max(4, L * 0.005)
    h = L * 0.09
    o = ""
    # logs: a long bundle seen from the side with log-end circles at the bow
    o += blob([(x - L / 2, y - h), (x + L / 2 - h * 0.6, y - h), (x + L / 2, y - h * 0.4), (x + L / 2 - h * 0.6, y + h * 0.2),
               (x - L / 2 + h * 0.3, y + h * 0.2)], logs_fill, w * 1.2)
    o += stroke([(x - L / 2 + 10, y - h * 0.45), (x + L / 2 - h * 0.5, y - h * 0.45)], w * 0.6, passes=1, op=0.6)
    for k in range(7):
        rx = x - L / 2 + L * (0.1 + 0.13 * k)
        o += stroke([(rx, y - h * 1.02), (rx + 6, y + h * 0.15)], w * 0.9, col=T4, passes=1)
    o += poly(rect(x - L * 0.45, y - h * 1.25, x + L * 0.42, y - h), T1, w)  # deck
    if cabin and not broken:
        o += poly([(x - L * 0.12, y - h * 1.25), (x - L * 0.12, y - h * 3.2), (x + L * 0.1, y - h * 3.2), (x + L * 0.1, y - h * 1.25)], T1, w)
        o += poly([(x - L * 0.16, y - h * 3.1), (x - L * 0.01, y - h * 4.0), (x + L * 0.14, y - h * 3.1)], T2, w)
        o += ticks(x - L * 0.11, y - h * 3.0, x + L * 0.09, y - h * 1.4, 10, h * 0.5, 90, w=w * 0.5, seed=7)
    elif cabin:
        o += poly([(x - L * 0.16, y - h * 1.25), (x - L * 0.05, y - h * 2.0), (x + L * 0.14, y - h * 1.6), (x + L * 0.12, y - h * 1.25)], T2, w)
    if mast:
        mx = x + L * 0.2
        if broken:
            o += poly([(mx - 8, y - h * 1.2), (mx + 8, y - h * 1.2), (mx + 14, y - h * 4.0), (mx - 4, y - h * 4.2)], T3, w)
            o += poly([(mx - 4, y - h * 4.2), (mx + 300 * L / 1000, y - h * 3.2), (mx + 300 * L / 1000 + 10, y - h * 2.8), (mx, y - h * 3.8)], T3, w)
        else:
            o += poly([(mx - 8, y - h * 1.2), (mx + 8, y - h * 1.2), (mx + 4, y - h * 9.5), (mx - 4, y - h * 9.5)], T3, w)
            if sail:
                o += blob([(mx - L * 0.2, y - h * 8.8), (mx + L * 0.2, y - h * 8.8), (mx + L * 0.22, y - h * 3.6), (mx - L * 0.22, y - h * 3.6)], sail_fill, w)
                o += blob(ell(mx, y - h * 6.2, L * 0.08, L * 0.09), "none", w * 0.8)  # the Tiki face on the sail
                o += dot(mx - L * 0.03, y - h * 6.5, L * 0.008) + dot(mx + L * 0.03, y - h * 6.5, L * 0.008)
                o += stroke([(mx - L * 0.03, y - h * 5.6), (mx + L * 0.03, y - h * 5.6)], w, passes=1)
    return o


def raft_top(x, y, W, H, figures=((-0.1, 0.25), (0.15, 0.3)), cabin=True, rot=0.0):
    """Top-down raft: nine logs running vertically, centred at (x, y)."""
    w = max(4, W * 0.008)
    o = ""
    lw = W / 9
    for k in range(9):
        lx = x - W / 2 + lw * (k + 0.5)
        ln = H * (1.0 if k in (3, 4, 5) else 0.94 - abs(k - 4) * 0.015)
        o += blob(rect(lx - lw * 0.48, y - ln / 2, lx + lw * 0.48, y + ln / 2), T2 if k % 2 else T1, w)
    for yy in (-0.32, 0.0, 0.32):
        o += stroke([(x - W / 2, y + yy * H), (x + W / 2, y + yy * H)], w * 1.5, col=T4, passes=1, op=0.8)
    if cabin:
        o += poly(rect(x - W * 0.25, y - H * 0.12, x + W * 0.2, y + H * 0.12), T1, w)
        o += stroke([(x - W * 0.25, y - H * 0.12), (x + W * 0.2, y + H * 0.12)], w * 0.6, passes=1, op=0.5)
    o += stroke([(x - W * 0.45, y - H * 0.25), (x + W * 0.45, y - H * 0.25)], w * 2.2, col=T4, passes=1)  # yard of the sail
    for fx, fy in figures:
        o += blob(ell(x + fx * W, y + fy * H, W * 0.09, W * 0.09), SKIN, w) + blob(ell(x + fx * W, y + fy * H + W * 0.02, W * 0.13, W * 0.05), T2, w * 0.7)
    return group(o, 0, 0, 0) if not rot else f'<g transform="rotate({rot:.1f} {x:.1f} {y:.1f})">{o}</g>'


def log_ends(x, y, r, n=9, gap=1.0, wet=0.0, stain=None):
    """A row of n log ends (circles with growth rings), centred on x; wet 0..1 = dark lower band."""
    o = ""
    span = 2 * r * gap
    for k in range(n):
        cx = x + (k - (n - 1) / 2) * span
        cy = y + (k % 3 - 1) * r * 0.06
        c = ell(cx, cy, r, r * 0.96)
        o += blob(c, T1, max(4, r * 0.04))
        if wet > 0:
            from .rough import clipped
            o += clipped(c, f'<rect x="{cx - r - 5:.1f}" y="{cy + r - 2 * r * wet:.1f}" width="{2 * r + 10:.1f}" height="{2 * r:.1f}" fill="{T3}" opacity="0.9"/>')
        for q in (0.68, 0.4, 0.14):
            o += stroke(ell(cx, cy, r * q, r * q * 0.95, n=18), max(2.5, r * 0.02), closed=True, passes=1, op=0.55)
    return o


def tug(x, y, s, facing=-1):
    """Small smoky tug, waterline centre (x, y), s = length."""
    f = facing
    w = 4.5
    o = blob([(x - s / 2, y - s * 0.12), (x + s / 2, y - s * 0.16), (x + s * 0.42, y + s * 0.05), (x - s * 0.4, y + s * 0.05)], T3, w)
    o += poly(rect(x - s * 0.15, y - s * 0.35, x + s * 0.18, y - s * 0.12), T1, w)
    o += poly(rect(x + f * 0.02 * s - s * 0.05, y - s * 0.6, x + f * 0.02 * s + s * 0.05, y - s * 0.35), T4, w)
    for k in range(4):
        o += blob(ell(x - f * k * s * 0.15, y - s * (0.7 + 0.12 * k), s * (0.08 + 0.03 * k), s * (0.06 + 0.02 * k)), T2, 3, op=0.8)
    return o


def palms(x, y, s, n=5, spread=1.0):
    o = ""
    for k in range(n):
        px = x + (k - (n - 1) / 2) * s * 0.6 * spread
        ph = s * (0.8 + 0.25 * ((k * 37) % 5) / 5)
        top = (px + s * 0.12, y - ph)
        o += stroke([(px, y), (px + s * 0.05, y - ph * 0.5), top], max(4, s * 0.05), passes=1)
        for a in (-160, -120, -60, -20, 20):
            r = math.radians(a)
            o += stroke([top, (top[0] + s * 0.3 * math.cos(r), top[1] + s * 0.18 * math.sin(r) + s * 0.08)], max(3, s * 0.04), passes=1)
    return o


def splash(x, y, s, n=7):
    o = ""
    for k in range(n):
        a = math.radians(-160 + 140 * k / (n - 1))
        o += stroke([(x + s * 0.2 * math.cos(a), y + s * 0.2 * math.sin(a)), (x + s * math.cos(a), y + s * math.sin(a) * 1.2)], max(4, s * 0.05), passes=1)
        o += dot(x + s * 1.15 * math.cos(a), y + s * 1.3 * math.sin(a), s * 0.05, LINE, 0.7)
    return o


def cloud(x, y, s, fill="#f8f4ea"):
    pts = []
    for k, (dx, dy, r) in enumerate([(-0.5, 0.05, 0.3), (-0.2, -0.15, 0.38), (0.2, -0.12, 0.34), (0.5, 0.05, 0.28)]):
        pts += ell(x + dx * s, y + dy * s, r * s, r * s * 0.8, a0=180, a1=360, n=8)
    pts += [(x + 0.75 * s, y + 0.15 * s), (x - 0.75 * s, y + 0.15 * s)]
    return blob(pts, fill, 3.5)


def counter_badge(x, y, n, size=90, fill=ACCENT):
    """Small code-drawn count number in a circle."""
    from .rough import text
    return blob(ell(x, y, size * 0.6, size * 0.6), "#fbf8ef", 4) + text(x, y + size * 0.33, str(n), size, fill, outline=None)
