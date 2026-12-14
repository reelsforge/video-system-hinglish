"""Character framework: how to author a lead character as data, in the house style.

This is the machinery behind the captain (`toon/films/whale_test/cast2.py`), generalised so that a new
character is mostly a DESIGN (a dict of proportions, authored strokes, flow lines, palette and costume)
plus a little code. A complete, runnable minimal character is `toon/draw/character_example.py`; copy it.

=====================================================================================================
0. WHAT THE STYLE IS (read before drawing anything)
=====================================================================================================
Sources, in order of authority:
  * research/guide/TOON-GUIDE.md                       the client's style spec (line, colour, cast, hands)
  * research/analysis/strokes/REPORT.md                measured grammar of the reference Shorts (targets)
  * research/analysis/critique/captain_review_1..4.md  four art-director reviews of the captain (lessons)

Grammar targets you must hit on a lead's close-up face (REPORT.md, "Drawing grammar: numeric targets"),
HH = head height chin to crown (hair excluded), px measured at 1080 wide:
  * proportions (aged head): eye line 0.40-0.44 from the crown, nose base 0.60-0.66, mouth 0.70-0.76,
    chin mass below the mouth 0.25-0.33, nose width <= 0.22 (signature) else 0.10-0.20, eye width
    0.12-0.16, open eye height 0.04-0.045 (slits 0.02-0.03, shock 0.15-0.19), head width 0.70-0.80.
  * strokes: 170-250 skin segments (~370 per HH^2), median length 0.026 HH, crossings <= 1.5 per 100
    (lines END at T-junctions, never cross), round caps at 0.8-0.9 of mid width, <= 15% pointed ends
    (only hair ends and crow's feet taper), widths 2 px ticks / 4 px standard / 6-9 px accents (upper
    lids, nose wings, moustache underside), contour only ~1.15x the interior (~5 px vs ~4.2 px).
  * value: 45-55% of face ink in SOLID BLACK SHAPES (brows, iris discs, nostrils, wing hooks, mouth
    interiors, lid masses) - hierarchy comes from blacks, not from heavier outlines.
  * coverage by region: forehead 0.04-0.06 (keep it QUIET), eye sockets 0.14-0.18, nose 0.11-0.17,
    cheeks 0.07-0.11, jaw 0.02-0.08, total 0.08-0.10.
  * colour: flat fills; one skin per character; ONE second tone that is darker AND more saturated
    (Lab L -20, chroma +8) covering only 6-10% of the face in hard-edged shapes; a stippled blush oval
    0.12-0.18 HH; lilac-grey eye whites (#d9d2ee); rim light = a 4-6 px salmon/orange (#f0a070) line that
    REPLACES the contour on the lit side over 30-50% of the silhouette (never a full ring).
  * views: ~60% frontal, 30-35% three-quarter, <10% profile. In three-quarter the nose stays INSIDE the
    cheek line (one-sided bridge), the near eye is 10-15% wider, only the near ear shows.

Lessons from the four reviews (40% -> 48% -> 54% -> 61%):
  1. Generated / parametric marks plateau at ~62-65%: they come out ruled, evenly spaced, sawtoothed or
     too few. AUTHOR the face as explicit strokes (this framework's STROKE TEXT), and lay hair/beard with
     the FLOW BRUSH along hand-drawn flow lines and a hand-drawn density map. That moved the score most.
  2. Every feature must be fully constructed. Eye = heavy upper lid with an outer tail + lilac white on
     both sides of a separate round iris disc cut by the lid + a broken thinner lower lid carrying 4 lash
     ticks + crease + 1-2 bags of different lengths + 2-3 crow's feet. Nose = outline broken on the lit
     side + one hard crescent of second tone under the bulb + tapered black wing hooks into solid
     nostrils + pores. Mouth closed = one line + a corner tick + a colour-only lower lip. Mouth open =
     lip rim, dark interior, separate tooth cells (upper row 5-8), tongue blob. Ear = C + inner Y + canal.
  3. Cluster marks where the form is (sockets, nose, mouth, beard flow); leave crown and cheeks quiet
     except for deliberate folds. Spread-out ticks read as "sparse and noisy at the same time".
  4. Nothing may look provisional: no zigzag edges, no stroke crossing a moustache edge, no floating
     crease, no stripe-shaped shading, no stray hairs in empty air, no square chips on a beard edge.
  5. Identity: never resemble a reference character (check palette + silhouette at thumbnail size); avoid
     archetype traps (bald dome + side tufts + round red nose + white muzzle = clown).
  6. Expressions act with the whole face: shock = brows up 0.06 HH and arched, disc eyes, jaw dropped
     with the chin and beard dragged down; smug = one lid 30% lower, one brow up, a skewed mouth corner,
     head tilt 6-8 deg; anger = brows driven into a V, lids cutting the top of small irises, flared nose
     wings, clenched teeth.
  7. Hands: one continuous outline, wedge palm wider at an angular knuckle line, fingers tapering to ~70%
     of their base, doubled crease ticks per joint, pale outlined nails short of the tip, same line
     weight as the face interior, foreground hands ~1 HH.

=====================================================================================================
1. HOW TO AUTHOR A CHARACTER, STEP BY STEP
=====================================================================================================
Step 1 - design sheet in words. Pick the type (aged/fat "type B": eye line ~0.42, mouth ~0.74; or the
  column "type A": eye line 0.22-0.30, mouth ~0.49), the signature feature (one thing readable across a
  room), the palette (skin + its second tone, hair, costume) and the silhouette. Check originality
  against the reference montage before drawing.

Step 2 - the SHELL. Fill `design["shell"]`: half-widths of the head at each height for the right and
  left sides (front coordinates: crown at y = CROWN, chin at y = CHIN, x to the character's left = screen
  right), a depth factor, and `lumps` (brow bump at the temple, cheekbone notch, jowl bulge, a knob on
  the skull, 10-20 units each so they READ in silhouette). The shell gives the silhouette in every view
  and the projection of every stroke (Shell.view(yaw)). Frontal yaw 0, three-quarter about -36,
  profile about -78.

Step 3 - the MASTER, frontal, as STROKE TEXT (format in `parse_strokes`). Work feature by feature in
  this order: eyes and sockets, nose, mouth (and moustache), cheeks and jowls, ear, forehead. For each:
    a. crop the same feature from a reference close-up (scratch folder only, never in the project) and
       render your head with `Character.closeup(...)` at the same pixel size;
    b. put the two crops side by side (`side_by_side()`), write strokes by hand: control points in head
       units, width in px at the close-up, `L` blunt line / `P` tapered line / `F` fill / `H` black hook
       ribbon / `E` filled ellipse / `I` iris clipped to a white / `D` dots;
    c. iterate until you would honestly score that crop 7/10 next to the reference, THEN move on.
  Write each side by hand (do not mirror) - asymmetry is part of the look.

Step 4 - EXPRESSIONS as edits of the master (`design["edits"][name] = {"text":..., "drop":[...],
  "shift": {id: (dx, dy)}}`). Only the strokes that change are listed; everything else stays
  pixel-identical. Generated parts (shock disc eyes, open mouths) are switched on by expression flags
  (`design["exprs"][name]`: disc, mouth, drop, pinch, mus_lift, hair_up, rot ...).

Step 5 - VIEWS. `design["views"]["34"] = {"text": overrides, "drop": [...]}` re-places the strokes
  that must be drawn differently in three-quarter (near eye larger, nose as a one-sided wedge, far cheek
  foreshortened, turned-plane cheek arcs). Same for "profile" (one eye, nose silhouette shape, one ear).

Step 6 - HAIR AND BEARD with the flow brush: draw 6-12 flow lines by hand (`flows`), a density
  function (x3 at the outer edge, under moustache corners and along the second-tone boundary, x1/3 on
  the centre of the front plane), then `flow_brush(...)` lays 250-350 short C/S marks in shingled locks
  that end at T-junctions; `lock_tips(...)` gives 20-30 tapered lock tips of 15-50 px at the edge.
  Long hair: hand-written strand tables (`strands_along`). Keep every mark inside the silhouette.

Step 7 - BODY: parts are ordinary drawing functions returning a Canvas (see cast.py for torso, arms,
  legs, oar); hands come from `draw_hand(palette, near, pose)` (grip / open / point / pat / fist).
  Register them with pivots in `design["parts"]` and bones in `design["bones"]`; `Character.pose()`
  places them (FK + two-bone IK for `reach`).

Step 8 - CHECK WITH THE MEASUREMENT TOOLS (same method as the reference study):
    research/tools/strokes/face_strokes.py  (segments, crossings, ends, widths, coverage by region)
    research/tools/strokes/contour.py       (contour vs interior weight, inked share of the outline)
    research/tools/strokes/face_colour.py   (skin clusters, second-tone share, solid-black share)
  `Character.measure(expr, view)` runs all three on a 1080x1920 close-up with landmarks computed from
  your design (`design["landmarks"]`) and returns one dict; compare with the targets in section 0.
  The scripts need scikit-image (already in the toon project).

Step 9 - RIM LIGHT AND SHEETS: `rim_variant(sprite, pairs, rim)` gives the backlit version of any part
  (fills swapped to their second tones, lit-side contour replaced by the rim colour). Build the
  turnaround, expression and pose sheets and look at them at full size and in zoomed crops; the
  art director scores against reference crops at the same size, so do the same before handing off.

=====================================================================================================
2. API SUMMARY
=====================================================================================================
  parse_strokes(text) -> (dict, order)          authored stroke text
  apply_layers(master, order, *layers)          view overrides and expression edits, in that order
  Shell(design["shell"]).view(yaw, drop, pinch) projection with .silhouette(), .edge(y, side), .facing()
  draw_strokes(pen, V, strokes, palette, nose_dz=None, guard=True)
  Guard                                         occupancy grid: lines end at T-junctions, never cross
  flow_dir / flow_brush / lock_tips / strands_along / stipple_blush
  shock_eye(pen, V, cx, cy, R, white, side)     disc eye; open_mouth(pen, V, ...) lip rim, interior, teeth
  draw_hand(palette, near, pose, scale)         grip / open / point / pat / fist
  rim_variant(sprite, pairs, rim_colour)
  Character(design)                             .draw_head(expr, view) .sprites() .pose(...) .closeup()
                                                .measure() .presets
"""
from __future__ import annotations

import math
from dataclasses import replace as _dc_replace
from pathlib import Path

import numpy as np

from toon.core import Placed, Sprite
from toon.draw import kit
from toon.draw.ink import blob, catmull_rom, normals, path_d, sub_curve
from toon.draw.kit import Guard, Pen
from toon.draw.rig import Bone, Rig, dir_angle, ik2, rot
from toon.draw.svg import Canvas

INK = "#170b08"
PX_PER_UNIT_CLOSEUP = 2.35  # 1 head unit ~ 2.35 px at 1080 wide when the head (450 units) fills 0.56 of 1920


def A(*p):
    return np.asarray(p, float)


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


# ===================================================================================== stroke text

def parse_strokes(text):
    """Authored stroke text -> ({id: stroke}, order).

    One stroke per line:   id  KIND  width  surface : x y, x y, ...
      KIND  L blunt line (round caps)  P tapered line  F fill (width = colour name or #hex)
            H black hook ribbon (width = max px)  E filled ellipse "cx cy rx ry" (width = colour)
            I iris disc "cx cy r" clipped to the eye white named in width  D dots at each point
              (width = "<px>k" ink dots or "<px>s" second-tone dots)
      width px at the 1080 close-up; surface: s skin, n nose (lifted by the nose depth profile),
            m moustache (dz 24), b beard (dz 14)
    Lines starting with # are comments."""
    out = {}
    order = []
    for line in text.strip().splitlines():
        line = line.split("#")[0].strip() if not line.strip().startswith("#") else ""
        if not line:
            continue
        head, pts = line.split(":", 1)
        sid, kind, w, surf = head.split()
        nums = [float(v) for v in pts.replace(",", " ").split()]
        out[sid] = dict(kind=kind, w=w, surf=surf, pts=np.asarray(nums, float))
        order.append(sid)
    return out, order


def _shift(pts, dx, dy):
    P = pts.copy()
    P[0::2] += dx
    P[1::2] += dy
    return P


def apply_layers(master, order, *layers):
    """Apply layers (view overrides, then expression edits). Each layer: {"text", "drop", "shift"}."""
    S = {k: dict(v) for k, v in master.items()}
    order = list(order)
    for L in layers:
        if not L:
            continue
        for sid in L.get("drop", []):
            S.pop(sid, None)
        for sid, (dx, dy) in L.get("shift", {}).items():
            if sid in S:
                S[sid]["pts"] = _shift(S[sid]["pts"], dx, dy)
        if L.get("text"):
            E, eorder = parse_strokes(L["text"])
            for sid in eorder:
                if sid not in S:
                    order.append(sid)
                S[sid] = E[sid]
    return [(sid, S[sid]) for sid in order if sid in S]


# ===================================================================================== the shell

class Shell:
    """Head shell from a design: {"crown", "chin", "right": [(y, halfwidth)...], "left": [...],
    "depth": 0.86, "lumps": [(side, y, amount, sigma), ...], "relief": [(x, y, amount, sx, sy), ...]}."""

    def __init__(self, d):
        self.crown, self.chin = float(d["crown"]), float(d["chin"])
        self.R = np.asarray(d["right"], float)
        self.L = np.asarray(d["left"], float)
        self.k = float(d.get("depth", 0.86))
        self.lumps = d.get("lumps", [])
        self.reliefs = d.get("relief", [])
        self.round = float(d.get("roundness", 2.4))
        self.mouth = float(d.get("mouth_y", 150.0))
        self.back = float(d.get("back_depth", 1.05))  # depth of the back of the skull vs the front (profiles)

    def half_w(self, y, side):
        y = np.asarray(y, float)
        K = self.R if side > 0 else self.L
        w = np.interp(y, K[:, 0], K[:, 1])
        for s, y0, amt, sig in self.lumps:
            if s == 0 or s == side:
                w = w + amt * np.exp(-((y - y0) / sig) ** 2)
        return np.maximum(w, 0.0)

    def zsurf(self, x, y):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        w = np.where(x >= 0, self.half_w(y, 1), self.half_w(y, -1))
        u = np.clip(np.abs(x) / np.maximum(w, 1e-3), 0, 1)
        z = self.k * np.interp(y, self.R[:, 0], self.R[:, 1]) * (1 - u ** self.round) ** (1 / self.round)
        for (x0, y0, amt, sx, sy) in self.reliefs:
            z = z + amt * np.exp(-(((x - x0) / sx) ** 2 + ((y - y0) / sy) ** 2))
        return z

    def view(self, yaw=0.0, drop=0.0, pinch=0.0):
        return ShellView(self, yaw, drop, pinch)


class ShellView:
    def __init__(self, shell, yaw, drop, pinch):
        self.sh = shell
        self.yaw = yaw
        self.c = math.cos(math.radians(yaw))
        self.s = math.sin(math.radians(yaw))
        self.drop = drop
        self.pinch = pinch

    def jaw(self, P):
        P = np.array(P, float, copy=True)
        if self.drop:
            t = np.clip((P[:, 1] - (self.sh.mouth - 14)) / 50, 0, 1)
            t = t * t * (3 - 2 * t)
            P[:, 0] = P[:, 0] * (1 - self.pinch * t)
            P[:, 1] = P[:, 1] + self.drop * t
        return P

    def __call__(self, P, dz=0.0, z=None):
        P = np.atleast_2d(np.asarray(P, float))
        zz = self.sh.zsurf(P[:, 0], P[:, 1]) + dz if z is None else np.broadcast_to(np.asarray(z, float), (len(P),))
        Q = self.jaw(P)
        return np.stack([Q[:, 0] * self.c + zz * self.s, Q[:, 1]], 1)

    def facing(self, x, y, h=0.5):
        a = (x - h) * self.c + self.sh.zsurf(x - h, y) * self.s
        b = (x + h) * self.c + self.sh.zsurf(x + h, y) * self.s
        return float((b - a) / (2 * h))

    def edge(self, y, side):
        xs = np.linspace(-float(self.sh.half_w(y, -1)), float(self.sh.half_w(y, 1)), 90)
        zf = self.sh.zsurf(xs, np.full_like(xs, y))
        zb = -self.sh.back * zf.max() * np.sqrt(np.clip(1 - (xs / max(np.abs(xs).max(), 1e-3)) ** 2, 0, 1))
        xp = np.r_[xs * self.c + zf * self.s, xs * self.c + zb * self.s]  # front and back of the skull
        return float(xp.max() if side > 0 else xp.min())

    def silhouette(self, y0=None, y1=None, n=120):
        ys = np.linspace(self.sh.crown if y0 is None else y0, self.sh.chin if y1 is None else y1, n)
        R = np.array([(self.edge(y, 1), y) for y in ys])
        L = np.array([(self.edge(y, -1), y) for y in ys])
        return self.jaw(np.vstack([R, L[::-1]]))


# ===================================================================================== authored strokes

def draw_strokes(pen, V, strokes, palette, nose_dz=None, guard=True, only=None, skip=(), unguarded=(".lid", "n.out")):
    """Draw authored strokes through the view. palette maps colour names used in the stroke text."""
    whites = {}
    ink = palette.get("INK", INK)
    shade = palette.get("SKIN_SHADE", "#e0645a")
    nz = nose_dz or (lambda y: np.zeros_like(np.asarray(y, float)))
    n = 0
    for sid, st in strokes:
        if only and not any(sid.startswith(p) for p in only):
            continue
        if any(sid.startswith(p) for p in skip):
            continue
        k, w, surf, nums = st["kind"], st["w"], st["surf"], st["pts"]
        if k in ("E", "I"):
            cx, cy, rx, ry = (nums if k == "E" else (*nums, nums[2]))
            a = np.linspace(0, 2 * math.pi, 28, endpoint=False)
            P = np.stack([cx + rx * np.cos(a), cy + ry * np.sin(a)], 1)
        else:
            P = nums.reshape(-1, 2)
        mid = P[len(P) // 2]
        if surf == "s" and V.facing(float(mid[0]), float(mid[1])) < 0.18:
            continue
        Q = (V(P, dz=nz(P[:, 1])) if surf == "n" else V(P, dz=24) if surf == "m" else V(P, dz=14) if surf == "b"
             else V(P))
        col = palette.get(w, w)
        if k == "F":
            Qb = blob(Q, pen.rng, 0.15, 0.6, 10) if len(Q) > 3 else Q
            pen.flat(Qb, col)
            if sid.endswith(".white"):
                whites[sid] = Qb
        elif k == "E":
            pen.flat(Q, col)
        elif k == "I":
            wq = whites.get(w)
            if wq is not None:
                with pen.cv.clipped(path_d(wq)):
                    pen.flat(Q, ink)
        elif k == "H":
            C = catmull_rom(Q, False, 1.0)
            Nn = normals(C)
            hw = float(w) / PX_PER_UNIT_CLOSEUP / 2
            prof = hw * np.sin(np.linspace(0.12, math.pi * 0.72, len(C))) ** 0.7 + 0.35
            pen.flat(np.vstack([C + Nn * prof[:, None], (C - Nn * prof[:, None])[::-1]]), ink)
        elif k == "D":
            r = float(w[:-1]) / PX_PER_UNIT_CLOSEUP / 2
            dc = ink if w[-1] == "k" else shade
            for p in Q:
                pen.flat(np.array([p + r * np.array([math.cos(t), 0.9 * math.sin(t)]) for t in
                                   np.linspace(0, 6.28, 8)[:-1]]), dc)
        else:
            wu = float(w) / PX_PER_UNIT_CLOSEUP
            g_ = guard and pen.guard is not None and not any(sid.endswith(u) or sid.startswith(u) for u in unguarded)
            if k == "P":
                pen.line(Q, wu, taper=(0.25, 0.6), tip=0.25, swell=0.25, wobble=0.15, guard=g_, min_len=3)
            else:
                pen.line(Q, wu, taper=(0.1, 0.1), tip=0.85, swell=0.28, wobble=0.15, max_taper=2.0, guard=g_,
                         min_len=3)
        n += 1
    return n


# ===================================================================================== flow brush

def flow_dir(p, flows):
    """Direction at p blended from the authored flow lines (inverse-square distance to each line)."""
    acc = np.zeros(2)
    for F_ in flows:
        d = np.linalg.norm(F_ - p, axis=1)
        i = int(np.argmin(d))
        j = min(i + 1, len(F_) - 1)
        i0 = max(j - 1, 0)
        t = F_[j] - F_[i0]
        t = t / max(np.linalg.norm(t), 1e-6)
        acc += t / (d[i] ** 2 + 30.0)
    return acc / max(np.linalg.norm(acc), 1e-9)


def flow_brush(pen, V, region, flows, density, n_marks, dz, lock=(5, 9), length=(11.0, 21.0), width=(1.06, 1.5),
               spacing=3.2, seed_spacing=9.0, colour=None):
    """Lay short C and S marks in shingled locks along authored flow lines, with an authored density map
    (density(p) in 0..3). With a Guard on the pen, a lock whose footprint is inked is skipped and each mark
    ends where it meets an earlier lock (a T-junction), so marks never cross. Front coordinates -> V."""
    region = np.asarray(region, float)
    n_locks = max(1, 3 * n_marks // ((lock[0] + lock[1]) // 2))
    seeds = kit.scatter(region, n_locks, pen.rng, seed_spacing, weight=lambda P: np.array([density(p) for p in P]) / 3.0)
    drawn = 0
    for c in seeds:
        if drawn >= n_marks:
            break
        d = flow_dir(c, flows)
        if pen.guard is not None:
            foot = V(np.stack([c - d * 4, c + d * 14]), dz=dz)
            if not pen.guard.free_runs(catmull_rom(foot, False, 1.0), 6.0):
                continue
        lock_marks = []
        n = np.array([-d[1], d[0]])
        k = int(pen.rng.integers(lock[0], lock[1] + 1))
        L0 = pen.rng.uniform(*length)
        bend = pen.rng.choice([-1.0, 1.0]) * pen.rng.uniform(1.2, 2.6)
        s_curve = pen.rng.uniform() < 0.3
        for i in range(k):
            off = (i - (k - 1) / 2) * spacing * pen.rng.uniform(0.7, 1.3)
            p0 = c + n * off + d * (i * L0 * 0.38 + pen.rng.uniform(-2.0, 2.0))
            dd = flow_dir(p0, flows)
            nn = np.array([-dd[1], dd[0]])
            L = L0 * pen.rng.uniform(0.75, 1.1)
            if s_curve:
                pts = np.stack([p0, p0 + dd * L * 0.33 + nn * bend, p0 + dd * L * 0.67 - nn * bend, p0 + dd * L])
            else:
                pts = np.stack([p0, p0 + dd * L * 0.5 + nn * bend, p0 + dd * L])
            Pv = V(pts, dz=dz)
            if pen.guard is not None:
                runs = pen.guard.free_runs(catmull_rom(Pv, False, 1.0), 4.0)
                if not runs:
                    continue
                Pv = max(runs, key=len)
            pen.line(Pv, pen.rng.uniform(*width), color=colour, opacity=1.0 if colour else None,
                     taper=(0.2, 0.45), tip=0.45, swell=0.3, wobble=0.12, smooth=pen.guard is None)
            lock_marks.append(Pv)
            drawn += 1
        if pen.guard is not None:
            for Pv in lock_marks:
                pen.guard.mark(catmull_rom(Pv, False, 1.0), 1.0)
    return drawn


def lock_tips(pen, V, edge_pts, flows, n, dz, size=(6.0, 25.0), fill="#efe3c4"):
    """Irregular tapered lock tips along an edge (15-50 px), pointing along the flow pushed outward."""
    E = np.asarray(edge_pts, float)
    cen = E.mean(0)
    C = catmull_rom(E, False, 2.0)
    us = np.sort(pen.rng.uniform(0.02, 0.98, n))
    for u in us:
        p = sub_curve(C, u, u + 0.004)[0]
        q = sub_curve(C, min(1, u + 0.01), min(1, u + 0.014))[0]
        t_ = (q - p) / max(np.linalg.norm(q - p), 1e-6)
        out = np.array([t_[1], -t_[0]])
        if np.dot(out, p - cen) < 0:
            out = -out
        d = flow_dir(p, flows) * 0.6 + out * 0.6
        d = d / np.linalg.norm(d)
        nrm = np.array([-d[1], d[0]])
        L = pen.rng.uniform(*size)
        wd = pen.rng.uniform(6, 10)
        hook = pen.rng.uniform(-0.45, 0.45) * L
        base_a = p - d * 4 + nrm * wd / 2
        base_b = p - d * 4 - nrm * wd / 2
        tip = p + d * L + nrm * hook
        mid_a = (base_a + tip) / 2 + nrm * wd * 0.35
        mid_b = (base_b + tip) / 2 + nrm * wd * 0.05
        Pv = V(np.stack([base_a, mid_a, tip, mid_b, base_b]), dz=dz)
        pen.flat(catmull_rom(Pv, True, 0.8), fill)
        pen.line(V(np.stack([base_a, mid_a, tip]), dz=dz), 1.2, taper=(0.1, 0.6), tip=0.3, swell=0.2, wobble=0.1)


def seg_dist(p, P):
    return float(np.min(np.linalg.norm(np.asarray(P, float) - p, axis=1)))


def strands_along(pen, curve, table, thickness, side, width=1.2):
    """Hand-written hair strands along a band edge. table rows: (start 0..1, end 0..1, inset 0..1, wave)."""
    C = catmull_rom(np.asarray(curve, float), False, 2.0)
    th = np.asarray(thickness, float)
    for (a0, a1, off, amp) in table:
        seg = sub_curve(C, a0, a1)
        tq = np.interp(np.linspace(a0, a1, len(seg)), np.linspace(0, 1, len(th)), th)
        w_ = np.sin(np.linspace(0, math.pi * 3, len(seg))) * amp
        seg = seg - np.stack([side * (tq * off - w_ * 0.3), w_ * 0.2], 1)
        pen.line(seg, width, taper=(0.25, 0.55), tip=0.2, swell=0.3, wobble=0.25)


def stipple_blush(pen, centre, rx, ry, colour, n=150, facing=1.0):
    """A speckled blush oval: dots denser at the centre, no ink."""
    r = np.sqrt(pen.rng.uniform(0, 1, n))
    t = pen.rng.uniform(0, 2 * math.pi, n)
    keep = pen.rng.uniform(0, 1, n) > r ** 2 * 0.85
    for rr, tt in zip(r[keep], t[keep]):
        p = np.asarray(centre) + np.array([math.cos(tt) * rx * rr * facing, math.sin(tt) * ry * rr])
        sz = pen.rng.uniform(1.0, 2.1)
        pen.flat(np.array([p + [sz * math.cos(a), sz * 0.9 * math.sin(a)] for a in np.linspace(0, 6.28, 7)[:-1]]),
                 colour, 0.9)


# ===================================================================================== feature builders

def shock_eye(pen, V, cx, cy, R, white, ink=INK, w=1.9):
    """Shock disc eye: lilac disc, pinprick pupil, the lid flung up as a short heavy arc."""
    ring = np.array([(cx + R * 1.02 * math.cos(t), cy + R * math.sin(t)) for t in np.linspace(0, 6.283, 44)])
    Cr = V(ring)
    pen.flat(Cr, white)
    pen.line(np.vstack([Cr, Cr[:3]]), w, taper=(0.1, 0.1), tip=0.85, swell=0.2, wobble=0.15)
    pc = V(A(cx, cy))[0]
    pen.flat(np.array([pc + 2.6 * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(0, 6.28, 9)[:-1]]), ink)
    top = np.array([(cx + R * 1.06 * math.cos(t), cy + R * 1.06 * math.sin(t)) for t in
                    np.linspace(math.radians(-155), math.radians(-25), 14)])
    pen.line(V(top), 2.8, taper=(0.15, 0.25), tip=0.75, swell=0.3, wobble=0.15)


def open_mouth(pen, V, top, bot, n_upper=7, n_lower=0, lip="#cf5c56", inside="#3a1412", tongue="#e0645a",
               tooth="#f4e7c6", gold_at=(), gap_at=(), gums=None, dz=10, w=1.75):
    """Open mouth: lip rim, dark interior, tongue blob, separate upper tooth cells (gold / gap optional),
    lower teeth if n_lower, an ink outline. top / bot: front-coordinate curves corner to corner."""
    T = V(catmull_rom(np.asarray(top, float), False, 1.0), dz=dz)
    B = V(catmull_rom(np.asarray(bot, float), False, 1.0), dz=dz)
    Cm = np.vstack([T, B[::-1]])
    Nn = normals(np.vstack([Cm, Cm[:1]]))[:-1]
    cen = Cm.mean(0)
    sgn = np.sign(((Cm - cen) * Nn).sum(1, keepdims=True))
    rim = Cm + Nn * sgn * 3.4
    pen.flat(rim, lip)
    pen.flat(Cm, inside)
    with pen.cv.clipped(path_d(Cm)):
        lowest = B[len(B) // 2]
        tg = np.array([lowest + [18 * math.cos(a), 10 * math.sin(a) - 6] for a in np.linspace(0, 6.28, 14)[:-1]])
        pen.flat(tg, tongue)
        k = max(1, len(T) // 12)
        ut = T[k:-k] + [0, -4]
        ub = T[k:-k] + np.stack([np.zeros(len(T) - 2 * k), 15 * (0.6 + 0.4 * np.sin(np.linspace(0, math.pi, len(T) - 2 * k)))], 1)
        kit.teeth_row(pen, ut, ub, n_upper, tooth, 1.2, gap_at=gap_at, gold_at=gold_at, gold="#e9b532",
                      gum=gums, gum_depth=0.3, shade="#d9d2ee")
        if n_lower:
            k2 = len(B) // 3
            lt = B[k2:-k2] + [0, 4]
            lb = B[k2:-k2] - np.stack([np.zeros(len(B) - 2 * k2), 11 * np.ones(len(B) - 2 * k2)], 1)
            kit.teeth_row(pen, lt, lb, n_lower, tooth, 1.2, shade="#d9d2ee")
    pen.line(np.vstack([Cm, Cm[:2]]), w, taper=(0.1, 0.1), tip=0.85, swell=0.25, wobble=0.15)
    return Cm


# ===================================================================================== hands

def draw_hand(palette, near: bool, pose: str, scale: float = 3.0, grip_y: float = 118.0) -> Canvas:
    """Hands to the grammar: wedge palm wider at an ANGULAR knuckle line, fingers tapering to ~70% of their
    base with a slight bend per joint, one continuous outline traced from the union of all parts, doubled
    crease ticks, knuckle arcs, pale outlined nails short of the tip, age stipple. Pivot: the wrist (0, 0),
    pointing +y. Poses: grip (round a pole along x at y = grip_y), fist, open, point (index out), pat (flat,
    fingers together)."""
    import cv2
    skin = palette["SKIN"] if near else palette.get("SKIN_FAR", palette["SKIN"])
    shade = palette["SKIN_SHADE"]
    nail_c = palette.get("SKIN_LIGHT", "#fca490")
    cv = Canvas((-160, -30, 160, 260), scale=scale, pad=8)
    pen = Pen(cv, "hand", pose, "near" if near else "far")
    s = 1 if near else -1
    W = 2.3

    def lnh(pts, w=W):
        pen.line(np.asarray(pts, float), w, taper=(0.1, 0.1), tip=0.85, swell=0.25, wobble=0.1, max_taper=2.0)

    def tube(J, widths):
        J = np.asarray(J, float)
        C = catmull_rom(J, False, 2.0)
        Nn = normals(C)
        wd = np.interp(np.linspace(0, 1, len(C)), np.linspace(0, 1, len(widths)), widths)
        tj = np.linspace(0, 1, len(C)) * (len(J) - 1)
        wd = wd * (1 - 0.06 * np.cos(2 * math.pi * tj) ** 8)
        left, right = C + Nn * wd[:, None] / 2, C - Nn * wd[:, None] / 2
        t = (C[-1] - C[-2]) / np.linalg.norm(C[-1] - C[-2])
        n = np.array([-t[1], t[0]])
        r = wd[-1] / 2
        cap = [C[-1] + t * r * math.sin(a) + n * r * math.cos(a) for a in np.linspace(0.2, math.pi - 0.2, 7)]
        return np.vstack([left, cap, right[::-1]]), C, t, n

    def details(J, widths, C, t, n, nail=True):
        for jj in range(1, len(J) - 1):
            d = J[jj + 1] - J[jj - 1]
            d = d / np.linalg.norm(d)
            nn = np.array([-d[1], d[0]])
            for kk in (-1, 1):
                c = J[jj] + d * kk * 2.6
                lnh(np.stack([c - nn * widths[jj] * 0.2, c + d * 1.2, c + nn * widths[jj] * 0.2]), W * 0.6)
        if nail:
            tip = C[-1]
            base = tip - t * widths[-1] * 0.9
            end = tip - t * widths[-1] * 0.22
            hw = widths[-1] * 0.24
            nl = np.array([base + n * hw, end + n * hw * 0.9, end + t * 1.5, end - n * hw * 0.9, base - n * hw])
            Cn = blob(catmull_rom(nl, True, 0.6), pen.rng, 0.1, 0.4, 5)
            pen.flat(Cn, nail_c)
            lnh(np.vstack([Cn, Cn[:2]]), W * 0.6)

    def outline(polys):
        k = 3.0
        x0, y0 = -170.0, -40.0
        m = np.zeros((int(310 * k), int(350 * k)), np.uint8)
        for P in polys:
            cv2.fillPoly(m, [np.round((np.asarray(P) - [x0, y0]) * k).astype(np.int32)], 255)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea)[:, 0, :].astype(float) / k + [x0, y0]
        c = c[::3]
        k_ = np.ones(5) / 5
        c = np.stack([np.convolve(np.r_[c[-2:, i], c[:, i], c[:2, i]], k_, "same")[2:-2] for i in (0, 1)], 1)
        lnh(np.vstack([c, c[:2]]))

    # wedge palm: narrow rounded wrist, widening to an angular knuckle line (index side higher)
    knuckles = [(48, 92), (20, 100), (-8, 102), (-34, 96)]
    palm = A((-30 * s, 6), (-14 * s, -4), (0, -6), (14 * s, -4), (30 * s, 6), (56 * s, 48), (62 * s, 90),
             *[(kx * s, ky + 4) for kx, ky in knuckles], (-50 * s, 88), (-44 * s, 40))
    fingers = []
    if pose in ("grip", "fist"):
        for i, (kx, ky) in enumerate(knuckles):
            J = A((kx * s, ky), ((kx - 2) * s, grip_y - 2), ((kx - 7) * s, grip_y + 20), ((kx - 15) * s, grip_y + 30))
            fingers.append((J, [31, 28, 25, 22], False))
        thumb = (A((-44 * s, 46), (-60 * s, 84), (-42 * s, grip_y + 4), (-10 * s, grip_y + 12)), [40, 34, 30, 26])
    else:
        specs = {"open": [(22, 72), (8, 84), (-6, 80), (-20, 66)], "pat": [(6, 74), (2, 86), (-2, 82), (-6, 68)],
                 "point": [(10, 30), (4, 92), (-4, 28), (-8, 26)]}[pose]
        for i, ((kx, ky), (ang, L)) in enumerate(zip(knuckles, specs)):
            a = math.radians(ang * s)
            d = np.array([math.sin(a), math.cos(a)])
            b = A(kx * s, ky - 4)
            if pose == "point" and i != 1:  # curled fingers
                J = np.stack([b, b + d * 16, b + d * 18 + A(-6 * s, 10), b + A(-12 * s, 14)])
                fingers.append((J, [29, 26, 23, 21], False))
                continue
            d2 = d + np.array([0.08 * s * np.sign(ang or 1), -0.08])
            J = np.stack([b, b + d * L * 0.42, b + (d + d2) / 2 * L * 0.74, b + d2 * L])
            wd = 31 if i in (1, 2) else 28
            fingers.append((J, [wd, wd * 0.9, wd * 0.8, wd * 0.7], True))
        if pose == "pat":
            thumb = (A((-40 * s, 46), (-58 * s, 70), (-64 * s, 92), (-62 * s, 112)), [40, 34, 30, 26])
        else:
            thumb = (A((-40 * s, 46), (-70 * s, 66), (-88 * s, 86), (-98 * s, 106)), [40, 34, 30, 26])
    polys = [palm] + [tube(J, w)[0] for J, w, _ in fingers] + [tube(*thumb)[0]]
    pen.flat(blob(palm, pen.rng, 0.3, 1.0, 20), skin)
    for J, w, nail in fingers:
        P, C, t, n = tube(J, w)
        pen.flat(P, skin)
        details(J, w, C, t, n, nail=nail)
    P, C, t, n = tube(*thumb)
    pen.flat(P, skin)
    details(thumb[0], thumb[1], C, t, n)
    for _ in range(14):
        p = A(pen.rng.uniform(-36, 50) * s, pen.rng.uniform(20, 80))
        pen.flat(np.array([p + 1.6 * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(0, 6.28, 6)[:-1]]), shade)
    for kx, ky in knuckles[:3]:  # angular knuckle arcs
        lnh(A((kx * s - 10, ky - 4), (kx * s, ky - 11), (kx * s + 10, ky - 4)), W * 0.85)
    outline(polys)
    for kk in (-1, 1):
        lnh(A((-24, 12 + kk * 2.5), (0, 16 + kk * 2.5), (24, 10 + kk * 2.5)), W * 0.6)
    return cv


# ===================================================================================== rim light

def rim_variant(sp: Sprite, pairs, rim_colour="#f0a070", side: int = 1, frac: float = 0.45,
                width_units: float = 6.0 / PX_PER_UNIT_CLOSEUP * 1.2) -> Sprite:
    """Backlit variant of a part: every flat colour swapped for its own second tone (pairs: [(colour,
    shade colour), ...]) and, on the lit side only (screen right, upper part), a 4-6 px rim line REPLACES
    the ink contour over ~30-50% of the silhouette. The shaded side keeps its ink."""
    import cv2
    rgba = sp.rgba.copy()
    a = rgba[..., 3] > 128
    if not a.any():
        return sp
    rgb = rgba[..., :3].astype(np.int32)
    src = np.array([hex_rgb(p[0]) for p in pairs])
    dst = np.array([hex_rgb(p[1]) for p in pairs])
    flat = rgb[a]
    d = ((flat[:, None, :] - src[None]) ** 2).sum(-1)
    j = d.argmin(1)
    close = d[np.arange(len(j)), j] < 45 ** 2
    out = flat.copy()
    out[close] = dst[j[close]]
    rgb2 = rgb.copy()
    rgb2[a] = out
    rgba[..., :3] = rgb2.astype(np.uint8)
    wpx = max(3, int(round(width_units * sp.px_per_unit)))
    band = a & ~cv2.erode(a.astype(np.uint8), np.ones((2 * wpx + 1, 2 * wpx + 1), np.uint8)).astype(bool)
    ys, xs = np.nonzero(a)
    cx = np.percentile(xs, 50)
    wid = xs.max() - xs.min()
    hgt = ys.max() - ys.min()
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    lit = ((xx - cx) * side > 0.12 * wid) & (yy < ys.min() + (0.35 + frac) * hgt)
    r, g, b = hex_rgb(rim_colour)
    sel = band & lit
    rgba[sel, 0], rgba[sel, 1], rgba[sel, 2] = r, g, b
    return Sprite(sp.name + "_rim", rgba, sp.pivot, sp.px_per_unit)


# ===================================================================================== the character

class Character:
    """A character from a design dict. Required keys:
        name, palette (dict of colour names used by the stroke text; SKIN, SKIN_SHADE, INK, ...),
        shell (see Shell), master (stroke text, frontal), views ({"34": layer, "profile": layer}),
        yaws ({"front": 0, "34": -36, "profile": -78}), edits ({expr: layer}), exprs ({expr: flags}),
        head_box (x0, y0, x1, y1), neck_pivot (x, y) in front coordinates, nose_dz (callable or None)
    Optional: extra_draw (callable(pen, V, expr_flags, view) drawn after the authored strokes, for beards,
        hair, open mouths and anything generated), back_draw (same, drawn first: hair behind the skull),
        parts ({name: (callable() -> Canvas, pivot)}), bones (list of Bone), presets ({name: callable}),
        landmarks (callable(expr, view, info) -> landmark dict for Character.measure)."""

    def __init__(self, design):
        self.d = design
        self.shell = Shell(design["shell"])
        self.master, self.order = parse_strokes(design["master"])
        self._sprites = None

    # ---- heads
    def strokes(self, expr, view):
        layers = []
        if view != "front":
            layers.append(self.d.get("views", {}).get(view))
        layers.append(self.d.get("edits", {}).get(expr))
        return apply_layers(self.master, self.order, *layers)

    def view(self, expr, view):
        f = self.d.get("exprs", {}).get(expr, {})
        return self.shell.view(self.d["yaws"][view], f.get("drop", 0.0), f.get("pinch", 0.0))

    def draw_head(self, expr="neutral", view="front", scale=3.5, rim=False) -> Canvas:
        V = self.view(expr, view)
        f = self.d.get("exprs", {}).get(expr, {})
        pal = self.d["palette"]
        cv = Canvas(self.d["head_box"], scale=scale, pad=6)
        pen = Pen(cv, self.d["name"], "head")
        with cv.group(f"rotate({f.get('rot', 0.0):.2f} 0 60)" if f.get("rot") else ""):
            if self.d.get("back_draw"):
                self.d["back_draw"](pen, V, f, view)
            sil = V.silhouette()
            pen.flat(sil, pal["SKIN"])
            C = np.vstack([sil, sil[:1]])
            for a0 in np.linspace(0, 1, 8, endpoint=False):
                seg = sub_curve(C, a0 + 0.004, a0 + 1 / 8 - 0.004)
                pen.line(seg, 1.8, taper=(0.1, 0.1), tip=0.85, swell=0.28, wobble=0.25, max_taper=2.0)
            pen.guard = Guard(cell=2.0, clearance=1.2)
            draw_strokes(pen, V, self.strokes(expr, view), pal, self.d.get("nose_dz"))
            pen.guard = None
            if self.d.get("extra_draw"):
                self.d["extra_draw"](pen, V, f, view)
        return cv

    def closeup(self, expr="neutral", view="front", frac=0.56, bg="#1f4fb8"):
        """A 1080 x 1920 frame of the head alone; head height = frac of the frame height."""
        from PIL import Image
        HH = self.shell.chin - self.shell.crown
        s = 1920 * frac / HH
        W, H = 1080 / s, 1920 / s
        cx, cy = 0.0, (self.shell.crown + self.shell.chin) / 2 + 40
        cv = self.draw_head(expr, view, scale=s)
        im = Image.new("RGBA", (1080, 1920), bg)
        src = Image.fromarray(cv.render())
        ox, oy = int(round((cv.x0 - (cx - W / 2)) * s)), int(round((cv.y0 - (cy - H / 2)) * s))
        im.alpha_composite(src.crop((max(-ox, 0), max(-oy, 0), max(-ox, 0) + 1080, max(-oy, 0) + 1920)),
                           (max(ox, 0), max(oy, 0)))
        return im.convert("RGB"), dict(s=s, x0=cx - W / 2, y0=cy - H / 2)

    # ---- sprites and rig
    def sprites(self, scale=3.5):
        if self._sprites is None:
            sp = {}
            for expr in self.d.get("exprs", {"neutral": {}}):
                for view in self.d["yaws"]:
                    key = f"head_{expr}" if view == "front" else f"head_{view}_{expr}"
                    sp[key] = self.draw_head(expr, view, scale).sprite(key, self.d["neck_pivot"])
            for name, (fn, pivot) in self.d.get("parts", {}).items():
                sp[name] = fn().sprite(name, pivot)
            pairs = self.d.get("rim_pairs", [])
            for name in list(sp):
                sp[name + "_rim"] = rim_variant(sp[name], pairs, self.d["palette"].get("RIM", "#f0a070"))
            self._sprites = sp
        return self._sprites

    def rig(self):
        return Rig(self.d["bones"], self.sprites())

    def pose(self, head="neutral", view="front", angles=None, root=(0.0, 0.0), z=0.0, rim=False, reach=None,
             world=None, props=()) -> list[Placed]:
        """Place the character: head expression and view, joint angles (deg), optional two-bone IK targets
        reach={chain_name: (shoulder_bone, elbow_bone, hand_bone, l1, l2, target_xy)}, rim variants,
        props = [(order, Placed)] drawn in rig order."""
        rig = self.rig()
        angles = dict(angles or {})
        sol = rig.solve(angles, root)
        world = dict(world or {})
        for name, (b1, b2, b3, l1, l2, tgt) in (reach or {}).items():
            a1, a2, _ = ik2(sol[b1][0], np.asarray(root) + np.asarray(tgt, float), l1, l2, bend=-1)
            world[b1], world[b2] = a1, a2
            world.setdefault(b3, a2)
        if world:
            sol = rig.solve(angles, root, world=world)
        key = f"head_{head}" if view == "front" else f"head_{view}_{head}"
        swap = {"head": key + ("_rim" if rim else "")}
        if rim:
            for b in rig.order:
                bn = rig.bones[b]
                if bn.sprite and b != "head" and bn.sprite + "_rim" in rig.sprites:
                    swap[b] = bn.sprite + "_rim"
        return rig.place(sol, z, swap=swap, extra=list(props))

    @property
    def presets(self):
        return self.d.get("presets", {})

    # ---- checking
    def measure(self, expr="neutral", view="front"):
        """Run the reference study's own measurement functions on a close-up of this head."""
        import cv2
        import sys
        T = Path(__file__).resolve().parents[3] / "research" / "tools" / "strokes"

        def load(fname, fn):
            src = (T / fname).read_text()
            src = src[: src.index("res = {}")]
            g = {"__name__": "x"}
            argv = sys.argv
            sys.argv = [fname, str(T / "landmarks.json"), "/tmp", "/tmp", "/tmp/x.json"]
            exec(compile(src, fname, "exec"), g)  # noqa: S102
            sys.argv = argv
            return g[fn]
        im, info = self.closeup(expr, view)
        img = cv2.cvtColor(np.asarray(im.resize((720, 1280))), cv2.COLOR_RGB2BGR)
        lm = self.d["landmarks"](self, expr, view, info)
        a = load("face_strokes.py", "analyse")(img, lm, f"{expr}:{view}")
        c = load("contour.py", "run")(img, lm)
        f = load("face_colour.py", "run")(img, lm)
        return dict(segments=a["n_strokes"], crossings_100=a["crossings_per_100"], end_mid=a["taper_end_over_mid_median"],
                    pointed=a["share_pointed_end"], ink=a["ink_coverage_face"], coverage=a["coverage"],
                    contour_over_interior=c["contour_over_interior"], solid_black=f["solid_black_share_of_ink"],
                    second_tone=f["shade_share"])


def side_by_side(mine, ref, out, height=None):
    """Save two crops side by side at the same pixel height (scratch folder only, never the project)."""
    from PIL import Image
    a, b = Image.open(mine).convert("RGB") if isinstance(mine, (str, Path)) else mine, \
        Image.open(ref).convert("RGB") if isinstance(ref, (str, Path)) else ref
    h = height or a.height
    a = a.resize((int(a.width * h / a.height), h))
    b = b.resize((int(b.width * h / b.height), h))
    o = Image.new("RGB", (a.width + b.width + 20, h), "white")
    o.paste(a, (0, 0))
    o.paste(b, (a.width + 20, 0))
    o.save(out)
    return out
