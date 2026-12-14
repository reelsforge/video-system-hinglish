"""The 47 board shots. Each builder takes a Ctx (its frames and word lookups) and returns a Plan: rough layers
at depths (foreground framer, subject, set) plus a camera rig keyed to word frames.

Frame geometry at zoom 1: x -540..540, y -960..960 (y = (fraction - 0.5) * 1920). Eye lines (studio bible):
CU 0.42 -> y -154, medium 0.37 -> y -250, wide 0.30-0.40 -> y -384..-192; horizon 0.33-0.45 -> y -326..-96;
caption band 0.76-0.84 -> y 499..653 (no eyes there outside ECUs).
"""
from __future__ import annotations

import math
from functools import lru_cache

from toon.stage import blur_whip, zoom_through, zoom_whip

from . import figures as F
from . import rough as R
from .figures import BUILD, LEGS
from .kit import BIG, FULL, L, Plan, bob, rig, snap
from .rough import (ACCENT, CHALK, LINE, PAPER, SKIN, T1, T2, T3, T4, WHITE, arrow, blob, dot, ell, group, poly, rect,
                    ripple_field, stroke, text, ticks)

EY_CU, EY_MS = -154.0, -250.0


def ycu(frac):
    return (frac - 0.5) * 1920.0


def feet_for(kind, head_cy, s, legs="stand"):
    hs, neck, th, sw, ww, LL, lw, fill = BUILD[kind]
    hf = LEGS[legs][0] if isinstance(legs, str) else legs[0]
    return head_cy + s * (LL * hf + th + neck + 0.42 * hs)


# ------------------------------------------------------------------ set pieces

def sea(yh, fill=T2, x0=-1300, x1=1300, y1=1500, n=46, glitter=False, seed=0, col=LINE):
    s = poly(rect(x0, yh, x1, y1), fill, 4, line=False)
    s += stroke([(x0, yh), (x1, yh)], 4, col)
    s += ripple_field(x0, yh + 20, x1, y1, n, 70, col=col, seed=seed)
    if glitter:
        s += ticks(-120, yh + 10, 120, y1, 40, 40, 0, col=WHITE, w=6, seed=seed + 1, op=0.9)
    return s


def clouds(yh, seed=0, n=3):
    s = ""
    for k in range(n):
        s += F.cloud(-500 + k * 520 + (seed * 97 % 200), yh - 260 - (k % 2) * 220, 260)
    return s


def sun(x, y, r, halo=True):
    s = ""
    if halo:
        for k, op in ((2.0, 0.25), (1.5, 0.4)):
            s += f'<circle cx="{x}" cy="{y}" r="{r * k:.0f}" fill="{WHITE}" opacity="{op}"/>'
    return s + blob(ell(x, y, r, r), "#fbf3d8", 4)


def hall_back(wy=-200):
    s = poly(rect(-1300, -1500, 1300, 1500), "#d3d8d0", 4, line=False)
    s += poly(rect(-1300, wy + 380, 1300, 1500), T2, 4)  # wainscot
    s += poly(rect(-450, wy - 520, 450, wy + 120), T4, 6)  # blackboard
    s += poly([(500, -1500), (900, -1500), (300, 1500), (-150, 1500)], WHITE, 0, line=False, op=0.35)  # window shaft
    s += poly(rect(600, wy - 700, 1000, wy - 50), "#eef0e8", 5)  # the window
    s += stroke([(800, wy - 700), (800, wy - 50)], 5) + stroke([(600, wy - 380), (1000, wy - 380)], 5)
    return s


def harbour_back(yh=-260, seed=0):
    s = poly(rect(-1400, yh - 60, 1400, 1500), "#c9b9a0", 4, line=False)
    for k in range(7):
        x = -1300 + k * 390
        h = 220 + (k * 53 % 120)
        s += poly(rect(x, yh - h, x + 330, yh + 40), T1 if k % 2 else "#ddd0b8", 4)
        s += poly([(x - 20, yh - h), (x + 165, yh - h - 90), (x + 350, yh - h)], T3, 4)
        s += poly(rect(x + 120, yh - 60, x + 210, yh + 40), T3, 3)
    for cx in (-600, 700):  # cranes
        s += stroke([(cx, yh + 40), (cx, yh - 560)], 10) + stroke([(cx - 60, yh - 520), (cx + 380, yh - 560)], 9)
        s += stroke([(cx + 330, yh - 555), (cx + 330, yh - 380)], 3)
    for mx in (-250, -150, 300):  # masts
        s += stroke([(mx, yh + 40), (mx + 10, yh - 420)], 6) + stroke([(mx - 70, yh - 330), (mx + 80, yh - 330)], 4)
    s += sea(yh + 40, "#b7bcc0", n=20, seed=seed)
    return s


@lru_cache(maxsize=1)
def map_body():
    """The parchment map of the Pacific: Asia far left, Polynesia middle-left, Peru right."""
    s = blob([(-2500, -1050), (1450, -1080), (1500, 1060), (-2480, 1040)], "#efe2c0", 8)
    s += ripple_field(-2400, -950, 1350, 950, 70, 90, col=T3, seed=4, op=0.35)
    # South America
    s += blob([(900, -1100), (760, -700), (700, -300), (760, 100), (820, 500), (950, 1100), (1500, 1100), (1500, -1100)], "#e3cf9e", 6)
    s += text(1080, -40, "PERU", 70, LINE, outline=None)
    s += dot(735, -50, 18, LINE)
    # Asia
    s += blob([(-2500, -1100), (-1900, -1100), (-1750, -700), (-1850, -300), (-1700, 100), (-1900, 600), (-2000, 1100), (-2500, 1100)], "#e3cf9e", 6)
    s += text(-2150, -300, "ASIA", 80, LINE, outline=None)
    # Polynesia: a ring of islands
    for k in range(9):
        a = k / 9 * 2 * math.pi
        s += blob(ell(-700 + 170 * math.cos(a), -40 + 110 * math.sin(a), 26, 16), "#d6c08c", 4)
    s += text(-700, 140, "POLYNESIA", 46, LINE, outline=None)
    # sea monster doodle + compass + title
    s += stroke([(-150, 380), (-90, 320), (-30, 380), (30, 320), (90, 380)], 8) + dot(-150, 360, 10)
    s += blob(ell(100, 330, 40, 30), "#d6c08c", 5)
    s += text(-80, -560, "PACIFIC OCEAN", 70, T3, outline=None, spacing=10)
    s += stroke(ell(1150, 720, 90, 90), 4, closed=True) + stroke([(1150, 610), (1150, 830)], 4) + stroke([(1040, 720), (1260, 720)], 4)
    return s


ROUTE = [(735, -50), (-560, -40)]


def route_pt(p):
    x = ROUTE[0][0] + (ROUTE[1][0] - ROUTE[0][0]) * p
    y = ROUTE[0][1] + (ROUTE[1][1] - ROUTE[0][1]) * p - 120 * math.sin(math.pi * p)
    return x, y


def route_layers(name, p_of_i, z=-2, n=26, col=LINE):
    out = []
    for k in range(n):
        p = (k + 0.5) / n
        x, y = route_pt(p)
        out.append(L(f"{name}_dot{k}", dot(x, y, 11, col), (x - 20, y - 20, x + 20, y + 20), z=z,
                     show=(lambda i, p=p: p_of_i(i) >= p)))
    return out


def raft_icon(scale=1.0, droop=0.0):
    b = poly(rect(-40, -10, 40, 10), T2, 4) + stroke([(10, -10), (10, -70)], 5) + poly([(-15, -65), (35, -65), (35, -25), (-15, -25)], WHITE, 4)
    return group(b, 0, 0, droop, scale)


def count_layer(name, x, y, k, t, z=-30, size=80):
    return L(f"{name}_n{k}", F.counter_badge(0, 0, k, size), (-80, -80, 80, 80), z=z,
             show=(lambda i, t=t: i >= t), mo=(lambda i, t=t: {"s": snap(i, t, 1.5, 1.0)}), at=(x, y))


def tint_rect():
    return ""


def fig_layer(name, body, z=0.0, box=FULL, show=None, mo=None, ppu=1.0):
    return L(name, body, box, z=z, show=show, mo=mo, ppu=ppu)


def keyed(name, bodies_and_starts, z=0.0, box=FULL, end=10 ** 9, mo=None, ppu=1.0):
    """Key drawings switched on frames: [(body, from_frame), ...] in order."""
    out = []
    for k, (b, a) in enumerate(bodies_and_starts):
        e = bodies_and_starts[k + 1][1] if k + 1 < len(bodies_and_starts) else end
        out.append(L(f"{name}_{k}", b, box, z=z, show=(a, e), mo=mo, ppu=ppu))
    return out


def framer_rope(x0, y0, x1, y1, z=-320, w=60):
    return L("fg_rope", R.tube([(x0, y0), ((x0 + x1) / 2, (y0 + y1) / 2 + 60), (x1, y1)], w, T1, 6) +
             ticks(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), 20, 40, 60, seed=9), BIG, z=z)


# ------------------------------------------------------------------ the shots
# each returns Plan; c = Ctx

def S1a(c):
    """Opens mid-action: the shadow is already half under the raft on frame 0 and the gulls are bursting away."""
    lay = [L("s1_water", sea(-1500, "#b5bcc6", n=120, seed=1), BIG, z=250, ppu=0.6)]
    lay.append(L("s1_shadow", blob(ell(0, 0, 560, 250, rot=18), T4, 9, col=ACCENT, op=0.8), (-700, -420, 700, 420), z=120,
                 at=(0, -40), mo=lambda i: {"dx": -330 * (1 - c.ease(c.lin(i, c.f0, c.f1))), "dy": -170 * (1 - c.ease(c.lin(i, c.f0, c.f1)))}))
    lay.append(L("s1_wake", ripple_field(-200, 120, 200, 400, 10, 90, col=WHITE, seed=3, op=0.9), z=5))
    lay.append(L("s1_raft", F.raft_top(0, -60, 300, 430), (-200, -320, 200, 200), z=0, ppu=1.2))
    for k, (gx, gy, dx, dy) in enumerate([(-200, -330, -600, -380), (180, -230, 640, -300), (60, 130, 260, 700), (-120, 60, -500, 400)]):
        lay.append(L(f"s1_gull{k}", F.gull(0, 0, 80, k % 2), (-100, -60, 100, 40), z=-250, at=(gx, gy),
                     mo=lambda i, dx=dx, dy=dy: {"dx": dx * (0.15 + 0.85 * c.lin(i, c.f0, c.f1 + 6)), "dy": dy * (0.15 + 0.85 * c.lin(i, c.f0, c.f1 + 6))}))
    r = rig(0, -60, 1.0, focus=0, ap=1.4, seed=1)
    r.push_in(c.f0, c.f1, by=1.35, x=0, y=-60)
    r.focus_pull(c.f0, c.f1, to_z=120)
    return Plan(lay, r, "high angle wide", "HA", "fast push down 1.35x; focus deck -> shadow", "day",
                bg=R.rgb("#b5bcc6"), keys=[c.f0, c.f1 - 2], beats=[c.f0],
                change="opens mid-action: shadow already entering, gulls already bursting (strong first frame)")


def S1b(c):
    """Water level, under the log ends: the shape rises straight at the lens until it fills the frame."""
    water = (poly(rect(-1300, -1500, 1300, 1500), "#7f8ca0", 0, line=False) +
             "".join(poly([(x, -1500), (x + 90, -1500), (x + 300, 1500), (x + 160, 1500)], WHITE, 0, line=False, op=0.12) for x in (-600, -150, 300)))
    logs = "".join(blob(ell(-700 + k * 240, -820, 125, 120), T3, 7) for k in range(7))
    shape = blob(ell(0, 0, 360, 260), T4, 10, col=ACCENT) + blob(ell(-120, -60, 40, 26), "#3a4250", 4) + blob(ell(140, -50, 40, 26), "#3a4250", 4)
    bub = "".join(stroke(ell(x, y, r, r), 4, WHITE, closed=True) for x, y, r in ((-300, 300, 18), (250, 500, 14), (-120, 650, 22), (380, 200, 12), (40, 820, 16)))
    lay = [L("s1b_water", water, BIG, z=400, ppu=0.4),
           L("s1b_shape", shape, (-420, -320, 420, 320), z=0, at=(0, 180),
             mo=lambda i: {"s": 0.3 + 3.4 * c.lin(i, c.f0, c.f1 + 6) ** 2.2, "dy": -120 * c.lin(i, c.f0, c.f1)}),
           L("s1b_bub", bub, (-400, 150, 450, 900), z=-120, mo=lambda i: {"dy": -26 * (i - c.f0)}),
           L("s1b_logs", logs, BIG, z=-260)]
    r = rig(0, 0, 1.0, focus=0, ap=2.2, seed=101)
    r.push_in(c.f0, c.f1, by=1.3, x=0, y=60)
    return Plan(lay, r, "water level, under the logs", "UW", "push in as the shape rises at the lens; log ends blurred in front", "day",
                bg=R.rgb("#7f8ca0"), enter=zoom_whip("in", frames=4), enter_note="zoom-whip in 4f (down into the water)",
                keys=[c.f0 + 2, c.f1 - 1], beats=[c.f0, c.u(0.6)],
                change="new shot: the threat lunges at the lens; runs into S2's time (S2's blink absorbs it)")


def captain_ecu(name, u, cx, cy, keys, z=0.0, extra_fn=None, view="front"):
    out = []
    for k, (expr, a, b) in enumerate(keys):
        body = F.head_captain(cx, cy, u, expr, view)
        if extra_fn:
            body = extra_fn(expr) + body
        out.append(L(f"{name}_{expr}_{k}", body, FULL, z=z, show=(a, b)))
    return out


def shoulders(cx, cy, w, h, fill=T2):
    return blob([(cx - w / 2, cy + h), (cx - w * 0.42, cy + h * 0.15), (cx - w * 0.15, cy), (cx + w * 0.15, cy),
                 (cx + w * 0.42, cy + h * 0.15), (cx + w / 2, cy + h)], fill, 6)


def S2(c):
    trig = c.w("feet")
    u, cx, cy = 1150, 0, -95 + 0.04 * 1150  # eyes at y -95 (ECU 0.45)
    lay = [L("s2_sea", sea(-330, "#b5bcc6", n=30, seed=2) + clouds(-330, 2), BIG, z=600, ppu=0.5),
           L("s2_sail", blob([(330, -1400), (1000, -1400), (1000, 300), (420, 200)], T1, 6), BIG, z=300, ppu=0.5),
           L("s2_body", shoulders(0, cy + 0.62 * u, 1500, 700), BIG, z=20)]
    lay += captain_ecu("s2", u, cx, cy, [("neutral", c.f0, trig - 4), ("blink", trig - 4, trig - 2), ("half", trig - 2, trig),
                                         ("shock", trig, 10 ** 9)])
    sweat = "".join(blob(ell(x, y, 22, 32, rot=a), WHITE, 4) for x, y, a in ((-480, -420, -30), (470, -470, 30), (-520, -120, -50), (500, -150, 45)))
    lay.append(L("s2_sweat", sweat, z=-120, show=(trig, 10 ** 9), mo=lambda i: {"s": 1 + 0.06 * (i - trig)}))
    r = rig(0, -40, 1.0, focus=0, ap=2.6, seed=2)
    r.push_rate(c.f0, trig, per_second=0.12)
    r.punch_in(trig, by=1.22, frames=1, at=(0, -110))
    r.impact_shake(trig, amp=18, decay_s=0.18, roll=0.8, zoom_kick=0.0)
    return Plan(lay, r, "ECU frontal", "ECU", "slow creep; 1-frame punch-in 1.22x + shake on 'feet'", "day",
                enter=zoom_whip("in", frames=4), enter_note="zoom-whip in 4f",
                keys=[c.u(0.2), trig + 3], beats=[c.f0, trig - 4, trig], caption_y=0.86)


def S3(c):
    """Opens on Thor's shocked face (the same face S2 ended on), then the hard pull-out to the tiny raft."""
    yh = ycu(0.40)
    fy = -120 - 0.09 * 200 * 1.25
    s_ = 26
    k_ = 20.0  # drawn 20x larger and scaled down, so the line weight stays a pencil line at 32x
    thor = group(F.figure("captain", 0, 0, s_ * k_, "shock", view="front", arms=("flail", "flail")), 40, fy, s=1 / k_)
    hcy = fy - s_ * (1.5 + 1.45 + 0.05 + 0.42)
    lay = [L("s3_sky", clouds(yh, 3) + F.gull(-300, yh - 500, 40), BIG, z=900, ppu=0.5),
           L("s3_sea", sea(yh, "#a9b2bd", n=60, glitter=True, seed=3), BIG, z=450, ppu=0.5),
           L("s3_near", ripple_field(-1300, 200, 1300, 1500, 40, 110, seed=31), BIG, z=120, ppu=0.6),
           L("s3_raft", F.raft_side(0, -120, 200), (-110, -320, 110, -100), z=2, ppu=5.0),
           L("s3_thor", thor, (0, hcy - 22, 80, fy + 6), z=0, ppu=30.0)]
    for k in range(3):
        lay.append(L(f"s3_gull{k}", F.gull(0, 0, 26, k % 2), (-40, -30, 40, 20), z=-80, at=(-200 + 180 * k, -420 - 60 * k),
                     mo=lambda i, k=k: {"dx": (i - c.f0) * 1.5, "dy": 6 * math.sin(i * 0.5 + k)}))
    hold = c.f0 + 5
    pull_end = c.f0 + max(14, int(c.n * 0.5))
    r = rig(40, hcy + 2, 32.0, focus=0, ap=0.5, seed=3)
    r.pull_out(hold, pull_end, zoom=1.0, x=0, y=0)
    r.drift(pull_end, c.f1, dx=-25, by=0.98, ease_name="linear")
    return Plan(lay, r, "extreme wide (opens on his face)", "EWS", "5-frame hold on the face, hard ease-out pull 32x -> 1x, drift", "day",
                keys=[c.f0 + 1, c.f1 - 3], beats=[c.f0, hold, pull_end], enter_note="cut (match on the shocked face)",
                change="v2: opens unmistakably on his shocked face (drawn at 30 px per unit) before the pull")


def S4(c):
    yh = ycu(0.36)
    lay = [L("s4_bg", sea(yh, "#aab3bf", n=20, seed=4) + clouds(yh, 4), BIG, z=600, ppu=0.5),
           L("s4_logs", F.log_ends(0, 0, 112, 9, 1.02), (-1100, -150, 1100, 150), z=0)]
    wave = poly(rect(-1300, 70, 1300, 1400), "#9aa4b2", 5) + ripple_field(-1300, 90, 1300, 1300, 30, 90, col=WHITE, seed=5, op=0.8)
    lay.append(L("s4_water", wave, BIG, z=-120, mo=lambda i: {"dy": 25 * math.sin(i * 0.45), "dx": 20 * math.sin(i * 0.2)}))
    span = 2 * 112 * 1.02
    for k in range(9):
        t = int(c.f0 + 3 + (k + 0.4) / 9.0 * (c.n - 6))
        lay.append(count_layer("s4", (k - 4) * span, -190, k + 1, t, z=-20, size=70))
    r = rig(-560, 0, 1.1, focus=0, ap=0.8, seed=4)
    r.move(c.f0, c.f1, "linear", x=560)
    return Plan(lay, r, "insert, water level", "INS", "truck right along the nine log ends; count 1-9", "day",
                enter=blur_whip("right", frames=5), enter_note="blur-whip right 5f",
                keys=[c.u(0.3), c.u(0.9)], beats=[c.f0] + [int(c.f0 + 3 + (k + 0.4) / 9.0 * (c.n - 6)) for k in range(9)])


def S5(c):
    trig = c.w("rope")
    log = poly(rect(-1300, -300, 1300, 300), T1, 7) + ticks(-1200, -260, 1200, 260, 80, 70, 0, seed=6)
    rope = ""
    for k in range(5):
        x = -260 + k * 110
        rope += R.tube([(x - 60, -330), (x + 60, 330)], 70, ACCENT, 6)
    knot = blob(ell(0, 0, 120, 90), ACCENT, 7) + R.tube([(40, 40), (140, 260)], 60, ACCENT, 6) + stroke([(-60, -20), (60, 30)], 6)
    lay = [L("s5_water", poly(rect(-1400, 380, 1400, 1500), "#9aa4b2", 5) + ripple_field(-1300, 400, 1300, 1400, 30, 100, col=WHITE, seed=7),
             BIG, z=200, ppu=0.6),
           L("s5_log", log, BIG, z=0),
           L("s5_rope", rope, FULL, z=-10, mo=lambda i: {"sy": snap(i, trig, 1.0, 1.03)}),
           L("s5_knot", knot, (-300, -300, 300, 400), z=-140, at=(330, -60)),
           L("s5_drop", "".join(blob(ell(x, y, 12, 18), WHITE, 3) for x, y in ((0, 0), (40, 120), (-30, 260))), (-60, -40, 80, 300),
             z=-60, at=(120, 300), mo=lambda i: {"dy": ((i - c.f0) * 22) % 500})]
    r = rig(60, 0, 1.0, focus=-140, ap=2.4, seed=5)
    r.push_in(c.f0, c.f1, by=1.25, x=60, y=0)
    r.focus_pull(c.f0 + 2, c.u(0.8), to_z=0)
    return Plan(lay, r, "ECU insert (rope lashing)", "ECU", "push 1.25x; focus knot -> lashing", "day",
                enter=zoom_whip("in", frames=4), enter_note="zoom-whip in 4f", keys=[c.u(0.2), trig + 2],
                beats=[c.f0, trig], change="punch-in -> zoom-whip + push: no shock here, the one-frame punch is kept for shocks")


def S6(c):
    yh = ycu(0.40)
    t_peru, t_year = c.w("peru"), c.w("1947")
    lay = [L("s6_far", harbour_back(yh, 6), BIG, z=600, ppu=0.6)]
    quay = poly(rect(-1400, yh + 150, 1400, 1500), "#cdb998", 6) + ticks(-1300, yh + 170, 1300, 1400, 50, 80, 0, seed=8)
    workers = (F.figure("extra", -300, 300, 60, "neutral", view="r", arms=("fwd", "fwd"), hat="straw") +
               F.figure("extra", -170, 310, 60, "neutral", view="l", arms=("fwd", "fwd"), hat="bandana") +
               poly(rect(-275, 150, -195, 220), T1, 4))
    dog = blob(ell(250, 330, 50, 26), T1, 4) + blob(ell(300, 300, 22, 20), T1, 4) + stroke([(205, 320), (180, 290)], 5)
    lay += [L("s6_quay", quay + workers + dog, BIG, z=0),
            L("s6_fg", blob(ell(-420, 800, 160, 220), T3, 6) + R.tube([(-560, 640), (-300, 700), (-480, 760)], 40, T1, 6), BIG, z=-320),
            L("s6_gulls", F.gull(-100, -700, 50) + F.gull(150, -640, 40, 1), (-200, -760, 250, -600), z=300,
              mo=lambda i: {"dx": (i - c.f0) * 2.0}),
            L("s6_peru", text(0, 60, "PERU", 190, ACCENT), (-400, -140, 400, 120), z=-40, at=(0, -620), show=(t_peru, 10 ** 9),
              mo=lambda i: {"s": snap(i, t_peru, 1.4, 1.0)}),
            L("s6_year", text(0, 50, "1947", 150, ACCENT), (-300, -110, 300, 100), z=-40, at=(0, -450), show=(t_year, 10 ** 9),
              mo=lambda i: {"s": snap(i, t_year, 1.4, 1.0)})]
    streak = "".join(stroke([(-600, y), (600, y + 4)], 8, WHITE, passes=1) for y in range(-900, 960, 70))
    lay.append(L("s6_rewind", streak + text(0, 120, "◀◀", 260, WHITE, outline=LINE), (-560, -980, 560, 980), z=0, fixed=False,
                 show=(c.f0, c.f0 + 9), mo=lambda i: {"op": 1 - (i - c.f0) / 9, "dx": -40 * (i - c.f0)}))
    r = rig(0, 0, 1.0, focus=0, ap=0.5, seed=6)
    r.drift(c.f0, c.f1, dx=-60, by=1.05)
    zt = zoom_through((0, 650), z=200, in_point=(0, 300), z_in=0, frames_out=6, frames_in=6, factor=7.0)
    return Plan(lay, r, "wide, harbour", "WS", "zoom-through the water, land on slow drift", "peru", bg=R.rgb("#efd9b4"),
                enter=zt, enter_note="zoom-through water (6+6f) with rewind streaks", keys=[c.u(0.15), t_year + 4],
                beats=[c.f0, t_peru, t_year], change="added a rewind glyph and streaks over the first 9 frames")


def harbour_blur_bg():
    return L("hb_bg", harbour_back(ycu(0.42), 7), BIG, z=600, ppu=0.5)


def S7(c):
    trig = c.w("theory")
    s = 330
    hcy = EY_CU + 0.04 * s + 40
    fy = feet_for("captain", hcy, s)
    info = {}
    F.figure("captain", 0, fy, s, "smug", view="r", arms=("fwd", "down"), info=info)
    hl = info["hand_l"]
    A = F.figure("captain", 0, fy, s, "smug", view="r", arms=("fwd", ("abs", 0.62 * s, hcy + 0.2 * s)), hands=("fist", "point"))
    B = F.figure("captain", 0, fy, s, "smug", view="r", arms=("fwd", ("abs", hl[0] + 60, hl[1] - 150)), hands=("fist", "point"))
    lay = [harbour_blur_bg(),
           L("s7_sun", sun(-40, hcy - 120, 260), BIG, z=500, ppu=0.5),
           *keyed("s7_thor", [(A, c.f0), (B, trig)], z=0, box=BIG),
           L("s7_model", F.raft_side(0, 0, 260), (-160, -280, 160, 40), z=-10, at=(hl[0], hl[1] - 30),
             mo=lambda i: {"rot": bob(i, trig, 9, decay=10, freq=0.18)}),
           L("s7_fg", R.tube([(400, 1200), (520, 650), (700, 600)], 120, T3, 6) + F.gull(-420, -760, 60), BIG, z=-330)]
    r = rig(-40, -40, 1.0, focus=0, ap=2.2, seed=7)
    r.push_in(c.f0, c.f1, by=1.3, x=-60, y=hcy + 160)
    r.orbit(c.f0, c.f1, amount=140, pivot_z=0, roll=0.8)
    return Plan(lay, r, "MCU three-quarter", "MCU", "push 1.3x + slight orbit", "peru", bg=R.rgb("#efd9b4"),
                enter=blur_whip("left", frames=5), enter_note="blur-whip left 5f", keys=[c.u(0.25), trig + 3],
                beats=[c.f0, trig], change="halo for act 1: the sun sits behind his head")


def _map_route_p(c8, c9):
    def p(i):
        if i < c9.f0:
            return 0.86 * c8.lin(i, c8.f0 + 3, c8.f1)
        return 0.86 + 0.14 * c9.ease(c9.lin(i, c9.f0, c9.u(0.45)))
    return p


def map_layers(prefix, p_of_i, icon=True, droop=None):
    lay = [L(f"{prefix}_map", map_body(), (-2550, -1150, 1550, 1150), z=0, ppu=0.6)]
    lay += route_layers("route", p_of_i)
    if icon:
        def mo(i):
            x, y = route_pt(min(1.0, p_of_i(i)))
            d = droop(i) if droop else 0.0
            return {"dx": x, "dy": y - 40 + d * 40, "rot": d * 35}
        lay.append(L("map_icon", raft_icon(1.2), (-80, -100, 80, 30), z=-5, mo=mo))
    return lay


def S8(c):
    c9 = c.other("S9")
    p = _map_route_p(c, c9)
    lay = map_layers("s8", p)
    lay.append(L("s8_fg", blob(ell(700, 900, 260, 200), "#c9a86a", 7) + stroke(ell(700, 900, 180, 140), 5, closed=True), BIG, z=-300))
    r = rig(560, -60, 1.25, focus=0, ap=1.0, seed=8)
    r.move(c.f0, c.f1, "linear", x=-200, y=-80)
    return Plan(lay, r, "insert, map", "INS", "truck left with the raft icon", "map", bg=R.rgb("#d8c8a8"),
                enter=blur_whip("down", frames=5), enter_note="blur-whip down 5f", keys=[c.u(0.15), c.u(0.85)],
                beats=[c.f0, c.u(0.33), c.u(0.66)])


def S9(c):
    c8 = c.other("S8")
    p = _map_route_p(c8, c)
    t_stamp = c.w("miles")
    lay = map_layers("s9", p)
    vals = [0, 500, 1000, 1500, 2000, 2500, 3000, 3500]
    t0 = c.f0
    for k, v in enumerate(vals):
        a = int(t0 + k * (t_stamp - t0) / len(vals))
        b = int(t0 + (k + 1) * (t_stamp - t0) / len(vals))
        lay.append(L(f"s9_cnt{v}", text(0, 0, f"{v:,}", 150, T3), (-400, -160, 400, 60), z=-20, at=(-650, 330), show=(a, b)))
    lay.append(L("s9_stamp", text(0, 0, "4,000", 190, ACCENT) + text(0, 150, "MILES", 110, ACCENT), (-450, -200, 450, 200),
                 z=-20, at=(-650, 330), show=(t_stamp, 10 ** 9), mo=lambda i: {"s": snap(i, t_stamp, 1.5, 1.0), "rot": -6}))
    def lens(brow_dy):
        b = blob(ell(0, 0, 260, 260), WHITE, 12, op=0.35) + stroke([(250, -40), (420, -300)], 10)
        b += dot(-20, 60, 34, LINE) + stroke([(-110, 20), (0, -20), (90, 20)], 9)
        b += stroke([(-130, -70 + brow_dy * 0.6), (-20, -110 + brow_dy), (100, -80 + brow_dy * 0.4)], 22)
        return b
    lay += keyed("s9_nez", [(lens(0), c.f0), (lens(-90), t_stamp)], z=-280, box=(-300, -320, 450, 320))
    for l_ in lay[-2:]:
        l_.at = (-430, -420)
    r = rig(-640, 80, 1.55, focus=0, ap=1.0, seed=9)
    r.push_rate(c.f0, t_stamp, per_second=0.1)
    r.punch_in(t_stamp, by=1.12, frames=2, at=(-650, 200))
    return Plan(lay, r, "insert, tighter (islands + counter)", "INS-T", "counter runs up; 2-frame punch on the stamp", "map",
                bg=R.rgb("#d8c8a8"), enter=blur_whip("left", frames=4), enter_note="blur-whip left 4f (continues the truck)",
                keys=[c.u(0.3), t_stamp + 3], beats=[c.f0, c.u(0.45), t_stamp],
                change="2-frame punch on the stamp; v2: the expert’s eye and eyebrow in his pince-nez at the frame edge, the brow shooting up on the stamp")


def hall_bg():
    return L("hall_bg", hall_back(), BIG, z=600, ppu=0.5)


def expert_head_body(u, cy, expr, nez="on", pipe="up", head_rot=0.0, cx=0.0):
    body = poly([(cx - 0.9 * u, cy + 1.6 * u), (cx - 0.5 * u, cy + 0.62 * u), (cx + 0.5 * u, cy + 0.62 * u), (cx + 0.9 * u, cy + 1.6 * u)], T3, 6)
    body += poly([(cx - 0.18 * u, cy + 0.55 * u), (cx, cy + 0.85 * u), (cx - 0.02 * u, cy + 0.6 * u)], WHITE, 5)
    body += poly([(cx + 0.18 * u, cy + 0.55 * u), (cx, cy + 0.85 * u), (cx + 0.02 * u, cy + 0.6 * u)], WHITE, 5)
    head = F.head_expert(cx, cy, u, expr, nez=nez, pipe=pipe)
    if head_rot:
        head = f'<g transform="rotate({head_rot} {cx} {cy + 0.45 * u})">{head}</g>'
    return body + head


def S10(c):
    u = 880
    cy = EY_CU + 0.08 * u
    trig = c.u(0.5)
    A = expert_head_body(u, cy, "pursed")
    B = expert_head_body(u, cy, "laugh", nez="slip", pipe="jump", head_rot=-14)
    lay = [hall_bg(), *keyed("s10_exp", [(A, c.f0), (B, trig)], z=0, box=BIG),
           L("s10_fg", F.head_extra(-560, 700, 520, "laugh", view="back", hat="bowler"), BIG, z=-320)]
    r = rig(0, -60, 1.0, focus=0, ap=2.4, seed=10)
    r.push_rate(c.f0, c.f1, per_second=0.2)
    return Plan(lay, r, "CU frontal (expert)", "CU", "small push", "hall", bg=R.rgb("#d3d8d0"),
                enter=blur_whip("right", frames=5), enter_note="blur-whip right 5f", keys=[c.f0 + 4, trig + 3],
                beats=[c.f0, trig], change="starts early (borrowed from S9) so the laugh can start here and carry over the cut")


def S11(c):
    lay = [hall_bg()]
    s = 185
    for k, (x, hat) in enumerate([(-680, None), (-260, "bowler"), (160, None), (580, "bowler"), (1000, None)]):
        fy = feet_for("expert", EY_MS + 0.08 * s, s, "sit") + 30
        arms = ("knee", "knee") if k != 2 else ("knee", (-0.1, -0.85))
        b = F.figure("expert", 0, fy, s, "laugh", view="front", legs="sit", arms=arms, head_rot=-10, nez="slip", pipe="jump")
        if k == 2:
            b += blob(ell(20, EY_MS + 30, 10, 16), WHITE, 3)  # the tear
        lay.append(L(f"s11_e{k}", b, (-300, -700, 300, 700), z=0,
                     mo=lambda i, k=k: {"rot": 5 * math.sin(i * 0.9 + k * 1.3)}, at=(x, 0)))
    lay.append(L("s11_bench", poly(rect(-1100, 120, 1300, 200), T3, 6), BIG, z=10))
    lay.append(L("s11_fg", poly(rect(-1300, 640, 1400, 1500), "#9ea69e", 7) + ticks(-1200, 660, 1300, 900, 20, 60, 0, seed=11), BIG, z=-300))
    r = rig(-200, 0, 1.05, focus=0, ap=1.2, seed=11)
    r.move(c.f0, c.f1, "linear", x=200)
    return Plan(lay, r, "medium, row of laughing experts", "MS", "truck right along the row", "hall", bg=R.rgb("#d3d8d0"),
                enter_note="cut on the laugh (continues S10)", keys=[c.u(0.5)], beats=[c.f0])


def S12(c):
    trig = c.w("water")
    s = 175
    hcy = ycu(0.30)
    fy = feet_for("expert", hcy, s)
    A = F.figure("expert", -230, fy, s, "lecture", view="r", arms=("chest", "point"), hands=("fist", "fist"), info=(info := {}))
    hr = info["hand_r"]
    ptr = stroke([hr, (hr[0] + 330, hr[1] - 230)], 7)
    B = F.figure("expert", -230, fy, s, "smugtalk", view="r", arms=("chest", (1.6, -0.2)), hands=("fist", "fist"), info=(info2 := {}))
    hr2 = info2["hand_r"]
    ptrB = stroke([hr2, (hr2[0] + 380, hr2[1] - 120)], 7)
    board = poly(rect(-120, -720, 520, -230), T4, 7)
    board += stroke([(10, -420), (390, -420), (360, -380), (40, -380), (10, -420)], 5, CHALK) + stroke([(200, -420), (200, -600)], 4, CHALK)
    dais = poly(rect(-560, fy, 120, fy + 120), T2, 6)
    glass_top = 330
    glass = (poly([(0, 0), (150, 0), (135, 260), (15, 260)], WHITE, 5, op=0.6) + poly(rect(8, 70, 142, 255), "#c8d4e0", 0, line=False, op=0.8))
    desk = poly(rect(60, 600, 1300, 1500), T3, 7) + poly(rect(60, 560, 1300, 620), T2, 6)
    lay = [hall_bg(), L("s12_board", board, BIG, z=150),
           *keyed("s12_exp", [(A + ptr + dais, c.f0), (B + ptrB + dais, trig)], z=0, box=BIG),
           L("s12_desk", desk, BIG, z=-150),
           L("s12_glass", glass, (-20, -20, 170, 280), z=-160, at=(260, glass_top)),
           L("s12_block", poly(rect(0, 0, 90, 70), ACCENT, 4), (-10, -10, 100, 80), z=-161, at=(290, glass_top + 70),
             mo=lambda i: {"dy": snap(i, trig, 0, 70)})]
    r = rig(0, 0, 1.0, focus=0, ap=1.6, seed=12)
    r.push_in(trig - 4, c.f1, by=1.55, x=320, y=380)
    r.focus_pull(trig - 4, c.f1, to_z=-160)
    return Plan(lay, r, "medium wide (expert on the dais)", "MW", "push 1.55x toward the glass; focus expert -> glass", "hall",
                bg=R.rgb("#d3d8d0"), enter=blur_whip("left", frames=5), enter_note="blur-whip left 5f",
                keys=[c.u(0.2), trig + 4], beats=[c.f0, trig],
                change="medium -> medium wide, so it is not a second medium after S11; the expert stands on a dais, higher in frame (status)")


def S13(c):
    t2 = c.w("two")
    t_sink = c.w("sinks")
    board = poly(rect(-1300, -1500, 1300, 1500), T4, 8, line=False) + ticks(-1200, -1300, 1200, 1300, 40, 90, 10, col="#6b7484", seed=13)
    raft = (stroke([(-260, 0), (260, 0), (230, 50), (-230, 50), (-260, 0)], 7, CHALK) + stroke([(0, 0), (0, -280)], 6, CHALK) +
            stroke([(-120, -260), (120, -260), (120, -80), (-120, -80), (-120, -260)], 6, CHALK))
    waves = poly(rect(-1300, 0, 1300, 1500), T4, 0, line=False)
    waves += stroke([(x, 0 + 25 * math.sin(x / 70)) for x in range(-1300, 1300, 40)], 7, CHALK)
    waves += stroke([(x, 120 + 25 * math.sin(x / 70 + 1)) for x in range(-1300, 1300, 40)], 6, CHALK, op=0.7)
    lay = [L("s13_board", board, BIG, z=0, ppu=0.6),
           L("s13_raft", raft, (-300, -320, 300, 80), z=0, at=(0, 60), mo=lambda i: {"dy": 230 * c.ease(c.lin(i, c.f0, c.f1 - 3)), "rot": 8 * c.lin(i, c.f0, c.f1)}),
           L("s13_waves", waves, BIG, z=-1, at=(0, 120), mo=lambda i: {"dy": -60 * c.lin(i, c.f0, c.f1)}),
           L("s13_bubbles", "".join(stroke(ell(x, y, 16, 16), 4, CHALK, closed=True) for x, y in ((-60, -100), (40, -180), (0, -280))),
             (-100, -320, 100, -60), z=-2, at=(0, 100), show=(t_sink, 10 ** 9), mo=lambda i: {"dy": -4 * (i - t_sink)}),
           L("s13_2w", text(0, 60, "2 WEEKS", 170, CHALK, font="Chalkboard SE", outline=None) + stroke([(-330, 110), (330, 110)], 10, ACCENT),
             (-450, -120, 450, 150), z=-1, at=(0, -580), show=(t2, 10 ** 9), mo=lambda i: {"s": snap(i, t2, 1.3, 1.0)}),
           L("s13_fg", stroke([(700, 1000), (300, 300)], 26, T2) + F.hand(300, 300, 60), BIG, z=-300)]
    r = rig(0, -100, 1.0, focus=0, ap=1.6, seed=13)
    r.push_in(c.f0, c.f1, by=1.3, x=0, y=-120)
    return Plan(lay, r, "insert, chalkboard", "INS", "push 1.3x on the board", "hall", bg=R.rgb("#4f5868"),
                enter=zoom_whip("in", frames=4), enter_note="zoom-whip in 4f", keys=[c.u(0.2), c.u(0.85)], beats=[c.f0, t2, t_sink])


def S14(c):
    trig = c.w("snap")
    u = 600
    cy = EY_CU + 0.08 * u - 60
    head = expert_head_body(u, cy, "smug")
    handsA = F.hand(-170, 330, 70) + F.hand(170, 330, 70) + stroke([(-170, 330), (170, 330)], 6, ACCENT, passes=1)
    handsB = (F.hand(-300, 360, 70) + F.hand(300, 360, 70) + stroke([(-300, 360), (-200, 330), (-150, 300), (-170, 270)], 6, ACCENT, passes=1) +
              stroke([(300, 360), (200, 330), (150, 300), (170, 270)], 6, ACCENT, passes=1))
    dust = "".join(blob(ell(x, y, 26, 20), WHITE, 3, op=0.8) for x, y in ((-40, 280), (30, 250), (0, 330), (60, 300)))
    lay = [hall_bg(), L("s14_head", head, BIG, z=0),
           *keyed("s14_hands", [(handsA, c.f0), (handsB + dust, trig)], z=-30, box=BIG)]
    r = rig(0, -40, 1.0, focus=0, ap=2.4, seed=14)
    r.push_rate(c.f0, trig, per_second=0.15)
    r.punch_in(trig, by=1.18, frames=1, at=(0, 60))
    r.impact_shake(trig, amp=10, decay_s=0.12, roll=0.4, zoom_kick=0)
    return Plan(lay, r, "CU hands and face", "CU", "creep; 1-frame punch-in on 'snap'", "hall", bg=R.rgb("#d3d8d0"),
                enter=blur_whip("right", frames=4), enter_note="blur-whip right 4f", keys=[c.u(0.3), trig + 2], beats=[c.f0, trig])


def S15(c):
    yh = ycu(0.40)
    t_any = c.w("anyway")
    s = 105
    thor = F.figure("captain", -230, feet_for("captain", ycu(0.39), s), s, "determined", view="r", arms=("hip", "wave"))
    crew = (F.figure("extra", 190, 300, 95, "strain", view="l", arms=("haul", "haul"), rot=-14, hat="bandana") +
            F.figure("big", 360, 310, 95, "strain", view="l", arms=("haul", "haul"), rot=-12))
    logs = "".join(R.tube([(-460, k * 64), (460, k * 64)], 56, T2 if k % 2 else T1, 5) for k in range(3))
    lay = [L("s15_far", harbour_back(yh, 15), BIG, z=600, ppu=0.5),
           L("s15_crane", stroke([(520, 200), (520, -800)], 16) + stroke([(560, -760), (-60, -820)], 14), BIG, z=250),
           L("s15_log", stroke([(0, 0), (0, 330)], 4) + R.tube([(-240, 370), (240, 370)], 70, ACCENT, 6), (-300, -30, 300, 430), z=200,
             at=(40, -890), mo=lambda i: {"rot": 7 * math.sin((i - c.f0) * 0.18) * (1 - 0.6 * c.lin(i, c.f0, t_any)),
                                          "dy": 140 * c.ease(c.lin(i, t_any, c.f1))}),
           L("s15_raft", logs + stroke([(-40, 500), (300, 120)], 5), (-600, -100, 600, 600), z=0, at=(0, 230)),
           L("s15_figs", thor + crew + stroke([(-230 + 60, ycu(0.39) + 400), (300, 230)], 5), BIG, z=0),
           L("s15_fg", F.log_ends(-560, 850, 150, 3, 1.0), BIG, z=-320),
           L("s15_dust", "".join(blob(ell(x, 300, 60, 30), T1, 3, op=0.8) for x in (150, 260, 390)), (60, 250, 470, 350), z=-5,
             show=(c.u(0.5), c.u(0.5) + 14), mo=lambda i: {"op": 1 - (i - c.u(0.5)) / 14})]
    r = rig(0, 0, 1.0, focus=0, ap=0.5, seed=15)
    r.push_in(c.f0, c.f1, by=1.35, x=-150, y=-60)
    return Plan(lay, r, "wide, shipyard", "WS", "push 1.35x toward Thor", "peru", bg=R.rgb("#efd9b4"),
                enter=blur_whip("left", frames=5), enter_note="blur-whip left 5f", keys=[c.u(0.2), t_any + 4], beats=[c.f0, c.u(0.5), t_any])


def S16(c):
    t_nails, t_eng = c.w("nails"), c.w("engine")
    logs = R.tube([(-1200, -200), (1200, 160)], 300, T1, 7) + R.tube([(-1200, 260), (1200, 600)], 300, T1, 7)
    rope = "".join(R.tube([(-120 + k * 70, -120), (-160 + k * 70, 520)], 46, ACCENT, 5) for k in range(4))
    arms = (R.tube([(-700, 1300), (-260, 300)], 120, T2, 6) + F.hand(-240, 280, 80) +
            R.tube([(700, 1300), (240, 380)], 120, T2, 6) + F.hand(220, 360, 80))
    hammer = group(poly(rect(-20, -200, 20, 200), T1, 5) + poly(rect(-80, -260, 80, -180), T3, 6), 0, 0, 0)
    box = poly(rect(-90, -60, 90, 60), T2, 5) + "".join(stroke([(x, -60), (x + 10, -110)], 5) for x in (-50, -10, 30, 60))
    motor = poly(rect(-60, -120, 60, 0), T3, 5) + poly(rect(-15, 0, 15, 200), T3, 4) + blob(ell(0, 210, 50, 18), T2, 4)
    lay = [L("s16_water", sea(-1500, "#9aa4b2", n=40, seed=16), BIG, z=300, ppu=0.5),
           L("s16_logs", logs, BIG, z=0), L("s16_rope", rope, BIG, z=-5), L("s16_arms", arms, BIG, z=-20),
           L("s16_hammer", hammer, (-120, -300, 120, 240), z=-360, at=(-800, -300), show=(t_nails, t_nails + 12),
             mo=lambda i: {"dx": 140 * (i - t_nails), "dy": 70 * (i - t_nails), "rot": 40 * (i - t_nails)}),
           L("s16_box", box, (-120, -140, 120, 80), z=-100, at=(-380, -520), show=(c.f0, 10 ** 9),
             mo=lambda i: {"dx": -60 * max(0, i - t_nails - 2), "dy": 8 * max(0, i - t_nails - 2) ** 1.5, "rot": -12 * max(0, i - t_nails - 2)}),
           L("s16_motor", motor, (-90, -140, 90, 240), z=-120, at=(380, -480),
             mo=lambda i: {"dx": 70 * max(0, i - t_eng), "dy": 6 * max(0, i - t_eng) ** 1.5, "rot": 14 * max(0, i - t_eng)})]
    r = rig(0, 100, 1.0, focus=0, ap=1.8, seed=16)
    r.push_in(c.f0, c.f1, by=1.4, x=0, y=180)
    return Plan(lay, r, "insert, hands lashing", "INS", "push 1.4x on the lashing; hammer through the foreground", "peru",
                bg=R.rgb("#efd9b4"), enter=zoom_whip("in", frames=4), enter_note="zoom-whip in 4f",
                keys=[c.u(0.15), t_nails + 4, t_eng + 4], beats=[c.f0, t_nails, t_eng],
                change="'No engine' pictured: a small outboard motor is shoved off the dock; punch-in -> push (no shock)")


def S17(c):
    yh = ycu(0.38)
    L_ = 1300
    deck_y = 260 - 0.09 * L_ * 1.25
    s = 92
    spots = [-380, -170, 30, 230, 430]
    kinds = ["extra", "wiry", "extra", "extra", "big"]
    hats = ["straw", None, "bowler", "bandana", None]
    lands = [int(c.f0 + 4 + (k + 0.7) / 5.3 * (c.n - 8)) for k in range(5)]
    lay = [L("s17_far", harbour_back(yh, 17), BIG, z=600, ppu=0.5),
           L("s17_dock", poly(rect(-1500, 260, -620, 1500), "#cdb998", 6) + ticks(-1450, 280, -640, 1400, 30, 60, 0, seed=17), BIG, z=0)]

    def raft_dy(i):
        return sum(bob(i, t, 28 if k < 4 else 70, decay=7) for k, t in enumerate(lands))
    lay.append(L("s17_raft", F.raft_side(150, 260, L_), (-560, -1000, 860, 400), z=0, mo=lambda i: {"dy": raft_dy(i)}))
    thor = F.figure("captain", 640, deck_y, s, "cheerful", view="l", arms=("wave", "down"))
    lay.append(L("s17_thor", thor, (450, -600, 850, 300), z=-2, mo=lambda i: {"dy": raft_dy(i)}))
    for k in range(5):
        kw = {"hat": hats[k]} if kinds[k] == "extra" else {}
        b = F.figure(kinds[k], 0, 0, s, "cheerful", view="r", arms=("up", "up"), legs="run", **kw)
        t, x1 = lands[k], spots[k]

        def mo(i, t=t, x1=x1):
            u = c.lin(i, t - 7, t)
            return {"dx": -800 + (x1 + 800) * u, "dy": (260 + (deck_y - 260) * u) - 260 * math.sin(math.pi * u) + (raft_dy(i) if i >= t else 0)}
        lay.append(L(f"s17_c{k}", b, (-200, -600, 200, 60), z=-1, mo=mo))
        hs_, nk_, th_, _, _, LL_, _, _ = F.BUILD[kinds[k]]
        top = deck_y - s * (LL_ + th_ + nk_ + 0.95 * hs_) - (0.25 * s if kinds[k] == "extra" else 0)
        lay.append(count_layer("s17", x1, top - 55, k + 1, t, z=-40, size=56))
    lay.append(L("s17_splash", F.splash(450, 250, 220), (150, -50, 750, 400), z=-50, show=(lands[4], lands[4] + 10)))
    lay.append(L("s17_fg", R.tube([(-900, 1300), (-500, 820), (-300, 700)], 70, T1, 6), BIG, z=-320))
    r = rig(-260, -150, 1.05, focus=0, ap=0.5, seed=17)
    r.move(c.f0, c.f1, "linear", x=260)
    return Plan(lay, r, "medium wide, crew boards", "MW", "truck right with them; count 1-5", "peru", bg=R.rgb("#efd9b4"),
                enter=blur_whip("right", frames=5), enter_note="blur-whip right 5f", keys=[c.u(0.3), lands[4] + 3],
                beats=[c.f0] + lands)


def S18(c):
    land = c.w("parrot")
    u = 760
    cy = EY_CU + 0.04 * u
    A = F.head_captain(0, cy, u, "neutral", "front")
    B = F.head_captain(0, cy, u, "side_up", "front", look=(0.6, -1.0))
    crown = (40, cy - 0.53 * u)
    lay = [harbour_blur_bg(), L("s18_body", shoulders(0, cy + 0.6 * u, 1400, 700), BIG, z=20),
           *keyed("s18_thor", [(A, c.f0), (B, land + 1)], z=0, box=BIG),
           L("s18_parA", F.parrot(0, 0, 300, wings="up", look=(0.2, 0.6)), (-260, -400, 260, 120), z=-10, at=crown,
             show=(c.f0, land), mo=lambda i: {"dy": -600 * (1 - c.ease(c.lin(i, c.f0, land)))}),
           L("s18_parB", F.parrot(0, 0, 300, wings="folded", look=(0, 0.4)), (-200, -400, 200, 120), z=-10, at=crown,
             show=(land, 10 ** 9), mo=lambda i: {"sy": snap(i, land, 0.85, 1.0)}),
           L("s18_feather", F.feather(0, 0, 70, 20), (-60, -60, 60, 60), z=-60, at=(150, crown[1] - 40), show=(land + 2, 10 ** 9),
             mo=lambda i: {"dy": 9 * (i - land), "dx": 40 * math.sin((i - land) * 0.3), "rot": 25 * math.sin((i - land) * 0.3)})]
    r = rig(0, -60, 1.0, focus=0, ap=2.4, seed=18)
    r.push_rate(c.f0, c.f1, per_second=0.14)
    return Plan(lay, r, "CU, parrot lands", "CU", "slow push + drift", "peru", bg=R.rgb("#efd9b4"),
                enter=zoom_whip("in", frames=4), enter_note="zoom-whip in 4f", keys=[c.u(0.3), land + 3], beats=[c.f0, land],
                change="punch-in -> slow push: no shock beat; the landing itself is the snap")


def S19(c):
    yh = ycu(0.42)
    t_day, t_go = c.w("day"), c.w("go")
    taut = stroke([(-170, -150), (55, 105)], 5)
    slack = stroke([(-170, -150), (-120, -40), (-60, 60)], 5) + stroke([(10, 70), (55, 105)], 5) + F.splash(-40, 70, 60)
    lay = [L("s19_far", clouds(yh, 19) + stroke([(-1300, yh - 10), (-700, yh - 80), (-300, yh - 30)], 6) +
             poly([(-1300, yh), (-1300, yh - 100), (-700, yh - 80), (-300, yh)], "#c9cdb8", 4), BIG, z=700, ppu=0.5),
           L("s19_sea", sea(yh, "#a9b2bd", n=50, seed=19), BIG, z=300, ppu=0.6),
           L("s19_tug", F.tug(0, 0, 280), (-200, -320, 200, 60), z=150, at=(-300, -110),
             mo=lambda i: {"dx": -700 * c.ease(c.lin(i, t_go + 2, c.f1 + 12)), "rot": -4 * c.lin(i, t_go, c.f1)}),
           *keyed("s19_rope", [(taut, c.f0), (slack, t_go)], z=60, box=BIG,
                  mo=None),
           L("s19_raft", F.raft_side(260, 140, 520) + F.figure("captain", 330, 81, 26, "neutral", view="l"), (-20, -400, 540, 200), z=0),
           L("s19_day", text(0, 0, "DAY 1", 200, ACCENT), (-350, -200, 350, 80), z=-40, at=(0, -620), show=(t_day, 10 ** 9),
             mo=lambda i: {"s": snap(i, t_day, 1.4, 1.0)}),
           L("s19_fg", F.gull(380, -820, 140, 1) + poly(rect(-1300, 760, 1300, 1500), "#97a1ae", 6), BIG, z=-300)]
    r = rig(0, 0, 1.0, focus=0, ap=0.5, seed=19)
    r.drift(c.f0, c.f1, dx=-50, by=1.04)
    return Plan(lay, r, "wide, tug lets go", "WS", "slow drift as the tug leaves frame", "day", bg=R.rgb("#e6eaee"),
                enter=blur_whip("right", frames=5), enter_note="blur-whip right 5f", keys=[c.u(0.2), t_go + 5], beats=[c.f0, t_day, t_go])


def S20(c):
    yh = ycu(0.38)
    t_back = c.w("back")
    coast = poly([(-500, 0), (-300, -70), (-100, -40), (150, -110), (400, -30), (500, 0)], "#c9cdb8", 5)
    thor = F.figure("captain", -170, 1250, 330, "neutral", view="back", arms=("down", "down"))
    big = F.figure("big", -620, 1300, 300, "neutral", view="back")
    lay = [L("s20_sky", clouds(yh, 20), BIG, z=900, ppu=0.5),
           L("s20_coast", coast, (-520, -130, 520, 20), z=700, at=(0, yh), mo=lambda i: {"s": 1.0 - 0.45 * c.lin(i, c.f0, c.f1)}),
           L("s20_sea", sea(yh, "#a9b2bd", n=50, seed=20), BIG, z=400, ppu=0.6),
           L("s20_sail", stroke([(-480, -1400), (-430, -200)], 30, T3) + stroke([(560, -1400), (520, -200)], 30, T3) +
             poly(rect(-480, -1400, 560, -880), T1, 6), BIG, z=-100),
           L("s20_thor", thor + big, BIG, z=-150),
           L("s20_wiry", F.figure("wiry", 330, 1250, 300, "gulp", view="l"), BIG, z=-150, mo=lambda i: {"dy": bob(i, t_back, 14, decay=6)})]
    r = rig(0, 120, 1.25, focus=-150, ap=1.8, seed=20)
    r.pull_out(c.f0, c.f1, zoom=1.0, x=0, y=60)
    r.focus_pull(c.f0 + 2, c.u(0.7), to_z=700)
    return Plan(lay, r, "over the shoulder (three backs)", "OTS", "pull-out 1.25 -> 1.0; focus shoulders -> coast", "day",
                bg=R.rgb("#e6eaee"), enter_note="cut", keys=[c.u(0.2), t_back + 3], beats=[c.f0, t_back],
                change="the mast legs and sail edge frame the coast (frame inside the frame)")


def S21(c):
    stages = [0.25, 0.4, 0.55, 0.7]
    lay = [L("s21_bg", sea(ycu(0.3), "#aab3bf", n=20, seed=21), BIG, z=600, ppu=0.5)]
    for k, wv in enumerate(stages):
        a, b = c.u(k / 4), c.u((k + 1) / 4) if k < 3 else 10 ** 9
        lay.append(L(f"s21_logs{k}", F.log_ends(0, 0, 250, 3, 1.02, wet=wv), (-850, -300, 850, 300), z=0, show=(a, b)))
    lay.append(L("s21_water", poly(rect(-1300, 0, 1300, 1400), "#8e99a8", 6, op=0.9) + ripple_field(-1200, 20, 1200, 1200, 25, 100, col=WHITE, seed=21),
                 BIG, z=-80, at=(0, 180), mo=lambda i: {"dy": -110 * c.lin(i, c.f0, c.f1) + 12 * math.sin(i * 0.5)}))
    lay.append(L("s21_bub", "".join(stroke(ell(x, y, 14, 14), 4, WHITE, closed=True) for x, y in ((-30, 0), (20, -70), (-10, -150), (35, -220))),
                 (-60, -250, 60, 30), z=-40, at=(0, 120), mo=lambda i: {"dy": -((i - c.f0) * 9 % 200)}))
    r = rig(0, 30, 1.0, focus=0, ap=1.4, seed=21)
    r.push_in(c.f0, c.f1, by=1.2, x=0, y=60)
    return Plan(lay, r, "insert, water level (wet log ends)", "INS", "slow push 1.2x", "day", bg=R.rgb("#e6eaee"),
                enter=blur_whip("down", frames=5), enter_note="blur-whip down 5f", keys=[c.u(0.1), c.u(0.9)],
                beats=[c.f0, c.u(0.25), c.u(0.5), c.u(0.75)])


def S22(c):
    t_s = c.w("sinks")
    s = 155
    fy = 560
    A = (F.figure("big", -230, fy, s, "worried", view="r", look=(0.2, 1.0)) +
         F.figure("wiry", 230, fy, s, "worried", view="l", look=(-0.2, 1.0)))
    B = (F.figure("big", -230, fy, s, "worried", view="r", look=(1.0, -0.2), arms=("hip", "down")) +
         F.figure("wiry", 230, fy, s, "gulp", view="l", look=(-1.0, -0.2), legs="lift", arms=("out", "down")))
    deck = poly(rect(-1300, 480, 1300, 1500), T1, 6) + ticks(-1200, 500, 1200, 1400, 30, 120, 0, seed=22)
    water = poly(rect(-1300, 520, 1300, 640), "#a6b2c2", 4, op=0.85) + ripple_field(-1200, 530, 1200, 630, 16, 80, col=WHITE, seed=22)
    lay = [L("s22_sea", sea(-330, "#aab3bf", n=40, seed=22) + clouds(-330, 22), BIG, z=600, ppu=0.5),
           L("s22_deck", deck, BIG, z=10), *keyed("s22_pair", [(A, c.f0), (B, t_s)], z=0, box=BIG),
           L("s22_water", water, BIG, z=-10, mo=lambda i: {"dx": 120 * math.sin((i - c.f0) * 0.15)}),
           L("s22_fg", stroke([(-700, -1400), (-560, 1400)], 60, T3), BIG, z=-320)]
    r = rig(0, 640, 1.25, focus=0, ap=1.6, seed=22)
    r.move(c.f0, c.u(0.7), "inout", y=40)
    r.push_rate(c.f0, c.f1, per_second=0.1)
    return Plan(lay, r, "medium two-shot reaction", "MS", "tilt up feet -> faces; small push", "day", bg=R.rgb("#e6eaee"),
                enter_note="cut", keys=[c.u(0.15), t_s + 3], beats=[c.f0, c.u(0.5), t_s])


def S23(c):
    t_off = c.w("off")
    log = poly(rect(-1300, 120, 1300, 1500), T1, 7) + ticks(-1200, 160, 1200, 1300, 60, 90, 0, seed=23)
    arms = R.tube([(-800, 1300), (-200, 230)], 140, T2, 6) + R.tube([(800, 1300), (230, 60)], 140, T2, 6)
    hands = F.hand(-190, 230, 95) + F.hand(230, 60, 95)
    knife = poly([(230, 40), (520, -140), (540, -110), (250, 80)], WHITE, 5) + poly([(170, 70), (240, 30), (260, 70), (190, 110)], T3, 5)
    glint = stroke([(520, -200), (520, -60)], 6, ACCENT) + stroke([(450, -130), (590, -130)], 6, ACCENT)
    chunk = blob([(-90, -60), (90, -70), (110, 50), (-80, 60)], T3, 6)
    drips = "".join(blob(ell(x, y, 10, 16), "#a6b2c2", 3) for x, y in ((-40, 110), (30, 170), (-10, 250)))
    lay = [L("s23_bg", sea(-500, "#aab3bf", n=30, seed=23), BIG, z=600, ppu=0.5), L("s23_log", log, BIG, z=10),
           L("s23_chunk", chunk, (-130, -100, 130, 100), z=0, at=(-160, 160),
             mo=lambda i: {"dy": -220 * c.ease(c.lin(i, t_off, t_off + 6)), "rot": -14 * c.lin(i, t_off, t_off + 6)}),
           L("s23_drips", drips, (-80, 80, 80, 280), z=-1, at=(-160, -60), show=(t_off + 3, 10 ** 9), mo=lambda i: {"dy": 8 * (i - t_off) % 120}),
           L("s23_arms", arms + hands, BIG, z=-20),
           L("s23_knife", knife, (150, -170, 560, 130), z=-25, mo=lambda i: {"dx": 120 * c.ease(c.lin(i, t_off, t_off + 5)), "dy": -60 * c.ease(c.lin(i, t_off, t_off + 5))}),
           L("s23_glint", glint, (440, -210, 600, -50), z=-26, show=(c.u(0.3), c.u(0.3) + 8), mo=lambda i: {"s": 0.5 + 0.1 * (i - c.u(0.3))})]
    r = rig(0, 0, 1.0, focus=-25, ap=2.0, seed=23)
    r.push_in(c.f0, c.f1, by=1.3, x=150, y=0)
    return Plan(lay, r, "CU on hands + knife", "CU-H", "push 1.3x; focus on the blade", "day", bg=R.rgb("#e6eaee"),
                enter=zoom_whip("in", frames=4), enter_note="zoom-whip in 4f", keys=[c.u(0.2), t_off + 6], beats=[c.f0, c.u(0.3), t_off])


def S24(c):
    surf_y = -760
    face = (F.head_big(-420, surf_y - 230, 380, "worried", "front", look=(0.3, 1)) + F.head_wiry(400, surf_y - 240, 400, "gulp", "front", look=(-0.3, 1)) +
            F.head_extra(-800, surf_y - 200, 330, "worried", hat="straw", look=(0.5, 1)) + F.head_captain(0, surf_y - 260, 520, "worried", "front", look=(0, 1)))
    surface = (group(face, 0, 0, 0, sy=0.85) + poly(rect(-1300, -2000, 1300, surf_y), "#c9d3de", 0, line=False, op=0.55) +
               stroke([(x, surf_y + 15 * math.sin(x / 60)) for x in range(-1300, 1300, 40)], 7, WHITE))
    shafts = "".join(poly([(x, surf_y), (x + 120, surf_y), (x + 380, 2500), (x + 200, 2500)], WHITE, 0, line=False, op=0.18) for x in (-500, -50, 350))
    bubbles = "".join(stroke(ell(x, y, r, r), 4, WHITE, closed=True) for x, y, r in ((-20, -80, 14), (25, -160, 10), (-10, -250, 8), (15, -330, 6)))
    chunk = blob([(-80, -50), (80, -60), (95, 45), (-70, 55)], ACCENT, 6) + bubbles

    def fall(i):
        u = c.lin(i, c.f0, c.f1)
        return -620 + 1900 * u ** 1.4
    lay = [L("s24_surf", surface, (-1300, -2000, 1300, -600), z=150, ppu=0.6),
           L("s24_shafts", shafts, (-1300, -800, 1300, 2600), z=100, ppu=0.5),
           L("s24_chunk", chunk, (-120, -360, 120, 80), z=-40, mo=lambda i: {"dy": fall(i), "rot": 20 * math.sin(i * 0.2)}),
           L("s24_motes", ticks(-1200, -900, 1200, 2600, 80, 10, 90, col=WHITE, seed=24, op=0.6), (-1300, -1000, 1300, 2700), z=-250, ppu=0.6)]
    r = rig(0, -560, 1.0, focus=-40, ap=1.6, seed=24)
    r.move(c.f0, c.f1, "in", y=1000)
    return Plan(lay, r, "underwater, looking up then down", "UW", "follow the chunk down; surface recedes", "day",
                bg=R.rgb("#6f7c8e"), enter=blur_whip("down", frames=5), enter_note="blur-whip down 5f (follows the drop)",
                keys=[c.f0 + 3, c.u(0.7)], beats=[c.f0, c.u(0.5)],
                change="v2: the crew’s faces crowd the raft edge above the surface, watching it go")


def S25(c):
    t_sap = c.w("sap")
    t_wet = c.w("wet", end=True)
    t_out = c.w("outside")
    t_in = c.w("inside")
    sec = lambda ring: (blob(ell(0, 0, 440, 430), ring, 8) + blob(ell(0, 0, 300, 292), "#f3cf86", 7, col=ACCENT) +
                        "".join(stroke(ell(0, 0, r, r * 0.97, n=30), 3, closed=True, passes=1, op=0.5) for r in (80, 160, 230, 370)))
    lay = [*keyed("s25_sec", [(sec(T1), c.f0), (sec(T3), t_out)], z=0, box=(-480, -480, 480, 480)),
           L("s25_wet", text(0, -520, "wet", 80, T4, outline=None), (-200, -620, 200, -440), z=-5, at=(0, -80), show=(t_wet, 10 ** 9)),
           L("s25_dry", text(0, 200, "dry", 80, LINE, outline=None), (-200, 120, 200, 240), z=-5, at=(0, -80), show=(t_in, 10 ** 9))]
    for l_ in lay[:2]:
        l_.at = (0, -80)
    for k in range(8):
        a = k / 8 * 2 * math.pi

        def mo(i, a=a):
            r = 660 - 360 * c.ease(c.lin(i, c.f0, t_wet))
            return {"dx": r * math.cos(a), "dy": -80 + r * math.sin(a), "rot": math.degrees(a) + 180}
        lay.append(L(f"s25_arr{k}", arrow(-90, 0, 40, 0, "#7d9cc4", 12, 40), (-110, -40, 60, 40), z=-10, mo=mo))
    star = poly([(0, -120), (25, -25), (120, 0), (25, 25), (0, 120), (-25, 25), (-120, 0), (-25, -25)], WHITE, 5)
    lay.append(L("s25_star", star, (-140, -140, 140, 140), z=-20, at=(60, -140), show=(t_sap, 10 ** 9),
                 mo=lambda i: {"s": snap(i, t_sap, 0.2, 1.0) * (1 + 0.08 * math.sin((i - t_sap) * 0.8)), "rot": 4 * (i - t_sap)}))
    r = rig(0, -80, 1.0, focus=0, ap=0.6, seed=25)
    r.push_in(c.f0, c.f1, by=1.6, x=0, y=-100)
    return Plan(lay, r, "insert, log cross-section", "INS", "push 1.6x into the core; glint", "day", bg=R.rgb(PAPER),
                enter=zoom_whip("in", frames=4), enter_note="zoom-whip in 4f", keys=[c.u(0.2), t_sap + 4],
                beats=[c.f0, t_out, t_wet, t_sap, t_in])


def S26(c):
    trig = c.u(0.45)
    u = 820
    cy = EY_CU + 0.04 * u
    A = shoulders(0, cy + 0.6 * u - 40, 1500, 700) + F.head_captain(0, cy, u, "relief", "front")
    B = shoulders(0, cy + 0.6 * u + 30, 1500, 700) + F.head_captain(0, cy, u, "grin", "front")
    glint = poly([(0, -90), (18, -18), (90, 0), (18, 18), (0, 90), (-18, 18), (-90, 0), (-18, -18)], WHITE, 4)
    tooth = (0.2 * 0.08 * u + 0.12 * 0.2 * u, cy + 0.47 * u)
    lay = [L("s26_sky", sea(-200, "#aab3bf", n=20, seed=26) + clouds(-200, 26), BIG, z=600, ppu=0.5),
           L("s26_sun", sun(0, cy - 120, 330), BIG, z=500, ppu=0.5),
           *keyed("s26_thor", [(A, c.f0), (B, trig)], z=0, box=BIG),
           L("s26_parrot", F.parrot(0, 0, 260, fill=T2), (-200, -340, 200, 120), z=-30, at=(470, cy + 0.62 * u),
             mo=lambda i: {"rot": 8 * math.sin((i - c.f0) * 0.5)}),
           L("s26_glint", glint, (-100, -100, 100, 100), z=-40, at=tooth, show=(trig + 2, trig + 12),
             mo=lambda i: {"s": snap(i, trig + 2, 0.2, 1.0), "rot": 5 * (i - trig)})]
    r = rig(0, -40, 1.0, focus=0, ap=2.6, seed=26)
    r.push_in(c.f0, c.f1, by=1.12, x=0, y=-20)
    return Plan(lay, r, "CU frontal, sun halo", "CU", "small push; glint on the tooth", "day", bg=R.rgb("#e6eaee"),
                enter_note="cut", keys=[c.u(0.2), trig + 4], beats=[c.f0, trig],
                change="halo for act 2 (sun behind his head); the parrot on his shoulder nods along (secondary element)")


def S27(c):
    """Imagined close-up: the expert's own string (from S14) holds when he tugs it; his puzzled face soft behind."""
    t1, t2 = c.w("not"), c.w("snap")
    u = 620
    cy = ycu(0.34)
    head = expert_head_body(u, cy, "worried")

    def hands(d):
        b = F.hand(-200 - d, 300, 80) + F.hand(200 + d, 300, 80) + stroke([(-200 - d, 300), (200 + d, 300)], 9, ACCENT, passes=1)
        if d:
            b += "".join(stroke([(x, 270), (x + 8, 250)], 5, passes=1) + stroke([(x, 330), (x + 8, 350)], 5, passes=1) for x in (-80, 0, 80))
        return b
    vign = f'<path d="M-560,-980 H560 V980 H-560 Z M0,-880 A520,880 0 1,0 0.1,-880 Z" fill="{WHITE}" fill-rule="evenodd" opacity="0.75"/>'
    lay = [hall_bg(), L("s27_head", head, BIG, z=260),
           *keyed("s27_hands", [(hands(0), c.f0), (hands(40), t1), (hands(0), t1 + 5), (hands(45), t2), (hands(0), t2 + 6)], z=-30, box=BIG),
           L("s27_vign", vign, (-560, -980, 560, 980), z=0, fixed=True, mo=lambda i: {"dx": 540, "dy": 960})]
    r = rig(0, 60, 1.0, focus=-30, ap=3.0, seed=270)
    r.push_in(c.f0, c.f1, by=1.15, x=0, y=200)
    return Plan(lay, r, "MCU imagined: the string holds", "MCU", "small push; focus on the string, his puzzled face soft behind", "hall",
                bg=R.rgb("#d3d8d0"), enter=zoom_whip("out", frames=4), enter_note="zoom-whip out 4f into the imagined vignette",
                keys=[c.u(0.15), t2 + 3], beats=[c.f0, t1, t2],
                change="new shot (line 12 rewrite); framed MCU so it is not a second close-up after S26")


def S27b(c):
    t_dig, t_soft = c.w("swallows"), c.u(0.75)
    wood = poly(rect(-1300, -1500, 1300, 1500), T1, 7, line=False) + ticks(-1200, -1400, 1200, 1400, 90, 120, -35, seed=27)
    t_ropes, t_snap = c.f0 + 2, c.u(0.35)
    ridge = lambda h: (R.tube([(-1200, 1000 - 110 + h), (1200, -1000 - 110 + h)], 60, "#f0e9d8", 5) +
                       R.tube([(-1200, 1000 + 110 - h), (1200, -1000 + 110 - h)], 60, "#f0e9d8", 5))
    rope_near = R.tube([(-1200, 1000), (0, 0)], 150, ACCENT, 7) + "".join(stroke([(x, -x * 0.833 - 60), (x + 50, -(x + 50) * 0.833 + 60)], 5, passes=1) for x in range(-1150, 0, 90))
    rope_far = R.tube([(0, 0), (1200, -1000)], 150, ACCENT, 7) + "".join(stroke([(x, -x * 0.833 - 60), (x + 50, -(x + 50) * 0.833 + 60)], 5, passes=1) for x in range(0, 1150, 90))
    strain = "".join(stroke([(x - 30, -x * 0.833 - 130), (x + 30, -x * 0.833 - 170)], 6, LINE, passes=1) +
                     stroke([(x - 30, -x * 0.833 + 130), (x + 30, -x * 0.833 + 170)], 6, LINE, passes=1) for x in (-300, 0, 300))
    lay = [L("s27_wood", wood, BIG, z=60, ppu=0.6),
           *keyed("s27_ridge", [(ridge(0), c.f0), (ridge(-25), t_dig), (ridge(-45), t_soft)], z=40, box=BIG),
           L("s27_rope_far", rope_far, BIG, z=60, mo=lambda i: {"dy": snap(i, t_dig, 0, 18)}),
           L("s27_rope_near", rope_near, BIG, z=-60, mo=lambda i: {"dy": snap(i, t_dig, 0, 18)}),
           L("s27_strain", strain, BIG, z=-61, show=(t_ropes, t_snap + 3))]
    r = rig(0, 0, 1.0, focus=-60, ap=4.0, seed=27)
    r.push_in(c.f0, c.f1, by=1.15, x=0, y=0)
    r.focus_pull(c.f0 + 4, c.f1 - 4, to_z=60)
    return Plan(lay, r, "ECU insert, the rope swallowed by its groove", "ECU", "focus pull along the rope; slow push", "day", bg=R.rgb("#e6eaee"),
                enter=zoom_whip("in", frames=4), enter_note="zoom-whip in 4f", keys=[c.u(0.15), t_dig + 3, t_soft + 3],
                beats=[c.f0, t_ropes, t_snap + 3, t_dig, t_soft])


def S28(c):
    trig = c.w("guards")
    u = 560
    cy = ycu(0.47) + 0.08 * u
    bubble = blob(ell(0, cy + 120, 560, 700), WHITE, 9) + "".join(blob(ell(x, y, r, r), WHITE, 6) for x, y, r in ((-380, 960, 60), (-300, 820, 40)))
    A = expert_head_body(u, cy, "pursed")
    B = expert_head_body(u, cy, "deflated", nez="off", pipe="droop")
    lay = [L("s28_sea", sea(-400, "#aab3bf", n=40, seed=28) + clouds(-400, 28), BIG, z=600, ppu=0.5),
           L("s28_bubble", bubble, BIG, z=10),
           *keyed("s28_exp", [(R.clipped(ell(0, cy + 120, 550, 690), A), c.f0), (R.clipped(ell(0, cy + 120, 550, 690), B), trig)], z=0, box=BIG),
           L("s28_thor", F.head_captain(420, -820, 700, "smug", "l"), BIG, z=-320)]
    r = rig(0, 40, 1.0, focus=0, ap=2.2, seed=28)
    r.push_rate(c.f0, trig, per_second=0.1)
    r.punch_in(trig, by=1.2, frames=1, at=(0, cy))
    return Plan(lay, r, "CU reaction, imagined expert", "CU", "creep; 1-frame punch-in on 'guards'", "day", bg=R.rgb("#e6eaee"),
                enter_note="cut", keys=[c.u(0.2), trig + 3], beats=[c.f0, trig],
                change="Thor's smug head as a blurred foreground framer above the bubble: Thor has the status here")


def S29(c):
    lay = [L("s29_water", sea(-1500, "#b5bcc6", n=120, seed=29), BIG, z=250, ppu=0.6),
           L("s29_raft", F.raft_top(0, 0, 260, 370, figures=((-0.1, 0.25), (0.15, 0.3), (0.2, -0.3))), (-180, -260, 180, 260), z=0, ppu=1.2)]
    for k in range(3):
        def mo(i, k=k):
            a = k * 2 * math.pi / 3 + (i - c.f0) / 24 * math.radians(55)
            return {"dx": 430 * math.cos(a), "dy": 430 * math.sin(a), "rot": math.degrees(a) + 90}
        b = F.fin(0, 0, 90, 1) + "".join(stroke([(-60 - 50 * q, 20 + 25 * q), (-150 - 50 * q, 50 + 35 * q)], 4, WHITE, passes=1) for q in range(2)) + \
            "".join(stroke([(-60 - 50 * q, -20 - 25 * q), (-150 - 50 * q, -50 - 35 * q)], 4, WHITE, passes=1) for q in range(2))
        lay.append(L(f"s29_fin{k}", b, (-300, -120, 80, 120), z=-5, mo=mo))
    r = rig(0, 0, 1.0, focus=0, ap=0.6, seed=29)
    r.push_in(c.f0, c.f1, by=1.3)
    r.move(c.f0, c.f1, "linear", roll=-14)
    return Plan(lay, r, "high angle, fins circle", "HA", "slow frame rotation -14 deg + push 1.3x", "day", bg=R.rgb("#b5bcc6"),
                enter=blur_whip("up", frames=5), enter_note="blur-whip up 5f", keys=[c.u(0.5)], beats=[c.f0])


def S30(c):
    t_tail = c.w("tail")
    s = 205
    fy = feet_for("big", EY_MS + 0.04 * s, s, "wide")
    A = F.figure("big", -150, fy, s, "strain", view="r", arms=("haul", "haul"), legs="wide", info=(ia := {}))
    B = F.figure("big", -150, fy, s, "cheerful", view="r", arms=("out", "hip"), legs="wide")
    hand = ia["hand_r"]
    wiryB = F.figure("wiry", 430, fy + 40, 150, "startled", view="l", arms=("out", "up"), legs="run", rot=-10)
    sail = poly([(-700, -1300), (700, -1300), (760, -300), (-760, -300)], T1, 7) + stroke([(0, -1400), (0, 1400)], 26, T3)
    lay = [L("s30_sky", clouds(300, 30) + sail, BIG, z=500, ppu=0.5),
           L("s30_deck", poly(rect(-1300, fy - 30, 1300, 1500), T1, 6) + ticks(-1200, fy, 1200, 1400, 20, 100, 0, seed=30), BIG, z=20),
           *keyed("s30_big", [(A, c.f0), (B, t_tail)], z=0, box=BIG),
           L("s30_wiry", wiryB, BIG, z=5, show=(t_tail, 10 ** 9), mo=lambda i: {"dx": 60 * c.ease(c.lin(i, t_tail, t_tail + 6))}),
           L("s30_sharkA", F.shark(0, 0, 520, rot=-75), (-300, -300, 300, 300), z=-5, at=(hand[0] + 60, hand[1] + 230), show=(c.f0, t_tail),
             mo=lambda i: {"dy": -160 * c.lin(i, c.f0, t_tail), "rot": 6 * math.sin(i * 0.6)}),
           L("s30_sharkB", F.shark(0, 0, 560, rot=0), (-350, -200, 350, 200), z=-5, at=(250, fy - 50), show=(t_tail, 10 ** 9),
             mo=lambda i: {"sy": snap(i, t_tail, 0.7, 1.0)}),
           L("s30_fg", poly(rect(-1300, 780, 1300, 1500), "#97a1ae", 6) + F.splash(-200, 790, 200), BIG, z=-250)]
    r = rig(0, -60, 1.0, focus=0, ap=1.2, seed=30, roll=-3)
    r.push_rate(c.f0, t_tail, per_second=0.12)
    r.punch_in(t_tail, by=1.35, frames=1, at=(330, fy - 60))
    return Plan(lay, r, "medium action, low angle", "MS", "low angle; 1-frame punch-in on the shark's shocked face at 'tail'", "day",
                bg=R.rgb("#e6eaee"), enter=blur_whip("down", frames=5), enter_note="blur-whip down 5f",
                keys=[c.u(0.4), t_tail + 3], beats=[c.f0, c.u(0.5), t_tail])


def S31(c):
    t_deck = c.w("deck")
    s = 190
    fy = feet_for("wiry", EY_MS + 0.04 * s, s)
    info = {}
    cookA = F.figure("wiry", 220, fy, s, "startled", view="l", arms=("fwd", "fwd"), info=info)
    cookB = F.figure("wiry", 220, fy, s, "delight", view="l", arms=("fwd", "up"))
    face = info["head"]
    pan = (info["hand_l"][0] - 60, info["hand_l"][1])
    hit, drop = c.u(0.45), c.u(0.65)

    def fish_pt(i):
        if i < hit:
            u = c.lin(i, c.f0, hit)
            return (-780 + (face[0] + 780) * u, 560 + (face[1] - 560) * u - 600 * math.sin(math.pi * u)), -60 + 80 * u
        u = c.lin(i, hit, drop)
        return (face[0] + (pan[0] - face[0]) * u, face[1] + (pan[1] - 20 - face[1]) * u ** 2), 90 * u
    sky = sun(-500, ycu(0.43), 140) + "".join(poly([(x, ycu(0.43)), (x + 40, ycu(0.43)), (x + 600, 1500), (x + 500, 1500)], T3, 0, line=False, op=0.2) for x in (-600, -200))
    pan_s = blob(ell(0, 0, 120, 40), T4, 5) + stroke([(-110, 0), (-300, 30)], 14)
    lay = [L("s31_sky", sea(ycu(0.43), "#c4b9c0", n=40, seed=31) + sky, BIG, z=600, ppu=0.5),
           L("s31_bgfish", F.flying_fish(-300, -250, 80, -20) + F.flying_fish(250, -420, 70, 15), (-450, -550, 400, -150), z=300,
             mo=lambda i: {"dx": 18 * (i - c.f0)}),
           L("s31_deck", poly(rect(-1300, fy - 20, 1300, 1500), T1, 6), BIG, z=20),
           *keyed("s31_cook", [(cookA, c.f0), (cookB, t_deck)], z=0, box=BIG),
           L("s31_pan", pan_s, (-320, -60, 140, 60), z=-5, at=pan),
           L("s31_fish", F.flying_fish(0, 0, 110), (-90, -80, 70, 30), z=-10,
             show=(c.f0, drop + 1), mo=lambda i: {"dx": fish_pt(i)[0][0], "dy": fish_pt(i)[0][1], "rot": fish_pt(i)[1]}),
           L("s31_fishpan", F.flying_fish(0, 0, 100, 5), (-90, -80, 70, 30), z=-6, at=(pan[0], pan[1] - 20), show=(drop + 1, 10 ** 9)),
           L("s31_steam", "".join(stroke([(x, 0), (x + 20, -60), (x - 10, -120)], 5, WHITE, passes=1) for x in (-40, 0, 40)),
             (-70, -140, 80, 10), z=-12, at=(pan[0], pan[1] - 50), show=(drop + 3, 10 ** 9), mo=lambda i: {"dy": -3 * (i - drop) % 40}),
           L("s31_smack", text(0, 0, "SMACK", 90, WHITE, rot=-12), (-250, -100, 250, 60), z=-15, at=(face[0] - 220, face[1] - 120),
             show=(hit, hit + 8))]

    def cam_mo(f):
        return fish_pt(f)[0]
    r = rig(-300, 200, 0.92, focus=0, ap=0.6, seed=31)
    r.move(c.f0, hit, "inout", x=face[0] - 60, y=face[1] + 120, zoom=1.1)
    r.move(hit, c.f1, "inout", x=pan[0], y=pan[1] - 100, zoom=1.45)
    return Plan(lay, r, "wide -> MCU, one tracking move (dawn)", "WS>MCU", "track the fish from the sea to the pan", "dawn",
                bg=R.rgb("#ecd9d8"), enter=blur_whip("right", frames=5), enter_note="blur-whip right 5f",
                keys=[c.u(0.2), hit + 1, t_deck + 3], beats=[c.f0, hit, drop, t_deck],
                change="medium -> wide-to-MCU tracking shot, so it is not a second medium after S30")


def storm_waves(seed=0):
    return (poly([(-1400, 400)] + [(x, 100 - 300 * abs(math.sin(x / 380 + seed))) for x in range(-1400, 1500, 100)] + [(1400, 1500), (-1400, 1500)], "#3f485a", 6) +
            ripple_field(-1300, 200, 1300, 1400, 30, 120, col="#c9ccd8", seed=seed, op=0.4))


def rain_layer(name, i0):
    streaks = "".join(stroke([(x, y), (x - 40, y + 140)], 4, "#c9ccd8", passes=1, op=0.7)
                      for x, y in [((k * 137) % 2400 - 1200, (k * 291) % 2800 - 1400) for k in range(90)])
    return L(name, streaks, (-1300, -1500, 1300, 1500), z=-300, ppu=0.5, mo=lambda i: {"dy": ((i - i0) * 70) % 280 - 140, "dx": -((i - i0) * 20) % 80})


def S32(c):
    t_storm = c.w("storm")
    raft = F.raft_side(0, 0, 520, logs_fill=T3, sail_fill=T2)
    fork = stroke([(200, -1400), (120, -1000), (220, -900), (80, -500)], 10, WHITE, passes=1)
    lay = [L("s32_far", storm_waves(1.0), BIG, z=500, at=(0, -250), ppu=0.5, mo=lambda i: {"dy": 40 * math.sin(i * 0.12)}),
           L("s32_fork", fork, BIG, z=550, show=(t_storm, t_storm + 2)),
           L("s32_mid", storm_waves(2.2), BIG, z=150, at=(0, 120), mo=lambda i: {"dy": 60 * math.sin(i * 0.15 + 1)}),
           L("s32_raft", raft, (-320, -500, 320, 80), z=0,
             mo=lambda i: {"dx": -180 * c.lin(i, c.f0, c.f1), "dy": -40 + 260 * c.ease(c.lin(i, c.f0, c.f1)), "rot": -16 + 26 * c.lin(i, c.f0, c.f1)}),
           L("s32_near", storm_waves(3.4), BIG, z=-150, at=(0, 600)),
           rain_layer("s32_rain", c.f0),
           L("s32_flash", poly(rect(-560, -980, 560, 980), "#e8e0ff", 0, line=False), (-560, -980, 560, 980), z=0, fixed=True,
             show=(t_storm, t_storm + 1), mo=lambda i: {"dx": 540, "dy": 960, "op": 0.55})]
    r = rig(0, 0, 1.0, focus=0, ap=0.5, seed=32)
    r.move(c.f0, c.u(0.5), "inout", roll=-8)
    r.move(c.u(0.5), c.f1, "inout", roll=5)
    r.push_rate(c.f0, c.f1, per_second=0.15)
    return Plan(lay, r, "wide, storm at night", "WS", "frame rolls with the raft; one-frame lightning", "storm", bg=R.rgb("#2e3446"),
                enter=blur_whip("down", frames=5), enter_note="blur-whip down 5f", keys=[c.u(0.15), t_storm], beats=[c.f0, t_storm])


def S33(c):
    t_takes = c.w("takes")
    t_par = c.w("parrot")
    wave = (poly([(-900, -1500), (900, -1500), (1000, 1500), (-1000, 1500)], "#7d8aa3", 8) +
            stroke([(900, -1500), (980, 0), (1000, 1500)], 30, WHITE) + ripple_field(-800, -1400, 800, 1400, 40, 100, col=WHITE, seed=33, op=0.5))
    lay = [L("s33_bg", storm_waves(4.0), BIG, z=600, ppu=0.5),
           L("s33_mast", poly(rect(-60, -1500, 60, 1500), T3, 7) + "".join(stroke([(-50, y), (50, y + 30)], 5, passes=1) for y in range(-1400, 1400, 260)), BIG, z=10),
           L("s33_parrot", F.parrot(0, 0, 520, wings="up", look=(0.0, 0.0)), (-450, -700, 450, 260), z=0, at=(0, -60), show=(c.f0, t_takes + 3),
             mo=lambda i: {"rot": 6 * math.sin(i * 1.3)}),
           L("s33_feather", F.feather(0, 0, 110, 25), (-80, -80, 80, 80), z=-1, at=(70, -150), show=(t_takes + 5, 10 ** 9)),
           L("s33_wave", wave, (-1100, -1500, 1100, 1500), z=-60, show=(t_takes - 4, t_takes + 10),
             mo=lambda i: {"dx": -2000 + 2800 * c.lin(i, t_takes - 4, t_takes + 10)}),
           rain_layer("s33_rain", c.f0)]
    r = rig(0, -60, 1.0, focus=0, ap=2.0, seed=33)
    r.push_in(t_takes + 5, c.f1, by=1.35, x=70, y=-130)
    return Plan(lay, r, "CU, parrot on the mast", "CU", "hold through the wave wipe; push 1.35x on the feather", "storm",
                bg=R.rgb("#2e3446"), enter_note="cut", keys=[c.u(0.15), t_takes, t_par + 4], beats=[c.f0, t_takes, t_takes + 5],
                change="Thor's grief reaction not boarded inside this shot (no room in 1.4 s): proposed as its own beat")


def S33b(c):
    """Thor's grief in the rain: eyes shut, the green feather in his fist, on the narration pause."""
    u = 600
    cy = ycu(0.40) + 0.04 * u
    thor = shoulders(0, cy + 0.62 * u, 1400, 800, T3) + F.head_captain(0, cy, u, "grief", "front")
    fist = R.tube([(400, 1400), (230, 560)], 150, T3, 6) + F.hand(210, 500, 95) + F.feather(240, 400, 170, -15)
    rain_face = "".join(stroke([(x, cy - 0.2 * u + (x * 7) % 90), (x - 8, cy + 0.1 * u + (x * 7) % 90)], 4, "#c9ccd8", passes=1, op=0.8)
                        for x in range(-220, 240, 70))
    lay = [L("s33b_bg", storm_waves(5.0), BIG, z=600, ppu=0.5),
           L("s33b_thor", thor + rain_face, BIG, z=0),
           L("s33b_fist", fist, BIG, z=-40, mo=lambda i: {"dy": -30 * c.ease(c.lin(i, c.f0, c.f0 + 8))}),
           rain_layer("s33b_rain", c.f0)]
    r = rig(0, -20, 1.0, focus=0, ap=2.4, seed=331)
    r.push_rate(c.f0, c.f1, per_second=0.18)
    return Plan(lay, r, "MCU frontal: Thor's grief", "MCU", "slow push through the pause; no cut on the lightning", "storm",
                bg=R.rgb("#2e3446"), enter_note="cut", keys=[c.f0 + 3, c.f1 - 2], beats=[c.f0, c.f0 + 8],
                change="new shot on the 0.7 s pause; MCU so the fist and feather read, and not a second CU after S33")


def rough_sea(yh, seed):
    return sea(yh, "#8e99a8", n=70, seed=seed) + clouds(yh, seed) + "".join(
        poly([(x - 200, yh + 200), (x, yh + 80), (x + 200, yh + 200)], "#8e99a8", 4) for x in range(-1200, 1300, 400))


def S34(c):
    t_takes = c.w("takes")
    yh = ycu(0.36)
    raft = F.raft_side(0, 0, 1000)
    s = 150
    fy = -0.09 * 1000 * 1.25
    bigA = F.figure("big", 0, 0, s, "shock", view="l", arms=("flail", "flail"), legs="run")
    reach = F.figure("wiry", 0, 0, 130, "shock", view="l", arms=("reach", "reach"), legs="crouch")
    bigB = F.head_big(0, 0, 210, "shock") + F.hand(-150, -40, 50) + F.hand(150, -80, 50) + F.splash(0, 60, 200)
    lay = [L("s34_sea", rough_sea(yh, 34), BIG, z=500, ppu=0.5),
           L("s34_raft", raft, (-560, -1000, 560, 120), z=0, at=(250, 260),
             mo=lambda i: {"dx": 420 * c.ease(c.lin(i, t_takes, c.f1 + 10)), "rot": 3 * math.sin(i * 0.2)}),
           L("s34_reach", reach, (-200, -500, 300, 50), z=-5, at=(-60, 260 + fy),
             mo=lambda i: {"dx": 420 * c.ease(c.lin(i, t_takes, c.f1 + 10))}),
           L("s34_bigA", bigA, (-300, -800, 300, 60), z=-8, at=(-260, 260 + fy), show=(c.f0, t_takes),
             mo=lambda i: {"rot": -25 * c.ease(c.lin(i, c.f0, t_takes)), "dx": -80 * c.lin(i, c.f0, t_takes)}),
           L("s34_bigB", bigB, (-300, -300, 300, 300), z=-8, at=(-330, 330), show=(t_takes, 10 ** 9),
             mo=lambda i: {"dy": bob(i, t_takes, 30, decay=6)}),
           *keyed("s34_wiry", [(F.head_wiry(0, 0, 640, "neutral", "back"), c.f0), (F.head_wiry(0, 0, 640, "shock", "l", look=(-1, 0.3)), t_takes - 2)],
                  z=-260, box=(-450, -420, 450, 420)),
           L("s34_fg", poly(rect(-1300, 650, 1300, 1500), "#7f8a99", 6) + ripple_field(-1200, 660, 1200, 1300, 20, 120, col=WHITE, seed=34), BIG, z=-200)]
    for l_ in lay:
        if l_.name.startswith("s34_wiry"):
            l_.at = (470, -60)
    r = rig(-60, 0, 1.3, focus=0, ap=1.6, seed=34)
    r.pull_out(t_takes, c.f1, zoom=1.0, x=0, y=0)
    return Plan(lay, r, "medium, man overboard", "MS", "whip down with the fall; pull-out 1.3 -> 1.0 as the gap grows", "storm",
                bg=R.rgb("#9aa2ae"), enter=blur_whip("down", frames=5), enter_note="blur-whip down 5f (with the fall)",
                keys=[c.u(0.3), t_takes + 6], beats=[c.f0, c.u(0.25), t_takes - 2, t_takes],
                change="v2: the wiry crewman’s face in the foreground turns as he sees it")


def S35(c):
    yh = ycu(0.36)
    end = c.u(0.75)
    cleat = (520, 80)

    def diver(i):
        u = c.lin(i, c.f0, end)
        x = 380 + (-260 - 380) * u
        y = -60 - 520 * math.sin(math.pi * u) + 520 * u
        return x, y, -20 - 150 * u
    dv = F.figure("wiry", 0, 1.5 * 175, 175, "determined", view="l", arms=("over", "over"), legs="stand")  # hips at the origin
    lay = [L("s35_sea", rough_sea(yh, 35), BIG, z=500, ppu=0.5),
           L("s35_raft", F.raft_side(800, 200, 900), (300, -800, 1300, 320), z=0),
           L("s35_diver", dv, (-320, -700, 320, 360), z=-5, show=(c.f0, end + 1),
             mo=lambda i: {"dx": diver(i)[0], "dy": diver(i)[1], "rot": diver(i)[2]}),
           L("s35_splash", F.splash(-260, 470, 300), BIG, z=-6, show=(end, 10 ** 9)),
           L("s35_fg", poly(rect(-1300, 700, 1300, 1500), "#7f8a99", 6), BIG, z=-200)]
    rope = R.raster("s35_ropeline", stroke([(0, 0), (1000, 0)], 9, ACCENT, passes=1), (-10, -12, 1010, 12), 1.0)

    def dyn(i):
        from toon.core import Placed
        x, y, _ = diver(min(i, end))
        if i > end:
            x, y = -260, 460
        dx, dy = x - cleat[0], y - 200 - cleat[1]
        return [Placed(rope, cleat[0], cleat[1], z=-3, rotation=math.degrees(math.atan2(dy, dx)), scale_x=math.hypot(dx, dy) / 1000)]
    r = rig(300, -60, 1.3, focus=0, ap=0.5, seed=35)
    r.move(c.f0, c.u(0.4), "inout", x=120, y=-220)
    r.move(c.u(0.4), end, "inout", x=-180, y=200)
    return Plan(lay, r, "action wide (tighter), the dive", "WS", "track the arc at 1.3x", "storm", bg=R.rgb("#9aa2ae"), enter_note="cut on action",
                keys=[c.u(0.35), end + 3], beats=[c.f0, c.u(0.37), end], dynamic=dyn)


def S36(c):
    t_back = c.w("back")
    s = 140
    A = (F.figure("big", -80, 520, s, "exhausted", view="r", arms=("reach", "up"), rot=-20) +
         F.figure("wiry", 160, 540, s * 0.95, "exhausted", view="l", arms=("up", "chest"), rot=15))
    B = (F.figure("big", -120, 330, s, "relief", view="r", arms=("out", "chest"), rot=-80) +
         F.figure("wiry", 160, 360, s * 0.95, "relief", view="l", arms=("chest", "out"), rot=75) +
         "".join(stroke([(x, 300), (x + 10, 420)], 5, "#a6b2c2", passes=1) for x in range(-400, 400, 60)))
    thorA = F.figure("captain", 380, feet_for("captain", ycu(0.30), 110), 110, "worried", view="l", arms=("haul", "haul"))
    thorB = F.figure("captain", 380, feet_for("captain", ycu(0.30), 110) + 15, 110, "relief", view="l", arms=("down", "down"))
    lay = [L("s36_sea", rough_sea(ycu(0.3), 36), BIG, z=600, ppu=0.5),
           L("s36_deck", poly(rect(-1300, 300, 1300, 1500), T1, 6) + ticks(-1200, 320, 1200, 1400, 20, 120, 0, seed=36), BIG, z=20),
           *keyed("s36_thor", [(thorA, c.f0), (thorB, t_back + 2)], z=150, box=BIG),
           *keyed("s36_pair", [(A, c.f0), (B, t_back)], z=0, box=BIG),
           L("s36_fg", R.tube([(-900, 1200), (-400, 800), (-700, 650)], 60, T1, 6), BIG, z=-320)]
    r = rig(0, 100, 1.0, focus=0, ap=1.6, seed=36)
    r.push_in(c.f0, c.f1, by=1.25, x=0, y=150)
    return Plan(lay, r, "medium, both hauled aboard", "MS", "push 1.25x on the two", "storm", bg=R.rgb("#9aa2ae"),
                enter=blur_whip("left", frames=5), enter_note="blur-whip left 5f", keys=[c.u(0.2), t_back + 4], beats=[c.f0, t_back])


def S37(c):
    t_ws = c.w("whale")
    lay = [L("s37_water", sea(-1500, "#a9c0c8", n=120, seed=37), BIG, z=250, ppu=0.6),
           L("s37_shadow", blob(ell(0, 0, 520, 230, rot=18), T4, 8, op=0.7), (-650, -400, 650, 400), z=120, at=(40, 210),
             show=(c.f0, t_ws + 2), mo=lambda i: {"op": 0.4 + 0.6 * c.lin(i, c.f0, t_ws)}),
           L("s37_raft", F.raft_top(0, -60, 300, 430, figures=((-0.25, 0.42), (0.0, 0.45), (0.25, 0.42))), (-200, -320, 200, 200), z=0, ppu=1.2),
           L("s37_whale", F.whale_back(0, 0, 960, 380) + R.ripple_field(-520, -230, 520, 230, 14, 120, col=WHITE, seed=371, op=0.9),
             (-560, -260, 560, 260), z=-5, at=(60, 360), show=(t_ws, 10 ** 9), mo=lambda i: {"s": snap(i, t_ws, 0.8, 1.0), "rot": 18})]
    r = rig(0, 60, 1.0, focus=0, ap=0.6, seed=37)
    r.push_in(c.f0, c.f1, by=1.35, x=40, y=150)
    zt = zoom_through((0, 900), z=-200, in_point=(40, 210), z_in=120, frames_out=6, frames_in=6, factor=7.0)
    return Plan(lay, r, "high angle, then the surface", "HA", "zoom-through from the storm water; push down 1.35x", "day",
                bg=R.rgb("#a9c0c8"), enter=zt, enter_note="zoom-through water 6+6f", keys=[c.u(0.25), t_ws + 4], beats=[c.f0, t_ws],
                change="echo of S1's framing; Thor's shock-to-wonder cannot read top-down, so it moves to S38's row of faces")


def S38(c):
    heads = []
    specs = [("captain", {}), ("big", {}), ("wiry", {}), ("extra", {"hat": "straw"}), ("extra", {"hat": "bowler"}), ("extra", {"hat": "bandana"})]
    a, b = c.u(0.35), c.u(0.7)
    looks = [(-0.8, 0.7), (0.0, 1.0), (0.8, 0.7)]
    for li, lk in enumerate(looks):
        body = ""
        for k, (kind, kw) in enumerate(specs):
            x = -640 + k * 256
            u = 240 if kind != "big" else 260
            fn = F.HEADS[kind]
            body += fn(x, ycu(0.34), u, "wonder" if kind != "captain" else ("shock" if li == 0 else "wonder"), "front", look=lk, **kw)
        heads.append(body)
    edge = poly(rect(-1300, ycu(0.43), 1300, ycu(0.48)), T2, 6) + ticks(-1200, ycu(0.43), 1200, ycu(0.48), 20, 30, 90, seed=38)
    eye = (F.whale_back(0, 0, 1100, 640, out_col=LINE) + blob(ell(0, 0, 110, 80), WHITE, 6) + dot(10, 5, 50, LINE) +
           stroke(ell(0, 0, 150, 115, a0=200, a1=340, n=12), 6))
    lay = [L("s38_sky", clouds(ycu(0.2), 38), BIG, z=600, ppu=0.5),
           *keyed("s38_row", [(heads[0], c.f0), (heads[1], a), (heads[2], b)], z=10, box=(-1100, -1100, 1100, 300)),
           L("s38_edge", edge, BIG, z=0),
           L("s38_water", poly(rect(-1400, ycu(0.48), 1400, 1500), "#9ab0bb", 0, line=False), BIG, z=60, ppu=0.5),
           L("s38_eye", eye, (-600, -360, 600, 360), z=-30, at=(0, 380), mo=lambda i: {"dx": -900 + 1800 * c.lin(i, c.f0, c.f1)}),
           L("s38_fg", ripple_field(-1300, 700, 1300, 1400, 20, 140, col=WHITE, seed=381), BIG, z=-300)]
    r = rig(-220, 0, 1.0, focus=0, ap=1.4, seed=38)
    r.move(c.f0, c.f1, "linear", x=220)
    return Plan(lay, r, "CU row of faces + the eye", "CU", "truck right with the eye", "day", bg=R.rgb("#e6eaee"),
                enter=blur_whip("down", frames=5), enter_note="blur-whip down 5f", keys=[c.u(0.15), c.u(0.85)], beats=[c.f0, a, b],
                change="Thor's shock-to-wonder carried here: his face snaps from shock to wonder as the eye passes")


def S39(c):
    yh = ycu(0.35)
    tail = blob([(0, 0), (-260, -420), (-120, -330), (0, -120), (120, -330), (260, -420)], T3, 8) + \
        "".join(dot(x, y, 10, WHITE) for x, y in ((-150, -300), (100, -280), (0, -180), (-60, -240)))
    rings = "".join(stroke(ell(0, 0, r, r * 0.3), 5, WHITE, closed=True, passes=1) for r in (120, 220, 330))
    lay = [L("s39_sky", clouds(yh, 39), BIG, z=900, ppu=0.5),
           L("s39_sea", sea(yh, "#9ab0bb", n=60, seed=39) + F.raft_side(-330, yh + 50, 140), BIG, z=300, ppu=0.6),
           L("s39_tail", tail, (-300, -460, 300, 40), z=0, at=(60, 200),
             mo=lambda i: {"rot": -15 + 40 * c.lin(i, c.f0, c.f1), "dy": 420 * c.ease(c.lin(i, c.u(0.2), c.f1)), "sy": 1.0}),
           L("s39_cover", poly(rect(-1300, 220, 1300, 1500), "#9ab0bb", 0, line=False), BIG, z=-1),
           L("s39_rings", rings, (-360, -120, 360, 120), z=-2, at=(60, 230), show=(c.u(0.4), 10 ** 9),
             mo=lambda i: {"s": 0.6 + 0.6 * c.lin(i, c.u(0.4), c.f1)})]
    r = rig(60, 60, 1.25, focus=0, ap=0.5, seed=39)
    r.pull_out(c.f0, c.f1, zoom=1.0, x=0, y=0)
    return Plan(lay, r, "wide, the tail goes", "WS", "slow pull-out 1.25 -> 1.0", "day", bg=R.rgb("#e6eaee"), enter_note="cut",
                keys=[c.u(0.15), c.u(0.85)], beats=[c.f0, c.u(0.4)])


def S40(c):
    yh = ycu(0.42)
    vals = [1, 7, 15, 26, 40, 55, 70, 84, 95, 101]
    land = c.w("one", nth=1)
    s = 300
    thor = F.figure("captain", -260, 1180, s, "neutral", view="back", arms=("down", (1.4, -1.2)), hands=("fist", "point"))
    lay = [L("s40_sky", sun(380, yh - 40, 120) + F.gull(100, yh - 400, 40) + F.gull(260, yh - 520, 34, 1), BIG, z=900, ppu=0.5),
           L("s40_sea", sea(yh, "#c0b8c4", n=50, seed=40) + F.palms(330, yh, 70, 6, 0.6), BIG, z=600, ppu=0.6),
           L("s40_mast", poly(rect(-520, -1500, -440, 1500), T3, 6), BIG, z=-120),
           L("s40_bird", F.gull(0, 0, 50, 0.5), (-60, -40, 60, 20), z=-100, at=(-480, -700),
             mo=lambda i: {"dx": 500 * (1 - c.ease(c.lin(i, c.f0, c.u(0.7)))), "dy": -200 * (1 - c.ease(c.lin(i, c.f0, c.u(0.7))))}),
           L("s40_thor", thor, BIG, z=-120)]
    ts = [int(c.f0 + 2 + k * (land - c.f0 - 2) / (len(vals) - 1)) for k in range(len(vals))]
    for k, v in enumerate(vals):
        a, b = ts[k], (ts[k + 1] if k + 1 < len(vals) else 10 ** 9)
        fill = ACCENT if v == 101 else T3
        lay.append(L(f"s40_day{v}", text(0, 0, f"DAY {v}", 160, fill), (-450, -200, 450, 80), z=-60, at=(170, -600), show=(a, b),
                     mo=(lambda i, a=a: {"s": snap(i, a, 1.4, 1.0)}) if v == 101 else None))
    r = rig(0, 0, 1.0, focus=600, ap=0.9, seed=40)
    r.push_in(c.f0, c.f1, by=1.3, x=250, y=yh + 100)
    return Plan(lay, r, "over the shoulder, Thor points", "OTS", "push 1.3x toward the horizon", "landfall", bg=R.rgb("#efe0e0"),
                enter=zoom_whip("out", frames=4), enter_note="zoom-whip out 4f", keys=[c.u(0.3), land + 3],
                beats=[c.f0] + [int(c.f0 + 2 + k * (land - c.f0 - 2) / 9) for k in range(10)],
                change="wide -> over-the-shoulder of Thor pointing: S39, S40, S41 were three wides in a row")


def S41(c):
    yh = ycu(0.40)
    breakers = "".join(blob(ell(x, yh + 60, 260, 200 + (x % 3) * 40), WHITE, 6) for x in range(-1100, 1200, 300))
    breakers += ticks(-1200, yh - 200, 1200, yh + 200, 40, 60, -60, col=T2, seed=41)
    sil = F.raft_side(0, 0, 520, logs_fill=T4, sail_fill=T4).replace(T1, T4).replace(T2, T4).replace(T3, T4)
    lay = [L("s41_sky", clouds(yh, 41), BIG, z=900, ppu=0.5),
           L("s41_breakers", breakers, BIG, z=200, ppu=0.6),
           L("s41_raft", sil, (-320, -500, 320, 80), z=0, at=(0, 250), mo=lambda i: {"s": 0.8 + 0.45 * c.lin(i, c.f0, c.f1), "dy": -120 * c.lin(i, c.f0, c.f1)}),
           L("s41_swell", poly([(-1400, 1500), (-1400, 380), (0, 300), (1400, 380), (1400, 1500)], "#5f6c7e", 6), BIG, z=-100,
             mo=lambda i: {"dy": -100 * c.lin(i, c.f0, c.f1)})]
    r = rig(0, 0, 1.0, focus=0, ap=0.4, seed=41)
    r.push_in(c.f0, c.f1, by=1.5, x=0, y=60)
    return Plan(lay, r, "wide, silhouette against the breakers", "WS", "fast push 1.5x with the wave", "landfall", bg=R.rgb("#f2ece0"),
                enter_note="cut", keys=[c.u(0.5)], beats=[c.f0],
                change="the film's one deliberate silhouette: the raft black against white breakers; starts early (borrowed from S40)")


def S42(c):
    trig = c.w("slams")
    s = 120
    def crew(eyes):
        return (F.figure("big", -280, 330, s, eyes, view="r", arms=("fwd", "fwd"), legs="crouch") +
                F.figure("captain", 0, 330, s, eyes, view="front", arms=("out", "out"), legs="crouch") +
                F.figure("wiry", 280, 330, s, eyes, view="l", arms=("fwd", "fwd"), legs="crouch"))
    spray = "".join(blob(ell(x, y, rx, ry), WHITE, 0, line=False) + blob(ell(x + rx * 0.2, y + ry * 0.25, rx * 0.6, ry * 0.5), T1, 0, line=False, op=0.8)
                    for x, y, rx, ry in ((-250, 420, 380, 200), (250, 380, 360, 220), (0, 250, 300, 260), (-520, 300, 200, 160), (520, 260, 220, 170)))
    for a in [math.radians(-170 + 20 * k) for k in range(9)]:
        spray += stroke([(60 * math.cos(a), 300 + 60 * math.sin(a)), (900 * math.cos(a), 300 + 900 * math.sin(a))], 14, WHITE, passes=1)
        spray += dot(1000 * math.cos(a), 300 + 1000 * math.sin(a), 22, WHITE)
    lay = [L("s42_bg", clouds(-300, 42) + poly(rect(-1400, -100, 1400, 1500), "#9ab0bb", 4), BIG, z=600, ppu=0.5),
           *keyed("s42_raft", [(F.raft_side(0, 420, 1200), c.f0), (F.raft_side(0, 420, 1200, broken=True), trig)], z=10, box=BIG),
           *keyed("s42_crew", [(crew("wince"), c.f0), (crew("strain"), trig)], z=0, box=BIG),
           L("s42_spray", spray, BIG, z=-100, show=(trig, 10 ** 9), mo=lambda i: {"op": max(0, 1 - (i - trig) / 18), "s": 1 + 0.03 * (i - trig)}),
           L("s42_flash", poly(rect(-560, -980, 560, 980), WHITE, 0, line=False), (-560, -980, 560, 980), z=0, fixed=True,
             show=(trig, trig + 1), mo=lambda i: {"dx": 540, "dy": 960, "op": 0.9})]
    r = rig(0, 0, 1.0, focus=0, ap=0.8, seed=42)
    r.push_rate(c.f0, c.f1, per_second=0.12)
    r.impact_shake(trig, amp=26, decay_s=0.3, roll=1.4, zoom_kick=0.03)
    return Plan(lay, r, "medium action, impact", "MS", "impact shake; 1-frame white flash on 'slams'", "landfall", bg=R.rgb("#f2ece0"),
                enter_note="cut on impact", keys=[c.u(0.2), trig + 2], beats=[c.f0, trig])


def S43(c):
    yh = ycu(0.33)
    lay = [L("s43_palms", F.palms(0, yh + 60, 260, 9, 1.0), BIG, z=600, ppu=0.5),
           L("s43_sand", poly(rect(-1500, yh + 60, 1500, 1500), "#ece2c8", 5) + ticks(-1400, yh + 100, 1400, 1400, 60, 30, 0, seed=43), BIG, z=100, ppu=0.6),
           L("s43_surf", poly(rect(-1500, 450, 1500, 1500), "#a9d0cc", 5) + ripple_field(-1400, 460, 1400, 900, 30, 100, col=WHITE, seed=43), BIG, z=-50)]
    s = 85
    t_end = c.u(0.9)
    for k in range(6):
        x = -900 + k * 330
        y = 300 + (k % 2) * 40
        t = int(c.f0 + 4 + (k + 0.6) / 6.2 * (t_end - c.f0 - 4))
        kind = ["captain", "big", "wiry", "extra", "extra", "extra"][k]
        kw = {"hat": ["straw", "bowler", "bandana"][k - 3]} if kind == "extra" else {}
        crawl = F.figure(kind, x, y, s, "exhausted", view="r", arms=("reach", "reach"), legs="kneel", rot=-62, **kw)
        flat = F.figure(kind, x, y + 30, s, "exhausted", view="r", arms=("reach", "out"), rot=-86, **kw)
        lay += keyed(f"s43_m{k}", [(crawl, c.f0), (flat, t)], z=0, box=(x - 400, -300, x + 400, 700))
        lay.append(count_layer("s43", x + 40, y - 240, k + 1, t, z=-60, size=56))
    r = rig(-540, 60, 1.05, focus=0, ap=0.4, seed=43)
    r.move(c.f0, c.f1, "linear", x=420)
    return Plan(lay, r, "wide, six crawl ashore", "WS", "truck along the line; count 1-6", "landfall", bg=R.rgb("#f2ece0"),
                enter=blur_whip("right", frames=5), enter_note="blur-whip right 5f", keys=[c.u(0.3), c.u(0.95)],
                beats=[c.f0] + [int(c.f0 + 4 + (k + 0.6) / 6.2 * (t_end - c.f0 - 4)) for k in range(6)])


def S44(c):
    t_al = c.w("alive")
    u = 700
    cy = EY_CU + 0.04 * u
    A = F.head_captain(0, 0, u, "blink", "front")
    sand = "".join(dot(x, y, 9, "#c9b98f") for x, y in ((-120, 300), (60, 330), (150, 280), (-40, 260), (100, 360)))
    B = F.head_captain(0, 0, u, "spit", "front")
    C = F.head_captain(0, 0, u, "grin", "front")
    spit = "".join(dot(40 + 60 * k, 400 + 30 * (k % 2), 12, "#c9b98f") for k in range(6))
    grin_at = min(t_al + 6, c.f1 - 6)
    glint = poly([(0, -80), (16, -16), (80, 0), (16, 16), (0, 80), (-16, 16), (-80, 0), (-16, -16)], WHITE, 4)
    lay = [L("s44_sky", sun(0, cy - 130, 320) + sea(-60, "#a9d0cc", n=20, seed=44), BIG, z=600, ppu=0.5),
           L("s44_body", shoulders(0, cy + 0.55 * u, 1400, 700, T2), BIG, z=20, mo=lambda i: {"dy": 500 * (1 - c.ease(c.lin(i, t_al - 2, t_al + 3)))}),
           *keyed("s44_head", [(A + sand, c.f0), (B + spit, t_al), (C, grin_at)], z=0, box=(-800, -800, 800, 800),
                  mo=lambda i: {"dx": 0, "dy": cy + 480 * (1 - c.ease(c.lin(i, t_al - 2, t_al + 3))), "rot": 18 * (1 - c.ease(c.lin(i, t_al - 2, t_al + 3)))}),
           L("s44_glint", glint, (-90, -90, 90, 90), z=-20, at=(0.02 * u + 0.025 * u, cy + 0.47 * u), show=(grin_at + 1, grin_at + 10),
             mo=lambda i: {"s": snap(i, grin_at + 1, 0.2, 1.0)}),
           L("s44_fg", blob(ell(0, 1000, 1200, 380), "#ece2c8", 7) + ticks(-900, 700, 900, 1000, 30, 30, 0, seed=44), BIG, z=-250)]
    r = rig(0, -40, 1.0, focus=0, ap=2.2, seed=44)
    r.punch_in(t_al, by=1.2, frames=1, at=(0, -60))
    return Plan(lay, r, "CU frontal, sun halo", "CU", "1-frame punch-in on 'alive'", "landfall", bg=R.rgb("#f2ece0"),
                enter_note="cut", keys=[c.u(0.2), t_al + 2, grin_at + 2], beats=[c.f0, t_al, grin_at],
                change="halo for act 3 (sun behind his head)")


def S45(c):
    t_wr = c.w("wrong")
    cross = (lambda k: stroke([(-170, -150), (170, 150)], 26, ACCENT, passes=2) + (stroke([(170, -150), (-170, 150)], 26, ACCENT, passes=2) if k else ""))
    mid = route_pt(0.5)
    lay = map_layers("s45", lambda i: 1.0, droop=lambda i: c.ease(c.lin(i, t_wr + 5, t_wr + 10)))
    lay += keyed("s45_cross", [(cross(0), t_wr), (cross(1), t_wr + 4)], z=-8, box=(-220, -200, 220, 200))
    for l_ in lay[-2:]:
        l_.at = mid
    r = rig(mid[0], mid[1] + 60, 1.7, focus=0, ap=0.8, seed=45)
    r.push_rate(c.f0, t_wr, per_second=0.1)
    r.punch_in(t_wr, by=1.25, frames=1, at=mid)
    return Plan(lay, r, "ECU insert, map: the cross", "ECU", "1-frame punch-in on the cross", "map", bg=R.rgb("#d8c8a8"),
                enter=blur_whip("down", frames=5), enter_note="blur-whip down 5f", keys=[c.u(0.2), t_wr + 6], beats=[c.f0, t_wr, t_wr + 4])


def S45b(c):
    t_asia = c.w("asia")
    t_sci = c.w("scientists")
    seg_a, seg_b = (-1800, -200), (-760, -60)
    lay = map_layers("s45b", lambda i: 1.0, droop=lambda i: 1.0)
    lay.append(L("s45b_cross", stroke([(-170, -150), (170, 150)], 22, T3) + stroke([(170, -150), (-170, 150)], 22, T3),
                 (-220, -200, 220, 200), z=-8, at=route_pt(0.5)))
    n = 10
    for k in range(n):
        p0, p1 = k / n, (k + 1) / n
        a = (seg_a[0] + (seg_b[0] - seg_a[0]) * p0, seg_a[1] + (seg_b[1] - seg_a[1]) * p0 - 160 * math.sin(math.pi * p0))
        b = (seg_a[0] + (seg_b[0] - seg_a[0]) * p1, seg_a[1] + (seg_b[1] - seg_a[1]) * p1 - 160 * math.sin(math.pi * p1))
        body = arrow(a[0], a[1], b[0], b[1], ACCENT, 34, 90) if k == n - 1 else stroke([a, b], 34, ACCENT, passes=1)
        t = int(t_sci + (k + 1) / n * (t_asia - t_sci))
        lay.append(L(f"s45b_arr{k}", body, (min(a[0], b[0]) - 100, min(a[1], b[1]) - 100, max(a[0], b[0]) + 100, max(a[1], b[1]) + 100), z=-9, show=(t, 10 ** 9)))
    u = 430
    exp = expert_head_body(u, 0, "smug", pipe="up")
    enter = c.u(0.6)
    lay.append(L("s45b_exp", exp, (-500, -400, 500, 800), z=-120, at=(-330, -430),
                 mo=lambda i: {"dx": 700 * (1 - c.ease(c.lin(i, enter, enter + 10))), "rot": -12 + 4 * bob(i, t_asia, 1.0, decay=5)}))
    r = rig(-1700, -100, 1.25, focus=0, ap=0.8, seed=46)
    r.move(c.f0, c.u(0.85), "inout", x=-520, y=-200)
    r.focus_pull(enter, enter + 12, to_z=-120)
    return Plan(lay, r, "insert -> MCU, the expert leans in", "INS>MCU", "truck right along the Asia arrow, ending on the expert",
                "map", bg=R.rgb("#d8c8a8"), enter=blur_whip("left", frames=5), enter_note="blur-whip left 5f",
                keys=[c.u(0.3), t_asia + 4], beats=[c.f0, t_sci, enter, t_asia] + [int(t_sci + (k + 1) / n * (t_asia - t_sci)) for k in range(n)],
                change="Thor's cross greyed back to the mid tone here so the Asia arrow is the one accent")


def S46a(c):
    """Thor calm in close-up, the green feather behind his ear, the setting sun as a halo."""
    u = 780
    cy = EY_CU + 0.04 * u
    thor = shoulders(0, cy + 0.62 * u, 1500, 760, T2) + F.head_captain(0, cy, u, "content", "front")
    lay = [L("s46a_sky", sea(ycu(0.5), "#e0b8a8", n=20, seed=461) + clouds(ycu(0.5), 46), BIG, z=600, ppu=0.5),
           L("s46a_sun", sun(0, cy - 140, 360), BIG, z=500, ppu=0.5),
           L("s46a_thor", thor, BIG, z=0, mo=lambda i: {"dy": 6 * math.sin((i - c.f0) * 0.2)}),
           L("s46a_feather", F.feather(0, 0, 200, 25), (-120, -130, 120, 130), z=-5, at=(-0.43 * u, cy - 0.1 * u),
             mo=lambda i: {"rot": 6 * math.sin((i - c.f0) * 0.35)})]
    r = rig(0, -40, 1.0, focus=0, ap=2.4, seed=460)
    r.push_rate(c.f0, c.f1, per_second=0.16)
    return Plan(lay, r, "CU frontal, sunset halo", "CU", "slow push", "sunset", bg=R.rgb("#f4d8c4"),
                enter=zoom_whip("out", frames=4), enter_note="zoom-whip out 4f", keys=[c.u(0.5)], beats=[c.f0],
                change="new shot (pattern 9: the lead calm in close-up before the held wide)")


def S46b(c):
    yh = ycu(0.42)
    t_right, t_raft = c.w("about"), c.w("raft")
    s = 250
    sit_y = feet_for("captain", ycu(0.40), s, "sit")
    thor_rest = F.figure("captain", 260, sit_y, s, "content", view="l", legs="sit", arms=((1.0, 0.9), "hip"))
    thor_up = F.figure("captain", 260, sit_y, s, "content", view="l", legs="sit", arms=((1.0, 0.45), "hip"))
    feather = F.feather(260 + 0.35 * s, ycu(0.40) - 0.1 * s, 60, 30)
    t_look = min(c.w("raft", end=True) + 10, c.f1 - 30)
    thor_look = F.figure("captain", 260, sit_y, s, "smug", view="front", legs="sit", arms=((1.0, 0.9), "hip"))
    pats = [(thor_rest, c.f0)]
    for t in (t_right, t_raft):
        pats += [(thor_up, t - 3), (thor_rest, t)]
    pats += [(thor_look, t_look)]
    sky = sun(-120, yh - 30, 170) + clouds(yh, 46)
    crew = "".join(F.figure("extra", x, yh + 90, 22, "neutral", hat=h) for x, h in ((-460, "straw"), (-400, "bowler"), (-330, "bandana"))) + \
        F.figure("big", -260, yh + 92, 22) + F.figure("wiry", -200, yh + 90, 22)
    lay = [L("s46_sky", sky + F.palms(-380, yh + 50, 90, 3), BIG, z=900, ppu=0.5),
           L("s46_reef", sea(yh, "#e0b8a8", n=40, seed=46) + "".join(blob(ell(x, yh + 30, 90, 30), WHITE, 4) for x in range(-1100, 1200, 260)), BIG, z=500, ppu=0.6),
           L("s46_crew", crew, BIG, z=400),
           L("s46_raft", F.raft_side(-140, 200, 640, mast=True, sail=False, broken=True), (-520, -300, 260, 300), z=40,
             mo=lambda i: {"dy": 6 * math.sin(i * 0.15)}),
           L("s46_sand", poly(rect(-1400, 250, 1400, 1500), "#e6d2bd", 5) + poly([(260, sit_y), (900, sit_y + 40), (900, sit_y + 120)], T3, 0, line=False, op=0.4), BIG, z=10),
           *keyed("s46_thor", pats, z=0, box=BIG),
           L("s46_feather", feather, BIG, z=-1, show=(c.f0, t_look)),
           L("s46_feather2", F.feather(260 - 0.42 * s, ycu(0.40) - 0.1 * s, 60, -30), BIG, z=-1, show=(t_look, 10 ** 9)),
           L("s46_gulls", F.gull(0, 0, 40) + F.gull(90, -40, 34, 1) + F.gull(170, 10, 30), (-60, -80, 220, 40), z=700,
             at=(-700, ycu(0.25)), show=(c.u(0.5), 10 ** 9), mo=lambda i: {"dx": 14 * (i - c.u(0.5)), "dy": 4 * math.sin(i * 0.3)}),
           L("s46_fg", "".join(R.tube([(-1100, -1300), (-500 + 80 * k, -900 + 90 * k)], 50, T3, 5) for k in range(4)), BIG, z=-320)]
    r = rig(180, ycu(0.40) + 260, 1.4, focus=0, ap=0.6, seed=47)
    r.pull_out(c.f0, c.u(0.7), zoom=1.1, x=60, y=120)
    r.drift(c.u(0.7), c.f1, dx=-20, by=0.985, ease_name="linear")
    return Plan(lay, r, "wide, held (Thor near, raft, crew tiny)", "WS", "slow pull-out 1.3 -> 1.0, held to the end", "sunset", bg=R.rgb("#f4d8c4"),
                enter=blur_whip("down", frames=4), enter_note="blur-whip down 4f", keys=[c.u(0.15), t_raft + 2, t_look + 4],
                beats=[c.f0, t_right - 3, t_raft - 3, c.u(0.5), t_look],
                change="v2: Thor staged nearer and bigger; pats on about/raft; adds a closing look to camera (smug, the feather behind his ear) about 0.4 s after the last word, plus gulls crossing, so the 5 s hold has a final beat")


BUILDERS = {k: v for k, v in globals().items() if k.startswith("S") and k[1:2].isdigit() and callable(v)}
