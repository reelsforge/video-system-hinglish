"""code_test (10.5 s, 24 fps): the whale-test story staged entirely from CODE-DRAWN assets fitted from our own
drawings: the captain's bust split into parts (gen_test.captain_fit), his full figure as a jointed rig
(gen_test.figure_rig) and the three sets as animated depth layers (gen_test.sets_fit). Same timings.json,
shot ranges, events, captions and sound as whale_test v4 and gen_test.

    PYTHONPATH=. uv run python -m toon.stage.render toon.films.code_test.film      (from toon/)

Shots (frames at 24 fps, all derived from timings.json):
  C1a  ECU smug bust over the deck set (soft blobs), blink by eye-part swap, brow lift, hair sway; pull-out
       accelerating into the rumble, handed over inside a zoom-whip to
  C1b  the wide set: small raft on a vast sea, the pull-out decelerating, sun-path glints, slow drift
  C2   deck from low on the log ends: rack focus log ends -> far deck from "raft", the surge on its event
  C3   the figure rig on the deck at the set's anchor and scale: idle, shrug on "swore", chuckle on "sink"
  C4   punch-in to the bust: smug, the grin on the grin event (jaw settle), glint + bloom on the gold tooth
  C5   top-down: the shadow slides in beside/under the raft on the sub-swell, focus shoulders -> shadow
  C6a  bust: blink, half-lid, the shock snap + punch-in on the hit, shake, tremble, held ~0.5 s
  C6b  zoom-whip pull-out to the figure rig on the deck letting go of the oar, slow push to the end
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from toon.core import HEIGHT, WIDTH, Camera, Placed, Sprite
from toon.draw import fit as Fit
from toon.draw.rig import rot as R2
from toon.draw.svg import Canvas
from toon.stage import CameraRig, Shot, Timeline, blur_whip, set_fps, zoom_whip
from toon.stage import light
from toon.stage.anim import hold_tremble, progress
from toon.stage.camera import clamp_camera
from toon.stage.captions import CaptionStyle
from toon.stage.compose import screen_box
from toon.stage.finish import FinishParams
from toon.stage.timing import load_film_timing
from toon.stage.whip import ZoomWhip
from toon.films.gen_test import captain_fit as C
from toon.films.gen_test import figure_rig as fr
from toon.films.gen_test import sets_fit as sf

fps = set_fps(24)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
WHALE = ROOT / "films" / "whale-test"
out_path = ROOT / "films" / "gen-test" / "out" / "code_test.mp4"
audio = WHALE / "audio" / "mix.wav"

T = load_film_timing(WHALE / "timings.json")
W = T.words
_base = T.shot_ranges(tail_s=0.8)
total_frames = _base[-1][1]
E_RUMBLE = T.event_frame("rumble_pullout")
E_SURGE = T.event_frame("surge_C2")
E_CREAK = T.event_frame("creak_C2")
E_GRIN = T.event_frame("grin_pop_chime")
E_GULLS = T.event_frame("gulls_scatter")
E_SWELL = T.event_frame("sub_swell_shadow")
E_SHOCK = T.event_frame("shock_hit_sting")


def wf(text: str, after: int = 0) -> int:
    t = text.lower()
    return next(w for w in W if w.i >= after and w.w.lower().strip(".,!?") == t).f0


F_RAFT, F_SWORE, F_SINK = wf("raft"), wf("swore"), wf("sink")
C6_START = E_SHOCK - 4 - 2          # as v4: the anticipation blink plays sharp after a 4-frame whip
shots_c = [*_base[:4], (_base[4][0], C6_START), (C6_START, total_frames)]
(C1, C2, C3, C4, C5, C6) = shots_c
C1B = E_RUMBLE                      # bust -> wide hand-over on the fastest frame of the pull-out (the rumble)
HOLD6 = 12                          # shock held ~0.5 s
PULL6 = E_SHOCK + HOLD6             # the C6 pull-out starts
C6B = PULL6 + 4                     # ... and hands over to the figure on its fastest frame

SKY = (120, 190, 250)
TOP_BG = (1, 80, 191)

# ============================================================================ the bust (fitted parts, re-drawn here at 3 px/unit)

BUST_SCALE = 3.0                    # sprite px per unit (captain_fit draws at 2; the ECUs go to zoom ~2.2)
K = C.K
FACE_U = np.array(C.PIVOT_PX) * K   # the face-centre pivot in card units (545, 562.5)
GROUPS = [("hair", ["hair"]), ("head_base", C.LAYERS["head_base"]), ("shirt", ["shirt"]),
          ("eyes", ["eye_l", "eye_r"]), ("brows", ["brow_l", "brow_r"]), ("beard", ["beard"]),
          ("moustache", ["moustache"]), ("mouth", ["mouth"])]
GPIV = {"hair": (872, 700), "head_base": (872, 900), "shirt": (872, 2100), "eyes": (840, 620), "brows": (800, 480),
        "beard": (820, 1150), "moustache": (820, 1100), "mouth": (820, 1150)}
# beard and mouth are split from the moustache so a jaw drop moves the chin under a moustache that stays put
CARD = (-545.0, -5000.0, 545.0, 897.5)  # the bust card in face-pivot units (the shirt is cut at the bottom and sides)
TOOTH_U = {"grin": ((950 - 872) / 1.6, (1232 - 900) / 1.6)}   # gold tooth (gen_test's TOOTH_PX), face units


@lru_cache(maxsize=None)
def bust_layer(expr: str, group: str) -> Sprite | None:
    parts = dict(GROUPS)[group]
    items = C._parts_items({}, expr, None, only=parts)
    if not items:
        return None
    g_all = Fit.Fitted(0, 0, [r for g, _, _ in items for r in g.fills], [r for g, _, _ in items for r in g.blacks],
                       [r for g, _, _ in items for r in g.strokes], [r for g, _, _ in items for r in g.dots])
    cv = Canvas(C._bbox_units(g_all), scale=BUST_SCALE, pad=0)
    C.draw_parts(cv, items)
    piv = np.array(GPIV[group]) * K
    return cv.sprite(f"ct_{expr}_{group}", pivot=(float(piv[0]), float(piv[1])))


# where the bust stands in the deck set's world: face centre a little above the horizon, left of the mast, so the
# sea line and the cream sail sit behind his head as soft blobs
BX, BY = -60.0, -170.0
STRETCH_Y = -120.0   # the stretch is anchored at brow height (face units), so the jaw moves and the brows stay


def bust(i: int, state: dict, moves: dict | None = None, dx=0.0, dy=0.0, rot=0.0, scale=1.0,
         stretch: float = 1.0) -> list[Placed]:
    """The layered bust. state: {"base": expr, group: expr, ...}; moves: {group: (dx, dy, deg)} in units.
    Wind in the hair and a breath on every frame."""
    t = i / fps
    moves = dict(moves or {})
    hx = moves.get("hair", (0.0, 0.0, 0.0))
    sw = math.sin(2 * math.pi * t / 1.7) + 0.45 * math.sin(2 * math.pi * t / 0.62 + 1.1)
    moves["hair"] = (hx[0] + 2.2 * sw, hx[1] - 0.8 * abs(sw), hx[2] + 0.55 * sw)
    br = math.sin(2 * math.pi * t / 3.3)
    sc = scale * (1.0 + 0.004 * br)
    sh = moves.get("shirt", (0.0, 0.0, 0.0))
    moves["shirt"] = (sh[0], sh[1] + 1.6 * br, sh[2])
    F = np.array([BX + dx, BY + dy])
    M = R2(rot)
    out = []
    for g, _ in GROUPS:
        sp = bust_layer(state.get(g, state["base"]), g)
        if sp is None:
            continue
        mv = moves.get(g, (0.0, 0.0, 0.0))
        v = sc * (np.array(GPIV[g]) * K - FACE_U + np.array(mv[:2]))
        v[1] = (v[1] - STRETCH_Y) * stretch + STRETCH_Y   # a jaw drop as a stretch below the eyes (no part gaps)
        p = F + M @ v
        out.append(Placed(sp, float(p[0]), float(p[1]), 0.0, rotation=rot + (mv[2] if len(mv) > 2 else 0.0),
                          scale_x=sc, scale_y=sc * stretch, tag=f"lead:bust:{g}"))
    return out


def bust_point(u, dx=0.0, dy=0.0, rot=0.0, scale=1.0):
    """World point of a face-unit offset u (from the face pivot) on the posed bust."""
    return np.array([BX + dx, BY + dy]) + R2(rot) @ (scale * np.asarray(u, float))


def card_bounds(dx=0.0, dy=0.0):
    return (BX + dx + CARD[0], BY + dy + CARD[1], BX + dx + CARD[2], BY + dy + CARD[3])


def deck_behind(t: float, cam: Camera) -> list[Placed]:
    """The deck set behind a bust: only layers at or behind the subject plane (the crate, rail and log ends
    in front would cross his face)."""
    return [p for p in sf.deck(t, cam, surge_t0=None) if p.z >= 0]


# ============================================================================ the figure rig on the deck

FIG_TALL_RIG = sf.FIG_PX_TALL * fr.K                 # his height in rig units (crown to soles)
SOLE_OFF = np.array([(760.0 - fr.J["waist"][0]) * fr.K, (2584.0 - fr.J["waist"][1]) * fr.K])  # soles from the waist


def figure(kw: dict, anchor: str = "captain_feet") -> list[Placed]:
    """Pose the rig and stand it on the deck at the set's anchor and scale (soles on the anchor)."""
    A = sf.ANCHORS["deck"][anchor]
    s = A["height_units"] / FIG_TALL_RIG
    O = np.array([A["x"], A["y"]]) - s * SOLE_OFF
    pl = fr.pose(root=(0.0, 0.0), **kw)
    return [replace(p, x=float(O[0] + s * p.x), y=float(O[1] + s * p.y), z=A["z"], scale_x=p.scale_x * s,
                    scale_y=p.scale_y * s) for p in pl]


def fig_point(src_px) -> np.ndarray:
    """World point of a source-px point of the rest drawing, stood on the anchor."""
    A = sf.ANCHORS["deck"]["captain_feet"]
    s = A["height_units"] / FIG_TALL_RIG
    O = np.array([A["x"], A["y"]]) - s * SOLE_OFF
    return O + s * fr._u(src_px, fr.J["waist"])


FIG_FACE = fig_point((860, 360))       # the figure's face (between eyes and moustache)
FIG_CHEST = fig_point((850, 1000))

# ============================================================================ camera plumbing


class FX:
    """Camera wrapper: extra zoom and radial blur on chosen frames (a punch landing hidden in a blur)."""

    def __init__(self, rig, extra: dict):
        self.rig, self.extra, self.bounds = rig, extra, None

    def at(self, i):
        cam = self.rig.at(i)
        if i in self.extra:
            zm, zb = self.extra[i]
            cam = replace(cam, zoom=cam.zoom * zm, zoom_blur=cam.zoom_blur + zb)
        return cam


@dataclass
class SetShot(Shot):
    set_name: str | None = None        # sets_fit set: the final camera is clamped to its safe bounds
    card: bool = False                 # the bust card: never show its cut bottom or sides
    set_margin: float = 40.0


class SetTimeline(Timeline):
    """Timeline that clamps the FINAL camera (after whips) to the shot's set (sets_fit.clamp) and to the bust
    card, so no set edge or cut drawing edge ever shows, whips included."""

    def _raw(self, i: int):
        s = self.shot_at(i)
        cam = s.camera.at(i) if hasattr(s.camera, "at") else s.camera(i)
        for cut, w in self.whips:
            cam = w.apply(i, cam, cut)
        if getattr(s, "card", False):
            x, y, zoom = clamp_camera(cam.x, cam.y, cam.zoom, cam.roll, card_bounds(), 0.0, 24.0)
            cam = replace(cam, x=x, y=y, zoom=zoom)
        if getattr(s, "set_name", None):
            cam = sf.clamp(s.set_name, cam, s.set_margin)
        res = s.scene(i, cam)
        placed, bg = res if isinstance(res, tuple) else (res, s.background)
        return s, list(placed), cam, bg


# ============================================================================ C1a: ECU smug bust, the pull-out begins

BLINK1 = C1[0] + 5                      # 2-frame blink (eye-part swap)
BROW1 = (C1[0] + 11, C1[0] + 16, C1[0] + 25)  # a lift of the brows (up, hold, settle)


def c1_state(i: int):
    st = {"base": "smug"}
    if BLINK1 <= i < BLINK1 + 2:
        st["eyes"] = "blink"
    up = progress(i, BROW1[0], BROW1[0] + 3, "out") - progress(i, BROW1[1], BROW1[2], "inout")
    return st, {"brows": (0.0, -9.0 * up, 0.0)}


def scene_c1a(i: int, cam: Camera):
    t = i / fps
    st, mv = c1_state(i)
    return deck_behind(t, cam) + bust(i, st, mv, rot=0.6 * math.sin(2 * math.pi * t / 4.1)), SKY


Z_ECU1 = 1.50
r1 = CameraRig(Camera(x=BX + 8, y=BY + 30, zoom=Z_ECU1, focus_z=0.0, aperture=5.5), seed=31)
PULL1 = C1[0] + 10
r1.push_rate(C1[0], PULL1, per_second=0.10)
r1.move(PULL1, C1B + 1, "in", zoom=1.04, y=BY + 40)      # accelerating into the hand-over
r1.set_aperture(PULL1, C1B, 3.0)
c1cam = FX(r1, {C1B - 4: (1.0, 0.012), C1B - 3: (1.0, 0.028)})   # the zoom blur builds with the pull's speed

# ============================================================================ C1b: the wide sea, a small raft

WCAP = sf.ANCHORS["wide"]["captain"]
r1b = CameraRig(Camera(x=WCAP[0], y=WCAP[1] - 20, zoom=2.9, focus_z=0.0, aperture=0.5), seed=32)
r1b.move(C1B, C1B + 11, "out5", zoom=0.90, x=-10.0, y=20.0)  # decelerating: the raft shrinks into the sea
r1b.set_aperture(C1B, C1B + 8, 0.15)
r1b.drift(C1B + 9, C1[1], dx=-22, dy=-10, by=1.025, ease_name="linear")


@lru_cache(maxsize=1)
def sun_glints():
    """Points on the sun path (painting px) at the depth of the sea band they sit in."""
    rng = np.random.default_rng(5)
    pts = []
    bands = [sf.spec_of("wide", f"sea_{k}") for k in range(1, 10)]
    while len(pts) < 24:
        u = rng.uniform(0.05, 0.75)
        y = sf.W_HORIZON + (1500 - sf.W_HORIZON) * u ** 1.4
        half = 60 + 260 * u
        x = 730 + rng.uniform(-half, half)
        b = next((L for L in bands if L.band[0] <= y < L.band[1]), bands[-1])
        wx, wy = sf.wpos(x, y)
        pts.append((wx, wy, b.z, 26 + 40 * u))
    return pts


def scene_c1b(i: int, cam: Camera):
    t = i / fps
    pl = sf.wide(t, cam)
    pts = sun_glints()
    for k in range(3):  # glints popping in turn along the sun path, with a local bloom
        t0 = ((i - 2 * k) // 6) * 6 + 2 * k
        x, y, z, sz = pts[(t0 * 7 + k * 5) % len(pts)]
        g = light.glint(i, t0, x, y, z=z - 1.0, size_px=sz, hold_frames=2)
        pl += g + [light.bloom_placed(q, threshold=0.5, radius_px=12.0, strength=0.5, opacity=0.6) for q in g]
    return pl, SKY


# ============================================================================ C2: the log ends, rack focus, the surge

SURGE_T0 = E_SURGE / fps - 0.50        # the surge's crown bursts on the surge event (rise peaks ~0.53 s in)
r2 = CameraRig(Camera(x=-150.0, y=420.0, zoom=1.80, focus_z=sf.FOCUS["deck"]["log_ends"], aperture=1.7), seed=33)
r2.start = replace(r2.start, y=385.0)
r2.move(C2[0], C2[1], "linear", x=110.0, y=370.0, zoom=1.68)  # low drift along the log ends
r2.focus_pull(F_RAFT, min(C2[1] - 4, F_RAFT + 24), to_z=sf.FOCUS["deck"]["deck_far"], ease_name="in")
r2.impact_shake(E_CREAK, amp=3.5, decay_s=0.12, freq_hz=14.0, roll=0.25, zoom_kick=0.006)   # the rope creaks tight


def scene_c2(i: int, cam: Camera):
    return sf.deck(i / fps, cam, surge_t0=SURGE_T0), SKY


# ============================================================================ C3: the figure at the oar (MCU)

T_SWORE = (F_SWORE - C3[0]) / fps
T_SINK = (F_SINK - C3[0]) / fps


def c3_kw(i: int) -> dict:
    t = (i - C3[0]) / fps + 1.3          # idle clock (phase offset so the weight shift is mid-swing)
    kw = fr.shrug_kw(t, T_SWORE + 1.3 - 1.0 / fps)
    c = (t - (T_SINK + 1.3)) / 1.0
    if 0 < c < 1:
        env = math.sin(math.pi * c)
        kw.update(chuckle=c, head_tilt=kw["head_tilt"] + 4.0 * env, lean=kw["lean"] + 1.5 * env,
                  shrug=kw["shrug"] + 0.25 * env * (0.5 + 0.5 * math.sin(2 * math.pi * 3 * c)))
    return kw


def scene_c3(i: int, cam: Camera):
    t = i / fps
    return sf.deck(t, cam, surge_t0=None) + figure(c3_kw(i)), SKY


Z3 = 3.3
r3 = CameraRig(Camera(x=float(FIG_FACE[0]) + 10, y=float(FIG_FACE[1]) + 120, zoom=Z3, focus_z=0.0, aperture=3.0),
               seed=34)
r3.push_in(C3[0], C3[1], by=1.22, x=float(FIG_FACE[0]) - 5, y=float(FIG_FACE[1]) + 95)
r3.orbit(C3[0], C3[1], amount=-90.0, pivot_z=0.0, roll=-0.8)
c3cam = FX(r3, {C3[1] - 1: (1.18, 0.05)})    # the last frame punches toward the face inside a radial blur

# ============================================================================ C4: punch-in, the grin

C4_AT = bust_point((-30.0, 175.0))          # nose, moustache and mouth fill the frame


def scene_c4(i: int, cam: Camera):
    t = i / fps
    k = i - E_GRIN
    if k < 0:
        st, mv, tilt = {"base": "smug"}, {}, -0.8
    else:
        jaw = 0.035 * 0.45 ** k                             # the jaw lands low and settles up in 2-3 frames
        st = {"base": "grin"}
        mv = {}
        tilt = 1.6 - 2.4 * 0.12 * 0.45 ** k
    tilt += 0.4 * math.sin(2 * math.pi * t / 2.7)
    str_ = 1.0 + (jaw if k >= 0 else 0.0)
    pl = deck_behind(t, cam) + bust(i, st, mv, rot=tilt, stretch=str_)
    if k >= 0:
        u = np.array(TOOTH_U["grin"])
        u[1] = (u[1] - STRETCH_Y) * str_ + STRETCH_Y
        tx, ty = bust_point(u, rot=tilt)
        g = light.glint(i, E_GRIN, float(tx), float(ty), z=-1.0, size_px=95, hold_frames=8)
        pl += g + [light.bloom_placed(q, threshold=0.5, radius_px=30.0, strength=0.6, opacity=0.8) for q in g]
    return pl, SKY


Z4 = 2.15
r4 = CameraRig(Camera(x=float(C4_AT[0]), y=float(C4_AT[1]), zoom=Z4 / 1.3, focus_z=0.0, aperture=4.5), seed=35)
r4.punch_in(C4[0], by=1.3, frames=1, at=(float(C4_AT[0]), float(C4_AT[1])))
r4.drift(C4[0] + 2, C4[1], dx=-18, dy=8, by=1.035, ease_name="linear")
c4cam = FX(r4, {C4[0]: (1.0, 0.035)})

# ============================================================================ C5: from above, the shadow


def shadow_p(i: int) -> float:
    """Slides in from the bottom-right corner; beside and under the raft on the sub-swell; still moving at the cut."""
    return -0.08 + (0.17 + 0.08) * (i - C5[0]) / max(1, E_SWELL - C5[0])


@lru_cache(maxsize=1)
def _dark_spot() -> Sprite:
    n = 256
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / (n - 1) * 2 - 1
    a = np.clip(1 - np.sqrt(xx ** 2 + yy ** 2), 0, 1) ** 1.3
    rgba = np.zeros((n, n, 4), np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = 10, 26, 64
    rgba[..., 3] = (a * 255).astype(np.uint8)
    return Sprite("ct_dark_spot", rgba, (n / 2, n / 2), 0.1)


def shark_xy(p: float):
    pl = sf.topdown(0.0, None, shadow=p)
    s = next(q for q in pl if q.tag == "set:shark")
    return s.x, s.y


SHARK_SWELL = shark_xy(0.17)


def scene_c5(i: int, cam: Camera):
    t = i / fps
    p = shadow_p(i)
    pl = sf.topdown(t, cam, shadow=p)
    k = (i - E_GULLS) / fps
    if k > 0:   # the gulls burst away on their event
        for n, q in enumerate(pl):
            if q.tag.startswith("set:gull"):
                d = np.array([-1.0, -0.6]) if q.tag.endswith("1") else np.array([0.9, -0.8])
                d = d / np.linalg.norm(d)
                travel = 700.0 * k + 1400.0 * k * k
                pl[n] = replace(q, x=q.x + d[0] * travel, y=q.y + d[1] * travel, rotation=q.rotation + 25 * k)
    dark = progress(i, C5[0] + 6, E_SWELL + 2, "inout")
    sx, sy = shark_xy(p)
    pl.append(Placed(_dark_spot(), sx, sy, z=250.0, scale_x=1.25, scale_y=1.6, opacity=0.55 * dark, blend="multiply",
                     tag="fx:darken2"))
    return pl, TOP_BG


r5 = CameraRig(Camera(x=40.0, y=-40.0, zoom=1.0, focus_z=sf.FOCUS["topdown"]["captain"], aperture=1.7), seed=36)
r5.push_in(C5[0], C5[1], by=1.38, x=float(SHARK_SWELL[0]) * 0.55, y=float(SHARK_SWELL[1]) * 0.4 + 60.0)
r5.focus_pull(C5[0] + 8, E_SWELL - 3, to_z=sf.FOCUS["topdown"]["shark"])

# ============================================================================ C6a: blink, half-lid, SHOCK on the bust


def c6_bust(i: int):
    """(state, moves, dx, dy, rot, stretch) of the bust in C6a."""
    t = i / fps
    if i < E_SHOCK - 4:
        return {"base": "smug"}, {}, 0.0, 0.0, 0.3 * math.sin(2 * math.pi * t / 3.0), 1.0
    if i < E_SHOCK - 2:
        return {"base": "smug", "eyes": "blink"}, {}, 0.0, 0.0, 0.0, 1.0
    if i < E_SHOCK:   # half-lid stand-in: the hooded smug lids back open, the brows starting up (anticipation)
        k = i - (E_SHOCK - 2)
        return {"base": "smug"}, {"brows": (0.0, -4.0 - 4.0 * k, 0.0)}, 0.0, 2.0 * k, -0.3 * k, 1.0
    k = i - E_SHOCK
    snap = 1.0 - 0.12 * 0.45 ** k                      # lands at 88 %, settles in 2-3 frames
    tx, ty, tr = hold_tremble(i, E_SHOCK + 2, PULL6 + 8, amp=2.4, seed=6)
    quiver = 2.5 * ((k // 2) % 2) if k > 4 else 0.0     # jaw quiver on twos through the frozen hold
    mv = {"hair": (0.0, -3.0 * 0.45 ** k, 0.0)}
    stretch = 1.0 + 0.04 * 0.45 ** k + 0.004 * quiver   # jaw overshoot on the snap, a quiver in the hold
    return {"base": "shock"}, mv, tx, -16.0 * snap + ty, -1.8 * snap + tr * 1.5, stretch


def scene_c6a(i: int, cam: Camera):
    st, mv, dx, dy, r, sy = c6_bust(i)
    return deck_behind(i / fps, cam) + bust(i, st, mv, dx=dx, dy=dy, rot=r, stretch=sy), SKY


ECU6 = bust_point((0.0, 70.0))
r6 = CameraRig(Camera(x=BX + 10, y=BY + 60, zoom=1.22, focus_z=0.0, aperture=4.8), seed=37)
r6.push_rate(C6[0], E_SHOCK, per_second=0.12)
r6.hold(E_SHOCK, zoom=1.46 * 0.93, x=float(ECU6[0]), y=float(ECU6[1]), aperture=6.5)   # snap + punch-in, same frame
r6.move(E_SHOCK, E_SHOCK + 3, "out", zoom=1.46)                                            # settles in 2-3 frames
r6.impact_shake(E_SHOCK, amp=16, decay_s=0.16, roll=0.9, zoom_kick=0.0)
r6.push_rate(E_SHOCK + 3, PULL6, per_second=0.08)
r6.move(PULL6, C6B + 1, "in", zoom=1.10, y=BY + 50)                                         # accelerating pull-out

# ============================================================================ C6b: the figure lets go, arms up, the oar flies

T_LAND = 0.25                                   # let_go time on the hand-over frame (released at 0.2 s)


def c6b_kw(i: int) -> dict:
    t = T_LAND + (i - C6B) / fps
    kw = fr.let_go_kw(t)
    idle = fr.idle_kw(t + 3.0)
    kw.update(breath=idle["breath"], wind=idle["wind"] + 0.37, tail=idle["tail"])
    return kw


def scene_c6b(i: int, cam: Camera):
    return sf.deck(i / fps, cam, surge_t0=None) + figure(c6b_kw(i)), SKY


WIDE6 = fig_point((860, 980))
r6b = CameraRig(Camera(x=float(FIG_FACE[0]), y=float(FIG_FACE[1]) + 40, zoom=3.0, focus_z=0.0, aperture=1.6), seed=38)
r6b.move(C6B, C6B + 7, "out5", zoom=1.50, x=float(WIDE6[0]) + 15, y=float(WIDE6[1]) + 10, aperture=0.9)
r6b.push_rate(C6B + 7, C6[1], per_second=0.07)

# ============================================================================ timeline

FACE_GROUPS = ("lead:bust:eyes", "lead:bust:brows", "lead:bust:mouth", "lead:bust:moustache")


def face_boxes(i: int):
    s, pl, cam, _ = timeline._raw(i)
    out = []
    for p in pl:
        if p.tag in FACE_GROUPS or p.sprite.name.startswith(("head", "hand_")):
            out.append(screen_box(p, cam))
    return out


timeline = SetTimeline(total_frames=total_frames, captions=T.captions(end_frame=total_frames))
timeline.add(SetShot(C1[0], C1B, scene_c1a, c1cam, background=SKY, name="C1a smug bust ECU, pull-out",
                     keep_clear=face_boxes, set_name="deck", card=True))
timeline.add(SetShot(C1B, C1[1], scene_c1b, r1b, background=SKY, name="C1b the wide sea", keep_clear=face_boxes,
                     set_name="wide"),
             enter=ZoomWhip(frames=5, mode="out", peak_px=230.0, travel=1.2))
timeline.add(SetShot(*C2, scene_c2, r2, background=SKY, name="C2 log ends, rack focus, surge", caption_y=0.80,
                     set_name="deck"), enter=blur_whip("down", frames=5, location=True))
timeline.add(SetShot(*C3, scene_c3, c3cam, background=SKY, name="C3 figure at the oar", keep_clear=face_boxes,
                     set_name="deck"), enter=zoom_whip("in", frames=5, peak_px=200.0))
timeline.add(SetShot(*C4, scene_c4, c4cam, background=SKY, name="C4 grin ECU", keep_clear=face_boxes,
                     set_name="deck", card=True))
timeline.add(SetShot(*C5, scene_c5, r5, background=TOP_BG, name="C5 from above", caption_y=0.50,
                     set_name="topdown"), enter=blur_whip("up", frames=5, location=True))
timeline.add(SetShot(C6[0], C6B, scene_c6a, r6, background=SKY, name="C6a shock bust", caption_y=0.915,
                     set_name="deck", card=True), enter=zoom_whip("in", frames=4, peak_px=200.0))
timeline.add(SetShot(C6B, C6[1], scene_c6b, r6b, background=SKY, name="C6b let go, the oar flies",
                     caption_y=0.915, set_name="deck"),
             enter=ZoomWhip(frames=5, mode="out", peak_px=230.0, travel=1.2))

frame_spec = timeline.frame_spec
shots = timeline.shot_ranges()

# gen_test's light finish (the drawing stays crisp), a little more grain and vignette
finish = FinishParams(ink_soften_px=0.25, unsharp_amount=0.0, rim_amount=0.0, mottle_amount=0.006,
                      mottle_size_px=40.0, chroma_blur_px=0.0, saturation=1.0, warmth=0.0,
                      black_lift=(0.0, 0.0, 0.0), bloom_threshold=0.92, bloom_amount=0.06,
                      vignette=0.11, grain_amount=0.011, grain_size_px=1.25)
caption_style = CaptionStyle(outline_px=7.0, embolden_px=2.5, shadow_px=5.0)


def prewarm():
    for e in C.EXPRS:
        for g, _ in GROUPS:
            bust_layer(e, g)
    fr.sprites()
    fr.rig()
    sun_glints()
    _dark_spot()
    for a, e in shots:
        for f in sorted({a, (a + e) // 2, e - 1}):
            frame_spec(f)
