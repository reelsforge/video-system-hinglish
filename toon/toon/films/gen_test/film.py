"""gen_test (10.5 s, 24 fps): the whale-test story staged with GENERATED illustrations instead of the
code-drawn rig, for a shot-for-shot comparison with whale_test_v4. Same timings.json, same shot ranges
and event frames, same captions and sound. Assets: films/gen-test/assets/ (bust in four expressions,
full figure with oar, deck plate, wide sea plate, top-down shadow plate).

    uv run python -m toon.stage.render gen_test            (from the toon/ project folder)

A single image cannot act like a rig, so the acting here is what one drawing allows: expression swaps
between registered busts, breathing scale, sway, small pose snaps, trembles, plus camera and lens.
"""
from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from toon.core import HEIGHT, WIDTH, Camera, Placed, Sprite
from toon.stage import CameraRig, Shot, Timeline, blur_whip, set_fps, zoom_whip
from toon.stage import lens, light
from toon.stage.anim import breathe, fbm1d, hold_tremble, progress, sway
from toon.stage.captions import CaptionStyle
from toon.stage.finish import FinishParams
from toon.stage.timing import load_film_timing

fps = set_fps(24)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
WHALE = ROOT / "films" / "whale-test"
ASSETS = ROOT / "films" / "gen-test" / "assets"
out_path = ROOT / "films" / "gen-test" / "out" / "gen_test.mp4"
audio = WHALE / "audio" / "mix.wav"

T = load_film_timing(WHALE / "timings.json")
W = T.words
_base = T.shot_ranges(tail_s=0.8)
total_frames = _base[-1][1]
E_RUMBLE = T.event_frame("rumble_pullout")
E_SURGE = T.event_frame("surge_C2")
E_GRIN = T.event_frame("grin_pop_chime")
E_GULLS = T.event_frame("gulls_scatter")
E_SWELL = T.event_frame("sub_swell_shadow")
E_SHOCK = T.event_frame("shock_hit_sting")


def wf(text: str) -> int:
    t = text.lower()
    return next(w for w in W if w.w.lower().strip(".,!?") == t).f0


F_RAFT, F_SWORE = wf("raft"), wf("swore")
C6_START = E_SHOCK - 4 - 2  # as whale_test v4: the blink plays sharp after a 4-frame whip
shots_c = [*_base[:4], (_base[4][0], C6_START), (C6_START, total_frames)]
(C1, C2, C3, C4, C5, C6) = shots_c
C1B = E_RUMBLE              # the pull-out whips into the wide sea plate on its fastest frame (the rumble)


# ============================================================================ assets

def _clean_alpha(rgba: np.ndarray) -> np.ndarray:
    """The generated cut-outs carry alpha 251-253 inside the figure (the set would show through ~1 %)
    and a scatter of alpha-1 specks outside: remap so the inside is solid and the specks vanish. The
    edge pixels are already dark ink, so no colour decontamination is needed."""
    out = rgba.copy()
    a = rgba[..., 3].astype(np.float32)
    out[..., 3] = np.clip((a - 8.0) / (245.0 - 8.0) * 255.0, 0, 255).astype(np.uint8)
    return out


@lru_cache(maxsize=None)
def load(name: str, ppu: float, pivot_frac=(0.5, 0.5), clean: bool = True) -> Sprite:
    im = cv2.imread(str(ASSETS / f"{name}.png"), cv2.IMREAD_UNCHANGED)
    if im.shape[2] == 3:
        rgba = np.dstack([cv2.cvtColor(im, cv2.COLOR_BGR2RGB), np.full(im.shape[:2], 255, np.uint8)])
    else:
        rgba = np.dstack([cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2RGB), im[..., 3]])
        if clean:
            rgba = _clean_alpha(rgba)
    h, w = rgba.shape[:2]
    return Sprite(name, np.ascontiguousarray(rgba), (w * pivot_frac[0], h * pivot_frac[1]), ppu)


# bust: 1744 x 2336 px drawn at 1.6 px per unit (1090 x 1460 units); pivot on the face centre
BUST_PPU = 1.6
BUST_PIV = (872 / 1744, 900 / 2336)
TOOTH_PX = (950.0, 1232.0)  # the gold tooth in bust_grin (found by colour)
FIG_PPU = 2688 / 2400.0     # the full figure is 2400 units tall (like the rig captain)
PLATE_PPU = 1.0             # plates: scaled per shot to cover the frame (see cover())


def bust(name: str) -> Sprite:
    return load(name, BUST_PPU, BUST_PIV)


def tooth_world(x0: float, y0: float, scale: float = 1.0) -> tuple[float, float]:
    sp = bust("bust_grin")
    return x0 + (TOOTH_PX[0] - sp.pivot[0]) / BUST_PPU * scale, y0 + (TOOTH_PX[1] - sp.pivot[1]) / BUST_PPU * scale


def cover(name: str, z: float, cams: list[Camera], margin: float = 1.12, centre=(0.0, 0.0)) -> float:
    """Scale for a plate centred at `centre` (depth z) so it covers the frame for every camera given."""
    sp = load(name, PLATE_PPU)
    h, w = sp.rgba.shape[:2]
    need = 0.0
    for cam in cams:
        m = lens.layer_scale(z, cam.zoom) or 1.0
        pan = lens.pan_factor(z, cam.zoom) or 1.0
        hw = (WIDTH / 2 + abs(cam.shake[0]) + abs(cam.pan_offset[0])) / m
        hh = (HEIGHT / 2 + abs(cam.shake[1]) + abs(cam.pan_offset[1])) / m
        cx, cy = pan * cam.x / m - centre[0], pan * cam.y / m - centre[1]
        need = max(need, (abs(cx) + hw) / (w / 2), (abs(cy) + hh) / (h / 2))
    return need * margin


def plate(name: str, z: float, s: float, centre=(0.0, 0.0), **kw) -> Placed:
    return Placed(load(name, PLATE_PPU), centre[0], centre[1], z=z, scale_x=s, scale_y=s, tag="set", **kw)


# ============================================================================ C1a: ECU smug bust over the deck

def c1_bust(i: int) -> str:
    return "bust_blink" if i - C1[0] in (5, 6) else "bust_smug_gpt"


def breathing(i: int, amp=0.006) -> float:
    return 1.0 + amp * breathe(i, period_s=3.2)


r1 = CameraRig(Camera(x=0.0, y=-40.0, zoom=1.55, focus_z=0.0, aperture=3.4), seed=21)
r1.push_rate(C1[0], 12, per_second=0.12)
r1.move(12, C1B, "in", zoom=1.15, y=40.0)            # (zoom >= 1.15 keeps the bust's cut-off bottom edge out of frame)           # accelerating pull-out, fastest into the whip at the rumble
S_DECK1 = None


def scene_c1(i: int, cam: Camera):
    s = breathing(i)
    return [plate("set_deck", 600, S_DECK1, centre=(260.0, 80.0)),
            Placed(bust(c1_bust(i)), 0, 0, z=0, scale_x=s, scale_y=s, rotation=0.4 * sway(i, 0.2, 1.0, seed=1),
                   tag="lead")], (40, 90, 170)


# ============================================================================ C1b: the wide sea, a tiny raft

RAFT_WIDE = ((0.53 - 0.5) * 1520, (0.57 - 0.5) * 2688)   # the tiny raft in wide_sea (plate px from centre)
r1b = CameraRig(Camera(x=0.0, y=0.0, zoom=1.0, focus_z=0.0, aperture=0.0), seed=22)
r1b.drift(C1B, C1[1], dx=-25, dy=-15, by=1.02, ease_name="linear")
S_WIDE = None


@lru_cache(maxsize=1)
def sun_path_points(n: int = 60) -> np.ndarray:
    g = cv2.imread(str(ASSETS / "wide_sea.png"), cv2.IMREAD_GRAYSCALE)
    h, w = g.shape
    ys, xs = np.nonzero(g > 245)
    keep = (ys > 0.27 * h) & (ys < 0.50 * h) & (np.abs(xs - 0.5 * w) < 0.12 * w)
    pts = np.stack([xs[keep], ys[keep]], 1)
    rng = np.random.default_rng(3)
    pts = pts[rng.choice(len(pts), size=min(n, len(pts)), replace=False)]
    return (pts - np.array([w / 2, h / 2])) / PLATE_PPU


def scene_c1b(i: int, cam: Camera):
    pl = [plate("wide_sea", 0, S_WIDE)]
    pts = sun_path_points()
    for k in range(4):  # a slow twinkle along the sun path: a few glints popping in turn
        t0 = (i // 6) * 6 - k * 6
        if t0 < 0:
            continue
        p = pts[(t0 // 6 * 7 + k * 13) % len(pts)] * S_WIDE
        g = light.glint(i, t0, float(p[0]), float(p[1]), z=-1.0, size_px=36, hold_frames=4)
        pl += g + [light.bloom_placed(q, threshold=0.5, radius_px=14.0, strength=0.5, opacity=0.6) for q in g]
    return pl, (40, 90, 170)


# ============================================================================ C2: the deck plate alone, gradient focus

r2 = CameraRig(Camera(x=-80.0, y=820.0, zoom=1.9, focus_z=0.0, aperture=0.0), seed=23)
r2.move(C2[0], C2[1], "linear", y=420.0, x=-20.0, zoom=1.7)   # low drift up along the deck


@lru_cache(maxsize=1)
def _deck_levels():
    """The deck plate premultiplied at a few gaussian blur levels (plate px sigma), for the focus gradient."""
    sp = load("set_deck", PLATE_PPU)
    img = sp.rgba[..., :3].astype(np.float32)
    sig = [0.0, 3.0, 7.0, 14.0, 26.0]
    out = []
    for s in sig:
        if s == 0:
            out.append(img)
        else:
            k = 4.0
            small = cv2.resize(img, (int(img.shape[1] / k), int(img.shape[0] / k)), interpolation=cv2.INTER_AREA)
            small = cv2.GaussianBlur(small, (0, 0), s / k)
            out.append(cv2.resize(small, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR))
    return sig, out


_C2_CACHE: dict = {}


def deck_focus_sprite(band_y: float) -> Sprite:
    """Lens-blur gradient standing in for a focus pull on a flat plate: rows near `band_y` (fraction of the
    plate height) are sharp; blur grows with distance from the band (stronger toward the near bottom)."""
    key = round(band_y, 3)
    if key in _C2_CACHE:
        return _C2_CACHE[key]
    sig, lv = _deck_levels()
    h = lv[0].shape[0]
    y = np.arange(h) / h
    d = y - band_y
    want = np.where(d > 0, 70.0 * d, 45.0 * -d)          # plate px sigma by row
    want = np.clip(want, 0, sig[-1])
    idx = np.clip(np.searchsorted(sig, want) - 1, 0, len(sig) - 2)
    t = ((want - np.take(sig, idx)) / (np.take(sig, idx + 1) - np.take(sig, idx)))[:, None, None]
    out = np.zeros_like(lv[0])
    for j in range(len(sig) - 1):
        m = (idx == j)[:, None, None]
        out += m * (lv[j] * (1 - t) + lv[j + 1] * t)
    rgba = np.dstack([np.clip(out, 0, 255).astype(np.uint8), np.full((h, out.shape[1]), 255, np.uint8)])
    sp = Sprite(f"deck_focus_{key}", rgba, load("set_deck", PLATE_PPU).pivot, PLATE_PPU)
    if len(_C2_CACHE) > 8:
        _C2_CACHE.clear()
    _C2_CACHE[key] = sp
    return sp


S_DECK2 = None


def scene_c2(i: int, cam: Camera):
    u = progress(i, F_RAFT, min(C2[1] - 4, F_RAFT + 14), "inout")   # starts as "raft" is spoken
    band = 0.88 - 0.26 * u                                          # near log ends -> far deck (still in frame)
    sp = deck_focus_sprite(round(band * 40) / 40)                   # 40 steps: cached, smooth enough
    return [Placed(sp, 0, 0, z=0, scale_x=S_DECK2, scale_y=S_DECK2, tag="set")], (40, 90, 170)


# ============================================================================ C3: the figure at the oar over the deck

F_SNAP = F_SWORE


def scene_c3(i: int, cam: Camera):
    k = i - F_SNAP
    snap = (1.0 - 0.12 * 0.45 ** k) if k >= 0 else 0.0               # 1-frame pose snap, 2-3 frame settle
    s = breathing(i, 0.008)
    rot = 0.6 * sway(i, 0.22, 1.0, seed=5) - 2.5 * snap               # sway about his feet; snap on "swore"
    fig = load("figure_oar", FIG_PPU, (0.5, 0.985))                   # pivot at his feet
    return [plate("set_deck", 600, S_DECK3, centre=(200.0, -100.0)),
            Placed(fig, 6.0 * snap, 1200.0, z=0, rotation=rot, scale_x=s, scale_y=s * (1 + 0.004 * snap),
                   tag="lead")], (40, 90, 170)


r3 = CameraRig(Camera(x=-20.0, y=-520.0, zoom=0.95, focus_z=0.0, aperture=4.0), seed=24)
r3.push_in(C3[0], C3[1], by=1.3, x=0.0, y=-640.0)
r3.orbit(C3[0], C3[1], amount=-260, pivot_z=0.0, roll=-1.0)
S_DECK3 = None


# ============================================================================ C4: punch-in on the bust, the grin

def scene_c4(i: int, cam: Camera):
    s = breathing(i)
    name = "bust_grin" if i >= E_GRIN else "bust_smug_gpt"
    pl = [plate("set_deck", 600, S_DECK1, centre=(260.0, 80.0)),
          Placed(bust(name), 0, 0, z=0, scale_x=s, scale_y=s, tag="lead")]
    if i >= E_GRIN:
        tx, ty = tooth_world(0, 0, s)
        g = light.glint(i, E_GRIN, tx, ty, z=-1.0, size_px=90, hold_frames=8)
        pl += g + [light.bloom_placed(q, threshold=0.5, radius_px=30.0, strength=0.6, opacity=0.8) for q in g]
    return pl, (40, 90, 170)


r4 = CameraRig(Camera(x=0.0, y=60.0, zoom=1.0, focus_z=0.0, aperture=3.0), seed=25)
r4.punch_in(C4[0], by=1.75, frames=1, at=(40.0, 180.0))            # nose, moustache and mouth fill the frame
r4.drift(C4[0] + 2, C4[1], dx=-20, dy=10, by=1.03, ease_name="linear")


# ============================================================================ C5: from above, the shadow

@lru_cache(maxsize=1)
def _dark_spot() -> Sprite:
    n = 256
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / (n - 1) * 2 - 1
    a = np.clip(1 - np.sqrt(xx ** 2 + yy ** 2), 0, 1) ** 1.5
    rgba = np.zeros((n, n, 4), np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = 14, 30, 60
    rgba[..., 3] = (a * 255).astype(np.uint8)
    return Sprite("dark_spot", rgba, (n / 2, n / 2), 0.1)


def scene_c5(i: int, cam: Camera):
    dark = progress(i, C5[0], E_SWELL + 2, "inout")
    pl = [plate("topdown_shadow", 0, S_TOP, rotation=0.0)]
    # the water darkens over the shot, centred on the shark (upper middle of the plate), not on him
    pl.append(Placed(_dark_spot(), 60.0, -420.0, z=-1.0, opacity=0.40 * dark, blend="multiply", tag="darken"))
    return pl, (20, 50, 120)


r5 = CameraRig(Camera(x=0.0, y=200.0, zoom=0.93, focus_z=0.0, aperture=0.0), seed=26)
r5.push_in(C5[0], C5[1], by=1.35, x=40.0, y=-260.0)               # push toward the shadow
r5.drift(C5[0], C5[1], dx=25, dy=0, by=1.0, ease_name="sine")
S_TOP = None


# ============================================================================ C6: the shock on the bust

def c6_bust(i: int) -> str:
    if i >= E_SHOCK:
        return "bust_shock"
    k = E_SHOCK - i
    return "bust_blink" if k in (3, 4) else "bust_smug_gpt"


def scene_c6(i: int, cam: Camera):
    s = breathing(i)
    tx, ty, tr = hold_tremble(i, E_SHOCK + 3, total_frames + 10, amp=2.2, seed=6)
    k = i - E_SHOCK
    recoil = (1.0 - 0.12 * 0.45 ** k) if k >= 0 else 0.0               # head back a touch on the snap
    pl = [plate("set_deck", 600, S_DECK1, centre=(260.0, 80.0)),
          Placed(bust(c6_bust(i)), tx, ty - 14.0 * recoil, z=0, rotation=tr * 1.5 - 1.5 * recoil,
                 scale_x=s * (1 + 0.02 * recoil), scale_y=s * (1 + 0.02 * recoil), tag="lead")]
    return pl, (40, 90, 170)


r6 = CameraRig(Camera(x=0.0, y=0.0, zoom=1.15, focus_z=0.0, aperture=3.4), seed=27)
r6.punch_in(E_SHOCK, by=1.3, frames=1, at=(0.0, 0.0))
r6.impact_shake(E_SHOCK, amp=16, decay_s=0.18, roll=0.9, zoom_kick=0.0)
r6.push_rate(E_SHOCK + 3, C6[1], per_second=0.10)


# ============================================================================ plate coverage (no edge ever shows)

def _cams(rig, a, b, extra=1.0):
    cams = [rig.at(f) for f in range(a, b)]
    return [replace(c, zoom=c.zoom / extra) for c in cams]


S_DECK1 = cover("set_deck", 600, _cams(r1, C1[0], C1B - 4) + _cams(r1, C1B - 4, C1B, 1.8) + _cams(r4, C4[0], C4[1]) + _cams(r6, C6[0], C6[1], 1.15),
                centre=(260.0, 80.0))
S_WIDE = cover("wide_sea", 0, _cams(r1b, C1B, C1[1]), margin=1.10)  # whole plate: a small raft on a vast sea
S_DECK2 = cover("set_deck", 0, _cams(r2, C2[0], C2[1], 1.3))
S_DECK3 = cover("set_deck", 600, _cams(r3, C3[0], C3[1], 1.25), centre=(200.0, -100.0))
S_TOP = cover("topdown_shadow", 0, _cams(r5, C5[0], C5[1], 1.3))


# ============================================================================ timeline, finish, captions

timeline = Timeline(total_frames=total_frames, captions=T.captions(end_frame=total_frames))
timeline.add(Shot(C1[0], C1B, scene_c1, r1, name="C1a smug bust ECU, pull-out"))
timeline.add(Shot(C1B, C1[1], scene_c1b, r1b, name="C1b the wide sea"), enter=zoom_whip("out", frames=5, peak_px=220.0))
timeline.add(Shot(*C2, scene_c2, r2, name="C2 deck, focus gradient"), enter=blur_whip("down", frames=5, location=True))
timeline.add(Shot(*C3, scene_c3, r3, name="C3 figure at the oar"), enter=zoom_whip("in", frames=5, peak_px=200.0))
timeline.add(Shot(*C4, scene_c4, r4, name="C4 grin ECU", caption_y=0.89))
timeline.add(Shot(*C5, scene_c5, r5, name="C5 from above", caption_y=0.56), enter=blur_whip("up", frames=5, location=True))
timeline.add(Shot(*C6, scene_c6, r6, name="C6 shock", caption_y=0.9), enter=zoom_whip("in", frames=4, peak_px=200.0))

frame_spec = timeline.frame_spec
shots = timeline.shot_ranges()

# these drawings are already finished: a LIGHT pass only (no saturation or contrast loss)
finish = FinishParams(ink_soften_px=0.25, unsharp_amount=0.0, rim_amount=0.0, mottle_amount=0.006,
                      mottle_size_px=40.0, chroma_blur_px=0.0, saturation=1.0, warmth=0.0,
                      black_lift=(0.0, 0.0, 0.0), bloom_threshold=0.92, bloom_amount=0.06,
                      vignette=0.08, grain_amount=0.008, grain_size_px=1.2)
caption_style = CaptionStyle(outline_px=7.0, embolden_px=2.5, shadow_px=5.0)


def prewarm():
    for n in ("bust_smug_gpt", "bust_blink", "bust_grin", "bust_shock"):
        bust(n)
    load("figure_oar", FIG_PPU, (0.5, 0.985))
    for n in ("set_deck", "wide_sea", "topdown_shadow"):
        load(n, PLATE_PPU)
    _deck_levels()
    sun_path_points()
    for a, e in shots:
        for f in sorted({a, (a + e) // 2, e - 1}):
            frame_spec(f)


# Whips never show a plate edge or the bust's cut-off bottom: clamp each rig (the timeline re-clamps the
# whip-swung camera to these bounds too).
BUST_BOTTOM = (2336 - 900) / BUST_PPU - 6.0   # units below the bust's pivot where the drawing ends


def _plate_bounds(name: str, s: float, centre=(0.0, 0.0)) -> tuple:
    h, w = load(name, PLATE_PPU).rgba.shape[:2]
    return (centre[0] - w * s / 2, centre[1] - h * s / 2, centre[0] + w * s / 2, centre[1] + h * s / 2)


for _r in (r1, r4, r6):
    _r.clamp_to((-2000.0, -2000.0, 2000.0, BUST_BOTTOM), z=0.0, margin=4.0)
r1b.clamp_to(_plate_bounds("wide_sea", S_WIDE), z=0.0, margin=4.0)
r2.clamp_to(_plate_bounds("set_deck", S_DECK2), z=0.0, margin=4.0)
r5.clamp_to(_plate_bounds("topdown_shadow", S_TOP), z=0.0, margin=4.0)
