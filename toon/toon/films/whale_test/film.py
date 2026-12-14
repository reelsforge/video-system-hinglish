"""Whale test (10.5 s, 24 fps): six clauses, the captain rig and the three sets, staged with toon.stage.

    uv run python -m toon.stage.render whale_test            (from the toon/ project folder)

Every beat hangs on timings.json (word starts and event times, converted at 24 fps): nothing is a
hard-coded frame number. The sets and the cast go through setcache (memory-mapped sprite cache).
"""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from toon.core import Camera, Placed, WIDTH, HEIGHT
from toon.draw.rig import rot
from toon.stage import CameraRig, PoseTrack, Shot, Timeline, blur_whip, set_fps, zoom_whip
from toon.stage import lens, light
from toon.stage.anim import ease, noise1d, progress
from toon.stage.compose import screen_box
from toon.stage.timing import load_film_timing
from toon.films.whale_test import setcache

setcache.install()
from toon.films.whale_test import props, sets  # noqa: E402
from toon.films.whale_test import cast2 as cast  # noqa: E402  the redesigned captain (drop-in)
from toon.films.whale_test.palette import COBALT, SKY  # noqa: E402

fps = set_fps(24)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FILM = ROOT / "films" / "whale-test"
out_path = FILM / "out" / "whale_test.mp4"
audio = FILM / "audio" / "mix.wav"

T = load_film_timing(FILM / "timings.json")
W = T.words
_base = T.shot_ranges(tail_s=0.8)
total_frames = _base[-1][1]


def wf(i: int) -> int:
    return W[i].f0


def word_idx(text: str, after: int = 0) -> int:
    t = text.lower().strip(".,!?")
    return next(w.i for w in W if w.i >= after and w.w.lower().strip(".,!?") == t)


E_RUMBLE = T.event_frame("rumble_pullout")
E_SURGE = T.event_frame("surge_C2")
E_CREAK = T.event_frame("creak_C2")
E_GRIN = T.event_frame("grin_pop_chime")
E_GULLS = T.event_frame("gulls_scatter")
E_SWELL = T.event_frame("sub_swell_shadow")
E_SHOCK = T.event_frame("shock_hit_sting")
F_RAFT = wf(word_idx("raft"))
F_SWORE = wf(word_idx("swore"))
F_SINK = wf(word_idx("sink"))

# C6 starts early enough that the anticipation blink (2 shut + 2 half-lid) plays sharp after a
# 4-frame whip (cut + 1 landing frame) and the shock still lands on the hit event.
C6_START = E_SHOCK - 4 - 2
shots = [*_base[:4], (_base[4][0], C6_START), (C6_START, total_frames)]
(C1, C2, C3, C4, C5, C6) = shots

SKY_RGB = props.rgb(SKY)
COBALT_RGB = props.rgb(COBALT)
OAR_C3 = cast.OarPose(grip=(-360.0, -470.0), angle=32.0, spacing=240.0)


def prewarm():
    """Fill the sprite cache and every lazily built set/prop raster (the sets' own SVG disk cache) in the
    parent, by posing the first, middle and last frame of every shot, so workers never rasterise
    concurrently."""
    setcache.prewarm()
    for a, e in shots:
        for f in sorted({a, (a + e) // 2, e - 1}):
            timeline.frame_spec(f)


def lod_for(zoom: float) -> str:
    return "wide" if zoom < 0.46 else "close"


def head_point(pl: list[Placed], local=(-40.0, 30.0)) -> np.ndarray:
    """World position of a head-local point (head units, as in cast.py) on the placed head."""
    hd = [p for p in pl if p.sprite.name.startswith("head_")]
    if not hd:
        return np.array([0.0, -1000.0])
    h = hd[0]
    v = (np.asarray(local, float) - np.asarray(head_pivot(h.sprite))) * h.scale_x
    return np.array([h.x, h.y]) + rot(h.rotation) @ v


def head_pivot(sp) -> tuple[float, float]:
    """Head-local unit coordinates of a head sprite's pivot (frontal heads pivot at (0, 215), the
    three-quarter ones at cast.NECK_PIVOT)."""
    return (0.0, 215.0) if "front" in sp.name else tuple(cast.NECK_PIVOT)


def sprite_local(sp, px, py) -> tuple[float, float]:
    """Sprite pixel -> head-local units."""
    pu = head_pivot(sp)
    return pu[0] + (px - sp.pivot[0]) / sp.px_per_unit, pu[1] + (py - sp.pivot[1]) / sp.px_per_unit


def gold_tooth_local(name: str = "head_front_grin") -> tuple[float, float]:
    """Find the gold tooth in a head drawing (gold pixels in the mouth zone, below the moustache)."""
    sp = cast.build_sprites("close")[name]
    a = np.asarray(sp.rgba).astype(np.int16)
    gold = np.array(props.rgb(cast.GOLD))
    m = (np.abs(a[..., :3] - gold).sum(-1) < 60) & (a[..., 3] > 200)
    ys, xs = np.nonzero(m)
    loc = np.array([sprite_local(sp, x, y) for x, y in zip(xs[::7], ys[::7])])
    loc = loc[(loc[:, 1] > 120) & (loc[:, 1] < 220)] if len(loc) else loc
    return (float(loc[:, 0].mean()), float(loc[:, 1].mean())) if len(loc) else (0.0, 160.0)


def captain(i: int, head: str, zoom: float, **kw) -> list[Placed]:
    s = i / fps
    kw.setdefault("breath", s / 4.0)
    kw.setdefault("wind", s * 1.3)
    pl = cast.pose(head, lod=lod_for(zoom), **kw)
    if kw.get("front"):
        # the separate disc-eye parts are drawn for the 3/4 head; the frontal shock head has its own discs,
        # so drop them and carry the 10 % eye growth as a tiny head pop instead
        g = kw.get("eye_grow", 1.0)
        pl = [p for p in pl if not p.sprite.name.startswith("eye_shock")]
        if g != 1.0:
            pl = [replace(p, scale_x=p.scale_x * (1 + 0.3 * (g - 1)), scale_y=p.scale_y * (1 + 0.3 * (g - 1)))
                  if p.sprite.name.startswith("head_") else p for p in pl]
    return pl


def set_a_for(t: float, cam: Camera, light_on: bool | dict = True) -> list[Placed]:
    """Set A for this frame with the frame's real camera (the set now culls and pins its foreground with
    shake and pan_offset taken into account), with the optional daylight layers (sun shafts, the sun's
    reflection path, twinkling water glints), plus a local bloom on the glints."""
    return sets.set_a(t, cam, light=light_on)  # no extra bloom: the re-inked glints already glow


def bloom_glints(pl: list[Placed]) -> list[Placed]:
    """Localised bloom on the set's water glints / sun sparkles (any layer tagged *glint* or *sparkle*)."""
    out = []
    for p in pl:
        out.append(p)
        if ("glint" in p.tag or "sparkle" in p.tag) and p.opacity > 0.05:
            out.append(light.bloom_placed(p, threshold=0.55, radius_px=18.0, strength=0.5, opacity=0.7))
    return out


SUN_DIR = (1.0, -0.6)  # sun high on the right (sets.py): rim on the captain's sun side


def rim(pl: list[Placed], amount: float = 1.0, glow: bool = True) -> list[Placed]:
    """No alpha-derived rim any more: the redesigned captain has drawn rim variants (pose(rim=True));
    kept as a passthrough so the shot code reads the same."""
    return pl


def fleck_stream(i: int, cam: Camera, lanes, z: float = -330.0, n: int = 5, seed: int = 0) -> list[Placed]:
    """Spray flecks flying across the frame in screen-space lanes (bands of screen y as fractions),
    entering at the right edge, so they never cross the eyes. Drawn near (blurred by the lens)."""
    out = []
    rng = np.random.default_rng(seed)
    s = i / fps
    sp = props.sprites()
    for k in range(n):
        lane = lanes[k % len(lanes)]
        life = rng.uniform(0.35, 0.6)
        u = ((s / life) + rng.uniform(0, 1)) % 1.0
        sx = WIDTH * (1.15 - 1.3 * u)
        sy = HEIGHT * (rng.uniform(*lane) + 0.05 * u * u)
        wx, wy = sets.world_at(sx - cam.pan_offset[0], sy - cam.pan_offset[1], z, cam)
        m = lens.layer_scale(z, cam.zoom) or 1.0
        sc = rng.uniform(1.2, 2.6) / max(m, 0.3)
        out.append(Placed(sp[f"fleck_{k % 3}"], wx, wy, z=z, scale_x=sc, scale_y=sc, rotation=k * 50 + s * 300,
                          opacity=min(1.0, 4 * u * (1 - u) * 1.5), tag="spray"))
    return out


# ============================================================================ C1: ECU smug -> huge pull-out

def c1_head(i: int) -> str:
    k = i - C1[0]
    return "blink" if k in (5, 6) else ("half_lid" if k == 7 else "smug")


C1_KW = dict(lean=2.0, head_tilt=-2.0, oar=OAR_C3, front=True)
HEAD_C = head_point(cast.pose("smug", **C1_KW), (0.0, 40.0))  # face centre, between eyes and moustache
WIDE = sets.A_CAMS["wide_end"]

# The ECU is "orbited" so the sail sits behind his head as soft cream/lilac blobs: the camera is
# displaced by (OX, OY) with a counter-pan holding the subject plane, then unwound as it pulls out.
SAIL = (-85.0, -885.0, sets.Z_A["sail"])  # the sail's bottom-left (boom) corner, from its alpha
import os as _os
SAIL_AT = tuple(float(v) for v in _os.environ.get("SAIL_AT", "0.70,0.05").split(","))


Z_ECU = 1.84   # the frontal head fills the frame like captain2_closeup_front (head ~56 % of frame height)


def _c1_orbit():
    z0 = Z_ECU
    cam = Camera(x=float(HEAD_C[0]), y=float(HEAD_C[1]) + 20, zoom=z0)
    sx, sy = sets.screen_of(SAIL[0], SAIL[1], SAIL[2], cam)
    k = lens.pan_factor(0, z0) - lens.pan_factor(SAIL[2], z0)
    tx, ty = SAIL_AT[0] * WIDTH, SAIL_AT[1] * HEIGHT   # the sail's corner: the sail fills the top right behind his head
    return (tx - sx) / k, (ty - sy) / k


OX, OY = _c1_orbit()
PULL0 = C1[0] + 9
PULL1 = E_RUMBLE + 8    # end of the pull; the rest of the shot is the wide hold with a slow drift


def pull_curve(u: float) -> float:
    """Accelerates to its fastest exactly on the rumble event, then a hard, short ease-out (out5): 82 % of
    the log-zoom change is done by the rumble, so the small-raft wide arrives ~3 frames later and holds.
    The close/far detail crossfade (zoom 0.46 -> 0.30) passes in the fastest frames just before it."""
    up = (E_RUMBLE - PULL0) / (PULL1 - PULL0)
    up = min(max(up, 0.2), 0.8)
    a = 0.82
    if u < up:
        p = (1 - a) * 5 / (1 - up) * up / a
        return a * (u / up) ** p
    return a + (1 - a) * ease("out5", (u - up) / (1 - up))


r1 = CameraRig(Camera(x=float(HEAD_C[0]), y=float(HEAD_C[1]) + 20, zoom=Z_ECU, focus_z=0.0, aperture=3.4), seed=11)
r1.push_rate(C1[0], PULL0, per_second=0.15)
r1.move(PULL0, PULL1, pull_curve, zoom=WIDE.zoom * 1.06, x=WIDE.x, y=WIDE.y)
r1.set_aperture(PULL0, PULL1, 1.0)
r1.orbit(C1[0] - 1, C1[0] - 1, amount=OX, dy=OY, pivot_z=0.0, roll=0.0)          # displaced at the start...
r1.orbit(PULL0, E_RUMBLE - 3, amount=-OX, dy=-OY, pivot_z=0.0, roll=0.0)  # ...unwound before the LOD crossfade
r1.drift(PULL1 - 4, C1[1], dx=-90, dy=30, by=0.95, ease_name="linear")  # slow drift outward through the hold


C1_FRONT_UNTIL = E_RUMBLE + 1   # frontal head until the fastest (blurred) frame of the pull-out, then 3/4


class ViewSwitchBlur:
    """Camera wrapper: adds a radial zoom blur on the frame of a head-view switch and the one before, sized
    to the camera's own zoom speed there, so the switch hides inside the move."""

    def __init__(self, rig, frames, gain: float = 0.9, floor: float = 0.06):
        self.rig, self.frames, self.gain, self.floor = rig, set(frames), gain, floor
        self.bounds = getattr(rig, "bounds", None)

    def at(self, i):
        cam = self.rig.at(i)
        if i in self.frames:
            r = abs(math.log(max(self.rig.at(i - 1).zoom, 1e-4) / max(self.rig.at(i + 1).zoom, 1e-4))) / 2
            cam = replace(cam, zoom_blur=cam.zoom_blur + max(self.floor, self.gain * r))
        return cam


def scene_c1(i: int, cam: Camera):
    t = i / fps
    pl = set_a_for(t, cam, {"strength": 0.8})  # the re-inked light layers are strong: turned down
    pl += captain(i, c1_head(i), cam.zoom, **dict(C1_KW, front=i < C1_FRONT_UNTIL))
    if cam.zoom > 0.7:
        pl += fleck_stream(i, cam, lanes=[(0.82, 0.95), (0.70, 0.80), (0.05, 0.14)], n=4, seed=1)
    return pl, SKY_RGB


# ============================================================================ C2: deck insert (Set B)

def _surge_peak_t(period: float = 2.2) -> float:
    """Time (s) of the middle of the surge's peak state within props.surge_state's cycle (the highest
    surge sprite: surge_4 if the set has it, else the spill), measured so it follows the set's edits."""
    ts = np.linspace(0, period, 441, endpoint=False)
    keys = [props.surge_state(float(t), period)[0] for t in ts]
    peak = "surge_4" if "surge_4" in keys else "surge_2"
    hit = [t for t, k in zip(ts, keys) if k == peak]
    return float(np.mean(hit))


SURGE_T = _surge_peak_t()  # the surge peaks on the surge event
B0, B1 = sets.B_CAMS["start"], sets.B_CAMS["end"]


def scene_c2(i: int, cam: Camera):
    t = i / fps
    tb = t - E_SURGE / fps + SURGE_T     # the surge spills on the surge event
    pl = sets.set_b(tb, cam)
    k = i - E_CREAK
    for n, p in enumerate(pl):  # the knot creaks tight on the rope-creak event (1-frame snap, 2-3 frame settle)
        if p.tag == "set:knot":
            snap = (5.0 * (1 - 0.12 * 0.45 ** k) if k >= 0 else 0.0) * math.exp(-max(0, k) / 30.0)
            pl[n] = replace(p, rotation=1.2 * math.sin(2 * math.pi * t / 2.2) + snap,
                            scale_y=1.0 + (0.05 * 0.45 ** k if k >= 0 else 0.0))
    pl += feet_b(t)
    return pl, SKY_RGB


def feet_b(t: float) -> list[Placed]:
    """sets.feet_b, but with the redesigned captain's legs (sets.feet_b reads the old cast)."""
    sp = cast.build_sprites("close")
    fx, fy, fz = sets.ANCHORS_B["feet"]
    s_ = sets.ANCHORS_B["feet_scale"]
    return [Placed(sp[key], fx + dx * s_, fy + dy * s_ - 922 * s_, fz, scale_x=s_, scale_y=s_, tag="lead:feet")
            for key, dx, dy in (("leg_far", -150.0, -30.0), ("leg_near", 40.0, 0.0))]


r2 = CameraRig(replace(B0, aperture=1.6), seed=12)
r2.move(C2[0], C2[1], "linear", x=B1.x, y=B1.y, zoom=B1.zoom)
r2.focus_pull(F_RAFT, min(C2[1] - 4, F_RAFT + 14), to_z=sets.ANCHORS_B["focus_far_log_ends"][2])


# ============================================================================ C3: MCU at the oar (Set A)

def scene_c3(i: int, cam: Camera):
    t = i / fps
    head = "smug" if i >= F_SWORE else "neutral"
    k = i - F_SWORE
    sh = (1.0 - 0.12 * 0.45 ** k) if k >= 0 else 0.0      # 1-frame snap, settles in 2-3 frames
    ch = ((i - F_SINK) / fps * 1.5) % 1.0 if i >= F_SINK - 2 else 0.0
    pl = set_a_for(t, cam)
    pl += rim(captain(i, head, cam.zoom, lean=-9.0, head_tilt=-10.0 * sh, shrug=sh, chuckle=ch, oar=OAR_C3,
                      shrug_lift=80.0, chuckle_amp=14.0))
    pl += fleck_stream(i, cam, lanes=[(0.86, 0.96), (0.02, 0.10)], n=3, seed=3)
    return pl, SKY_RGB


MCU = sets.A_CAMS["mcu_oar"]
r3 = CameraRig(Camera(x=MCU.x - 40, y=MCU.y - 20, zoom=0.78, focus_z=0.0, aperture=4.0), seed=13)
r3.push_in(C3[0], C3[1], by=1.3, x=MCU.x - 10, y=MCU.y - 120)
r3.orbit(C3[0], C3[1], amount=-260, pivot_z=0.0, roll=-1.0)


# ============================================================================ C4: punch-in on the grin

C4_KW = dict(lean=1.0, oar=OAR_C3)


def c4_pl(i: int, zoom: float):
    head = "grin" if i >= E_GRIN else "smug"
    k = i - E_GRIN
    tilt = (4.0 - 6.0 * 0.12 * 0.45 ** k) if k >= 0 else -2.0
    return captain(i, head, zoom, head_tilt=tilt, front=True, **C4_KW)


MOUTH = head_point(c4_pl(E_GRIN + 10, 3.0), (0.0, 105.0))   # nose and moustache centre: mouth below it
TOOTH = gold_tooth_local("head_front_grin")                  # head-local, found in the drawing


def scene_c4(i: int, cam: Camera):
    t = i / fps
    pl = set_a_for(t, cam, False)  # extreme close-up: the sea is a soft blur, no light layers needed
    cap = c4_pl(i, cam.zoom)
    pl += cap
    if i >= E_GRIN:
        tx, ty = head_point(cap, TOOTH)
        g = light.glint(i, E_GRIN, float(tx), float(ty), z=-1.0, size_px=95, hold_frames=8)
        pl += g + [light.bloom_placed(p, threshold=0.5, radius_px=30.0, strength=0.6, opacity=0.8) for p in g]
    return pl, SKY_RGB


_r3_end = r3.at(C4[0] - 1)
r4 = CameraRig(Camera(x=_r3_end.x, y=_r3_end.y, zoom=_r3_end.zoom, focus_z=0.0, aperture=2.4), seed=14)
r4.punch_in(C4[0], by=2.7 / _r3_end.zoom, frames=1, at=(float(MOUTH[0]), float(MOUTH[1])))
r4.drift(C4[0] + 2, C4[1], dx=-25, dy=10, by=1.04, ease_name="linear")


# ============================================================================ C5: high angle (Set C)

def shadow_progress(i: int) -> float:
    """0.12 at the shot start -> 0.70 (under the logs) on the sub-swell event, still moving at the cut."""
    return 0.12 + (0.70 - 0.12) * (i - C5[0]) / max(1, E_SWELL - C5[0])


def scene_c5(i: int, cam: Camera):
    t = i / fps
    rise = progress(i, C5[0], C5[1], "linear")
    pl = sets.set_c(t, cam, shadow=shadow_progress(i), scatter_t0=E_GULLS / fps, tint=0.5)
    root = sets.ANCHORS_C["captain_root"]
    pl += cast.pose(back=True, rise=rise, breath=t / 4.0, root=root[:2], z=-150.0, lod="close")
    return pl, COBALT_RGB


CS, CE = sets.C_CAMS["start"], sets.C_CAMS["end"]
r5 = CameraRig(replace(CS, focus_z=-150.0, aperture=1.6), seed=15)
r5.push_in(C5[0], C5[1], zoom=CE.zoom, x=CE.x, y=CE.y)
r5.focus_pull(C5[0] + 12, E_SWELL - 2, to_z=sets.Z_C["shark"])


# ============================================================================ C6: the shock

BLINK0 = E_SHOCK - 4  # 2 frames shut, 2 half-lid, the snap on the hit event
HOLD = 12             # extreme close-up hold after the snap (frames)


def _near_word_start(f: int, within: int = 3) -> int:
    """Snap a frame to a word start if one is within `within` frames."""
    best = min(W, key=lambda w: abs(w.f0 - f))
    return best.f0 if abs(best.f0 - f) <= within else f


PULL6_0 = _near_word_start(E_SHOCK + HOLD)
PULL6_1 = PULL6_0 + 6


def scene_c6(i: int, cam: Camera):
    t = i / fps
    pl = set_a_for(t, cam)
    ecu = cam.zoom > 1.2   # in the extreme close-up the glow washes the beard: line only, fainter
    pl += rim(shock(i, cam.zoom), amount=0.5 if ecu else 1.0, glow=not ecu)
    pl += fleck_stream(i, cam, lanes=[(0.90, 0.98), (0.02, 0.08)], n=3, seed=6)
    return pl, SKY_RGB


def shock(i: int, zoom: float) -> list[Placed]:
    """C6 acting on the film's oar (OAR_C3, in the oarlock fork): neutral on the oar, 2 frames shut,
    2 half-lid, then the snap on the hit event with the measured settle (lands at 88 %, settles in 2-3
    frames, no overshoot): arms thrown up and out, head back, recoil, disc eyes grow 10 % over 3 frames,
    a tiny tremble through the hold, the released oar swinging away about the oarlock (slow enough that
    it is still falling when the pull-out reveals it)."""
    t = i / fps
    fr = i < FRONT_UNTIL
    if i < BLINK0:
        return captain(i, "neutral", zoom, oar=OAR_C3, front=fr)
    if i < BLINK0 + 2:
        return captain(i, "blink", zoom, oar=OAR_C3, front=fr)
    if i < E_SHOCK:
        return captain(i, "half_lid", zoom, oar=OAR_C3, front=fr)
    n = i - E_SHOCK
    ts = n / fps
    k = 1.0 - 0.12 * 0.45 ** n
    tremble = 0.6 * math.sin(t * 2 * math.pi * 9) * min(1.0, n / 3.0)
    grow = 1.0 + 0.1 * min(1.0, n / 3.0)
    near = (-10.0 - 38.0 * k + tremble, 0.97)
    far = (-170.0 + 38.0 * k - tremble, 0.97)
    # the oar flies out of his hand (cast2.shock_recoil's arc, from the film's grip): up and to screen left,
    # spinning, falling back; slowed so it is still in the air when the pull-out reveals it
    u = ts / 1.1  # not clamped: after its arc the oar keeps falling, out of frame past his left
    g0 = np.asarray(OAR_C3.grip, float)
    g = g0 + np.array([-380.0 * u, -620.0 * u + 760.0 * u * u])  # wide of his face, out past screen left
    oar = replace(OAR_C3, grip=(float(g[0]), float(g[1])), angle=OAR_C3.angle + 150.0 * u, swing=0.0)
    head = ("shock", "shock_q1", "shock", "shock_q2")[(n // 2) % 4] if n > HOLD else "shock"  # jaw quiver in the freeze
    return captain(i, head, zoom, lean=12.0 * k + tremble * 0.5, head_tilt=10.0 * k + tremble,
                   hands=("open", "open"), reach={"near": near, "far": far}, oar=oar, front=fr,
                   eye_grow=grow, root=(0.0, 2.0 * math.sin(t * 2 * math.pi * 11) * min(1.0, n / 3.0)))


FRONT_UNTIL = 10 ** 9   # set below: the view switches to 3/4 inside the fastest frame of the pull-out
_pre = shock(BLINK0, 1.0)
_snap = shock(E_SHOCK + 6, 1.0)
MCU6 = head_point(_pre, (0.0, 120.0))            # blink beat: head and shoulders
ECU6 = head_point(_snap, (0.0, 70.0))            # like captain2_closeup_shock: frontal shock head fills the frame
WIDE6 = head_point(_snap, (0.0, 30.0))           # arms up + the oar flying
Z_MCU6, Z_ECU6, Z_WIDE6 = 1.15, 1.75, 0.56

r6 = CameraRig(Camera(x=float(MCU6[0]) + 40, y=float(MCU6[1]) + 200, zoom=Z_MCU6, focus_z=0.0, aperture=3.5),
               seed=16)
r6.hold(E_SHOCK, zoom=Z_ECU6 * 0.93, x=float(ECU6[0]), y=float(ECU6[1]), aperture=3.9)  # snap + punch-in, same frame
r6.move(E_SHOCK, E_SHOCK + 3, "out", zoom=Z_ECU6)                                          # settles in 2-3 frames
r6.impact_shake(E_SHOCK, amp=16, decay_s=0.16, roll=0.9, zoom_kick=0.0)
r6.move(PULL6_0, PULL6_1, "inout", zoom=Z_WIDE6, x=float(WIDE6[0]) + 20, y=float(WIDE6[1]) + 430, aperture=2.5)
r6.push_rate(PULL6_1, C6[1], per_second=0.10)
FRONT_UNTIL = max(range(PULL6_0, PULL6_1), key=lambda f: r6.base(f).zoom / r6.base(f + 1).zoom) + 1


# ============================================================================ timeline

def face_boxes(i: int):  # noqa: D103
    s, pl, cam, _ = timeline._raw(i)
    return [screen_box(p, cam) for p in pl if p.sprite.name.startswith(("head_", "hand_", "eye_"))]


timeline = Timeline(total_frames=total_frames, captions=T.captions(end_frame=total_frames))
timeline.add(Shot(*C1, scene_c1, ViewSwitchBlur(r1, (C1_FRONT_UNTIL - 1, C1_FRONT_UNTIL)), background=SKY_RGB, name="C1 ecu-pull-out", keep_clear=face_boxes))
timeline.add(Shot(*C2, scene_c2, r2, background=SKY_RGB, name="C2 deck insert"),
             enter=blur_whip("down", frames=5, location=True))
timeline.add(Shot(*C3, scene_c3, r3, background=SKY_RGB, name="C3 oar MCU", keep_clear=face_boxes),
             enter=zoom_whip("in", frames=5, peak_px=200.0))
timeline.add(Shot(*C4, scene_c4, r4, background=SKY_RGB, name="C4 grin ECU", caption_y=0.89))
timeline.add(Shot(*C5, scene_c5, r5, background=COBALT_RGB, name="C5 high angle", caption_y=0.56),
             enter=blur_whip("up", frames=5, location=True))
timeline.add(Shot(*C6, scene_c6, ViewSwitchBlur(r6, (FRONT_UNTIL - 1, FRONT_UNTIL)), background=SKY_RGB, name="C6 shock", caption_y=0.9),
             enter=zoom_whip("in", frames=4, peak_px=200.0))

frame_spec = timeline.frame_spec
shots = timeline.shot_ranges()

# Finish for the dense flow-brushed beard: less ink softening and a slightly lighter pale rim so the ~300
# beard marks stay separate strokes at medium size instead of greying into mush.
from toon.stage.finish import FinishParams  # noqa: E402

FINISH_V4 = FinishParams(ink_soften_px=0.35, unsharp_amount=0.5, rim_amount=0.25)
# the old-cartoon pass pushed toward the reference cel look (art-director review 4, section 5)
finish = FinishParams(ink_soften_px=0.45, unsharp_amount=0.65, rim_amount=0.38, rim_px=2.6,
                      mottle_amount=0.022, mottle_size_px=34.0, mottle_speed=0.15,
                      chroma_blur_px=1.8, saturation=0.9, warmth=0.03,
                      black_lift=(0.075, 0.042, 0.028), bloom_threshold=0.80, bloom_amount=0.14,
                      vignette=0.10, grain_amount=0.012, grain_size_px=1.3)
from toon.stage.captions import CaptionStyle  # noqa: E402

caption_style = CaptionStyle(outline_px=7.0, embolden_px=2.5, shadow_px=5.0)
