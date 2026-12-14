"""Camera animation: keyframed channels with easing, named moves, handheld life and set clamping.

    rig = CameraRig(Camera(x=0, y=-120, zoom=3.5, focus_z=0, aperture=0.5), seed=3)
    rig.pull_out(0, 60, zoom=0.6, y=300)              # ease-out ("out5") by default
    rig.focus_pull(80, 110, to_z=600)
    rig.push_in(130, 190, by=1.6, x=40)               # ease-in-out
    rig.orbit(130, 190, amount=260)                   # lateral move + counter-pan -> parallax shear
    rig.punch_in(200, by=1.4, at=(0, -200))           # 1-2 frame snap, spring overshoot
    rig.impact_shake(200, amp=26)
    rig.clamp_to((-1500, -1400, 1500, 2100), z=150)   # never show past the set at that depth
    cam = rig.at(i)                                    # -> core.Camera

Channels (x, y, zoom, roll, focus_z, aperture): relative moves (`by` zoom multiplier, `d...`
deltas) are additive layers and may overlap freely; absolute moves take over from wherever the
channel is, carrying its velocity (see _base). Zoom lives in log space so pushes feel even. On top of the
channels come additive events (punch-ins, shakes, orbits) and a handheld micro-drift that is on
by default so no frame is ever static.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from ..core import HEIGHT, WIDTH, Camera
from . import lens
from .anim import ease, fbm1d, shake, snap_spring
from .timebase import fps

CHANNELS = ("x", "y", "zoom", "roll", "focus_z", "aperture")


@dataclass
class _Seg:
    f0: float
    f1: float
    mode: str  # "abs" | "mul" | "add"
    value: float
    ease: str


@dataclass
class CameraRig:
    start: Camera = field(default_factory=Camera)
    handheld: float = 0.0       # jitter; measured reference = 0. 1 = ~3 px wobble, 0.12 deg roll
    idle_drift: float = 1.0     # slow smooth float (no shake) so no frame is ever static; 0 = locked off
    seed: int = 0

    def __post_init__(self):
        self.segs: dict[str, list[_Seg]] = {c: [] for c in CHANNELS}
        self.events: list = []
        self.bounds = None

    # ------------------------------------------------------------ generic keyframing
    def move(self, f0: float, f1: float, ease_name: str = "inout", **targets) -> "CameraRig":
        """Ease channels to targets over [f0, f1]. Keys: x, y, zoom, roll, focus_z, aperture
        (absolute), dx, dy, droll, dfocus_z (deltas), by (zoom multiplier)."""
        for k, v in targets.items():
            if v is None:
                continue
            if k == "by":
                self.segs["zoom"].append(_Seg(f0, f1, "mul", float(v), ease_name))
            elif k.startswith("d") and k[1:] in CHANNELS:
                self.segs[k[1:]].append(_Seg(f0, f1, "add", float(v), ease_name))
            elif k in CHANNELS:
                self.segs[k].append(_Seg(f0, f1, "abs", float(v), ease_name))
            else:
                raise KeyError(k)
        for c in CHANNELS:
            self.segs[c].sort(key=lambda s: s.f0)
        self.__dict__["_memo"] = {}
        return self

    def hold(self, f: float, **values) -> "CameraRig":
        """Jump channels to values at frame f (a cut inside a rig)."""
        return self.move(f, f, "linear", **values)

    # ------------------------------------------------------------ named moves
    def push_in(self, f0, f1, zoom=None, by=1.4, x=None, y=None, ease_name="linear", frame_ease="sine") -> "CameraRig":
        """Measured reference push: CONSTANT rate in log scale (zoom is a log channel, so "linear"
        = about +20 %/s for 1.4x over 1.7 s), no overshoot. Typical 1.2-1.6x over 1.5-2 s, belief
        beats 2-3x, reveals 4-7x in 0.8-2.7 s. The x/y re-framing eases with `frame_ease`."""
        self.move(f0, f1, ease_name, zoom=zoom, by=None if zoom is not None else by)
        return self.move(f0, f1, frame_ease, x=x, y=y)

    def push_rate(self, f0, f1, per_second=0.18, x=None, y=None) -> "CameraRig":
        """Push at a constant log rate (0.18/s = the measured median, about +20 % per second)."""
        return self.push_in(f0, f1, by=math.exp(per_second * (f1 - f0) / fps()), x=x, y=y)

    def pull_out(self, f0, f1, zoom=None, by=0.6, x=None, y=None, ease_name="out5") -> "CameraRig":
        """Hard ease-out (out5: ~88 % of the change done in the first 35 % of the move)."""
        return self.move(f0, f1, ease_name, zoom=zoom, by=None if zoom is not None else by, x=x, y=y)

    def drift(self, f0, f1, dx=30.0, dy=0.0, by=1.04, ease_name="sine") -> "CameraRig":
        """Slow creep: a small pan plus a gentle zoom, so held shots still breathe."""
        return self.move(f0, f1, ease_name, dx=dx, dy=dy, by=by)

    def focus_pull(self, f0, f1, to_z: float, ease_name="inout") -> "CameraRig":
        return self.move(f0, f1, ease_name, focus_z=to_z)

    def set_aperture(self, f0, f1, to: float, ease_name="inout") -> "CameraRig":
        return self.move(f0, f1, ease_name, aperture=to)

    def orbit(self, f0, f1, amount=240.0, pivot_z=0.0, roll=1.2, dy=0.0, ease_name="inout") -> "CameraRig":
        """Lateral camera travel of `amount` world units with a counter-pan that keeps the plane
        at `pivot_z` fixed on screen: nearer layers slide one way, farther layers the other
        (parallax shear), plus a slight banking roll."""
        self.events.append(("orbit", f0, f1, amount, pivot_z, roll, dy, ease_name))
        return self

    def punch_in(self, f, by=1.35, frames=1, at=None, overshoot=0.0, settle=0.12, stiffness=700.0,
                 damping=0.32) -> "CameraRig":
        """Snap the zoom up by `by` in one frame (frames=2 adds a single in-between), then settle
        the last `settle` fraction over 2-3 frames. No overshoot by default (measured); pass
        overshoot>0 for a cartoon spring. `at` (x, y) re-centres onto a point with the same snap."""
        self.events.append(("punch", f, by, frames, at, overshoot, stiffness, damping, settle))
        return self

    def impact_shake(self, f, amp=24.0, decay_s=0.32, freq_hz=12.0, roll=1.2, zoom_kick=0.03) -> "CameraRig":
        self.events.append(("shake", f, amp, decay_s, freq_hz, roll, zoom_kick))
        return self

    def clamp_to(self, bounds: tuple[float, float, float, float], z: float = 0.0, margin: float = 30.0) -> "CameraRig":
        """Keep the frame inside a set layer's extents (x0, y0, x1, y1 in that layer's placed
        coordinates, at depth z) at the current zoom/roll; raises the zoom if the set is too small.
        `margin` px of slack is kept for shake and handheld."""
        self.bounds = (bounds, z, margin)
        return self

    # ------------------------------------------------------------ evaluation
    # Channel model: value(t) = base(t) + sum of relative moves(t), in log space for zoom.
    #  * relative moves (by=, d...=) are additive layers, so any number may overlap and stack
    #    (a slow push plus a drift plus another push all add up);
    #  * absolute moves (zoom=, x=, ...) drive the base: a new one starts from wherever the base is
    #    at its start frame AND carries the base's velocity there (a Hermite velocity term that
    #    fades out), then eases to the value that makes the total hit its target at f1. A later
    #    absolute move therefore takes over smoothly from an earlier one still in flight.
    def _space(self, c, v):
        return math.log(max(v, 1e-4)) if c == "zoom" else v

    def _rel(self, c: str, t: float) -> float:
        tot = 0.0
        for s in self.segs[c]:
            if s.mode == "abs" or t <= s.f0:
                continue
            if s.mode == "mul":
                val = math.log(max(s.value, 1e-4)) if c == "zoom" else 0.0  # multipliers: zoom only
            else:
                val = s.value
            u = 1.0 if s.f1 <= s.f0 or t >= s.f1 else ease(s.ease, (t - s.f0) / (s.f1 - s.f0))
            tot += val * u
        return tot

    def _base(self, c: str, t: float, upto: int | None = None) -> float:
        key = (c, round(t, 4), upto)
        memo = self.__dict__.setdefault("_memo", {})
        if key in memo:
            return memo[key]
        segs = [s for s in self.segs[c] if s.mode == "abs"]
        if upto is not None:
            segs = segs[:upto]
        j = -1
        for k, s in enumerate(segs):
            if s.f0 <= t:
                j = k
        if j < 0:
            v = self._space(c, getattr(self.start, c))
        else:
            s = segs[j]
            B1 = self._space(c, s.value) - self._rel(c, s.f1)
            if s.f1 <= s.f0 or t >= s.f1:
                v = B1
            else:
                b0 = self._base(c, s.f0, j)
                cut = any(q.f1 <= q.f0 and s.f0 - 1 < q.f1 <= s.f0 for q in segs[:j])
                v0 = 0.0 if cut else b0 - self._base(c, s.f0 - 1, j)  # base velocity at f0 (none across a hold/cut)
                L = s.f1 - s.f0
                u = (t - s.f0) / L
                h10 = u * (1 - u) ** 2
                v = b0 + (B1 - b0) * ease(s.ease, u) + v0 * L * h10
        if len(memo) > 20000:
            memo.clear()
        memo[key] = v
        return v

    def _channel(self, c: str, t: float) -> float:
        v = self._base(c, t) + self._rel(c, t)
        return math.exp(v) if c == "zoom" else v

    def base(self, t: float) -> Camera:
        """Channels only (no events, no handheld, no clamp)."""
        vals = {c: self._channel(c, t) for c in CHANNELS}
        return replace(self.start, **vals)

    def at(self, t: float) -> Camera:
        cam = self.base(t)
        x, y, zoom, roll = cam.x, cam.y, cam.zoom, cam.roll
        sx, sy = cam.shake
        orbits = []  # (T, dy, pivot_z) per orbit
        for ev in self.events:
            kind = ev[0]
            if kind == "punch":
                _, f, by, frames, at, ov, k, d, st = ev
                if t < f:
                    continue
                land = f + max(0, frames - 1)
                if t >= land:
                    g = 1.0 - st * 0.45 ** (t - land)  # lands at (1 - settle), settles in 2-3 frames
                    if ov > 0:
                        g += snap_spring(t, land, 0.0, 1.0, stiffness=k, damping=d, overshoot=ov) - 1.0
                else:
                    g = (t - f + 1) / frames * (1.0 - st)
                zoom *= by ** g
                if at is not None:
                    x += (at[0] - x) * min(g, 1.15)
                    y += (at[1] - y) * min(g, 1.15)
            elif kind == "shake":
                _, f, amp, dec, fr, rl, zk = ev
                if t < f:
                    continue
                dx, dy = shake(t, f, amp, dec, fr, seed=int(f))
                sx += dx
                sy += dy
                env = math.exp(-(t - f) / fps() / dec)
                roll += rl * env * math.sin((t - f) / fps() * fr * 2 * math.pi * 0.7)
                zoom *= 1.0 + zk * env
            elif kind == "orbit":
                _, f0, f1, amount, pz, rl, ody, en = ev
                if t < f0:
                    continue
                u = ease(en, (t - f0) / max(1e-6, f1 - f0))
                T = amount * u
                x += T
                y += ody * u
                roll += rl * u * (1 if amount >= 0 else -1)  # bank into the move
                orbits.append((T, ody * u, pz))
        # idle drift: a slow, smooth float (sub-pixel per frame, no shake) so no frame is static
        if self.idle_drift > 0:
            s_ = t / fps()
            sx += self.idle_drift * 9.0 * fbm1d(s_ * 0.12, self.seed + 53, octaves=1)
            sy += self.idle_drift * 7.0 * fbm1d(s_ * 0.10, self.seed + 59, octaves=1)
            zoom *= 1.0 + self.idle_drift * 0.008 * fbm1d(s_ * 0.08, self.seed + 61, octaves=1)
        # optional handheld jitter (off by default)
        h = self.handheld
        if h > 0:
            s = t / fps()
            sx += h * 3.2 * fbm1d(s * 0.55, self.seed + 11)
            sy += h * 3.2 * fbm1d(s * 0.47, self.seed + 23)
            roll += h * 0.12 * fbm1d(s * 0.35, self.seed + 37)
            zoom *= 1.0 + h * 0.004 * fbm1d(s * 0.3, self.seed + 41)
        if self.bounds is not None:
            x, y, zoom = clamp_camera(x, y, zoom, roll, *self.bounds)
        # orbit counter-pan (Camera.pan_offset): each orbit holds ITS OWN pivot plane still on screen
        px, py = cam.pan_offset
        for T, dyy, pz in orbits:
            pf = lens.pan_factor(pz, zoom) or 0.0
            px += pf * T
            py += pf * dyy
        return replace(cam, x=x, y=y, zoom=zoom, roll=roll, shake=(sx, sy), pan_offset=(px, py))


def clamp_camera(x: float, y: float, zoom: float, roll: float, bounds, z: float = 0.0, margin: float = 30.0):
    """Return (x, y, zoom) adjusted so the rolled frame stays inside `bounds` of the layer at depth z."""
    x0, y0, x1, y1 = bounds
    r = math.radians(roll)
    c, s = abs(math.cos(r)), abs(math.sin(r))
    hw = (WIDTH * c + HEIGHT * s) / 2 + margin
    hh = (WIDTH * s + HEIGHT * c) / 2 + margin

    def fits(zm):
        m = lens.layer_scale(z, zm)
        return m is not None and m * (x1 - x0) >= 2 * hw and m * (y1 - y0) >= 2 * hh

    if not fits(zoom):
        lo, hi = zoom, zoom
        while not fits(hi) and hi < 1e3:
            hi *= 1.5
        for _ in range(40):
            mid = math.sqrt(lo * hi)
            lo, hi = (lo, mid) if fits(mid) else (mid, hi)
        zoom = hi
    m = lens.layer_scale(z, zoom)
    pan = lens.pan_factor(z, zoom)
    # screen X of layer point px = m*px - pan*cx + W/2 ; need left edge >= x0 and right edge <= x1
    xmin, xmax = (m * x0 + hw) / pan, (m * x1 - hw) / pan
    ymin, ymax = (m * y0 + hh) / pan, (m * y1 - hh) / pan
    x = min(max(x, xmin), xmax) if xmin <= xmax else (xmin + xmax) / 2
    y = min(max(y, ymin), ymax) if ymin <= ymax else (ymin + ymax) / 2
    return x, y, zoom
