"""Timing helpers for acting and camera: easing presets, snap springs, breathing, blinks, sway, shake.

All time arguments are in FRAMES (floats allowed) at the film's fps (timebase.fps()) unless a name says `_s` (seconds).
Every function is pure and deterministic (seeded), so any frame can be rendered alone, in any
order, in any worker process.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .timebase import fps

# ---------------------------------------------------------------- easing


def _clamp01(u: float) -> float:
    return 0.0 if u <= 0.0 else 1.0 if u >= 1.0 else u


EASES = {
    "linear": lambda u: u,
    "in": lambda u: u * u * u,
    "out": lambda u: 1 - (1 - u) ** 3,
    "inout": lambda u: 4 * u * u * u if u < 0.5 else 1 - (-2 * u + 2) ** 3 / 2,
    "sine": lambda u: 0.5 - 0.5 * math.cos(math.pi * u),
    # quintic out: a fast start that glides in; good for pull-outs and reveals
    "out5": lambda u: 1 - (1 - u) ** 5,
    "inout5": lambda u: 16 * u ** 5 if u < 0.5 else 1 - (-2 * u + 2) ** 5 / 2,
    "expo_in": lambda u: 0.0 if u <= 0 else 2 ** (10 * u - 10),
    "expo_out": lambda u: 1.0 if u >= 1 else 1 - 2 ** (-10 * u),
    "expo_inout": lambda u: (0.0 if u <= 0 else 1.0 if u >= 1 else
                             2 ** (20 * u - 10) / 2 if u < 0.5 else (2 - 2 ** (-20 * u + 10)) / 2),
    # slight overshoot at the end (1.7 = classic back constant)
    "back_out": lambda u: 1 + 2.70158 * (u - 1) ** 3 + 1.70158 * (u - 1) ** 2,
}


def ease(name, u: float) -> float:
    """Eased progress for u in [0, 1] (clamped). `name` is a preset name or any callable u -> 0..1."""
    if callable(name):
        return float(name(_clamp01(u)))
    return EASES[name](_clamp01(u))


def progress(t: float, t0: float, t1: float, kind: str = "inout") -> float:
    """Eased 0..1 progress of time t across [t0, t1]."""
    if t1 <= t0:
        return 1.0 if t >= t1 else 0.0
    return ease(kind, (t - t0) / (t1 - t0))


def lerp(a, b, u):
    return a + (b - a) * u


# ---------------------------------------------------------------- springs


def snap_spring(t: float, t0: float, from_, to, stiffness: float = 600.0, damping: float = 0.3,
                overshoot: float = 0.22):
    """Pose snap: at frame t0 the value jumps to `to` in ONE frame, then overshoots and settles.

    Modelled as a damped oscillator around `to` that starts at the target with a velocity kick:
        x(tau) = to + (to - from) * overshoot * k * exp(-zeta*w*tau) * sin(wd*tau)
    where w = sqrt(stiffness) rad/s, zeta = damping (ratio, 0..1), wd = w*sqrt(1-zeta^2), tau in
    seconds since t0, and k normalises so the first peak is exactly `overshoot` of the jump.
    Defaults (w ~ 24.5 rad/s ~ 3.9 Hz, zeta 0.3) give a ~0.13 s first overshoot and settle in ~0.5 s.
    Works on scalars, tuples and numpy arrays.
    """
    f = np.asarray(from_, dtype=float)
    g = np.asarray(to, dtype=float)
    if t < t0:
        out = f
    else:
        tau = (t - t0) / fps()
        w = math.sqrt(max(stiffness, 1e-6))
        z = min(max(damping, 0.0), 0.99)
        wd = w * math.sqrt(1 - z * z)
        t_peak = math.atan2(wd, z * w) / wd  # first maximum of e^{-zwt} sin(wd t)
        k = 1.0 / (math.exp(-z * w * t_peak) * math.sin(wd * t_peak))
        out = g + (g - f) * overshoot * k * math.exp(-z * w * tau) * math.sin(wd * tau)
    return float(out) if out.ndim == 0 else out


def spring_step(t: float, t0: float, from_, to, stiffness: float = 120.0, damping: float = 0.45):
    """A softer spring that travels from `from_` to `to` (does not snap). Step response of a damped
    oscillator; useful for secondary motion (a hat or beard catching up)."""
    f = np.asarray(from_, dtype=float)
    g = np.asarray(to, dtype=float)
    if t < t0:
        out = f
    else:
        tau = (t - t0) / fps()
        w = math.sqrt(stiffness)
        z = min(max(damping, 0.0), 0.99)
        wd = w * math.sqrt(1 - z * z)
        e = math.exp(-z * w * tau) * (math.cos(wd * tau) + z * w / wd * math.sin(wd * tau))
        out = g + (f - g) * e
    return float(out) if out.ndim == 0 else out


# ---------------------------------------------------------------- smooth noise


def _hash01(i: int, seed: int) -> float:
    x = (i * 374761393 + seed * 668265263) & 0xFFFFFFFF
    x = ((x ^ (x >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((x ^ (x >> 16)) & 0xFFFFFF) / float(0xFFFFFF)


def noise1d(x: float, seed: int = 0) -> float:
    """Smooth value noise in [-1, 1], period-free, C1-continuous."""
    i = math.floor(x)
    u = x - i
    u = u * u * (3 - 2 * u)
    a = _hash01(i, seed) * 2 - 1
    b = _hash01(i + 1, seed) * 2 - 1
    return a + (b - a) * u


def fbm1d(x: float, seed: int = 0, octaves: int = 3) -> float:
    """Fractal noise in roughly [-1, 1]."""
    tot, amp, norm = 0.0, 1.0, 0.0
    for o in range(octaves):
        tot += amp * noise1d(x * (2 ** o), seed + 101 * o)
        norm += amp
        amp *= 0.5
    return tot / norm


# ---------------------------------------------------------------- acting helpers


def breathe(t: float, period_s: float = 3.4, amp: float = 1.0, phase: float = 0.0) -> float:
    """Breathing curve in [-amp, amp]: quicker inhale, slower exhale. Use for chest scale_y
    (e.g. 1 + 0.012 * breathe(i)) and a small head bob."""
    u = ((t / fps()) / period_s + phase) % 1.0
    if u < 0.4:  # inhale: -1 -> 1
        return amp * -math.cos(math.pi * u / 0.4)
    return amp * math.cos(math.pi * (u - 0.4) / 0.6)  # exhale: 1 -> -1


def chest_heave(t: float, rate_hz: float = 1.6, amp: float = 1.0) -> float:
    """Fast heaving for anger or exhaustion."""
    return amp * math.sin(2 * math.pi * rate_hz * t / fps()) ** 2 * 2 - amp


@dataclass
class BlinkScheduler:
    """Deterministic blinks: one every `mean_gap_s` (+/- jitter), each `dur_frames` long, with an
    occasional double blink. `closed(t)` -> bool, `amount(t)` -> 0..1 lid closure."""

    seed: int = 1
    mean_gap_s: float = 2.8
    jitter: float = 0.45
    dur_frames: int = 4
    double_chance: float = 0.18
    first_s: float = 0.9

    def _starts(self, upto: float):
        rng = np.random.default_rng(self.seed)
        t = self.first_s * fps()
        starts = []
        while t <= upto + self.dur_frames:
            starts.append(t)
            if rng.random() < self.double_chance:
                starts.append(t + self.dur_frames + 2)
            t += self.mean_gap_s * fps() * (1 + self.jitter * (rng.random() * 2 - 1))
        return starts

    def amount(self, t: float) -> float:
        for s in self._starts(t):
            if s <= t < s + self.dur_frames:
                u = (t - s + 0.5) / self.dur_frames
                return min(1.0, 1.6 * (1.0 - abs(2 * u - 1)))
        return 0.0

    def closed(self, t: float) -> bool:
        return self.amount(t) > 0.5


def sway(t: float, freq_hz: float = 0.35, amp: float = 1.0, seed: int = 0, gust: float = 0.5) -> float:
    """Wind/sway oscillator: a sine with slow gusting amplitude and noise wobble, in [-amp, amp]-ish.
    Use for hair, flags, sails, grass, hanging lamps (rotation degrees or x offset)."""
    s = t / fps()
    g = 1.0 + gust * fbm1d(s * 0.4, seed + 7)
    return amp * g * (0.8 * math.sin(2 * math.pi * freq_hz * s + seed) + 0.2 * noise1d(s * 3.0, seed))


def shake(t: float, t0: float, amp: float = 20.0, decay_s: float = 0.35, freq_hz: float = 13.0,
          seed: int = 0) -> tuple[float, float]:
    """Decaying impact shake (dx, dy) starting at frame t0. Zero before t0."""
    if t < t0:
        return 0.0, 0.0
    s = (t - t0) / fps()
    env = math.exp(-s / decay_s)
    ph = s * freq_hz
    dx = amp * env * (0.7 * math.sin(2 * math.pi * ph + 0.3) + 0.3 * noise1d(ph * 1.7, seed))
    dy = amp * env * (0.7 * math.cos(2 * math.pi * ph * 0.83 + 1.1) + 0.3 * noise1d(ph * 1.9, seed + 3))
    return dx, dy


def tremble(t: float, amp: float = 2.0, seed: int = 0) -> tuple[float, float]:
    """Continuous fine trembling (fear/freeze)."""
    s = t / fps()
    return amp * noise1d(s * 18, seed), amp * noise1d(s * 21, seed + 9)


def hold_or_change(t: float, every_s: tuple[float, float] = (0.3, 0.8), n: int = 3, seed: int = 0) -> int:
    """Pick a sub-expression index that changes every 0.3-0.8 s (the guide's face-change rate)."""
    rng = np.random.default_rng(seed)
    acc, k = 0.0, 0
    target = t / fps()
    while True:
        acc += rng.uniform(*every_s)
        if acc > target:
            return k % n
        k += 1


# ---------------------------------------------------------------- acting tracks


def hold_tremble(t: float, t0: float, t1: float, amp: float = 2.5, fade_s: float = 0.15, seed: int = 0,
                 rot_amp: float = 0.6) -> tuple[float, float, float]:
    """Fine trembling only inside [t0, t1) frames (a frozen, shaking hold), faded in and out.
    Returns (dx, dy, drot_degrees)."""
    if t < t0 or t >= t1:
        return 0.0, 0.0, 0.0
    f = fade_s * fps()
    env = min(1.0, (t - t0) / max(f, 1e-6), (t1 - t) / max(f, 1e-6))
    dx, dy = tremble(t, amp, seed)
    return dx * env, dy * env, rot_amp * env * noise1d(t / fps() * 16, seed + 5)


@dataclass
class PoseState:
    name: str
    rot: float = 0.0
    dx: float = 0.0
    dy: float = 0.0
    sx: float = 1.0
    sy: float = 1.0
    since: float = 0.0     # frames since the current pose started
    key_frame: float = 0.0


@dataclass
class _PoseKey:
    frame: float
    name: str
    rot: float | None
    dx: float | None
    dy: float | None
    sx: float | None
    sy: float | None
    overshoot: float
    squash: float


class PoseTrack:
    """Named poses/heads keyed to frames. Each key switches the pose name in ONE frame and moves
    its transform (rot, dx, dy, sx, sy) to new targets: by default the measured snap (lands at
    88 %, settles in 2-3 frames, no overshoot; `inbetween=True` adds one half-way frame). Pass
    overshoot>0 (per track or per key) for a cartoon spring; residuals from earlier keys sum, so
    rapid face changes stay alive. Each switch also rings a small volume-preserving squash.

        heads = PoseTrack("neutral")
        heads.key_word(words, 19, "grin", rot=-4, dy=-10, squash=0.08)     # on "He grins."
        heads.key_event(timing.events, "grin_pop_chime", "grin_glint")
        st = heads.at(i)  ->  PoseState(name, rot, dx, dy, sx, sy, since)
    Values passed as None keep the previous target.
    """

    CH = ("rot", "dx", "dy", "sx", "sy")

    def __init__(self, default: str = "neutral", stiffness: float = 650.0, damping: float = 0.3,
                 overshoot: float = 0.0, squash: float = 0.03, settle_s: float = 0.7, settle: float = 0.12,
                 inbetween: bool = False, **start):
        self.default = default
        self.stiffness, self.damping = stiffness, damping
        self.overshoot, self.squash, self.settle_s = overshoot, squash, settle_s
        self.settle, self.inbetween = settle, inbetween
        self.start = {"rot": 0.0, "dx": 0.0, "dy": 0.0, "sx": 1.0, "sy": 1.0}
        self.start.update({k: float(v) for k, v in start.items() if k in self.start})
        self.keys: list[_PoseKey] = []

    def key(self, frame: float, name: str, rot=None, dx=None, dy=None, sx=None, sy=None,
            overshoot: float | None = None, squash: float | None = None) -> "PoseTrack":
        self.keys.append(_PoseKey(float(frame), name, rot, dx, dy, sx, sy,
                                  self.overshoot if overshoot is None else overshoot,
                                  self.squash if squash is None else squash))
        self.keys.sort(key=lambda k: k.frame)
        return self

    def key_word(self, words, index: int, name: str, lead_frames: int = 1, **kw) -> "PoseTrack":
        """Key on a word: lands `lead_frames` before the word's start frame (acting leads the voice)."""
        w = words[index]
        f0 = w.f0 if hasattr(w, "f0") else int(round(w["start"] * fps()))
        return self.key(max(0, f0 - lead_frames), name, **kw)

    def key_event(self, events, event_id: str, name: str, **kw) -> "PoseTrack":
        ev = events[event_id] if isinstance(events, dict) else next(e for e in events if
                                                                     (e.id if hasattr(e, "id") else e["id"]) == event_id)
        f = ev.frame if hasattr(ev, "frame") else ev["frame"]
        return self.key(f, name, **kw)

    def at(self, t: float) -> PoseState:
        tgt = dict(self.start)
        name, kf = self.default, 0.0
        resid = {c: 0.0 for c in self.CH}
        q = 0.0
        settle = self.settle_s * fps() * 2.5
        for k in self.keys:
            if k.frame > t:
                break
            prev = dict(tgt)
            for c in self.CH:
                v = getattr(k, c)
                if v is not None:
                    tgt[c] = float(v)
            name, kf = k.name, k.frame
            if t - k.frame < settle:
                dt = t - k.frame
                for c in self.CH:
                    if tgt[c] != prev[c]:
                        if self.inbetween and dt < 1:          # optional single in-between frame
                            resid[c] += (prev[c] - tgt[c]) * 0.5
                            continue
                        land = 1.0 if self.inbetween else 0.0
                        # measured: snap lands at (1 - settle) and settles in 2-3 frames, no overshoot
                        resid[c] += (prev[c] - tgt[c]) * self.settle * 0.45 ** max(0.0, dt - land)
                        if k.overshoot > 0:
                            resid[c] += snap_spring(t, k.frame + land, prev[c], tgt[c], self.stiffness,
                                                    self.damping, k.overshoot) - tgt[c]
                q += k.squash * math.exp(-dt / 2.0) * math.cos(math.pi * dt / 2.0)  # 3-4 frame squash ring
        st = PoseState(name=name, since=t - kf, key_frame=kf, **{c: tgt[c] + resid[c] for c in self.CH})
        st.sy *= 1.0 + q
        st.sx /= 1.0 + q
        return st
