"""Placeholder sound bed for the demo (proves the audio mux): a whoosh on each whip, a hit and a
sting on the impact, a low room tone. Synthesised with numpy; peaks land on the event frames."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

SR = 48000


def _whoosh(dur=0.45, up=True, seed=0):
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    noise = rng.standard_normal(n)
    t = np.linspace(0, 1, n)
    env = np.exp(-((t - 0.62) / 0.22) ** 2)  # peak late: at the cut
    out = np.zeros(n)
    for k in range(8):  # sweeping band-pass
        lo = 300 + (2600 if up else 1200) * (k / 8)
        sos = butter(2, [lo, lo * 1.6], btype="band", fs=SR, output="sos")
        seg = slice(k * n // 8, (k + 1) * n // 8)
        out[seg] = sosfilt(sos, noise)[seg]
    return out * env * 0.9


def _hit(dur=0.6):
    n = int(dur * SR)
    t = np.arange(n) / SR
    thump = np.sin(2 * np.pi * (90 * np.exp(-t * 6) + 40) * t) * np.exp(-t * 9)
    click = np.random.default_rng(3).standard_normal(n) * np.exp(-t * 60) * 0.5
    sting = sum(np.sin(2 * np.pi * f * t) for f in (660, 990, 1320)) * np.exp(-t * 4) * 0.12
    return thump + click + sting


def build(path: Path, total_frames: int, whips: list[int], impacts: list[int], fps: int = 30):
    n = int(total_frames / fps * SR) + SR
    mix = np.random.default_rng(1).standard_normal(n)
    mix = sosfilt(butter(2, 400, fs=SR, output="sos"), mix) * 0.02  # room tone
    for k, f in enumerate(whips):
        w = _whoosh(seed=k)
        s = int(f / fps * SR) - int(0.62 * len(w))
        mix[max(0, s):s + len(w)] += w[max(0, -s):][: n - max(0, s)]
    for f in impacts:
        h = _hit()
        s = int(f / fps * SR)
        mix[s:s + len(h)] += h[: n - s]
    mix /= max(1e-6, np.abs(mix).max()) / 0.7
    wavfile.write(str(path), SR, (mix * 32767).astype(np.int16))
