"""Phone-speaker check: per-cue loudness of a stem full-range vs after a 300 Hz high-pass, and the worst
per-word speech-band (300 Hz-4 kHz) voice-to-background ratio.

uv run --with numpy --with scipy --with soundfile --with pyloudnorm phonecheck.py FILM_DIR [AUDIO_DIR]
"""
import sys, os, json
import numpy as np, soundfile as sf, pyloudnorm as pyln
from scipy import signal
from dsp import SR, load_film

film_dir = sys.argv[1]
adir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(film_dir, "audio")
_, _, cue = load_film(film_dir)
C, END = cue["cuts"], cue["dur"]
meter = pyln.Meter(SR, block_size=0.4)
hp = signal.butter(4, 300, "hp", fs=SR, output="sos")
mus = sf.read(os.path.join(adir, "music.wav"))[0]
ph = signal.sosfilt(hp, mus, axis=0)
for name, a, b in cue["music_cues"]:
    s = slice(int(a * SR), int(b * SR))
    full, hi = meter.integrated_loudness(mus[s]), meter.integrated_loudness(ph[s])
    print(f"cue {name} [{a:.2f}-{b:.2f}s]: full {full:6.1f} LUFS, >300Hz {hi:6.1f} LUFS, drop {full - hi:4.1f} LU")
bp = signal.butter(2, [300, 4000], "bp", fs=SR, output="sos")
v = signal.sosfilt(bp, sf.read(os.path.join(adir, "voice.wav"))[0].mean(1))
bg = signal.sosfilt(bp, (mus + sf.read(os.path.join(adir, "sfx.wav"))[0]).mean(1))
r = []
for w in cue["words"]:
    a, e = int(w["start"] * SR), int(w["end"] * SR)
    r.append((10 * np.log10((v[a:e] ** 2).mean() / ((bg[a:e] ** 2).mean() + 1e-15)), w["w"], w["start"]))
r.sort()
print("worst speech-band voice/background per word (dB):", [(round(x, 1), w, s) for x, w, s in r[:5]])
