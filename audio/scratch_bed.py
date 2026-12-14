"""Temporary animatic bed: soft sea + a quiet D-minor pad, ducked by mix.py like any music/SFX.

uv run --with numpy --with scipy --with soundfile scratch_bed.py FILM_DIR
Writes FILM_DIR/audio/work/music_raw.wav (pad) and sfx_raw.wav (sea). Not for final: real score and SFX come later.
"""
import sys, os
import numpy as np
from dsp import SR, load_film, t2s, bq, write_wav, tv_filter, hz
from sfx import pink, smooth_noise
from score import rich_drone, saw_pad

film_dir = sys.argv[1]
_, _, cue = load_film(film_dir)
N = cue["n"]
t = np.arange(N) / SR
sea = np.zeros((N, 2))
for ch in (0, 1):
    swell = 0.55 + 0.45 * np.sin(2 * np.pi * t / 5.0 + ch) * (0.8 + 0.2 * smooth_noise(N, 0.5, ch + 3))
    sea[:, ch] = tv_filter(pink(N, ch + 1), "lp", 350 + 800 * swell ** 2, 0.6) * (0.35 + 0.65 * swell)
pad = np.zeros((N, 2))
seg = 8.0  # slow Dm - Bb - F - C cycle
for k, chord in enumerate([("D3", "A3", "F4"), ("Bb2", "F3", "D4"), ("F3", "C4", "A4"), ("C3", "G3", "E4")] * 4):
    a = k * seg
    if a >= cue["dur"]:
        break
    d = min(seg + 1.0, cue["dur"] - a)
    x = saw_pad([hz(n) for n in chord], d, cutoff=900, detune=0.006, attack=1.5, release=1.0) * 0.5
    x += rich_drone([hz(n) for n in chord], d, cutoff=1200, drive=1.5, attack=1.5, release=1.0) * 0.3
    i = t2s(a)
    pad[i:i + len(x)] += x[: N - i]
# ring out gently through the tail: cosine fade from 0.4 s after the last word to silence on the last frame
f0 = min(cue["words"][-1]["end"] + 0.4, cue["dur"] - 1.0)
fade = np.clip((t - f0) / (cue["dur"] - f0), 0, 1)
fade = (0.5 + 0.5 * np.cos(np.pi * fade))[:, None]
for x in (sea, pad):
    x *= fade
    x[: t2s(0.3)] *= np.linspace(0, 1, t2s(0.3))[:, None]
import json
slug = os.path.basename(os.path.normpath(film_dir))
pp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plans", f"{slug}.json")
plan = json.load(open(pp)) if os.path.exists(pp) else {}
if plan.get("scratch_bed") == "lounge":  # temp lounge: soft electric-piano chords + plucked bass, no sea
    from score import mallet, ost_note
    sea[:] = 0
    pad[:] = 0
    prog = [("F3", "A3", "C4", "E4", "F2"), ("D3", "F3", "A3", "C4", "D2"), ("G3", "Bb3", "D4", "F4", "G2"), ("C3", "E3", "Bb3", "D4", "C2")]
    bar = 2.0
    k = 0
    while k * bar < cue["dur"]:
        a0 = k * bar
        ch = prog[k % 4]
        for beat in range(4):  # bass on each beat (walking root/fifth)
            nm = ch[4] if beat % 2 == 0 else ch[4][:-1] + str(int(ch[4][-1]) + 1)
            x = ost_note(hz(nm), 900, 0.0, 0.8, 0.45) * 0.5
            i = t2s(a0 + beat * 0.5)
            if i < N:
                pad[i:i + len(x)] += x[: N - i]
        for off in (0.0, 1.25):  # EP comping
            for j, nm in enumerate(ch[:4]):
                m = mallet(hz(nm), 1.2, 0.5)
                m = m * (1 + 0.25 * np.sin(2 * np.pi * 5.5 * np.arange(len(m)) / SR))  # tremolo
                i = t2s(a0 + off + 0.01 * j)
                if i < N:
                    seg_ = np.stack([m, m], 1)[: N - i]
                    pad[i:i + len(seg_)] += seg_ * 0.35
        k += 1
    pad[:] = pad * fade
    # near silence on the "rock alone" shots
    tim = json.load(open(os.path.join(film_dir, "timings.json")))
    shots = tim["shots"]
    g = np.ones(N)
    for n_, sh in enumerate(shots):
        if sh["id"] in plan.get("bed_silent_shots", ["S13", "S27"]):
            a_ = sh["start"]
            b_ = shots[n_ + 1]["start"] if n_ + 1 < len(shots) else cue["dur"]
            g[t2s(a_):t2s(b_)] = 0.08
    g = np.convolve(g, np.ones(t2s(0.15)) / t2s(0.15), mode="same")
    pad *= g[:, None]
    sea = pad * 0.0 + 1e-6 * np.random.default_rng(0).standard_normal(pad.shape)
work = os.path.join(film_dir, "audio", "work")
write_wav(os.path.join(work, "music_raw.wav"), bq(pad, "hp", 60) / np.abs(pad).max() * 0.5)
write_wav(os.path.join(work, "sfx_raw.wav"), sea / np.abs(sea).max() * 0.5)
print(f"scratch bed {N / SR:.3f}s")
