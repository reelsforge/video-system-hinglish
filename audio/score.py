"""Synthesised score that follows the film's cuts -> FILM_DIR/audio/work/music_raw.wav (48 kHz stereo, full film length).

uv run --with numpy --with scipy --with soundfile score.py FILM_DIR

Cue A (start -> S5): D-minor pedal drone with a saturated mid-register doubling (phone-audible), humanised
         ostinato (detuned Karplus-Strong through a body filter + felt-mallet layer, small room), chord changes on
         the cuts; ostinato rests under the S3 "No engine." hard cut and returns rising through S4 (Gm -> A).
         Motif D-F-A-G-E stated on a bowed lead, answered G-Bb-D-C-A in S4.
Cue B (S5): sub drone + heartbeat (with a 540-620 Hz knock), darkened Eb-tinged mid drone, motif fragmented.
Cue C (S6): Bb-major swell with slow filter opening and stereo bloom resolving to D major on DAY 101, motif
         resolved in major (D-F#-A-G-F#), brighter ostinato, ring-out faded to silence on the last frame.
"""
import sys, os
import numpy as np
from scipy import signal
from dsp import SR, load_film, t2s, fade_env, adsr, bq, pan, reverb_ir, convolve_st, place, hz, write_wav, tv_filter

rng = np.random.default_rng(7)


def pluck(f, dur=0.9, bright=2500, decay=0.9965, body=0.35):
    """Karplus-Strong plucked string with a soft sine body; dur seconds incl. release."""
    n = t2s(dur)
    # y[n] = x[n] + g/2 (y[n-Ni] + y[n-Ni-1]); the two-tap average adds half a sample of delay
    Ni = int(SR / f - 0.5)
    exc = np.zeros(n)
    burst = bq(rng.standard_normal(Ni), "lp", bright, 0.6)
    exc[:Ni] = burst * np.hanning(Ni) * 1.5
    a = np.zeros(Ni + 2)
    a[0], a[Ni], a[Ni + 1] = 1.0, -decay * 0.5, -decay * 0.5
    y = signal.lfilter([1.0], a, exc)
    t = np.arange(n) / SR
    y = y / (np.abs(y).max() + 1e-9)
    y += body * np.sin(2 * np.pi * f * t) * np.exp(-t / 0.35) * (1 - np.exp(-t / 0.004))
    return y * fade_env(n, t2s(0.002), t2s(0.12))


def saw_pad(freqs, dur, cutoff=1800, detune=0.006, attack=0.6, release=0.8, hmax=4000):
    """Additive band-limited detuned saw pad (stereo: one detuned copy per side)."""
    n = t2s(dur)
    t = np.arange(n) / SR
    out = np.zeros((n, 2))
    for f in freqs:
        for ch, d in ((0, 1 - detune), (1, 1 + detune)):
            ff = f * d
            ph = rng.uniform(0, 2 * np.pi)
            k = 1
            while k * ff < min(hmax, cutoff * 2.5):
                g = (1 / k) * (1 / (1 + (k * ff / cutoff) ** 4))  # gentle 4th-order-ish rolloff
                out[:, ch] += g * np.sin(2 * np.pi * k * ff * t + ph * k)
                k += 1
    out /= max(1, len(freqs))
    return out * adsr(n, attack, 1.0, 1.0, release)[:, None]


def sine_tone(f, dur, attack=0.5, release=0.6, f_end=None):
    n = t2s(dur)
    fr = np.full(n, f) if f_end is None else np.geomspace(f, f_end, n)
    ph = 2 * np.pi * np.cumsum(fr) / SR
    return np.sin(ph) * adsr(n, attack, 1.0, 1.0, release)


def thump(f0=62, f1=38, dur=0.32, amp=1.0):
    n = t2s(dur)
    t = np.arange(n) / SR
    fr = f1 + (f0 - f1) * np.exp(-t / 0.05)
    y = np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-t / 0.09) * (1 - np.exp(-t / 0.003))
    return amp * y * fade_env(n, 0, t2s(0.03))


def body_filter(x):
    """Small wooden-body resonances + soft top: takes the raw-string edge off Karplus-Strong."""
    x = bq(x, "peak", 220, 1.4, 4.0)
    x = bq(x, "peak", 560, 1.8, 3.0)
    x = bq(x, "peak", 1300, 2.0, 2.0)
    return bq(x, "lp", 3200, 0.6)


def mallet(f, dur, vel=1.0):
    """Soft felt-mallet layer: fundamental + inharmonic 4x partial, quick bloom and decay."""
    n = t2s(dur)
    t = np.arange(n) / SR
    y = np.sin(2 * np.pi * f * t) * np.exp(-t / 0.28) + 0.22 * np.sin(2 * np.pi * f * 3.98 * t) * np.exp(-t / 0.04)
    y *= 1 - np.exp(-t / 0.006)
    return vel * y * fade_env(n, 0, t2s(0.08))


def ost_note(f, br, pan_pos, vel=1.0, dur=0.8):
    """Humanised ostinato note: two plucks detuned +-4 cents (chorus), body filter, mallet layer underneath."""
    c = 2 ** (4 / 1200)
    a = body_filter(pluck(f / c, dur, bright=br * (0.85 + 0.3 * vel)))
    b = body_filter(pluck(f * c, dur, bright=br * (0.85 + 0.3 * vel)))
    st = pan(a, np.clip(pan_pos - 0.25, -1, 1)) + pan(b, np.clip(pan_pos + 0.25, -1, 1))
    st *= 0.5
    st += pan(mallet(f, dur, 0.55), pan_pos * 0.5)
    return st * vel


def bowed(f, dur, attack=0.09, release=0.18, vib=0.004, bright=1.0):
    """Bowed/breathy lead for the motif: additive harmonics, delayed vibrato, a little bow noise."""
    n = t2s(dur)
    t = np.arange(n) / SR
    vdepth = vib * np.clip((t - 0.15) / 0.25, 0, 1)
    fr = f * (1 + vdepth * np.sin(2 * np.pi * 5.3 * t + rng.uniform(0, 6)))
    ph = 2 * np.pi * np.cumsum(fr) / SR
    y = sum((1 / k ** (1.5 / bright)) * np.sin(k * ph) for k in range(1, 9) if k * f < 4500)
    y += bq(rng.standard_normal(n), "bp", min(2 * f, 3000), 2.0) * 0.06
    return y * adsr(n, attack, 0.6, 0.85, release)


def rich_drone(freqs, dur, cutoff=1400, drive=2.2, attack=1.0, release=0.4):
    """Harmonically rich mid-register doubling of the drone: saw stack, gentle tanh saturation, 250 Hz-1.6 kHz."""
    x = saw_pad(freqs, dur, cutoff=cutoff, detune=0.005, attack=attack, release=release)
    x = np.tanh(drive * x / (np.abs(x).max() + 1e-9)) / np.tanh(drive)
    x = bq(bq(x, "hp", 250, 0.7), "lp", 1600, 0.7)
    return x


def knock(f=620, dur=0.12, amp=1.0):
    """Upper component of the heartbeat so it reads on phone speakers."""
    n = t2s(dur)
    t = np.arange(n) / SR
    y = np.sin(2 * np.pi * f * t * (1 - 0.15 * t / dur)) * np.exp(-t / 0.022)
    y += bq(rng.standard_normal(n), "bp", f * 1.3, 2.5) * np.exp(-t / 0.012) * 0.5
    y *= 1 - np.exp(-t / 0.0015)
    return amp * y * fade_env(n, 0, t2s(0.02))


def motif(buf, notes, t0, level, pan_pos=0.0, **kw):
    """notes: [(name, beats_seconds)] played legato from t0."""
    t = t0
    for nm, d in notes:
        if nm:
            place(buf, pan(bowed(hz(nm), d + 0.12, **kw), pan_pos) * level, t)
        t += d
    return t


def main(film_dir):
    film, tim, cue = load_film(film_dir)
    C = cue["cuts"]  # S1..S6 start times
    END, N, stamp = cue["dur"], cue["n"], cue["stamp"]
    pad_len = N + t2s(3)
    Z = lambda: np.zeros((pad_len, 2))
    dry = Z()      # drones, pads, bass (A + C)
    ost = Z()      # ostinato (gets its own short room before the hall)
    lead = Z()     # motif
    swell = Z()    # cue C swell (filter opening + stereo bloom)
    sub_b = Z()    # cue B sub material (low-passed hard)
    mid_b = Z()    # cue B mid material (darkened, but kept above 300 Hz for phones)
    hum = np.random.default_rng(23)  # humanisation

    # ---------------- Cue A: drone (D pedal) + mid-register doubling ----------------
    a_end = C[4]
    drone = saw_pad([hz("D2"), hz("A2")], a_end + 0.25, cutoff=420, detune=0.004, attack=1.2, release=0.35)
    lfo = 1 + 0.25 * np.sin(2 * np.pi * 0.23 * np.arange(len(drone)) / SR)
    place(dry, drone * lfo[:, None] * 0.3, 0.0)
    mid = rich_drone([hz("D3"), hz("A3"), hz("D4")], a_end + 0.25, attack=1.4)
    lfo2 = 1 + 0.18 * np.sin(2 * np.pi * 0.17 * np.arange(len(mid)) / SR + 1.0)
    place(dry, mid * lfo2[:, None] * 0.4, 0.0)
    # low root pluck that marks the S3 hard cut (ostinato rests under "No engine.")
    place(dry, pan(pluck(hz("D2"), 1.4, bright=900, decay=0.998, body=0.8), 0) * 0.55, C[2])
    place(dry, pan(mallet(hz("D3"), 1.2, 0.5) + mallet(hz("A3"), 1.2, 0.3), 0) * 0.35, C[2] + 0.01)

    # ---------------- Cue A: ostinato (humanised, two timbres) ----------------
    step = 0.15  # 16ths at 100 bpm
    pattern = [0, 1, 2, 1, 3, 1, 2, 1]
    chords = [  # (start, end, tones, brightness, level)
        (0.0, C[1], ["D3", "A3", "D4", "F4"], 1800, 0.30),
        (C[1], C[2], ["Bb2", "F3", "Bb3", "D4"], 2000, 0.32),
        (C[3], C[3] + 1.3, ["G2", "D3", "G3", "Bb3"], 2100, 0.34),
        (C[3] + 1.3, C[4] - 0.05, ["A2", "E3", "A3", "C#4"], 2600, 0.38),
    ]
    k = 0
    for s, e, tones, br, lvl in chords:
        t = s
        while t < e - 0.02:
            note = tones[pattern[k % 8]]
            acc = 1.0 if k % 4 == 0 else 0.62
            g = lvl * acc * min(1.0, 0.35 + t / 0.9)
            if s >= C[3]:
                g *= 0.85 + 0.35 * (t - C[3]) / max(0.1, C[4] - C[3])
            vel = float(np.clip(1 + 0.15 * hum.standard_normal(), 0.7, 1.25))
            jit = 0.008 * hum.standard_normal()
            p = 0.45 if k % 2 else -0.45
            place(ost, ost_note(hz(note), br, p, vel) * g * 1.4, max(0.0, t + jit))
            t += step
            k += 1

    # ---------------- motif (cue A statement, answered rising through S4) ----------------
    motif(lead, [("D4", 0.42), ("F4", 0.42), ("A4", 0.62), ("G4", 0.32), ("E4", 0.75)], 0.25, 0.28, -0.15)
    motif(lead, [("G4", 0.36), ("Bb4", 0.36), ("D5", 0.5), ("C5", 0.28), ("A4", 0.9)], C[3] + 0.15, 0.28, 0.15)

    # ---------------- Cue B: sub drone + heartbeat, darkened mid layer, fragmented motif ----------------
    b0, b1 = C[4], C[5]
    bl = b1 - b0 + 0.35
    sub = sine_tone(hz("D1"), bl, attack=0.15, release=0.35) * 0.9 + sine_tone(hz("D2"), bl, attack=0.3, release=0.35) * 0.35
    sub *= 1 + 0.2 * np.sin(2 * np.pi * 0.5 * np.arange(len(sub)) / SR)
    place(sub_b, pan(sub, 0) * 0.5, b0 - 0.05)
    dark = saw_pad([hz("D2"), hz("Eb2"), hz("A1")], bl, cutoff=260, detune=0.008, attack=0.4, release=0.35)
    place(sub_b, dark * 0.35, b0 - 0.05)
    darkmid = rich_drone([hz("D3"), hz("Eb3"), hz("A3")], bl, cutoff=900, drive=2.8, attack=0.35, release=0.35)
    place(mid_b, darkmid * 0.55, b0 - 0.05)
    beat = b0 + 0.06
    while beat < b1 - 0.3:
        place(sub_b, pan(thump(66, 40, 0.3, 1.0), 0) * 0.9, beat)
        place(sub_b, pan(thump(58, 38, 0.3, 0.65), 0) * 0.9, beat + 0.24)
        place(mid_b, pan(knock(620, 0.12, 1.0), 0) * 0.9, beat)
        place(mid_b, pan(knock(540, 0.12, 0.65), 0) * 0.9, beat + 0.24)
        beat += 0.82
    motif(mid_b, [("D4", 0.5), ("F4", 0.55), (None, 0.35), ("Eb4", 0.9)], b0 + 0.2, 0.5, 0.0, vib=0.006, bright=0.6)

    # ---------------- Cue C: warm major lift ----------------
    c0 = C[5]
    sw1 = saw_pad([hz("Bb2"), hz("F3"), hz("D4"), hz("Bb3")], stamp - c0 + 0.5, cutoff=3200, detune=0.009, attack=0.7, release=0.5)
    place(swell, sw1 * 0.62, c0 - 0.1)
    sw2 = saw_pad([hz("D3"), hz("A3"), hz("F#4"), hz("D4")], END - stamp + 0.12, cutoff=3200, detune=0.009, attack=0.25, release=0.75)
    place(swell, sw2 * 0.7, stamp - 0.12)
    bass = sine_tone(hz("Bb1"), stamp - c0 + 0.2, 0.5, 0.25)
    place(dry, pan(bass, 0) * 0.45, c0 - 0.1)
    place(dry, pan(sine_tone(hz("D2"), END - stamp + 0.08, 0.15, 0.8), 0) * 0.45, stamp - 0.08)
    pat_c = [["Bb3", "F4", "Bb4", "D5"], ["D4", "A4", "D5", "F#5"]]
    t, k = c0 + 0.3, 0
    o_end = END - 0.6
    while t < o_end:
        tones = pat_c[0] if t < stamp - 0.05 else pat_c[1]
        acc = 1.0 if k % 4 == 0 else 0.6
        g = 0.26 * acc * min(1.0, (t - c0) / 0.8) * (1.0 if t < o_end - 0.8 else (o_end - t) / 0.8 * 0.8 + 0.2)
        vel = float(np.clip(1 + 0.15 * hum.standard_normal(), 0.7, 1.25))
        place(ost, ost_note(hz(tones[pattern[k % 8]]), 4200, 0.5 if k % 2 else -0.5, vel, 0.9) * g, t + 0.008 * hum.standard_normal())
        t += step
        k += 1
    # motif resolved in major: Bb-major rise into the stamp, then the D-major statement landing on DAY 101
    motif(lead, [("Bb3", 0.32), ("D4", 0.32), ("F4", 0.4)], c0 + 0.35, 0.18, 0.1)
    motif(lead, [("D4", 0.26), ("F#4", 0.26), ("A4", 0.4), ("G4", 0.26), ("F#4", 1.3)], stamp, 0.24, -0.1)
    for i, (nm, p) in enumerate((("D5", -0.3), ("F#5", 0.3), ("A5", -0.1), ("D4", 0.1))):
        place(dry, pan(pluck(hz(nm), 2.4, bright=5000, decay=0.9985, body=0.5), p) * 0.28, stamp + 0.012 * i)

    # ---------------- bus processing ----------------
    tt = np.arange(pad_len) / SR
    # cue C swell: slow filter opening and stereo bloom
    open_f = 450 * (2600 / 450) ** np.clip((tt - c0) / (stamp + 0.8 - c0), 0, 1)
    swell = tv_filter(swell, "lp", open_f, 0.8)
    m_, s_ = (swell[:, 0] + swell[:, 1]) / 2, (swell[:, 0] - swell[:, 1]) / 2
    width = 0.25 + 1.05 * np.clip((tt - c0) / (stamp + 0.5 - c0), 0, 1)
    swell = np.stack([m_ + s_ * width, m_ - s_ * width], axis=1)
    # ostinato: a touch of small room
    ost = ost + convolve_st(ost, reverb_ir(0.6, 0.006, 6000, seed=5))[:pad_len] * 0.22
    sub_b = bq(sub_b, "lp", 320, 0.8)            # muffled sub world
    mid_b = bq(bq(mid_b, "lp", 1100, 0.7), "hp", 280)  # darkened but phone-audible
    x = dry + ost + lead + swell + sub_b + mid_b
    x = bq(x, "hp", 32)
    x = bq(x, "ls", 150, 0.7, -4.0)     # lighter low end: small speakers get the mids, big ones still get weight
    x = bq(x, "peak", 2600, 0.8, -5.0)   # keep the voice's consonant band clear
    x = bq(x, "peak", 1100, 1.0, -1.0)
    x = bq(x, "hs", 7000, 0.7, -3.0)
    # in S5 the tails of cue A also get muffled
    cut_f = np.full(len(x), 16000.0)
    m = (tt > C[4] - 0.1) & (tt < C[5] + 0.1)
    cut_f[m] = 900.0
    cut_f = np.convolve(cut_f, np.ones(t2s(0.12)) / t2s(0.12), mode="same")
    x = tv_filter(x, "lp", cut_f, 0.7)
    wet = convolve_st(x, reverb_ir(2.2, 0.02, 4500, seed=3))[: len(x)]
    x = x * 0.82 + wet * 0.34
    x = x[:N]
    fo = t2s(0.7)
    x[-fo:] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, fo)))[:, None]
    x[: t2s(0.01)] *= np.linspace(0, 1, t2s(0.01))[:, None]
    x = x / np.abs(x).max() * 0.5
    out = os.path.join(film_dir, "audio", "work", "music_raw.wav")
    write_wav(out, x)
    print(f"music.wav {len(x) / SR:.4f}s cuts={[round(c, 4) for c in C]} stamp={stamp:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
