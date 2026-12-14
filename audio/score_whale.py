"""whale-test score -> FILM_DIR/audio/work/music_raw.wav (48 kHz stereo, full film length).

uv run --with numpy --with scipy --with soundfile score_whale.py FILM_DIR

Cue A (C1-C4): light, cocky travelling tune in G major, swung 8ths at 120 bpm: plucked bass bounce, off-beat
       mallet chords, a whistle-like lead motif (G-B-D-B / C-A-G), a little "ta-da" lick on "grins".
Cue B (C5, the shadow): cut to near silence on the whip, a low drone with a darkened mid cluster.
Cue C (shock on "slides"): dissonant orchestral-style stab (tritone cluster), short ring-out ending on the last frame.
Times come from timings.json (clauses + events), so the score follows the picture.
"""
import sys, os
import numpy as np
from dsp import SR, load_film, t2s, fade_env, adsr, bq, pan, reverb_ir, convolve_st, place, hz, write_wav, tv_filter
from score import ost_note, bowed, rich_drone, mallet, saw_pad, sine_tone, pluck

rng = np.random.default_rng(31)


def whistle(f, dur, level=1.0):
    """Cocky whistle-ish lead: bowed additive voice made brighter, quicker attack."""
    return bowed(f, dur, attack=0.03, release=0.08, vib=0.006, bright=1.8) * level


def brass_stab(freqs, dur, attack=0.012):
    """Orchestral-style stab: bright detuned saw stack with a fast filter fall (brass 'blat' into strings)."""
    x = saw_pad(freqs, dur, cutoff=4000, detune=0.01, attack=attack, release=min(1.2, dur * 0.6), hmax=8000)
    tt = np.arange(len(x)) / SR
    f = 600 + 5200 * np.exp(-tt / 0.18)
    x = tv_filter(x, "lp", f, 0.9)
    x = np.tanh(2.0 * x / (np.abs(x).max() + 1e-9))
    return x * (0.35 + 0.65 * np.exp(-tt / 0.35))[:, None]


def main(film_dir):
    film, tim, cue = load_film(film_dir)
    N, END, C, ev = cue["n"], cue["dur"], cue["cuts"], cue["events"]
    words = cue["words"]
    c5, shock, grin = C[4], ev["shock_hit_sting"]["time"], words[20]["start"]
    pad_len = N + t2s(3)
    Z = lambda: np.zeros((pad_len, 2))
    band, lead, pads, low, stab = Z(), Z(), Z(), Z(), Z()

    # ---------------- Cue A: cocky travelling tune ----------------
    beat = 0.5
    swing = 2 / 3  # swung 8th lands 2/3 through the beat
    chords = [  # (from, to, bass root, bass fifth, chord tones for the off-beat mallets)
        (0.0, C[1], "G2", "D3", ["G3", "B3", "D4"]),
        (C[1], C[2], "C3", "G2", ["C4", "E4", "G4"]),
        (C[2], C[3], "D3", "A2", ["D4", "F#4", "C5"]),     # D7: "experts swore..." raised eyebrow
        (C[3], c5 - 0.05, "G2", "D3", ["G3", "B3", "D4"]),
    ]
    t, k = 0.0, 0
    while t < c5 - 0.1:
        sec = next(c for c in chords if c[0] <= t < c[1] + 1e-6) if t < chords[-1][1] else chords[-1]
        _, _, root, fifth, tones = sec
        vel = float(np.clip(1 + 0.12 * rng.standard_normal(), 0.75, 1.2))
        jit = 0.007 * rng.standard_normal()
        g_in = min(1.0, 0.4 + t / 0.8)
        # bass bounce: root on the beat, fifth on the swung "and" every other beat
        place(band, ost_note(hz(root if k % 2 == 0 else fifth), 1400, -0.1, vel, 0.45) * 0.55 * g_in, max(0, t + jit))
        if k % 2 == 1:
            place(band, ost_note(hz(fifth), 1400, 0.1, vel * 0.7, 0.3) * 0.4 * g_in, t + beat * swing + jit)
        # off-beat mallet chords (beats 2 and 4, on the swung "and")
        if k % 2 == 1:
            for i, nm in enumerate(tones):
                place(band, pan(mallet(hz(nm), 0.35, 0.6 * vel), (-0.4, 0.0, 0.4)[i]) * 0.22 * g_in,
                      t + beat * swing + 0.006 * i + jit)
        t += beat
        k += 1
    # light mid pad so the cue lives above 300 Hz on phones
    for a, b, _, _, tones in chords:
        p = rich_drone([hz(n) for n in tones], b - a + 0.3, cutoff=1300, drive=1.6, attack=0.25, release=0.3)
        place(pads, p * 0.13, a)
    # lead motif: statement over C1, answer over C2-C3 (swung, cheeky)
    motif = [("G4", 0.33), ("B4", 0.17), ("D5", 0.5), ("B4", 0.33), ("C5", 0.17), ("A4", 0.33), ("G4", 0.67)]
    tt = 0.5
    for nm, d in motif:
        place(lead, pan(whistle(hz(nm), d + 0.06), 0.15) * 0.3, tt)
        tt += d
    answer = [("A4", 0.33), ("C5", 0.17), ("F#4", 0.5), ("A4", 0.33), ("D5", 0.5)]
    tt = C[2] + 0.1
    for nm, d in answer:
        place(lead, pan(whistle(hz(nm), d + 0.06), -0.15) * 0.28, tt)
        tt += d
    # "He grins.": smug little ta-da lick up the G chord, landing right after the grin pops
    for i, nm in enumerate(["G4", "B4", "D5", "G5"]):
        place(lead, pan(mallet(hz(nm), 0.5 if i < 3 else 1.0, 0.8), -0.2 + 0.15 * i) * 0.35, grin + 0.06 + 0.07 * i)
    place(lead, pan(whistle(hz("G5"), 0.45), 0.0) * 0.18, grin + 0.27)

    # ---------------- Cue B: near silence, low drone under the shadow ----------------
    bl = shock - c5 + 0.25
    drone = sine_tone(hz("D1"), bl, attack=0.6, release=0.2) * 0.8 + sine_tone(hz("A1"), bl, attack=0.9, release=0.2) * 0.35
    place(low, pan(drone, 0) * 0.18, c5)
    dm = rich_drone([hz("D3"), hz("Eb3"), hz("A3")], bl, cutoff=800, drive=2.5, attack=0.9, release=0.2)
    dm = bq(dm, "lp", 900)
    place(pads, dm * 0.17, c5 + 0.05)

    # ---------------- Cue C: dissonant stab + short ring-out ----------------
    rl = END - shock + 0.3
    place(stab, brass_stab([hz("C#3"), hz("G3"), hz("C4"), hz("F#4"), hz("G4")], rl) * 0.75, shock - 0.004)
    place(stab, pan(sine_tone(hz("C#2"), rl, attack=0.01, release=1.0), 0) * 0.35, shock - 0.004)
    # tremolo strings under "beneath his feet" (trembling): bowed cluster with 9 Hz amplitude tremolo
    trem_len = END - shock - 0.2
    tr = sum(bowed(hz(n), trem_len, attack=0.25, release=0.6, vib=0.003, bright=0.9) for n in ("G4", "C#5", "C5"))
    tr *= 0.6 + 0.4 * np.sin(2 * np.pi * 9 * np.arange(len(tr)) / SR)
    place(stab, np.stack([tr, np.roll(tr, t2s(0.011))], 1) * 0.18, shock + 0.2)

    # ---------------- bus ----------------
    band = band + convolve_st(band, reverb_ir(0.6, 0.006, 6000, seed=5))[:pad_len] * 0.2
    x = band + lead + pads + low + stab
    # hard duck of cue A at the C5 whip: near silence under the shadow
    tt = np.arange(pad_len) / SR
    gA = np.ones(pad_len)
    gA[tt > c5 - 0.05] = 0.0
    gA = np.convolve(gA, np.ones(t2s(0.08)) / t2s(0.08), mode="same")
    x = (band + lead) * gA[:, None] + pads + low + stab
    x = bq(x, "hp", 32)
    x = bq(x, "ls", 150, 0.7, -3.0)
    x = bq(x, "peak", 2600, 0.8, -5.0)   # keep the consonant band clear
    x = bq(x, "hs", 7000, 0.7, -3.0)
    wet = convolve_st(x, reverb_ir(1.8, 0.02, 4500, seed=3))[: len(x)]
    x = x * 0.85 + wet * 0.3
    x = x[:N]
    fo = t2s(0.6)
    x[-fo:] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, fo)))[:, None]
    x[: t2s(0.01)] *= np.linspace(0, 1, t2s(0.01))[:, None]
    x = x / np.abs(x).max() * 0.5
    write_wav(os.path.join(film_dir, "audio", "work", "music_raw.wav"), x)
    print(f"music_raw.wav {len(x) / SR:.4f}s  C5 {c5:.3f}  shock {shock:.3f}  grin {grin:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
