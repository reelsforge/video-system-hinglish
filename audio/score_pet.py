"""pet-rock score -> FILM_DIR/audio/work/music_raw.wav (48 kHz stereo, full film length).

uv run --with numpy --with scipy --with soundfile score_pet.py FILM_DIR

A sly 1970s lounge combo, 104 bpm, F major (Fmaj7 Dm7 Gm7 C7, one chord a bar): plucked upright walking bass,
brushed snare (sweeps + taps on 2 and 4, soft hat chick), tremolo Rhodes comping, and a muted-trumpet motif
that sneaks up chromatically (C A Bb B C, fall to G). The band stops dead on the rock clunk and stays out until
the laugh cut, drops to one soft Rhodes note on S13 and S27, settles from S28 (no snare, half-time bass), and turns
into slow warm voicings on S29-S30 with the final chord ringing into the tail.
All times come from timings.json (shots, words, events), so the score follows the cut picture.
"""
import sys, os, json
import numpy as np
from dsp import SR, load_film, t2s, fade_env, bq, pan, reverb_ir, convolve_st, place, hz, write_wav
from score import ost_note, bowed

rng = np.random.default_rng(1975)
BPM = 104
BEAT = 60 / BPM
BAR = 4 * BEAT
# chord: (bass walk notes for 4 beats, Rhodes voicing)
PROG = [
    (["F2", "A2", "C3", "E3"], ["A3", "C4", "E4", "G4"]),        # Fmaj9-ish
    (["D2", "F2", "A2", "C#3"], ["F3", "A3", "C4", "E4"]),       # Dm9 (C# leads to D... sly)
    (["G2", "Bb2", "D3", "Db3"], ["F3", "Bb3", "D4", "A4"]),     # Gm9, chromatic approach to C
    (["C3", "E3", "G2", "E2"], ["E3", "Bb3", "D4", "G4"]),       # C9 -> back to F
]


def rhodes(f, dur, vel=1.0):
    """Tine electric piano: sine body, soft 2nd harmonic, short metallic bark, gentle velocity saturation."""
    n = t2s(dur)
    t = np.arange(n) / SR
    y = np.sin(2 * np.pi * f * t) * np.exp(-t / 1.6)
    y += 0.28 * vel * np.sin(2 * np.pi * 2 * f * t + 0.3) * np.exp(-t / 0.6)
    y += 0.10 * vel * np.sin(2 * np.pi * 3 * f * t) * np.exp(-t / 0.25)
    y += 0.12 * vel * np.sin(2 * np.pi * f * 7.1 * t) * np.exp(-t / 0.035)  # tine bark
    y *= 1 - np.exp(-t / 0.003)
    y = np.tanh((0.8 + 0.8 * vel) * y) / np.tanh(0.8 + 0.8 * vel)
    return vel * y * fade_env(n, 0, t2s(0.12))


def ep_chord(names, dur, vel, t0_trem=0.0):
    """Rhodes chord with stereo tremolo (5 Hz auto-pan)."""
    n = t2s(dur)
    y = np.zeros(n)
    for j, nm in enumerate(names):
        y[t2s(0.008 * j):] += rhodes(hz(nm), dur, vel * (0.9 + 0.1 * rng.random()))[: n - t2s(0.008 * j)]
    t = np.arange(n) / SR + t0_trem
    return pan(y / len(names), 0.45 * np.sin(2 * np.pi * 5.0 * t))


def upright(nm, dur, vel):
    """Upright bass: two detuned plucks with body + extra 2nd/3rd harmonic so it reads on phone speakers."""
    f = hz(nm)
    x = ost_note(f, 700, 0.0, vel, dur)
    n = len(x)
    t = np.arange(n) / SR
    growl = (0.35 * np.sin(2 * np.pi * 2 * f * t) + 0.22 * np.sin(2 * np.pi * 3 * f * t)) * np.exp(-t / 0.22) * (1 - np.exp(-t / 0.004))
    x = x + pan(growl * vel * fade_env(n, 0, t2s(0.08)), 0)
    return x


def brush_tap(vel):
    n = t2s(0.35)
    t = np.arange(n) / SR
    y = bq(rng.standard_normal(n), "bp", 2600, 0.6) * np.exp(-t / 0.07)
    y += bq(rng.standard_normal(n), "bp", 900, 1.0) * np.exp(-t / 0.04) * 0.6
    y += np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.05) * 0.25
    y *= 1 - np.exp(-t / 0.002)
    return y / np.abs(y).max() * vel


def brush_sweep(dur, vel):
    n = t2s(dur)
    u = np.linspace(0, 1, n)
    y = bq(bq(rng.standard_normal(n), "bp", 3800, 0.7), "hp", 1500)
    return y * np.sin(np.pi * u) ** 1.5 * vel / 3


def chick(vel):
    n = t2s(0.08)
    t = np.arange(n) / SR
    y = bq(rng.standard_normal(n), "hp", 6500) * np.exp(-t / 0.018) * (1 - np.exp(-t / 0.001))
    return y / np.abs(y).max() * vel


def trumpet(nm, dur, vel=1.0):
    """Harmon-muted trumpet: bright additive tone, nasal mute resonance, breathy edge, small fall-off."""
    x = bowed(hz(nm), dur, attack=0.025, release=0.07, vib=0.005, bright=2.2)
    x = bq(x, "hp", 700, 0.7)
    x = bq(x, "peak", 1700, 2.5, 9.0)
    x = bq(x, "lp", 4200, 0.7)
    x = np.tanh(1.6 * x / (np.abs(x).max() + 1e-9))
    return x * vel


def groove(buf, t0, t1, k0=0, drums=True, level=1.0, halftime=False, comp=1.0):
    """Walking bass + brushes + Rhodes comping from t0 to t1 on a grid starting at t0 (chord index k0)."""
    beat_i = 0
    while True:
        t = t0 + beat_i * BEAT
        if t >= t1 - 0.05:
            break
        bar, b = divmod(beat_i, 4)
        walk, voicing = PROG[(k0 + bar) % 4]
        swing = (2 / 3) * BEAT
        jit = 0.006 * rng.standard_normal()
        vel = float(np.clip(0.9 + 0.1 * rng.standard_normal(), 0.7, 1.1))
        if not halftime or b in (0, 2):
            d = BEAT * (2 if halftime else 1) + 0.05
            place(buf["bass"], upright(walk[b], d + 0.25, vel) * level, t + jit)
        if drums:
            place(buf["drums"], pan(brush_sweep(BEAT * 0.95, vel), 0.25 * (1 if b % 2 else -1)) * level, t)
            if b in (1, 3):
                place(buf["drums"], pan(brush_tap(vel * 0.8), 0.1) * level, t + jit)
                place(buf["drums"], pan(chick(vel * 0.35), 0.45) * level, t + 0.01)
            if b == 3 and rng.random() < 0.5:  # ghost tap on the swung "and"
                place(buf["drums"], pan(brush_tap(0.3), 0.1) * level, t + swing)
        # Rhodes comp: Charleston-ish (beat 1 and the "and" of 2), lighter when settling
        if b == 0:
            place(buf["keys"], ep_chord(voicing, BEAT * 1.4, 0.55 * vel * comp) * level, t + 0.01 + jit)
        if b == 1 and not halftime:
            place(buf["keys"], ep_chord(voicing, BEAT * 1.6, 0.45 * vel * comp) * level, t + swing + jit)
        beat_i += 1


def main(film_dir):
    film, tim, cue = load_film(film_dir)
    N, END, words = cue["n"], cue["dur"], cue["words"]
    S = {s["id"]: s["start"] for s in tim["shots"]}
    E = {e["id"]: e["time"] for e in tim["events"]}
    pad_len = N + t2s(4)
    buf = {k: np.zeros((pad_len, 2)) for k in ("bass", "drums", "keys", "horn", "solo")}

    clunk = E["rock_clunk"]
    # sections of the groove (start, end, chord index, kwargs)
    groove(buf, 0.25, clunk, 0, level=1.0)
    groove(buf, S["S10"], S["S13"], 0, level=1.0)
    groove(buf, S["S14"], S["S27"], 2, level=1.0)
    groove(buf, S["S28"], S["S29"], 0, drums=False, halftime=True, level=0.8, comp=0.8)

    # muted-trumpet motif: statement on S2-S3, smug buttons after the laugh and the bell, a lift after the million
    sly = [("C5", 0.5), ("A4", 0.5), ("Bb4", 0.5), ("B4", 0.5), ("C5", 1.0), ("Ab4", 0.3), ("G4", 0.9)]
    short = [("C5", 0.5), ("A4", 0.5), ("Bb4", 0.5), ("B4", 0.5), ("C5", 1.2)]

    def play(notes, t0, vel, p=0.2):
        t = t0
        for nm, b in notes:
            d = b * BEAT
            place(buf["horn"], pan(trumpet(nm, d + 0.05, vel), p), t)
            t += d
    play(sly, S["S2"] + 0.1, 0.5)
    play(short, E["group_laugh"] - 0.05, 0.45, -0.15)
    play([("A4", 0.5), ("Bb4", 0.5), ("B4", 0.5), ("C5", 1.5)], E["bell_natural"] + 0.35, 0.4)
    play([("C5", 0.5), ("D5", 0.5), ("Eb5", 0.5), ("E5", 0.5), ("F5", 1.5)], E["stamp_million"] + 0.1, 0.45, 0.1)

    # S13 / S27: near silence, one soft Rhodes note each
    place(buf["solo"], ep_chord(["A3"], 1.8, 0.35), S["S13"] + 0.12)
    place(buf["solo"], ep_chord(["F3"], 2.0, 0.3), S["S27"] + 0.12)

    # S29-S30: warm slow voicings, final chord into the tail
    warm = [(S["S29"], ["Bb2", "D3", "A3", "C4", "F4"], 0.5),
            (words[170]["start"] - 0.05, ["G2", "F3", "Bb3", "D4", "A4"], 0.45),   # "They": Gm9
            (words[175]["start"] - 0.05, ["C3", "E3", "Bb3", "D4", "G4"], 0.4),    # "them": C9, the turn home
            (words[176]["end"] + 0.05, ["F2", "C3", "E3", "A3", "G4", "C5"], 0.6)]  # final Fmaj9 rings out
    for i, (t, names, vel) in enumerate(warm):
        d = (warm[i + 1][0] - t + 0.6) if i + 1 < len(warm) else END - t + 0.5
        place(buf["keys"], ep_chord(names[1:], d, vel), t)
        place(buf["bass"], upright(names[0], min(d, 2.4), 0.6), t)
    # last trumpet sigh over the end card (slow, warm), from the motif
    t = words[176]["end"] + 0.5
    for nm, b in [("C5", 1.0), ("A4", 1.0), ("Bb4", 0.75), ("A4", 2.5)]:
        place(buf["horn"], pan(trumpet(nm, b * BEAT + 0.1, 0.28), 0.15), t)
        t += b * BEAT

    band = buf["bass"] * 0.55 + buf["drums"] * 0.32 + buf["keys"] * 0.5
    room = convolve_st(band, reverb_ir(0.7, 0.008, 6000, seed=11))[:pad_len]
    band = band + room * 0.18
    horn = buf["horn"] * 0.22
    horn = horn + convolve_st(horn, reverb_ir(1.2, 0.02, 5000, seed=12))[:pad_len] * 0.25
    solo = buf["solo"] * 0.45
    solo = solo + convolve_st(solo, reverb_ir(2.2, 0.02, 4500, seed=13))[:pad_len] * 0.35
    x = band + horn + solo
    # hard stop at the clunk: nothing (not even reverb tails) until the laugh cut
    tt = np.arange(pad_len) / SR
    g = np.ones(pad_len)
    g[(tt >= clunk - 0.01) & (tt < S["S10"])] = 0.0
    for a, b in (("S13", "S14"), ("S27", "S28")):  # band tails out of the quiet shots (the solo note is separate)
        g[(tt >= S[a]) & (tt < S[b])] = 0.0
    sm = np.ones(t2s(0.012)) / t2s(0.012)
    g = np.convolve(g, sm, mode="same")
    g_solo = np.where((tt >= clunk - 0.01) & (tt < S["S10"]), 0.0, 1.0)
    x = (band + horn) * g[:, None] + solo * g_solo[:, None]
    x = bq(x, "hp", 35)
    x = bq(x, "ls", 140, 0.7, -3.0)
    x = bq(x, "peak", 2600, 0.8, -4.0)   # keep the consonant band clear
    x = x[:N]
    fo = t2s(0.8)
    x[-fo:] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, fo)))[:, None]
    x[: t2s(0.01)] *= np.linspace(0, 1, t2s(0.01))[:, None]
    x = x / np.abs(x).max() * 0.5
    write_wav(os.path.join(film_dir, "audio", "work", "music_raw.wav"), x)
    print(f"music_raw.wav {len(x) / SR:.4f}s  stop {clunk:.3f}-{S['S10']:.3f}  quiet S13 {S['S13']:.3f} S27 {S['S27']:.3f}  settle {S['S28']:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
