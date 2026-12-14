"""million-pixel score -> FILM_DIR/audio/work/music_raw.wav (48 kHz stereo, full film length).

Upbeat 112 BPM indie-tech lounge groove (Cmaj9 -> Fmaj7 -> Am7 -> G6) with Rhodes comping,
walking bass, brushed snare, a dead stop on S6 ($1/pixel punch) and S17 (quiet turn),
and a warm resolving chord under S18 + the end card.
"""
import os
import sys
import numpy as np

from dsp import SR, load_film, t2s, bq, reverb_ir, convolve_st, place, write_wav
from score_pet import rhodes, ep_chord, upright, brush_tap, brush_sweep
from dsp import pan, hz

rng = np.random.default_rng(2005)
BPM = 112
BEAT = 60.0 / BPM

PROG = [
    (["C2", "E2", "G2", "B2"], ["E3", "G3", "B3", "D4"]),
    (["F2", "A2", "C3", "E3"], ["A3", "C4", "E4", "G4"]),
    (["A2", "C3", "E3", "G3"], ["C4", "E4", "G4", "B4"]),
    (["G2", "B2", "D3", "F3"], ["B3", "D4", "F4", "A4"]),
]


def main(film_dir: str):
    film, tim, cue = load_film(film_dir)
    N = cue["n"]
    pad = N + t2s(2.0)
    S = {s["id"]: float(s["start"]) for s in tim["shots"]}
    END = float(cue["dur"])

    bass = np.zeros((pad, 2))
    drums = np.zeros((pad, 2))
    keys = np.zeros((pad, 2))
    solo = np.zeros((pad, 2))

    def groove(t0: float, t1: float, level: float = 1.0, drum_on: bool = True):
        t = t0
        bar = 0
        while t < t1 - 0.05:
            bnotes, chord = PROG[bar % 4]
            for beat in range(4):
                bt = t + beat * BEAT
                if bt >= t1:
                    break
                place(bass, upright(bnotes[beat], BEAT * 0.9, 0.72 * level), bt)
                if drum_on:
                    if beat in (1, 3):
                        place(drums, pan(brush_tap(0.55 * level), 0.15), bt)
                    elif beat == 0:
                        place(drums, pan(brush_sweep(BEAT * 0.6, 0.35 * level), -0.1), bt)
            place(keys, ep_chord(chord, 2.2 * BEAT, 0.42 * level, t), t)
            if t + 2.5 * BEAT < t1:
                place(keys, ep_chord(chord, 1.3 * BEAT, 0.30 * level, t + 2.5 * BEAT), t + 2.5 * BEAT)
            t += 4 * BEAT
            bar += 1

    groove(S["S1"], S["S6"], level=0.95, drum_on=True)
    groove(S["S7"], S["S17"], level=1.0, drum_on=True)

    # S6 dead-still punch: single soft Rhodes note
    place(solo, ep_chord(["G3", "B3", "D4"], 1.4, 0.32), S["S6"] + 0.08)
    # S17 quiet turn: single low Rhodes note
    place(solo, ep_chord(["F3", "A3", "C4"], 1.8, 0.34), S["S17"] + 0.10)

    # S18: warm resolving Cmaj9 into the end card
    place(keys, ep_chord(["E3", "G3", "B3", "D4", "G4"], END - S["S18"] + 0.5, 0.55), S["S18"])
    place(bass, upright("C2", 2.4, 0.6), S["S18"])

    band = bass * 0.55 + drums * 0.30 + keys * 0.50
    band = band + convolve_st(band, reverb_ir(0.7, 0.008, 6000, seed=11))[:pad] * 0.18
    solo_st = solo * 0.45
    solo_st = solo_st + convolve_st(solo_st, reverb_ir(2.0, 0.02, 4500, seed=13))[:pad] * 0.32

    tt = np.arange(pad) / SR
    gate = np.ones(pad)
    gate[(tt >= S["S6"]) & (tt < S["S7"])] = 0.0
    gate[(tt >= S["S17"]) & (tt < S["S18"])] = 0.0
    sm = np.ones(t2s(0.012)) / t2s(0.012)
    gate = np.convolve(gate, sm, mode="same")

    x = band * gate[:, None] + solo_st
    x = bq(x, "hp", 35)
    x = bq(x, "ls", 140, 0.7, -3.0)
    x = bq(x, "peak", 2600, 0.8, -4.0)
    x = x[:N]
    fo = t2s(0.8)
    x[-fo:] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, fo)))[:, None]
    x[:t2s(0.01)] *= np.linspace(0, 1, t2s(0.01))[:, None]
    mx = np.abs(x).max()
    if mx > 1e-9:
        x = x / mx * 0.48
    write_wav(os.path.join(film_dir, "audio", "work", "music_raw.wav"), x)
    print(f"music_raw.wav {len(x) / SR:.4f}s")


if __name__ == "__main__":
    main(sys.argv[1])
