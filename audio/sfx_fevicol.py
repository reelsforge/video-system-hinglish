"""fevicol-bond sound effects -> FILM_DIR/audio/work/sfx_raw.wav (48 kHz stereo, full film length)."""
import os
import sys
import numpy as np

from dsp import SR, load_film, t2s, bq, pan, place, write_wav
from sfx import whoosh, stamp_sfx, smooth_noise
from sfx_pet import norm, click, bell


def wood_thump():
    return norm(click(f=680, tau=0.025, q=1.2, n=0.09, body=0.65, fb=160))


def wood_crack():
    c1 = click(f=2400, tau=0.008, q=1.4, n=0.07, body=0.4, fb=420)
    c2 = click(f=1800, tau=0.010, q=1.2, n=0.06, body=0.35, fb=300)
    y = np.zeros(t2s(0.16))
    y[:len(c1)] += c1 * 0.85
    j = t2s(0.045)
    m = min(len(c2), len(y) - j)
    y[j:j + m] += c2[:m] * 0.7
    return norm(y)


def bright_chime():
    b1 = bell([(659.25, 1.0, 1.0), (1318.5, 0.45, 0.65)], 0.45, 0.16)
    b2 = bell([(880.0, 1.0, 1.0), (1760.0, 0.45, 0.65)], 0.55, 0.20)
    y = np.zeros(t2s(0.8))
    y[:len(b1)] += b1 * 0.65
    j = t2s(0.12)
    y[j:j + len(b2)] += b2 * 0.8
    return norm(y)


def cash_chime():
    c = click(f=2200, tau=0.012, q=1.2, n=0.08, body=0.4, fb=260)
    b1 = bell([(1568, 1.0, 1.0), (3136, 0.5, 0.7), (4704, 0.25, 0.5)], 0.85, 0.26)
    y = np.zeros(t2s(1.05))
    y[:len(c)] += c * 0.65
    j = t2s(0.08)
    m = min(len(b1), len(y) - j)
    y[j:j + m] += b1[:m] * 0.9
    return norm(y)


def bubble_pop():
    return norm(click(f=1350, tau=0.009, q=1.8, n=0.05, body=0.4, fb=580))


def to_st(c, p=0.0):
    return c if c.ndim == 2 else pan(c, p)


def main(film_dir: str):
    film, tim, cue = load_film(film_dir)
    N = cue["n"]
    pad = N + t2s(1.5)
    E = {e["id"]: float(e["time"]) for e in tim["events"]}
    S = {s["id"]: float(s["start"]) for s in tim["shots"]}

    out = np.zeros((pad, 2))
    room = bq(smooth_noise(N, 8.0, 2), "lp", 260) * 0.012
    out[:N] += to_st(room, 0.0)

    if "card_snap" in E:
        place(out, to_st(click(f=2600, tau=0.008, n=0.06, body=0.3, fb=220), 0.0), E["card_snap"])
    if "pot_bubble" in E:
        for k in range(3):
            place(out, to_st(bubble_pop() * 0.65, -0.1 + 0.1 * k), E["pot_bubble"] + k * 0.12)
    if "saresh_warn" in E:
        place(out, to_st(stamp_sfx() * 0.85, 0.0), E["saresh_warn"])
    if "wood_snap" in E:
        place(out, to_st(wood_crack(), 0.0), E["wood_snap"])
    if "lab_pop" in E:
        for k in range(2):
            place(out, to_st(bubble_pop() * 0.7, -0.1 + 0.2 * k), E["lab_pop"] + k * 0.1)
    if "resin_clean" in E:
        place(out, to_st(bright_chime() * 0.7, 0.0), E["resin_clean"])
    if "fevicol_pop" in E:
        place(out, to_st(bright_chime() * 0.85, 0.0), E["fevicol_pop"])
    if "shop_sceptic" in E:
        place(out, to_st(stamp_sfx() * 0.85, 0.05), E["shop_sceptic"])
    if "pivot_card" in E:
        place(out, to_st(click(f=2400, tau=0.008, n=0.06, body=0.35, fb=240), 0.0), E["pivot_card"])
    if "bond_hit" in E:
        place(out, to_st(wood_thump() * 0.9, 0.0), E["bond_hit"])

    for bid in ("beat_mazboot_1", "beat_mazboot_2"):
        if bid in E:
            place(out, to_st(wood_thump() * 0.85, -0.1), E[bid])
    for bid in ("beat_aasaan_1", "beat_aasaan_2"):
        if bid in E:
            place(out, to_st(click(f=2500, tau=0.007, n=0.05, body=0.35, fb=240), 0.0), E[bid])
    if "beat_ready_1" in E:
        place(out, to_st(bright_chime() * 0.8, 0.1), E["beat_ready_1"])
    if "beat_ready_2" in E:
        place(out, to_st(cash_chime() * 0.85, 0.0), E["beat_ready_2"])

    if "tube_1970" in E:
        place(out, to_st(click(f=2600, tau=0.008, n=0.06, body=0.3, fb=220), 0.0), E["tube_1970"])
    if "tube_pop" in E:
        place(out, to_st(bright_chime() * 0.75, 0.0), E["tube_pop"])
    if "store_pop" in E:
        place(out, to_st(cash_chime() * 0.75, -0.1), E["store_pop"])
    if "school_pop" in E:
        place(out, to_st(click(f=2300, tau=0.009, n=0.06, body=0.35, fb=260), 0.05), E["school_pop"])
    if "tv_chime" in E:
        place(out, to_st(bright_chime() * 0.9, 0.0), E["tv_chime"])

    for sid in ("S3", "S5", "S8", "S9", "S10", "S11", "S14", "S15", "S16"):
        if sid in S:
            place(out, to_st(whoosh(0.22, 220, 1400) * 0.35, 0.0), max(0.0, S[sid] - 0.06))

    x = out[:N]
    mx = np.abs(x).max()
    if mx > 1e-9:
        x = x / mx * 0.65
    write_wav(os.path.join(film_dir, "audio", "work", "sfx_raw.wav"), x)
    print(f"sfx_raw.wav {len(x) / SR:.4f}s")


if __name__ == "__main__":
    main(sys.argv[1])
