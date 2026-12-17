"""nirma-detergent sound effects -> FILM_DIR/audio/work/sfx_raw.wav (48 kHz stereo, full film length)."""
import os
import sys
import numpy as np

from dsp import SR, load_film, t2s, bq, pan, place, write_wav
from sfx import whoosh, stamp_sfx, smooth_noise
from sfx_pet import norm, click, bell

rng = np.random.default_rng(1969)


def cycle_bell():
    b1 = bell([(2349.3, 1.0, 1.0), (4698.6, 0.5, 0.65), (7047.9, 0.25, 0.4)], 0.35, 0.14)
    y = np.zeros(t2s(0.55))
    y[:len(b1)] += b1 * 0.7
    j = t2s(0.11)
    m = min(len(b1), len(y) - j)
    y[j:j + m] += b1[:m] * 0.85
    return norm(y)


def coin_hit():
    return bell([(2100, 1.0, 1.0), (4250, 0.6, 0.7), (6400, 0.35, 0.45)], 0.55, 0.16)


def cash_register():
    c = click(f=2200, tau=0.012, q=1.2, n=0.08, body=0.4, fb=260)
    b1 = bell([(1568, 1.0, 1.0), (3136, 0.5, 0.7), (4704, 0.25, 0.5)], 0.9, 0.28)
    y = np.zeros(t2s(1.1))
    y[:len(c)] += c * 0.65
    j = t2s(0.09)
    m = min(len(b1), len(y) - j)
    y[j:j + m] += b1[:m] * 0.9
    return norm(y)


def tv_chime():
    b1 = bell([(587.3, 1.0, 1.0), (1174.6, 0.4, 0.6)], 0.45, 0.15)
    b2 = bell([(739.9, 1.0, 1.0), (1479.8, 0.4, 0.6)], 0.55, 0.18)
    y = np.zeros(t2s(0.8))
    y[:len(b1)] += b1 * 0.6
    j = t2s(0.14)
    y[j:j + len(b2)] += b2 * 0.75
    return norm(y)


def bubble_pop():
    return norm(click(f=1400, tau=0.008, q=1.8, n=0.05, body=0.4, fb=620))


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
    if "cycle_bell" in E:
        place(out, to_st(cycle_bell() * 0.85, -0.1), E["cycle_bell"])
    if "price_stamp_3" in E:
        place(out, to_st(stamp_sfx(), 0.0), E["price_stamp_3"])
    if "surf_pop" in E:
        place(out, to_st(click(f=2000, tau=0.01, n=0.06, body=0.35, fb=300), 0.0), E["surf_pop"])
    if "beaker_pop" in E:
        for k in range(3):
            place(out, to_st(bubble_pop() * 0.7, -0.15 + 0.15 * k), E["beaker_pop"] + k * 0.09)
    if "bucket_splash" in E:
        place(out, to_st(whoosh(0.18, 300, 1100) * 0.5, 0.0), E["bucket_splash"])
    if "nirma_reveal" in E:
        place(out, to_st(tv_chime() * 0.7, 0.0), E["nirma_reveal"])

    for bid in ("beat_cycle_1", "beat_cycle_2"):
        if bid in E:
            place(out, to_st(cycle_bell() * 0.75, -0.1), E[bid])
    for bid in ("beat_pack_1", "beat_pack_2"):
        if bid in E:
            place(out, to_st(click(f=2500, tau=0.007, n=0.05, body=0.35, fb=240), 0.0), E[bid])
    if "beat_price_1" in E:
        place(out, to_st(coin_hit(), 0.1), E["beat_price_1"])
    if "beat_price_2" in E:
        place(out, to_st(cash_register() * 0.85, 0.0), E["beat_price_2"])

    if "guarantee_stamp" in E:
        place(out, to_st(stamp_sfx(), 0.0), E["guarantee_stamp"])
    if "packet_drop" in E:
        place(out, to_st(stamp_sfx() * 0.7, 0.05), E["packet_drop"])
    if "store_chime" in E:
        place(out, to_st(coin_hit() * 0.75, -0.1), E["store_chime"])
    if "tv_chime" in E:
        place(out, to_st(tv_chime(), 0.0), E["tv_chime"])
    if "paper_slap" in E:
        place(out, to_st(stamp_sfx() * 0.85, 0.05), E["paper_slap"])
    if "crown_pop" in E:
        place(out, to_st(cash_register(), 0.0), E["crown_pop"])

    for sid in ("S5", "S9", "S10", "S12", "S13", "S14"):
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
