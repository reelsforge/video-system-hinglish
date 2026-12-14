"""million-pixel sound effects -> FILM_DIR/audio/work/sfx_raw.wav (48 kHz stereo, full film length)."""
import os
import sys
import numpy as np

from dsp import SR, load_film, t2s, bq, pan, place, write_wav
from sfx import whoosh, stamp_sfx, smooth_noise
from sfx_pet import nz, norm, dec, click, bell

rng = np.random.default_rng(2005)


def mouse_click():
    return norm(click(f=3200, tau=0.004, q=1.5, n=0.04, body=0.25, fb=480) +
                0.5 * click(f=1800, tau=0.008, q=1.0, n=0.04))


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
    b1 = bell([(523.25, 1.0, 1.0), (1046.5, 0.4, 0.6)], 0.45, 0.15)
    b2 = bell([(659.25, 1.0, 1.0), (1318.5, 0.4, 0.6)], 0.55, 0.18)
    y = np.zeros(t2s(0.8))
    y[:len(b1)] += b1 * 0.6
    j = t2s(0.14)
    y[j:j + len(b2)] += b2 * 0.75
    return norm(y)


def to_st(c, p=0.0):
    return c if c.ndim == 2 else pan(c, p)


def main(film_dir: str):
    film, tim, cue = load_film(film_dir)
    N = cue["n"]
    pad = N + t2s(1.5)
    E = {e["id"]: float(e["time"]) for e in tim["events"]}
    S = {s["id"]: float(s["start"]) for s in tim["shots"]}

    out = np.zeros((pad, 2))

    # Subtle room tone
    room = bq(smooth_noise(N, 8.0, 2), "lp", 260) * 0.012
    out[:N] += to_st(room, 0.0)

    # Event hits
    if "card_snap" in E:
        place(out, to_st(click(f=2600, tau=0.008, n=0.06, body=0.3, fb=220), 0.0), E["card_snap"])
    if "tag_stamp" in E:
        place(out, to_st(stamp_sfx(), 0.0), E["tag_stamp"])
    if "coin_clink" in E:
        place(out, to_st(coin_hit(), -0.15), E["coin_clink"])
    if "grid_draw" in E:
        for k in range(4):
            place(out, to_st(click(f=2800 + k * 250, tau=0.006, n=0.04), -0.2 + 0.13 * k), E["grid_draw"] + k * 0.06)
    if "friends_laugh" in E:
        place(out, to_st(cash_register() * 0.55, 0.1), E["friends_laugh"])
    if "click_1" in E:
        place(out, to_st(mouse_click(), 0.0), E["click_1"])
    if "click_2" in E:
        for k in range(3):
            place(out, to_st(mouse_click(), -0.2 + 0.2 * k), E["click_2"] + k * 0.07)
    if "paper_slap" in E:
        place(out, to_st(stamp_sfx() * 0.85, 0.05), E["paper_slap"])
    if "tv_chime" in E:
        place(out, to_st(tv_chime(), 0.0), E["tv_chime"])
    if "click_3" in E:
        for k in range(8):
            place(out, to_st(mouse_click() * 0.7, -0.35 + 0.1 * k), E["click_3"] + k * 0.055)
    if "gavel_stamp" in E:
        place(out, to_st(stamp_sfx(), -0.05), E["gavel_stamp"])
    if "register_total" in E:
        place(out, to_st(cash_register(), 0.0), E["register_total"])

    # Whip whooshes on location/time cuts (S7, S8, S11, S12, S13)
    for sid in ("S7", "S8", "S11", "S12", "S13"):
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
