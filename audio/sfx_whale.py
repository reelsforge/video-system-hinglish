"""whale-test sound effects -> FILM_DIR/audio/work/sfx_raw.wav (48 kHz stereo, full film length).

uv run --with numpy --with scipy --with soundfile sfx_whale.py FILM_DIR

One effect per event in timings.json "events" (peak on the event's frame), over a bed of wind, sea wash and
occasional gulls. The bed darkens while the shadow passes (C5 to the end).
"""
import sys, os
import numpy as np
from dsp import SR, load_film, t2s, fade_env, bq, pan, reverb_ir, convolve_st, place, write_wav, tv_filter
from sfx import pink, smooth_noise, whoosh, thud, creak, slap

rng = np.random.default_rng(57)


def env_peak(n, peak_at, rise, fall):
    """Envelope that peaks at sample peak_at with raised-cosine rise and exponential-ish fall."""
    t = np.arange(n) / SR
    tp = peak_at / SR
    e = np.where(t < tp, np.clip(1 - (tp - t) / rise, 0, 1), np.exp(-(t - tp) / fall))
    e = np.where(t < tp, 0.5 - 0.5 * np.cos(np.pi * e), e)
    return e


def bed(N, dark_from):
    n = N + t2s(0.5)
    t = np.arange(n) / SR
    x = np.zeros((n, 2))
    for ch, seed in ((0, 1), (1, 2)):
        w = pink(n, seed)
        swell = 0.55 + 0.45 * np.sin(2 * np.pi * t / 3.7 + ch * 0.8) * (0.8 + 0.2 * smooth_noise(n, 0.7, seed + 10))
        sea = tv_filter(w, "lp", 400 + 1000 * swell ** 2, 0.6) * (0.35 + 0.65 * swell)
        wash = bq(pink(n, seed + 5), "bp", 2200, 0.5) * np.clip(swell - 0.55, 0, None) ** 2 * 1.5
        centre = 600 + 250 * smooth_noise(n, 0.5, seed + 3) + 100 * np.sin(2 * np.pi * t / 2.9 + ch)
        wind = tv_filter(pink(n, seed + 20), "bp", centre, 3.0) * (0.6 + 0.4 * smooth_noise(n, 0.4, seed + 30))
        x[:, ch] = sea * 0.9 + wash + wind * 0.5
    dk = np.clip((t - dark_from) / 0.4, 0, 1)
    x = x * (1 - dk[:, None] * 0.45) + bq(x, "lp", 500) * (dk[:, None] * 0.45)
    return x[:N]


def gull(seed, dur=None):
    r = np.random.default_rng(seed)
    d = dur or r.uniform(0.25, 0.45)
    n = t2s(d)
    u = np.linspace(0, 1, n)
    f0 = r.uniform(1100, 1500)
    f = f0 * (1 + 0.7 * np.sin(np.pi * u) ** 1.5 - 0.25 * u) * (1 + 0.02 * np.sin(2 * np.pi * 28 * u * d))
    ph = 2 * np.pi * np.cumsum(f) / SR
    y = np.sin(ph) + 0.45 * np.sin(2 * ph) + 0.2 * np.sin(3 * ph)
    y = bq(y, "bp", f0 * 1.6, 0.8) + 0.3 * y
    return y * np.sin(np.pi * u) ** 0.6 / 1.5


def flaps(seed, dur=0.7, rate=9.0):
    r = np.random.default_rng(seed)
    n = t2s(dur)
    y = np.zeros(n)
    t = 0.0
    while t < dur - 0.05:
        m = t2s(0.05)
        i = t2s(t)
        burst = bq(r.standard_normal(m), "bp", r.uniform(500, 1200), 1.0) * np.hanning(m)
        y[i:i + m] += burst * r.uniform(0.5, 1.0)
        t += 1 / rate * r.uniform(0.8, 1.2)
    return y * np.linspace(1, 0.3, n)


def surge(dur=1.3, peak=0.45):
    n = t2s(dur)
    p = t2s(peak)
    e = env_peak(n, p, peak, 0.35)
    f = 300 + 1500 * e
    y = tv_filter(pink(n, 77), "bp", f, 1.2) * e
    y += tv_filter(pink(n, 78), "lp", 250 + 600 * e, 0.7) * e * 0.7
    # draining gurgle after the peak
    tt = np.arange(n) / SR
    for _ in range(6):
        i = rng.integers(p, n - t2s(0.06))
        m = t2s(0.05)
        w = np.arange(m) / SR
        y[i:i + m] += np.sin(2 * np.pi * rng.uniform(300, 700) * w * (1 + 4 * w)) * np.exp(-w / 0.012) * 0.25
    return y / np.abs(y).max()


def pop_chime():
    n = t2s(1.2)
    t = np.arange(n) / SR
    pop = np.sin(2 * np.pi * np.cumsum(300 + 700 * np.exp(-t / 0.012)) / SR) * np.exp(-t / 0.03)
    chime = sum(a * np.sin(2 * np.pi * f * t + i) * np.exp(-t / d) for i, (f, a, d) in
                enumerate(((2637, 1.0, 0.35), (3951, 0.6, 0.25), (5274, 0.45, 0.18), (7040, 0.3, 0.1))))
    chime *= 1 - np.exp(-t / 0.002)
    st = pan(pop * 0.8, 0) + np.stack([chime, np.roll(chime, t2s(0.006))], 1) * 0.45
    return st * fade_env(n, 0, t2s(0.1))[:, None]


def rumble(dur, peak, rise, fall, f=38):
    n = t2s(dur)
    e = env_peak(n, t2s(peak), rise, fall)
    t = np.arange(n) / SR
    y = np.sin(2 * np.pi * f * t + 2 * np.sin(2 * np.pi * 0.7 * t)) * 0.8
    y += bq(pink(n, 91), "lp", 140, 0.8) * 3.0
    y += bq(pink(n, 92), "bp", 320, 0.9) * 0.8  # upper body so small speakers hear it
    return y / np.abs(y).max() * e ** 2  # squared: a clear peak on the event frame


def sting_scrape(dur=0.9):
    """High string-scrape sting: bright detuned saws gliding up a minor second into a tritone, fast decay."""
    n = t2s(dur)
    t = np.arange(n) / SR
    out = np.zeros(n)
    for f0, f1 in ((1046, 1109), (1480, 1568), (740, 784)):
        fr = f0 + (f1 - f0) * (1 - np.exp(-t / 0.05))
        ph = 2 * np.pi * np.cumsum(fr * (1 + 0.004 * np.sin(2 * np.pi * 7 * t))) / SR
        out += sum(np.sin(k * ph) / k for k in range(1, 6))
    out *= np.exp(-t / 0.22) * (1 - np.exp(-t / 0.004))
    return out / np.abs(out).max()


def main(film_dir):
    film, tim, cue = load_film(film_dir)
    N, ev, C = cue["n"], cue["events"], cue["cuts"]
    T = lambda k: ev[k]["time"]
    buf = np.zeros((N + t2s(2), 2))
    buf[:N] += bed(N, C[4]) * 0.5
    fx = np.zeros_like(buf)
    # ambient gulls in C1-C4 (sparse, far)
    for i, t in enumerate((0.35, 4.25, 4.85)):  # kept clear of the event frames
        place(fx, pan(gull(300 + i), (-0.6, 0.5, -0.3)[i]) * 0.07, t)
    # rumble on the C1 fast pull-out (peak on its frame)
    r = rumble(1.6, 0.9, 0.85, 0.25)
    place(fx, pan(r, 0) * 0.5, T("rumble_pullout") - 0.9)
    # whooshes centred on the whips
    kinds = {"whoosh_C2": "whip-down", "whoosh_C3": "zoom-out", "whoosh_C5": "whip-left", "whoosh_C6": "whip-up"}
    for i, (k, kind) in enumerate(kinds.items()):
        d = 0.42
        place(fx, whoosh(d, kind, 500 + i) * 0.5, T(k) - d / 2)
    # water surge + rope creak in C2
    place(fx, pan(surge(), -0.2) * 0.42, T("surge_C2") - 0.45)
    place(fx, pan(slap(4), -0.1) * 0.18, T("surge_C2"))
    cr = creak(0.5, 34, 20, 9)
    place(fx, pan(cr, 0.35) * 0.22, T("creak_C2") - 0.25)
    # grin: pop + glint chime
    place(fx, pop_chime() * 0.32, T("grin_pop_chime") - 0.002)
    # gulls scatter in C5
    for i in range(4):  # loudest cry on the frame, the rest trailing away
        place(fx, pan(gull(400 + i, 0.3), rng.uniform(-0.7, 0.7)) * 0.22 * 0.6 ** i, T("gulls_scatter") - 0.15 + 0.12 * i)
    place(fx, pan(flaps(5), 0.2) * 0.06, T("gulls_scatter") - 0.05)
    # deep sub swell as the shadow passes under
    sw = rumble(2.4, 1.6, 1.5, 0.6, f=31)
    place(fx, pan(sw, 0) * 0.75, T("sub_swell_shadow") - 1.6)
    # shock: hit + string-scrape sting
    place(fx, thud(0.5) * 0.8, T("shock_hit_sting") - 0.004)
    place(fx, np.stack([sting_scrape(), np.roll(sting_scrape(), t2s(0.008))], 1) * 0.18, T("shock_hit_sting") - 0.002)
    wet = convolve_st(fx, reverb_ir(0.9, 0.01, 5000, seed=8))[: len(fx)]
    buf += fx + wet * 0.16
    x = bq(buf[:N], "hp", 25)
    fo = t2s(0.5)
    x[-fo:] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, fo)))[:, None]
    x[: t2s(0.02)] *= np.linspace(0, 1, t2s(0.02))[:, None]
    x = x / np.abs(x).max() * 0.5
    write_wav(os.path.join(film_dir, "audio", "work", "sfx_raw.wav"), x)
    print("sfx_raw.wav", f"{len(x) / SR:.4f}s", {k: (e["time"], e["frame"]) for k, e in ev.items()})


if __name__ == "__main__":
    main(sys.argv[1])
