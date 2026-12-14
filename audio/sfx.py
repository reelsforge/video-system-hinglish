"""Synthesised sound effects on the film's cuts -> FILM_DIR/audio/work/sfx_raw.wav (48 kHz stereo, full film length).

uv run --with numpy --with scipy --with soundfile sfx.py FILM_DIR

Ocean + wind bed throughout (low-passed "underwater" in S5); whooshes centred on the blurred cuts (S2, S4, S5,
S6, shaped per transition: zoom-out / whip-left / whip-down / whip-up); low thud on the S3 hard cut; S1 rope and
wood creaks; S3 water slaps; S4 counter ticks for 1.6 s; S5 bubbles; S6 soft stamp where DAY 101 lands.
"""
import sys, os
import numpy as np
from dsp import SR, load_film, t2s, fade_env, bq, pan, reverb_ir, convolve_st, place, write_wav, tv_filter

rng = np.random.default_rng(11)


def smooth_noise(n, rate_hz, seed):
    """Slow random control signal in [-1, 1] (low-passed noise)."""
    r = np.random.default_rng(seed)
    k = max(4, int(n / SR * rate_hz) + 4)
    pts = r.uniform(-1, 1, k)
    x = np.interp(np.arange(n), np.linspace(0, n, k), pts)
    return np.convolve(x, np.ones(t2s(0.3)) / t2s(0.3), mode="same")


def pink(n, seed):
    r = np.random.default_rng(seed)
    X = np.fft.rfft(r.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    X[1:] /= np.sqrt(f[1:])
    X[0] = 0
    y = np.fft.irfft(X, n)
    return y / np.abs(y).max()


def ocean_wind(N, C, transition):
    n = N + t2s(0.5)
    t = np.arange(n) / SR
    bed = np.zeros((n, 2))
    # waves: pink noise, low-passed with a swell-driven cutoff, amplitude on a slow swell
    for ch, seed in ((0, 1), (1, 2)):
        w = pink(n, seed)
        swell = 0.55 + 0.45 * np.sin(2 * np.pi * t / 4.6 + ch * 0.9 + 0.4) * (0.8 + 0.2 * smooth_noise(n, 0.6, seed + 10))
        cutoff = 350 + 900 * swell ** 2
        w = tv_filter(w, "lp", cutoff, 0.6)
        wash = bq(pink(n, seed + 5), "bp", 2400, 0.5) * np.clip(swell - 0.6, 0, None) ** 2 * 1.6  # foam on crests
        bed[:, ch] = w * (0.35 + 0.65 * swell) + wash
    # wind: band-passed noise with a slowly wandering centre; widens (more level, decorrelated) from S2
    wind = np.zeros((n, 2))
    for ch, seed in ((0, 3), (1, 4)):
        centre = 520 + 260 * smooth_noise(n, 0.5, seed) + 120 * np.sin(2 * np.pi * t / 3.1 + ch)
        wv = tv_filter(pink(n, seed + 20), "bp", centre, 3.0)
        gust = 0.6 + 0.4 * smooth_noise(n, 0.4, seed + 30)
        wind[:, ch] = wv * gust
    width = np.clip((t - C[1] + 0.3) / 0.8, 0, 1)  # S2 "wind widens"
    mid = wind.mean(axis=1, keepdims=True)
    wind = mid * (1 - width[:, None]) + wind * width[:, None]
    wind *= (0.7 + 0.45 * width)[:, None]
    x = bed * 0.9 + wind * 0.55
    # underwater in S5: low-pass hard, add a low rumble; crossfaded across the whip transitions
    uw = np.zeros(n)
    a0, a1 = C[4] - transition / 2, C[5] + transition / 2
    uw[(t > a0) & (t < a1)] = 1.0
    uw = np.convolve(uw, np.ones(t2s(transition)) / t2s(transition), mode="same")
    under = bq(x, "lp", 260, 0.9) * 1.6 + pan(bq(pink(n, 9), "lp", 120), 0) * 0.5
    x = x * (1 - uw[:, None]) + under * uw[:, None]
    return x[:N]


def whoosh(dur, kind, seed):
    """Filtered-noise swoosh, loudest at its centre. kind: zoom-out / whip-left / whip-down / whip-up."""
    n = t2s(dur)
    u = np.linspace(0, 1, n)
    env = np.exp(-((u - 0.5) / 0.2) ** 2) * (u < 0.5) + np.exp(-((u - 0.5) / 0.14) ** 2) * (u >= 0.5)
    nz = np.random.default_rng(seed).standard_normal(n)
    if kind == "whip-down":
        f = 2200 * (1 - u) + 250 * u
    elif kind == "whip-up":
        f = 300 * (1 - u) + 3000 * u
    elif kind == "zoom-out":
        f = 1600 - 900 * np.abs(u - 0.5) * 2
    else:
        f = 700 + 1800 * np.exp(-((u - 0.5) / 0.22) ** 2)
    y = tv_filter(nz, "bp", f, 1.6) * env
    y += tv_filter(np.random.default_rng(seed + 1).standard_normal(n), "lp", f * 0.5, 0.7) * env * 0.6
    y = y / np.abs(y).max()
    if kind == "whip-left":
        p = 0.8 - 1.6 * u
    elif kind == "zoom-out":
        p = np.zeros(n)
        return np.stack([y, np.roll(y, t2s(0.012))], axis=1) * 0.7 * fade_env(n, 64, 64)[:, None]
    else:
        p = 0.2 * np.sin(2 * np.pi * u)
    return pan(y, p) * fade_env(n, 64, 64)[:, None]


def thud(dur=0.45):
    n = t2s(dur)
    t = np.arange(n) / SR
    fr = 42 + 70 * np.exp(-t / 0.035)
    body = np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-t / 0.13)
    knock = bq(rng.standard_normal(n), "bp", 180, 1.2) * np.exp(-t / 0.018) * 0.6
    y = (body + knock) * (1 - np.exp(-t / 0.0015))
    return pan(y / np.abs(y).max(), 0) * fade_env(n, 0, t2s(0.05))[:, None]


def creak(dur, f0, f1, seed):
    """Stick-slip impulse train through wood/rope resonances, pitch gliding f0 -> f1."""
    r = np.random.default_rng(seed)
    n = t2s(dur)
    u = np.linspace(0, 1, n)
    rate = f0 * (1 - u) + f1 * u
    rate *= 1 + 0.08 * r.standard_normal(n).cumsum() / np.sqrt(n)
    ph = np.cumsum(rate) / SR
    imp = np.zeros(n)
    idx = np.where(np.diff(np.floor(ph)) > 0)[0]
    imp[idx] = 0.6 + 0.4 * r.random(len(idx))
    y = sum(bq(imp, "bp", fc, q) * g for fc, q, g in ((420, 6, 1.0), (980, 8, 0.7), (1750, 9, 0.35), (2900, 10, 0.15)))
    env = np.sin(np.pi * u) ** 0.8
    y = y * env
    return y / np.abs(y).max()


def slap(seed, dur=0.35):
    r = np.random.default_rng(seed)
    n = t2s(dur)
    t = np.arange(n) / SR
    y = bq(r.standard_normal(n), "lp", 2200, 0.7) * np.exp(-t / 0.045) * (1 - np.exp(-t / 0.002))
    y += bq(r.standard_normal(n), "bp", 650, 1.5) * np.exp(-t / 0.09) * 0.5
    for _ in range(5):  # droplets
        i = r.integers(t2s(0.05), n - t2s(0.04))
        m = t2s(0.03)
        tt = np.arange(m) / SR
        y[i:i + m] += np.sin(2 * np.pi * (900 + 1200 * r.random()) * tt * (1 + 6 * tt)) * np.exp(-tt / 0.008) * 0.25
    y /= np.abs(y).max()
    return y * fade_env(n, 0, t2s(0.04))


def tick(seed):
    n = t2s(0.025)
    t = np.arange(n) / SR
    r = np.random.default_rng(seed)
    y = np.sin(2 * np.pi * 3400 * t) * np.exp(-t / 0.0025) + bq(r.standard_normal(n), "hp", 2500) * np.exp(-t / 0.0015) * 0.4
    return y / np.abs(y).max() * fade_env(n, 4, t2s(0.005))


def bubble(r):
    d = 0.02 + 0.05 * r.random()
    n = t2s(d)
    t = np.arange(n) / SR
    f = (300 + 900 * r.random()) * (1 + 3 * t / d)  # rising chirp
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / (d * 0.35)) * (1 - np.exp(-t / 0.002))
    return y


def stamp_sfx():
    n = t2s(0.4)
    t = np.arange(n) / SR
    fr = 70 + 90 * np.exp(-t / 0.02)
    y = np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-t / 0.07)
    y += bq(rng.standard_normal(n), "bp", 1400, 0.9) * np.exp(-t / 0.012) * 0.35  # paper/ink contact
    y *= 1 - np.exp(-t / 0.001)
    return pan(y / np.abs(y).max(), 0) * fade_env(n, 0, t2s(0.05))[:, None]


def main(film_dir):
    film, tim, cue = load_film(film_dir)
    C, N, END, tr = cue["cuts"], cue["n"], cue["dur"], cue["transition_s"]
    words = cue["words"]
    buf = np.zeros((N + t2s(2), 2))
    bed = ocean_wind(N, C, tr)
    buf[:N] += bed * 0.5
    ev = np.zeros_like(buf)  # discrete events (for reverb + reporting)
    # whooshes centred on blurred cuts
    for i in (1, 3, 4, 5):
        kind = cue["shots"][i]["transitionIn"]
        d = 0.7 if kind == "zoom-out" else 0.55
        place(ev, whoosh(d, kind, 100 + i) * 0.55, C[i] - d / 2)
    # S3 hard cut: low thud + water slap
    place(ev, thud() * 0.85, C[2] - 0.004)
    place(ev, pan(slap(5), -0.25) * 0.38, C[2] + 0.06)
    gap_after_engine = words[11]["end"] + 0.02
    place(ev, pan(slap(6), 0.3) * 0.32, gap_after_engine)
    # S1 rope / wood creaks (quiet; one before the first word lands, one mid-line)
    place(ev, pan(creak(0.55, 38, 22, 1), 0.35) * 0.22, 0.02)
    place(ev, pan(creak(0.7, 30, 45, 2), -0.4) * 0.16, 1.25)
    # S4 counter ticks: 1.6 s from the S4 cut, fast then easing out as the counter lands
    t, k = C[3] + 0.06, 0
    while t < C[3] + 1.6:
        place(ev, pan(tick(200 + k), 0.15 * np.sin(k)) * 0.16, t)
        prog = (t - C[3]) / 1.6
        t += 0.055 + 0.13 * prog ** 2.2
        k += 1
    # S5 bubbles
    r = np.random.default_rng(42)
    t = C[4] + 0.05
    while t < C[5] - 0.1:
        b = bubble(r)
        g = 0.12 + 0.12 * r.random()
        place(ev, pan(bq(b, "lp", 1800), r.uniform(-0.6, 0.6)) * g, t)
        t += r.exponential(0.09) + 0.02
    # S6 stamp where DAY 101 lands
    place(ev, stamp_sfx() * 0.5, cue["stamp"] - 0.005)
    wet = convolve_st(ev, reverb_ir(1.0, 0.01, 5000, seed=8))[: len(ev)]
    buf += ev + wet * 0.18
    x = bq(buf[:N], "hp", 28)
    # S6 tail: let the bed ring to the last frame, fade the very end
    fo = t2s(0.6)
    x[-fo:] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, fo)))[:, None]
    x[: t2s(0.02)] *= np.linspace(0, 1, t2s(0.02))[:, None]
    x = x / np.abs(x).max() * 0.5
    write_wav(os.path.join(film_dir, "audio", "work", "sfx_raw.wav"), x)
    print(f"sfx.wav {len(x) / SR:.4f}s; whooshes at {[round(C[i], 3) for i in (1, 3, 4, 5)]}, thud {C[2]:.3f}, stamp {cue['stamp']:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
