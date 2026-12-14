"""pet-rock sound effects -> FILM_DIR/audio/work/sfx_raw.wav (48 kHz stereo, full film length).

uv run --with numpy --with scipy --with soundfile sfx_pet.py FILM_DIR

Every event in timings.json "events" is hit on its frame, plus the extra picture beats (paper, flaps, till, bar
room, coin, pets, typewriter, beach, box build, hole punches, shavings, booklet, newspapers, TV applause, counter,
notes, child laugh, evening room). All synthesised. Room tones change with the location; total silence from the
rock clunk to the laugh cut.
"""
import sys, os
import numpy as np
from dsp import SR, load_film, t2s, fade_env, bq, pan, reverb_ir, convolve_st, place, write_wav, tv_filter
from sfx import pink, smooth_noise, whoosh, tick, stamp_sfx

rng = np.random.default_rng(1975)
FPS = 24


def nz(n, seed=None):
    return (np.random.default_rng(seed) if seed is not None else rng).standard_normal(n)


def norm(y):
    return y / (np.abs(y).max() + 1e-12)


def dec(n, tau, att=0.001):
    t = np.arange(n) / SR
    return np.exp(-t / tau) * (1 - np.exp(-t / att))


def click(f=2500, tau=0.006, q=1.2, n=0.04, body=0.0, fb=300):
    m = t2s(n)
    y = bq(nz(m), "bp", f, q) * dec(m, tau)
    if body:
        t = np.arange(m) / SR
        y += body * np.sin(2 * np.pi * fb * t) * dec(m, tau * 3)
    return norm(y)


def bell(partials, dur, tau, att=0.001):
    n = t2s(dur)
    t = np.arange(n) / SR
    y = sum(a * np.sin(2 * np.pi * f * t + i) * np.exp(-t / (tau * d)) for i, (f, a, d) in enumerate(partials))
    return norm(y * (1 - np.exp(-t / att))) * fade_env(n, 0, t2s(0.05))


def addat(y, c, t):
    """Add mono clip c into y at t seconds, clipped to y's length."""
    j = t2s(t)
    if j < len(y):
        m = min(len(c), len(y) - j)
        y[j:j + m] += c[:m]


def st(y, p=0.0, width=0.0):
    if width:
        return np.stack([y, np.roll(y, t2s(width))], 1) * 0.75
    return pan(y, p)


# ---------------- individual effects ----------------
def paper_rip(dur=0.55):
    n = t2s(dur)
    u = np.linspace(0, 1, n)
    rate = 900 * (0.5 + u)  # crackle density rises through the tear
    imp = (rng.random(n) < rate / SR) * rng.uniform(0.3, 1, n)
    y = bq(imp, "bp", 3200, 0.8) * 2 + bq(nz(n), "bp", 1800, 0.7) * 0.35 * smooth_noise(n, 25, 4) ** 2
    y += bq(nz(n), "lp", 900) * 0.15
    return norm(y * np.sin(np.pi * u) ** 0.4 * (0.4 + 0.6 * u))


def bow_pop():
    n = t2s(0.3)
    t = np.arange(n) / SR
    pop = np.sin(2 * np.pi * np.cumsum(260 + 900 * np.exp(-t / 0.01)) / SR) * dec(n, 0.03)
    flut = bq(nz(n), "bp", 2200, 1.2) * dec(n, 0.08) * (0.6 + 0.4 * np.sin(2 * np.pi * 38 * t))
    return norm(pop + flut * 0.4)


def flaps():
    n = t2s(0.3)
    y = np.zeros(n)
    for i, (d, f) in enumerate(((0.0, 380), (0.07, 460))):
        c = click(f, 0.025, 1.0, 0.2, body=0.8, fb=f * 0.5)
        j = t2s(d)
        y[j:j + len(c)] += c[: n - j] * (1.0 - 0.2 * i)
    return norm(y)


def sparkle(dur=0.7, base=4200):
    n = t2s(dur)
    y = np.zeros(n)
    for k in range(7):
        f = base * (1 + 0.15 * k) * rng.uniform(0.97, 1.03)
        b = bell([(f, 1.0, 1.0), (f * 2.01, 0.3, 0.6)], dur, 0.12)
        j = t2s(0.045 * k)
        y[j:] += b[: n - j] * (0.9 ** k)
    return norm(y) * fade_env(n, t2s(0.003), t2s(0.1))


def till():
    """Cash register: key clunk, drawer bell, drawer roll-out with rattle."""
    n = t2s(1.0)
    y = np.zeros(n)
    y[: t2s(0.06)] += click(900, 0.012, 1.0, 0.06, body=0.6, fb=220) * 0.6
    b = bell([(2093, 1.0, 1.0), (3140, 0.6, 0.7), (4186, 0.4, 0.5), (5280, 0.2, 0.3)], 0.95, 0.35)
    addat(y, b, 0.04)
    r = bq(nz(t2s(0.3)), "bp", 1100, 1.5) * np.sin(np.pi * np.linspace(0, 1, t2s(0.3))) * 0.35
    r *= 0.6 + 0.4 * np.sign(np.sin(2 * np.pi * 45 * np.arange(len(r)) / SR))
    addat(y, r, 0.06)
    y[t2s(0.36): t2s(0.36) + t2s(0.08)] += click(500, 0.02, 1.0, 0.08, body=1.0, fb=120) * 0.5
    return norm(y)


def slide(dur=0.7, f=900, seed=3):
    n = t2s(dur)
    u = np.linspace(0, 1, n)
    y = tv_filter(nz(n, seed), "bp", f * (1 + 0.2 * smooth_noise(n, 8, seed)), 2.0)
    y *= (0.6 + 0.4 * np.abs(smooth_noise(n, 30, seed + 1))) * np.sin(np.pi * u) ** 0.7
    return norm(y)


def tape_rewind(dur=0.38):
    n = t2s(dur)
    u = np.linspace(0, 1, n)
    f = 400 * (1 - u) + 2600 * u
    ph = 2 * np.pi * np.cumsum(f * (1 + 0.03 * np.sin(2 * np.pi * 31 * u * dur))) / SR
    y = np.sin(ph) * 0.4 + tv_filter(nz(n), "bp", f * 1.5, 2.0)
    return norm(y * np.sin(np.pi * u) ** 1.2)


def murmur(n, seed):
    """Bar crowd murmur: several voices of formant-filtered noise, syllable-rate amplitude modulation."""
    r = np.random.default_rng(seed)
    t = np.arange(n) / SR
    y = np.zeros(n)
    for v in range(6):
        src = nz(n, seed + v)
        f1 = 500 + 250 * smooth_noise(n, 3, seed + 10 + v)
        part = tv_filter(src, "bp", f1, 2.0) + 0.5 * tv_filter(nz(n, seed + 20 + v), "bp", f1 * 2.3, 3.0)
        syl = np.clip(np.sin(2 * np.pi * r.uniform(3.5, 5.5) * t + r.uniform(0, 6)), 0, None) ** 0.7
        talk = np.clip(smooth_noise(n, 0.6, seed + 30 + v) + 0.2, 0, None)
        y += part * syl * talk
    return norm(y)


def fan(n):
    t = np.arange(n) / SR
    hum = sum(a * np.sin(2 * np.pi * f * t) for f, a in ((100, 0.5), (200, 0.3), (300, 0.15)))
    sw = bq(pink(n, 41), "bp", 700, 0.8) * (0.55 + 0.45 * np.sin(2 * np.pi * 2.2 * t)) ** 2
    return norm(hum * 0.08 + sw)


def glass_clink(seed):
    r = np.random.default_rng(seed)
    f = r.uniform(2800, 4200)
    return bell([(f, 1.0, 1.0), (f * 1.52, 0.5, 0.6), (f * 2.3, 0.25, 0.4)], 0.4, 0.09)


def coin_flip():
    n = t2s(0.75)
    t = np.arange(n) / SR
    y = np.zeros(n)
    y[: t2s(0.03)] += click(3000, 0.004, 1.0, 0.03) * 0.6  # thumb flick
    ring = bell([(5200, 1.0, 1.0), (7600, 0.6, 0.7), (9100, 0.3, 0.5)], 0.6, 0.25)
    ring *= 0.45 + 0.55 * np.abs(np.sin(2 * np.pi * 9 * np.arange(len(ring)) / SR))  # spinning
    addat(y, ring[: n - t2s(0.01)], 0.01)
    c = click(1800, 0.01, 0.8, 0.05, body=0.5, fb=400)  # caught in the palm
    addat(y, c[: n - t2s(0.62)] * 0.7, 0.62)
    return norm(y)


def dog_pant_leash():
    n = t2s(0.65)
    t = np.arange(n) / SR
    pant = bq(nz(n), "bp", 1300, 1.0) * np.clip(np.sin(2 * np.pi * 6.5 * t), 0, None) ** 2
    pant += bq(nz(n), "bp", 650, 1.5) * np.clip(np.sin(2 * np.pi * 6.5 * t + 3.1), 0, None) ** 2 * 0.5
    leash = np.zeros(n)
    for k in range(5):  # chain jingle and strain
        j = t2s(0.08 + 0.1 * k)
        g = glass_clink(60 + k)[: t2s(0.12)] * 0.25
        leash[j:j + len(g)] += g[: n - j]
    strain = bq(nz(n), "bp", 420, 6) * np.sin(np.pi * t / t[-1]) * 0.5
    return norm(pant + leash + strain)


def cat_growl():
    n = t2s(0.6)
    t = np.arange(n) / SR
    rate = 26 + 4 * np.sin(2 * np.pi * 1.5 * t)
    ph = np.cumsum(rate) / SR
    imp = np.zeros(n)
    imp[np.where(np.diff(np.floor(ph)) > 0)[0]] = 1
    y = bq(imp, "bp", 450, 3) + 0.6 * bq(imp, "bp", 900, 4) + 0.3 * bq(imp, "bp", 1600, 5)
    y += bq(nz(n), "bp", 700, 1.5) * 0.05
    return norm(y * np.sin(np.pi * t / t[-1]) ** 0.6)


def drip():
    n = t2s(0.35)
    t = np.arange(n) / SR
    f = 900 * (1 + 2.2 * t / 0.04).clip(max=3.2)
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * dec(n, 0.03, 0.0008)
    return norm(y + bq(nz(n), "bp", 3000, 2) * dec(n, 0.004) * 0.2)


def clunk():
    n = t2s(0.4)
    t = np.arange(n) / SR
    fr = 95 + 120 * np.exp(-t / 0.01)
    body = np.sin(2 * np.pi * np.cumsum(fr) / SR) * dec(n, 0.06)
    wood = sum(g * bq(nz(n), "bp", f, 8) for f, g in ((420, 1.0), (1150, 0.6), (2300, 0.3))) * dec(n, 0.025)
    return norm(body + wood * 1.4 + click(3500, 0.002, 1, 0.4) * 0.3)


def laugh(f0, dur, seed, rate=5.2):
    """'ha-ha-ha': glottal pulse train through /a/ formants, syllable envelope, falling pitch, breathy."""
    r = np.random.default_rng(seed)
    n = t2s(dur)
    t = np.arange(n) / SR
    u = t / dur
    f = f0 * (1.25 - 0.4 * u) * (1 + 0.04 * smooth_noise(n, 8, seed))
    ph = np.cumsum(f) / SR
    imp = np.zeros(n)
    imp[np.where(np.diff(np.floor(ph)) > 0)[0]] = 1
    src = bq(imp, "lp", 3000) + bq(nz(n, seed), "hp", 800) * 0.04
    y = bq(src, "bp", 750, 4) + 0.8 * bq(src, "bp", 1250, 5) + 0.35 * bq(src, "bp", 2600, 6)
    syl = np.clip(np.sin(2 * np.pi * rate * (1 - 0.25 * u) * t + r.uniform(0, 1)), 0, None) ** 1.3
    asp = bq(nz(n, seed + 1), "bp", 1500, 1.0) * np.clip(np.sin(2 * np.pi * rate * (1 - 0.25 * u) * t - 0.9), 0, None) ** 3 * 0.25
    return norm((y * syl + asp) * (1 - u) ** 0.6 * fade_env(n, t2s(0.02), t2s(0.1)))


def glass_tip():
    n = t2s(0.7)
    y = np.zeros(n)
    c = glass_clink(9)
    y[: len(c)] += c[:n]
    t = np.arange(n) / SR
    wob = bq(nz(n), "bp", 2600, 6) * np.abs(np.sin(2 * np.pi * 7 * t)) * dec(n, 0.25) * 0.4
    k = click(1500, 0.01, 1.0, 0.06, body=0.5, fb=500)
    addat(y, k * 0.6, 0.42)
    return norm(y + wob)


def key_clack(seed):
    r = np.random.default_rng(seed)
    n = t2s(0.06)
    t = np.arange(n) / SR
    y = bq(nz(n, seed), "bp", r.uniform(2200, 3600), 1.5) * dec(n, 0.004)
    y += np.sin(2 * np.pi * r.uniform(260, 340) * t) * dec(n, 0.012) * 0.7
    y[t2s(0.018):] += bq(nz(n - t2s(0.018), seed + 1), "bp", 1800, 2) * dec(n - t2s(0.018), 0.003) * 0.4  # type bar return
    return norm(y)


def carriage_return():
    n = t2s(0.7)
    y = np.zeros(n)
    b = bell([(2550, 1.0, 1.0), (6100, 0.4, 0.5)], 0.6, 0.18)
    y[: len(b)] += b
    zipn = t2s(0.25)
    zz = np.zeros(zipn)
    for k in range(int(0.25 * 55)):
        c = click(3000, 0.002, 1.5, 0.01)
        j = int(k / 55 * SR)
        zz[j:j + len(c)] += c[: zipn - j] * 0.35
    addat(y, zz, 0.08)
    c = click(800, 0.02, 1, 0.08, body=0.8, fb=200)
    addat(y, c * 0.5, 0.34)
    return norm(y)


def crumple_throw(seed):
    n = t2s(0.55)
    y = np.zeros(n)
    m = t2s(0.15)
    imp = (rng.random(m) < 1500 / SR) * rng.uniform(0.3, 1, m)
    y[:m] += bq(imp, "bp", 2800, 0.8) * 2
    w = whoosh(0.25, "whip-left", seed).mean(1)
    addat(y, w * 0.5, 0.12)
    c = click(1400, 0.008, 1.0, 0.05, body=0.3, fb=350)
    addat(y, c * 0.5, 0.45)
    return norm(y)


def surf(n, seed=5):
    t = np.arange(n) / SR
    x = np.zeros((n, 2))
    for ch in (0, 1):
        swell = 0.55 + 0.45 * np.sin(2 * np.pi * t / 3.2 + ch * 0.7) * (0.8 + 0.2 * smooth_noise(n, 0.7, seed + ch))
        sea = tv_filter(pink(n, seed + ch), "lp", 400 + 1300 * swell ** 2, 0.6) * (0.35 + 0.65 * swell)
        wash = bq(pink(n, seed + 5 + ch), "bp", 2400, 0.5) * np.clip(swell - 0.5, 0, None) ** 2 * 1.6
        x[:, ch] = sea + wash
    return x / np.abs(x).max()


def stones_pour(dur=1.0):
    n = t2s(dur)
    u = np.linspace(0, 1, n)
    dens = 260 * np.sin(np.pi * u) ** 0.8
    y = np.zeros(n)
    for i in np.where(rng.random(n) < dens / SR)[0]:
        c = click(rng.uniform(1800, 4200), rng.uniform(0.002, 0.006), 4, 0.03)
        y[i:i + len(c)] += c[: n - i] * rng.uniform(0.2, 1)
    y += bq(nz(n), "lp", 700) * np.sin(np.pi * u) * 0.2  # sack
    return norm(y)


def cardboard_snap():
    m = t2s(0.08)
    return norm(click(1300, 0.012, 0.9, 0.08, body=0.5, fb=260) + bq(nz(m), "hp", 3000) * dec(m, 0.003) * 0.3)


def box_land():
    n = t2s(0.3)
    t = np.arange(n) / SR
    y = np.sin(2 * np.pi * np.cumsum(110 + 120 * np.exp(-t / 0.01)) / SR) * dec(n, 0.05)
    y += bq(nz(n), "bp", 600, 1.0) * dec(n, 0.02) * 0.8
    return norm(y)


def hole_punch():
    n = t2s(0.12)
    t = np.arange(n) / SR
    y = click(2600, 0.004, 1.0, 0.12) + np.sin(2 * np.pi * 240 * t) * dec(n, 0.015) * 0.5
    y[t2s(0.03):] += bq(nz(n - t2s(0.03)), "bp", 1800, 2.0) * dec(n - t2s(0.03), 0.006) * 0.35
    return norm(y)


def rustle(dur=0.6, f=2400, seed=8):
    n = t2s(dur)
    u = np.linspace(0, 1, n)
    imp = (rng.random(n) < 700 / SR) * rng.uniform(0.2, 1, n)
    y = bq(imp, "bp", f, 0.7) * 1.5 + bq(nz(n, seed), "bp", f * 0.6, 0.8) * 0.2 * np.abs(smooth_noise(n, 12, seed))
    return norm(y * np.sin(np.pi * u) ** 0.7)


def booklet_slap():
    n = t2s(0.3)
    t = np.arange(n) / SR
    y = bq(nz(n), "lp", 2500) * dec(n, 0.018) + np.sin(2 * np.pi * np.cumsum(140 + 160 * np.exp(-t / 0.008)) / SR) * dec(n, 0.04) * 0.8
    return norm(y)


def riffle(dur=0.45, rate=28):
    n = t2s(dur)
    y = np.zeros(n)
    for k in range(int(dur * rate)):
        c = click(rng.uniform(1600, 2600), 0.006, 1.0, 0.03)
        j = t2s(k / rate * (1 + 0.1 * rng.standard_normal()) if k else 0)
        y[j:j + len(c)] += c[: n - j] * rng.uniform(0.5, 1)
    return norm(y * np.linspace(1, 0.5, n))


def star_bell():
    b = bell([(3136, 1.0, 1.0), (4699, 0.5, 0.7), (6272, 0.35, 0.5), (8372, 0.2, 0.3)], 1.0, 0.3)
    s = sparkle(0.6, 5200)
    b[: len(s)] += s * 0.35
    return norm(b)


def rock_roll(dur):
    n = t2s(dur)
    t = np.arange(n) / SR
    rumble = bq(nz(n), "lp", 500) * (0.6 + 0.4 * np.abs(smooth_noise(n, 14, 3)))
    y = rumble * 0.6
    tt = 0.0
    while tt < dur - 0.05:
        c = click(rng.uniform(700, 1400), 0.01, 2, 0.05, body=0.5, fb=180)
        j = t2s(tt)
        y[j:j + len(c)] += c[: n - j] * rng.uniform(0.4, 0.9)
        tt += 1 / 9 * rng.uniform(0.7, 1.3)
    return norm(y * fade_env(n, t2s(0.04), t2s(0.03)))


def news_slam():
    n = t2s(0.5)
    t = np.arange(n) / SR
    y = bq(nz(n), "bp", 1500, 0.6) * dec(n, 0.03) + np.sin(2 * np.pi * np.cumsum(70 + 120 * np.exp(-t / 0.012)) / SR) * dec(n, 0.08)
    y += bq(nz(n), "bp", 3200, 1.0) * dec(n, 0.06) * 0.25 * (1 + np.sin(2 * np.pi * 40 * t))  # paper flutter
    return norm(y)


def phone_ring(dur=0.95):
    n = t2s(dur)
    t = np.arange(n) / SR
    b = sum(a * np.sin(2 * np.pi * f * t) for f, a in ((1120, 1.0), (1680, 0.6), (2450, 0.4), (3300, 0.2)))
    ham = 0.35 + 0.65 * np.abs(np.sin(2 * np.pi * 10 * t))  # 20 strikes a second
    return norm(b * ham * fade_env(n, t2s(0.005), t2s(0.12)))


def applause(dur, seed=4):
    n = t2s(dur)
    y = np.zeros(n)
    for i in np.where(np.random.default_rng(seed).random(n) < 70 / SR)[0]:
        c = click(rng.uniform(900, 2600), 0.006, 1.2, 0.03)
        y[i:i + len(c)] += c[: n - i] * rng.uniform(0.3, 1)
    y += bq(nz(n), "bp", 1500, 0.6) * 0.15
    # through a small TV speaker: band-limited, boxy, a little crunchy
    y = bq(bq(y, "hp", 450, 0.9), "lp", 3500, 0.9)
    y = bq(y, "peak", 1100, 2, 6)
    y = np.tanh(2.2 * norm(y))
    return norm(y * fade_env(n, t2s(0.08), t2s(0.2)))


def counter_runup(dur):
    n = t2s(dur)
    y = np.zeros(n)
    t, k = 0.0, 0
    while t < dur - 0.02:
        u = t / dur
        c = click(1500 + 1800 * u, 0.004, 3, 0.03, body=0.4, fb=600 + 500 * u)
        j = t2s(t)
        y[j:j + len(c)] += c[: n - j] * (0.5 + 0.5 * u)
        t += 1 / (4 + 22 * u ** 1.5)
        k += 1
    return norm(y)


def notes_flutter(dur=0.9):
    n = t2s(dur)
    u = np.linspace(0, 1, n)
    y = rustle(dur, 2000, 13) * 0.6
    t = np.arange(n) / SR
    y += bq(nz(n), "bp", 1200, 1.5) * np.abs(np.sin(2 * np.pi * 13 * t)) * 0.3
    return norm(y * np.sin(np.pi * u) ** 0.5)


def crickets(n, seed=21):
    t = np.arange(n) / SR
    r = np.random.default_rng(seed)
    y = np.zeros(n)
    for k in range(2):
        f = r.uniform(4300, 4800)
        chirp = (np.sin(2 * np.pi * 1.1 * t + k * 2) > 0.6) * (np.sin(2 * np.pi * 30 * t) > 0)
        y += np.sin(2 * np.pi * f * t) * bq(chirp.astype(float), "lp", 120)
    return y


def room(n, seed, lp=600, amt=1.0):
    return np.stack([bq(pink(n, seed), "lp", lp), bq(pink(n, seed + 1), "lp", lp)], 1) * amt


def main(film_dir):
    film, tim, cue = load_film(film_dir)
    N, words = cue["n"], cue["words"]
    S = {s["id"]: s["start"] for s in tim["shots"]}
    E = {e["id"]: e["time"] for e in tim["events"]}
    W = lambda w, line, nth=0: [x for x in words if x["line"] == line and x["w"] == w][nth]
    END = cue["dur"]
    pad = N + t2s(3)
    bed = np.zeros((pad, 2))
    fx = np.zeros((pad, 2))

    def span(a, b, clip, fade=0.15):
        i, j = t2s(a), t2s(b)
        c = clip[: j - i].copy()
        c *= fade_env(len(c), t2s(fade), t2s(fade))[:, None]
        bed[i:i + len(c)] += c

    # ---------------- room tones by location ----------------
    span(0.0, S["S4"] + 0.05, room(t2s(S["S4"] + 0.05), 1, 500, 0.5), 0.2)                 # Christmas living room
    n_bar = t2s(E["rock_clunk"] - S["S4"])
    bar = room(n_bar, 3, 700, 0.4) + st(murmur(n_bar, 30), width=0.013) * 0.9 + st(fan(n_bar), 0.3) * 0.45
    span(S["S4"], E["rock_clunk"], bar, 0.12)
    n_bar2 = t2s(S["S11"] - S["S10"])
    bar2 = room(n_bar2, 5, 700, 0.4) + st(murmur(n_bar2, 31), width=0.013) * 0.9 + st(fan(n_bar2), 0.3) * 0.45
    span(S["S10"], S["S11"] + 0.1, bar2, 0.02)                                              # hard cut back in
    span(S["S11"], S["S12"], room(t2s(S["S12"] - S["S11"]), 7, 450, 0.45), 0.1)             # home
    span(S["S12"], S["S13"] + 0.2, surf(t2s(S["S13"] + 0.2 - S["S12"])) * 1.1, 0.25)        # beach
    span(S["S13"], S["S14"], room(t2s(S["S14"] - S["S13"]), 9, 300, 0.25), 0.2)             # near silence
    span(S["S14"], S["S27"], room(t2s(S["S27"] - S["S14"]), 11, 500, 0.4), 0.2)             # workshop / montage
    span(S["S27"], S["S30"], room(t2s(S["S30"] - S["S27"]), 13, 300, 0.25), 0.3)            # quiet, settling
    n_ev = t2s(END - S["S30"] + 0.5)
    eve = room(n_ev, 15, 400, 0.4) + st(crickets(n_ev), width=0.02) * 0.05
    span(S["S30"], END + 0.5, eve, 0.4)                                                     # evening

    # ---------------- effects ----------------
    P = lambda clip, t, g, p=0.0: place(fx, st(clip, p) if clip.ndim == 1 else clip, t) if g == 1 else place(fx, (st(clip, p) if clip.ndim == 1 else clip) * g, t)
    # S1-S3
    P(paper_rip(), E["paper_rip"] - 0.05, 0.6, -0.2)
    P(bow_pop(), E["paper_rip"] + 0.7, 0.45, 0.2)
    P(flaps(), E["box_pop_glint"] - 0.004, 0.7, 0.0)
    P(sparkle(), W("rock.", 0)["start"], 0.25, 0.3)
    P(till(), E["register_1"] - 0.004, 0.55, -0.1)
    P(till(), E["register_1"] + 0.5 - 0.004, 0.45, 0.25)
    P(slide(0.8, 850, 3), E["register_1"] + 0.15, 0.35, 0.4)
    # S4 bar
    P(tape_rewind(), S["S4"] - 0.19, 0.4, 0.0)
    for k, t in enumerate((6.6, 9.3, 12.2, 14.6)):
        P(glass_clink(70 + k), t, 0.12, (-0.5, 0.4, -0.2, 0.6)[k])
    P(coin_flip(), W("broke", 1)["start"] - 0.02, 0.35, 0.2)
    # S7 pets, one per beat
    b7 = [x["start"] for x in tim["shots"][6]["beats"]]
    P(dog_pant_leash(), b7[0], 0.4, -0.3)
    P(cat_growl(), b7[1], 0.5, 0.2)
    P(drip(), b7[2] + 0.12, 0.45, 0.1)
    # S9 clunk, then nothing until the laugh cut
    P(clunk(), E["rock_clunk"] - 0.003, 0.9, 0.0)
    # S10 laugh from the hard cut, glass tipping
    for f0, d, sd, rt, p_, g_, dl in ((140, 1.5, 1, 5.2, -0.35, 1.0, 0.0), (210, 1.3, 2, 5.8, 0.3, 0.9, 0.06), (110, 1.6, 3, 4.6, 0.05, 0.8, 0.03)):
        place(fx, st(laugh(f0, d, sd, rt), p_) * 0.55 * g_, S["S10"] + dl)
    P(glass_tip(), 17.0, 0.35, 0.4)
    # S11 typewriter
    t = S["S11"] + 0.3
    while t < S["S12"] - 0.45:
        g = 0.5 if t < E["typewriter"] - 0.01 else 0.7
        P(key_clack(int(t * 1000)), t, g * rng.uniform(0.7, 1.0), 0.15)
        t += rng.uniform(0.07, 0.15)
    P(key_clack(1), E["typewriter"], 0.8, 0.15)
    P(carriage_return(), S["S12"] - 0.42, 0.4, 0.2)
    P(crumple_throw(91), S["S11"] + 0.45, 0.3, -0.4)
    P(crumple_throw(92), S["S11"] + 0.95, 0.3, 0.5)
    # S12 beach
    P(whoosh(0.5, "zoom-out", 3), E["surf"] - 0.1, 0.25)
    P(stones_pour(), E["stones_pour"] - 0.02, 0.5, -0.1)
    P(bell([(4186, 1, 1), (6272, 0.4, 0.6)], 0.5, 0.12), W("cent", 5)["start"], 0.25, 0.3)
    # S14 box build
    for k in range(4):
        P(cardboard_snap(), 24.80 + 0.07 * k, 0.4, (-0.3, 0.3, -0.15, 0.15)[k])
    P(box_land(), 25.08 - 0.003, 0.55, 0.0)
    # S15 six hole punches every 4 frames from "air"
    for k in range(6):
        P(hole_punch(), W("air", 7)["start"] + k * 4 / FPS, 0.35, -0.3 + 0.12 * k)
    # S16 shavings, rock settles
    P(rustle(0.7, 2400, 8), 28.17 - 0.35, 0.35, 0.0)
    P(box_land(), 28.17, 0.18, 0.0)
    # S17 booklet
    P(booklet_slap(), 30.0 - 0.003, 0.55, 0.0)
    P(riffle(), 30.4, 0.3, 0.2)
    # S18 ticks
    for k in ("tick_sits", "tick_stays"):
        P(tick(5 if k == "tick_sits" else 6), E[k], 0.6, 0.2)
    # S19 gold star bell
    P(star_bell(), E["bell_natural"] - 0.002, 0.35, 0.25)
    # S20 roll and dead stop
    rd = E["roll_stop"] - E["roll"]
    P(rock_roll(rd), E["roll"], 0.4, np.linspace(-0.5, 0.4, t2s(rd)))
    P(clunk(), E["roll_stop"] - 0.003, 0.5, 0.4)
    # S21 stamp
    P(stamp_sfx(), E["stamp_hundreds"] - 0.003, 0.7)
    P(stamp_sfx(), E["stamp_manual"] - 0.003, 0.2)  # small stamp under the booklet slap
    # S22 newspapers, phone
    P(whoosh(0.4, "whip-down", 7), E["newspaper_slam"] - 0.3, 0.45)
    P(news_slam(), E["newspaper_slam"] - 0.003, 0.65, -0.1)
    P(phone_ring(), E["phone"], 0.42, 0.45)
    # S23 TV applause
    P(applause(S["S24"] - E["applause"] + 0.05), E["applause"], 0.52, 0.0)
    # S24 whip + till
    place(fx, whoosh(0.36, "whip-left", 9) * 0.45, S["S24"] - 0.18)
    P(till(), E["register_2"] - 0.004, 0.72, 0.1)
    # S25 counter run-up, boxes off shelves, stamp on the million
    P(counter_runup(E["stamp_million"] - E["counter_runup"]), E["counter_runup"], 0.45, 0.1)
    for k, t in enumerate((45.95, 46.3, 46.6, 46.85)):
        place(fx, whoosh(0.3, "whip-left" if k % 2 else "whip-up", 20 + k) * 0.25, t - 0.15)
    P(stamp_sfx(), E["stamp_million"] - 0.003, 0.8)
    # S26 cha-ching and notes
    P(till(), 48.4 - 0.004, 0.55, 0.0)
    P(notes_flutter(0.9), 48.5, 0.3, 0.3)
    P(notes_flutter(0.7), 48.85, 0.2, -0.3)
    # S29 child's laugh, soft, into the pause between the two sentences
    P(laugh(330, 0.6, 7, 7.0), W("product.", 19)["end"] - 0.05, 0.12, -0.3)
    # S30 final chime on the pat
    ch = bell([(2637, 1.0, 1.0), (3951, 0.5, 0.8), (5274, 0.3, 0.5)], 2.5, 0.8, att=0.004)
    P(np.stack([ch, np.roll(ch, t2s(0.007))], 1), E["final_chime"] - 0.003, 0.3)

    wet = convolve_st(fx, reverb_ir(0.7, 0.008, 5000, seed=8))[:pad]
    x = bed * 0.5 + fx + wet * 0.12
    # total silence from the clunk's decay to the laugh cut (clunk itself rings ~0.15 s)
    tt = np.arange(pad) / SR
    g = np.ones(pad)
    g[(tt >= E["rock_clunk"] + 0.15) & (tt < S["S10"])] = 0.0
    g = np.convolve(g, np.ones(t2s(0.01)) / t2s(0.01), mode="same")
    x = x * g[:, None]
    x = bq(x[:N], "hp", 30)
    fo = t2s(0.6)
    x[-fo:] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, fo)))[:, None]
    x[: t2s(0.01)] *= np.linspace(0, 1, t2s(0.01))[:, None]
    x = x / np.abs(x).max() * 0.5
    write_wav(os.path.join(film_dir, "audio", "work", "sfx_raw.wav"), x)
    print(f"sfx_raw.wav {len(x) / SR:.4f}s  broke {W('broke', 1)['start']:.3f}  air {W('air', 7)['start']:.3f}  silence {E['rock_clunk'] + 0.15:.3f}-{S['S10']:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
