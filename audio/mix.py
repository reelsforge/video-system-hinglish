"""Mix + master: voice on top, music ~19 dB under during speech (ducked under words), SFX under that.

uv run --with numpy --with scipy --with soundfile --with pyloudnorm mix.py FILM_DIR [--keep-voice] [--scratch]

--scratch: write only voice.wav and scratch_mix.wav (animatic temp mix).

--keep-voice: reuse the existing FILM_DIR/audio/voice.wav unchanged (picture-locked) and re-balance only the
music and SFX against it.

Inputs (FILM_DIR/audio/work): voice_raw.wav (narrate.py), music_raw.wav (score.py), sfx_raw.wav (sfx.py).
Outputs (FILM_DIR/audio): voice.wav, music.wav, sfx.wav (post-fader stems, same gain staging as the mix, so
they sum to the pre-limiter mix) and mix.wav mastered to -14 LUFS integrated, true peak <= -1 dBTP.
"""
import sys, os
import numpy as np, soundfile as sf, pyloudnorm as pyln
from scipy import signal
from dsp import SR, load_film, t2s, bq, reverb_ir, convolve_st, write_wav

TARGET_LUFS = -14.0
TP_CEIL_DB = -1.3          # limiter ceiling (true peak, 4x oversampled), a little margin under -1 dBTP
MUSIC_UNDER_VOICE = 18.3   # dB, measured over speech
SFX_UNDER_VOICE = 21.0     # dB, measured over speech
DUCK_MUSIC_DB = 3.0        # extra dip under words
DUCK_SFX_DB = 3.0
BAND_DUCK_MUSIC_DB = 3.0   # extra dip of the 300 Hz-4 kHz band of the music under words (dynamic EQ)
BAND_DUCK_SFX_DB = 12.0    # same for SFX (whooshes over words)
MIN_BAND_RATIO_DB = 19.5   # voice-keyed band follower target (300 Hz-4 kHz, 40 ms windows)
MIN_BROAD_RATIO_DB = 13.0  # full-band voice over music+SFX on every word (low thumps, room tone)
VOICE_REF = None

meter = pyln.Meter(SR)


def lufs(x):
    return meter.integrated_loudness(x if x.ndim == 2 else np.stack([x, x], 1))


def fit(x, n):
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    return np.pad(x, ((0, max(0, n - len(x))), (0, 0)))[:n]


def speech_mask(words, n, attack=0.06, release=0.22):
    m = np.zeros(n)
    for w in words:
        m[t2s(w["start"]): t2s(w["end"])] = 1.0
    # bridge tiny gaps between words, then smooth (asymmetric: duck early, release slower)
    k = t2s(0.12)
    m = np.convolve(m, np.ones(k), mode="same") > 0
    m = m.astype(float)
    out = np.zeros(n)
    a, r = np.exp(-1 / (attack * SR)), np.exp(-1 / (release * SR))
    # run the one-pole on a lead-shifted copy so the duck is already down when the word starts
    lead = t2s(attack)
    m = np.concatenate([m[lead:], np.zeros(lead)])
    y = 0.0
    zi_a = signal.lfilter([1 - a], [1, -a], m)  # fast rise
    zi_r = signal.lfilter([1 - r], [1, -r], m)  # slow fall
    out = np.maximum(zi_a, zi_r)
    return np.clip(out, 0, 1)


def band_duck(x, sp, depth_db, lo=300, hi=4000):
    """Dynamic EQ: dip only the speech band of x by depth_db * sp (zero-phase split, so band + rest == x)."""
    sos = signal.butter(2, [lo, hi], "bp", fs=SR, output="sos")
    band = signal.sosfiltfilt(sos, x, axis=0)
    rest = x - band
    return rest + band * (10 ** (-depth_db * sp / 20))[:, None]


def compress(x, thr_db=-20, ratio=3.0, att=0.005, rel=0.08, makeup_db=0.0):
    mono = np.abs(x).max(axis=1) if x.ndim == 2 else np.abs(x)
    a, r = np.exp(-1 / (att * SR)), np.exp(-1 / (rel * SR))
    env = np.zeros_like(mono)
    e = 0.0
    for i, v in enumerate(mono):  # peak follower (12 s of audio: fine in a loop)
        e = a * e + (1 - a) * v if v > e else r * e + (1 - r) * v
        env[i] = e
    lvl = 20 * np.log10(env + 1e-9)
    gr = np.minimum(0, (thr_db - lvl) * (1 - 1 / ratio))
    g = 10 ** ((gr + makeup_db) / 20)
    return x * (g[:, None] if x.ndim == 2 else g)


def phase_rotate(x, freqs=(120, 240, 480), q=0.7):
    """Broadcast-style allpass phase rotator: makes asymmetric glottal peaks symmetric (~2 dB lower crest)."""
    for f in freqs:
        w = 2 * np.pi * f / SR
        a, c = np.sin(w) / (2 * q), np.cos(w)
        b, A = np.array([1 - a, -2 * c, 1 + a]), np.array([1 + a, -2 * c, 1 - a])
        x = signal.lfilter(b / A[0], A / A[0], x, axis=0)
    return x


def true_peak_db(x):
    up = signal.resample_poly(x, 4, 1, axis=0)
    return 20 * np.log10(np.abs(up).max() + 1e-12)


def limit(x, ceil_db, look=0.003, rel=0.06):
    """Look-ahead peak limiter driven by a 4x-oversampled peak estimate (smooth gain, no clipping)."""
    ceil = 10 ** (ceil_db / 20)
    up = np.abs(signal.resample_poly(x, 4, 1, axis=0)).max(axis=1)
    pk = up.reshape(-1, 4).max(axis=1)[: len(x)]
    pk = np.pad(pk, (0, len(x) - len(pk)))
    need = np.minimum(1.0, ceil / np.maximum(pk, 1e-9))
    L = t2s(look)
    # min over the look-ahead window, then smooth attack (raised cosine) and exponential release
    need = np.array([need[max(0, i - L): i + L + 1].min() for i in range(len(need))]) if (need < 1).any() else need
    g = np.ones_like(need)
    r = np.exp(-1 / (rel * SR))
    cur = 1.0
    for i, v in enumerate(need):
        cur = v if v < cur else r * cur + (1 - r) * v
        g[i] = cur
    win = np.hanning(2 * L + 1)
    g = np.convolve(np.pad(g, L, mode="edge"), win / win.sum(), mode="valid")
    limit.busy = float((g < 10 ** (-1 / 20)).mean())  # fraction of time with > 1 dB gain reduction
    return x * g[:, None], 20 * np.log10(g.min())


def main(film_dir):
    film, tim, cue = load_film(film_dir)
    N, words = cue["n"], cue["words"]
    work = os.path.join(film_dir, "audio", "work")
    keep_voice = "--keep-voice" in sys.argv
    if keep_voice:  # reuse the delivered, locked voice stem bit-for-bit
        v, sr = sf.read(os.path.join(film_dir, "audio", "voice.wav"), dtype="float32")
        v = v.astype(np.float64)
    else:
        v, sr = sf.read(os.path.join(work, "voice_raw.wav"), dtype="float64")
    assert sr == SR
    mus = sf.read(os.path.join(work, "music_raw.wav"), dtype="float64")[0]
    fx = sf.read(os.path.join(work, "sfx_raw.wav"), dtype="float64")[0]
    v, mus, fx = fit(v, N), fit(mus, N), fit(fx, N)

    sp = speech_mask(words, N)
    speech_idx = np.zeros(N, bool)
    for w in words:
        speech_idx[t2s(w["start"]): t2s(w["end"])] = True

    def under_speech(x):
        return lufs(x[speech_idx])

    if keep_voice:
        Lv = under_speech(v)
    else:
        v, Lv = voice_chain(v, N, under_speech)
    global VOICE_REF
    VOICE_REF = v
    mus, fx = place_beds(mus, fx, sp, words, N, Lv, under_speech)
    print(f"band follower max dip {band_follow.min_gain_db:.1f} dB")
    mix = v + mus + fx
    L0 = lufs(mix)
    if keep_voice:
        # voice may not change: trim only if the bed moved the total outside +-0.3 LU, applying it to the mix
        g = 10 ** ((TARGET_LUFS - L0) / 20) if abs(L0 - TARGET_LUFS) > 0.3 else 1.0
        mix = mix * g
    else:
        g = 10 ** ((TARGET_LUFS - L0) / 20)
        v, mus, fx, mix = v * g, mus * g, fx * g, mix * g
    lim, gr = limit(mix, TP_CEIL_DB)
    if not keep_voice:
        for _ in range(3):
            L = lufs(lim)
            if abs(L - TARGET_LUFS) < 0.15:
                break
            mix *= 10 ** ((TARGET_LUFS - L) / 20)
            v, mus, fx = [s * 10 ** ((TARGET_LUFS - L) / 20) for s in (v, mus, fx)]
            lim, gr = limit(mix, TP_CEIL_DB)
    mix = lim
    out = os.path.join(film_dir, "audio")
    if "--scratch" in sys.argv:  # animatic scratch: only the voice stem and a scratch mix
        write_wav(os.path.join(out, "voice.wav"), v)
        sf.write(os.path.join(out, "scratch_mix.wav"), mix.astype(np.float32), SR, subtype="PCM_24")
    elif not keep_voice:
        write_wav(os.path.join(out, "voice.wav"), v)
    if "--scratch" not in sys.argv:
        write_wav(os.path.join(out, "music.wav"), mus)
        write_wav(os.path.join(out, "sfx.wav"), fx)
        sf.write(os.path.join(out, "mix.wav"), mix.astype(np.float32), SR, subtype="PCM_24")
    lv, lm, lf = under_speech(v), under_speech(mus), under_speech(fx)
    print(f"over speech: voice {lv:.1f} LUFS, music {lm:.1f} ({lv - lm:.1f} dB under), sfx {lf:.1f} ({lv - lf:.1f} dB under)")
    print(f"mix: {lufs(mix):.2f} LUFS integrated (pre-trim {L0:.2f}, master trim {20 * np.log10(g):+.2f} dB), "
          f"true peak {true_peak_db(mix):.2f} dBTP (limiter max GR {gr:.2f} dB, >1 dB for {limit.busy * 100:.1f}% of the time), "
          f"{len(mix) / SR:.4f}s{' [voice.wav kept unchanged]' if keep_voice else ''}")


def voice_chain(v, N, under_speech):
    # ---- voice chain: HPF, de-mud, presence, gentle compression, a touch of room ----
    v = bq(v, "hp", 85, 0.7)
    v = phase_rotate(v)
    v = bq(v, "peak", 280, 1.0, -2.0)
    v = bq(v, "peak", 3500, 0.9, 2.0)
    v = bq(v, "hs", 9000, 0.7, -1.5)  # soften sibilance a little
    v = v / np.abs(v).max() * 0.5
    v = compress(v, thr_db=-24, ratio=3.0, att=0.003, rel=0.1)
    room = convolve_st(v, reverb_ir(0.45, 0.008, 6000, seed=21))[:N]
    v = v + room * 0.07
    v *= 10 ** ((-17.0 - under_speech(v)) / 20)
    # voice peak control: keep true peaks <= 11.5 dB over its speech loudness so the master limiter idles
    v, vgr = limit(v, -17.0 + 11.5, look=0.002, rel=0.05)
    v *= 10 ** ((-17.0 - under_speech(v)) / 20)
    print(f"voice peak limiter max GR {vgr:.2f} dB, >1 dB for {limit.busy * 100:.1f}% of the time")
    return v, under_speech(v)


def place_beds(mus, fx, sp, words, N, Lv, under_speech):
    # ---- music: duck under words (broadband + speech-band dynamic EQ), release into the ring-out ----
    duck_m = 10 ** (-DUCK_MUSIC_DB * sp / 20)
    end_lift = np.clip((np.arange(N) / SR - (words[-1]["end"] - 0.1)) / 0.5, 0, 1)  # swell after last word
    mus = band_duck(mus, sp, BAND_DUCK_MUSIC_DB) * duck_m[:, None] * (1 + 0.8 * end_lift)[:, None]
    mus *= 10 ** ((Lv - MUSIC_UNDER_VOICE - under_speech(mus)) / 20)
    duck_f = 10 ** (-DUCK_SFX_DB * sp / 20)
    fx = band_duck(fx, sp, BAND_DUCK_SFX_DB) * duck_f[:, None]
    fx *= 10 ** ((Lv - SFX_UNDER_VOICE - under_speech(fx)) / 20)
    mus, fx = band_follow(VOICE_REF, mus, fx, words)
    mus, fx = broad_follow(VOICE_REF, mus, fx, words)
    return mus, fx


def broad_follow(v, mus, fx, words, min_ratio_db=MIN_BROAD_RATIO_DB, margin=0.03, passes=4):
    """Full-band safety net after the band follower: dip music+SFX on any word whose voice sits less than
    min_ratio_db above the bed (stamps and thumps landing on a word). Smoothed 40 ms plateaus."""
    vm = v.mean(axis=1)
    gain = np.ones(len(vm))
    sm = np.hanning(t2s(0.04))
    sm /= sm.sum()
    for _ in range(passes):
        g_s = np.convolve(np.pad(gain, len(sm), mode="edge"), sm, "same")[len(sm):-len(sm)]
        bg = (mus + fx).mean(axis=1) * g_s
        need = np.ones(len(vm))
        for w in words:
            a, e = t2s(w["start"]), t2s(w["end"])
            ratio = 10 * np.log10((vm[a:e] ** 2).mean() / ((bg[a:e] ** 2).mean() + 1e-15))
            if ratio < min_ratio_db:
                lo_i, hi_i = max(0, a - t2s(margin)), min(len(vm), e + t2s(margin))
                need[lo_i:hi_i] = np.minimum(need[lo_i:hi_i], 10 ** ((ratio - min_ratio_db - 0.5) / 20))
        gain = np.maximum(gain * need, 0.05)
    g_s = np.convolve(np.pad(gain, len(sm), mode="edge"), sm, "same")[len(sm):-len(sm)]
    print(f"broadband follower max dip {20 * np.log10(g_s.min()):.1f} dB")
    return mus * g_s[:, None], fx * g_s[:, None]


def band_follow(v, mus, fx, words, min_ratio_db=MIN_BAND_RATIO_DB, lo=300, hi=4000, margin=0.045, passes=5):
    """Voice-keyed dynamic EQ, word by word: for each spoken word, pull the 300 Hz-4 kHz band of music+SFX down
    just enough that the word's own band level sits min_ratio_db above it (quiet words like "the" get more,
    loud words usually nothing). Gain plateaus cover each word +-margin and are smoothed (no zipper noise)."""
    sos = signal.butter(2, [lo, hi], "bp", fs=SR, output="sos")      # measurement band
    split = signal.butter(4, [lo * 0.6, hi * 1.4], "bp", fs=SR, output="sos")  # wider, steeper split band
    vb = signal.sosfiltfilt(sos, v.mean(axis=1))
    mb = signal.sosfiltfilt(split, mus, axis=0)
    fb = signal.sosfiltfilt(split, fx, axis=0)
    rest_m, rest_f = mus - mb, fx - fb
    gain = np.ones(len(v))
    sm = np.hanning(t2s(0.05))
    sm /= sm.sum()
    for _ in range(passes):
        g_s = np.convolve(np.pad(gain, len(sm), mode="edge"), sm, "same")[len(sm):-len(sm)]
        # measure what will actually come out (the band split is not brick-wall, so re-filter the result)
        out = (rest_m + rest_f).mean(axis=1) + (mb + fb).mean(axis=1) * g_s
        bg = signal.sosfiltfilt(sos, out)
        need = np.ones(len(v))
        for w in words:
            a, e = t2s(w["start"]), t2s(w["end"])
            ratio = 10 * np.log10((vb[a:e] ** 2).mean() / ((bg[a:e] ** 2).mean() + 1e-15))
            if ratio < min_ratio_db:
                g = 10 ** ((ratio - min_ratio_db) / 20)
                lo_i, hi_i = max(0, a - t2s(margin)), min(len(v), e + t2s(margin))
                need[lo_i:hi_i] = np.minimum(need[lo_i:hi_i], g)
        gain = np.maximum(gain * need, 0.08)
    g_s = np.convolve(np.pad(gain, len(sm), mode="edge"), sm, "same")[len(sm):-len(sm)]
    band_follow.min_gain_db = 20 * np.log10(g_s.min())
    return rest_m + mb * g_s[:, None], rest_f + fb * g_s[:, None]


if __name__ == "__main__":
    main(sys.argv[1])
