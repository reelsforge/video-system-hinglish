"""Shared helpers: film cue times (from film.json timing.rule + timings.json) and small DSP building blocks."""
import json, math, os
import numpy as np
from scipy import signal

SR = 48000


def load_film(film_dir):
    film = json.load(open(os.path.join(film_dir, "film.json")))
    tim = json.load(open(os.path.join(film_dir, "timings.json")))
    if isinstance(tim.get("shots"), list):  # storyboard films (kontiki-full): shot starts from timings.json
        fps, words = film["fps"], tim["words"]
        frames = int(round(tim["duration"] * fps))
        cut_frames = [x["startFrame"] for x in tim["shots"]]
        cues = dict(fps=fps, frames=frames, dur=frames / fps, n=int(round(frames / fps * SR)), cut_frames=cut_frames,
                    cuts=[f / fps for f in cut_frames], words=words, music_cues=[("ALL", 0.0, frames / fps)])
        return film, tim, cues
    if "clauses" in tim:  # clause-based films (whale-test): shot starts and sound events live in timings.json
        fps, words = film["fps"], tim["words"]
        frames = int(round(tim["duration"] * fps))
        cut_frames = [c["shotStartFrame"] for c in tim["clauses"]]
        cues = dict(fps=fps, frames=frames, dur=frames / fps, n=int(round(frames / fps * SR)),
                    cut_frames=cut_frames, cuts=[f / fps for f in cut_frames], words=words,
                    events={e["id"]: e for e in tim["events"]}, clause_ids=[c["id"] for c in tim["clauses"]])
        ev = cues["events"]
        # music cues for checks: A = C1..C4, B = C5 (shadow), C = shock to the end
        cues["music_cues"] = [("A", 0.0, cues["cuts"][4]), ("B", cues["cuts"][4], ev["shock_hit_sting"]["time"]),
                              ("C", ev["shock_hit_sting"]["time"], cues["dur"])]
        return film, tim, cues
    fps, lead = film["fps"], film["timing"]["cutLeadSeconds"]
    words = tim["words"]
    cut_frames = [0] + [round((words[s["startWord"]]["start"] - lead) * fps) for s in film["shots"][1:]]
    frames = math.ceil(round((words[-1]["end"] + film["timing"]["tailSeconds"]) * fps, 6))
    cues = dict(
        fps=fps,
        frames=frames,
        dur=frames / fps,
        n=int(round(frames / fps * SR)),
        cut_frames=cut_frames,
        cuts=[f / fps for f in cut_frames],  # shot start times, S1..S6
        shots=film["shots"],
        words=words,
        transition_s=film["timing"]["transitionFrames"] / fps,
    )
    cues["stamp"] = words[29]["start"]  # "DAY 101" lands on the second "one"
    C = cues["cuts"]
    cues["music_cues"] = [("A", 0.0, C[4]), ("B", C[4], C[5]), ("C", C[5], cues["dur"])]
    return film, tim, cues


def t2s(t):
    return int(round(t * SR))


def fade_env(n, a, r, shape="cos"):
    """Envelope of n samples with attack a and release r (samples), raised-cosine edges (click free)."""
    e = np.ones(n)
    a, r = min(a, n), min(r, n)
    if a:
        e[:a] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, a))
    if r:
        e[n - r:] *= 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, r))
    return e


def adsr(n, a, d, s, r):
    """Attack/decay/sustain/release envelope in seconds, n samples total."""
    t = np.arange(n) / SR
    e = np.where(t < a, t / max(a, 1e-6), s + (1 - s) * np.exp(-(t - a) / max(d, 1e-6)))
    rel = t > (n / SR - r)
    e[rel] *= 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, rel.sum()))
    return e


def bq(x, kind, f, q=0.707, gain_db=0.0):
    """RBJ biquad (lowpass/highpass/bandpass/peak/lowshelf/highshelf) applied along axis 0."""
    w0 = 2 * np.pi * f / SR
    al = np.sin(w0) / (2 * q)
    A = 10 ** (gain_db / 40)
    c = np.cos(w0)
    if kind == "lp":
        b = [(1 - c) / 2, 1 - c, (1 - c) / 2]; a = [1 + al, -2 * c, 1 - al]
    elif kind == "hp":
        b = [(1 + c) / 2, -(1 + c), (1 + c) / 2]; a = [1 + al, -2 * c, 1 - al]
    elif kind == "bp":
        b = [al, 0, -al]; a = [1 + al, -2 * c, 1 - al]
    elif kind == "peak":
        b = [1 + al * A, -2 * c, 1 - al * A]; a = [1 + al / A, -2 * c, 1 - al / A]
    elif kind == "ls":
        sq = 2 * np.sqrt(A) * al
        b = [A * ((A + 1) - (A - 1) * c + sq), 2 * A * ((A - 1) - (A + 1) * c), A * ((A + 1) - (A - 1) * c - sq)]
        a = [(A + 1) + (A - 1) * c + sq, -2 * ((A - 1) + (A + 1) * c), (A + 1) + (A - 1) * c - sq]
    elif kind == "hs":
        sq = 2 * np.sqrt(A) * al
        b = [A * ((A + 1) + (A - 1) * c + sq), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - sq)]
        a = [(A + 1) - (A - 1) * c + sq, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - sq]
    else:
        raise ValueError(kind)
    return signal.lfilter(np.array(b) / a[0], np.array(a) / a[0], x, axis=0)


def tv_filter(x, kind, freqs, q=0.707, block=256):
    """Time-varying biquad: per-block coefficients with carried state (freqs: per-sample cutoff array)."""
    y = np.zeros_like(x)
    zi = np.zeros((2,) + x.shape[1:])
    for i in range(0, len(x), block):
        f = float(np.clip(freqs[min(i + block // 2, len(freqs) - 1)], 20, SR * 0.45))
        w0 = 2 * np.pi * f / SR
        al, c = np.sin(w0) / (2 * q), np.cos(w0)
        if kind == "lp":
            b = [(1 - c) / 2, 1 - c, (1 - c) / 2]
        elif kind == "hp":
            b = [(1 + c) / 2, -(1 + c), (1 + c) / 2]
        else:
            b = [al, 0, -al]
        a = [1 + al, -2 * c, 1 - al]
        b, a = np.array(b) / a[0], np.array(a) / a[0]
        seg = x[i:i + block]
        if zi.ndim == 1:
            y[i:i + block], zi = signal.lfilter(b, a, seg, zi=zi)
        else:
            y[i:i + block], zi = signal.lfilter(b, a, seg, axis=0, zi=zi)
    return y


def pan(mono, p):
    """Equal-power pan, p in [-1, 1] (scalar or per-sample array) -> (n, 2)."""
    th = (np.asarray(p) + 1) * np.pi / 4
    return np.stack([mono * np.cos(th), mono * np.sin(th)], axis=1)


def reverb_ir(seconds=1.6, predelay=0.015, lp=5000, seed=1, damp_hf=True):
    """Synthetic stereo hall IR: decorrelated exponentially decaying noise, darker as it decays."""
    rng = np.random.default_rng(seed)
    n = t2s(seconds)
    t = np.arange(n) / SR
    env = np.exp(-6.9 * t / seconds)
    ir = rng.standard_normal((n, 2)) * env[:, None]
    if damp_hf:
        half = n // 2
        ir[:half] = bq(ir[:half], "lp", lp)
        ir[half:] = bq(ir[half:], "lp", lp * 0.45)
    ir = np.concatenate([np.zeros((t2s(predelay), 2)), ir])
    ir[: t2s(0.004)] *= np.linspace(0, 1, t2s(0.004))[:, None] if t2s(predelay) == 0 else 1
    return ir / np.sqrt((ir ** 2).sum(axis=0, keepdims=True))


def convolve_st(x, ir):
    out = np.zeros((len(x) + len(ir) - 1, 2))
    for ch in range(2):
        src = x[:, ch] if x.ndim == 2 else x
        out[:, ch] = signal.fftconvolve(src, ir[:, ch])
    return out


def place(buf, clip, t):
    """Add clip (n,2) into buf at time t (seconds), clipping at the buffer end."""
    i = t2s(t)
    if i >= len(buf):
        return
    j = min(len(buf), i + len(clip))
    if i < 0:
        clip, i = clip[-i:], 0
    buf[i:j] += clip[: j - i]


def midi(n):
    return 440.0 * 2 ** ((n - 69) / 12)


NOTE = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7,
        "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}


def hz(name):
    """'D3' -> Hz."""
    p, o = (name[:2], name[2:]) if name[1:2] in "#b" else (name[:1], name[1:])
    return midi(12 * (int(o) + 1) + NOTE[p])


def write_wav(path, x):
    import soundfile as sf
    sf.write(path, x.astype(np.float32), SR, subtype="FLOAT")
