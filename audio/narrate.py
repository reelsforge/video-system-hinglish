"""Narrate a film's script lines with Edge TTS (Indian voices) or Kokoro (local ONNX) and assemble voice.wav.

Edge TTS (default for Hinglish, 100% free):
  uv run --with edge-tts --with numpy --with soundfile --with soxr narrate.py FILM_DIR [--voice en-IN-PrabhatNeural]

Kokoro (legacy English local ONNX):
  uv run --with kokoro-onnx --with onnx --with soundfile --with soxr narrate.py FILM_DIR [--voice am_michael]

Writes FILM_DIR/audio/work/line{N}.wav (trimmed, 48 kHz) and FILM_DIR/audio/work/narration_layout.json
(line start offsets and the TTS's own per-word timings, clip-relative), plus the assembled mono voice (no tail padding; mix.py pads to film duration).
"""
import argparse, asyncio, difflib, json, os, subprocess, time
import numpy as np, soundfile as sf, soxr

HERE = os.path.dirname(os.path.abspath(__file__))
SR = 48000
DEFAULT_VOICE = "en-IN-PrabhatNeural"

# Delivery plan per line when no plans/<slug>.json exists.
PLAN = {
    "am_michael": dict(speeds=[0.96, 1.05, 0.96, 0.96, 0.88], gaps=[0.10, 0.30, 0.30, 0.32, 0.55]),
    "bm_george": dict(speeds=[1.14, 1.2, 1.14, 1.12, 1.02], gaps=[0.10, 0.28, 0.28, 0.30, 0.52]),
    "bm_fable": dict(speeds=[1.2, 1.25, 1.2, 1.2, 1.08], gaps=[0.10, 0.28, 0.28, 0.30, 0.52]),
}


def is_edge_voice(voice_name: str) -> bool:
    return "Neural" in voice_name or voice_name.startswith("edge:")


def _edge_voice_id(voice_name: str) -> str:
    return voice_name.split(":", 1)[1] if voice_name.startswith("edge:") else voice_name


def _edge_rate(speed: float) -> str:
    pct = int(round((float(speed) - 1.0) * 100))
    return f"{pct:+d}%"


def _decode_mp3(mp3_bytes: bytes) -> np.ndarray:
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "mp3", "-i", "pipe:0", "-ar", str(SR), "-ac", "1", "-f", "f32le", "pipe:1"],
        input=mp3_bytes, capture_output=True, check=True,
    )
    return np.frombuffer(p.stdout, dtype=np.float32).copy()


def _edge_synth_raw(text: str, voice_name: str, speed: float = 1.0, pitch: str = "+0Hz"):
    import edge_tts

    voice = _edge_voice_id(voice_name)
    rate = _edge_rate(speed)

    async def _run():
        comm = edge_tts.Communicate(
            text, voice, rate=rate, pitch=pitch, boundary="WordBoundary",
            connect_timeout=10, receive_timeout=30,
        )
        audio = bytearray()
        wbs = []
        async for msg in comm.stream():
            if msg["type"] == "audio":
                audio.extend(msg["data"])
            elif msg["type"] == "WordBoundary":
                a0 = msg["offset"] / 1e7
                b0 = (msg["offset"] + msg["duration"]) / 1e7
                wbs.append((msg["text"], a0, max(a0 + 0.04, b0)))
        return bytes(audio), wbs

    last_err = None
    for attempt in range(3):
        try:
            mp3_bytes, wbs = asyncio.run(_run())
            if not mp3_bytes:
                raise RuntimeError(f"edge-tts returned empty audio for {text!r}")
            wav = _decode_mp3(mp3_bytes)
            return wav, SR, wbs
        except Exception as e:
            last_err = e
            if attempt < 2:
                time.sleep(1.0 + attempt)
    raise RuntimeError(f"edge-tts failed after 3 attempts for {text!r}: {last_err}") from last_err


def _edge_align_spans(wbs, spoken_words):
    """Align Edge TTS WordBoundary items onto spoken_words.split()."""
    if len(wbs) == len(spoken_words):
        return [(w, a0, b0) for w, (_, a0, b0) in zip(spoken_words, wbs)]
    # Expand multi-word boundaries (e.g. "4 dollar" or "Rs. 80 ") proportionally by character count.
    expanded = []
    for txt, a0, b0 in wbs:
        toks = txt.split()
        if len(toks) <= 1:
            expanded.append((txt.strip(), a0, b0))
        else:
            weights = [max(1, len(norm_w(tk)) or len(tk)) for tk in toks]
            tot = sum(weights)
            cur = a0
            dur = max(0.04 * len(toks), b0 - a0)
            for tk, wg in zip(toks, weights):
                nxt = cur + dur * wg / tot
                expanded.append((tk, cur, nxt))
                cur = nxt
    if len(expanded) == len(spoken_words):
        return [(w, a0, b0) for w, (_, a0, b0) in zip(spoken_words, expanded)]
    # Sequence-align normalized characters when tokenization still differs (e.g. contractions/hyphens).
    S, St = "", []
    for txt, a0, b0 in expanded:
        q = norm_w(txt) or txt.strip()
        for j, c in enumerate(q):
            S += c
            St.append(a0 + (b0 - a0) * j / max(1, len(q)))
    last_end = expanded[-1][2] if expanded else 0.04 * len(spoken_words)
    St.append(last_end)
    W, wstart = "", []
    for w in spoken_words:
        wstart.append(len(W))
        W += norm_w(w) or w
    sm = difflib.SequenceMatcher(None, W, S, autojunk=False)
    wmap = {}
    for blk in sm.get_matching_blocks():
        for d in range(blk.size):
            wmap[blk.a + d] = blk.b + d

    def to_s(idx):
        for d in range(0, len(W)):
            if idx + d in wmap:
                return wmap[idx + d]
        return len(S)

    starts = [St[to_s(i)] for i in wstart]
    for n in range(1, len(starts)):
        starts[n] = max(starts[n], starts[n - 1] + 0.045)
    out = []
    for n, w in enumerate(spoken_words):
        e = starts[n + 1] if n + 1 < len(spoken_words) else max(last_end, starts[n] + 0.045)
        out.append((w, starts[n], e))
    return out


def _load_kokoro():
    from kokoro_onnx import Kokoro
    k = Kokoro(timed_model(), os.path.join(HERE, "models/voices-v1.0.bin"))
    assert k.has_timings
    return k


def trim(x, sr, thr_db=-42, pad_in=0.012, pad_out=0.04):
    """Trim leading/trailing silence using a short-window RMS gate, keep small pads."""
    win = int(0.005 * sr)
    n = len(x) // win
    if n <= 0:
        return x.copy(), 0.0
    rms = np.sqrt(np.mean(x[: n * win].reshape(n, win) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms / (np.abs(x).max() + 1e-9))
    on = np.where(db > thr_db)[0]
    if len(on) == 0:
        return x.copy(), 0.0
    a = max(0, on[0] * win - int(pad_in * sr))
    b = min(len(x), (on[-1] + 1) * win + int(pad_out * sr))
    y = x[a:b].copy()
    f_in, f_out = min(len(y), int(0.004 * sr)), min(len(y), int(0.03 * sr))
    if f_in > 0:
        y[:f_in] *= np.linspace(0, 1, f_in)
    if f_out > 0:
        y[-f_out:] *= np.linspace(1, 0, f_out) ** 2
    return y, a / sr


def timed_model():
    """Kokoro v1.0 graph with the per-token duration tensor exposed as an output named "duration".

    kokoro-onnx then reports exactly when each phoneme is spoken (the TTS's own alignment), which we
    turn into word timings. Built once from the stock model and cached next to it."""
    src = os.path.join(HERE, "models/kokoro-v1.0.onnx")
    dst = os.path.join(HERE, "models/kokoro-v1.0-timed.onnx")
    if not os.path.exists(dst):
        import onnx
        from onnx import helper, TensorProto
        m = onnx.load(src)
        m.graph.node.append(helper.make_node("Identity", ["/encoder/Gather_output_0"], ["duration"]))
        m.graph.output.append(helper.make_tensor_value_info("duration", TensorProto.INT64, ["tokens"]))
        onnx.save(m, dst)
    return dst


PUNCT = set(".,!?;:\u2014\u2026\"'()")


def word_spans(phon_timings):
    """Group phoneme Timings into words (split on spaces); punctuation excluded from word extents."""
    words, cur = [], []
    for t in phon_timings + [None]:
        if t is None or t.phoneme == " ":
            core = [x for x in cur if x.phoneme not in PUNCT]
            if core:
                words.append(("".join(x.phoneme for x in core), core[0].start, core[-1].end))
            cur = []
        else:
            cur.append(t)
    return words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("film_dir")
    ap.add_argument("--voice", default=DEFAULT_VOICE)
    ap.add_argument("--out", default=None)
    ap.add_argument("--plan", default=None, help="JSON delivery plan (segments); default: audio/plans/<slug>.json if present")
    a = ap.parse_args()
    slug = os.path.basename(os.path.normpath(a.film_dir))
    plan_path = a.plan or os.path.join(HERE, "plans", f"{slug}.json")
    if os.path.exists(plan_path):
        with open(plan_path, encoding="utf-8") as f:
            return narrate_plan(a, json.load(f))
    with open(os.path.join(a.film_dir, "film.json"), encoding="utf-8") as f:
        film = json.load(f)
    work = os.path.join(a.film_dir, "audio", "work")
    os.makedirs(work, exist_ok=True)
    lines = film.get("lines") or film["script"]
    edge = is_edge_voice(a.voice)
    k = None if edge else _load_kokoro()
    lang = "en-us" if a.voice.startswith("a") else "en-gb"
    if edge:
        speeds = [1.15] * len(lines)
        gaps = [0.10 if n == 0 else (0.35 if n == len(lines) - 1 else 0.18) for n in range(len(lines))]
    else:
        plan = PLAN[a.voice]
        speeds, gaps = plan["speeds"], plan["gaps"]
    t, parts, layout = 0.0, [], []
    for n, (text, speed, gap) in enumerate(zip(lines, speeds, gaps)):
        if edge:
            s, sr, wbs = _edge_synth_raw(text, a.voice, speed=speed)
            raw_spans = _edge_align_spans(wbs, text.split())
        else:
            s, sr, ph = k.create_timed(text, voice=a.voice, speed=speed, lang=lang)
            s = soxr.resample(s.astype(np.float64), sr, SR).astype(np.float32)
            raw_spans = word_spans(ph)
        y, head = trim(s, SR)
        if not edge and n == 1:  # clipped: tighter tail on "No engine."
            y, head = trim(s, SR, thr_db=-36, pad_out=0.02)
        clip_dur = len(y) / SR
        ws = [(p, max(0.0, a0 - head), min(clip_dur, b0 - head)) for p, a0, b0 in raw_spans]
        assert len(ws) == len(text.split()), (text, ws)
        sf.write(os.path.join(work, f"line{n}.wav"), y, SR, subtype="FLOAT")
        parts.append(np.zeros(int(round(gap * SR)), np.float32))
        t += gap
        layout.append(dict(line=n, text=text, offset=round(t, 4), dur=round(clip_dur, 4), speed=speed,
                           tts_words=[dict(w=w, phon=p, start=round(a0, 4), end=round(b0, 4)) for w, (p, a0, b0) in zip(text.split(), ws)]))
        parts.append(y)
        t += len(y) / SR
    voice = np.concatenate(parts)
    voice = voice / (np.abs(voice).max() + 1e-9) * 0.7
    out = a.out or os.path.join(work, "voice_raw.wav")
    sf.write(out, voice, SR, subtype="FLOAT")
    with open(os.path.join(work, "narration_layout.json"), "w", encoding="utf-8") as f:
        json.dump(dict(voice=a.voice, sr=SR, lines=layout, speech_end=round(t, 4)), f, indent=2, ensure_ascii=False)
    for L in layout:
        print(L["line"], L["offset"], L["dur"], [(w["w"], w["start"], w["end"]) for w in L["tts_words"]])
    tail = film.get("tailSeconds", film.get("timing", {}).get("tailSeconds", 0))
    print(f"voice={a.voice} speech_end={t:.2f}s  film≈{t + tail:.2f}s")


def narrate_plan(a, plan):
    """Segment-based delivery: per segment speed, gap before, optional pitch drop (resample: lower AND slower),
    an optional short hold inserted before a word, and an emphasis gain ramp from a word on."""
    with open(os.path.join(a.film_dir, "film.json"), encoding="utf-8") as f:
        film = json.load(f)
    work = os.path.join(a.film_dir, "audio", "work")
    os.makedirs(work, exist_ok=True)
    voice_name = plan.get("voice", a.voice)
    edge = is_edge_voice(voice_name)
    k = None if edge else _load_kokoro()
    lang = "en-us" if voice_name.startswith("a") else "en-gb"
    t, parts, layout = 0.0, [], []
    for n, seg in enumerate(plan["segments"]):
        text = seg["text"]
        spoken = seg.get("say", text)  # what the TTS reads (e.g. "1947" -> "nineteen forty-seven")
        pitch = seg.get("pitch", plan.get("pitch", "+0Hz"))
        kw = {k_: seg.get(k_, plan.get(k_)) for k_ in ("sentence_pause", "clause_pause") if k_ in plan or k_ in seg}
        kw["trim"] = seg.get("kokoro_trim", True)  # Kokoro's own trim can clip a quiet final word ("into it.")
        words = text.split()
        if seg.get("parts"):  # read each phrase on its own (clean word edges), joined by fixed silences
            chunks, spans, off = [], [], 0.0
            for part in seg["parts"]:
                psay = part["say"]
                pspd = part.get("speed", seg["speed"])
                if edge:
                    sp, sr, wbs_p = _edge_synth_raw(psay, voice_name, speed=pspd, pitch=part.get("pitch", pitch))
                    wsp = _edge_align_spans(wbs_p, psay.split())
                else:
                    sp, sr, php = k.create_timed(psay, voice=voice_name, speed=pspd, lang=lang, **kw)
                    wsp = word_spans(php)
                yp, hp = trim(sp, sr)
                lead = max(0.0, wsp[0][1] - hp - 0.012) if wsp else 0.0  # pin first word to trimmed onset
                spans += [(p_, off + max(0.0, a0 - hp - lead), off + min(len(yp) / sr, max(b0 - hp - lead, a0 - hp - lead + 0.05)))
                          for p_, a0, b0 in wsp]
                chunks.append(yp.astype(np.float32))
                off += len(yp) / sr
                if part.get("gap_after"):
                    chunks.append(np.zeros(int(part["gap_after"] * sr), np.float32))
                    off += part["gap_after"]
            s = np.concatenate(chunks)
        else:
            if edge:
                s, sr, wbs = _edge_synth_raw(spoken, voice_name, speed=seg["speed"], pitch=pitch)
                spans = _edge_align_spans(wbs, spoken.split())
            else:
                s, sr, ph = k.create_timed(spoken, voice=voice_name, speed=seg["speed"], lang=lang, **kw)
                spans = word_spans(ph)
        groups = seg.get("say_groups", {})
        if not edge and groups and len(spans) != len(spoken.split()):  # fused words in the spoken text: re-split first
            spans = resplit(k, spans, spoken.split(), lang)
        if groups:  # merge spoken-word spans back onto script words
            need = sum(groups.get(w, 1) for w in words)
            assert need == len(spans), f"say_groups mismatch in {text!r}: expected {need} spoken tokens for {words}, got {len(spans)} ({[p_[0] for p_ in spans]})"
            merged, q = [], 0
            for w in words:
                g = groups.get(w, 1)
                part = spans[q:q + g]
                merged.append(("".join(p_[0] for p_ in part), part[0][1], part[-1][2]))
                q += g
            spans = merged
        if not edge and len(spans) != len(words):  # phonemizer fused words (e.g. "do not" -> one token): re-split by alignment
            spans = resplit(k, spans, words, lang)
            print(f"  re-split fused words in: {text}")
        assert len(spans) == len(words), (text, spans)
        rate = 1.0
        if seg.get("semitones"):
            rate = 2 ** (seg["semitones"] / 12)  # <1: played slower and lower
        # resample to 48 kHz; pitch drop = treat the audio as if it were recorded at sr*rate
        if sr != SR or rate != 1.0:
            s = soxr.resample(s.astype(np.float64), sr * rate, SR).astype(np.float32)
        spans = [(p, a0 / rate, b0 / rate) for p, a0, b0 in spans]
        if seg.get("tight_tail"):
            y, head = trim(s, SR, thr_db=-36, pad_out=0.02)
        else:
            y, head = trim(s, SR)
        ws = [[p, max(0.0, a0 - head), min(len(y) / SR, max(a0 - head + 0.04, b0 - head))] for p, a0, b0 in spans]
        holds = list(seg.get("holds", []))  # [{"before": word index in segment, "gap": seconds}]
        if seg.get("split_before"):
            holds.append({"before": [norm_w(w) for w in words].index(seg["split_before"]), "gap": seg.get("split_gap", 0.08)})
        for hold in sorted(holds, key=lambda h: -h["before"]):  # last first, so earlier boundaries stay valid
            j = hold["before"]
            # Look for the quietest 20 ms (stop closure / word gap) around the TTS-reported boundary
            guess = 0.5 * (ws[j - 1][2] + ws[j][1])
            lo, hi = hold.get("search", [-0.1, 0.1])  # optional window override, seconds relative to the TTS boundary
            xs = np.arange(max(0.0, guess + lo), min(len(y) / SR - 0.02, guess + hi), 0.005)
            if len(xs) > 0:
                env = np.array([np.sqrt(np.mean(y[int(x * SR): int((x + 0.02) * SR)] ** 2) + 1e-12) for x in xs])
                cut = xs[int(np.argmin(env))] + 0.01
            else:
                cut = max(0.012, min(len(y) / SR - 0.012, guess))
            print(f"  split before '{words[j]}': TTS boundary {guess:.3f}s, cut at {cut:.3f}s")
            ci = int(cut * SR)
            f = min(int(0.012 * SR), ci, len(y) - ci)
            a_part, b_part = y[:ci].copy(), y[ci:].copy()
            if f > 0:
                a_part[-f:] *= np.linspace(1, 0, f)
                b_part[:f] *= np.linspace(0, 1, f)
            gap = hold["gap"]
            y = np.concatenate([a_part, np.zeros(int(gap * SR), np.float32), b_part])
            for w in ws[j:]:
                w[1] += gap
                w[2] += gap
            ws[j - 1][2] = min(ws[j - 1][2], cut)
        if seg.get("emphasis_from"):
            j = [norm_w(w) for w in words].index(seg["emphasis_from"])
            t0 = max(0.0, ws[j][1] - 0.1)
            g = np.ones(len(y))
            i0 = int(t0 * SR)
            ramp = int(0.04 * SR)
            gl = 10 ** (seg.get("emphasis_db", 3.0) / 20)
            g[i0:] = gl
            g[i0:i0 + ramp] = np.linspace(1, gl, len(g[i0:i0 + ramp]))
            y = y * g
        if seg.get("word_gains"):  # per-word level shaping, e.g. a lift on one word, a gentle landing after it
            g = np.ones(len(y))
            nw = [norm_w(w) for w in words]
            for wname, db in seg["word_gains"].items():
                j = nw.index(wname)
                a0 = max(0.0, ws[j][1] - 0.06)
                b0 = ws[j + 1][1] - 0.06 if j + 1 < len(ws) else len(y) / SR
                i0, i1 = int(a0 * SR), int(b0 * SR)
                g[i0:i1] = 10 ** (db / 20)
            k_ = np.hanning(int(0.06 * SR))
            g = np.convolve(np.pad(g, len(k_), mode="edge"), k_ / k_.sum(), "same")[len(k_):-len(k_)]
            y = y * g
        clip_dur = len(y) / SR
        sf.write(os.path.join(work, f"line{n}.wav"), y.astype(np.float32), SR, subtype="FLOAT")
        parts.append(np.zeros(int(round(seg["gap"] * SR)), np.float32))
        t += seg["gap"]
        layout.append(dict(line=n, text=text, offset=round(t, 4), dur=round(clip_dur, 4), speed=seg["speed"], rate=rate,
                           split_before=seg.get("split_before"),
                           tts_words=[dict(w=w, phon=p, start=round(a0, 4), end=round(b0, 4)) for w, (p, a0, b0) in zip(words, ws)]))
        parts.append(y.astype(np.float32))
        t += clip_dur
    voice = np.concatenate(parts)
    voice = voice / (np.abs(voice).max() + 1e-9) * 0.7
    sf.write(a.out or os.path.join(work, "voice_raw.wav"), voice, SR, subtype="FLOAT")
    with open(os.path.join(work, "narration_layout.json"), "w", encoding="utf-8") as f:
        json.dump(dict(voice=voice_name, sr=SR, lines=layout, speech_end=round(t, 4)), f, indent=2, ensure_ascii=False)
    nw = sum(len(L["text"].split()) for L in layout)
    for L in layout:
        print(L["line"], L["offset"], L["dur"], f'{len(L["text"].split()) / L["dur"]:.2f} w/s', L["text"])
    tail = film.get("tailSeconds", plan.get("tailSeconds", film.get("timing", {}).get("tailSeconds", 0)))
    print(f"voice={voice_name} speech_end={t:.2f}s  film≈{t + tail:.2f}s  overall {nw / t:.2f} w/s")


def resplit(k, spans, words, lang):
    """Map script words onto TTS word spans when counts differ: phonemize each script word on its own, align the
    phoneme characters (stress marks stripped) to the spans' characters, interpolate times inside each span."""
    strip = lambda x: "".join(c for c in x if c not in "ˈˌ ")
    S, St = "", []
    for p, a0, b0 in spans:
        q = strip(p)
        for j, c in enumerate(q):
            S += c
            St.append(a0 + (b0 - a0) * j / max(1, len(q)))
    St.append(spans[-1][2])
    W, wstart = "", []
    for w in words:
        wstart.append(len(W))
        W += strip(k.tokenizer.phonemize(norm_w(w) or w, lang))
    sm = difflib.SequenceMatcher(None, W, S, autojunk=False)
    wmap = {}
    for blk in sm.get_matching_blocks():
        for d in range(blk.size):
            wmap[blk.a + d] = blk.b + d
    def to_s(i):
        for d in range(0, len(W)):
            if i + d in wmap:
                return wmap[i + d]
        return len(S)
    starts = [St[to_s(i)] for i in wstart]
    out = []
    for n, w in enumerate(words):
        e = starts[n + 1] if n + 1 < len(words) else spans[-1][2]
        out.append((w, starts[n], max(starts[n] + 0.04, e)))
    return out


def norm_w(w):
    return "".join(ch for ch in w.lower() if ch.isalnum())


if __name__ == "__main__":
    main()
