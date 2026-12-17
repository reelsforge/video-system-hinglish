"""Word timings for the narration -> FILM_DIR/timings.json.

uv run --with mlx-whisper --with soundfile --with soxr align.py FILM_DIR [--no-check]
(mlx-whisper is macOS / Apple Silicon only: elsewhere, or when it cannot be imported, the cross-check is skipped
automatically and the output says so; the timings themselves never depend on it)

Primary source: the TTS's own phoneme durations (narrate.py exposes Kokoro's duration tensor), grouped into
words. Kokoro's reported times run a near-constant ~80 ms late against the audio, so each line is calibrated by
shifting it so its first word starts at the measured speech onset of the line clip; the last word ends at the
measured speech offset. Independent cross-check: mlx-whisper large-v3-turbo word timestamps on each line clip
(script as prompt so numbers are spelled out; "101"/"4,000" digits are expanded if they appear anyway); the
deviation per word is printed.
"""
import argparse, json, math, os, platform, re, sys
import numpy as np, soundfile as sf

MLX_REPO = "mlx-community/whisper-large-v3-turbo"  # already in the local HF cache
FPS = 24
NUM = {"101": "one hundred and one", "4000": "four thousand", "6": "six"}


def norm(w):
    return re.sub(r"[^a-z0-9]", "", w.lower())


def speech_edges(x, sr, thr_db=-40, hop=0.005):
    h = int(hop * sr)
    n = len(x) // h
    r = np.sqrt(np.mean(x[: n * h].reshape(n, h) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(r / r.max())
    on = np.where(db > thr_db)[0]
    return on[0] * hop, (on[-1] + 1) * hop


def centroid(x, sr, t, win=0.01):
    seg = x[int(t * sr): int((t + win) * sr)]
    if len(seg) < 16:
        return 0.0, -120.0
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    f = np.fft.rfftfreq(len(seg), 1 / sr)
    return float((S * f).sum() / (S.sum() + 1e-12)), float(20 * np.log10(np.sqrt((seg ** 2).mean()) + 1e-12))


def fix_boundaries(x, sr, starts, ends, words=None):
    """Kokoro gives the inter-word space token its own time; acoustically that time belongs to a neighbour.
    If the next word starts with a sibilant/fricative (high spectral centroid in the gap), the word starts
    where the hiss starts (scanning back up to 80 ms); otherwise the gap is split at its midpoint."""
    peak = 20 * np.log10(np.abs(x).max() + 1e-12)
    for k in range(1, len(starts)):
        g0, g1 = ends[k - 1], starts[k]
        # a real pause (comma breath, inserted hold) between the words: snap both edges to the silence
        # after a sentence end Kokoro can place a short next word ("A") well after the real pause: look further back
        back = 0.4 if words and words[k - 1].rstrip('"\u201d)').endswith(('.', '?', '!')) else 0.12
        lo_t = max(starts[k - 1] + 0.05, min(g0, g1) - back)
        hi_t = min(max(g0, g1) + 0.12, ends[k] - 0.05)
        ts = np.arange(lo_t, hi_t, 0.005)
        q = np.array([centroid(x, sr, t, 0.005)[1] < peak - 48 for t in ts], bool)
        best, run, b0 = (0, 0), 0, 0
        for idx, v in enumerate(q):  # longest contiguous quiet run
            run = run + 1 if v else 0
            if run == 1:
                b0 = idx
            if run > best[1] - best[0]:
                best = (b0, idx + 1)
        if best[1] - best[0] >= 8 and ts[best[1] - 1] + 0.005 <= ends[k] - 0.06 and ts[best[0]] >= starts[k - 1] + 0.05:
            ends[k - 1], starts[k] = ts[best[0]], ts[best[1] - 1] + 0.005
            continue
        cents = [centroid(x, sr, t) for t in np.arange(g0, max(g1, g0 + 0.01), 0.01)]
        hiss = np.mean([c for c, _ in cents]) > 3500 and max(l for _, l in cents) > peak - 50
        if hiss:
            t = g0
            while t - 0.01 > starts[k - 1] + 0.05 and t > g0 - 0.08 and centroid(x, sr, t - 0.01)[0] > 3500:
                t -= 0.01
            starts[k] = t
        else:
            starts[k] = 0.5 * (g0 + g1)
        ends[k - 1] = starts[k]


def whisper_unavailable():
    """None if the mlx-whisper cross-check can run here, else the reason it cannot."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return f"mlx-whisper needs macOS on Apple Silicon (this is {sys.platform} {platform.machine()})"
    try:
        import mlx_whisper  # noqa: F401
    except Exception as e:  # noqa: BLE001
        return f"mlx-whisper cannot be imported ({type(e).__name__}: {e})"
    return None


def whisper_words(clip, sr, prompt):
    import mlx_whisper, soxr
    pad = 0.3
    y = soxr.resample(clip.astype(np.float64), sr, 16000).astype(np.float32)
    y = np.concatenate([np.zeros(int(pad * 16000), np.float32), y, np.zeros(int(pad * 16000), np.float32)])
    r = mlx_whisper.transcribe(y, path_or_hf_repo=MLX_REPO, word_timestamps=True, initial_prompt=prompt,
                               language="en", condition_on_previous_text=False)
    out = []
    for s in r["segments"]:
        for w in s["words"]:
            k = norm(w["word"])
            if k in NUM:  # recogniser wrote digits: expand, split span evenly
                parts = NUM[k].split()
                d = (w["end"] - w["start"]) / len(parts)
                out += [(p, w["start"] - pad + i * d, w["start"] - pad + (i + 1) * d) for i, p in enumerate(parts)]
            else:
                out.append((k, w["start"] - pad, w["end"] - pad))
    return out


SHOT_LEAD_FRAMES = 2  # whale-test rule: a shot starts 2 frames before its first word (C1 at frame 0)


def match_shots(film, words, fps=None):
    """First word of each shot: match the shot's words text against its line, in order. A shot whose text is not
    in the line (S26: "(tail of the line)") starts 0.9 s before the end of its line's last word."""
    fps = fps or film["fps"]
    by_line = {}
    for w in words:
        by_line.setdefault(w["line"], []).append(w)
    cursor = {}
    out = []
    for sh in film["shots"]:
        lw = by_line[sh["line"]]
        toks = sh["words"].split()
        pos = cursor.get(sh["line"], 0)
        hit = None
        for j in range(pos, len(lw) - len(toks) + 1):
            if [x["w"] for x in lw[j:j + len(toks)]] == toks:
                hit = j
                break
        if hit is None:
            if "pause" in sh["words"].lower():  # silent beat shot: starts as the line's last word ends
                t = round(lw[-1]["end"], 3)
                note = "silent beat: starts at the end of the line's last word"
            else:
                t = round(lw[-1]["end"] - 0.9, 3)
                note = "no words of its own: starts 0.9 s before the end of the line's last word"
            out.append(dict(id=sh["id"], line=sh["line"], firstWord=None, start=t, startFrame=round(t * fps), note=note))
            continue
        cursor[sh["line"]] = hit + len(toks)
        w0 = lw[hit]
        t = 0.0 if not out else w0["start"]
        out.append(dict(id=sh["id"], line=sh["line"], firstWord=w0["i"], start=round(t, 3), startFrame=round(t * fps)))
    return out


def make_events(film_dir, words, clauses, fps, frames, plan_path=None):
    """Sound events from the film's plan (audio/plans/<slug>.json "events"): each anchored to a word start or a
    clause's shot start frame, plus an offset in seconds. time = the effect's peak; frame = round(time * fps)."""
    slug = os.path.basename(os.path.normpath(film_dir))
    pf = plan_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "plans", f"{slug}.json")
    plan = json.load(open(pf, encoding="utf-8")) if os.path.exists(pf) else {}
    cl = {c["id"]: c for c in clauses}
    ev = []
    for e in plan.get("events", []):
        if "w" in e and "line" in e:  # anchored to the nth occurrence of a word in a line
            hits = [w for w in words if w["line"] == e["line"] and w["w"] == e["w"]]
            w = hits[e.get("nth", 0)]
            t = w[e.get("edge", "start")] + e.get("offset", 0.0)
            f = round(t * fps)
            f = max(0, min(frames - 1, f))
            d = dict(id=e["id"], kind=e["kind"], shot=e["shot"], time=round(t, 3), frame=f)
            if e.get("duration"):
                d["duration"] = e["duration"]
            if e.get("note"):
                d["note"] = e["note"]
            ev.append(d)
            continue
        if "word" in e:
            t = words[e["word"]]["start"] + e.get("offset", 0.0)
            f = round(t * fps)
        else:
            f = cl[e["shot"]]["shotStartFrame"] + e.get("offsetFrames", 0)
            t = f / fps
        f = max(0, min(frames - 1, f))
        ev.append(dict(id=e["id"], kind=e["kind"], clause=e["clause"], time=round(f / fps, 4), frame=f, note=e.get("note", "")))
    return sorted(ev, key=lambda x: x["time"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("film_dir")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--plan", default=None, help="JSON delivery plan; default: audio/plans/<slug>.json")
    a = ap.parse_args()
    if not a.no_check:
        why = whisper_unavailable()
        if why:
            print(f"whisper cross-check SKIPPED: {why}. Word timings come from the TTS alignment as always.")
            a.no_check = True
    film = json.load(open(os.path.join(a.film_dir, "film.json"), encoding="utf-8"))
    work = os.path.join(a.film_dir, "audio", "work")
    layout = json.load(open(os.path.join(work, "narration_layout.json"), encoding="utf-8"))
    script_mode = "script" in film and "lines" not in film
    multi = script_mode and isinstance(film["script"], list)
    if multi:  # script is a list of lines (kontiki-full): words from the lines, shots matched by their text
        ref = dict(words=[])
        for li, line in enumerate(film["script"]):
            for w in line.split():
                ref["words"].append(dict(i=len(ref["words"]), w=w, line=li))
        prompt = " ".join(film["script"])
        slug = os.path.basename(os.path.normpath(a.film_dir))
        plan_file = a.plan or os.path.join(os.path.dirname(os.path.abspath(__file__)), "plans", f"{slug}.json")
        plan = json.load(open(plan_file, encoding="utf-8")) if os.path.exists(plan_file) else {}
        fps, tail = film["fps"], film.get("tailSeconds", plan.get("tailSeconds", 3.0))
    elif script_mode:  # one script line; words come from the script itself, clause ids from film["clauses"]
        sw = film["script"].split()
        clause_of = []
        for c in film["clauses"]:
            clause_of += [c["id"]] * len(c["words"].split())
        assert len(clause_of) == len(sw), (len(clause_of), len(sw))
        ref = dict(words=[dict(i=i, w=w, line=0, clause=c) for i, (w, c) in enumerate(zip(sw, clause_of))])
        prompt = film["script"]
        fps, tail = film["fps"], film["tailSeconds"]
    else:  # word list/order/line numbers are fixed by the existing timings.json
        ref = json.load(open(os.path.join(a.film_dir, "timings.json"), encoding="utf-8"))
        prompt = " ".join(film["lines"])
        fps, tail = film.get("fps", FPS), film["timing"]["tailSeconds"]
    words, devs = [], []
    for L in layout["lines"]:
        clip, sr = sf.read(os.path.join(work, f"line{L['line']}.wav"), dtype="float32")
        on, off = speech_edges(clip, sr)
        tw = L["tts_words"]
        shift = on - tw[0]["start"]
        starts = [w["start"] + shift for w in tw]
        ends = [w["end"] + shift for w in tw]
        ends[-1] = min(len(clip) / sr, max(off, ends[-1], starts[-1] + 0.12))  # quiet last words fall under the gate
        fix_boundaries(clip, sr, starts, ends, [w["w"] for w in tw])
        for k in range(len(starts)):  # floor: no word shorter than 45 ms (borrow from the longer neighbour)
            if ends[k] - starts[k] < 0.045:
                need = 0.045 - (ends[k] - starts[k])
                if k + 1 < len(starts) and (ends[k + 1] - starts[k + 1]) > 0.1 and ends[k] >= starts[k + 1] - 1e-6:
                    ends[k] += need
                    starts[k + 1] = max(starts[k + 1], ends[k])
                elif k > 0 and (ends[k - 1] - starts[k - 1]) > 0.1:
                    starts[k] -= need
                    ends[k - 1] = min(ends[k - 1], starts[k])
        print(f"line {L['line']}: onset {on:.3f} offset {off:.3f} calibration shift {shift * 1000:+.0f} ms")
        if not a.no_check:
            rec = whisper_words(clip, sr, prompt)
            got = [r[0] for r in rec]
            if got != [norm(w["w"]) for w in tw]:
                print("   whisper words differ:", got)
            if len(rec) == len(tw):
                for k, r in enumerate(rec[1:], 1):  # first start is pinned to onset anyway
                    devs.append(r[1] - starts[k])
                print("   start deviation vs whisper (ms):", [round((r[1] - s) * 1000) for r, s in zip(rec, starts)])
        for w, s, e in zip(tw, starts, ends):
            words.append((w["w"], 0 if (script_mode and not multi) else L["line"], L["offset"] + s, L["offset"] + e))
    assert len(words) == len(ref["words"]), (len(words), len(ref["words"]))
    out = []
    for o, (w, line, s, e) in zip(ref["words"], words):
        assert o["w"] == w and o["line"] == line, (o, w)
        d = dict(i=o["i"], w=w, start=round(float(s), 3), end=round(float(e), 3), line=line)
        if script_mode and not multi:
            d["clause"] = o["clause"]
        out.append(d)
    for k, w in enumerate(out):
        assert w["end"] - w["start"] >= 0.04, w
        if k:
            assert w["start"] > out[k - 1]["start"] and w["start"] >= out[k - 1]["end"], w
    frames = math.ceil(round((out[-1]["end"] + tail) * fps, 6))
    FPS_ = fps
    extra = ""
    if multi:
        shots = match_shots(film, out)
        for sh in shots:  # sub-beats inside a shot (quick inserts): start of each listed sentence
            beats = plan.get("shot_beats", {}).get(sh["id"])
            if beats and sh["firstWord"] is not None:
                k0, sh["beats"] = sh["firstWord"], []
                for b_ in beats:
                    toks = b_.split()
                    j = next(j for j in range(k0, len(out)) if [x["w"] for x in out[j:j + len(toks)]] == toks)
                    sh["beats"].append(dict(words=b_, firstWord=j, start=out[j]["start"], startFrame=round(out[j]["start"] * fps)))
                    k0 = j + len(toks)
        extra = ',\n  "shots": [\n' + ",\n".join("    " + json.dumps(x) for x in shots) + "\n  ]"
        if plan.get("events"):
            events = make_events(a.film_dir, out, [], fps, frames, plan_path=a.plan)
            extra += ',\n  "events": [\n' + ",\n".join("    " + json.dumps(e) for e in events) + "\n  ]"
    elif script_mode:
        clauses, first = [], {}
        for w in out:
            first.setdefault(w["clause"], w)
        for k, c in enumerate(film["clauses"]):
            w = first[c["id"]]
            sf_ = 0 if k == 0 else round(w["start"] * fps) - SHOT_LEAD_FRAMES
            clauses.append(dict(id=c["id"], firstWord=w["i"], start=w["start"], shotStartFrame=sf_))
        events = make_events(a.film_dir, out, clauses, fps, frames, plan_path=a.plan)
        extra = (',\n  "clauses": [\n' + ",\n".join("    " + json.dumps(c) for c in clauses) + "\n  ]"
                 + ',\n  "events": [\n' + ",\n".join("    " + json.dumps(e) for e in events) + "\n  ]")
    with open(os.path.join(a.film_dir, "timings.json"), "w", encoding="utf-8") as f:
        f.write('{\n  "source": "narration-v1",\n')
        f.write(f'  "duration": {round(frames / fps, 4)},\n  "words": [\n')
        f.write(",\n".join("    " + json.dumps(w, ensure_ascii=False) for w in out))
        f.write("\n  ]" + extra + "\n}\n")
    FPS = fps
    if devs:
        d = np.abs(devs)
        print(f"whisper cross-check: mean |dev| {d.mean() * 1000:.0f} ms, max {d.max() * 1000:.0f} ms over {len(d)} word starts")
    print(f"duration {frames / fps:.4f}s ({frames} frames @ {fps}); last word end {out[-1]['end']}")
    for w in out:
        print(f"  {w['i']:2d} {w['w']:<10} {w['start']:6.3f} {w['end']:6.3f}  ({w['end'] - w['start']:.3f})")


if __name__ == "__main__":
    main()
