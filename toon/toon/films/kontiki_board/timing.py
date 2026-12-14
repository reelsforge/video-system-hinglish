"""Shot timing for the board, read from the film's files at import (render) time, never from a copy.

* timings.json present: words from it; shot starts from its `shots` array (start seconds -> frames at the
  film's fps, 2 frames before the first word, as the stage does for clauses).
* absent: words timed from the script at film.json's pace (3.5 words/s), shots matched by their `words`.

Then two editorial rules: a shot shorter than MIN_SHOT starts earlier (stolen from the previous shot while
that one stays >= 1.0 s), and the last shot holds at least LAST_HOLD seconds (the picture runs past the
audio if the mix is shorter).
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from toon.stage.timing import Word, load_timings, sec_to_frame

ROOT = Path(__file__).resolve().parents[4]
FILM = ROOT / "films" / "kontiki-full"
LEAD = 2
MIN_SHOT = 0.8
LAST_HOLD = 4.0


def _norm(t: str) -> str:
    return re.sub(r"[^a-z0-9']", "", t.lower().replace("’", "'"))


def _synthetic_words(script: list[str], wps: float) -> list[Word]:
    words, t, i = [], 0.15, 0
    for li, line in enumerate(script):
        toks = line.split()
        dur = len(toks) / wps
        wts = [max(1, len(re.findall(r"[aeiouy]+", _norm(w)))) + (3 if any(c.isdigit() for c in w) else 0) + 0.6 for w in toks]
        tot = sum(wts)
        for w, k in zip(toks, wts):
            d = dur * k / tot
            words.append(Word(i, w, t, t + d * 0.92, li))
            t += d
            i += 1
            if re.search(r"[.!?]$", w):
                t += 0.12
        t += 0.25
    return words


@dataclass
class ShotTime:
    id: str
    f0: int
    f1: int
    w0: int | None   # first word index (None = no words of its own)
    w1: int          # one past the last word in this shot
    spec: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.f1 - self.f0


@dataclass
class Timing:
    words: list[Word]
    shots: list[ShotTime]
    total: int
    audio: Path | None
    source: str
    notes: list[str]


def load() -> Timing:
    film = json.loads((FILM / "film.json").read_text())
    fps = int(film.get("fps", 24))
    specs = {s["id"]: s for s in film["shots"]}
    tj = FILM / "timings.json"
    notes = []
    if tj.exists():
        d = json.loads(tj.read_text())
        words = load_timings(tj)
        dur = float(d.get("duration", words[-1].end))
        raw = []
        for s in d["shots"]:
            fw = s.get("firstWord")
            st = float(s["start"])
            f = 0 if st <= 0 else sec_to_frame(st, fps) - (LEAD if fw is not None else 0)
            raw.append((s["id"], max(0, f), fw))
        source = f"timings.json ({d.get('source', '?')}, {tj.stat().st_mtime:.0f})"
    else:
        words = _synthetic_words(film["script"], float(film.get("pace_words_per_second", 3.5)))
        dur = words[-1].end + 0.8
        raw, k = [], 0
        for s in film["shots"]:
            toks = [_norm(t) for t in s["words"].split()]
            fw = None
            if toks and not s["words"].startswith("("):
                for j in range(k, len(words)):
                    if _norm(words[j].w) == toks[0] and all(j + q < len(words) and _norm(words[j + q].w) == toks[q]
                                                            for q in range(min(3, len(toks)))):
                        fw = j
                        break
            if fw is None:  # no words of its own: start 0.9 s before the previous shot's line ends
                line_end = max(w.end for w in words if w.line == s["line"])
                f = sec_to_frame(line_end - 0.9, fps)
            else:
                f = 0 if fw == 0 else words[fw].f0 - LEAD
                k = fw + 1
            raw.append((s["id"], f, fw))
        source = "synthetic 3.5 words/s"
    aud = FILM / "audio" / "scratch_mix.wav"
    audio = aud if aud.exists() else None
    starts = [f for _, f, _ in raw]
    total = max(int(math.ceil(dur * fps)), starts[-1] + int(round(LAST_HOLD * fps)))
    if total > int(math.ceil(dur * fps)):
        notes.append(f"last shot extended to {LAST_HOLD:.1f} s: picture runs {total / fps - dur:.2f} s past the audio")
    # short shots borrow frames: first from the next shot (picture carries over into its time, e.g. S1b into
    # S2's blink), walking backwards so a chain of short shots can pass frames along, then from the previous one
    mn, floor = int(round(MIN_SHOT * fps)), fps
    ends = lambda k: starts[k + 1] if k + 1 < len(starts) else total
    moved = {}
    for _ in range(6):  # a short shot may push the next below the minimum; the next pass passes that on down
        for k in reversed(range(len(starts) - 1)):
            need = mn - (ends(k) - starts[k])
            if need > 0:
                nxt_len = ends(k + 1) - starts[k + 1]
                room = nxt_len - (floor if nxt_len >= floor else mn // 2)
                if raw[k][2] is None and raw[k + 1][2] is not None:  # a silent beat never runs into the next line's words
                    room = min(room, max(0, words[raw[k + 1][2]].f0 - starts[k + 1]))
                take = max(0, min(need, room))
                if take:
                    starts[k + 1] += take
                    moved[k] = moved.get(k, 0) + take
    for k, v in sorted(moved.items()):
        notes.append(f"{raw[k][0]} runs {v} frames into {raw[k + 1][0]}'s time")
    for k in range(1, len(starts)):
        need = mn - (ends(k) - starts[k])
        if need > 0:
            room = (starts[k] - starts[k - 1]) - floor
            take = max(0, min(need, room))
            if take:
                starts[k] -= take
                notes.append(f"{raw[k][0]} starts {take} frames early")
    shots = []
    wi = [fw for _, _, fw in raw]
    for k, (sid, _, fw) in enumerate(raw):
        f0 = starts[k]
        f1 = starts[k + 1] if k + 1 < len(starts) else total
        nxt = next((w for w in wi[k + 1:] if w is not None), len(words))
        w0 = fw
        shots.append(ShotTime(sid, f0, f1, w0, nxt if fw is not None else (wi[k - 1] if k else 0), specs.get(sid, {})))
    # a word-less shot (S26) shares the previous shot's words for trigger lookup
    for k, s in enumerate(shots):
        if s.w0 is None and k:
            s.w0 = shots[k - 1].w0
            s.w1 = shots[k - 1].w1
            shots[k - 1].w1 = shots[k - 1].w1
    return Timing(words, shots, total, audio, source, notes)
