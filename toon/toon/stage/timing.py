"""Word timings -> frames, caption chunks and shot boundaries.

timings.json schema: {"duration": s, "words": [{"i", "w", "start", "end", "line", ["clause"]}]}
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from ..core import Caption
from .timebase import fps

SENTENCE_END = re.compile(r"[.!?]['\"”’)]*$")
SOFT_BREAK = re.compile(r"[,;:—–-]['\"”’)]*$")
ABBREV = {"rs.", "mr.", "mrs.", "ms.", "dr.", "st."}


@dataclass
class Word:
    i: int
    w: str
    start: float
    end: float
    line: int = 0
    clause: str = ""

    @property
    def f0(self) -> int:
        return sec_to_frame(self.start)

    @property
    def f1(self) -> int:
        return sec_to_frame(self.end)


def sec_to_frame(s: float, rate: int | None = None) -> int:
    return int(round(s * (rate or fps())))


def load_timings(path: str | Path) -> list[Word]:
    d = json.loads(Path(path).read_text())
    return [Word(i=w.get("i", k), w=w["w"], start=float(w["start"]), end=float(w["end"]),
                 line=int(w.get("line", 0)), clause=str(w.get("clause", ""))) for k, w in enumerate(d["words"])]


def word_frame(words: list[Word], i: int) -> int:
    """Frame where word i starts."""
    return words[i].f0


def total_frames(words: list[Word], tail_s: float = 0.8) -> int:
    return int(math.ceil((words[-1].end + tail_s) * fps()))


WEAK_END = {
    "a", "an", "the", "of", "at", "to", "on", "in", "into", "and", "or", "but", "his", "her", "its", "my",
    "your", "their", "as", "for", "with", "by", "from", "is", "was", "be", "it's", "that", "rs", "rs.",
    # Hinglish postpositions, particles, and auxiliaries (never split right before the object they govern)
    "ka", "ki", "ke", "ko", "ne", "mein", "aur", "toh", "bhi", "hai", "hain", "tha", "thi", "ek",
    "sirf", "lekin", "phir", "jab", "yeh", "woh", "kya", "magar", "kyunki", "isliye",
    "apna", "apni", "apne", "wale", "wali",
}


def _split_balanced(ws: list[Word], max_words: int) -> list[list[Word]]:
    """Fewest chunks of <= max_words; among those, avoid ending a chunk on a function word
    ("the edge of" -> "at the edge") and prefer even sizes."""
    n = len(ws)
    if n <= max_words:
        return [ws]
    k = math.ceil(n / max_words)
    best, best_cost = None, 1e9

    def rec(start, left, sizes):
        nonlocal best, best_cost
        if left == 0:
            if start == n:
                cost = 0.0
                a = 0
                for sz in sizes[:-1]:
                    a += sz
                    cost += 3.0 if re.sub(r"\W", "", ws[a - 1].w.lower()) in WEAK_END else 0.0
                cost += max(sizes) - min(sizes) + (2.0 if min(sizes) == 1 else 0.0)
                if cost < best_cost:
                    best, best_cost = list(sizes), cost
            return
        for sz in range(1, max_words + 1):
            if start + sz <= n and n - start - sz <= (left - 1) * max_words:
                rec(start + sz, left - 1, sizes + [sz])

    rec(0, k, [])
    out, a = [], 0
    for sz in best:
        out.append(ws[a:a + sz])
        a += sz
    return out


def chunk_words(words: list[Word], max_words: int = 3) -> list[list[Word]]:
    """1..max_words per chunk, never across a sentence end; prefers breaks after commas and
    balanced sizes (7 words -> 3+2+2, never 3+3+1)."""
    chunks: list[list[Word]] = []
    phrase: list[Word] = []
    for w in words:
        phrase.append(w)
        if (SENTENCE_END.search(w.w) and w.w.lower() not in ABBREV) or SOFT_BREAK.search(w.w):
            chunks += _split_balanced(phrase, max_words)
            phrase = []
    if phrase:
        chunks += _split_balanced(phrase, max_words)
    # merge a lone 1-word fragment created by a comma into its neighbour when that stays <= max
    merged: list[list[Word]] = []
    for c in chunks:
        if (merged and len(c) == 1 and len(merged[-1]) < max_words and not SENTENCE_END.search(merged[-1][-1].w)
                and len(merged[-1]) + 1 <= max_words and not c[0].w[:1].isupper()):
            merged[-1] = merged[-1] + c
        else:
            merged.append(c)
    return merged


def captions_from_words(words: list[Word], max_words: int = 3, lead_frames: int = 0, hold_gap_s: float = 0.6,
                        tail_frames: int = 8, end_frame: int | None = None) -> list[Caption]:
    """Caption chunks timed to the words. A chunk shows from its first word's start until the next
    chunk starts (if the pause is short) or a little after its last word ends."""
    chunks = chunk_words(words, max_words)
    caps: list[Caption] = []
    for k, c in enumerate(chunks):
        s = max(0, c[0].f0 - lead_frames)
        if k + 1 < len(chunks):
            nxt = max(0, chunks[k + 1][0].f0 - lead_frames)
            e = nxt if (chunks[k + 1][0].start - c[-1].end) < hold_gap_s else c[-1].f1 + tail_frames
            e = min(e, nxt)
        else:
            e = c[-1].f1 + tail_frames if end_frame is None else end_frame
        caps.append(Caption(text=" ".join(w.w for w in c), start_frame=s, end_frame=max(e, s + 1)))
    return caps


def captions_without_voice(text: str, start_frame: int = 0, per_chunk_s: float = 1.1, max_words: int = 3) -> list[Caption]:
    """No voiceover: ~1.1 s per chunk (guide, Build item 2)."""
    toks = text.split()
    t = start_frame / fps()
    fake = []
    for k, tok in enumerate(toks):
        fake.append(Word(k, tok, t, t + 0.3))
        t += 0.3
    caps = []
    f = start_frame
    for c in chunk_words(fake, max_words):
        n = int(round(per_chunk_s * fps()))
        caps.append(Caption(" ".join(w.w for w in c), f, f + n))
        f += n
    return caps


def clause_starts(words: list[Word], clause_texts: list[str] | None = None) -> list[int]:
    """Word index where each clause starts. Uses the words' `clause` field when present, else
    matches clause texts by token count."""
    if clause_texts is None:
        out, last = [], None
        for w in words:
            if w.clause and w.clause != last:
                out.append(w.i)
                last = w.clause
        return out or [0]
    out, k = [], 0
    for t in clause_texts:
        out.append(k)
        k += len(t.split())
    return out


def shot_bounds(words: list[Word], first_word_of_shot: list[int], lead_frames: int = 2,
                tail_s: float = 0.8) -> list[tuple[int, int]]:
    """[(start, end)] frame ranges: each shot starts `lead_frames` before its first word; the first
    shot starts at 0 and the last ends at the last word's end + tail."""
    starts = [0] + [max(0, words[i].f0 - lead_frames) for i in first_word_of_shot[1:]]
    end = total_frames(words, tail_s)
    return [(starts[k], starts[k + 1] if k + 1 < len(starts) else end) for k in range(len(starts))]


@dataclass
class Clause:
    id: str
    first_word: int
    start: float
    shot_start_frame: int  # derived at the film's fps (first word start - lead), not read from the file


@dataclass
class Event:
    id: str
    kind: str
    frame: int
    time: float
    clause: str = ""
    note: str = ""


@dataclass
class FilmTiming:
    """Everything in a film's timings.json: words, clauses (with shotStartFrame) and events."""

    words: list[Word]
    clauses: list[Clause]
    events: list[Event]
    duration: float

    def event(self, event_id: str) -> Event:
        return next(e for e in self.events if e.id == event_id)

    def event_frame(self, event_id: str) -> int:
        return self.event(event_id).frame

    def events_in(self, clause_id: str) -> list[Event]:
        return [e for e in self.events if e.clause == clause_id]

    def events_of_kind(self, text: str) -> list[Event]:
        return [e for e in self.events if text in e.kind]

    def clause(self, clause_id: str) -> Clause:
        return next(c for c in self.clauses if c.id == clause_id)

    def total_frames(self, tail_s: float = 0.0) -> int:
        """Last word end + tail, or the audio duration if that is longer."""
        return max(total_frames(self.words, tail_s), int(math.ceil(self.duration * fps())))

    def shot_ranges(self, tail_s: float = 0.0) -> list[tuple[int, int]]:
        """Shot frame ranges from clauses' shotStartFrame (falls back to word starts - 2)."""
        if not self.clauses:
            return shot_bounds(self.words, clause_starts(self.words), tail_s=tail_s)
        starts = [c.shot_start_frame for c in self.clauses]
        end = self.total_frames(tail_s)
        return [(starts[k], starts[k + 1] if k + 1 < len(starts) else end) for k in range(len(starts))]

    def shot_of_clause(self, clause_id: str, tail_s: float = 0.0) -> tuple[int, int]:
        k = [c.id for c in self.clauses].index(clause_id)
        return self.shot_ranges(tail_s)[k]

    def captions(self, max_words: int = 3, **kw) -> list[Caption]:
        return captions_from_words(self.words, max_words, end_frame=kw.pop("end_frame", self.total_frames()), **kw)


def load_film_timing(path: str | Path, lead_frames: int = 2) -> FilmTiming:
    """Load words, clauses and events. Frames are ALWAYS derived from seconds at the film's fps
    (timebase.fps()): a clause's shot starts `lead_frames` before its first word, an event lands on
    round(time * fps). The file's own `shotStartFrame` / `frame` fields (written for 30 fps) are
    ignored."""
    d = json.loads(Path(path).read_text())
    words = load_timings(path)
    clauses = []
    for c in d.get("clauses", []):
        fw = int(c.get("firstWord", 0))
        st = float(words[fw].start if words else c.get("start", 0.0))
        clauses.append(Clause(str(c["id"]), fw, st, 0 if fw == 0 else max(0, sec_to_frame(st) - lead_frames)))
    events = []
    for e in d.get("events", []):
        t = float(e["time"]) if "time" in e else float(e.get("frame", 0)) / 30.0
        events.append(Event(str(e["id"]), str(e.get("kind", "")), sec_to_frame(t), t, str(e.get("clause", "")),
                            str(e.get("note", ""))))
    return FilmTiming(words, clauses, events, float(d.get("duration", words[-1].end if words else 0.0)))
