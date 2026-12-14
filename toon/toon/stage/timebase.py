"""The film's frame rate, a per-film setting (default 24 fps, the measured reference rate).

A film module calls `set_fps(24)` (or sets `fps = ...`, which encode.py applies) BEFORE it
converts any seconds to frames. Every stage module reads `fps()` at call time.
"""
from __future__ import annotations

DEFAULT_FPS = 24
_FPS = [DEFAULT_FPS]


def fps() -> int:
    return _FPS[0]


def set_fps(value: int) -> int:
    _FPS[0] = int(value)
    return _FPS[0]
