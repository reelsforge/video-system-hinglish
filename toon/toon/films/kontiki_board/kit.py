"""Layer / plan plumbing for the board: a shot is a list of rough layers at depths plus a camera rig."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable

from toon.core import Camera, Placed
from toon.stage import CameraRig

from . import rough as R

FULL = (-820.0, -1260.0, 820.0, 1260.0)
BIG = (-1150.0, -1500.0, 1150.0, 1500.0)

TINTS = {  # multiply tint per scene (colour script warmth arc sketched into the greys)
    "day": (224, 233, 247), "peru": (252, 229, 196), "hall": (216, 232, 220), "map": (255, 246, 230),
    "dawn": (252, 220, 222), "storm": (150, 156, 205), "landfall": (210, 244, 238), "sunset": (255, 210, 172),
}


@dataclass
class L:
    name: str
    body: str
    box: tuple = FULL
    z: float = 0.0
    ppu: float = 1.0
    at: tuple = (0.0, 0.0)
    show: object = None            # (a, b) frames, or callable(i) -> bool
    mo: Callable | None = None     # callable(i) -> dict(dx, dy, rot, sx, sy, op)
    blend: str = "normal"
    fixed: bool = False
    coc: float | None = None
    _sp: object = None

    @property
    def sprite(self):
        if self._sp is None:
            self._sp = R.raster(self.name, self.body, self.box, self.ppu)
        return self._sp

    def visible(self, i):
        if self.show is None:
            return True
        if callable(self.show):
            return self.show(i)
        a, b = self.show
        return a <= i < b

    def placed(self, i) -> Placed | None:
        if not self.visible(i):
            return None
        m = self.mo(i) if self.mo else {}
        op = m.get("op", 1.0)
        if op <= 0.003:
            return None
        return Placed(self.sprite, self.at[0] + m.get("dx", 0.0), self.at[1] + m.get("dy", 0.0), z=self.z,
                      rotation=m.get("rot", 0.0), scale_x=m.get("sx", m.get("s", 1.0)), scale_y=m.get("sy", m.get("s", 1.0)),
                      opacity=op, blend=self.blend, fixed=self.fixed, tag=self.name, coc_override=self.coc)


@dataclass
class Plan:
    layers: list
    rig: CameraRig
    framing: str                  # board label
    size: str                     # size class for the same-framing check
    move: str                     # camera note
    scene: str = "day"
    bg: tuple = R.rgb(R.PAPER)
    enter: object = None
    enter_note: str = "cut"
    keys: list = field(default_factory=list)      # board key frames (A, B, ...)
    beats: list = field(default_factory=list)     # frames where the picture gets something new
    caption_y: float | None = None
    change: str = ""
    dynamic: Callable | None = None  # extra per-frame Placed list (ropes etc.)


def _n(t):
    return re.sub(r"[^a-z0-9']", "", t.lower().replace("’", "'"))


class Ctx:
    def __init__(self, st, words, table):
        self.st, self.words, self.table = st, words, table
        self.id = st.id
        self.f0, self.f1, self.n = st.f0, st.f1, st.f1 - st.f0

    def w(self, text, nth=0, frac=0.5, end=False):
        """Frame where the shot's word starting with `text` starts (the nth match); fallback: a fraction of the shot."""
        t = _n(text)
        hits = [w for w in self.words[self.st.w0 or 0:self.st.w1] if _n(w.w).startswith(t)]
        if len(hits) > nth:
            return hits[nth].f1 if end else hits[nth].f0
        return self.u(frac)

    def u(self, frac):
        return int(round(self.f0 + frac * self.n))

    def other(self, sid):
        return self.table[sid]

    @staticmethod
    def lin(i, a, b):
        return 0.0 if i <= a else 1.0 if i >= b else (i - a) / (b - a)

    @staticmethod
    def ease(u):
        u = max(0.0, min(1.0, u))
        return u * u * (3 - 2 * u)


def rig(x=0.0, y=0.0, zoom=1.0, focus=0.0, ap=0.6, seed=0, roll=0.0):
    return CameraRig(Camera(x=x, y=y, zoom=zoom, focus_z=focus, aperture=ap, roll=roll), seed=seed)


def snap(i, t0, a, b):
    """Key change in one frame, landing at 88 % and settling over 2-3 frames (no overshoot)."""
    if i < t0:
        return a
    k = i - t0
    g = 1.0 - 0.12 * 0.45 ** k
    return a + (b - a) * g


def bob(i, t0, amp, decay=8.0, freq=0.22):
    if i < t0:
        return 0.0
    k = i - t0
    return amp * math.exp(-k / decay) * math.sin(k * freq * 2 * math.pi)
