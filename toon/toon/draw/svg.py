"""SVG assembly and rasterising.

A Canvas collects filled paths in design units inside a box, then rsvg-convert rasterises the
SVG at `scale` pixels per unit (2x or more) into a straight-alpha RGBA numpy array. Rasters are
cached on disk keyed by the SHA-1 of the SVG text, so an unchanged part never re-renders.

    cv = Canvas((x0, y0, x1, y1), scale=2.0, pad=8)
    cv.fill(d, "#f0806e")                  # flat fill
    with cv.clipped(d_base): cv.fill(...)  # fills clipped to a shape (shade / highlight splits)
    cv.ink(d, w)                           # an ink stroke (colour chosen from the width)
    sprite = cv.sprite("head_neutral", pivot=(40, 200))
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

from toon.core import Sprite
from toon.draw.ink import FINE_OPACITY, FINE_WIDTH, INK, INK_FINE



def _find_rsvg() -> str:
    """$RSVG_CONVERT, else rsvg-convert on PATH, else the Homebrew path (checked when first used)."""
    return os.environ.get("RSVG_CONVERT") or shutil.which("rsvg-convert") or "/opt/homebrew/bin/rsvg-convert"


RSVG = _find_rsvg()
RSVG_MISSING = ("rsvg-convert not found (looked at $RSVG_CONVERT, PATH, /opt/homebrew/bin). Install it: "
                "Ubuntu/WSL `sudo apt install librsvg2-bin`, macOS `brew install librsvg`; or set RSVG_CONVERT=/path/to/rsvg-convert.")
CACHE_DIR = Path(os.environ.get("TOON_DRAW_CACHE", Path(__file__).resolve().parents[2] / ".cache" / "svg"))

RENDER_LOG: dict[str, float] = {}  # sprite name -> seconds spent drawing+rasterising (last call)


class Canvas:
    def __init__(self, box, scale: float = 2.0, pad: float = 8.0, background: str | None = None):
        x0, y0, x1, y1 = box
        self.x0, self.y0 = x0 - pad, y0 - pad
        self.w, self.h = (x1 - x0) + 2 * pad, (y1 - y0) + 2 * pad
        self.scale = float(scale)
        self.background = background
        self._defs: list[str] = []
        self._body: list[str] = []
        self._stack: list[list[str]] = []
        self._n = 0
        self.n_strokes = 0
        self._t0 = time.perf_counter()

    # -- elements
    def _out(self) -> list[str]:
        return self._stack[-1] if self._stack else self._body

    def fill(self, d: str, color: str, opacity: float = 1.0, rule: str = "nonzero") -> None:
        if not d:
            return
        op = f' fill-opacity="{opacity:.3f}"' if opacity < 1 else ""
        fr = ' fill-rule="evenodd"' if rule == "evenodd" else ""
        self._out().append(f'<path d="{d}" fill="{color}"{op}{fr}/>')

    def ink(self, d: str, w: float = 1.6, color: str | None = None, opacity: float | None = None) -> None:
        """Place an ink stroke polygon. Fine strokes go dark red and slightly see-through."""
        if not d:
            return
        self.n_strokes += 1
        if color is None:
            color = INK_FINE if w <= FINE_WIDTH else INK
        if opacity is None:
            opacity = FINE_OPACITY if w <= FINE_WIDTH else 1.0
        self.fill(d, color, opacity)

    def raw(self, s: str) -> None:
        self._out().append(s)

    @contextlib.contextmanager
    def clipped(self, d: str, rule: str = "nonzero"):
        self._n += 1
        cid = f"c{self._n}"
        fr = ' clip-rule="evenodd"' if rule == "evenodd" else ""
        self._defs.append(f'<clipPath id="{cid}"><path d="{d}"{fr}/></clipPath>')
        self._stack.append([])
        try:
            yield cid
        finally:
            inner = self._stack.pop()
            self._out().append(f'<g clip-path="url(#{cid})">' + "".join(inner) + "</g>")

    @contextlib.contextmanager
    def group(self, transform: str = "", opacity: float = 1.0):
        self._stack.append([])
        try:
            yield
        finally:
            inner = self._stack.pop()
            attrs = (f' transform="{transform}"' if transform else "") + (
                f' opacity="{opacity:.3f}"' if opacity < 1 else "")
            self._out().append(f"<g{attrs}>" + "".join(inner) + "</g>")

    # -- output
    def svg(self) -> str:
        W, H = int(round(self.w * self.scale)), int(round(self.h * self.scale))
        bg = (f'<rect x="{self.x0}" y="{self.y0}" width="{self.w}" height="{self.h}" fill="{self.background}"/>'
              if self.background else "")
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
                f'viewBox="{self.x0:.3f} {self.y0:.3f} {self.w:.3f} {self.h:.3f}">'
                f'<defs>{"".join(self._defs)}</defs>{bg}{"".join(self._body)}</svg>')

    def render(self) -> np.ndarray:
        return rasterise(self.svg())

    def to_px(self, x: float, y: float) -> tuple[float, float]:
        return ((x - self.x0) * self.scale, (y - self.y0) * self.scale)

    def sprite(self, name: str, pivot=(0.0, 0.0)) -> Sprite:
        rgba = self.render()
        RENDER_LOG[name] = time.perf_counter() - self._t0
        return Sprite(name=name, rgba=rgba, pivot=self.to_px(*pivot), px_per_unit=self.scale)


def rasterise(svg: str, use_cache: bool = True) -> np.ndarray:
    """SVG text -> H x W x 4 uint8 straight-alpha array, cached on disk by content hash."""
    key = hashlib.sha1(svg.encode()).hexdigest()
    path = CACHE_DIR / key[:2] / f"{key}.png"
    if use_cache and path.exists():
        return np.asarray(Image.open(path).convert("RGBA"))
    try:
        png = subprocess.run([RSVG, "-f", "png"], input=svg.encode(), capture_output=True, check=True).stdout
    except FileNotFoundError:
        raise RuntimeError(RSVG_MISSING) from None
    if use_cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(png)
        tmp.replace(path)
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))
