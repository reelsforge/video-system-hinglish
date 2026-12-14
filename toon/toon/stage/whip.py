"""Whip transitions (4-6 frames, inside the shot files) and the blur kernels they use.

A whip is a camera modifier that straddles a cut at frame `cut` (first frame of the incoming
shot). Measured on the reference (24 fps): 4-6 frames = 2 ramp, 1-3 peak, 1-2 landing, with the
cut ON the heaviest frame; peak smear 60-120 px (location whips 220-600 px); the incoming motion
continues the outgoing direction, so the pair reads as one camera move. Content barely travels;
the smear carries the move.

    blur_whip("left")   camera swings left: content streaks to the right, directional blur
    zoom_whip("in")     camera keeps zooming in through the cut, radial zoom blur
    zoom_through(pt)    push into a flat texture until it fills the frame, cut inside, come out
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from ..core import HEIGHT, WIDTH, Camera

_DIRS = {"left": (-1.0, 0.0), "right": (1.0, 0.0), "up": (0.0, -1.0), "down": (0.0, 1.0)}


# ------------------------------------------------------------------ blur kernels


def _line_kernel(dx: float, dy: float) -> np.ndarray:
    L = math.hypot(dx, dy)
    R = int(math.ceil(L / 2)) + 1
    k = np.zeros((2 * R + 1, 2 * R + 1), np.float32)
    n = max(2, int(math.ceil(L * 2)))
    for i in range(n):
        t = i / (n - 1) - 0.5
        x, y = R + t * dx, R + t * dy
        x0, y0 = int(math.floor(x)), int(math.floor(y))
        fx, fy = x - x0, y - y0
        for (xx, yy, wgt) in ((x0, y0, (1 - fx) * (1 - fy)), (x0 + 1, y0, fx * (1 - fy)),
                              (x0, y0 + 1, (1 - fx) * fy), (x0 + 1, y0 + 1, fx * fy)):
            if 0 <= xx < k.shape[1] and 0 <= yy < k.shape[0]:
                k[yy, xx] += wgt
    return k / k.sum()


def directional_blur(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Motion blur along the vector (dx, dy) px (total smear length). Long smears are done at
    reduced resolution; the result is smooth along the travel so that is invisible."""
    L = math.hypot(dx, dy)
    if L < 1.0:
        return img
    h, w = img.shape[:2]
    s = max(1.0, L / 24.0)
    if s > 1.0:
        sw, sh = max(2, int(round(w / s))), max(2, int(round(h / s)))
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        small = cv2.filter2D(small, -1, _line_kernel(dx * sw / w, dy * sh / h), borderType=cv2.BORDER_REPLICATE)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.filter2D(img, -1, _line_kernel(dx, dy), borderType=cv2.BORDER_REPLICATE)


def radial_blur(img: np.ndarray, strength: float, center: tuple[float, float] | None = None) -> np.ndarray:
    """Zoom blur: average of copies scaled about `center` across [1 - s/2, 1 + s/2]."""
    if strength <= 0.002:
        return img
    h, w = img.shape[:2]
    cx, cy = center if center else (w / 2.0, h / 2.0)
    reach = strength * math.hypot(w, h) / 2  # smear length at the corners, px
    s = max(1.0, reach / 30.0)
    work = img
    if s > 1.0:
        sw, sh = max(2, int(round(w / s))), max(2, int(round(h / s)))
        work = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        cxw, cyw = cx * sw / w, cy * sh / h
    else:
        sw, sh, cxw, cyw = w, h, cx, cy
    n = int(min(40, max(6, math.ceil(reach / s / 1.5))))
    acc = np.zeros_like(work)
    for i in range(n):
        k = 1.0 + strength * (i / (n - 1) - 0.5)
        A = np.array([[k, 0, cxw - k * cxw], [0, k, cyw - k * cyw]], np.float32)
        acc += cv2.warpAffine(work, A, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    acc /= n
    if s > 1.0:
        acc = cv2.resize(acc, (w, h), interpolation=cv2.INTER_LINEAR)
    return acc


# ------------------------------------------------------------------ transitions
HALF_DIAG = math.hypot(WIDTH, HEIGHT) / 2  # px from centre to a corner at 1080 x 1920


def whip_profile(frames: int) -> tuple[list[float], int]:
    """Per-frame speed weights (measured: 2 ramp, 1-3 peak, 1-2 landing) and the index of the cut
    frame, which is the heaviest (middle peak) frame. frames is clamped to 4..6."""
    n = max(4, min(6, int(frames)))
    landing = 1 if n == 4 else 2
    peak = n - 2 - landing
    w = [0.35, 0.7] + [1.0] * peak + ([0.35] if landing == 1 else [0.5, 0.2])
    return w, 2 + (peak - 1) // 2


@dataclass
class Whip:
    """Base: a speed profile around the cut. Frames before the cut belong to the outgoing shot and
    keep accelerating; the cut frame (heaviest smear) and after belong to the incoming shot,
    which arrives already moving in the same direction and lands."""

    frames: int = 5

    def _phase(self, i: int, cut: int):
        w, ci = whip_profile(self.frames)
        k = i - cut + ci
        if not (0 <= k < len(w)):
            return None
        if k < ci:
            pos = sum(w[:k + 1])          # distance travelled so far (outgoing)
        else:
            pos = -sum(w[k + 1:])         # distance still to go (incoming)
        return k < ci, pos, w[k]

    def span(self, cut: int) -> tuple[int, int]:
        w, ci = whip_profile(self.frames)
        return cut - ci, cut - ci + len(w)

    def apply(self, i: int, cam: Camera, cut: int) -> Camera:  # pragma: no cover - abstract
        return cam


@dataclass
class BlurWhip(Whip):
    """Directional whip. `direction` is where the CAMERA swings (content streaks the other way).
    Peak smear 60-120 px for a normal whip, `location=True` for 220-600 px between locations."""

    direction: str = "left"
    peak_px: float | None = None     # smear length on the heaviest frame (default 90, or 380 for location)
    location: bool = False
    travel: float = 1.0              # camera travel per frame as a multiple of that frame's smear

    def apply(self, i: int, cam: Camera, cut: int) -> Camera:
        ph = self._phase(i, cut)
        if ph is None:
            return cam
        _, pos, wk = ph
        peak = self.peak_px if self.peak_px is not None else (380.0 if self.location else 90.0)
        ux, uy = _DIRS[self.direction]
        d_px = pos * peak * self.travel
        z = max(cam.zoom, 1e-3)
        mb = (cam.motion_blur[0] + ux * wk * peak, cam.motion_blur[1] + uy * wk * peak)
        return replace(cam, x=cam.x + ux * d_px / z, y=cam.y + uy * d_px / z, motion_blur=mb)


@dataclass
class ZoomWhip(Whip):
    """Radial whip: the camera keeps zooming through the cut ("in" or "out"). Peak smear at the
    frame corners is `peak_px`; `travel` scales how far the zoom actually goes."""

    mode: str = "in"
    peak_px: float = 110.0
    travel: float = 3.0

    def apply(self, i: int, cam: Camera, cut: int) -> Camera:
        ph = self._phase(i, cut)
        if ph is None:
            return cam
        _, pos, wk = ph
        sgn = 1.0 if self.mode == "in" else -1.0
        step = self.peak_px / HALF_DIAG
        zoom = cam.zoom * math.exp(sgn * pos * step * self.travel)
        return replace(cam, zoom=zoom, zoom_blur=cam.zoom_blur + wk * step)


@dataclass
class ZoomThrough:
    """Push into a flat texture (a wall, the sea, a coat) until it fills the frame, cut inside it,
    and come out of a texture in the next shot. `out_point` is the world point (at depth `z_out`)
    in the outgoing shot; `in_point` (default: the incoming camera centre) at `z_in` is where the
    incoming shot emerges from."""

    out_point: tuple[float, float] = (0.0, 0.0)
    z_out: float = 0.0
    in_point: tuple[float, float] | None = None
    z_in: float = 0.0
    factor: float = 9.0
    frames_out: int = 6
    frames_in: int = 6
    peak_blur: float = 0.10

    @property
    def frames(self):
        return self.frames_out + self.frames_in

    def span(self, cut: int) -> tuple[int, int]:
        return cut - self.frames_out, cut + self.frames_in

    def _centre_on(self, cam: Camera, pt, z, zoom) -> tuple[float, float]:
        from . import lens
        m = lens.layer_scale(z, zoom) or zoom
        pan = lens.pan_factor(z, zoom) or zoom
        return m * pt[0] / pan, m * pt[1] / pan

    def apply(self, i: int, cam: Camera, cut: int) -> Camera:
        L = math.log(self.factor)
        if cut - self.frames_out <= i < cut:
            u = (i - (cut - self.frames_out) + 1) / self.frames_out
            g = u * u                                   # accelerating push
            zoom = cam.zoom * math.exp(L * g)
            tx, ty = self._centre_on(cam, self.out_point, self.z_out, zoom)
            e = min(1.0, u * 1.6)
            return replace(cam, zoom=zoom, x=cam.x + (tx - cam.x) * e, y=cam.y + (ty - cam.y) * e,
                           zoom_blur=cam.zoom_blur + self.peak_blur * g)
        if cut <= i < cut + self.frames_in:
            u = (i - cut) / self.frames_in
            g = (1 - u) ** 2                            # decelerating pull back out
            zoom = cam.zoom * math.exp(L * g)
            pt = self.in_point if self.in_point is not None else None
            if pt is None:
                return replace(cam, zoom=zoom, zoom_blur=cam.zoom_blur + self.peak_blur * g)
            tx, ty = self._centre_on(cam, pt, self.z_in, zoom)
            return replace(cam, zoom=zoom, x=tx + (cam.x - tx) * (1 - g), y=ty + (cam.y - ty) * (1 - g),
                           zoom_blur=cam.zoom_blur + self.peak_blur * g)
        return cam


def blur_whip(direction: str = "left", frames: int = 5, **kw) -> BlurWhip:
    return BlurWhip(frames=frames, direction=direction, **kw)


def zoom_whip(mode: str = "in", frames: int = 5, **kw) -> ZoomWhip:
    return ZoomWhip(frames=frames, mode=mode, **kw)


def zoom_through(texture_point: tuple[float, float], z: float = 0.0, in_point=None, z_in: float = 0.0, **kw) -> ZoomThrough:
    return ZoomThrough(out_point=texture_point, z_out=z, in_point=in_point, z_in=z_in, **kw)
