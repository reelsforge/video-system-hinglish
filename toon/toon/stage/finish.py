"""Old-cartoon finishing pass on the composed frame (before captions).

Order: ink soften -> unsharp (pale rim on strokes) -> fill mottling -> chroma blur + misregister
-> bloom -> warm tone -> blacks lifted to deep brown -> vignette -> luma grain.
All pixel sizes are at 1080 wide and scale with the render scale.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .timebase import fps


@dataclass
class FinishParams:
    enabled: bool = True
    ink_soften_px: float = 0.55       # gaussian sigma: softens ink by ~1 px
    unsharp_radius: float = 5.0       # "radius 5" (kernel radius); sigma = radius / 2
    unsharp_amount: float = 0.6       # 60 %
    rim_amount: float = 0.40          # extra pale rim: fills next to ink lift toward rim_color
    rim_px: float = 2.4               # rim width (sigma of the ink-mask spread)
    rim_color: tuple[float, float, float] = (1.0, 0.97, 0.92)
    ink_threshold: float = 0.30       # luma below this counts as ink for the rim mask
    mottle_amount: float = 0.012      # luma-only +/- (0.012 ~ 6 levels peak-to-peak; measured 4-9)
    mottle_size_px: float = 16.0      # mottle scale (measured 8-30 px)
    mottle_speed: float = 0.10        # noise keys per second (very slow drift)
    chroma_blur_px: float = 1.6       # colour-difference channels blurred more than brightness
    chroma_shift_px: tuple[float, float] = (0.0, 0.0)  # off-register shift (measured <= 0.1 px: off)
    saturation: float = 1.10          # chroma gain after the misregister (keeps skin and blues clean)
    bloom_threshold: float = 0.86     # on LUMA: only lights, glints, rim glows bloom (not skin)
    bloom_sigma_px: float = 26.0
    bloom_amount: float = 0.12
    warmth: float = 0.012             # + red / - blue balance (gentle)
    black_lift: tuple[float, float, float] = (0.040, 0.020, 0.014)  # pure black lands on warm sepia-black
    vignette: float = 0.09            # corner darkening
    vignette_roundness: float = 2.2
    grain_amount: float = 0.006       # luma grain sigma (0..1 scale): barely visible on flats
    grain_size_px: float = 1.2        # grain is generated at 1/size res and upscaled (keeps files small)
    seed: int = 11


DEFAULT_FINISH = FinishParams()

_CACHE: dict = {}


def _vignette_map(h: int, w: int, amount: float, roundness: float) -> np.ndarray:
    key = ("vig", h, w, amount, roundness)
    if key not in _CACHE:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx - w / 2) / (w / 2)
        ny = (yy - h / 2) / (h / 2)
        r = (np.abs(nx) ** roundness + np.abs(ny) ** roundness) ** (1 / roundness)
        v = 1.0 - amount * np.clip((r - 0.35) / 0.95, 0, 1) ** 1.6
        _CACHE[key] = v[..., None].astype(np.float32)
    return _CACHE[key]


def _noise_grid(key: int, gh: int, gw: int, seed: int) -> np.ndarray:
    ck = ("mot", key, gh, gw, seed)
    if ck not in _CACHE:
        if len(_CACHE) > 64:
            for k in [k for k in _CACHE if k[0] == "mot"][:32]:
                del _CACHE[k]
        _CACHE[ck] = np.random.default_rng(seed * 7919 + key).uniform(-1, 1, (gh, gw)).astype(np.float32)
    return _CACHE[ck]


def _mottle(h: int, w: int, t_s: float, p: FinishParams, scale: float) -> np.ndarray:
    size = max(4.0, p.mottle_size_px * scale)
    gh, gw = int(h / size) + 3, int(w / size) + 3
    x = t_s * p.mottle_speed
    k = int(np.floor(x))
    u = x - k
    u = u * u * (3 - 2 * u)
    g = _noise_grid(k, gh, gw, p.seed) * (1 - u) + _noise_grid(k + 1, gh, gw, p.seed) * u
    m = cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
    return m


def apply_finish(img: np.ndarray, frame_index: int, p: FinishParams = DEFAULT_FINISH, scale: float = 1.0) -> np.ndarray:
    """img: float32 H x W x 3 in 0..1 (RGB). Returns a new float32 image."""
    h, w = img.shape[:2]
    out = img
    # 1. soften ink ~1 px
    if p.ink_soften_px > 0:
        out = cv2.GaussianBlur(out, (0, 0), p.ink_soften_px * scale)
    # 2. unsharp radius 5, 60 %: a faint pale rim either side of dark strokes
    if p.unsharp_amount > 0:
        blur = cv2.GaussianBlur(out, (0, 0), max(0.3, p.unsharp_radius / 2 * scale))
        out = cv2.addWeighted(out, 1 + p.unsharp_amount, blur, -p.unsharp_amount, 0)
    # 2b. explicit pale rim: spread an ink mask and lift fills just outside the strokes
    if p.rim_amount > 0:
        Y0 = out[..., 0] * 0.299 + out[..., 1] * 0.587 + out[..., 2] * 0.114
        ink = np.clip((p.ink_threshold - Y0) / max(p.ink_threshold, 1e-3), 0, 1)
        halo = cv2.GaussianBlur(ink, (0, 0), max(0.4, p.rim_px * scale)) * 1.8
        halo = np.clip(halo - ink * 2.0, 0, 1)[..., None]
        rc = np.float32(p.rim_color)
        out = out + p.rim_amount * halo * (rc - out)
    # 3. slow, slight mottling (low frequency, so fills stay smooth)
    if p.mottle_amount > 0:
        out = out + (p.mottle_amount * _mottle(h, w, frame_index / fps(), p, scale))[..., None]  # luma only
    # 4. chroma blurred more than luma, and shifted off-register
    if p.chroma_blur_px > 0 or any(p.chroma_shift_px):
        Y = out[..., 0] * 0.299 + out[..., 1] * 0.587 + out[..., 2] * 0.114
        cr = out[..., 0] - Y
        cb = out[..., 2] - Y
        sx, sy = p.chroma_shift_px[0] * scale, p.chroma_shift_px[1] * scale
        sig = max(0.3, p.chroma_blur_px * scale)
        A = np.float32([[1, 0, sx], [0, 1, sy]])
        cr = cv2.warpAffine(cv2.GaussianBlur(cr, (0, 0), sig), A, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        cb = cv2.warpAffine(cv2.GaussianBlur(cb, (0, 0), sig), A, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        r = Y + cr * p.saturation
        b = Y + cb * p.saturation
        g = (Y - 0.299 * r - 0.114 * b) / 0.587
        out = np.stack([r, g, b], axis=-1)
    # 5. gentle bloom (computed at quarter res)
    if p.bloom_amount > 0:
        q = cv2.resize(out, (max(2, w // 4), max(2, h // 4)), interpolation=cv2.INTER_AREA)
        lum = (q[..., 0:1] * 0.299 + q[..., 1:2] * 0.587 + q[..., 2:3] * 0.114)
        bright = q * np.clip((lum - p.bloom_threshold) / (1 - p.bloom_threshold + 1e-6), 0, 1)
        bright = cv2.GaussianBlur(bright, (0, 0), max(0.5, p.bloom_sigma_px * scale / 4))
        out = out + p.bloom_amount * cv2.resize(bright, (w, h), interpolation=cv2.INTER_LINEAR)
    # 6. warm tone
    if p.warmth:
        out = out * np.float32([1 + p.warmth, 1 + p.warmth * 0.25, 1 - p.warmth * 1.2])
    # 7. blacks lifted to deep brown (and highlights kept)
    lift = np.float32(p.black_lift)
    out = lift + (1 - lift) * np.clip(out, 0, None)
    # 8. vignette
    if p.vignette > 0:
        out = out * _vignette_map(h, w, p.vignette, p.vignette_roundness)
    # 9. fine grain, brightness only (same value on R, G, B)
    if p.grain_amount > 0:
        gs = max(1.0, p.grain_size_px * scale)
        gh, gw = max(2, int(h / gs)), max(2, int(w / gs))
        n = np.random.default_rng(p.seed * 100003 + frame_index).standard_normal((gh, gw)).astype(np.float32)
        n = cv2.resize(n, (w, h), interpolation=cv2.INTER_LINEAR) if (gh, gw) != (h, w) else n
        # grain is strongest in the mid tones, like film
        Y = out[..., 0] * 0.299 + out[..., 1] * 0.587 + out[..., 2] * 0.114
        wgt = 0.5 + 2.0 * Y * (1 - Y)
        out = out + (p.grain_amount * n * wgt)[..., None]
    return out.astype(np.float32, copy=False)
