"""Lens model: perspective constants, circle of confusion, bokeh-disc blur.

Perspective (shared with compose.py and camera.py)
--------------------------------------------------
The camera is a lens at distance d in front of the subject plane (z = 0) with focal factor f.
A camera zoom Z is split between dolly (moving closer) and focal length (zooming the lens):

    d(Z)    = CAM_DIST / Z**DOLLY            camera-to-subject-plane distance, design units
    f(Z)    = Z**(1 - DOLLY)                 lens focal factor
    dist(z) = d(Z) + z                       camera-to-layer distance

Authors place sprites "as seen from the rest camera" (zoom 1, centred at 0,0), so at rest every
layer appears at its design position and size whatever its z. Relative to that rest view:

    m(z, Z)   = f * (CAM_DIST + z) / dist(z)      on-screen scale of a layer at depth z
    pan(z, Z) = f * CAM_DIST / dist(z)            how far the layer slides per unit of camera pan

    screen = m * (x, y) - pan * (cam.x, cam.y) + frame_centre,  then roll about the centre, + shake

At Z = 1: m = 1 for every layer and pan = CAM_DIST / (CAM_DIST + z) (classic parallax). The
subject plane always gets m = pan = Z. Far layers tend to m -> Z**(1-DOLLY): with DOLLY = 0.35 a
4x push-in scales the sky only ~2.5x while near layers rush past (strong parallax on pushes).
A layer with dist(z) < NEAR_CLIP * CAM_DIST is behind the lens and is culled.

Circle of confusion (thin-lens, in output pixels at 1080 wide)
--------------------------------------------------------------
    coc(z) = aperture * COC_K * f * CAM_DIST * | 1/dist(z) - 1/dist(focus_z) |

capped at COC_MAX. A flat disc of radius r has a gaussian-equivalent sigma of about r / 2.
Calibrated so aperture = 1.0 is the measured reference look (COC_K = 15): close-up (Z = 2.5),
focus on the subject, set at z = 600 -> r ~ 17 px (sigma ~ 8; reference 7-10, range 4-22); a
foreground object at z = -300 -> r ~ 26 px (sigma ~ 13; reference 9-18). Defocus grows as the
camera pushes in (f and the 1/dist terms both grow with Z); a wide (Z = 0.6) gets r ~ 3 px, so
raise aperture on wides that should stay soft. aperture = 0 -> exactly sharp.
"""
from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np

CAM_DIST = 1000.0
DOLLY = 0.35
NEAR_CLIP = 0.06
COC_K = 15.0
COC_MAX = 120.0


def cam_dist(zoom: float) -> float:
    return CAM_DIST / max(zoom, 1e-4) ** DOLLY


def focal(zoom: float) -> float:
    return max(zoom, 1e-4) ** (1.0 - DOLLY)


def layer_dist(z: float, zoom: float) -> float:
    return cam_dist(zoom) + z


def layer_scale(z: float, zoom: float) -> float | None:
    """m(z, Z); None if the layer is behind the lens."""
    dist = layer_dist(z, zoom)
    if dist < NEAR_CLIP * CAM_DIST or CAM_DIST + z <= 0:
        return None
    return focal(zoom) * (CAM_DIST + z) / dist


def pan_factor(z: float, zoom: float) -> float | None:
    dist = layer_dist(z, zoom)
    if dist < NEAR_CLIP * CAM_DIST:
        return None
    return focal(zoom) * CAM_DIST / dist


def coc_px(z: float, zoom: float, focus_z: float, aperture: float) -> float:
    """Circle-of-confusion RADIUS in output pixels (at 1080 wide) for a layer at depth z."""
    if aperture <= 0:
        return 0.0
    d = layer_dist(z, zoom)
    df = layer_dist(focus_z, zoom)
    if d <= 1e-3 or df <= 1e-3:
        return COC_MAX
    c = aperture * COC_K * focal(zoom) * CAM_DIST * abs(1.0 / d - 1.0 / df)
    return min(c, COC_MAX)


def coc_bucket(r: float) -> int:
    """Quantise a CoC radius so sprites at similar blur share one blur pass. 0 = sharp."""
    if r < 0.6:
        return 0
    return 1 + int(round(math.log(r / 0.6) / math.log(1.25)))


def bucket_radius(b: int) -> float:
    return 0.0 if b <= 0 else 0.6 * 1.25 ** (b - 1)


@lru_cache(maxsize=64)
def disc_kernel(r: float) -> np.ndarray:
    """Anti-aliased flat disc (a lens aperture's bokeh), slightly brighter at the rim like real
    bokeh, normalised to sum 1."""
    R = int(math.ceil(r)) + 1
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32)
    d = np.sqrt(xx * xx + yy * yy)
    k = np.clip(r + 0.5 - d, 0.0, 1.0)
    k *= 1.0 + 0.25 * np.clip(d / max(r, 1e-3), 0, 1) ** 2  # mild rim emphasis
    k /= k.sum()
    return k


def disc_blur(img: np.ndarray, r: float) -> np.ndarray:
    """Bokeh blur with radius r px. Large radii are done at reduced resolution (the result is
    smooth, so bilinear upsampling is invisible) to stay fast."""
    if r < 0.5:
        return img
    h, w = img.shape[:2]
    if r <= 5.0:
        return cv2.filter2D(img, -1, disc_kernel(round(r * 4) / 4), borderType=cv2.BORDER_REPLICATE)
    s = r / 4.0  # work so the disc is ~4 px radius at low res
    sw, sh = max(2, int(round(w / s))), max(2, int(round(h / s)))
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    rr = r * sw / w
    small = cv2.filter2D(small, -1, disc_kernel(round(rr * 4) / 4), borderType=cv2.BORDER_REPLICATE)
    out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if out.ndim == 2 and img.ndim == 3:
        out = out[..., None]
    return out
