"""Ink density metrics, measured the way the reference study measured the Shorts.

    ink_metrics(rgba, target_height=1700) -> {"segments": n, "coverage": f, ...}

The drawing is resampled so its alpha bounding box is `target_height` px tall (a close-up that fills
a 1080 x 1920 frame), the ink layer is isolated by colour (dark and warm: the sepia ink and the
dark-red fine ink, not the green-black mouth interior), skeletonised (Zhang-Suen), split at
junctions, and the pieces of at least `min_len` px are counted as stroke segments. Coverage is
ink pixels over the bounding-box area.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage


def ink_mask(rgba: np.ndarray) -> np.ndarray:
    rgb = rgba[..., :3].astype(np.int32)
    a = rgba[..., 3]
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return (a > 128) & (lum < 70) & (r >= g)


def _thin(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning (vectorised)."""
    img = mask.astype(np.uint8).copy()
    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            P = np.pad(img, 1)
            p2, p3, p4 = P[:-2, 1:-1], P[:-2, 2:], P[1:-1, 2:]
            p5, p6, p7 = P[2:, 2:], P[2:, 1:-1], P[2:, :-2]
            p8, p9 = P[1:-1, :-2], P[:-2, :-2]
            nb = [p2, p3, p4, p5, p6, p7, p8, p9]
            B = sum(n.astype(np.int32) for n in nb)
            seq = nb + [p2]
            A = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.int32) for i in range(8))
            if step == 0:
                c1 = (p2 * p4 * p6) == 0
                c2 = (p4 * p6 * p8) == 0
            else:
                c1 = (p2 * p4 * p8) == 0
                c2 = (p2 * p6 * p8) == 0
            rm = (img == 1) & (B >= 2) & (B <= 6) & (A == 1) & c1 & c2
            if rm.any():
                img[rm] = 0
                changed = True
    return img.astype(bool)


def ink_metrics(rgba: np.ndarray, target_height: int = 1700, min_len: int = 6) -> dict:
    a = rgba[..., 3]
    ys, xs = np.nonzero(a > 8)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = rgba[y0:y1, x0:x1]
    k = target_height / crop.shape[0]
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * k)), target_height), interpolation=cv2.INTER_AREA)
    m = ink_mask(crop)
    coverage = float(m.sum()) / m.size
    sk = _thin(m)
    nbrs = ndimage.convolve(sk.astype(np.int32), np.ones((3, 3), np.int32), mode="constant") - 1
    pieces = sk & ~(nbrs >= 3)
    lab, n = ndimage.label(pieces, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel())[1:]
    segs = int((sizes >= min_len).sum())
    return {"segments": segs, "coverage": round(coverage, 4), "size": crop.shape[:2], "ink_px": int(m.sum())}
