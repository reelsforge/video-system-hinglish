"""Frame compositor: Placed sprites + Camera -> finished frame.

Pipeline for one frame (render_frame):
  1. sort world sprites far -> near (larger z first; ties keep list order)
  2. each sprite goes straight to output size with ONE cv2.warpAffine from a mip level of its
     premultiplied 2x raster (perspective/parallax, camera pan/zoom/roll/shake folded into that
     single 2x3 matrix; see lens.py for the formulas), warped only into its on-screen bbox,
     culled when off-screen or behind the lens
  3. depth of field: consecutive sprites with the same quantised circle of confusion form a depth
     group; each blurred group is composited in its own premultiplied buffer, disc-blurred, then
     laid over everything behind it (back to front), so sharp subjects keep clean edges over a
     blurred set and near foreground blur spreads over what is behind it
  4. whip blur (directional motion blur / radial zoom blur) on the composed world
  5. `fixed` (screen-space) overlays
  6. old-cartoon finish (finish.py), then captions burned on top (captions.py)

Blends (premultiplied alpha, linear 0..1 floats): normal = src + dst*(1-a); add = dst + src;
multiply = dst * (1 - a + src), applied to the accumulator as its own pass so it darkens
everything behind it whatever the depth grouping. Placed.coc_override replaces the lens blur
for one sprite. During whips, uncovered pixels are filled by smearing the set's edge colours
(push-pull) so the background colour never flashes past a set's edge.
"""
from __future__ import annotations

import math
import weakref

import cv2
import numpy as np

from ..core import HEIGHT, WIDTH, FrameSpec, Placed
from . import lens
from .captions import DEFAULT_CAPTION_STYLE, CaptionStyle, burn_captions
from .finish import DEFAULT_FINISH, FinishParams, apply_finish
from .whip import directional_blur, radial_blur

_PYR: dict[int, tuple] = {}


def register_pyramid(rgba: np.ndarray, levels: list[np.ndarray]) -> None:
    """Install a precomputed premultiplied mip chain for a sprite raster (spritecache uses this
    with memory-mapped files, so all workers share one copy in the OS page cache)."""
    try:
        _PYR[id(rgba)] = (weakref.ref(rgba), levels)
    except TypeError:
        _PYR[id(rgba)] = ((lambda r=rgba: r), levels)


def build_pyramid(rgba: np.ndarray) -> list[np.ndarray]:
    src = np.ascontiguousarray(rgba)
    a = src[..., 3:4].astype(np.uint16)
    pm = src.copy()
    pm[..., :3] = ((src[..., :3].astype(np.uint16) * a + 127) // 255).astype(np.uint8)
    levels = [pm]
    while min(levels[-1].shape[:2]) > 16 and len(levels) < 8:
        lv = levels[-1]
        levels.append(cv2.resize(lv, (max(1, lv.shape[1] // 2), max(1, lv.shape[0] // 2)),
                                 interpolation=cv2.INTER_AREA))
    return levels


def _pyramid(rgba: np.ndarray) -> list[np.ndarray]:
    """Premultiplied uint8 mip chain for a sprite raster, cached per array (per process)."""
    key = id(rgba)
    ent = _PYR.get(key)
    if ent is not None and ent[0]() is rgba:
        return ent[1]
    if len(_PYR) > 2048:
        for k in [k for k, v in _PYR.items() if v[0]() is None]:
            del _PYR[k]
    levels = build_pyramid(rgba)
    try:
        _PYR[key] = (weakref.ref(rgba), levels)
    except TypeError:  # array views without weakref support: still cache, keyed by id
        _PYR[key] = ((lambda r=rgba: r), levels)
    return levels


def _mat3(a, b, c, d, e, f):
    return np.array([[a, b, c], [d, e, f], [0, 0, 1]], dtype=np.float64)


def world_to_screen(cam, z: float, scale: float = 1.0) -> np.ndarray | None:
    """3x3 matrix taking world design units at depth z to output pixels. None = behind lens."""
    m = lens.layer_scale(z, cam.zoom)
    pan = lens.pan_factor(z, cam.zoom)
    if m is None or pan is None:
        return None
    cx, cy = WIDTH / 2.0, HEIGHT / 2.0
    M = _mat3(m, 0, cx - pan * cam.x, 0, m, cy - pan * cam.y)
    if cam.roll:
        r = math.radians(cam.roll)
        c, s = math.cos(r), math.sin(r)
        R = _mat3(c, -s, cx - c * cx + s * cy, s, c, cy - s * cx - c * cy)
        M = R @ M
    sx = cam.shake[0] + cam.pan_offset[0]
    sy = cam.shake[1] + cam.pan_offset[1]
    M = _mat3(scale, 0, scale * sx, 0, scale, scale * sy) @ M
    return M


def sprite_matrix(p: Placed) -> np.ndarray:
    """Sprite pixels (level 0) -> world design units."""
    sp = p.sprite
    inv = 1.0 / sp.px_per_unit
    r = math.radians(p.rotation)
    c, s = math.cos(r), math.sin(r)
    S = _mat3(p.scale_x * inv, 0, -p.scale_x * inv * sp.pivot[0], 0, p.scale_y * inv, -p.scale_y * inv * sp.pivot[1])
    R = _mat3(c, -s, p.x, s, c, p.y)
    return R @ S


def _blend(dst: np.ndarray, src: np.ndarray, mode: str) -> None:
    """In place on a premultiplied H x W x 4 float buffer (the accumulator has alpha 1)."""
    if mode == "add":
        dst[..., :3] += src[..., :3]
    elif mode == "multiply":
        dst[..., :3] *= (1.0 - src[..., 3:4]) + src[..., :3]
    else:
        dst *= 1.0 - src[..., 3:4]
        dst += src


def draw_sprite(dst: np.ndarray, p: Placed, M_world: np.ndarray | None, scale: float = 1.0, mode: str | None = None):
    """Warp one Placed sprite onto dst. M_world maps world units -> output px (None for fixed:
    design px -> output px). Returns the touched bbox (x0, y0, x1, y1) or None if culled."""
    if p.opacity <= 0.003:
        return None
    H, W = dst.shape[:2]
    base = sprite_matrix(p)
    if M_world is None:
        M_world = _mat3(scale, 0, 0, 0, scale, 0)
    M = M_world @ base
    mag = math.sqrt(abs(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]))
    if mag < 1e-5:
        return None
    levels = _pyramid(p.sprite.rgba)
    L = 0
    if mag < 1.0:
        L = min(len(levels) - 1, int(math.floor(math.log2(1.0 / mag))))
    src = levels[L]
    h0, w0 = levels[0].shape[:2]
    h, w = src.shape[:2]
    M = M @ _mat3(w0 / w, 0, 0, 0, h0 / h, 0)
    corners = M @ np.array([[0, w, 0, w], [0, 0, h, h], [1, 1, 1, 1]], dtype=np.float64)
    x0 = max(0, int(math.floor(corners[0].min())) - 2)
    y0 = max(0, int(math.floor(corners[1].min())) - 2)
    x1 = min(W, int(math.ceil(corners[0].max())) + 2)
    y1 = min(H, int(math.ceil(corners[1].max())) + 2)
    if x1 <= x0 or y1 <= y0:
        return None
    A = M[:2].copy()
    A[0, 2] -= x0
    A[1, 2] -= y0
    # sample at pixel centres: OpenCV maps dst integer coords; shift by half a pixel both sides
    A[:, 2] += A[:, :2] @ np.array([0.5, 0.5]) - np.array([0.5, 0.5])
    flags = cv2.INTER_CUBIC if mag / (w0 / w) > 1.3 else cv2.INTER_LINEAR
    warped = cv2.warpAffine(src, A, (x1 - x0, y1 - y0), flags=flags, borderMode=cv2.BORDER_CONSTANT,
                            borderValue=(0, 0, 0, 0))
    f = np.multiply(warped, np.float32(p.opacity / 255.0), dtype=np.float32)
    if flags == cv2.INTER_CUBIC:
        np.minimum(f[..., :3], f[..., 3:4], out=f[..., :3])
    _blend(dst[y0:y1, x0:x1], f, mode or p.blend)
    return x0, y0, x1, y1


def _fill_holes(acc: np.ndarray) -> np.ndarray:
    """Push-pull fill of uncovered pixels in a premultiplied buffer: edge colours are smeared
    outward (coarse-to-fine), so a whip that swings past a set's edge shows smeared set, never
    the flat background colour."""
    if float(acc[..., 3].min()) > 0.995:
        return acc
    levels = [acc]
    while min(levels[-1].shape[:2]) > 6:
        lv = levels[-1]
        levels.append(cv2.resize(lv, (max(1, lv.shape[1] // 2), max(1, lv.shape[0] // 2)), interpolation=cv2.INTER_AREA))

    def norm(x):
        a = x[..., 3:4]
        return np.where(a > 1e-4, x / np.maximum(a, 1e-4), 0.0).astype(np.float32)

    f = norm(levels[-1])
    for lv in reversed(levels[:-1]):
        up = cv2.resize(f, (lv.shape[1], lv.shape[0]), interpolation=cv2.INTER_LINEAR)
        f = norm(lv + up * (1.0 - lv[..., 3:4]))
    return f


def _low_res_pass(items, r, cam, W, H, scale):
    """Render items into a reduced-resolution premultiplied buffer, disc-blur with radius r
    (output px), and return (full-res region, x0, y0, x1, y1) or None."""
    ds = max(1.0, r / 2.5)
    gw, gh = max(2, int(round(W / ds))), max(2, int(round(H / ds)))
    gs_x, gs_y = gw / WIDTH, gh / HEIGHT
    buf = np.zeros((gh, gw, 4), np.float32)
    bx0, by0, bx1, by1 = gw, gh, 0, 0
    for p in items:
        M = world_to_screen(cam, p.z, 1.0)
        if M is None:
            continue
        M = _mat3(gs_x, 0, 0, 0, gs_y, 0) @ M
        bb = draw_sprite(buf, p, M, scale / ds, mode="normal" if p.blend == "multiply" else None)
        if bb:
            bx0, by0 = min(bx0, bb[0]), min(by0, bb[1])
            bx1, by1 = max(bx1, bb[2]), max(by1, bb[3])
    if bx1 <= bx0:
        return None
    rr = r * gw / W
    pad = int(math.ceil(rr)) + 2
    bx0, by0 = max(0, bx0 - pad), max(0, by0 - pad)
    bx1, by1 = min(gw, bx1 + pad), min(gh, by1 + pad)
    region = lens.disc_blur(np.ascontiguousarray(buf[by0:by1, bx0:bx1]), rr)
    fx0, fy0 = int(math.floor(bx0 * W / gw)), int(math.floor(by0 * H / gh))
    fx1, fy1 = min(W, int(math.ceil(bx1 * W / gw))), min(H, int(math.ceil(by1 * H / gh)))
    if (bx0, by0, bx1, by1) == (0, 0, gw, gh):
        up = cv2.resize(region, (W, H), interpolation=cv2.INTER_LINEAR)
        fx0, fy0, fx1, fy1 = 0, 0, W, H
    else:
        A = np.float32([[gw / W, 0, (gw / W - 1) * 0.5 + fx0 * gw / W - bx0],
                        [0, gh / H, (gh / H - 1) * 0.5 + fy0 * gh / H - by0]])
        up = cv2.warpAffine(region, A, (fx1 - fx0, fy1 - fy0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    np.clip(up, 0.0, None, out=up)
    np.minimum(up[..., 3:4], 1.0, out=up[..., 3:4])
    return up, fx0, fy0, fx1, fy1


def sprite_coc(p: Placed, cam, scale: float = 1.0, use_lens: bool = True) -> float:
    """Blur radius (output px) for one placed sprite: its coc_override, else the lens."""
    if p.coc_override is not None:
        return max(0.0, p.coc_override) * scale
    if not use_lens or cam.aperture <= 0:
        return 0.0
    return lens.coc_px(p.z, cam.zoom, cam.focus_z, cam.aperture) * scale


def compose_world(spec: FrameSpec, scale: float = 1.0, use_lens: bool = True) -> np.ndarray:
    """Composite everything except finish and captions. Returns float32 H x W x 3 in 0..1."""
    cam = spec.camera
    W, H = int(round(WIDTH * scale)), int(round(HEIGHT * scale))
    acc = np.zeros((H, W, 4), np.float32)  # premultiplied; background goes under at the end

    world = [p for p in spec.placed if not p.fixed]
    fixed = [p for p in spec.placed if p.fixed]
    world = sorted(world, key=lambda p: -p.z)  # stable

    # passes, back to front: ("group", bucket, items) | ("mul", bucket, [p]). A multiply sprite is
    # its own pass applied to the accumulator, so it darkens everything already behind it.
    passes: list[tuple[str, int, list[Placed]]] = []
    for p in world:
        b = lens.coc_bucket(sprite_coc(p, cam, scale, use_lens))
        kind = "mul" if p.blend == "multiply" else "group"
        if kind == "group" and passes and passes[-1][0] == "group" and passes[-1][1] == b:
            passes[-1][2].append(p)
        else:
            passes.append((kind, b, [p]))

    for kind, b, items in passes:
        if b == 0:
            for p in items:
                M = world_to_screen(cam, p.z, scale)
                if M is not None:
                    draw_sprite(acc, p, M, scale)
            continue
        res = _low_res_pass(items, lens.bucket_radius(b), cam, W, H, scale)
        if res is None:
            continue
        up, fx0, fy0, fx1, fy1 = res
        _blend(acc[fy0:fy1, fx0:fx1], up, "multiply" if kind == "mul" else "normal")

    mbx, mby = cam.motion_blur
    whipping = math.hypot(mbx, mby) * scale >= 1.0 or cam.zoom_blur > 0.002
    if whipping:
        acc = _fill_holes(acc)
    bg = np.asarray(spec.background, np.float32) / 255.0
    rgb = acc[..., :3] + bg * (1.0 - np.clip(acc[..., 3:4], 0.0, 1.0))
    if math.hypot(mbx, mby) * scale >= 1.0:
        rgb = directional_blur(rgb, mbx * scale, mby * scale)
    if cam.zoom_blur > 0.002:
        rgb = radial_blur(rgb, cam.zoom_blur)

    if fixed:
        acc4 = np.dstack([rgb, np.ones(rgb.shape[:2], np.float32)])
        for p in fixed:
            draw_sprite(acc4, p, None, scale)
        rgb = np.ascontiguousarray(acc4[..., :3])
    return np.ascontiguousarray(rgb, dtype=np.float32)


def screen_box(p: Placed, cam, scale: float = 1.0) -> tuple[float, float, float, float] | None:
    """On-screen bounding box (x0, y0, x1, y1) in output px of a placed sprite under a camera;
    use it to keep captions clear of faces and hands."""
    M = _mat3(scale, 0, 0, 0, scale, 0) if p.fixed else world_to_screen(cam, p.z, scale)
    if M is None:
        return None
    M = M @ sprite_matrix(p)
    h, w = p.sprite.rgba.shape[:2]
    c = M @ np.array([[0, w, 0, w], [0, 0, h, h], [1, 1, 1, 1]], dtype=np.float64)
    return float(c[0].min()), float(c[1].min()), float(c[0].max()), float(c[1].max())


def render_frame(spec: FrameSpec, scale: float = 1.0, finish: FinishParams | None = DEFAULT_FINISH,
                 caption_style: CaptionStyle | None = DEFAULT_CAPTION_STYLE, use_lens: bool = True) -> np.ndarray:
    """FrameSpec -> finished H x W x 3 uint8 RGB frame (1080 x 1920 at scale 1)."""
    img = compose_world(spec, scale, use_lens)
    if finish is not None and finish.enabled:
        img = apply_finish(img, spec.index, finish, scale)
    out = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    if caption_style is not None and spec.captions:
        burn_captions(out, spec.captions, spec.index, caption_style, scale)
    return out
