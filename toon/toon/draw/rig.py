"""Jointed cut-out rig: parts with pivots hung on parent joints; a pose flattens to Placed sprites.

    bones = [Bone("hips", None, (0, 0), "hips"), Bone("torso", "hips", (0, -20), "torso"), ...]
    rig = Rig(bones, sprites)                      # sprites: key -> toon.core.Sprite
    placed = rig.place(angles={"torso": -4}, root=(x, y), swap={"head": "head_grin"})

Conventions
* Every part sprite is drawn so its own +y axis points "down the limb" from its pivot.
* A bone's `offset` is where its joint sits in the parent's local frame (design units, before
  rotation). Angles are degrees, clockwise on screen, local to the parent.
* `order` sets draw order inside the rig (low first). All parts share the rig's z, plus each
  bone's small `dz`, so staging can still blur or parallax the figure as one layer.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from toon.core import Placed, Sprite


@dataclass
class Bone:
    name: str
    parent: str | None
    offset: tuple[float, float]
    sprite: str | None  # default sprite key (None = invisible joint)
    order: int = 0
    dz: float = 0.0
    scale: float = 1.0  # extra size for this part and everything hung on it (caricature heads, big hands)


def rot(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def dir_angle(v) -> float:
    """Rotation (deg, clockwise) that turns a part drawn pointing down (+y) to point along v."""
    return math.degrees(math.atan2(-v[0], v[1]))


def ik2(a, target, l1: float, l2: float, bend: int = 1) -> tuple[float, float, np.ndarray]:
    """Two-bone IK. Returns world rotations of bone 1 and bone 2 (for down-pointing parts) and the
    middle joint position. bend=+1 / -1 picks which side the elbow / knee goes."""
    a = np.asarray(a, float)
    t = np.asarray(target, float)
    d = t - a
    L = float(np.linalg.norm(d))
    L = min(max(L, abs(l1 - l2) + 1e-3), l1 + l2 - 1e-3)
    cos_a = (l1 * l1 + L * L - l2 * l2) / (2 * l1 * L)
    ang = math.acos(max(-1.0, min(1.0, cos_a)))
    base = math.atan2(d[1], d[0])
    e_ang = base + bend * ang
    elbow = a + l1 * np.array([math.cos(e_ang), math.sin(e_ang)])
    end = a + d / max(np.linalg.norm(d), 1e-6) * L
    return dir_angle(elbow - a), dir_angle(end - elbow), elbow


class Rig:
    def __init__(self, bones: list[Bone], sprites: dict[str, Sprite], scale: float = 1.0):
        self.bones = {b.name: b for b in bones}
        self.order = [b.name for b in bones]
        self.sprites = sprites
        self.scale = scale

    def solve(self, angles: dict[str, float] | None = None, root=(0.0, 0.0), world: dict[str, float] | None = None,
              offsets: dict[str, tuple] | None = None) -> dict[str, tuple[np.ndarray, float]]:
        """Forward kinematics. `world` forces a bone's world rotation (used after IK).
        `offsets` adds to a bone's joint offset (shrugs, breathing)."""
        angles = angles or {}
        world = world or {}
        offsets = offsets or {}
        out: dict[str, tuple[np.ndarray, float]] = {}
        self._scales: dict[str, float] = {}

        def go(name):
            if name in out:
                return out[name]
            b = self.bones[name]
            off = np.asarray(b.offset, float) + np.asarray(offsets.get(name, (0.0, 0.0)), float)
            if b.parent is None:
                pos = np.asarray(root, float) + off * self.scale
                ang = angles.get(name, 0.0)
                self._scales[name] = b.scale
            else:
                ppos, pang = go(b.parent)
                ps = self._scales[b.parent]
                pos = ppos + rot(pang) @ (off * self.scale * ps)
                ang = pang + angles.get(name, 0.0)
                self._scales[name] = ps * b.scale
            if name in world:
                ang = world[name]
            out[name] = (pos, ang)
            return out[name]

        for n in self.order:
            go(n)
        return out

    def part_scale(self, name: str) -> float:
        return self.scale * getattr(self, "_scales", {}).get(name, self.bones[name].scale)

    def place(self, solved: dict[str, tuple[np.ndarray, float]], z: float = 0.0, swap: dict[str, str] | None = None,
              hide: set[str] | None = None, flip: bool = False, extra: list[tuple[int, Placed]] | None = None,
              tag: str = "lead", sx: dict[str, float] | None = None, sy: dict[str, float] | None = None
              ) -> list[Placed]:
        swap = swap or {}
        hide = hide or set()
        sx = sx or {}
        sy = sy or {}
        items: list[tuple[int, Placed]] = []
        for n in self.order:
            b = self.bones[n]
            key = swap.get(n, b.sprite)
            if key is None or n in hide:
                continue
            pos, ang = solved[n]
            k = self.part_scale(n)
            items.append((b.order, Placed(self.sprites[key], float(pos[0]), float(pos[1]), z + b.dz, rotation=ang,
                                          scale_x=k * sx.get(n, 1.0) * (-1 if flip else 1),
                                          scale_y=k * sy.get(n, 1.0), tag=tag)))
        if extra:
            items += extra
        items.sort(key=lambda t: t[0])
        return [p for _, p in items]


# ============================================================================ preview (testing only)

def preview(placed: list[Placed], size=(1080, 1920), center=(0.0, 0.0), zoom: float = 1.0,
            bg=(31, 79, 184)) -> np.ndarray:
    """Tiny compositor for checking poses: affine-paste each sprite onto a flat colour, no finish.
    Staging owns the real compositor; this ignores depth, blur and blend modes."""
    W, H = size
    out = np.zeros((H, W, 3), np.float32)
    out[:] = np.asarray(bg, np.float32) / 255.0
    items = sorted(enumerate(placed), key=lambda t: (-t[1].z, t[0]))
    for _, p in items:
        s = p.sprite
        k = 1.0 / s.px_per_unit
        R = rot(p.rotation) @ np.diag([p.scale_x * k, p.scale_y * k])
        # screen = zoom * (R @ (q - pivot) + pos - center) + (W/2, H/2)
        M = zoom * R
        t = zoom * (np.array([p.x, p.y]) - np.asarray(center) - R @ np.asarray(s.pivot)) + np.array([W / 2, H / 2])
        A = np.hstack([M, t[:, None]]).astype(np.float32)
        rgba = s.rgba.astype(np.float32) / 255.0
        prem = rgba.copy()
        prem[..., :3] *= prem[..., 3:4]
        f = math.sqrt(abs(np.linalg.det(M)))
        if f < 0.6:  # pre-shrink so the warp does not alias
            g = f / 0.9
            prem = cv2.resize(prem, None, fx=g, fy=g, interpolation=cv2.INTER_AREA)
            M = M / g
            t = zoom * (np.array([p.x, p.y]) - np.asarray(center)) + np.array([W / 2, H / 2]) - M @ (np.asarray(s.pivot) * g)
            A = np.hstack([M, t[:, None]]).astype(np.float32)
        interp = cv2.INTER_LINEAR
        warped = cv2.warpAffine(prem, A, (W, H), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        a = warped[..., 3:4] * p.opacity
        out = out * (1 - a) + warped[..., :3] * p.opacity
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)
