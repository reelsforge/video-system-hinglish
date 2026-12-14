"""Shared contract between the drawing side (toon.draw, toon.films) and the staging side (toon.stage).

The drawing side produces Sprites (raster parts with a pivot) and, per frame, a flat list of
Placed sprites in world space plus a Camera. The staging side turns that into a finished frame:
camera transform with parallax, depth-of-field blur, whip blur, the old-cartoon finish, captions.

Units
-----
* Design unit: 1 unit = 1 output pixel at a camera zoom of 1.0 on the subject plane (z = 0),
  for a 1080 x 1920 frame. World x grows right, world y grows down.
* Depth z: 0 is the subject plane. Positive z is farther from the camera (backgrounds, sky),
  negative z is nearer (foreground objects). Staging applies perspective so far layers move
  and scale less than near layers when the camera moves or zooms (parallax).
* Draw order: larger z is drawn first. Within the same z, list order is draw order.

Do not change these dataclasses without telling the director; both sides depend on them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FPS = 24  # default; the reference Shorts are all 24 fps. A film may override it.
WIDTH = 1080
HEIGHT = 1920


@dataclass
class Sprite:
    """One rasterised cut-out part (a head, an arm, a set layer)."""

    name: str
    rgba: np.ndarray  # H x W x 4, uint8, straight (non-premultiplied) alpha
    pivot: tuple[float, float]  # joint/anchor position in sprite pixels (x, y)
    px_per_unit: float = 2.0  # sprite pixels per design unit (2.0 = drawn at 2x)


@dataclass
class Placed:
    """A sprite posed in the world for one frame. The rig flattens its joint hierarchy into these."""

    sprite: Sprite
    x: float  # world position of the sprite's pivot
    y: float
    z: float = 0.0  # depth; see module docstring
    rotation: float = 0.0  # degrees, clockwise on screen, about the pivot
    scale_x: float = 1.0  # negative flips horizontally
    scale_y: float = 1.0
    opacity: float = 1.0
    blend: str = "normal"  # "normal" | "add" (light shafts, glints) | "multiply" (shadows)
    fixed: bool = False  # True = ignore camera (screen-space overlay such as a vignette card)
    tag: str = ""  # free label, e.g. "lead", "set", "prop" (used for debugging and focus picking)
    coc_override: float | None = None  # hand-set blur radius in px for this layer; None = use the lens


@dataclass
class Camera:
    """Where the lens is for one frame."""

    x: float = 0.0  # world point at the centre of the frame, on the subject plane
    y: float = 0.0
    zoom: float = 1.0  # 1.0 = 1 design unit per output pixel on the subject plane
    roll: float = 0.0  # degrees
    focus_z: float = 0.0  # depth that is perfectly sharp
    aperture: float = 0.0  # 0 = everything sharp; larger = shallower depth of field
    shake: tuple[float, float] = (0.0, 0.0)  # extra screen-space offset in pixels (handheld, impacts)
    pan_offset: tuple[float, float] = (0.0, 0.0)  # screen-space counter-pan in pixels (orbit), separate from shake
    motion_blur: tuple[float, float] = (0.0, 0.0)  # screen-space blur vector in pixels for this frame (whips)
    zoom_blur: float = 0.0  # radial blur strength for zoom-whips, 0 = none


@dataclass
class Caption:
    """One caption chunk, already timed to the narration."""

    text: str
    start_frame: int
    end_frame: int  # exclusive
    y: float | None = None  # vertical centre as a fraction of frame height; None = the style default (0.80)


@dataclass
class FrameSpec:
    """Everything staging needs to produce one finished frame."""

    index: int
    placed: list[Placed]
    camera: Camera
    background: tuple[int, int, int] = (0, 0, 0)  # colour behind everything
    captions: list[Caption] = field(default_factory=list)
