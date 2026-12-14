"""Shots and a timeline: the glue a film module uses to expose `total_frames` and `frame_spec(i)`.

    tl = Timeline(total_frames=285, captions=caps)
    tl.add(Shot(0, 75, scene_a, rig_a, background=SKY))
    tl.add(Shot(75, 135, scene_b, rig_b), enter=blur_whip("down"))   # whip straddles frame 75
    ...
    total_frames = tl.total_frames
    frame_spec = tl.frame_spec
    shots = tl.shot_ranges()          # encode.py writes one mp4 per shot (whips live inside them)

A scene is `scene(i) -> list[Placed]` (or `(list[Placed], background_rgb)`), or `scene(i, cam)` to
receive the frame's final camera; `i` is the GLOBAL frame index, so springs and schedules can be written against narration frames directly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from dataclasses import replace as _replace

from ..core import Caption, FrameSpec
from .camera import CameraRig
from .whip import Whip


def _wants_cam(fn) -> bool:
    """A scene may take (i) or (i, cam): with cam it gets the frame's FINAL camera (after whips and
    clamping), e.g. so a set can cull and pick its level of detail for what is actually on screen."""
    import inspect
    try:
        return len(inspect.signature(fn).parameters) >= 2
    except (TypeError, ValueError):
        return False


@dataclass
class Shot:
    start: int
    end: int  # exclusive
    scene: Callable[[int], object]
    camera: CameraRig | Callable[[int], object]
    background: tuple[int, int, int] = (0, 0, 0)
    name: str = ""
    caption_y: float | None = None          # fixed caption height for this shot (fraction of frame)
    keep_clear: object = None               # tags tuple, e.g. ("face", "hand"), or callable(i) -> [boxes px]


@dataclass
class Timeline:
    total_frames: int
    captions: list[Caption] = field(default_factory=list)

    def __post_init__(self):
        self.shots: list[Shot] = []
        self.whips: list[tuple[int, Whip]] = []
        self._cap_y: dict = {}

    def add(self, shot: Shot, enter: Whip | None = None) -> Shot:
        """Append a shot; `enter` is the whip from the previous shot into this one."""
        self.shots.append(shot)
        self.shots.sort(key=lambda s: s.start)
        if enter is not None:
            self.whips.append((shot.start, enter))
        return shot

    def shot_at(self, i: int) -> Shot:
        for s in self.shots:
            if s.start <= i < s.end:
                return s
        return self.shots[-1] if i >= self.shots[-1].end else self.shots[0]

    def shot_ranges(self) -> list[tuple[int, int]]:
        return [(s.start, min(s.end, self.total_frames)) for s in self.shots if s.start < self.total_frames]

    def _raw(self, i: int):
        s = self.shot_at(i)
        cam = s.camera.at(i) if hasattr(s.camera, "at") else s.camera(i)
        whipped = False
        for cut, w in self.whips:
            c2 = w.apply(i, cam, cut)
            whipped = whipped or c2 is not cam
            cam = c2
        bounds = getattr(s.camera, "bounds", None)
        if whipped and bounds is not None:
            # whips never show past the set: re-clamp the swung camera to the shot's set bounds
            from dataclasses import replace as rep
            from .camera import clamp_camera
            (bb, z, margin) = bounds
            x, y, zoom = clamp_camera(cam.x, cam.y, cam.zoom, cam.roll, bb, z, margin)
            cam = rep(cam, x=x, y=y, zoom=zoom)
        res = s.scene(i, cam) if _wants_cam(s.scene) else s.scene(i)
        bg = s.background
        if isinstance(res, tuple):
            placed, bg = res
        else:
            placed = res
        return s, list(placed), cam, bg

    def _boxes(self, shot: Shot, i: int):
        from .compose import screen_box
        if callable(shot.keep_clear):
            return list(shot.keep_clear(i))
        _, placed, cam, _ = self._raw(i)
        return [screen_box(p, cam) for p in placed if p.tag in shot.keep_clear]

    def _caption_y(self, c: Caption, shot: Shot) -> float | None:
        """Caption height for this chunk inside this shot: Caption.y > Shot.caption_y > auto-clear
        of the shot's keep_clear boxes (sampled at the chunk's start, middle and end) > style default."""
        if c.y is not None:
            return c.y
        if shot.caption_y is not None:
            return shot.caption_y
        if not shot.keep_clear:
            return None
        key = (c.start_frame, c.text, shot.start)
        if key not in self._cap_y:
            from .captions import clear_caption_y
            a, b = max(c.start_frame, shot.start), min(c.end_frame, shot.end) - 1
            boxes = []
            for f in sorted({a, (a + b) // 2, b}):
                boxes += self._boxes(shot, f)
            self._cap_y[key] = clear_caption_y(boxes, c.text)
        return self._cap_y[key]

    def frame_spec(self, i: int) -> FrameSpec:
        s, placed, cam, bg = self._raw(i)
        caps = []
        for c in self.captions:
            if c.start_frame <= i < c.end_frame:
                y = self._caption_y(c, s)
                caps.append(c if y == c.y else _replace(c, y=y))
        return FrameSpec(index=i, placed=placed, camera=cam, background=bg, captions=caps)
