"""Staging: camera, lens, whips, finish, captions, encode. See compose.render_frame and encode.render_film."""
from .anim import BlinkScheduler, breathe, ease, shake, snap_spring, spring_step, sway, tremble
from .camera import CameraRig, clamp_camera
from .captions import CaptionStyle
from .compose import compose_world, render_frame
from .finish import FinishParams
from .shots import Shot, Timeline
from .whip import blur_whip, zoom_through, zoom_whip
from .anim import PoseTrack, hold_tremble
from .timebase import fps, set_fps

__all__ = ["BlinkScheduler", "breathe", "ease", "shake", "snap_spring", "spring_step", "sway", "tremble",
           "CameraRig", "clamp_camera", "CaptionStyle", "compose_world", "render_frame", "FinishParams",
           "Shot", "Timeline", "blur_whip", "zoom_whip", "zoom_through", "PoseTrack",
           "hold_tremble", "fps", "set_fps"]
