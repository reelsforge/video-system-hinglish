"""Staging demo at 24 fps: placeholder art, every camera/lens/whip/light/finish/caption feature, ~9.4 s.

Shots (hung on the fake word timings):
  S1 "He waits at the edge of the world."  ECU, set blurred -> fast ease-out pull to wide; set sharpens
  -- blur-whip down (location whip) --
  S2 "Down on the boards, the rope holds." low insert; drift; focus pull near rope knot -> far crate
  -- zoom-whip in --
  S3 "Experts swore it would fall."        medium; push-in with orbit parallax (window slides behind head)
  -- zoom-through into the bright window, emerging from it --
  S4 "Then the ground shakes!"             backlit close-up with rim light; on "shakes!" the head snaps
                                            to shock (PoseTrack), 1-frame punch-in + impact shake, then
                                            a trembling hold under a slow log-rate push
"""
from __future__ import annotations

from pathlib import Path

from toon.core import Camera, Placed
from toon.stage import (BlinkScheduler, CameraRig, PoseTrack, Shot, Timeline, blur_whip, breathe, hold_tremble,
                        set_fps, sway, zoom_through, zoom_whip)
from toon.stage import light
from toon.stage.timing import captions_from_words, load_timings, shot_bounds

from . import art

fps = set_fps(24)  # per-film frame rate; set BEFORE any seconds -> frames conversion

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]  # video-system/
out_path = ROOT / "films" / "whale-test" / "out" / "stage_demo.mp4"
audio = HERE / f"demo_sfx_{fps}.wav"

words = load_timings(HERE / "timings.json")
bounds = shot_bounds(words, [0, 8, 15, 20], lead_frames=2, tail_s=0.8)
(S1, S2, S3, S4) = bounds
total_frames = S4[1]
SHAKES = words[23].f0  # "shakes!"
GLINT = S2[0] + 30     # gold boss on the crate glints once the focus has landed on it

SKY_BG = art.SKY_TOP
CH = 0.65            # character scale
NECK = (40.0, 520.0)  # world position of the lead's neck
WINDOW = (-83.0, -330.0)  # centre of the arched window, on the wall plane (z=500)
SET_BOUNDS = ((-2250, -3200, 2250, 2440), 150.0)  # floor layer extents at z=150
blinks = BlinkScheduler(seed=4, mean_gap_s=2.2)

heads = PoseTrack("neutral")
heads.key(SHAKES, "shock", rot=-9.0, dy=-38.0, sx=1.06, sy=1.06, squash=0.05)


def world(i: int) -> list[Placed]:
    t = i / fps
    hp = heads.at(i)
    expr = hp.name if hp.name != "neutral" else ("blink" if blinks.closed(i) else "neutral")
    tdx, tdy, trot = hold_tremble(i, SHAKES + 3, total_frames + 10, amp=2.5, seed=3)
    idle_rot = sway(i, 0.25, 2.0, seed=2) if hp.name == "neutral" else 0.0
    br = breathe(i, period_s=3.0)
    head = Placed(art.head(expr), NECK[0] + tdx, NECK[1] + 8 - 6 * br + (hp.dy + tdy) * CH, z=-6,
                  rotation=hp.rot + idle_rot + trot, scale_x=hp.sx * CH, scale_y=hp.sy * CH, tag="face")
    body = Placed(art.body(), NECK[0], NECK[1], z=0, scale_x=CH, scale_y=CH * (1 + 0.012 * br),
                  rotation=0.6 * sway(i, 0.18, 1.0, seed=8), tag="lead")
    backlit = i >= S4[0] - 6  # the window is behind him in the last shot: rim light from upper left
    out = [
        Placed(art.sky(), 0, -300, z=5000, tag="set"),
        Placed(art.cloud(), -900 + 55 * t, -760, z=2600, tag="set"),
        Placed(art.cloud(), 1100 + 40 * t, -1150, z=3200, scale_x=-0.8, scale_y=0.8, tag="set"),
        Placed(art.hills(), 0, 60, z=1600, tag="set"),
        Placed(art.crate(), 715, 580, z=700, tag="prop"),
        Placed(art.wall(), -500, 720, z=500, tag="set"),
        Placed(light.light_shaft(width=300, length=2600, spread=2.0), WINDOW[0] - 20, WINDOW[1] - 60, z=300,
               rotation=-28 + light.shaft_drift(i), blend="add", opacity=light.shaft_opacity(i), tag="light"),
        Placed(art.floor(), 0, 700, z=150, tag="set"),
        Placed(art.shadow(), NECK[0] + 120, 1180, z=140, scale_x=1.1, blend="multiply", tag="shadow"),
        body,
    ]
    out += light.dust_motes(i, box=(-420, -700, 520, 1100), z=260, n=30, seed=2, shaft_angle_deg=28)
    if backlit:
        out += light.rim_light_placed(body, direction=(-1, -0.6))
    out.append(head)
    if backlit:
        out += light.rim_light_placed(head, direction=(-1, -0.6))
    out += [
        Placed(art.knot(), 1120, 1560, z=-280, scale_x=1.8, scale_y=1.8, tag="prop"),
        Placed(art.post(), -470, -1700, z=-420, tag="set"),
    ]
    out += light.glint(i, GLINT, 715, 580 - 180, z=690, size_px=80)
    for p in out:
        if p.tag == "mote":
            p.coc_override = 3.0  # motes are always a little soft, whatever the focus
    return out


def scene(i: int):
    return world(i), SKY_BG


# ---------------------------------------------------------------- cameras
FACE = (60.0, 300.0)  # between the eyes and the nose

r1 = CameraRig(Camera(x=FACE[0] + 20, y=FACE[1], zoom=5.0, focus_z=-6, aperture=1.0), seed=1)
r1.push_in(S1[0], S1[0] + 8, by=1.03)                                         # tiny creep before the pull
r1.pull_out(S1[0] + 6, S1[1] - 1, zoom=0.5, x=-120, y=420)                    # hard ease-out (out5)
r1.set_aperture(S1[0] + 6, S1[1], 2.0)                                        # keep a little softness on the wide
r1.clamp_to(*SET_BOUNDS)

r2 = CameraRig(Camera(x=930, y=860, zoom=1.5, focus_z=-280, aperture=3.0), seed=2)
r2.drift(S2[0], S2[1], dx=-120, dy=-20, by=1.06, ease_name="linear")        # low drift along the boards
r2.focus_pull(S2[0] + 12, S2[0] + 28, to_z=700)                              # rope knot -> far crate
r2.push_rate(S2[0] + 20, S2[1], per_second=0.10)                             # overlapping slow push (stacks)
r2.clamp_to(*SET_BOUNDS)

r3 = CameraRig(Camera(x=40, y=640, zoom=1.35, focus_z=-6, aperture=1.6), seed=3)
r3.push_in(S3[0], S3[1], by=1.8, x=50, y=380)                                 # constant log-rate push
r3.orbit(S3[0], S3[1], amount=-260, pivot_z=0, roll=-1.5)
r3.clamp_to(*SET_BOUNDS)

r4 = CameraRig(Camera(x=10, y=330, zoom=3.0, focus_z=-6, aperture=1.0), seed=4)
r4.push_rate(S4[0], S4[1], per_second=0.12)                                   # slow push under everything
r4.punch_in(SHAKES, by=1.4, frames=1, at=(50, 380))                           # 1-frame snap, settles, no overshoot
r4.impact_shake(SHAKES, amp=26)
r4.clamp_to(*SET_BOUNDS)

timeline = Timeline(total_frames=total_frames,
                    captions=captions_from_words(words, end_frame=total_frames))
timeline.add(Shot(*S1, scene, r1, name="ecu-pull-out"))
timeline.add(Shot(*S2, scene, r2, name="insert-focus-pull"), enter=blur_whip("down", frames=5, location=True))
timeline.add(Shot(*S3, scene, r3, name="push-orbit", keep_clear=("face",)), enter=zoom_whip("in", frames=5))
timeline.add(Shot(*S4, scene, r4, name="punch-shake", keep_clear=("face",)),
             enter=zoom_through(WINDOW, z=500, in_point=WINDOW, z_in=500, frames_out=6, frames_in=6))

shots = timeline.shot_ranges()
frame_spec = timeline.frame_spec


def prewarm():
    for expr in ("neutral", "blink", "shock"):
        art.head(expr)
    for fn in (art.body, art.sky, art.cloud, art.hills, art.wall, art.floor, art.post, art.knot, art.crate, art.shadow):
        fn()


if not audio.exists():
    from . import sfx
    sfx.build(audio, total_frames, whips=[S2[0], S3[0], S4[0]], impacts=[SHAKES], fps=fps)
