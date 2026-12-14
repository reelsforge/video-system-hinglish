"""sets_b_test (13.5 s, 24 fps): the four sets of sets_b in motion.

    PYTHONPATH=. uv run python -m toon.stage.render toon.films.pet_rock.sets_b_test --workers 3   (from toon/)

  0-36     TV studio (1.5 s): spot cones drifting, slow push
  36-132   location blur-whip into the beach: surf, cloud, shimmer; push toward the hero stone spot (grey stand-in
           rock at ANCHORS beach.hero_stone) with shallow focus
  132-228  the store: truck along the counter toward the register; the drawer fires twice (keys + flag jump);
           shelf column 2 empties box by box
  228-324  Christmas morning: lights twinkling, fire, snow; rack focus from the foreground bauble to the box
           spot (grey 300-unit box), slow push
"""
from __future__ import annotations

import math
from dataclasses import replace

from toon.core import Camera, FrameSpec, Placed
from toon.stage import blur_whip, set_fps
from toon.stage.finish import FinishParams
from toon.films.pet_rock import sets_b as sb
from toon.films.pet_rock import sets_b_proof as pf

fps = set_fps(24)
out_path = sb.OUT / "sets_b_test.mp4"
CUTS = (0, 36, 132, 228, 324)
total_frames = CUTS[-1]
shots = [(CUTS[i], CUTS[i + 1]) for i in range(4)]
finish = pf.finish_params()
WHIP_BEACH = blur_whip("right", frames=6, location=True)
WHIP_STORE = blur_whip("left", frames=5, location=True)
WHIP_XMAS = blur_whip("up", frames=5, location=True)


def _ease(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def _lerp(a, b, u):
    return a + (b - a) * u


def cam_tv(i):
    u = i / 36.0
    return Camera(x=0.0, y=-40.0 + 30 * u, zoom=1.0 + 0.06 * u, focus_z=0.0, aperture=0.3)


def cam_beach(i):
    h = sb.ANCHORS["beach"]["hero_stone"]
    u = _ease((i - 44) / 80.0)
    zoom = _lerp(1.0, 2.1, u)
    x = _lerp(0.0, h["x"], u)
    y = _lerp(0.0, h["y"] - 120.0, u)
    focus = _lerp(300.0, 0.0, _ease((i - 50) / 50.0))
    cam = Camera(x=x, y=y, zoom=zoom, focus_z=focus, aperture=_lerp(0.4, 1.5, u))
    return sb.clamp("beach", cam, 6.0)


def cam_store(i):
    a, r = sb.ANCHORS["store"]["counter_top_left"], sb.ANCHORS["store"]["register"]
    u = _ease((i - 134) / 92.0)
    x = _lerp(a["x"] + 260.0, r["x"] - 120.0, u)
    cam = Camera(x=x, y=a["y"] - 330.0, zoom=1.6, focus_z=_lerp(10.0, 15.0, u), aperture=0.7)
    return sb.clamp("store", cam, 6.0)


def cam_xmas(i):
    s = sb.ANCHORS["xmas"]["box_spot"]
    u = (i - 228) / 96.0
    zoom = _lerp(2.2, 2.8, _ease(u))
    focus = _lerp(-380.0, 0.0, _ease((i - 246) / 30.0))
    cam = Camera(x=s["x"] + 20.0, y=s["y"] - 230.0, zoom=zoom, focus_z=focus, aperture=1.2)
    return sb.clamp("xmas", cam, 6.0)


def _pulse(i, at, up=3, hold=6, down=8):
    k = i - at
    if k < 0 or k > up + hold + down:
        return 0.0
    if k < up:
        return k / up
    if k < up + hold:
        return 1.0
    return 1.0 - (k - up - hold) / down


def frame_spec(i: int) -> FrameSpec:
    t = i / fps
    if i < CUTS[1]:
        cam = WHIP_BEACH.apply(i, cam_tv(i), CUTS[1])
        pl = sb.tv_studio(t, cam)
        bust = pf.placeholder_box(330.0, "ph_bust")
        b = sb.ANCHORS["tv"]["bust"]
        pl.append(Placed(bust, b["x"], b["y"] + 30, b["z"], tag="ph"))
        return FrameSpec(i, pl, cam, sb.STAGE_BG["tv"])
    if i < CUTS[2]:
        cam = WHIP_STORE.apply(i, WHIP_BEACH.apply(i, cam_beach(i), CUTS[1]), CUTS[2])
        pl = sb.beach(t, cam)
        h = sb.ANCHORS["beach"]["hero_stone"]
        pl.append(Placed(pf.placeholder_rock(420.0), h["x"], h["y"], h["z"], scale_x=h["scale"],
                         scale_y=h["scale"], tag="ph"))
        return FrameSpec(i, pl, cam, sb.STAGE_BG["beach"])
    if i < CUTS[3]:
        cam = WHIP_XMAS.apply(i, WHIP_STORE.apply(i, cam_store(i), CUTS[2]), CUTS[3])
        drawer = max(_pulse(i, 150), _pulse(i, 190))
        keys = max(_pulse(i, 148, 2, 3, 5), _pulse(i, 188, 2, 3, 5))
        hidden = {r * 6 + 2 for r in range(5) if i >= 160 + 12 * r}
        pl = sb.store(t, cam, drawer=drawer, keys=keys, shelf_boxes=hidden)
        return FrameSpec(i, pl, cam, sb.STAGE_BG["store"])
    cam = WHIP_XMAS.apply(i, cam_xmas(i), CUTS[3])
    key = cam_xmas(276)
    pl = sb.xmas(t, cam, fg_zoom=key.zoom, fg_at=(key.x, key.y))
    s = sb.ANCHORS["xmas"]["box_spot"]
    pl.append(Placed(pf.placeholder_box(s["box_w_units"]), s["x"], s["y"], s["z"], tag="ph"))
    return FrameSpec(i, pl, cam, sb.STAGE_BG["xmas"])


def prewarm():
    sb.prewarm()
    pf.placeholder_box(330.0, "ph_bust")
    pf.placeholder_rock(420.0)
    pf.placeholder_box(sb.ANCHORS["xmas"]["box_spot"]["box_w_units"])
    for a, b in shots:
        frame_spec(a)
