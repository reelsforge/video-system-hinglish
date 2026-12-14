"""Proof pictures for sets_b (python -m toon.films.pet_rock.sets_b_proof [what] [sets]).

    what: target | layers | stage | all       sets: beach,store,xmas
Writes into films/pet-rock/out/sets_b/: <set>_target_vs_code.png, <set>_layers.png, tv_studio.png,
store_register_3x.png, xmas_box_spot_4x.png, and prints the measurements as JSON.
"""
from __future__ import annotations

import json
import sys
import time
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from toon.core import HEIGHT, WIDTH, Camera, FrameSpec, Placed, Sprite
from toon.draw import fit as F
from toon.draw import ink
from toon.draw.svg import Canvas
from toon.films.gen_test.sets_fit import _label, _paint_sprite
from toon.films.pet_rock import sets_b as sb

K, PW, PH, PCX, PCY = sb.K, sb.PW, sb.PH, sb.PCX, sb.PCY
OUT = sb.OUT


def finish_params():
    from toon.stage.finish import FinishParams
    return FinishParams(ink_soften_px=0.25, unsharp_amount=0.0, rim_amount=0.0, mottle_amount=0.006,
                        mottle_size_px=40.0, chroma_blur_px=0.0, saturation=1.0, warmth=0.0,
                        black_lift=(0.0, 0.0, 0.0), bloom_threshold=0.92, bloom_amount=0.06, vignette=0.08,
                        grain_amount=0.008, grain_size_px=1.2)


def rest_composite(set_name: str, scale: float = 2688 / 1920) -> np.ndarray:
    from toon.stage.compose import compose_world
    pl = sb.SET_FN[set_name](0.0, Camera(), rest=True)
    img = compose_world(FrameSpec(0, pl, Camera(), (255, 0, 255)), scale, use_lens=False)
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def target_vs_code(set_name: str) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    T = np.asarray(Image.open(sb.img_path(set_name)).convert("RGBA"))
    R = rest_composite(set_name)
    x0 = (PW - R.shape[1]) // 2
    Tc = np.ascontiguousarray(T[:, x0:x0 + R.shape[1]])
    Rc = np.dstack([R, np.full(R.shape[:2], 255, np.uint8)])
    m = F.measure(Tc, Rc)
    plain = F.render(sb.plain_fit(set_name), 1.0)[:, x0:x0 + R.shape[1]]
    mp = F.measure(Tc, np.ascontiguousarray(plain))
    dif = F.diff_image(m)
    panel = np.hstack([Tc[..., :3], np.full((PH, 12, 3), 255, np.uint8), R, np.full((PH, 12, 3), 255, np.uint8), dif])
    panel = cv2.resize(panel, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    bar = np.full((150, panel.shape[1], 3), 24, np.uint8)
    _label(bar, [f"{set_name}: painting | {len(sb.SPECS[set_name].layers)} code-drawn layers reassembled at rest (stage compositor) | difference",
                 f"layers vs painting: SSIM {m['ssim']:.3f}  ink precision {m['ink_precision']:.3f}  ink recall {m['ink_recall']:.3f}  "
                 f"mean colour error {m['mae_rgb']:.1f}/255 (dE {m['dE']:.2f})",
                 f"single-plate fit for reference: SSIM {mp['ssim']:.3f}  precision {mp['ink_precision']:.3f}  recall {mp['ink_recall']:.3f}"],
           (16, 40), 0.85)
    Image.fromarray(np.vstack([bar, panel])).save(OUT / f"{set_name}_target_vs_code.png", optimize=True)
    return {"layers": {k: round(v, 4) for k, v in m.items() if isinstance(v, float)},
            "plain": {k: round(v, 4) for k, v in mp.items() if isinstance(v, float)}}


def layers_sheet(set_name: str, win=(-560, -300, 2080, 3140), scale=0.15, cols=7):
    tiles = []
    for L in sorted(sb.SPECS[set_name].layers, key=lambda L: -L.z):
        meta = sb.layer_meta(set_name)[L.name]
        W_, H_ = int((win[2] - win[0]) * scale), int((win[3] - win[1]) * scale)
        yy, xx = np.mgrid[0:H_, 0:W_]
        chk = ((xx // 10 + yy // 10) % 2).astype(np.float32)
        t = np.dstack([0.72 + 0.1 * chk] * 3).astype(np.float32)
        if meta["groups"]:
            for g in meta["groups"]:
                _paint_sprite(t, sb.sprite(set_name, L.name, g), scale, win)
        else:
            hook = sb.ANIM.get((set_name, L.name), {})
            sp = sb.sprite(set_name, L.name)
            px, py = hook.get("pivot", (PCX, PCY))
            _paint_sprite(t, sp, scale, win, px - PCX, py - PCY)
        img = (t * 255).astype(np.uint8)
        cv2.rectangle(img, (int((0 - win[0]) * scale), int((0 - win[1]) * scale)),
                      (int((PW - win[0]) * scale), int((PH - win[1]) * scale)), (230, 30, 30), 1)
        info = meta["info"]
        extra = ""
        if "clones" in info:
            extra = f"marks {info['marks']} + clones {info['clones']}"
        elif info.get("completed_px"):
            extra = f"completed {int(info['completed_px']) / 1000:.0f}k px"
        _label(img, [f"{L.name}", f"z {L.z:g}", extra], (6, 18), 0.46)
        tiles.append(img)
    rows = []
    for i in range(0, len(tiles), cols):
        r = tiles[i:i + cols]
        while len(r) < cols:
            r.append(np.full_like(tiles[0], 30))
        rows.append(np.hstack([np.pad(x, ((3, 3), (3, 3), (0, 0)), constant_values=30) for x in r]))
    sheet = np.vstack(rows)
    bar = np.full((70, sheet.shape[1], 3), 24, np.uint8)
    _label(bar, [f"{set_name}: every layer alone at rest, far to near (red = the painting's frame; outside it = "
                 f"extension, under where nearer layers sat = completion)"], (10, 42), 0.62)
    Image.fromarray(np.vstack([bar, sheet])).save(OUT / f"{set_name}_layers.png", optimize=True)


@lru_cache(maxsize=None)
def placeholder_box(w_units: float, name: str = "ph_box") -> Sprite:
    """A plain grey carry box (front, side and top faces, inked), pivot at its bottom centre."""
    w = w_units
    h = 0.82 * w
    d = 0.28 * w
    cv = Canvas((-w / 2 - 4, -h - d * 0.6 - 4, w / 2 + d * 0.5 + 4, 4), scale=3.0, pad=4)
    front = np.array([(-w / 2, 0), (w / 2 - d * 0.2, 0), (w / 2 - d * 0.2, -h), (-w / 2, -h)])
    side = np.array([(w / 2 - d * 0.2, 0), (w / 2 + d * 0.5, -d * 0.35), (w / 2 + d * 0.5, -h - d * 0.35),
                     (w / 2 - d * 0.2, -h)])
    top = np.array([(-w / 2, -h), (w / 2 - d * 0.2, -h), (w / 2 + d * 0.5, -h - d * 0.35), (-w / 2 + d * 0.7, -h - d * 0.35)])
    for P, col in ((front, "#9c9c9c"), (side, "#7c7c7c"), (top, "#bdbdbd")):
        cv.fill(ink.path_d(P), col)
        cv.ink(ink.stroke(np.vstack([P, P[:1]]), 2.4, None, taper=(0, 0), wobble=0), 2.4, color="#1a1a1a")
    cv.fill(ink.path_d(np.asarray(ink.arc(0, -h * 0.55, w * 0.08, w * 0.08, 0, 360, 20))), "#2a2a2a")
    return cv.sprite(name, (0.0, 0.0))


@lru_cache(maxsize=None)
def placeholder_rock(w_units: float) -> Sprite:
    """A plain grey stone (stand-in for the film's rock prop), pivot at its contact point."""
    w, h = w_units, 0.5 * w_units
    cv = Canvas((-w / 2 - 6, -h - 6, w / 2 + 6, 6), scale=2.0, pad=4)
    C = np.asarray(ink.arc(0, -h / 2, w / 2, h / 2, 0, 360, 80))
    cv.fill(ink.path_d(C), "#a9a3a8")
    S = np.asarray(ink.arc(0, -h * 0.38, w * 0.45, h * 0.36, 10, 170, 40))
    cv.fill(ink.path_d(np.vstack([S, [[-w * 0.45, -h * 0.38]]])), "#8b8590")
    cv.ink(ink.stroke(np.vstack([C, C[:1]]), 3.0, None, taper=(0, 0), wobble=0), 3.0, color="#1c1418")
    return cv.sprite("ph_rock", (0.0, 0.0))


def stage_frame(placed, cam: Camera, bg) -> np.ndarray:
    from toon.stage.compose import render_frame
    return render_frame(FrameSpec(0, placed, cam, bg), 1.0, finish_params(), None)


def zoom_proofs():
    OUT.mkdir(parents=True, exist_ok=True)
    out = {}
    # store: the register at 3x, a grey box standing on the counter line beside it
    A = sb.ANCHORS["store"]
    r = A["register"]
    cam = sb.clamp("store", Camera(x=r["x"] - 60, y=r["y"] + 10, zoom=3.0, focus_z=15.0, aperture=0.6), 8.0)
    a, b = A["counter_top_left"], A["counter_top_right"]
    bx = b["x"] - 40
    pl = sb.store(1.0, cam, drawer=0.0, keys=0.0)
    pl.append(Placed(placeholder_box(b["box_w_units"]), bx, b["y"], b["z"], tag="ph"))
    img = np.ascontiguousarray(stage_frame(pl, cam, sb.STAGE_BG["store"]))
    _label(img, ["store: register at zoom 3 (focus z 15), grey box on the counter line",
                 f"cam x {cam.x:.0f} y {cam.y:.0f}"], (20, 48), 1.0)
    Image.fromarray(img).save(OUT / "store_register_3x.png", optimize=True)
    out["store_cam"] = [cam.x, cam.y, cam.zoom]
    # xmas: the box spot at 4x, the grey box on the carpet, foreground tree pieces soft in front
    s = sb.ANCHORS["xmas"]["box_spot"]
    cam = sb.clamp("xmas", Camera(x=s["x"] + 60, y=s["y"] - 150, zoom=4.0, focus_z=0.0, aperture=0.8), 8.0)
    pl = sb.xmas(1.3, cam, fg_zoom=4.0, fg_at=(cam.x, cam.y))
    pl.append(Placed(placeholder_box(s["box_w_units"]), s["x"], s["y"], s["z"], tag="ph"))
    img = np.ascontiguousarray(stage_frame(pl, cam, sb.STAGE_BG["xmas"]))
    _label(img, ["xmas: box spot at zoom 4, focus on the box (z 0), a 300-unit grey box", f"cam x {cam.x:.0f} y {cam.y:.0f}"], (20, 48), 1.0)
    Image.fromarray(img).save(OUT / "xmas_box_spot_4x.png", optimize=True)
    out["xmas_cam"] = [cam.x, cam.y, cam.zoom]
    # TV studio as framed (the bust would stand in front)
    cam = Camera(zoom=1.0, focus_z=0.0, aperture=0.3)
    img = np.ascontiguousarray(stage_frame(sb.tv_studio(0.6, cam), cam, sb.STAGE_BG["tv"]))
    Image.fromarray(img).save(OUT / "tv_studio.png", optimize=True)
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    sets = sys.argv[2].split(",") if len(sys.argv) > 2 else ["beach", "store", "xmas"]
    res = {}
    for S in sets:
        t0 = time.perf_counter()
        if what in ("all", "target"):
            res[S] = target_vs_code(S)
            print(S, json.dumps(res[S]))
        if what in ("all", "layers"):
            layers_sheet(S)
        print(S, what, f"{time.perf_counter() - t0:.1f}s", flush=True)
    if what in ("all", "stage"):
        print(zoom_proofs())
