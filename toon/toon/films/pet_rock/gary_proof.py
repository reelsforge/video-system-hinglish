"""Proof sheets and measurements for Gary (bust and figure).

    PYTHONPATH=. uv run python -m toon.films.pet_rock.gary_proof [measure|sheets|all]     (from toon/)

Writes films/pet-rock/out/gary/: target_vs_code.png, mix_sheet.png, figure_poses.png, metrics.json,
diff_<expr>.png; the video is rendered with toon.stage.render on toon.films.pet_rock.gary_test.
"""
from __future__ import annotations

import json
import math
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from toon.draw import fit as F
from toon.draw.svg import Canvas
from toon.films.pet_rock import gary as G

OUT = G.OUTDIR
COBALT = (31, 79, 184)


def compose(expr: str = "tired", state=None, moves=None, frame_of: str | None = None, box=None,
            px_per_src: float = 1.0, stretch: float = 1.0) -> np.ndarray:
    """The bust drawn straight from the records (vector, no sprites) in source px of `frame_of`'s drawing
    (default: master px). box = (x0, y0, x1, y1) master px (default: the original card)."""
    parts, _ = G._resolve(expr, state, moves, 0.0)
    x0, y0, x1, y1 = box or (0, 0, G.W_SRC, G.H_SRC)
    cv = Canvas((x0, y0, x1, y1), scale=px_per_src, pad=0)
    inv = ""
    if frame_of and frame_of != G.MASTER:      # master px -> that drawing's px
        A = np.vstack([G.registration(frame_of), [0, 0, 1]])
        M = np.linalg.inv(A)
        inv = f"matrix({M[0,0]:.6f},{M[1,0]:.6f},{M[0,1]:.6f},{M[1,1]:.6f},{M[0,2]:.4f},{M[1,2]:.4f})"
    with cv.group(inv):
        for p in G.PARTS:
            e, mv, piv = parts[p]
            g = G.fitted(G.owner(e, p)).select({p})
            tf = []
            if mv[0] or mv[1]:
                tf.append(f"translate({mv[0] * G.PPU_SRC:.3f},{mv[1] * G.PPU_SRC:.3f})")
            if mv[2]:
                tf.append(f"rotate({mv[2]:.3f},{piv[0]:.2f},{piv[1]:.2f})")
            if p == "mouth" and stretch != 1.0:
                gy = G.GPIV["mouth"][1]
                tf.append(f"translate(0,{gy:.2f}) scale(1,{stretch:.4f}) translate(0,{-gy:.2f})")
            with cv.group(" ".join(tf)):
                F.draw(cv, g, True)
    return cv.render()


def _on(rgba, bg=COBALT):
    a = rgba[..., 3:4] / 255.0
    return (rgba[..., :3] * a + np.asarray(bg) * (1 - a)).astype(np.uint8)


def _font(size):
    from toon.fonts import truetype
    try:
        return truetype("plain_bold", size)
    except (OSError, RuntimeError):
        return ImageFont.load_default()


def _label(img, text, xy=(16, 12), size=34):
    d = ImageDraw.Draw(img)
    d.text((xy[0] + 2, xy[1] + 2), text, font=_font(size), fill=(0, 0, 0))
    d.text(xy, text, font=_font(size), fill=(255, 255, 255))


def measure_busts():
    out = {}
    imgs = {}
    for e in G.EXPRESSIONS:
        t = time.perf_counter()
        img = compose(e, frame_of=e)
        T = G.target(e)
        m = F.measure(T, img)
        half = lambda x: cv2.resize(x, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)  # noqa: E731
        mh = F.measure(half(T), half(img))
        out[e] = {"ink_precision": round(m["ink_precision"], 4), "ink_recall": round(m["ink_recall"], 4),
                  "ssim": round(m["ssim"], 4), "ssim_figure": round(m["ssim_figure"], 4),
                  "ssim_half": round(mh["ssim"], 4), "dE": round(m["dE"], 2), "mae_rgb": round(m["mae_rgb"], 2),
                  "records": G.fitted(e).counts(), "shared_with_master": G.fitted(e).meta.get("shared_with_master", []),
                  "seconds": round(time.perf_counter() - t, 1)}
        Image.fromarray(F.diff_image(m)).save(OUT / f"diff_{e}.png")
        imgs[e] = img
        print(e, {k: v for k, v in out[e].items() if k not in ("records",)}, flush=True)
    return out, imgs


def sheet_target_vs_code(imgs):
    s = 0.5
    w, h = int(G.W_SRC * s), int(G.H_SRC * s)
    card = Image.new("RGB", (4 * (2 * w + 30) + 10, h + 80), (12, 22, 60))
    for i, e in enumerate(G.EXPRESSIONS):
        a = Image.fromarray(_on(G.target(e))).resize((w, h), Image.LANCZOS)
        b = Image.fromarray(_on(imgs[e])).resize((w, h), Image.LANCZOS)
        x = 10 + i * (2 * w + 30)
        card.paste(a, (x, 70))
        card.paste(b, (x + w + 4, 70))
        _label(card, f"{e}: drawing", (x + 8, 14), 30)
        _label(card, "code", (x + w + 12, 14), 30)
    card.save(OUT / "target_vs_code.png")


MIXES = [
    ("blink eyes on idea", "idea", {"eyes": "blink"}, None, 1.0, (420, 380, 1300, 900)),
    ("idea brows on tired", "tired", {"brows": "idea"}, None, 1.0, (420, 380, 1300, 900)),
    ("idea brow_r only on tired", "tired", {"brow_r": "idea", "eye_r": "idea"}, None, 1.0, (420, 380, 1300, 900)),
    ("grin eyes on tired", "tired", {"eyes": "grin"}, None, 1.0, (420, 380, 1300, 900)),
    ("tired: moustache up 8, jaw down 10", "tired", None, {"moustache": (0, -8, 0), "mouth": (0, 10, 0)}, 1.0,
     (420, 950, 1300, 1800)),
    ("grin: jaw down 8, moustache up 6", "grin", None, {"mouth": (0, 8, 0), "moustache": (0, -6, 0)}, 1.0,
     (420, 900, 1300, 1850)),
    ("tired: moustache tilt 4 deg", "tired", None, {"moustache": (0, -3, 4)}, 1.0, (420, 950, 1300, 1800)),
    ("tired: jaw stretch 1.05", "tired", None, None, 1.05, (420, 950, 1300, 1850)),
    ("idea + grin mouth", "idea", {"mouth": "grin", "moustache": "grin"}, None, 1.0, (420, 850, 1300, 1850)),
    ("grin + tired mouth", "grin", {"mouth": "tired", "moustache": "tired"}, None, 1.0, (420, 850, 1300, 1850)),
    ("tired: brows up 14, tilt", "tired", None, {"brow_l": (0, -14, 3), "brow_r": (0, -14, -3)}, 1.0,
     (420, 380, 1300, 900)),
    ("tired: eyes moved 6 right", "tired", None, {"eyes": (6, 0, 0)}, 1.0, (420, 380, 1300, 900)),
]


def sheet_mixes():
    tiles = []
    for name, e, st, mv, stretch, box in MIXES:
        img = compose(e, st, mv, box=box, stretch=stretch)
        im = Image.fromarray(_on(img))
        _label(im, name, (12, 8), 28)
        tiles.append(im)
    cols = 3
    tw = max(t.size[0] for t in tiles)
    rows = (len(tiles) + cols - 1) // cols
    hs = [max(t.size[1] for t in tiles[r * cols:(r + 1) * cols]) for r in range(rows)]
    sheet = Image.new("RGB", (cols * (tw + 10) + 10, sum(hs) + 10 * (rows + 1)), (230, 230, 230))
    y = 10
    for r in range(rows):
        for c in range(cols):
            i = r * cols + c
            if i < len(tiles):
                sheet.paste(tiles[i], (10 + c * (tw + 10), y))
        y += hs[r] + 10
    sheet.save(OUT / "mix_sheet.png")


def main(what="all"):
    OUT.mkdir(parents=True, exist_ok=True)
    mp = OUT / "metrics.json"
    metrics = json.loads(mp.read_text()) if mp.exists() else {}
    if what in ("measure", "all", "bust"):
        m, imgs = measure_busts()
        metrics["bust"] = m
        sheet_target_vs_code(imgs)
    if what in ("sheets", "all", "bust"):
        sheet_mixes()
    if what in ("figure", "all"):
        from toon.films.pet_rock import gary_fig
        metrics["figure"] = gary_fig.proof(OUT)
    mp.write_text(json.dumps(metrics, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
