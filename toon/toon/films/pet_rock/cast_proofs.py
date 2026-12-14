"""Proof sheets for the Pet Rock supporting cast (writes films/pet-rock/out/cast/).

    PYTHONPATH=. uv run python -m toon.films.pet_rock.cast_proofs        (from toon/)

target_vs_code_<drawing>.png   the drawing beside the code redraw (all parts at rest), same size, cobalt
diff_<drawing>.png             red = ink only in the drawing, blue = ink only in the code, yellow = colour error
parts_exploded.png             every part sprite apart, with the code-drawn additions (laugh eyes / mouths,
                               buyer eye and mouth warps, child squeeze and hair phases)
friends_laugh.png              six frames of the laugh at full size (1 unit = 1 px)
friends_complain.png           six frames of the complaint loop at half size
metrics.json                   ink precision / recall and SSIM per drawing
"""
from __future__ import annotations

import json
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from toon.draw import fit as F
from toon.draw.svg import Canvas
from toon.films.pet_rock import cast as C

COBALT = (31, 79, 184)


def _font(size):
    from toon.fonts import truetype
    try:
        return truetype("plain_bold", size)
    except (OSError, RuntimeError):
        return ImageFont.load_default()


def _label(img, text, xy=(16, 12), size=34):
    d = ImageDraw.Draw(img)
    f = _font(size)
    d.text((xy[0] + 2, xy[1] + 2), text, font=f, fill=(0, 0, 0))
    d.text(xy, text, font=f, fill=(255, 255, 255))


def _on(rgba, bg=COBALT):
    a = rgba[..., 3:4] / 255.0
    return (rgba[..., :3] * a + np.asarray(bg, float) * (1 - a)).astype(np.uint8)


def redraw(d: str, scale: float = 1.0) -> np.ndarray:
    """All parts at rest, in draw order, at `scale` px per source px (the drawing's own frame)."""
    P = C.parts(d)
    cv = Canvas((0, 0, C.SRC_W, C.SRC_H), scale=scale, pad=0)
    order = C.SPECS[d]["order"]
    if d == "friends":   # the friends' draw order as friends() places them
        o = order
        heavy = [n for n in o if n.startswith("heavy") and n != "heavy_arm"]
        woman = [n for n in o if n.startswith("woman") and n != "woman_arm"]
        cap = [n for n in o if n.startswith("cap")]
        order = heavy + woman + ["woman_arm"] + cap + ["heavy_arm", "table", "glass1", "glass2", "glass3"]
    for n in order:
        F.draw(cv, P[n])
    return cv.render()


def target_vs_code(metrics):
    for d in C.SPECS:
        A = C.image(d)
        R = redraw(d)
        m = F.measure(A, R)
        half = lambda x: cv2.resize(x, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)  # noqa: E731
        mh = F.measure(half(A), half(R))
        metrics[d] = {"ink_precision": round(m["ink_precision"], 4), "ink_recall": round(m["ink_recall"], 4),
                      "ssim": round(m["ssim"], 4), "ssim_figure": round(m["ssim_figure"], 4),
                      "ssim_half": round(mh["ssim"], 4), "dE": round(m["dE"], 2), "mae_rgb": round(m["mae_rgb"], 2),
                      "fit": C.parts(d)["_meta"]}
        im = Image.fromarray(np.concatenate([_on(A), np.full((A.shape[0], 12, 3), 255, np.uint8), _on(R)], 1))
        _label(im, f"{d}: drawing", size=48)
        _label(im, f"code redraw  ink P {m['ink_precision']:.3f}  R {m['ink_recall']:.3f}  SSIM {m['ssim']:.3f}",
               (A.shape[1] + 28, 12), size=40)
        im.save(C.OUTDIR / f"target_vs_code_{d}.png")
        Image.fromarray(F.diff_image(m)).save(C.OUTDIR / f"diff_{d}.png")
        print(d, {k: v for k, v in metrics[d].items() if k != "fit"}, flush=True)


def _tile(sp, name, size=300, bg=(233, 228, 218)):
    a = np.asarray(sp.rgba)
    im = Image.fromarray(_on(a, bg))
    im.thumbnail((size, size - 40))
    t = Image.new("RGB", (size, size), (250, 250, 250))
    t.paste(im, ((size - im.size[0]) // 2, 36 + (size - 40 - im.size[1]) // 2))
    ImageDraw.Draw(t).text((6, 6), name, font=_font(17), fill=(20, 20, 20))
    return t


def parts_exploded():
    tiles = []
    for d in C.SPECS:
        sp = C.sprites(d)
        for n, s in sp.items():
            if d == "buyer" and "@" in n and not (n.endswith("@0.70") or n.endswith("@1.00") or n.endswith("@1.40")
                                                  or n.startswith("mouth@0") or n.startswith("mouth@4")):
                continue
            if d == "child" and n.startswith("hair@") and n not in ("hair@0", "hair@4"):
                continue
            if d == "child" and n.startswith("arms@") and n not in ("arms@0", "arms@5"):
                continue
            tiles.append(_tile(s, f"{d}:{n}"))
    cols = 9
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 304 + 4, rows * 304 + 4), (190, 190, 190))
    for i, t in enumerate(tiles):
        sheet.paste(t, (4 + (i % cols) * 304, 4 + (i // cols) * 304))
    sheet.save(C.OUTDIR / "parts_exploded.png")


def _frame(placed, size, center, zoom, bg):
    from toon.films.gen_test.figure_rig import composite
    return composite(placed, size, center, zoom, bg)


def friends_frames(mode, ts, path, zoom=1.0, tips=None):
    b = C.friends_bounds()
    W, H = int((b[2] - b[0]) * zoom), int((b[3] - b[1]) * zoom)
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    ims = []
    for i, t in enumerate(ts):
        tip = tips[i] if tips else 0.0
        img = _frame(C.friends(mode, t=t, tip=tip), (W, H), (cx, cy - 60), zoom, (58, 34, 24))
        im = Image.fromarray(img)
        _label(im, f"{mode}  t={t:.2f}s" + (f"  tip={tip:.2f}" if tips else ""), size=int(40 * max(zoom, 0.6)))
        ims.append(im)
    cols = 3
    rows = (len(ims) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * W + (cols - 1) * 8, rows * H + (rows - 1) * 8), (255, 255, 255))
    for i, im in enumerate(ims):
        sheet.paste(im, ((i % cols) * (W + 8), (i // cols) * (H + 8)))
    sheet.save(path)


def poses_sheet():
    """Buyer sceptical -> impressed and child squeeze, at half size."""
    z = 0.5
    ims = []
    for st, t, k in (("sceptical", 0.0, 0.0), ("sceptical", 4.0, 0.0), ("impressed", 4.0, 0.5), ("impressed", 4.0, 1.0)):
        b = C.buyer_bounds()
        W, H = int((b[2] - b[0] + 200) * z), int((b[3] - b[1] + 60) * z)
        img = _frame(C.buyer(st, t=t, k=k), (W, H), ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), z, (236, 222, 196))
        im = Image.fromarray(img)
        _label(im, f"buyer {st} t={t} k={k}", size=26)
        ims.append(im)
    for s, t in ((0.0, 0.0), (0.5, 0.3), (1.0, 0.6), (1.0, 1.1)):
        b = C.child_bounds()
        W, H = int((b[2] - b[0]) * z), int((b[3] - b[1]) * z)
        img = _frame(C.child(t=t, squeeze=s), (W, H), ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), z, (70, 30, 30))
        im = Image.fromarray(img)
        _label(im, f"child squeeze={s} t={t}", size=26)
        ims.append(im)
    W = max(i.size[0] for i in ims)
    H = max(i.size[1] for i in ims)
    sheet = Image.new("RGB", (4 * W + 24, 2 * H + 8), (255, 255, 255))
    for i, im in enumerate(ims):
        sheet.paste(im, ((i % 4) * (W + 8), (i // 4) * (H + 8)))
    sheet.save(C.OUTDIR / "buyer_child_poses.png")


def main():
    C.OUTDIR.mkdir(parents=True, exist_ok=True)
    C.prewarm()
    metrics = {}
    target_vs_code(metrics)
    (C.OUTDIR / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    parts_exploded()
    ts = [0.04, 0.17, 0.33, 0.5, 0.71, 0.96]
    friends_frames("laugh", ts, C.OUTDIR / "friends_laugh.png", 1.0, tips=[0, 0, 0.1, 0.45, 0.85, 1.0])
    friends_frames("complain", [0.0, 0.3, 0.55, 0.8, 1.1, 1.45], C.OUTDIR / "friends_complain.png", 0.5)
    poses_sheet()


if __name__ == "__main__":
    main()
