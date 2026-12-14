"""Design sheets for the captain (client review), built from the same sprites the film uses.

    uv run python -m toon.films.whale_test.sheets            (from the toon/ project folder)

Writes captain_heads.png, captain_sheet.png, captain_closeup_smug.png, captain_closeup_shock.png
into films/whale-test/out/sheets/. Uses the rig's preview compositor (no finish pass: that is
staging's job), so these show the raw drawing.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from toon.draw.rig import preview, rot
from toon.draw.svg import RENDER_LOG
from toon.films.whale_test import cast
from toon.films.whale_test.palette import COBALT, CREAM, INK, LILAC, PALETTE

OUT = Path(__file__).resolve().parents[4] / "films" / "whale-test" / "out" / "sheets"
FONT = "/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf"


def _rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _font(size: int):
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default()


def _sprite_img(name: str, height: int | None = None, scale: float | None = None) -> Image.Image:
    sp = cast.build_sprites()[name]
    im = Image.fromarray(sp.rgba)
    bbox = im.getbbox()
    im = im.crop(bbox)
    if height:
        scale = height / im.height
    if scale:
        im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.LANCZOS)
    return im


def _pole_piece(width_px: int, px_per_unit: float) -> Image.Image:
    """A short horizontal length of the oar pole, drawn with the kit, for the hands panel."""
    from toon.draw.kit import Pen, wood_grain
    from toon.draw.ink import offset_closed
    from toon.draw.svg import Canvas
    from toon.films.whale_test.palette import GOLD, SKIN_SHADE
    L = width_px / px_per_unit
    cv = Canvas((0, -20, L, 20), scale=px_per_unit, pad=0)
    pen = Pen(cv, "oar", "sheetpiece")
    C = pen.shape(np.array([(0, -17), (L, -17), (L, 17), (0, 17)]), GOLD, cast.B_CONTOUR, jitter=0.5)
    pen.split(C, np.array([(-5, 6), (L + 5, 6), (L + 5, 25), (-5, 25)]), SKIN_SHADE)
    wood_grain(pen, offset_closed(C, 3), 0, int(L / 12), (14, 40), cast.B_TICK)
    return Image.fromarray(cv.render())


def heads_sheet() -> Path:
    names = cast.HEAD_NAMES
    # one common scale (the neutral head is 900 px tall) so the shock's dropped jaw and raised hair show
    sp = cast.build_sprites()["head_neutral"]
    bb = Image.fromarray(sp.rgba).getbbox()
    k = 900 / (bb[3] - bb[1])
    ims = [_sprite_img(f"head_{n}", scale=k) for n in names]
    tallest = max(i.height for i in ims)
    pad = 60
    W = sum(i.width for i in ims) + pad * (len(ims) + 1)
    H = tallest + 2 * pad + 90
    card = Image.new("RGB", (W, H), _rgb(COBALT))
    d = ImageDraw.Draw(card)
    x = pad
    f = _font(54)
    for n, im in zip(names, ims):
        card.paste(im, (x, pad + (tallest - im.height) // 2), im)
        tw = d.textlength(n, font=f)
        d.text((x + im.width / 2 - tw / 2, H - pad - 40), n, font=f, fill=_rgb(CREAM))
        x += im.width + pad
    p = OUT / "captain_heads.png"
    card.save(p)
    return p


def _figure(preset: str, t: float, size=(760, 1300), center=(-40.0, -330.0), zoom=0.5, bg=COBALT) -> np.ndarray:
    return preview(cast.PRESETS[preset](t), size, center, zoom, _rgb(bg))


def _silhouette(preset: str, t: float, size, center, zoom) -> Image.Image:
    pl = cast.PRESETS[preset](t)
    a = preview(pl, size, center, zoom, (0, 0, 0)).astype(np.float32)
    b = preview(pl, size, center, zoom, (255, 255, 255)).astype(np.float32)
    alpha = 1.0 - (b - a).mean(-1) / 255.0
    out = np.empty((*alpha.shape, 3), np.uint8)
    out[:] = _rgb(CREAM)
    out[alpha > 0.5] = _rgb(INK)
    return Image.fromarray(out)


def design_sheet() -> Path:
    W, H = 4300, 2900
    card = Image.new("RGB", (W, H), _rgb(CREAM))
    d = ImageDraw.Draw(card)
    fb, fs = _font(64), _font(40)
    d.text((70, 40), "THE CAPTAIN  -  whale test", font=fb, fill=_rgb(INK))
    size, center, zoom = (760, 1300), (-40.0, -330.0), 0.5
    poses = [("smug_idle", 1.0, "smug_idle (C1)"), ("lean_on_oar_shrug", 1.4, "lean_on_oar_shrug (C3)"),
             ("shock_recoil", 1.0, "shock_recoil (C6)")]
    x = 70
    for name, t, label in poses:
        im = Image.fromarray(_figure(name, t, size, center, zoom))
        card.paste(im, (x, 150))
        d.text((x, 1470), label, font=fs, fill=_rgb(INK))
        x += size[0] + 40
    # back view panel (C5)
    bv = Image.fromarray(preview(cast.back_view_shoulders_rising(1.2), (600, 1300), (0.0, -620.0), 0.5, _rgb(COBALT)))
    card.paste(bv, (x, 150))
    d.text((x, 1470), "back_view_shoulders_rising (C5)", font=_font(32), fill=_rgb(INK))
    x += 600 + 40
    sil = _silhouette("smug_idle", 1.0, (760, 1300), center, zoom)
    card.paste(sil, (x, 150))
    d.draw.rectangle if False else None
    d.rectangle([x, 150, x + 760, 1450], outline=_rgb(INK), width=3)
    d.text((x, 1470), "silhouette", font=fs, fill=_rgb(INK))
    # hands close-up
    y0 = 1580
    d.text((70, y0), "hands: lit (near) and shaded (far), grip and flung open", font=fs, fill=_rgb(INK))
    panel = Image.new("RGB", (2300, 1150), _rgb(LILAC))
    k = 0.8
    for row, keys in enumerate((("hand_near_grip", "hand_far_grip"), ("hand_near_open", "hand_far_open"))):
        hx = 60
        for key in keys:
            sp = cast.build_sprites()[key]
            full = Image.fromarray(sp.rgba)
            bb = full.getbbox()
            im = full.crop(bb).resize((int((bb[2] - bb[0]) * k), int((bb[3] - bb[1]) * k)), Image.LANCZOS)
            top = 40 + row * 560
            if "grip" in key:
                pole = _pole_piece(im.width + 140, k * sp.px_per_unit / cast.HAND_SCALE * cast.HAND_SCALE)
                gy = (sp.pivot[1] + cast.GRIP_Y * sp.px_per_unit - bb[1]) * k
                panel.paste(pole, (hx - 70, int(top + gy - pole.height / 2)), pole)
            panel.paste(im, (hx, top), im)
            hx += im.width + 120
    card.paste(panel, (70, y0 + 70))
    # palette swatches
    px, py = 2450, y0 + 70
    d.text((px, y0), "locked palette", font=fs, fill=_rgb(INK))
    for i, (k, v) in enumerate(PALETTE.items()):
        cx = px + (i % 2) * 900
        cy = py + (i // 2) * 210
        d.rectangle([cx, cy, cx + 200, cy + 170], fill=_rgb(v), outline=_rgb(INK), width=4)
        d.text((cx + 230, cy + 40), k, font=fs, fill=_rgb(INK))
        d.text((cx + 230, cy + 95), v, font=fs, fill=_rgb(INK))
    p = OUT / "captain_sheet.png"
    card.save(p)
    return p


def _head_centre(pl, local=(-40.0, 30.0)) -> np.ndarray:
    head = [p for p in pl if p.sprite.name.startswith("head_")][0]
    v = (np.asarray(local) - np.asarray(cast.NECK_PIVOT)) * head.scale_x
    return np.array([head.x, head.y]) + rot(head.rotation) @ v


def closeups() -> list[Path]:
    out = []
    for name, preset, t, zoom, dxy in (("captain_closeup_smug.png", "smug_idle", 1.0, 2.3, (0.0, 20.0)),
                                       ("captain_closeup_shock.png", "shock_recoil", 1.0, 2.0, (10.0, 80.0))):
        pl = cast.PRESETS[preset](t)
        c = _head_centre(pl) + np.asarray(dxy)
        im = Image.fromarray(preview(pl, (1080, 1920), tuple(c), zoom, _rgb(COBALT)))
        p = OUT / name
        im.save(p)
        out.append(p)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    cast.build_sprites()
    print(f"sprites built in {time.perf_counter() - t0:.1f}s")
    for k, v in RENDER_LOG.items():
        print(f"  {k:18s} {v:5.2f}s")
    for p in [heads_sheet(), design_sheet(), *closeups()]:
        print("wrote", p)


if __name__ == "__main__":
    main()
