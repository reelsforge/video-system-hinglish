"""Proof sheets for the Pet Rock props (writes films/pet-rock/out/props/):

    PYTHONPATH=. uv run python -m toon.films.pet_rock.props_proof [vs] [sheet] [close]

  target_vs_code.png  each drawing beside the code redraw of its fitted parts, same size (+ metrics.json in
                      films/pet-rock/fit/props/)
  props_sheet.png     every prop and graphic, rendered through the stage compositor, labelled
  rock_closeup.png    the rock at a 4x camera zoom in a 1080 x 1920 frame
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from toon.core import Camera, FrameSpec
from toon.draw import fit as F
from toon.films.pet_rock import props as P
from toon.films.pet_rock import props_fit as PF
from toon.films.pet_rock.props_kit import FITDIR, ROOT, json_dump
from toon.stage.compose import render_frame

OUT = ROOT / "films" / "pet-rock" / "out" / "props"
BG = "#6f8fb0"


def _font(n):
    from toon.fonts import truetype
    return truetype("plain_bold", n)


def _on(rgba, bg):
    return F.over(rgba, bg).astype(np.uint8)


def target_vs_code():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, metrics = [], {}
    for sheet in ("rock", "pets"):
        A = PF.target(sheet)
        f = PF.fitted(sheet)
        red = F.render(f, 1.0)
        m = F.measure(A, red, bg=BG)
        metrics[sheet] = {k: round(v, 4) for k, v in m.items() if isinstance(v, float)}
        metrics[sheet].update(f.counts())
        # per prop (the part regions of the sheet)
        for part in PF.PARTS[sheet]:
            pm = PF.part_map(sheet) == PF.PARTS[sheet].index(part) + 1
            if pm.sum() < 500:
                continue
            mp = F.measure(A, red, bg=BG, region=pm)
            metrics[f"{sheet}:{part}"] = {"ink_precision": round(mp["ink_precision"], 4),
                                          "ink_recall": round(mp["ink_recall"], 4), "dE": round(mp["dE"], 2),
                                          "ssim_region": round(float(mp["ssim_figure"]), 4)}
        Image.fromarray(F.diff_image(m)).resize((1024, 1024), Image.LANCZOS).save(OUT / f"diff_{sheet}.png")
        a = Image.fromarray(_on(A, BG)).resize((1024, 1024), Image.LANCZOS)
        b = Image.fromarray(_on(red, BG)).resize((1024, 1024), Image.LANCZOS)
        row = Image.new("RGB", (2 * 1024 + 30, 1024 + 70), (245, 240, 230))
        row.paste(a, (10, 60))
        row.paste(b, (1044, 60))
        d = ImageDraw.Draw(row)
        d.text((16, 12), f"drawing: refs/props_{sheet}.png", font=_font(34), fill=(30, 20, 10))
        mm = metrics[sheet]
        d.text((1050, 12), f"code redraw  SSIM {mm['ssim']:.3f}  ink P {mm['ink_precision']:.3f} R {mm['ink_recall']:.3f}  dE {mm['dE']:.1f}",
               font=_font(30), fill=(30, 20, 10))
        rows.append(row)
    W = rows[0].size[0]
    im = Image.new("RGB", (W, sum(r.size[1] for r in rows)), (245, 240, 230))
    y = 0
    for r in rows:
        im.paste(r, (0, y))
        y += r.size[1]
    im.save(OUT / "target_vs_code.png")
    json_dump(FITDIR / "metrics.json", metrics)
    for k, v in metrics.items():
        print(k, v)


def cell(placed, cx, cy, zoom, bg=(232, 220, 200), size=1080, label=""):
    spec = FrameSpec(0, placed, Camera(x=cx, y=cy, zoom=zoom), background=bg)
    img = render_frame(spec, 1.0, finish=None, caption_style=None)
    y0 = (img.shape[0] - size) // 2
    im = Image.fromarray(img[y0:y0 + size])
    if label:
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, size, 56), fill=(30, 22, 16))
        d.text((14, 8), label, font=_font(36), fill=(255, 226, 26))
    return im


def props_sheet():
    t0 = time.time()
    cells = []
    holes = P.box_holes()
    items = [
        ("rock()", P.rock(0, 140), 0, 0, 1.9),
        ("rock(roll=60, glint=1)", P.rock(-120, 140, roll=60, glint=1.0), 0, 0, 1.9),
        ("box_closed()", P.box_closed(0, 380), 0, 0, 1.15),
        ("box_open(flaps=1)", P.box_open(0, 430), 0, 0, 1.0),
        ("box_open(flaps=0.5)", P.box_open(0, 430, flaps=0.5), 0, 0, 1.0),
        ("box_open(flaps=0, shut)", P.box_open(0, 430, flaps=0.0), 0, 0, 1.0),
        ("box_open(rock_lift=380)", P.box_open(0, 430, rock_lift=380), 0, -60, 0.95),
        ("box_open(settle=0.12)", P.box_open(0, 430, settle=0.12), 0, 0, 1.0),
        ("booklet()", P.booklet(0, 210), 0, 0, 2.2),
        ("booklet(open=0.15)", P.booklet(80, 210, open=0.15), 0, 0, 1.7),
        ("booklet(open=0.62)", P.booklet(160, 210, open=0.62), 0, 0, 1.4),
        ("dog(t=0)", P.dog(60, 200, leash_to=(-560, 0)), 0, 0, 1.2),
        ("dog(t=0.17)", P.dog(60, 200, t=0.17, leash_to=(-560, 0)), 0, 0, 1.2),
        ("cat(narrow=0) + bowl", P.cat(-80, 300, narrow=0.0, flick=False, with_bowl=True), 0, 0, 1.45),
        ("cat(narrow=1, t=0.3)", P.cat(-80, 300, narrow=1.0, t=0.3, with_bowl=True), 0, 0, 1.45),
        ("slipper(t=0.6)", P.slipper(0, 120, t=0.6), 0, 0, 1.7),
        ("year_card('1975')", P.year_card("1975", 540, 900), None, None, 1.0),
        ("year_card('APRIL 1975')", P.year_card("APRIL 1975", 540, 900), None, None, 1.0),
        ("price_sign('$3.95')", P.price_sign("$3.95", 0, -150), 0, 0, 2.4),
        ("price_tag('1¢') on rock", P.rock(0, 150) + P.price_tag("1¢", 150, -40), 80, 0, 1.5),
        ("price_tag(flip=1, back='$3.95')", P.price_tag("1¢", -100, -30, flip=1.0, back="$3.95"), 0, 0, 4.0),
        ("command_card SIT / STAY + tick", P.command_card("SIT", -170, 150) + P.command_card("STAY", 170, 150)
         + P.tick(1.0, -60, -110) + P.tick(0.5, 280, -110), 0, 0, 1.6),
        ("tick(1/3, 2/3, 1)", P.tick(1 / 3, -130, 0) + P.tick(2 / 3, 0, 0) + P.tick(1.0, 130, 0), 0, 0, 2.6),
        ("gold_star(0.3, 1), flower()", P.gold_star(0.3, -170, 0) + P.gold_star(1.0, -40, 0) + P.flower(170, 0), 0, 0, 2.2),
        ("flower on the rock", P.rock(0, 150) + P.flower(10, -100, rot=-8), 0, 0, 1.9),
        ("order_form(stamped=1)", P.order_form(0, 0, stamped=1.0), 0, 0, 1.6),
        ("stamp()", P.stamp(0, 120), 0, 0, 3.0),
        ("newspaper(spin=1)", P.newspaper("PET ROCK MANIA", 0, 0), 0, 0, 1.2),
        ("newspaper(spin=0.6)", P.newspaper("PET ROCK MANIA", 0, 0, spin=0.6), 0, 0, 1.2),
        ("tv_frame()", P.tv_frame(0, 0), 85, 30, 1.0),
        ("counter(1234567.4)", P.counter(1234567.4, 7), 0, 0, 1.55),
        ("counter(999999.6 -> carry)", P.counter(999999.6, 7), 0, 0, 1.55),
        ("banknote(), coin()", P.banknote(-60, 0) + P.coin(170, 0) + P.coin(260, 10, tilt=60), 0, 0, 2.2),
        ("banknotes(t=1)", P.banknotes(1.0, 0, width=1100, height=1100), 0, 0, 1.0),
        ("wrapping_paper(k=0)", P.box_closed(0, 380) + P.wrapping_paper(0.0, 0, 380), 0, 0, 1.15),
        ("wrapping_paper(k=0.3)", P.box_closed(0, 380) + P.wrapping_paper(0.3, 0, 380), 0, 0, 0.8),
        ("cardboard_flat(0)", P.cardboard_flat(0.0, 0, 380), 0, 120, 0.8),
        ("cardboard_flat(0.25)", P.cardboard_flat(0.25, 0, 380), 0, 60, 0.9),
        ("cardboard_flat(0.45)", P.cardboard_flat(0.45, 0, 380), 0, 0, 1.0),
        ("cardboard_flat(0.65)", P.cardboard_flat(0.65, 0, 380), 0, 0, 1.0),
        ("air_hole_pop(0.15 / 0.5)", P.box_closed(0, 380) + P.air_hole_pop(0.15, holes[0][0], 380 + holes[0][1])
         + P.air_hole_pop(0.5, holes[2][0], 380 + holes[2][1]), 0, 0, 1.15),
        ("end_card(t=2)", P.end_card(t=2.0), None, None, 1.0),
    ]
    for label, pl, cx, cy, z in items:
        if cx is None:   # screen-fixed: show the full frame scaled into the cell
            spec = FrameSpec(0, pl, Camera(), background=(70, 90, 120))
            img = render_frame(spec, 0.5625, finish=None, caption_style=None)
            im = Image.new("RGB", (1080, 1080), (70, 90, 120))
            fr = Image.fromarray(img)
            im.paste(fr, ((1080 - fr.size[0]) // 2, 0))
            d = ImageDraw.Draw(im)
            d.rectangle((0, 0, 1080, 56), fill=(30, 22, 16))
            d.text((14, 8), label, font=_font(36), fill=(255, 226, 26))
            cells.append(im)
        else:
            cells.append(cell(pl, cx, cy, z, label=label))
    cols = 6
    n = len(cells)
    rows = (n + cols - 1) // cols
    S = 540
    sheet = Image.new("RGB", (cols * (S + 8) + 8, rows * (S + 8) + 8), (40, 32, 26))
    for i, c in enumerate(cells):
        sheet.paste(c.resize((S, S), Image.LANCZOS), (8 + (i % cols) * (S + 8), 8 + (i // cols) * (S + 8)))
    sheet.save(OUT / "props_sheet.png")
    print(f"props_sheet {n} cells {time.time() - t0:.1f}s")
    return cells, items


def rock_closeup():
    gw, gh = P.rock_size()
    pl = P.rock(0, 0, glint=0.0)
    cy = -gh * 0.62
    spec = FrameSpec(0, pl, Camera(x=-60.0, y=cy, zoom=4.0), background=(214, 196, 168))
    img = render_frame(spec, 1.0, finish=None, caption_style=None)
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 1080, 70), fill=(30, 22, 16))
    d.text((18, 12), "rock() at camera zoom 4.0 (1080 x 1920 frame)", font=_font(38), fill=(255, 226, 26))
    im.save(OUT / "rock_closeup.png")


if __name__ == "__main__":
    what = sys.argv[1:] or ["vs", "sheet", "close"]
    OUT.mkdir(parents=True, exist_ok=True)
    if "vs" in what:
        target_vs_code()
    if "close" in what:
        rock_closeup()
    if "sheet" in what:
        props_sheet()
