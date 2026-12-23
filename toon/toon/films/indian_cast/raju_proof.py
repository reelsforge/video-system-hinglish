"""Proof sheets and sprite metrics for Raju (`toon.films.indian_cast.raju`).

Run:
    PYTHONPATH=. uv run python -m toon.films.indian_cast.raju_proof

Outputs under `films/raju-test/out/raju/`:
    - turnaround_sheet.png   (front, 34, profile bust views on cobalt)
    - expressions_sheet.png  (5 expressions x front/34 + rim-lit idea:34)
    - poses_sheet.png        (5 full-body bone-rigged presets)
    - metrics.json           (stroke counts, sprite dimensions, ink/black share)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from toon.draw import rig
from toon.films.indian_cast import raju

OUT = Path(__file__).resolve().parents[4] / "films" / "raju-test" / "out" / "raju"
COBALT = (31, 79, 184)
WHITE = (248, 250, 255)
MUTED = (205, 220, 248)
BORDER = (70, 118, 215)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _label(img: Image.Image, text: str, xy: tuple[int, int], size: int = 24,
           color: tuple[int, int, int] = WHITE) -> None:
    d = ImageDraw.Draw(img)
    d.text(xy, text, font=_font(size), fill=color)


def _grid(tiles: list[tuple[str, np.ndarray]], cols: int, title: str,
          subtitle: str, pad: int = 24, header: int = 86, footer: int = 44) -> Image.Image:
    th, tw = tiles[0][1].shape[:2]
    rows = (len(tiles) + cols - 1) // cols
    W = pad + cols * (tw + pad)
    H = header + rows * (th + footer + pad) + pad
    sheet = Image.new("RGB", (W, H), COBALT)
    _label(sheet, title, (pad, 18), size=30, color=WHITE)
    _label(sheet, subtitle, (pad, 54), size=17, color=MUTED)
    d = ImageDraw.Draw(sheet)
    for idx, (lbl, rgb) in enumerate(tiles):
        r, c = divmod(idx, cols)
        x = pad + c * (tw + pad)
        y = header + r * (th + footer + pad)
        tile = Image.fromarray(rgb)
        sheet.paste(tile, (x, y))
        d.rectangle([x, y, x + tw - 1, y + th - 1], outline=BORDER, width=2)
        _label(sheet, lbl, (x + 6, y + th + 8), size=20, color=WHITE)
    return sheet


def render_turnaround() -> Path:
    tiles = []
    for view in raju.VIEWS_LIST:
        placed = raju.bust("neutral", view, x=0.0, y=0.0, t=0.0)
        rgb = rig.preview(placed, size=(520, 720), center=(0.0, 150.0), zoom=0.72, bg=COBALT)
        tiles.append((f"neutral · {view}", rgb))
    sheet = _grid(
        tiles,
        cols=3,
        title="RAJU — TURNAROUND SHEET",
        subtitle="Code-drawn bust (head + Nehru-vest torso) · front / 34 / profile",
    )
    out = OUT / "turnaround_sheet.png"
    sheet.save(out)
    return out


def render_expressions() -> Path:
    tiles = []
    for view in ("front", "34"):
        for expr in raju.EXPRESSIONS:
            placed = raju.bust(expr, view, x=0.0, y=0.0, t=0.0, rim=False)
            rgb = rig.preview(placed, size=(380, 520), center=(0.0, 140.0), zoom=0.52, bg=COBALT)
            tiles.append((f"{expr} · {view}", rgb))
    # Add two rim-lit comparison tiles so the sheet is a clean 6x2 grid
    for expr, view in (("idea", "34"), ("grin", "front")):
        placed = raju.bust(expr, view, x=0.0, y=0.0, t=0.0, rim=True)
        rgb = rig.preview(placed, size=(380, 520), center=(0.0, 140.0), zoom=0.52, bg=COBALT)
        tiles.append((f"{expr} · {view} (rim)", rgb))
    sheet = _grid(
        tiles,
        cols=6,
        title="RAJU — EXPRESSIONS & RIM SHEET",
        subtitle="5 expressions x front & 34 + sunset rim-lit variants (12 tiles)",
    )
    out = OUT / "expressions_sheet.png"
    sheet.save(out)
    return out


def render_poses() -> Path:
    tiles = []
    for mode in raju.DESIGN["presets"]:
        placed = raju.pose(mode, x=0.0, y=0.0, t=0.4, rim=(mode == "celebrate"))
        rgb = rig.preview(placed, size=(480, 620), center=(0.0, -430.0), zoom=0.52, bg=COBALT)
        suffix = " (rim)" if mode == "celebrate" else ""
        tiles.append((f"{mode}{suffix}", rgb))
    sheet = _grid(
        tiles,
        cols=5,
        title="RAJU — FULL-BODY POSE SHEET",
        subtitle="Bone-rigged presets: stand / point / think / look_down / celebrate",
    )
    out = OUT / "poses_sheet.png"
    sheet.save(out)
    return out


def compute_metrics() -> Path:
    head_metrics: dict[str, dict[str, float | int]] = {}
    for view in raju.VIEWS_LIST:
        for expr in raju.EXPRESSIONS:
            cv = raju.RAJU.draw_head(expr, view, scale=1.0)
            sp = raju._head_sprite(expr, view, rim=False)
            rgba = sp.rgba
            alpha = rgba[..., 3] > 20
            n_px = int(alpha.sum())
            rgb = rgba[..., :3]
            is_ink = alpha & (rgb.max(axis=2) < 60)
            is_black = alpha & (rgb.max(axis=2) < 25)
            h, w = rgba.shape[:2]
            head_metrics[f"{expr}:{view}"] = {
                "n_strokes": int(cv.n_strokes),
                "width_px": int(w),
                "height_px": int(h),
                "opaque_px": n_px,
                "ink_share": round(float(is_ink.sum()) / max(n_px, 1), 4),
                "solid_black_share": round(float(is_black.sum()) / max(n_px, 1), 4),
            }

    torso_sp = raju._torso_sprite(rim=False)
    t_rgba = torso_sp.rgba
    t_alpha = t_rgba[..., 3] > 20
    data = {
        "character": "raju",
        "expressions": list(raju.EXPRESSIONS),
        "views": list(raju.VIEWS_LIST),
        "presets": list(raju.DESIGN["presets"].keys()),
        "torso": {
            "width_px": int(t_rgba.shape[1]),
            "height_px": int(t_rgba.shape[0]),
            "opaque_px": int(t_alpha.sum()),
        },
        "heads": head_metrics,
    }
    out = OUT / "metrics.json"
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raju.prewarm()
    paths = [
        render_turnaround(),
        render_expressions(),
        render_poses(),
        compute_metrics(),
    ]
    for p in paths:
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
