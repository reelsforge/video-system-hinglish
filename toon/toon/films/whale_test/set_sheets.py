"""Design sheets for the whale test's sets and props, built from the same sprites the film uses.

    uv run python -m toon.films.whale_test.set_sheets            (from the toon/ project folder)
    uv run python -m toon.films.whale_test.set_sheets a props    (only some sheets)

Writes set_a_sheet.png, set_b_sheet.png, set_c_sheet.png, props_sheet.png and, when toon.stage imports,
stage_c1_close.png, stage_c1_wide.png, stage_c5_high.png into films/whale-test/out/sheets/.
The composed panels use the kit's preview compositor (flat, no parallax, no blur); the stage_* frames go
through toon.stage with the lens (parallax, depth of field) and the finish.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from toon.core import Camera, FrameSpec, Placed
from toon.draw.rig import preview
from toon.films.whale_test import props, sets
from toon.films.whale_test.palette import COBALT, CREAM, INK, LILAC, SKY

OUT = Path(__file__).resolve().parents[4] / "films" / "whale-test" / "out" / "sheets"
FONT = "/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf"
TIMES: dict[str, float] = {}


def _rgb(h: str):
    return props.rgb(h)


def _font(n):
    try:
        return ImageFont.truetype(FONT, n)
    except OSError:
        return ImageFont.load_default()


def flat(placed: list[Placed], cam: Camera, size=(540, 960), bg=SKY) -> Image.Image:
    """Preview-compositor panel (flat: every layer at its design position, no parallax or blur)."""
    k = size[0] / 1080.0
    return Image.fromarray(preview(placed, size, (cam.x, cam.y), cam.zoom * k, _rgb(bg)))


def staged(placed: list[Placed], cam: Camera, bg=SKY, scale=0.5, lens=True, finish=False) -> Image.Image:
    from toon.stage.compose import compose_world, render_frame
    spec = FrameSpec(0, placed, cam, background=_rgb(bg))
    if finish:
        img = render_frame(spec, scale)
        return Image.fromarray(img)
    img = compose_world(spec, scale, use_lens=lens)
    return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))


def thumb(sprite, box=(300, 300), bg=None) -> Image.Image:
    im = Image.fromarray(sprite.rgba)
    bb = im.getbbox()
    if bb:
        im = im.crop(bb)
    s = min(box[0] / im.width, box[1] / im.height)
    im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)
    if bg is not None:
        card = Image.new("RGB", im.size, _rgb(bg))
        card.paste(im, (0, 0), im)
        return card
    return im


def _card(W, H, title):
    card = Image.new("RGB", (W, H), _rgb(CREAM))
    d = ImageDraw.Draw(card)
    d.text((50, 30), title, font=_font(58), fill=_rgb(INK))
    return card, d


def _panels(card, d, panels, x0, y0, gap=30, fs=30):
    x = x0
    for im, label in panels:
        card.paste(im, (x, y0))
        d.rectangle([x - 2, y0 - 2, x + im.width + 1, y0 + im.height + 1], outline=_rgb(INK), width=3)
        d.text((x, y0 + im.height + 12), label, font=_font(fs), fill=_rgb(INK))
        x += im.width + gap
    return x


def _exploded(card, d, items, x0, y0, cols, cell=(330, 300), bg=LILAC):
    """items: [(sprite, label)] drawn as a grid of thumbnails on a checker-free tinted cell."""
    for n, (sp, label) in enumerate(items):
        cx = x0 + (n % cols) * (cell[0] + 24)
        cy = y0 + (n // cols) * (cell[1] + 70)
        d.rectangle([cx, cy, cx + cell[0], cy + cell[1]], fill=_rgb(bg), outline=_rgb(INK), width=2)
        im = thumb(sp, (cell[0] - 20, cell[1] - 20))
        card.paste(im, (cx + (cell[0] - im.width) // 2, cy + (cell[1] - im.height) // 2), im)
        d.text((cx, cy + cell[1] + 8), label, font=_font(24), fill=_rgb(INK))


def _captain(preset, t, root=(0.0, 0.0), z=0.0, lod="close", **kw):
    from toon.films.whale_test import cast
    if preset == "back":
        return cast.pose(back=True, rise=0.6, breath=t / 4.0, root=root, z=z, lod=lod)
    oar = cast.OarPose(grip=(-360.0, -470.0), angle=32.0, spacing=240.0)
    return cast.pose(preset, lean=kw.get("lean", 2.0), oar=oar, root=root, z=z, lod=lod, breath=t / 4, wind=t * 1.3)


# ---------------------------------------------------------------------- Set A

def sheet_a() -> Path:
    t0 = time.perf_counter()
    cams = sets.A_CAMS
    panels = []
    for key, label, lod in (("wide_end", "wide (zoom 0.12), light=True", "wide"), ("film_c1_end", "film C1 end (zoom 0.22)", "wide"),
                            ("mcu_oar", "medium close-up (C3, zoom 0.85)", "close")):
        cam = cams[key]
        pl = sets.set_a(1.0, cam, light=(key == "wide_end")) + _captain("smug", 1.0, lod=lod, lean=-9 if key == "mcu_oar" else 2)
        panels.append((flat(pl, cam), label))
    W, H = 4300, 1760
    card, d = _card(W, H, "SET A  -  the raft at sea  (C1, C3, C4, C6)")
    x = _panels(card, d, panels, 50, 130)
    d.text((50, 1140), "composed flat (preview compositor: no parallax, no blur); captain = cast rig at z 0", font=_font(26),
           fill=_rgb(INK))
    # exploded layers
    L = sets.a_layers("close")
    items = [(L["sky"].sprite, f"sky  z {sets.Z_A['sky']:.0f}"), (props.sprites()["sun"], f"sun  z {sets.Z_A['sun']:.0f}"),
             (props.sprites()["cloud_a"], "clouds  z 13000-20000"),
             (L["far_sea"].sprite, f"far sea + horizon  z {sets.Z_A['far_sea']:.0f}")]
    for spec in sets._a_band_specs(False)[::3]:
        items.append((sets.band_sprite(spec), f"swell {spec.name}  z {spec.z:.0f}"))
    items += [(L["sail"].sprite, f"sail  z {sets.Z_A['sail']:.0f}"), (L["deck_far"].sprite, f"deck far  z {sets.Z_A['deck_far']:.0f}"),
              (L["mast"].sprite, f"mast + rigging  z {sets.Z_A['mast']:.0f}"), (L["cabin"].sprite, f"cabin  z {sets.Z_A['cabin']:.0f}"),
              (L["deck_near"].sprite, f"deck near  z {sets.Z_A['deck_near']:.0f}"), (L["stern"].sprite, f"stern + crutch  z {sets.Z_A['stern']:.0f}"),
              (sets._fg_rope_sprite(), "fg rope (lens-attached)  z -450")]
    for spec in sets._a_band_specs(True):
        if spec.z < 0:
            items.append((sets.band_sprite(spec), f"swell {spec.name}  z {spec.z:.0f}"))
            break
    d.text((x + 20, 130), "layers, far to near", font=_font(40), fill=_rgb(INK))
    _exploded(card, d, items, x + 20, 200, 6, cell=(380, 300))
    d.text((50, 1680), f"anchors: captain root (0, 0) z 0; feet {sets.ANCHORS_A['captain_feet'][:2]}; oarlock "
                       f"({sets.ANCHORS_A['oarlock'][0]:.0f}, {sets.ANCHORS_A['oarlock'][1]:.0f}); horizon y "
                       f"{sets.ANCHORS_A['horizon_y'][1]:.0f} at z 9000", font=_font(30), fill=_rgb(INK))
    p = OUT / "set_a_sheet.png"
    card.save(p)
    TIMES["set_a_sheet"] = time.perf_counter() - t0
    return p


# ---------------------------------------------------------------------- Set B

def sheet_b() -> Path:
    t0 = time.perf_counter()
    panels = []
    for t, label in ((0.2, "t 0.2  (surge low)"), (0.95, "t 0.95  (surge peak)"), (1.2, "t 1.2  (spill)"), (1.6, "t 1.6  (draining)")):
        cam = sets.B_CAMS["start"]
        pl = sets.set_b(t, cam) + sets.feet_b(t)
        panels.append((flat(pl, cam), label))
    W, H = 4300, 1300
    card, d = _card(W, H, "SET B  -  deck-level insert along the logs  (C2)")
    x = _panels(card, d, panels, 50, 130)
    L = sets.b_layers()
    sky, far = sets._b_sky_sea()
    items = [(sky, f"sky  z {sets.Z_B['sky']:.0f}"), (far, f"far sea  z {sets.Z_B['far_sea']:.0f}")]
    for spec in sets._b_band_specs():
        items.append((sets.band_sprite(spec), f"swell {spec.name}  z {spec.z:.0f}"))
    items += [(L["deck_far"].sprite, f"deck far + cabin  z {sets.Z_B['deck_far']:.0f}"),
              (L["deck_mid"].sprite, f"logs receding  z {sets.Z_B['deck_mid']:.0f}"),
              (L["logs_near"].sprite, f"log ends  z {sets.Z_B['logs_near']:.0f}"),
              (props.sprites()["surge_4"], f"surge (5 states)  z {sets.Z_B['surge']:.0f}"),
              (L["knot"].sprite, f"rope knot  z {sets.Z_B['knot']:.0f}")]
    d.text((x + 20, 130), "layers, far to near", font=_font(40), fill=_rgb(INK))
    _exploded(card, d, items, x + 20, 200, 6, cell=(380, 280))
    p = OUT / "set_b_sheet.png"
    card.save(p)
    TIMES["set_b_sheet"] = time.perf_counter() - t0
    return p


# ---------------------------------------------------------------------- Set C

def sheet_c() -> Path:
    t0 = time.perf_counter()
    panels = []
    root = sets.ANCHORS_C["captain_root"][:2]
    for sh, t in ((0.2, 0.3), (0.45, 1.0), (0.7, 1.6)):
        cam = sets.C_CAMS["start"]
        pl = sets.set_c(t, cam, shadow=sh) + _captain("back", t, root=root)
        panels.append((flat(pl, cam, bg=COBALT), f"shadow progress {sh}"))
    W, H = 3200, 1300
    card, d = _card(W, H, "SET C  -  from above, the shadow  (C5)")
    x = _panels(card, d, panels, 50, 130)
    L = sets.c_layers()
    items = [(L["bed"].sprite, f"sea bed  z {sets.Z_C['bed']:.0f}")]
    items += [(L[f"shark_{i}"].sprite, f"shadow sway {i}  z {sets.Z_C['shark']:.0f}") for i in range(3)]
    items += [(L["surface"].sprite, f"water marks  z {sets.Z_C['surface']:.0f}  (tint z {sets.Z_C['tint']:.0f})"),
              (L["raft"].sprite, f"raft edge from above  z {sets.Z_C['raft']:.0f}")]
    d.text((x + 20, 130), "layers, far to near", font=_font(40), fill=_rgb(INK))
    _exploded(card, d, items, x + 20, 200, 3, cell=(380, 440), bg=COBALT)
    p = OUT / "set_c_sheet.png"
    card.save(p)
    TIMES["set_c_sheet"] = time.perf_counter() - t0
    return p


# ---------------------------------------------------------------------- props

def sheet_props() -> Path:
    t0 = time.perf_counter()
    sp = props.sprites()
    W, H = 4300, 2900
    card, d = _card(W, H, "PROPS  -  whale test")
    rows = [
        ("gulls: wing states", [f"gull_{s}" for s in props.GULL_STATES]),
        ("spray: drops and flecks", [f"drop_{i}" for i in range(3)] + [f"fleck_{i}" for i in range(3)]),
        ("foam burst: 3 states (close / far LOD)", [f"foam_{i}" for i in range(3)] + [f"foam_far_{i}" for i in range(3)]),
        ("surge between logs: 5 states (low, rising, peak, spill, drain)", [f"surge_{i}" for i in (0, 1, 4, 2, 3)]),
        ("sun with stepped halo, clouds", ["sun", "cloud_a", "cloud_b", "cloud_c"]),
        ("hanging lantern, flying fish, captain's shadow", ["lantern", "lantern_far", "fish", "captain_shadow"]),
    ]
    y = 120
    for title, keys in rows:
        d.text((50, y), title, font=_font(34), fill=_rgb(INK))
        x = 50
        for k in keys:
            im = thumb(sp[k], (300, 300), bg=COBALT)
            card.paste(im, (x, y + 50))
            d.text((x, y + 60 + im.height), k, font=_font(22), fill=_rgb(INK))
            x += max(im.width, 120) + 30
        y += 430 if y < 2000 else 0
        if y > 2300:
            break
    # flock strip: the flock wheeling and then scattering (t = 0 .. 1.4 s, scatter at 0.6)
    strip = Image.new("RGB", (1500, 1150), _rgb(SKY))
    sd = ImageDraw.Draw(strip)
    for n, t in enumerate((0.0, 0.3, 0.6, 0.8, 1.0, 1.3)):
        pl = props.gull_flock(t, centre=(0, 0), z=0, n=5, radius=500, size=1.0, scatter_t0=0.6)
        im = Image.fromarray(preview(pl, (480, 540), (0, 0), 0.1, _rgb(SKY)))
        strip.paste(im, ((n % 3) * 500, (n // 3) * 570))
        sd.text(((n % 3) * 500 + 10, (n // 3) * 570 + 10), f"t {t}", font=_font(24), fill=_rgb(INK))
    card.paste(strip, (2750, 1500))
    d.text((2750, 1450), "flock: wheel, then scatter at t 0.6", font=_font(30), fill=_rgb(INK))
    p = OUT / "props_sheet.png"
    card.save(p)
    TIMES["props_sheet"] = time.perf_counter() - t0
    return p


# ---------------------------------------------------------------------- stage frames with depth of field

def stage_frames() -> list[Path]:
    out = []
    t0 = time.perf_counter()
    # C1 close-up: the head fills the frame, set thrown soft behind
    cam = Camera(x=-20.0, y=-980.0, zoom=2.3, focus_z=0.0, aperture=1.0)
    pl = sets.set_a(0.5, cam) + _captain("smug", 0.5)
    im = staged(pl, cam, scale=1.0, finish=True)
    p = OUT / "stage_c1_close.png"
    im.save(p)
    out.append(p)
    # C1 wide: the recommended end of the pull-out, mostly sharp
    cam = Camera(x=1500.0, y=-2300.0, zoom=0.12, focus_z=0.0, aperture=1.0)
    pl = sets.set_a(2.0, cam, light=True) + _captain("smug", 2.0, lod="wide")
    im = staged(pl, cam, scale=1.0, finish=True)
    p = OUT / "stage_c1_wide.png"
    im.save(p)
    out.append(p)
    # C5 high angle: focus pulled to the shadow, the captain's shoulder soft in front
    cam = Camera(x=40.0, y=200.0, zoom=0.75, focus_z=sets.Z_C["shark"], aperture=1.6)
    pl = sets.set_c(1.2, cam, shadow=0.5) + _captain("back", 1.2, root=sets.ANCHORS_C["captain_root"][:2], z=-150.0)
    im = staged(pl, cam, bg=COBALT, scale=1.0, finish=True)
    p = OUT / "stage_c5_high.png"
    im.save(p)
    out.append(p)
    # C2 deck insert at the surge's peak, focus on the log ends, knot soft in front
    cam = Camera(x=0.0, y=-150.0, zoom=1.04, focus_z=sets.Z_B["logs_near"], aperture=1.6)
    pl = sets.set_b(0.95, cam) + sets.feet_b(0.95)
    im = staged(pl, cam, scale=1.0, finish=True)
    p = OUT / "stage_c2_surge.png"
    im.save(p)
    out.append(p)
    TIMES["stage_frames"] = time.perf_counter() - t0
    return out


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv) or ["a", "b", "c", "props", "stage"]
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    sets.a_layers("close"), sets.a_layers("far"), sets.b_layers(), sets.c_layers(), props.sprites()
    print(f"sprites ready in {time.perf_counter() - t0:.1f}s")
    jobs = {"a": sheet_a, "b": sheet_b, "c": sheet_c, "props": sheet_props}
    for k in argv:
        if k in jobs:
            print("wrote", jobs[k]())
    if "stage" in argv:
        try:
            for p in stage_frames():
                print("wrote", p)
        except ImportError as e:  # staging being edited elsewhere
            print("stage frames skipped:", e)
    for k, v in TIMES.items():
        print(f"  {k:16s} {v:6.1f}s")


if __name__ == "__main__":
    main()
