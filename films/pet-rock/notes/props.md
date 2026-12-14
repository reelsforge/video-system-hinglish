The Pet Rock props are built and every proof is rendered. All of section A is fitted from the two drawings and all of section B is drawn in code. Everything renders through the stage, and the 11 s test film renders through `python -m toon.stage.render` with 3 workers. Some defects are still visible; they are listed at the end.

**Files written**
- `toon/toon/films/pet_rock/props.py` is the public module. It also re-exports section B.
- `props_gfx.py` holds the section B graphics.
- `props_fit.py` holds the part maps and the fit. Run it as `__main__` to refit both sheets with 2 processes in about 25 s.
- `props_kit.py` holds the shared helpers: the disk cache, placement, easing, SVG helpers and vector text traced from system fonts.
- `props_proof.py` makes the proofs. Run `python -m toon.films.pet_rock.props_proof [vs] [sheet] [close]`.
- `props_test.py` is the film module.
- Fit data, `metrics.json` and the sprite cache are in `films/pet-rock/fit/props/`. The cache is about 1.0 GB, written atomically and pruned.
- Proofs are in `films/pet-rock/out/props/`.

**Public API**
Every function takes `(x, y, z=0, scale=1, rot=0, t=0, ...)` and returns `list[Placed]`. Units are world units: 1 unit is 1 output px at zoom 1. The `NATURAL` dict holds the sizes.

Section A, fitted from the drawings:
- **`rock(..., shadow=True, roll=deg, glint=0..1, lift=0, travel=True, detail=2)`**
  - Pivot is the base centre. Natural size is 420 × 279.
  - The sprite is at 5 px per unit, so it stays crisp at 4× zoom.
  - `roll` is a true rolling contact: the base stays on the ground line and the rock travels by the arc length. One turn is 1096 units (`rock_roll_travel(360)`).
  - The glint is the stage's star flare, added on top. There is a multiply contact shadow. It has no face.
  - Helpers: `rock_size()`, `rock_roll_travel()`.
- **`box_closed(..., shadow=True)`**
  - Pivot is the base centre. Natural size is about 830 × 760.
  - `box_holes()` returns the air-hole centres and radii.
- **`box_open(..., rock=True, flaps=0..1, settle=0..1, rock_lift, rock_roll, glint)`**
  - Pivot is the base centre. Natural size is about 1030 × 940.
  - Layers, back to front: back wall, back bedding, rock, front wall, front bedding (shavings over the rock and the rim), three code-drawn springing shavings, then the flaps.
  - The flaps have 12 states plus open. Each is the fitted flap folded about its hinge in 3D, and the inner face is shaded once it turns past edge-on.
  - When the rock is lifted out you see a code-drawn nest of shavings where it sat.
- **`booklet(..., open=0..1, title=True, pages=6)`**
  - Pivot is the base centre. Natural size is 340 × 410.
  - The cover reads THE CARE AND TRAINING OF YOUR PET ROCK in Rockwell Bold inside a double rule frame, with a small rock icon.
  - The cover turns, then 6 pages riffle.
- **`dog(..., leash_to=(x, y), rate=3)`**
  - Pivot is the base centre. Natural size is 760 × 410, facing right.
  - 8 run states are made by bending the fitted legs, ears, tail and tongue at their joints, with stretch, squash and bob.
  - The leash is its own tiled strip running to any off-screen point.
- **`cat(..., narrow=None|0..1, flick=True, with_bowl=False)`**
  - Pivot is the base centre. Natural size is 450 × 600.
  - The tail tip flicks in 6 states. Lids narrow the eyes in 6 states, clipped to the eye shapes.
  - `bowl()` is separate: 260 × 140, pivot at the base centre. `bowl_offset()` gives its spot next to the cat.
- **`slipper(..., drip=True, period=1.5)`**
  - Pivot is the base centre. Natural size is 520 × 270.
  - It has the puddle, and one drip falls with a ring splash.

Section B, drawn in code:
- **`year_card(text="1975", x=540, y=360, t=...)`**
  - Screen-fixed, in output px, centred on the text.
  - Arial Rounded Bold in caption yellow with an outline and drop shadow. Text is up to 250 px tall and fitted within 900 px wide.
  - Pops in with an overshoot. Also works for "APRIL 1975".
- **`price_sign("$3.95", sway=2.5)`**
  - Pivot is the nail. Size is 350 × 290.
  - A red board with Rockwell price lettering on two strings. It swings.
- **`price_tag("1¢", flip=0..1, back="")`**
  - Pivot is the string's tied end. Size is about 190 × 70.
  - American Typewriter lettering. When flipped past halfway it shows `back`.
- **`command_card("SIT"|"STAY", t)`**
  - Pivot is the base centre. Size is 300 × 240.
  - A cream card with a red band on a small wooden easel. It pops in, then wobbles.
- **`tick(k)`**
  - Pivot is the centre. Size is 125 × 105.
  - 12 states; use k = frames/3 to draw it on over 3 frames.
- **`gold_star(k, tilt=0.85)`**
  - Pivot is the centre. Size is about 100.
  - Slaps on with a squash, then a flare passes over it.
- **`flower()`**
  - Pivot is the flower head. Size is 150 × 80. A daisy lying on its side.
- **`order_form(stamped=0..1, word="ORDERED")`**
  - Pivot is the centre. Size is 430 × 560.
  - Typed in American Typewriter: Pet Rock (boxed), 500, $3.95 each, Nov. 1975.
  - The stamp mark is a separate multiply sprite with uneven ink and dropouts, sitting at `STAMP_AT` and turned −11°.
- **`stamp(press=0..1)`**
  - Pivot is the centre of the rubber face. Size is 190 × 230.
- **`newspaper(headline="PET ROCK MANIA", spin=0..1)`**
  - Pivot is the centre. Size is 620 × 820.
  - The masthead is a made-up paper, "THE BAYSIDE HERALD", in Bodoni.
  - The headline is in Futura Condensed ExtraBold. There is a picture box containing the fitted rock and columns of grey dummy text.
  - The spin is 2.5 turns from tiny to full size.
- **`tv_frame(glare=1)`**
  - Pivot is the screen centre. The cabinet is 958 × 636 plus legs.
  - The screen is a rounded hole 640 × 480 (`TV_SCREEN`), with a multiply rim and an added glare.
- **`counter(value, digits=7, rate)`**
  - Pivot is the centre. With 7 digits it is 618 × 182.
  - The wheels roll like a real odometer, carrying over only while the wheel below passes 9→0. Positions are quantised to 1/8 digit.
  - Wheels turning faster than 10 digits a second show as a blur. Commas sit between every three digits.
- **`banknote(flip)`**
  - Size is 300 × 140. A generic green note with a "$" medallion; it does not copy real currency.
- **`banknotes(t, seed, n=22, width, height, depths)`**
  - A field of notes that wraps around and flutters down at several depths. It is deterministic.
- **`coin(tilt)`**
  - Size is 72. A copper coin marked 1¢.
- **`wrapping_paper(k, seed)`**
  - Place it over `box_closed`, with the same pivot and scale.
  - The outline comes from the drawing, with Christmas-tree and star paper in 3 colour schemes, a ribbon and a bow.
  - The bow pops off first. The left half tears away at k = 0.15 and the right half at k = 0.5, along a zigzag tear.
- **`cardboard_flat(k)`**
  - Uses `box_closed`'s pivot and frame.
  - 4 code-drawn states (flat net, walls at 50°, walls up, roof folding), and the 5th state is `box_closed` itself. Each new state lands with a squash.
- **`air_hole_pop(k, r=21)`**
  - Pivot is the hole centre. The hole opens, burst lines appear, and the punched-out disc flies off.
- **`end_card(line1, line2, t)`**
  - Screen-fixed, full frame. A cream 1970s card with a double rule and Rockwell Bold lettering, the last word of each line in red.
  - There is a rock icon over line 1 and a box icon over line 2. Line 1 lands at 0.2 s and line 2 at 1.1 s.

`prewarm(detail=1)` builds every sprite in sections A and B into the disk cache. `props_test.prewarm` calls it.

**Measurements** (`toon.draw.fit.measure`, also in `fit/props/metrics.json`)

| Sheet | SSIM | SSIM figure | Ink precision | Ink recall | dE |
|---|---|---|---|---|---|
| props_rock | 0.943 | 0.881 | 0.999 | 0.910 | 3.2 |
| props_pets | 0.882 | 0.729 | 0.996 | 0.970 | 6.2 |

Ink recall for each part:
- The box parts, booklet, dog, leash and cat are all between 0.985 and 1.0.
- The slipper is 0.942.
- The bowl is 0.641.
- The rock itself is 0.551.

**What each proof shows**
- `target_vs_code.png`: each drawing beside its code redraw at the same size, with the numbers above. `diff_rock.png` and `diff_pets.png` are the difference maps.
- `props_sheet.png`: 42 labelled cells covering every function and its key states, all rendered through the stage compositor.
- `rock_closeup.png`: the rock at camera zoom 4 in a 1080×1920 frame. It is crisp, with clean edges and no visible pixels.
- `props_test.mp4`: 11 s, 264 frames at 24 fps, 1080×1920. In order:
  1. The wrapping paper rips off the box, with "1975".
  2. The flaps open on the rock, which glints.
  3. The rock rolls once and stops under the $3.95 sign, with the camera following.
  4. SIT and STAY cards pop in with drawn-on ticks, plus the 1¢ tag, a gold star and a flower.
  5. The booklet cover turns and the pages riffle.
  6. The stamp comes down, the camera shakes, and ORDERED appears.
  7. The newspaper spins in.
  8. The counter races to 1,000,000 under falling notes.
  9. Dog, cat and slipper together.
  10. The end card.

**Defects still visible**
1. Rock hatching:
   - The fit missed most of the fine hatching on the lower rock (ink recall 0.55 for the rock), so the code rock is cleaner than the drawing.
   - I removed the fit's specks, but one small ink spur is left on the bottom outline at close-up.
   - The edge between the light and dark grey is slightly jagged at 4× zoom.
2. Bowl: the inner rim lines are thinner than in the drawing (recall 0.64).
3. Closed box: a speckled patch on the right roof slope, copied from texture in the drawing.
4. Box flaps while folding:
   - The right flap's edge that touched the shavings shows a jagged, chewed ink edge.
   - A small sliver line stays at the back right of the rim.
   - The fully shut flaps look flat and overlap roughly. They read as shut, not as a neat fold.
5. Shavings nest: the code-drawn nest seen when the rock is lifted out is busier and more regular than the drawn shavings.
6. `cardboard_flat`:
   - The flat net and the 50° state are geometric, with no hand texture, and the 50° state's perspective is odd. The fold ends on the real fitted box.
   - At k = 0.25 the walls stick outside a 0.9-zoom frame.
7. `wrapping_paper`:
   - The paper outline only follows the box loosely (the handle notch is softened).
   - At k = 0 a sliver of bare box shows along the tear line.
8. Counter: when spinning fast, the blurred wheels are a generic grey smear.
9. Test film staging:
   - In the open-box beat the left flap goes slightly past the frame edge.
   - The stamp passes over the ORDER FORM heading on its way down.
   - The end card is blank for its first 0.2 s.
   - The film is a test reel with no audio.
10. Booklet: when the cover is fully open, its inside is plain cream. Page text is grey bars only.

All on-screen text was checked by eye in the renders and is spelled correctly and sits inside its object: 1975, APRIL 1975, $3.95, 1¢, SIT, STAY, ORDER FORM, ORDERED, THE CARE AND TRAINING OF YOUR PET ROCK, THE BAYSIDE HERALD, PET ROCK MANIA, and the two end-card lines.
