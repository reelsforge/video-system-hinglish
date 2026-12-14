Both sets are built, alive and proofed. Everything is under `toon/toon/films/pet_rock/sets_a.py` (sets) and `toon/toon/films/pet_rock/sets_a_test.py` (test reel). Fits and caches are in `films/pet-rock/fit/sets_a/` and proofs in `films/pet-rock/out/sets_a/`. No stage, draw, gen_test or other film files were edited. No image or video generation was used. I never ran more than 3 processes.

**Public API (sets_a)**
- `bar(t, cam=None, *, bar_top=True, table=True, stool=True, rest=False) -> list[Placed]`
  - Layers, far to near (z): back_wall 950, shaft glow and motes 900–940, floor 760, left_wall 740, jukebox 700, table and chairs 650, ceiling 620, smoke 640, shelves and mirror 560, fan_blades 550, fan 540, lamp_3 470, cabinets 400, lamp_2 380, lamp_1 200, bar_top −150 (built at 3×, extended left, right and below), stool −330.
  - Life:
    - The fan turns through 6 warped blade states, 12 per second.
    - The painted smoke drifts up and fades in a cross-fade, and three new procedural curls rise.
    - The light shaft breathes ("add" glow) and has 70 dust motes that twinkle.
    - Each lamp sways about its hook with an "add" glow that flickers.
    - 16 bubbles rise in the beer.
- `desk(t, cam=None, *, mode="night"|"sunset", typing=0.0, paper=0.0, lamp=1.0, chair=True, rest=False) -> list[Placed]`
  - Layers: sky 3000, wall/cork board 360, curtain 320, floor 140, lamp 45, paper 22, typewriter 20, keys 18, carriage 17, desk_top 0 (3.6×, extended right), mug −8, drawers −30, rug −90, wastebasket −170, chair −260.
  - typing: key jitter (6 states), type bars flick, the carriage steps left and returns, and typed rows appear.
  - paper: feeds the sheet up.
  - lamp: controls the pool colours, the "add" glows (pool, cone, bulb) and the 46 dust motes in the beam.
  - The mug steams.
  - sunset: the sky is repainted in orange-to-salmon bands with a low sun and the trees recoloured. Shadow and lit palettes are recoloured in code, warm light falls across the wall, desk and floor, and the lamp is off.
- `paper_ball(k, seed=0)`: arcs a crumpled ball from the typewriter into the wastebasket, spinning, from z 30 to z −168. k runs 0..1.
- `aim(x, y, z, zoom) -> (cam.x, cam.y)`: the camera centre that puts a world point at depth z in the middle of the frame. Use it for pushes; the plain `cam.x = x` is only right at z=0.
- `safe_bounds(S, zoom, margin=24, roll=0)["camera"]` returns `(x0, x1, y0, y1)`:
  - bar at 1×: (−230, 110, −194, 108); at 3×: (−722, 391, −950, 599); at 5×: (−828, 441, −1109, 685)
  - desk at 1×: (14, 150, −214, 120); at 3×: (−362, 500, −1030, 645); at 5×: (−437, 568, −1205, 741)
- Also: `clamp(S, cam)`, `cull(placed, cam)`, `prewarm(sets=("bar","desk"))` (atomic disk cache plus in-memory cache, safe to fork after), and `SET_FN`, `STAGE_BG`, `ANCHORS`, `FOCUS`.

**ANCHORS** (world units, then painting px)
- bar:
  - rock_spot (−185.7, 550.7, z −150), px (500, 2115). Scale 1, rock width 150 units; it sits on the bar top, left of the ashtray.
  - gary_bust (−114.3, −374.3, z 60), px (600, 820). Head 900 units; the bar top hides him below y≈345.
  - friends (296.4, 254.3, z 640), px (1175, 1700). Group width 440, table top y 34.3; use `table=False`.
  - fan (289.3, −735, z 545).
  - lamp_1 (−314.3, −531.4, z 200), hook (−298.6, −1174.3).
  - lamp_2 (−114.3, −360, z 380), hook (−109.3, −830).
  - lamp_3 (0, −252.9, z 470), hook (−0.7, −572.9).
  - ashtray (60.7, 443.6, z −150). glass (289.3, 368.6, z −150). window (428.6, −252.9, z 950). jukebox (−50, −17.1, z 700).
- desk:
  - lamp_pool (28.6, 132.9, z 0), px (800, 1530). Scale 1, rock width 120.
  - desk_left (−235.7, 286.4, z 0). desk_right (257.1, 182.9, z 0). rug (421.4, 754.3, z −90).
  - window_sill (350, −275.7, z 355).
  - gary_window (85.7, 468.6, z 300): soles of a 900-tall figure; the head top is at about y − 900.
  - typewriter (−264.3, 40, z 20), strike (−266.4, −107.1).
  - wastebasket (−435.7, 554.3, z −170). mug (414.3, −10, z −8).

**FOCUS** (z values)
- bar: stool −330, bar_top −150, subject 60, lamp_1 200, lamp_2 380, cabinets 400, lamp_3 470, fan 545, shelves 560, table 650, jukebox 700, floor 760, back_wall 950.
- desk: chair −260, wastebasket −170, rug −90, drawers −30, lamp_pool 0, desk_top 0, subject 0, typewriter 20, lamp 45, floor 140, gary_window 300, curtain 320, wall 360, window 360, sky 3000.

**Numbers** (rest render vs painting)

| Set | SSIM | Ink precision / recall | Line ink (L<22) P / R | Colour error (MAE RGB) | ΔE | Single-plate fit (SSIM, P/R) |
|---|---|---|---|---|---|---|
| bar (ink_L 22) | 0.792 | 0.932 / 0.973 | 0.9955 / 0.903 | 10.5 | 7.60 | 0.797, 0.906 / 0.976 |
| desk (ink_L 34) | 0.842 | 0.995 / 0.791 | 0.952 / 0.990 | 9.7 | 6.70 | 0.838, 0.997 / 0.794 |

- The low desk recall (0.79) is a limit of the fit (the plain fit gets 0.794 too), not of the layering.
- I added two code passes:
  - Desk: dark painted shadows that the ink threshold had turned solid black are traced and given the painting's colour. This is why desk SSIM beats the plain fit.
  - Bar: the wisps of painted smoke are traced from the painting as their own layer, and the dark floor patches are recovered as fills.
- Test render: 264 frames in 91 s with 3 workers, about 0.35 s per frame.

**Proof files** (`films/pet-rock/out/sets_a/`)
- `bar_target_vs_code.png`, `desk_target_vs_code.png`: painting | layers rebuilt at rest | difference map, with the metrics above.
- `bar_layers.png`, `desk_layers.png`, `desk_layers_sunset.png`: each layer alone with its z, scale and how much was completed or extended; the painting's frame is outlined in red.
- `bar_top_3x.png`: full 1080×1920 frame at 3×, grey placeholder rock on rock_spot, bar top and brass rail sharp, shelves blurred behind.
- `desk_lamp_pool_5x.png`: 5×, aperture 3, rock in the pool. The pool fills the frame; the edge of the typewriter and the room are blurred.
- `desk_sunset.png`: the whole desk at sunset, with a small placeholder on the sill.
- `sets_a_test.mp4` (11 s, 24 fps, 1080×1920, 14.9 MB):
  - Frames 0–119, bar: drift, rack focus from bar top to back wall, then a push to the rock spot at 3×.
  - Frames 120–203, desk at night: typing with the carriage stepping, rows appearing and the page feeding; a ball thrown into the basket (frames 134–156); then a push into the lamp pool at 5× with shallow focus.
  - Frames 204–263, desk at sunset: slow pull-out from 1.55× to 1×.
- The film module is `toon/toon/films/pet_rock/sets_a_test.py`; render it with `PYTHONPATH=. uv run python -m toon.stage.render toon.films.pet_rock.sets_a_test --workers 3`.
- The sprite cache in `fit/sets_a/cache` is about 1.4 GB, rebuilt clean. Most of it is the 3× bar top and the 3.6× desk top with their mips. `prewarm()` takes about 50 s cold.

**Remaining visible defects**
1. Bar light shaft at rest: the fitted shaft is a flat grey-tan slab with a ragged left edge on the back wall. In motion the "add" glow and motes sit over it but don't hide the edge.
2. Bar smoke: the traced painted wisps are thinner and more broken than the painting's soft smoke, and the procedural curls are generic ribbons. This is the weakest part of the bar.
3. Bar: patches of the ceiling and back wall near the smoke are slightly mottled where the fit merged smoke into the ceiling colour. Table and chair ownership is a little ragged at the chair feet. A faint line where the shelves and left wall meet (x≈482) can show at high zoom.
4. Bar top at 3×: the highlight bands have blocky, posterised edges (that's how the fit reads them). The mirrored extension below the rail shows a seam in the plank lines if the camera goes low; the proof camera is placed to avoid it. The ashtray's cast shadow is a grey-teal blob.
5. Desk floor: the chair's cast shadow and the floor around the rug are speckled with dark blots, in both night and sunset. The wall shadow behind the lamp, and a dark patch at the window's lower right at sunset, have mottled edges.
6. Desk at 5×: the desk's front edge and drawers at the bottom of the frame show a stair-stepped dark band. It is partly blurred; aiming 60 units higher keeps most of it out. The typewriter keys are blobby when magnified, but they are always blurred in that shot.
7. Desk: a faint pale outline runs along the typewriter's right side where it meets the pool region.
8. Desk sunset: the sun-light shapes are hard-edged parallelograms. They read as painted but not soft. The inside of the lamp shade stays fairly light with the lamp off.
9. Mug steam reads as thin white scribbles over the window, not soft vapour.
10. The paper ball's arc passes in front of the cork board. That is plausible, but it is small and quick, and it is never seen landing in the basket in the test reel.
11. ink_L stays at 22 for the bar and 34 for the desk. The desk's dark shadows are now recoloured, but some true thin lines merged into shadows came out softer.
