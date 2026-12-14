sets_b is done. It covers the beach, the gift store, Christmas morning and the code-drawn TV studio, with every proof file listed below and a 13.5 s test video. The layered rest renders come out at ink precision 0.965–0.989 and recall 0.776–0.806. That is below the 0.995 / 0.973 the previous sets reached; the recall here is capped by our own single-plate fits (0.79–0.84).

Files (written only inside the allowed paths):
- toon/toon/films/pet_rock/sets_b.py — the module
- toon/toon/films/pet_rock/sets_b_proof.py — the proof generator (`python -m toon.films.pet_rock.sets_b_proof [target|layers|stage|all] [beach,store,xmas]`)
- toon/toon/films/pet_rock/sets_b_test.py — the test film
- Fits and caches: films/pet-rock/fit/sets_b/. The sprite cache is keyed by a hash of sets_b.py, so any edit to that file rebuilds every sprite (beach about 95 s; store and xmas about 20 s each when the fits are cached). I deleted the stale-hash cache files; 503 MB remain.

PUBLIC API
- `beach(t, cam=None, *, rest=False, hero_gap=True)`. With hero_gap the painted hero boulder (stone_E) is left out unless rest=True, so the film's rock prop can go in its spot.
- `store(t, cam=None, *, drawer=0.0, keys=0.0, sign=True, shelf_boxes=True, rest=False)`. shelf_boxes takes True (all shown), False (none) or a set of slot indices to HIDE.
- `xmas(t, cam=None, *, rest=False, fg=True, fg_zoom=3.2, fg_at=None)`. The foreground tree pieces sit at the frame corners when the camera is centred on fg_at at zoom fg_zoom. Pass the shot's key camera. Use fg=False for wide shots.
- `tv_studio(t, cam=None, *, rest=False)`
- `shelf_box_slots()`: 30 dicts with index (row*6+col, rows top to bottom), row, col, x, y, w, h, z (325), bottom_y and behind_register. Slots 21, 28 and 29 are behind the register and are drawn as copies of a neighbouring box.
- `safe_bounds(set_name, zoom, margin=30, roll=0)` returns per-layer camera-centre limits plus "camera" = (x0, x1, y0, y1); None means unbounded. `clamp(set_name, cam, margin)` moves a camera inside them.
- `cull(placed, cam)` drops off-screen sprites. `prewarm(sets)` builds every sprite once, with atomic npz/json writes.
- Also exported: SET_FN, STAGE_BG, ANCHORS, FOCUS, fg_positions, layer_world_box, drawer_sprite, shelf_box_slots.

Life in each set:
- Beach: surf bands drift and the foam rolls in and fades; the cloud drifts; a 6-state heat-shimmer warp on the headland and the far shingle; stone glints and sea sparkles ("add").
- Store: falling snow in the window; garlands sway (8 states); baubles swing and glint; a glass reflection sweeps across the counter every 5 s. The till drawer has 12 states: its front slides toward the camera and grows, revealing a dark cavity and a tray of coins and notes. Keys and the price flag jump with `keys`. The bays behind the boxes are drawn as dark back boards.
- Xmas: snow outside; the fire cycles 4 warped states, with an "add" glow on the hearth and the carpet; every fitted bulb has its own glow on its own phase; tinsel glints; stockings sway; a lamp glow.
- TV studio: pleated curtain with valance, striped panel with a sunburst, potted plant, couch back, and two drifting additive spotlight cones.

ANCHORS (world units)
- beach.hero_stone: x -98.6, y 600.7, z 0 (contact point); centre (-98.6, 504.3); width 362 units; scale 0.862 for a 420-unit rock prop.
- beach.sack: (342.9, -138.6), z 595, mouth width 271. beach.cart: (314.3, -474.3), z 2400. beach.horizon_y: -538.6.
- store.counter_top_left: (-500.0, 448.6), z 10, box_w_units 125. store.counter_top_right: (164.3, 447.1), z 10, box_w_units 125.
- store.register: (364.3, 297.1), z 15, 371×314 units.
- store.drawer: (288.6, 395.0), z 12, 186×57 units, travel 45.7.
- store.sign_board: rect x -191.4..277.1, y -645.7..-495.7, z 200 (blank cream field; put text at z 199).
- store.buyer_bust: (-85.7, 461.4), z 60, head about 150 units.
- xmas.box_spot: (-78.6, 397.1), z 0, scale 1, box 300 units (contact point).
- xmas.child_bust: (-142.9, 511.4), z -60, head about 260 units.
- xmas.tree: (-328.6, -460), z 800. xmas.fire: (457.1, -145.7), z 660.
- tv.bust: (0, 960) bottom, z 0, head_y -120, head about 330 units, in front of the couch (z 60).

FOCUS (z values)
- beach: near_stones -240, stone_B -165, hero 0, stone_F 9.5, stone_D 123, sack_front 595, sack_back 981, mid_stones 579, cart 2400, shore 5600, surf 7000, sea 13000, headland 25000, sky 60000.
- store: floor -300, counter_front -20, box_line 10, drawer 12, register 15, counter_top 40, buyer 60, sign 200, garland 230, window 260, boxes 325, shelf 330, wall 420, street 3000.
- xmas: fg_bauble -380, fg_branch -300, child -60, paper -50, box_spot 0, armchair 10, carpet_mid 310, presents 330, fireplace 650, tree 800, lamp 860, window 950, outside 6000.
- tv: bust 0, couch 60, plant 200, panel 420, curtain 600.

safe_bounds "camera" (x0, x1, y0, y1)
| zoom | beach | store | xmas |
|---|---|---|---|
| 1 | -313, 93, –, 268 | -231, -36, -181, 210 | 53, -53, -257, 212 |
| 2 | -596, 501, –, 759 | -454, 312, -826, 597 | -256, 368, -985, 630 |
| 3 | -690, 647, –, 923 | -524, 424, -1053, 718 | -347, 445, -1245, 764 |

The beach has no practical upper limit on y. At zoom 1 the xmas set cannot pan sideways at all (x0 > x1), so clamp() centres it there.

THE NUMBERS
Layered rest composite vs painting, with our own single-plate fit in brackets:
| set | layers | SSIM | ink precision | ink recall | colour error /255 (dE) |
|---|---|---|---|---|---|
| beach | 24 | 0.754 (0.776) | 0.965 (0.996) | 0.806 (0.837) | 12.3 (7.0) |
| store | 48 | 0.774 (0.802) | 0.988 (0.997) | 0.778 (0.793) | 14.4 (9.2) |
| xmas | 21 | 0.726 (0.733) | 0.989 (0.990) | 0.805 (0.803) | 15.1 (11.5) |

The test film renders in 225 s with 3 workers (0.70 s/frame).

PROOF FILES (films/pet-rock/out/sets_b/)
- beach/store/xmas_target_vs_code.png: the painting, the layers reassembled at rest, and the difference map, with the numbers above.
- beach/store/xmas_layers.png: every layer alone, far to near, with the painting's frame in red, so extensions and completions are visible.
- tv_studio.png: the code-drawn studio at zoom 1.
- store_register_3x.png: the register at zoom 3, focus z 15, with a grey box on the counter line.
- xmas_box_spot_4x.png: the box spot at zoom 4, focus z 0, with the 300-unit grey box (at 4× it is wider than the frame).
- sets_b_test.mp4: 324 frames, 24 fps, 1080×1920, 16 MB.
  - 0–36: TV studio with a grey stand-in bust.
  - 36–132: location blur-whip into the beach, surf and shimmer, push to the hero spot with a grey stand-in rock, focus 300→0 at aperture up to 1.5.
  - 132–228: blur-whip into the store, truck along the counter, the drawer fires twice (frames 150 and 190) with keys and flag, column 2 of the shelf empties box by box from frame 160.
  - 228–324: blur-whip into xmas, rack focus from z -380 to 0, push 2.2→2.8, grey box on the spot.
  - I looked at frames 10, 40, 80, 110, 130, 165, 200, 260, 290 and 320 at full size.

REMAINING VISIBLE DEFECTS
1. Beach: the cast shadows under the big boulders belong to the ground strips, so the shadow edges are slightly lost in the rest render (red rims in the difference map).
2. Beach: below the painting's bottom edge, and at zoom 2+ on the nearest strip, the cloned shingle reads as flat purple and tan shards rather than whole pebbles.
3. Beach: a thin crisp sliver shows at the left frame edge in mid-push frames.
4. Beach: with hero_gap the spot shows completed shingle with a seam where the boulder was. The grey stand-in rock looks pasted on (it's only a placeholder).
5. Beach: the shore line has a small blue notch at the far left.
6. Store, register at 3×: the keys are a heavy tangle of black oval strokes; the scrollwork is OK.
7. Store: the open drawer's tray draws just above the nameplate and is only a rough illusion, not a convincing slide-out.
8. Store: a few short vertical ink ticks stick up from the counter-top glass edge on the left.
9. Store: the floor's window-light patches come out saturated orange instead of a soft pale red.
10. Store: the green skirting and the shelf box dots are partly missing ink (red in the difference map).
11. Xmas: the ceiling's dark streak hatching right of the tree is under-inked (red block at the top of the difference map). There is a small black flat patch left of the armchair by the fireplace bricks.
12. Xmas: the foreground tree pieces are small and barely read in the test video. I shrank them after the first version covered half the frame, and their oval cut is feathered. They need per-shot tuning with fg_zoom / fg_at.
13. Xmas: crumpled paper near the presents is now its own piece at z 290. The near paper pile (z -50) is still one flat card, so it slides as a unit.
14. TV studio: simple and flat by design; the panel's sunburst rays have no fill variation.
15. Whip frames were spot-checked only (130 looks right). I did not check every frame for edges entering at the frame border under clamp() at zooms other than those used.
