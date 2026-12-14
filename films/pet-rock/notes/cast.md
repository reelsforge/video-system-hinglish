The supporting cast is finished and every proof listed in the brief is rendered. cast_test.mp4 went through the real stage renderer and I watched the frames. The laugh reads clearly as laughing: closed happy-arc eyes, open D-shaped mouths, brows raised, heads thrown back, and the cap man's glass tipping over.

Files (I wrote only inside the allowed paths):
- /Users/vivek/Desktop/Editing Work/video-system/toon/toon/films/pet_rock/cast.py is the character module. Its command line is `python -m toon.films.pet_rock.cast build [friends|buyer|child] | map | proofs`.
- /Users/vivek/Desktop/Editing Work/video-system/toon/toon/films/pet_rock/cast_proofs.py makes all the proof images and metrics.json.
- /Users/vivek/Desktop/Editing Work/video-system/toon/toon/films/pet_rock/cast_test.py is the test film module. Render it with `cd toon && PYTHONPATH=. uv run python -m toon.stage.render toon.films.pet_rock.cast_test --workers 3`, which takes about 20–50 s.
- The caches are in /Users/vivek/Desktop/Editing Work/video-system/films/pet-rock/fit/cast/: fit json, parts json, part map .npy, and sprite pyramids under sprites/. All are written atomically, and the keys hash the spec plus the code, so edits rebuild what they touch.

PUBLIC API: units and pivots
- **Units:** scale=1.0 makes the full source drawing about 1500 units tall (2336 source px; K = 1500/2336 units per px).
- **Pivot:** every function's x, y is where the character's main face centre lands. scale multiplies around that point.
- **Placement:** all parts come back as a list of Placed at one z. List order is draw order, so append the whole list where it belongs in the scene's layering.
- **Rotation:** positive is clockwise on screen.

1. `friends(mode="complain"|"laugh", *, x=0, y=0, z=0, scale=1, t=0, tip=0, table=True, tag="friends")`
   - The pivot is the woman's face, at source (925, 790).
   - There are three people (heavy, woman, cap). Each has a completed body, a head turning at the neck, and an expressive arm or hand. The table and three glasses are a separate front layer; `table=False` leaves them out so you can place them yourself.
   - **complain:** looping, offset nods and jabs. The woman's hand shakes, the heavy man pats his forehead, the cap man shakes his head, and the mouths swap between open and closed.
   - **laugh:** start t at 0 when the laugh begins. Heads go back and bounce and shoulders shake. The brows lift and rotate out of the frown over a skin backing, the eyes become closed arcs and the mouths open wide. The glasses jump, and `tip` 0..1 tips the cap man's glass over.
   - `friend(name, mode, ...)` returns one person. `friends_point(name)` gives a face centre in units relative to the pivot, for heavy, woman or cap. `friends_bounds(...)` gives the drawing extent.
2. `buyer(state="sceptical"|"impressed", *, x, y, z, scale, t, k)`
   - The pivot is his face, at source (1010, 800).
   - Parts: body/suit (extended about 430 units below the drawing's bottom edge), head, each brow, eyes, mouth, and the hand with the box (shoulder side completed).
   - **sceptical:** the box leans slowly toward his face and the eyes narrow over t.
   - **impressed:** k 0..1 blends in both brows up, wider eye openings with the lid line kept, mouth corners lifted and a small nod.
   - `buyer_point("face"|"box"|"hand")` and `buyer_bounds()`.
3. `child(*, x, y, z, scale, t, squeeze)`
   - The pivot is his face, at source (720, 800).
   - Parts: body, head, hair (completed skull under it), and arms plus box as the front part.
   - squeeze 0..1 squashes the box and arms and tilts the head into the box. A bounce and hair sway run on t.
   - `child_point("face"|"box")` and `child_bounds()`.
4. `prewarm()` builds or loads every fit, part and sprite cache. Call it before the render forks; my film module's `prewarm()` does this.

NUMBERS PER DRAWING (code redraw of all parts at rest against the source; figure only, cobalt ground)

| Drawing | Ink precision | Ink recall | SSIM | SSIM, figure only | SSIM at half size | dE | Build time |
|---|---|---|---|---|---|---|---|
| friends | 0.9875 | 0.976 | 0.857 | 0.796 | 0.926 | 5.25 | about 45 s |
| buyer | 0.9989 | 0.9989 | 0.887 | 0.852 | 0.954 | 4.00 | about 25 s |
| child | 0.9911 | 0.997 | 0.890 | 0.858 | 0.952 | 3.87 | about 21 s |

- The buyer matches the previous lead's precision and recall; full-frame SSIM is a little higher on buyer and child (0.887 / 0.890 against 0.87) and lower on friends (0.857).
- Friends is lower mainly because of the cap man's fine vest pinstripes and the woman's painted hair texture.

PROOF FILES (in films/pet-rock/out/cast/)
- **target_vs_code_{friends,buyer,child}.png:** the source on the left and the code redraw on the right, both on cobalt. diff_*.png are the error maps and metrics.json holds the numbers above.
- **parts_exploded.png:** every part separated with its completed hidden areas, so you can see what will be exposed when parts move.
- **friends_laugh.png:** six laugh frames at full size (t 0.04 to 0.96 s, tip 0 to 1). The first frame is the complain-to-laugh turn, and by the 0.17 s frame all three are clearly laughing.
- **friends_complain.png:** complain frames at half size.
- **buyer_child_poses.png:** the buyer sceptical at t=0 and t=4, then impressed at k=0.5 and k=1, plus the child at squeeze 0, 0.5 and 1 with hair sway.
- **cast_test.mp4:** 9 s, 24 fps, 1080×1920, 216 frames, rendered through toon.stage.render with 3 workers.
  - 0–2.5 s: complain, trucking across the three faces at zoom 1.6, clamped so the drawing's edges never show.
  - 2.5–3.6 s: laugh with a decaying camera shake while the glass tips.
  - 3.6–6.6 s: buyer, sceptical moving to impressed with a push-in from 0.95 to 1.45.
  - 6.6–9 s: child, a squeeze, release and re-squeeze with a slow push.

VISIBLE DEFECTS THAT REMAIN
1. The woman's hair is flatter and darker than the painted original. Its paint is as dark as the line ink, so I recoloured it and traced the lighter strands as lines, which is close but not the brushed texture.
2. The cap man's fine vest pinstripes are partly lost.
3. The heavy man's arm is cut at the drawing's left edge, as in the source, so don't frame past his left edge.
4. A small hair or brow wedge can show at the cap man's left brow when his head tilts back in the laugh. It is minor at normal framing.
5. The buyer's suit is extended only downward, by extruding the colour bands and running the pinstripes on. The extension is plainer than the drawn area, and there is nothing beyond the drawing's left and right edges.
6. The buyer has a small navy tick between his brows from the original drawing, which moves with the brow layer.
7. The child's arms-plus-box part cuts through the pyjama stripes. At full squeeze the warp falloff bends a few stripes slightly near the arms.
8. The eye, mouth, squeeze and hair warps are pre-rendered at fixed steps (buyer eyes in steps of 0.05; 6 squeeze levels; 8 hair phases), so very slow ramps can step a little.
9. The table has some faint dark speckle at its bottom corners and a slight blue edge on the left side of the glasses.
10. Completed hidden areas use flat fills plus cloned line work. They are correct where a part lifts a little, but they are not real drawing for large moves: heads back more than about 15° or arms far out of place.

WHAT THE DIRECTOR NEEDS TO PLACE THEM
- x, y is the face centre, not the feet or the frame centre. Use *_bounds() to get the drawing extent relative to that pivot, and the *_point() helpers to aim the camera at faces, the box or the hand.
- At scale 1 a drawing is about 1500 units tall and the full friends drawing is about 1120 wide. A 1080-wide portrait frame at zoom ≈1.07 fits all three friends; at 1.6 it frames one or two faces.
- Feed t in seconds per shot, and start laugh's t at 0 at the laugh beat. tip is separate, so you can time the glass yourself.
- The buyer needs t for the sceptical lean and k for the impressed reveal. In my test I run state="impressed" with k ramping from 0 to 1 starting at about 1.5 s into the shot.
- The child takes squeeze 0..1 directly, and release by bringing it back down.
- Everything is at one z, so keep the whole returned list together in the scene.
- Call `prewarm()` in the film's prewarm hook. The first cold build of all three drawings takes about 1.5–2 min; later runs load the memory-mapped sprites in seconds.
