Gary is built and drawn entirely by code from our own drawings. No generation was used and nothing touched the network. Every process used 3 workers or fewer. I wrote only in toon/toon/films/pet_rock/gary*.py, films/pet-rock/fit/gary/ and films/pet-rock/out/gary/.

The busts do not reach the captain's 0.999 precision / 0.995 recall: they land at 0.988–0.993 and 0.962–0.988. SSIM (0.86–0.89 full size) is about equal to the captain's 0.87. The figure's SSIM (0.948) is above the captain's.

FILES
- /Users/vivek/Desktop/Editing Work/video-system/toon/toon/films/pet_rock/gary.py: bust fit, part maps, sprites and the public API. `python -m toon.films.pet_rock.gary fit` refits everything.
- /Users/vivek/Desktop/Editing Work/video-system/toon/toon/films/pet_rock/gary_fig.py: the figure rig. It is also reachable through gary.figure and gary.figure_point.
- /Users/vivek/Desktop/Editing Work/video-system/toon/toon/films/pet_rock/gary_proof.py: measurement and proof sheets. Run `python -m toon.films.pet_rock.gary_proof all`.
- /Users/vivek/Desktop/Editing Work/video-system/toon/toon/films/pet_rock/gary_test.py: the test film module. To render it:
  `cd toon && PYTHONPATH=. uv run python -m toon.stage.render toon.films.pet_rock.gary_test --workers 3` (about 35 s).
- Fit data: films/pet-rock/fit/gary/ holds raw_<expr>.json, register_<expr>.json, tired_ext.png (the master extended 1020 px down), backing.json, figure/raw_orig.json, figure/raw_completed.json and figure/figure_completed.png. Sprite caches are in fit/gary/sprites/; npy files and pyramids are written atomically through spritecache._save.

PUBLIC API (units: 1 unit = 1 output px at zoom 1 on z = 0, in a 1080×1920 frame)
- `EXPRESSIONS = ("tired","idea","grin","blink")`
- `bust(expr="tired", *, state=None, moves=None, x=0, y=0, z=0, scale=1.0, rot=0, t=0, stretch=1.0, tag="gary") -> list[Placed]`
  - Pivot: (x, y) is the face centre, which is source pixel (852, 905) of the master drawing.
  - scale 1.0: chin to crown is 900 units. Measured at scale 1: crown (27, −489), chin (−1, 407).
  - rot: degrees, clockwise.
  - state: {group: expr} swaps parts between expressions. Groups are hair, sideburns, neck, face, collar, jacket, eye_l, eye_r, brow_l, brow_r, nose, moustache, mouth, plus the aliases "eyes" and "brows".
  - moves: {group: (dx, dy, deg)} in units; "face" moves all head parts together.
  - t (seconds) drives breath (scale ±0.25%, collar/jacket/neck lift) and a rigid hair+sideburn sway.
  - stretch: scale_y of the mouth/jaw part.
  - Sprites are 2 px per unit, so they stay sharp up to scale × zoom ≈ 2.
- `bust_point(name, expr, **same args)`: eye_l, eye_r, mouth, nose, brow_l, brow_r, chin, crown.
- `bust_bounds(x, y, scale, rot)`: the world box inside the drawn card. At scale 1 it is (−461, −493, 483, 1332). The jacket and shirt are extended 1020 source px, about 555 units, below the drawing. The camera must stay inside x0..x1 and above y1; above the hair is just background.
- `blink_state(t, times, fps=24)`: returns {"eyes": "blink"} for frames 1–2 after each time. Frames 0 and 3 use the tired (half-lid) eyes, so 2 frames are closed and the tired lid frames act as the half-closed ones. Merge it into state.
- `prewarm()`: builds every bust and figure sprite before workers fork.
- Figure:
  - `figure(pose, *, x, y, z=0, height=900, flip=False, t=0, k=1.0, tag="gary_fig")`. (x, y) is the soles point; height is crown to soles in units.
  - `figure_point("head"|"box"|"feet", pose, same kwargs)`.
  - `gary_fig.figure_bounds(...)` gives a rough box.

NUMBERS (F.measure against each drawing; precision / recall / SSIM full size / SSIM half size / dE)
- tired: 0.9928 / 0.9884 / 0.859 / 0.934 / 4.98
- idea: 0.9926 / 0.9772 / 0.884 / 0.939 / 4.95 (shares collar, jacket, neck with the master)
- grin: 0.9877 / 0.9667 / 0.876 / 0.924 / 5.94 (also shares hair)
- blink: 0.9891 / 0.9620 / 0.887 / 0.926 / 5.86 (11 parts shared with tired)
- figure, rest pose: 0.9933 / 0.9654 / 0.948 / – / 5.65
- Why recall falls short: sharing master parts across expressions is required for mixing without jumps. Where the drawings differ under those shared parts (blink especially), the metric counts the difference as lost ink. Recall is also lost on fine hair and wrinkle hatching. Precision loss is mostly line-width differences.

PROOF FILES (films/pet-rock/out/gary/)
- target_vs_code.png: each of the 4 busts, drawing beside code render, on cobalt.
- mix_sheet.png: 12 mixes and moves at full size:
  - blink eyes on idea; idea brows on tired; idea brow_r only on tired; grin eyes on tired
  - tired with moustache up and jaw down; grin with jaw down and moustache up; tired moustache tilted 4°; tired jaw stretched 1.05
  - idea with the grin mouth; grin with the tired mouth; tired brows up 14 and tilted; tired eyes moved 6 right
- diff_<expr>.png and diff_figure.png: red = ink lost, blue = ink added.
- metrics.json: all the numbers above.
- figure_target_vs_code.png: drawing beside the rest-pose code render.
- figure_poses.png: stand t=0, stand t=1.3, lift_box k=0.5, lift_box k=1, look_down k=1, and lift_box k=1 flipped. Green rings mark the head, box and feet points.
- gary_test.mp4: 8.0 s, 24 fps, 1080×1920, 192 frames.
  - 0–4.5 s: bust at scale 1.3 with a slow push-in from zoom 1.0 to 1.42, clamped to the card.
    - tired, then a blink at about 1.1 s
    - idea at frame 46, with a small brow pop and settle
    - grin at frame 80, with a jaw drop, a moustache kick, a stretch bounce and a head tilt
  - Zoom whip to the figure at height 1560.
  - 4.5–8 s: stand, then look down and back up, then lift the box to face height and hold.

VISIBLE DEFECTS THAT REMAIN
1. Big brow lifts open a gap on idea. The idea brow_l's underside is the upper lid, so raising the idea brows by more than about 2 units opens a strip of eye white and skin under the brow (mix sheet tile "idea brows on tired"; the video before I removed the lift). The film's brow pop now only overshoots downward. Keep upward idea brow moves at 2 units or less; tired brows tolerate about 14.
2. Cross-expression mixes show seams. idea brows on tired leaves a small skin notch beside the inner brow (mix sheet tile 2). "grin + tired mouth" shows brown blotches on the cheek beside the moustache and a stepped edge at the nose base (mix sheet row 4, tile 1). Same-expression moves are clean.
3. Lilac slivers at the inner eye corners during the blink (video frames 27–28, beside the nose bridge). The tired eye white leaks from the face part.
4. The figure's completed jacket shows a straight vertical edge where the box used to be. It is visible only when the box is lifted (figure_poses lift_box tiles; video frames 170+, right side of the torso). The corduroy behind the box is continued vertically with repeated rows, so it reads slightly streaky.
5. The figure's upper arm is synthetic: a plain tapered corduroy tube. Mid-lift (k 0.3–0.7) it reads as a stiff tube, and the arm's sleeve has no elbow crease.
6. A few small dark specks remain along the figure's left sleeve and the jacket hem (figure_target_vs_code, left edge at about y 1000–1400 source px).
7. The grin's left jaw outline has a small jag near the cheek fold (video frame 84 at about x 190, y 1380).
8. Fine hatching (hair, wrinkles) is slightly simplified compared with the drawings: lines are smoother and a few short ticks are lost. This is where the recall goes.
9. The figure's head point sits on the left eye rather than the nose (HEAD_C is (680, 330) source px). It is fine for framing; add about 30 units down if you want the nose.

PLACEMENT NOTES FOR THE DIRECTOR
- Bust:
  - Pivot is the face centre. At scale s the head is 900·s units tall and the card is about 950·s wide.
  - At zoom 1 the card sides fill a 1080-wide frame only when s ≥ 1.2, so use s of 1.25 or more, or clamp with bust_bounds (gary_test.BustCam shows how).
  - Sprite sharpness holds up to scale × zoom ≈ 2.
  - Keep rot within ±3°. Keep moves of about 10 units or less on eyes, nose and moustache, and ±10 on mouth/jaw dy. Keep stretch at 1.08 or less.
  - Don't use the "face" move as a big head bob: beyond about 6 units it uncovers background at the jaw edge, because the backing sits under the features, not under the outline.
- Figure:
  - (x, y) is the soles. height is crown to soles; at 900, the soles-to-head-point distance is 792 units.
  - Sprites are about 3 px per unit at height 900, so they stay sharp up to about height 1800 at zoom 1.
  - Point positions at height 900, relative to the soles:
    - stand: head (−38, −793), box (61, −571)
    - lift_box k=1: box (94, −719), level with the chin
    - look_down k=1: head tilts about 7° toward the box side and moves slightly down and forward; the body leans 0.8°
  - k is clamped to 0..1 and eased (smoothstep). The upper arm is left out when it is not raised.
  - The poses are separate. To chain them without a snap, go from one pose at k = 0 to another at k = 0: stand, look_down k 0→1→0, then lift_box k 0→1. gary_test does this.
  - The legs are static, and the weight shift is only a ±0.5° lean of the upper body. Don't walk him.
  - flip=True mirrors him to face screen left and mirrors the points too.
  - The box also swings about ±0.6° by itself on t.
  - prewarm() must run before the renderer forks; the test film's prewarm does this.
- Implementation note: the figure fit pool uses spawn, because forked workers deadlocked after cv2 and BLAS work in the parent.
