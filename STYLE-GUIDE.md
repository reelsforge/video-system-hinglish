# Style guide and targets for the cartoon-short system (version 2)

Version 2 replaces the first guide. It is built from three sources:

- the TOON guide the client shared, saved in `research/guide/TOON-GUIDE.md` (the style and build spec);
- a frame-by-frame re-study of 13 reference Shorts, in `research/analysis/restudy/REPORT.md` (the measured numbers);
- the earlier reports in `research/analysis/visual/` and `research/analysis/audio/` (pacing, captions, script, sound).

Where the guide and the measured frames disagree, the measured frames win. Those cases are listed in section 9.

The system makes original videos, drawn fully in code: Python writes SVG, `rsvg-convert` rasterises it, numpy and OpenCV composite the layers, ffmpeg encodes. No image or video generation. Every story gets a new original cast; nothing is copied from the reference channel.

## 1. What changed from version 1

| Version 1 (wrong) | Version 2 |
|---|---|
| Realistic anatomy, about 6 heads tall | Caricature: big lumpy heads, small features crowded in the middle, one feature recognisable across a room |
| Long hatching for shadow | Short ticks, dots and dash rows; flat shade shapes with hard edges |
| Navy ink, even line | Warm sepia-black ink, strokes that swell and taper to points |
| Teal and saffron palette | One cobalt or periwinkle, one warm skin tone for the cast, one pale, one or two accents |
| Camera drifts a little | Camera travels far: push-ins and pull-outs in almost every shot |
| No focus blur | Strong depth of field behind close-ups; foreground blur too |
| About ten shapes per face | 150–400 ink stroke segments on a lead's close-up face |
| One face per character | At least five separately drawn heads per lead |
| Uppercase cream captions | Sentence-case yellow captions in a bold rounded face |
| Remotion engine | Python cut-out engine in `toon/` |

## 2. Script

- One true story with a twist. Open in the middle of the worst or strangest moment, in present tense, in one line.
- Then: who this is, what they wanted, the turn, the twist, and one closing line that lands the point.
- About 3.5 words per second with almost no pauses: 60 seconds is about 210 words.
- Hook: 10–12 words, done by 4 seconds. Stakes with a number by 9 seconds.
- At least 3 numbers per 100 words. An active underdog who wins.
- Every clause must be something that can be acted out on screen. If it can't, rewrite the clause.
- A fact sheet with sources is written before the script. Anything unconfirmed is reported.

## 3. Shots and staging

Every clause gets a shot with four things: who or what is on screen, an expression, a body action and a camera move.

| Measure | Target | Reference |
|---|---|---|
| Shot length | median 1.5 s (1.0–2.3 s) | 1.5 s |
| Hook | 4–5 shots in the first 4 s, a threat by 3 s | 4–5 |
| Closing shot | held wide, 2.5–6 s | 2.4–6 s |
| Second character on screen | 35–55% of shots | 30–55% |
| Reaction shots | 12–17% | 10–17% |
| Prop inserts | 10–20% | 3–19% |
| Nouns and verbs shown literally | 85–90% | 85–90% |

Final framing mix: about a third medium shots, a quarter close-ups, a quarter wides, the rest inserts and over-the-shoulder shots. Never the same framing twice in a row.

Ten staging patterns to reuse:

1. A number → exactly that many objects or people, with a push-in. Money gets a number graphic drawn by code.
2. A threat word → the threat lunges at the lens, with foreground blur.
3. A violent verb → over-the-shoulder with the weapon in the foreground, then a low angle on the hit.
4. A list of actions → one 1–2 second medium shot per verb on the same set.
5. A claim → a stranger's close-up reacting, sometimes several in a row.
6. A shock line → a 2-frame blink, a 1-frame snap to disc eyes, then a push from close-up to extreme close-up.
7. "Years later" → push into a texture until it fills the frame and come out in the new time.
8. A belief or decision → a slow push of 2–4× from a medium shot to the eyes.
9. The closing line → the lead calm in close-up, then a held wide with a slow pull-out.
10. A doubted claim → a line of sceptics, then the proof as a pushed-in insert.

## 4. Camera

The film runs at 24 frames per second.

| Move | Share of shots | How it moves |
|---|---|---|
| Push-in | about 48% | 1.2–1.6× over 1.5–2 s at a constant perceived speed; 15% of shots at 2–3×; 1–2 reveals per video at 4–7× |
| Pull-out | about 31% | 0.45–0.8×, easing out hard: most of the move in the first third |
| Slow drift | about 8% | under 3% scale change per second |
| Pan or truck | about 7% | 0.3–0.5 of the frame width, with layers sliding at different speeds |
| Static | 5% or less | |

- No camera overshoot and no handheld shake. Something still moves in at least 95% of frames.
- About 30% of push-ins land on a close-up or extreme close-up.
- Orbits keep the subject centred while the background slides 5–6 times further.

**Transitions.** About half the cuts sit inside a blur whip of 4–6 frames: 2 frames ramping up, 1–3 at the peak, 1–2 landing, with the cut on the heaviest frame. The incoming shot continues the outgoing direction. The rest are continuous camera moves, pushes through a texture, or a one-frame punch-in on a shock.

## 5. Focus and light

- Behind a close-up the set is out of focus: blur of about 7–10 pixels (sigma, at 1080 wide), up to 22.
- Objects nearer than the subject are blurred more: 9–18 pixels.
- Blur grows as the camera pushes in. Wide shots are mostly sharp.
- Light is flat tones split by hard edges. Night: lit surfaces pink or salmon, shadow cobalt. Day: warm lit surfaces, blue-violet shadow.
- Backlit and night shots get a rim light: a 4–6 pixel cream-yellow line and a 9–15 pixel warm glow along the lit edge.
- Window shafts are soft, pale, translucent beams. Gold, coins and blades get a star glint.

## 6. Drawing

- **Ink:** 3–4 pixels at 1080 wide, swelling with pressure and ending in points. Colour `#170b08`; the finest strokes `#4d140a` and slightly see-through. Every line comes from one ink function; SVG stroke is never used.
- **Faces (measured in the stroke study, `research/analysis/strokes/REPORT.md`):** the references are cleaner than they look. A lead's face carries 170–250 line segments, about half as many per area as our first captain, and lines almost never cross (1.3 per 100). About half of the face's ink is solid black shapes: brows or moustache, nostrils, pupils, hair masses, the inside of the mouth. Contour and interior lines are nearly the same weight (about 5 px and 4.2 px), with blunt round ends; only about 15% of strokes taper to a point. Forehead furrows are 2–5 broken lines spaced well apart that stop before they touch.
- **Head construction (in head heights):** eye line 0.40–0.44 from the crown on aged heads, mouth 0.70–0.76, a heavy chin and jowl mass of 0.25–0.33 below the mouth, jaw width 0.65–0.75. Features are close-packed on a big simple head mass. About 60% of close-ups are frontal, 30–35% three-quarter, under 10% profile.
- **Eyes and nose:** a heavy upper lid with an outer tail, a solid dark iris cut by the lid, no highlight, lilac-grey white, a thin open lower lid, 4–6 lash ticks, 1–2 bag arcs. Two solid black nostrils, a one-sided bridge, a long nose-to-jowl fold, a redder patch on the tip.
- **Skin:** a pink base with a second tone that is darker and more saturated, on 6–10% of the face in hard-edged shapes, plus one stippled blush patch.
- **Sets:** drawn mostly in coloured lines (the local fill darkened about 35%), not sepia ink, at 6–10 marks per 100×100 px on wood and stone and 2–4 on water and sky. Water is almost ink-free: light streaks, white foam bands and sparkles. Near-black ink is kept for characters and props.
- **Texture:** ticks, dots, dash rows, bristles, grain ticks, plank seams, real cloth patterns. No long hatching.
- **Hands:** two separate hands, padded joints, knuckle ticks, a short nail that stops at the fingertip.
- **Heads:** at least five per lead (neutral, blink, anger, smug or joy, shock), each drawn as its own part. Open mouths are fully drawn and the jaw really drops.
- **Rig:** a jointed cut-out: body, arms, shoulders, heads, hands, each on its own layer with a pivot, drawn at twice the output size. A pose that changes the outline gets its own drawn part.
- **Sets:** built in depth layers (foreground, middle, back, sky) so the camera gets parallax.

## 7. Acting

- A pose or face change snaps in one frame, with at most one in-between, and settles in 2–3 frames.
- A shock is set up by a blink: 2 frames closed, 2 half-open, then the snap. The disc eyes then grow about 10% over 2–3 frames.
- Expressions change about once per shot. A talking character's mouth changes every 1–2 frames.
- Calm is slow breathing and a blink. Smug is chin up and a silent chuckle. Shock is head back, body recoiling, hands flying off what they hold.
- Something always moves behind the action: water, birds, smoke, flags, a crowd.

## 8. Captions, finish and sound

**Captions.** Sentence case in a bold rounded face, yellow `#ffe21a` with a dark outline, 1–3 words, centre at 79% of the frame height, cap height about 6% of the frame width. Entry over 2 frames (20% opacity at 92% size, then 60% at 97%, then full). Exit is a cut. Captions stay clear of faces and hands.

**Finish.** Ink softened by about a pixel, a faint pale rim on strokes, slow slight mottling in flat fills (brightness only), bloom on lights and gold, a vignette of at most 10%, blacks lifted to deep brown. Fills stay smooth and colours stay saturated.

**Sound.** Voice first; every shot, action and caption hangs on the word timings. Master at −14 LUFS with a true peak of −1 dB or lower. Music sits 18–20 dB under the voice and must survive a phone speaker. One sound effect per event, on its frame.

## 9. Where the guide and the measured frames disagree

| Guide says | Measured in the reference | We use |
|---|---|---|
| 30 fps | 24 fps in every file | 24 fps |
| Pose changes overshoot on a spring | Snap, no overshoot | Snap, no overshoot |
| Colour channels shifted 2 px | No shift (0.1 px or less) | No shift |
| Faces change every 0.3–0.8 s | Mouths do; expressions change every 1.5–3 s | Once per shot, plus mouths when talking |
| Whips of 4–6 frames on every cut | Blur on about a third to a half of cuts | Blur on about half |
| About 8 sound effects per 10 s | About 1–2.5 per 10 s | 4–8, our choice |
| Drawn in code as cut-out rigs | Some shots show things a cut-out rig cannot do | See below |

**Where the guide's prompt comes from.** The prompt was posted on X on 27 November 2026. The demo clip attached to that post is the reference channel's own Short "How A Whole Town Got Away With Murder", uploaded on 19 November 2026 (checked frame against frame with our saved copy). So the post shows no output made by the prompt. The prompt is an attempt to imitate the channel's look in code, not the channel's production method.

**What a cut-out rig cannot do.** The re-study found shots in the reference that a 2D rig on depth layers cannot produce: the camera craning through real 3D space with the perspective changing, bodies turning or falling with the outline changing every frame, and a boy becoming a man through a dissolve. The reference was probably not made the way the guide describes, or not only that way. Our code-only system covers those moments differently:

- A turn or a fall is drawn as two or three separate poses and snapped between, hidden in a whip.
- A crane move is built as a camera move across depth layers, with separate drawings for the start and end angles.
- Ageing is two casts and a push through a texture.

Expect our videos to match the reference on drawing, camera travel, focus, staging, captions and pace, and to look more like a classic cut-out cartoon in the few shots where the reference moves a body in full 3D.

## 10. Where we go further

1. Faces and costumes never drift, because each part is drawn once and reused.
2. Signs, prices and numbers are drawn by code, so they are never misspelled.
3. Cuts land on word starts; in the reference most land mid-word.
4. Music follows the story and the mix is checked against a loudness target.
5. A fact sheet with sources; legends are labelled.
6. Re-voice in Hindi, Gujarati or another language and captions and timings regenerate.
7. A brand mode for ads: the client's real product, website and prices inside the same cartoon world.
8. Every change is a code edit and a re-render: no regenerating and hoping.

## 11. Quality gates

A video is delivered only after these checks pass on the real output.

1. **Script gate:** word count, hook length, pace, number density, every clause actable.
2. **Fact gate:** every claim maps to a line in the fact sheet.
3. **Design gate:** stroke count and ink coverage per head; five heads per lead; each cast member recognisable by silhouette. The client approves the design sheet.
4. **Shot gate:** shot lengths, camera move shares, framing mix, focus blur on close-ups, no static shots over the limit.
5. **Caption gate:** words per chunk, position, timing against the narration, clear of faces.
6. **Sound gate:** loudness, true peak, voice start, tail length, phone-speaker check.
7. **Side-by-side:** stills compared with reference frames at pixel level, with an honest percentage and a list of what still gives ours away.
