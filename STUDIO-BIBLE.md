# Studio bible

The working rules for every department on a cartoon short. Each rule comes from a measured study of the reference Shorts; the studies are listed at the end. Where this file and a study disagree, the study wins and this file gets fixed.

Everything is drawn in code: Python writes SVG, `rsvg-convert` rasterises, the stage composites, ffmpeg encodes. No image or video generation. Every film gets an original cast.

## How a film moves through the studio

1. **Story:** fact sheet, script, three titles, and a shot list where every clause has a subject, an expression, a body action and a camera move.
2. **Design:** silhouettes first (six options per character), then construction sketches, then the authored drawing, then sheets: turnaround, expressions, hands, poses. A colour script sets the palette of every scene.
3. **Boards:** every shot as a rough panel, cut to temporary narration as an animatic. The client approves timing here, before final art.
4. **Layout and sets:** each set in depth layers, lit for its scene.
5. **Animation:** key poses snapped to word and sound-event frames.
6. **Stage:** camera, focus, light, finish, captions.
7. **Sound:** final narration, music cues that follow the story, effects on their frames, master.
8. **Dailies:** the director and an independent art director review every sheet and shot against reference frames. Scores come from the art director, never from the artist who drew it.

## Story

- One true story with a twist. Open in the middle of the strangest moment, present tense, one line.
- About 3.5 words per second, so 60 seconds is about 210 words. Read every line aloud at speed: weak first words ("And", "Then") and one-word lines get swallowed.
- Hook: 4–5 shots in the first 4 seconds, with a threat by 3 seconds.
- 85–90% of nouns and verbs are shown literally. Numbers are shown as counted objects or a number graphic drawn by code.
- The closing shot is a held wide of 2.5–6 seconds.

## Character design

- **Head types:** a column head (features high and packed: eye line 0.22–0.30 of head height) or an aged head (eye line 0.40–0.44, mouth 0.70–0.76, a heavy chin and jowl mass of 0.25–0.33 below the mouth). Never even, real-face spacing.
- **Silhouette:** every character is recognisable in solid black, and differs from the rest of the cast in height, width, head shape and hair or hat.
- **Features are fully built.** An eye has six or seven parts: heavy upper lid with a tail, visible lilac-grey white, a round solid iris cut by the lid, a thin broken lower lid, a crease, lash ticks, bag arcs. A nose has a one-sided bridge, a bulb, wing hooks and two solid nostrils.
- **Marks describe form and cluster** in the eye sockets, nose, mouth and beard. Cheeks and crown stay quieter. A lead's face carries 170–250 line segments, and lines almost never cross.
- **Solid black** is about half of a face's ink: brows or moustache, nostrils, pupils, hair masses, the inside of the mouth.
- **Line:** contour about 5 px and interior about 4.2 px at 1080 wide, round ends, accents up to 9 px on lids and nose wings, ticks down to 2 px.
- **Faces and beards are authored**, stroke by stroke, beside a reference crop. Hair and beards use the flow brush along hand-drawn flow lines. Expressions are edits of one master.
- **Views:** frontal for about 60% of close-ups, three-quarter for about a third, profile rarely. Each view is drawn for its own angle.
- **Originality:** no character may resemble a reference character or a famous existing character. The art director checks this on every review.

## Colour script

- Plan 8–15 scenes per 90 seconds, about 6–11 seconds each.
- Lock for the whole film: the ink colour, one cobalt-to-navy family for every shadow and night, each lead's costume hue and hair colour, and each antagonist's signature colour.
- The lead's skin moves with the light: cool pink under moon or cobalt light, warm salmon in warm interiors, dim magenta-brown when backlit.
- Script a warmth arc on purpose. Warm scenes carry safety, memory or sunset; cold scenes carry threat or night. Open and close on contrasting temperatures.

## Lighting

- One key light per scene, usually from behind or above: a window, a door, the sun, the moon, a lamp.
- Two flat tones split by hard diagonal edges on floors and walls. Light shafts are soft translucent wedges at 35–45 degrees.
- In every night or backlit scene, a cream or salmon rim of 4–6 px with a 9–15 px warm glow replaces the ink contour on the lit side of the lead's head and shoulders.
- Put a halo object (moon, sun, lamp, arch) behind the lead's head in at least one close-up per act.
- One deliberate silhouette per film, at a threshold moment.
- Bloom on every light source and flash.

## Layout

| Framing | Eye line, from the top of the frame | Notes |
|---|---|---|
| Extreme close-up | 0.38–0.45 | face wider than the frame; the caption may cover the moustache |
| Close-up | about 0.42 | face 0.6–1.0 of the width; crown often cropped |
| Medium | about 0.37 | head 0.10–0.15 of the height |
| Wide | 0.30–0.40 | figure 0.4–0.6 of the height; horizon at 0.33–0.45 |

- Captions sit at 0.76–0.84 of the height. Eyes stay out of that band except in extreme close-ups.
- Every shot has three depth layers and every wide has four. Use blurred foreground framers (props, shoulders, backs, animals) and a frame inside the frame (door, window, flanking characters).
- In two-character beats, the one with status sits higher in frame, and the lower one is shot over the dominant one's shoulder.

## Camera and focus

- 24 frames per second. About 48% of shots push in, 31% pull out, 8% drift, 7% pan, 5% or fewer are static.
- Push-ins run at a constant perceived speed, 1.2–1.6× over 1.5–2 seconds; one or two reveals per film at 4–7×. Pull-outs ease out hard.
- Median shot 1.5 seconds. Never the same framing twice in a row.
- Behind a close-up the set is blurred to soft blobs (12–22 px at 1080 wide); things nearer than the subject are blurred more. Wides stay mostly sharp.
- About half the cuts sit inside a 4–6 frame whip. A one-frame punch-in is kept for shocks.

## Animation

- Keys snap: one frame, at most one in-between, two or three frames to settle, no overshoot.
- A big take is set up by a blink: two frames closed, two half open, then the snap.
- Expressions hold for 40 frames or more while the camera pushes. Dialogue is on twos, action on ones.
- One hand idea per beat. Calm, dignified characters stay nearly still; comic characters and villains get the big arcs.
- Every reaction beat gets one secondary element: a parrot, a flying hat, tears, another character.

## Sets

- Sets are drawn mostly in coloured lines (the local fill darkened about 35%), with 6–10 marks per 100×100 px on wood and stone and 2–4 on water and sky. Water is almost ink-free: light streaks, foam bands and sparkles.
- Near-black ink is kept for characters and props, so they stand out from the set.

## Finish and captions

- An old-cartoon finish: a warm cast, ink lifted to deep brown, mottled fills, a pale rim around lines, a little grain. No colour-channel shift.
- Captions: sentence case, a heavy rounded face, yellow `#ffe21a` with a thick dark outline, 1–3 words, timed to the narration, entering over 2 frames.

## Sound

- Narration first; every shot, action and caption hangs on its word timings.
- Master at −14 LUFS with a true peak of −1 dB or lower. Music sits 18–20 dB under the voice and must survive a phone speaker.
- Music cues follow the story. One effect per event, on its frame.

## The studies behind these rules

- `research/guide/TOON-GUIDE.md`: the style spec the client shared.
- `research/analysis/restudy/REPORT.md`: camera, focus, transitions, acting and staging, measured shot by shot.
- `research/analysis/restudy/BIBLE-STUDY.md`: colour scripts, lighting, acting keys and layout templates, with hex values and frame references.
- `research/analysis/strokes/REPORT.md`: how the drawings are built, stroke by stroke, with numeric targets.
- `research/analysis/critique/`: the independent art director's reviews of our lead.
- `STYLE-GUIDE.md`: the measured targets and where the guide and the frames disagree.
