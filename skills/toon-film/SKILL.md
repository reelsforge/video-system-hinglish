---
name: toon-film
description: Produce a finished code-drawn cartoon short (1080x1920, 24 fps, narrated, captioned, with music and effects) in the video-system project from an approved films/<slug>/film.json. Covers narration and timing, staging and animating the shots in Python, sound, rendering, frame review and delivery. Use when the user says "produce it", "make the video", "render the film", "animate this story", or approves a script written with toon-story. Everything is drawn by code; never call an image or video generator.
---

# toon-film: from approved script to finished film

You are the director. You plan, brief workers (subagents), look at their frames, and send back notes. You do not accept a worker's own verdict on its work: you look at the frames yourself.

Read first, once per session: `GUIDE.md` (commands and the error list), `STUDIO-BIBLE.md`, `STYLE-GUIDE.md`, and the finished example: `films/pet-rock/film.json`, `toon/toon/films/pet_rock/shots_a.py`, `shots_b.py`, `films/pet-rock/notes/*.md`.

## Hard rules

1. **Code only.** No image, video or audio generation services, no stock downloads. Pictures are Python → SVG → `rsvg-convert` → numpy/OpenCV → ffmpeg. Voice is Kokoro; music and effects are synthesised in Python.
2. **Original cast.** Never trace, copy or feed in frames from anyone else's films.
3. **Do not start before the script is approved.** Do not change the script after the voice is locked without telling the user it costs a re-time.
4. **Do not edit shared code while producing a film:** `toon/toon/core.py`, `toon/toon/stage/`, `toon/toon/draw/`, and the library modules in `toon/toon/films/pet_rock/` (editing them invalidates caches that take minutes to rebuild, and can change the finished Pet Rock film). A film's own code lives in `toon/toon/films/<module>/`.
5. **Python through uv only.** Never pip.
6. **Report honestly:** what you looked at, what is still wrong, what you could not check (you cannot hear the mix; you review stills, not motion).

## The stages and their time budget (fast route: existing cast and sets, 40–45 seconds, about 20 shots)

| # | Stage | Who | Budget |
|---|---|---|---|
| 1 | Narration, timing, scratch sound | you | 3 min |
| 2 | Direction: per-shot staging notes | you | 5 min |
| 3 | Animate the shots (two halves in parallel) | 2 workers | 12–15 min |
| 4 | Final sound (in parallel with 3) | 1 worker | 8–10 min |
| 5 | Review contact sheets, one round of notes | you + workers | 6–8 min |
| 6 | Full render, final check, upload copy | you | 3–5 min |

That is 30–40 minutes when nothing new has to be designed. A 60-second, 30-shot film takes roughly 50% longer. A film that needs new characters or sets takes much longer (see "New designs"); tell the user before starting, not after.

## Stage 1: narration and timing

From the project root:

```bash
python3 tools/new_film.py <slug>          # only if toon-story has not already created the film
cd audio && ./build.sh ../films/<slug> --scratch
```

`audio/plans/<slug>.json` controls the voice: one `segments[]` entry per script line (`text`, `speed` about 1.24, `gap` seconds after the line, optional `say` for respelling what the voice mispronounces, such as years). Add:

- `shot_beats`: for a shot with hard cuts inside it, the words each beat starts on.
- `events[]`: one entry per sound-and-picture hit (a landing, a stamp, a till). Each names the shot, the line, the word (`w`), `edge` (start or end of that word) and an `offset` in seconds. Copy `_events_example`. These become `EV["id"]` frames that picture and sound both land on.

The build writes `films/<slug>/timings.json` (words, shots with start frames, beats, events) and `audio/scratch_mix.wav`. Check the duration and read the word list for mis-timings. **From here the voice is locked:** every later sound build keeps it.

## Stage 2: direction

`toon/toon/films/<module>/common.py` (created by the template) gives every shot its frames: `R["S7"] -> (start, end)`, `BEATS`, `EV`, `wf("word")` (a substring match: check it lands on the word you mean), `local(sid, i)`, `ShotDef`, `film_globals`.

Write a per-shot staging note for the workers (see the two briefs quoted in `GUIDE.md`). For each shot: the set and its anchor, who or what is on screen and at what size, what moves on which word or event, the camera move with zoom numbers, focus plane, and whether it enters with a whip. Decide these yourself; a worker that has to invent the staging will take longer and produce weaker shots.

House style the notes must enforce:

- Every shot pushes in (1.2–1.6× over the shot, constant rate in log zoom) or pulls out. Real depth: set layers at their z, `focus_z` on the subject, aperture 1.0–2.5 so backgrounds behind close-ups are soft.
- Hard cuts. A 4–6 frame `blur_whip`/`zoom_whip` only on a change of place or time. Never a whip that eats a deliberate hold.
- Acting snaps: 2–3 frame moves to a held pose. A 2-frame blink just before an expression change (swap the whole expression to "blink"; swapping only the eyes leaves slivers).
- Props sit on the surface at the set's anchor, sized to the anchor's scale, with their contact shadow. Nothing floats. No drawing edge or set edge in frame: clamp every camera (`sets_a.clamp`, `sets_b.clamp`, `gary.bust_bounds`).
- Open sharp. Never start a shot on a blurred subject (a rack focus at the start of the hook shot made the first third of a second unreadable).
- Inserts fill about 75% of the frame width.
- On-screen lettering stays readable for at least 10 frames.
- Captions (yellow, 1–3 words, added automatically) must never cover a face, the hero object or lettering: set `caption_y` or `keep_clear` per shot, and check the frames where the subject moves.
- Nothing may cross a face during its big expression (no confetti over the grin).
- Remove set dressing that blocks the subject by filtering the set's placed list for that shot, not by editing the set.

## Stage 3: animate

Split the shots into two halves and give each to a worker in its own file (`shots_a.py`, `shots_b.py`, combined in `shots.py`/`film.py`; add `film_a.py`/`film_b.py` as in pet_rock so each half renders alone). Two workers must never write the same file. Each worker must:

- use only the public API of the library modules, and not edit them;
- render its half, build a labelled contact sheet with three frames per shot (start+2, middle, end−2) under `films/<slug>/out/review/`, **look at it**, and fix what is wrong before reporting;
- report per shot what is on screen and what differs from the brief, and list remaining defects with frame numbers;
- use at most the worker count `tools/check_setup.py` recommends, split between the two.

Render commands (from `toon/`):

```bash
PYTHONPATH=. uv run python -m toon.stage.render toon.films.<module>.film --still 120 -o /tmp/f120.png
PYTHONPATH=. uv run python -m toon.stage.render toon.films.<module>.film --frames 0:300 --preview --workers 4
PYTHONPATH=. uv run python -m toon.stage.render toon.films.<module>.film --workers 4
```

## Stage 4: final sound

Give one worker the timings, the event list and a description of what each shot shows. It writes `audio/score_<slugword>.py` and `audio/sfx_<slugword>.py` (copy the structure of `score_pet.py` / `sfx_pet.py`; `<slugword>` is the slug's first word, which is why two films must not share a first word) and runs `./build.sh ../films/<slug>`. Targets: −14 LUFS integrated, true peak at or below −1 dBTP, the voice at least 12 dB above music and effects on every word, an effect exactly on every event frame, music that stops for the big joke and for the quiet turn, and a tail that rings under the end card. Without those two scripts the build uses a plain lounge bed with no effects: acceptable for a draft, not for delivery.

## Stage 5: review

Read both contact sheets yourself. Check each shot against this list, then send each worker one consolidated note (numbered, concrete, with frame numbers and the fix you want):

- Is the subject readable in the first frame? Large enough? Sharp?
- Does anything float, clip, show a cut edge, or sit at the wrong scale?
- Does a caption touch a face, the hero object or lettering?
- Is the focus on the right plane?
- Does the joke's hold stay unbroken? Is the lettering on long enough?
- Is the last shot the strongest image of the film?

One round of notes is normal. A second round only for defects a viewer would notice.

## Stage 6: render and deliver

```bash
cd toon && PYTHONPATH=. uv run python -m toon.stage.render toon.films.<module>.film --workers 4
cd ../films/<slug>/out && ffmpeg -y -i <module>.mp4 -c:v libx264 -crf 20 -preset slow -pix_fmt yuv420p -c:a aac -b:a 192k -movflags +faststart <module>_instagram.mp4
```

The renderer muxes `audio/mix.wav` when it exists, otherwise the scratch mix. Then extract about twelve frames across the film from the final mp4 and look at them once more. Give the user the upload copy, the length, and a plain list of known weak points.

## New designs (the slow route)

A person, object or place that is not in the library needs a design source. In order of preference:

1. **Reuse and restage.** Most business stories can be told with a desk, a shop, a bar, a street of props and lettering cards. Try this first.
2. **Graphic inserts drawn directly in code** (cards, signs, charts, coins, simple objects on a flat colour): fast and reliable. See `toon/toon/films/pet_rock/props_gfx.py`.
3. **A drawing supplied by the user** (their own artwork, any size, flat colours and clean ink lines work best), fitted into code parts with `toon.draw.fit.fit_image` and then rigged: precedents are `pet_rock/gary.py` (a face with expressions), `cast.py`, `props_fit.py`, `sets_a.py` (a room cut into depth layers). Budget 45–60 minutes of worker time per character or set, plus a proof sheet (drawing beside code render) that you check. Put the drawings in `films/<slug>/refs/`.
4. **A character designed purely in code**: possible, but the results so far were judged not good enough for hero characters. Use only for background figures, and say so.

Never use an image generator to make the drawing.
