---
name: toon-film
description: Produce a finished Hinglish code-drawn cartoon short (1080x1920, 24 fps, Latin-script Hinglish narration and yellow captions, Indian brand music and effects) in the video-system-hinglish project from an approved films/<slug>/film.json. Covers Edge TTS en-IN/hi-IN narration and timing, staging and animating shots in Python, sound synthesis, GitHub Actions ubuntu-24.04 rendering, frame review and delivery. Use when the user says "produce it", "make the video", "render the film", "animate this story", or approves a script written with toon-story. Everything is drawn by code; never call an AI image, video or paid voice generator.
---

# toon-film: from approved Hinglish script to finished film

You are the director. You plan, coordinate workers/stages, look at contact sheets and rendered frames, and send back notes. You do not accept a worker's own verdict on its work: you look at the frames yourself.

Read first, once per session: `GUIDE.md` (commands and the error list), `STUDIO-BIBLE.md`, `STYLE-GUIDE.md`, and worked examples: `films/pet-rock/film.json`, `toon/toon/films/million_pixel/` (`gfx.py`, `shots_a.py`, `shots_b.py`), and `films/pet-rock/notes/*.md`.

## Hard rules

1. **Code only, 100% free.** No AI image, video or paid voice/music generation services, no stock downloads. Pictures are Python → SVG → `rsvg-convert` → numpy/OpenCV → ffmpeg. Voice is `edge-tts` Indian neural (`en-IN-PrabhatNeural` default, or `en-IN-NeerjaExpressiveNeural` / `hi-IN-MadhurNeural` / `hi-IN-SwaraNeural`; Kokoro local ONNX kept for legacy English). Music and effects are synthesised in Python.
2. **Original cast.** Never trace, copy or feed in frames from anyone else's films.
3. **Do not start before the script is approved.** Do not change the script after the voice is locked without telling the user it costs a re-time.
4. **Do not edit shared code while producing a film:** `toon/toon/core.py`, `toon/toon/stage/`, `toon/toon/draw/`, and the library modules in `toon/toon/films/pet_rock/` (editing them invalidates caches that take minutes to rebuild, and can change finished films). A film's own code (`shots_a.py`, `shots_b.py`, `gfx.py`) lives in `toon/toon/films/<module>/`.
5. **Python through uv only.** Never pip.
6. **Workspace & Cloud Render:** Work strictly inside `d:\ansaribilal\video-system-hinglish` (NEVER touch `d:\ansaribilal\video-system`). Heavy/full renders run on GitHub Actions `ubuntu-24.04` via `.github/workflows/render.yml` in `reelsforge/video-system-hinglish`.
7. **Report honestly:** what you looked at, what is still wrong, what you could not check (e.g., stills vs motion, audio mix verified via LUFS/phonecheck/transcript rather than direct speakers).

## The stages and their time budget (existing cast/sets + custom `gfx.py`, 40–45 seconds, ~20 shots)

| # | Stage | Who | Budget |
|---|---|---|---|
| 1 | Narration (`edge-tts`), word timing, scratch sound | you | 3 min |
| 2 | Direction: per-shot staging notes + `gfx.py` spec | you | 5 min |
| 3 | Code `gfx.py` + animate shots (`shots_a.py`, `shots_b.py`) | you / 2 workers | 12–15 min |
| 4 | Final Indian/story-matched sound (`score_*.py`, `sfx_*.py`) | you / 1 worker | 8–10 min |
| 5 | GHA preview/produce render, inspect contact sheet + stills, 1 round of fixes | you + GHA | 8–10 min |
| 6 | Final GHA `produce` render, check frames, upload to Release / Google Drive (`1i_Sntl74YVm1iDMu1zIh3xHgMqcOz6d6`) | you | 5 min |

## Stage 1: Hinglish narration and timing

From `d:\ansaribilal\video-system-hinglish` (or via GitHub Actions `scratch-audio` / local `narrate.py` + `align.py` with `uv`):

1. Run `uv run python tools/new_film.py <slug>` (if `toon-story` has not created the film yet).
2. Configure `audio/plans/<slug>.json`:
   - `"voice"`: `"en-IN-PrabhatNeural"` (best default for conversational Latin Hinglish), `"en-IN-NeerjaExpressiveNeural"` (female), or `"hi-IN-MadhurNeural"` / `"hi-IN-SwaraNeural"` (use `"say"` in mixed Devanagari + English for pure Hindi pronunciation while keeping `"text"` in Latin Hinglish for yellow captions!).
   - `"segments"`: one entry per script line (`text`, `speed` ~`1.12`–`1.18` for `en-IN` / `hi-IN` Edge TTS, `gap` seconds before the line, optional `say` and `say_groups`, `holds`/`split_before`, `parts`, `semitones`).
   - `"shot_beats"` and `"events"` (`EV["id"]` frames for SFX + visual hits).
3. Run `audio/narrate.py` + `audio/align.py` (or `cd audio && ./build.sh ../films/<slug> --scratch` on Ubuntu/GHA). Inspect every line's audio/timings: check duration (~2.8–3.3 w/s overall), check `timings.json` words against `film.json`, verify Hinglish pronunciations, and commit `films/<slug>/audio/work/line*.wav`, `voice_raw.wav`, `narration_layout.json`, and `timings.json` so picture & GHA build stay locked to identical timings.

## Stage 2: direction & custom `gfx.py`

`toon/toon/films/<module>/common.py` gives every shot its frames: `R["S7"] -> (start, end)`, `BEATS`, `EV`, `wf("word")` (case-insensitive substring match), `local(sid, i)`, `ShotDef`, `film_globals`.

For custom Indian visuals (brand packets, milk cans, bicycle, Rs. coin/notes, custom `end_card` replacing Pet Rock's rock/box icons), write `toon/toon/films/<module>/gfx.py` using `toon.draw.svg.Canvas` and `props_kit` helpers (`million_pixel/gfx.py` is the template). Remember: **no `₹` (`U+20B9`) in font text calls** — use `"Rs."` / `"rupaye"` in text and draw vector `₹` SVG paths if needed.

Write per-shot staging notes enforcing the house style:

- Every shot pushes in (1.2–1.6× over the shot, constant rate in log zoom) or pulls out. Real depth: set layers at their z, `focus_z` on the subject, aperture 1.0–2.5 so backgrounds behind close-ups are soft.
- Hard cuts. A 4–6 frame `blur_whip`/`zoom_whip` only on a change of place or time. Never a whip that eats a deliberate hold.
- Acting snaps: 2–3 frame moves to a held pose. A 2-frame blink before an expression change (swap the whole expression to `"blink"`).
- Props sit on the surface at the set's anchor, sized to the anchor's scale, with their contact shadow. Nothing floats. Clamp every camera (`sets_a.clamp`, `sets_b.clamp`, `gary.bust_bounds`).
- Open sharp. Never start a shot on a blurred subject.
- Inserts fill about 75% of the frame width.
- On-screen lettering stays readable for at least 10 frames.
- Captions (yellow, 1–3 words, Latin Hinglish, added automatically) must never cover a face, hero object or lettering: set `caption_y` or `keep_clear` per shot, and verify on frames where the subject moves.
- Nothing crosses a face during its big expression.

## Stage 3: animate

Split the shots into two halves (`shots_a.py`, `shots_b.py`, combined in `shots.py`/`film.py`, plus `prewarm()` for custom `gfx.py` sprites). Never edit shared `pet_rock/` or `stage/` files.

## Stage 4: final Indian/story sound

Write `audio/score_<slugword>.py` and `audio/sfx_<slugword>.py` (`<slugword>` is the slug's first word, so two films must not share a first word) using Python DSP (`dsp.py`, `score.py`, `sfx.py`, `score_pet.py`, `sfx_pet.py`). Feel free to synthesise warm Indian acoustic textures (tanpura/drone pads, plucked sitar/santoor-like Karplus-Strong plucks, tabla-like pitched percussion thumps, upbeat indie grooves, street/cycle bells, cash register, stamp hits) tailored to the story! Targets: −14 LUFS integrated, true peak ≤ −1 dBTP, voice ≥ 12 dB above music & SFX on every word (`phonecheck.py`), an effect on every `EV` frame, music cutting cleanly for punchlines and quiet turns, and a resolving tail under the `end_card`.

## Stage 5 & 6: GHA render, frame review, and delivery

1. Commit and push to `reelsforge/video-system-hinglish` `main`.
2. Run GitHub Actions `.github/workflows/render.yml` (`gh workflow run render.yml -R reelsforge/video-system-hinglish -f mode=produce -f film_slug=<slug> -f workers=4`).
3. Download the GitHub Release / workflow artifact (`contact.png`, `<module>_instagram.mp4`, and spot frames if needed), **inspect `contact.png` and key frames yourself** against the Stage 5 checklist:
   - Subject readable & sharp on frame 1?
   - Nothing floating, clipping, or showing a cut edge?
   - Yellow Hinglish captions clear of faces, hero objects, and lettering?
   - Focus on the right plane? Joke holds unbroken? Lettering readable ≥ 10 frames?
   - Last shot + custom Hinglish `end_card` strong and clean?
4. Do one round of targeted fixes and re-run `produce` if needed. Deliver the final `<module>_instagram.mp4` (and upload to Google Drive `Video-System-Hinglish` folder `1i_Sntl74YVm1iDMu1zIh3xHgMqcOz6d6` if requested/configured), stating length, loudness check, what was visually verified, and any known weak points.
