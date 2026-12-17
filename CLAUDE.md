# video-system-hinglish: Hinglish code-drawn cartoon shorts

This project makes vertical narrated Hinglish cartoon shorts (1080×1920, 24 fps, 40–60 seconds, Latin-script Hinglish yellow captions, Indian brand/business stories with a twist, music and effects) for the Indian Reels audience. A finished structural example is `films/pet-rock/` (and `films/million-pixel/` for custom `gfx.py` inserts on top of the reusable library).

## Channel isolation & cloud rendering

- **Workspace:** `d:\ansaribilal\video-system-hinglish` ONLY. Never touch `d:\ansaribilal\video-system` (English channel).
- **GitHub & GHA:** `https://github.com/reelsforge/video-system-hinglish` — full renders run on GitHub Actions (`ubuntu-24.04`) via `.github/workflows/render.yml` (`mode: produce|render|preview|still|scratch-audio|full-audio|check`).
- **Google Drive output folder:** `Video-System-Hinglish` (ID: `1i_Sntl74YVm1iDMu1zIh3xHgMqcOz6d6`).

## Non-negotiable rules

- **Everything is drawn by code, 100% free.** Python → SVG → `rsvg-convert` → numpy/OpenCV → ffmpeg. Voice is `edge-tts` Indian neural voices (`en-IN-PrabhatNeural` default for Latin Hinglish; `en-IN-NeerjaExpressiveNeural`, `hi-IN-MadhurNeural`, `hi-IN-SwaraNeural` optional; Kokoro local ONNX kept for legacy English). Music and effects are synthesised in Python. Never use paid APIs, AI image/video/voice generators, or stock downloads.
- **Conversational Hinglish in Latin script.** Write scripts and captions in natural spoken Indian Hinglish (Latin alphabet, e.g. `"1969. Ek lab chemist apni cycle par detergent bech raha hai — sirf teen rupaye kilo."`). Never use Unicode `₹` (`U+20B9`) in caption/prop text strings (classic fonts lack it and show boxes); write `"Rs."` or `"rupaye"` in text and draw vector `₹` SVG paths in `gfx.py` when desired.
- **Original cast and stories.** True Indian business/brand stories, fact-checked with sources before the script is written. Never copy or feed in another creator's frames.
- **uv for Python, never pip.** `rg`/`fd` for search.
- **Do not edit shared code during a production:** `toon/toon/core.py`, `toon/toon/stage/`, `toon/toon/draw/`, `toon/toon/films/pet_rock/` (the reusable library). Editing them rebuilds caches and can change finished films. A film's code and custom graphics go in `toon/toon/films/<module>/` (including a custom `gfx.py` and Hinglish `end_card`).
- **Scores and verdicts come from looking at rendered frames**, not from the worker that made them.

## How to work

1. Story, facts, script, shot list: use `skills/toon-story/SKILL.md`. Output: `films/<slug>/film.json`. Get the owner's approval of the script.
2. Production: use `skills/toon-film/SKILL.md`. Narrate + build `timings.json`, animate the shots (`shots_a.py`, `shots_b.py`, `gfx.py`), synthesise Indian/story-appropriate `score_<slugword>.py` and `sfx_<slugword>.py`, push and trigger `.github/workflows/render.yml` on GitHub Actions, then inspect rendered stills/contact sheets.
3. Commands, setup, timings and the list of known errors and their fixes: `GUIDE.md`.
4. House style and measured targets: `STUDIO-BIBLE.md`, `STYLE-GUIDE.md`.

## Quick commands

```bash
python3 tools/check_setup.py                      # is the Ubuntu/GHA machine ready?
python3 tools/new_film.py <slug>                  # start a Hinglish film (defaults to en-IN-PrabhatNeural)
cd audio && ./build.sh ../films/<slug> --scratch  # Edge TTS voice + timings.json + scratch sound
cd audio && ./build.sh ../films/<slug>            # final sound (voice stays locked)
cd toon && PYTHONPATH=. uv run python -m toon.stage.render toon.films.<module>.film --workers 4
```

`<module>` is the slug with hyphens turned into underscores.

## What exists to reuse

Gary (bust with four expressions, standing figure), three friends at a bar table, a store buyer, a child, about 25 props and graphics, and six sets (bar, desk at night or sunset, beach, department store, Christmas room, TV studio). Details: `films/pet-rock/notes/`. Custom Indian objects, packets, milk cans, bicycles, rupee notes/coins, badges, newspapers, and story-specific end cards are drawn cleanly in `toon/toon/films/<module>/gfx.py` (see `toon/toon/films/million_pixel/gfx.py`).

## Honest limits to tell the owner

- A film reusing the library + custom `gfx.py` props takes about 30–45 minutes of work at 40–45 seconds long; new drawn characters or sets add 45–60 minutes each.
- You review stills, not motion, and you verify audio mix metrics/transcriptions rather than listening natively in real time. Say so on delivery and list known weak points.
