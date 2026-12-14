# video-system: code-drawn cartoon shorts

This project makes vertical narrated cartoon shorts (1080×1920, 24 fps, 40–60 seconds, yellow captions, music and effects) for the owner's Instagram page about making brands famous. A finished example is `films/pet-rock/` (`films/pet-rock/out/pet_rock.mp4`). When the owner asks for "a video like the rock one", "a new story" or "the same type of video", this is what they mean.

## Non-negotiable rules

- **Everything is drawn by code.** Python → SVG → `rsvg-convert` → numpy/OpenCV → ffmpeg. Voice is Kokoro (local). Music and effects are synthesised in Python. Never use an image, video, voice or music generation service (no Higgsfield or similar), and never download stock assets. The owner has decided this three times.
- **Original cast and stories.** True stories, fact-checked with sources before the script is written. Never copy or feed in another creator's frames.
- **uv for Python, never pip.** `rg`/`fd` for search.
- **Do not edit shared code during a production:** `toon/toon/core.py`, `toon/toon/stage/`, `toon/toon/draw/`, `toon/toon/films/pet_rock/` (the reusable library). Editing them rebuilds caches and can change finished films. A film's code goes in `toon/toon/films/<module>/`.
- **Scores and verdicts come from looking at rendered frames**, not from the worker that made them.
- Keep the repo on the Linux filesystem (not under `/mnt/c`).

## How to work

1. Story, facts, script, shot list: use the `toon-story` skill. Output: `films/<slug>/film.json`. Get the owner's approval of the script.
2. Production: use the `toon-film` skill. You are the director; subagents animate the two halves and build the sound in parallel; you review their contact sheets.
3. Commands, setup, timings and the list of known errors and their fixes: `GUIDE.md`.
4. House style and measured targets: `STUDIO-BIBLE.md`, `STYLE-GUIDE.md`.

## Quick commands

```bash
python3 tools/check_setup.py                      # is this machine ready?
python3 tools/new_film.py <slug>                  # start a film that reuses the library
cd audio && ./build.sh ../films/<slug> --scratch  # voice + timings.json + scratch sound
cd audio && ./build.sh ../films/<slug>            # final sound (voice stays locked)
cd toon && PYTHONPATH=. uv run python -m toon.stage.render toon.films.<module>.film --workers 4
```

`<module>` is the slug with hyphens turned into underscores.

## What exists to reuse

Gary (bust with four expressions, standing figure), three friends at a bar table, a store buyer, a child, about 25 props and graphics, and six sets (bar, desk at night or sunset, beach, department store, Christmas room, TV studio). Details: `films/pet-rock/notes/`. A story that needs anything else needs a drawing from the owner or must be restaged; say so before starting.

## Honest limits to tell the owner

- A film reusing the library takes about 30–40 minutes of work at 40–45 seconds long; new characters or sets add 45–60 minutes each.
- You review stills, not motion, and you cannot hear the mix. Say so on delivery and list known weak points.
