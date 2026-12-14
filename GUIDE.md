# Code-drawn animated reels: the complete guide

This guide lets any Claude (Claude Code on a PC) make narrated cartoon reels like `pet_rock.mp4`: vertical 1080×1920, 24 fps, 40–60 seconds, a true story with a twist, yellow captions, music and sound effects. Every picture is drawn by Python code. No image or video generator is used anywhere.

**For the Claude reading this:** you are being asked to operate an existing system, not to invent one. The system is the folder `video-system/` that comes in the bundle file. Follow Part 1 to set it up, Part 2 to make a film, and Part 5 when something fails. Do not replace any stage with an image, video or voice generation service: the owner has ruled that out.

**What you need to hand over to the PC (two things):**

1. This guide.
2. The bundle: `video-system-bundle-with-caches.tar.gz` (944 MB; renders at once) or `video-system-bundle.tar.gz` (736 MB; rebuilds its caches on the first render, about 6 minutes). Both are in `video-system/dist/` on the Mac.

The guide alone is not enough. The bundle holds the renderer (about 12,000 lines of Python for the cast, props and sets, plus the stage and drawing engine), the voice model, the finished Pet Rock film as the worked example, the new-film template, the setup checker and two skills.

---

## Part 1. Set up the PC (once, about 20 minutes)

### 1.1 Requirements

- Windows 11 with WSL2 (Ubuntu 24.04), or a native Ubuntu 24.04 machine. All commands below run inside the Ubuntu terminal, not PowerShell, unless marked.
- 16 GB RAM or more (32 GB is comfortable), 8 or more CPU cores, 15 GB free disk.
- No GPU is needed. Rendering is CPU work and scales with cores.
- Claude Code with a plan that includes the top model and subagents. The method uses one director and three parallel workers.

### 1.2 Install WSL2 and Ubuntu (PowerShell as Administrator, Windows only)

```powershell
wsl --install -d Ubuntu-24.04
```

Restart when asked, open "Ubuntu" from the Start menu and create a user.

Give WSL enough memory. Create `C:\Users\<you>\.wslconfig` with:

```ini
[wsl2]
memory=24GB
processors=12
```

Set `memory` to about three quarters of the PC's RAM and `processors` to the core count, then run `wsl --shutdown` in PowerShell and reopen Ubuntu. The renderer needs about 2.5 GB plus 1.75 GB per worker process.

### 1.3 System packages (Ubuntu terminal)

```bash
sudo apt update && sudo apt install -y librsvg2-bin ffmpeg fontconfig fonts-dejavu-core fonts-liberation fonts-urw-base35 fonts-mplus fonts-roboto-slab fonts-courier-prime fonts-league-spartan fonts-gfs-didot curl ca-certificates
```

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env
```

`uv` manages Python (3.12, pinned by the project). Never use pip in this project.

### 1.4 Unpack the bundle inside Linux

Copy the bundle to the PC (USB drive or cloud), then:

```bash
mkdir -p ~/work && tar -xzf /mnt/c/Users/<you>/Downloads/video-system-bundle-with-caches.tar.gz -C ~/work
```

```bash
cd ~/work/video-system/toon && uv sync --frozen
```

**The project must live in the Linux home folder (`~/work/...`), never under `/mnt/c/`.** Under `/mnt/c` the caches are many times slower and the checker fails on purpose.

### 1.5 Fonts (decides whether captions look exactly like the Mac version)

The code asks for logical fonts and searches, in order: `$TOON_FONT_DIR`, `video-system/fonts/`, Mac system fonts, Windows fonts at `/mnt/c/Windows/Fonts`, then open Linux fonts.

| Used for | Mac original | Found automatically on Windows if Microsoft Office is installed | Open fallback on Linux |
|---|---|---|---|
| Captions (every frame) | Arial Rounded Bold | `ARLRDBD.TTF` (same design) | M PLUS 1 ExtraBold (same weight, square ends instead of round) |
| Signs, price cards | Rockwell | `ROCK.TTF`, `ROCKB.TTF` (same design) | Roboto Slab |
| Manual, order form | American Typewriter | none | Courier Prime (the most visible difference) |
| Year cards, signs, end card | Futura | `GOTHICB.TTF`, `TCCEB.TTF` (stand-ins, not the same design) | League Spartan Bold, Nimbus Sans Narrow |
| Newspaper masthead | Bodoni 72 | `BOD_B.TTF` (stand-in) | GFS Didot Bold |
| Labels on review sheets | Arial Bold | `arialbd.ttf` | Liberation Sans Bold |

- With the with-caches bundle, prop lettering keeps the Mac look (it is stored in the cache). Captions are drawn on every frame, so they use whatever the PC resolves.
- If Office is installed on the PC, captions match the Mac automatically. If not, captions use the stand-in until you copy `Arial Rounded Bold.ttf` (from a Mac) or `ARLRDBD.TTF` (from a PC with Office) into `video-system/fonts/`. The checker tells you which case you are in.
- American Typewriter, Futura and Bodoni 72 exist only on a Mac (`/System/Library/Fonts/Supplemental/`). With the with-caches bundle you do not need them for the existing props.
- To force an exact match, put the font files you are licensed to use into `video-system/fonts/`. After adding prop fonts, delete `films/pet-rock/fit/props/cache/` so props are redrawn.
- A missing font never crashes silently: the error names the logical font and the folder to put a file in.

### 1.6 Check the machine

```bash
cd ~/work/video-system && python3 tools/check_setup.py
```

It checks the OS and location, uv and Python, `rsvg-convert`, ffmpeg with libx264, every font (and prints which file each resolved to), the Kokoro voice model, RAM and cores with a recommended `--workers` value, free disk, the Python imports, and then renders one Pet Rock frame and compares it with the reference still. Every FAIL line prints its fix command. Font stand-ins show as WARN, not FAIL: a WARN does not stop you. Do not go on while any line says FAIL. In the Ubuntu test run the result was 15 PASS, 12 WARN (font stand-ins), 0 FAIL.

### 1.7 Prove the whole pipeline

Render the finished film:

```bash
cd ~/work/video-system/toon && PYTHONPATH=. uv run python -m toon.stage.render toon.films.pet_rock.film --workers 4
```

Replace `4` with the `--workers` value the checker recommended (3 with 8 GB of memory, 4 with 16 GB; each worker needs about 1.75 GB on top of 2.5 GB). Output: `films/pet-rock/out/pet_rock.mp4`. Measured: on the Mac (M1 Pro, 4 workers) 165 seconds with warm caches and 506 seconds cold; in Ubuntu (3 workers, 8 GB) 175 seconds from the with-caches bundle and 564 seconds cold from the lean bundle.

Then run the installation test film end to end (voice, timings, sound, picture):

```bash
cd ~/work/video-system/audio && ./build.sh ../films/smoke-test --scratch && ./build.sh ../films/smoke-test
```

```bash
cd ~/work/video-system/toon && PYTHONPATH=. uv run python -m toon.stage.render toon.films.smoke_test.film --workers 4
```

A 5-second film appears at `films/smoke-test/out/smoke_test.mp4`. If both films render and play with sound, the PC is ready.

### 1.8 Install Claude Code and the skills

Install Claude Code inside Ubuntu following the current instructions at `https://code.claude.com/docs` (the native installer is `curl -fsSL https://claude.ai/install.sh | bash`), then:

```bash
mkdir -p ~/.claude/skills && cp -r ~/work/video-system/skills/toon-story ~/work/video-system/skills/toon-film ~/.claude/skills/
```

```bash
cd ~/work/video-system && claude
```

Always start Claude from `~/work/video-system`. The file `CLAUDE.md` there loads automatically and tells Claude the rules; the two skills hold the method.

---

## Part 2. Make a film

### 2.1 What to say to Claude

To get a story:

> Write a story for my next reel using the toon-story skill. Topic: [a brand, a product, a person, or "you choose"]. Use only the cast, props and sets that already exist. 40–45 seconds.

Claude offers two or three true stories, recommends one, fact-checks it with sources, and shows you the numbered script and the end card. Read it and reply with changes or:

> Approved. Produce it with the toon-film skill.

Claude then narrates, stages, animates, scores, renders, reviews and hands you the mp4 with a list of known weak points. To revise:

> Notes on the film: 1) shot 7 the sign is too small, 2) cut the pause after line 4, 3) …

Give notes by shot number or by the words being spoken.

### 2.2 How long it takes

| Film | Working time |
|---|---|
| 40–45 seconds, about 20 shots, existing cast and sets | 30–40 minutes |
| 60 seconds, about 30 shots, existing cast and sets | 45–60 minutes |
| Each new character or set, from a drawing you supply | add 45–60 minutes each |

The Pet Rock film (60.8 seconds, 30 shots, everything new) took about two hours from drawings to final render. Rendering is the small part (under 3 minutes for the whole film on the Mac); most of the time is Claude writing and checking the staging code. A faster PC shortens renders and cache builds, not the thinking. The 30-minute figure is reached by reusing the library, keeping the film to 40–45 seconds, and running the two animation halves and the sound at the same time.

### 2.3 The six stages (what Claude does)

1. **Narration and timing (3 min).** `tools/new_film.py <slug>` creates the film from the template. `audio/plans/<slug>.json` holds one segment per script line plus the sound events. `./build.sh ../films/<slug> --scratch` speaks the script with the local Kokoro voice and writes `timings.json`: every word, every shot's start frame, every event frame. The voice is now locked; picture and sound are both cut to these frames.
2. **Direction (5 min).** The director writes a staging note for every shot: set and anchor, what is on screen at what size, what moves on which word, camera move with zoom numbers, focus plane, transition.
3. **Animation (12–15 min, two workers in parallel).** Each worker writes one file of shots (`shots_a.py`, `shots_b.py`), renders its half, builds a contact sheet of three frames per shot, looks at it and fixes what is wrong.
4. **Final sound (8–10 min, one worker, in parallel with 3).** A score and an effects script synthesise the music and every effect on its event frame; `./build.sh ../films/<slug>` masters to −14 LUFS with the voice at least 12 dB above everything else.
5. **Review (6–8 min).** The director reads both contact sheets and sends each worker one numbered list of fixes. One round is normal.
6. **Render and deliver (3–5 min).** Full render, twelve frames checked from the final file, an upload copy made with ffmpeg.

### 2.4 The worker briefs (templates the director fills in)

**Animation worker:**

> You are the layout and animation artist for shots S_ to S_ (frames _ to _) of a code-drawn cartoon short. Root: `~/work/video-system`. Run with `cd toon && PYTHONPATH=. uv run python ...`; never pip. No image or video generation.
> READ FIRST: `films/<slug>/film.json`, `films/<slug>/timings.json`, `toon/toon/films/<module>/common.py` (do not edit), the library modules `toon/toon/films/pet_rock/{gary,cast,props,sets_a,sets_b}.py` with their notes in `films/pet-rock/notes/` (public API only; do not edit), and how finished shots are staged: `toon/toon/films/pet_rock/shots_a.py`, `shots_b.py`.
> DELIVER `toon/toon/films/<module>/shots_a.py` exporting `SHOTS: list[ShotDef]` in order and `prewarm()`.
> HOUSE STYLE: [the list in the toon-film skill, Stage 2].
> THE SHOTS: [one paragraph per shot from the director's staging notes, with frame ranges and event names].
> REVIEW YOUR OWN WORK: render the half at full size, build a labelled contact sheet (start+2, middle, end−2 per shot) at `films/<slug>/out/review/a_contact.png`, look at it, fix floating or mis-scaled props, edges in frame, captions over faces or lettering, wrong focus plane, a static camera, unreadable lettering.
> RULES: write only your shots file and helpers named after it; at most _ processes; no report files.
> REPORT: per shot one line (what is on screen, what differs from the brief and why); remaining visible defects with frame numbers; anything in the library that blocked you; render time.

**Sound worker:**

> Build the final mix for `films/<slug>`: `audio/mix.wav` at −14 LUFS, true peak at or below −1 dBTP, voice locked. Write `audio/score_<slugword>.py` and `audio/sfx_<slugword>.py` following `score_pet.py` and `sfx_pet.py`, then run `./build.sh ../films/<slug>`. Music: [style, tempo, where it stops, where it is nearly silent, how it ends]. Effects: one on every event in `timings.json`, plus: [per shot, what the picture shows]. Voice at least 12 dB above the bed on every word. Report loudness, true peak, voice margin, and any word that is masked.

### 2.5 The style rules that make it look right

- Every shot moves: a push-in of 1.2–1.6× or a pull-out, with real depth and a soft background behind close-ups. Dead-still holds only for a joke, at most two per film.
- Hard cuts. A 4–6 frame whip only when the place or time changes.
- Acting snaps to poses in 2–3 frames; a 2-frame blink before each change of expression.
- One idea per shot, 1–3 seconds each.
- Objects act by themselves; no close-up hands.
- Props stand on surfaces with a shadow, at the set's scale. No edge of any drawing in frame.
- Each shot opens sharp on its subject. Inserts fill about three quarters of the frame width.
- Captions: 1–3 words, yellow, low in the frame, never over a face, the main object or lettering.
- Lettering on screen is true to history and readable for at least 10 frames.
- The last shot is the strongest image; the end card is two short lines.

---

## Part 3. Command reference

All paths are relative to `~/work/video-system`.

| Task | Command |
|---|---|
| Check the machine | `python3 tools/check_setup.py` |
| Start a film | `python3 tools/new_film.py <slug> --title "..." --line "First line." --line "Second line."` |
| Voice, timings, scratch sound | `cd audio && ./build.sh ../films/<slug> --scratch` |
| Final sound (voice kept) | `cd audio && ./build.sh ../films/<slug>` |
| Re-record the voice after a script change | `cd audio && ./build.sh ../films/<slug> --renarrate` |
| One frame | `cd toon && PYTHONPATH=. uv run python -m toon.stage.render toon.films.<module>.film --still 120 -o /tmp/f.png` |
| A range at half size | `... --frames 0:300 --preview --workers 4` |
| Full film | `cd toon && PYTHONPATH=. uv run python -m toon.stage.render toon.films.<module>.film --workers 4` |
| Upload copy | `ffmpeg -y -i in.mp4 -c:v libx264 -crf 20 -preset slow -pix_fmt yuv420p -c:a aac -b:a 192k -movflags +faststart out.mp4` |
| Rebuild the transfer bundle | `tools/make_bundle.sh` or `tools/make_bundle.sh --with-caches` |

`<module>` is the slug with hyphens as underscores (`smoke-test` → `smoke_test`). A slug must not begin with `pet-` or `whale-`, and two films must not share a first word, because the sound build picks its score script by the slug's first word.

Renderer flags: `--frames a:b`, `--still N`, `--preview` (half size, fast), `--scale F`, `-o FILE`, `--audio FILE`, `--workers N`, `--crf N` (default 17).

---

## Part 4. What is in the folder

```
video-system/
  GUIDE.md  CLAUDE.md  STUDIO-BIBLE.md  STYLE-GUIDE.md
  skills/toon-story/  skills/toon-film/      the two skills
  tools/   check_setup.py  new_film.py  make_bundle.sh  film_template/
  audio/   narrate.py align.py build.sh mix.py score_pet.py sfx_pet.py scratch_bed.py
           models/ (Kokoro voice)   plans/<slug>.json
  toon/    the renderer (uv project)
    toon/core.py            Sprite, Placed, Camera, Caption, FrameSpec
    toon/draw/              SVG drawing and fitting of drawings into code
    toon/stage/             camera rigs, whips, focus, captions, finish, encoder
    toon/fonts.py           font resolver
    toon/films/pet_rock/    the reusable library and the finished film's shots
    toon/films/smoke_test/  the installation test film
  films/
    pet-rock/   film.json timings.json refs/ fit/ audio/ notes/ out/pet_rock.mp4
    smoke-test/
  dist/    reference stills and bundles
```

The reusable library, usable from any film:

- **Gary:** bust with expressions tired, idea, grin, blink; standing figure with poses stand, lift_box, look_down.
- **Cast:** three friends at a bar table (complain or laugh), a store buyer (sceptical or impressed), a child hugging a box.
- **Props:** rock, closed and open carry box, booklet, dog, cat, bowl, slipper, year card, price sign, price tag, command card, tick, gold star, flower, order form, stamp, newspaper, television frame, counter, banknotes, coin, wrapping paper, flat cardboard, end card.
- **Sets:** bar, desk at night or sunset, beach, department store, Christmas room, television studio.

Exact function names, anchors, sizes and limits are in `films/pet-rock/notes/`.

---

## Part 5. Errors and their fixes

| Symptom | Cause | Fix |
|---|---|---|
| `rsvg-convert` not found | package missing | `sudo apt install -y librsvg2-bin`, or set `RSVG_CONVERT=/path/to/rsvg-convert` |
| Error naming a logical font | no matching font on the machine | install the apt font packages in 1.3, or put a font file in `video-system/fonts/` |
| Captions look different from the Mac | fallback caption font | install Office fonts or add a rounded bold font file to `fonts/` (1.5) |
| checker fails "repo under /mnt" | project on the Windows drive | move it to `~/work/` |
| Render killed, or the PC freezes | too many workers for WSL's memory | lower `--workers`; raise `memory=` in `.wslconfig` |
| First render very slow | cold caches (about 4.4 GB being built) | normal once; or use the with-caches bundle |
| "whisper cross-check SKIPPED" in the sound build | the speech check is Apple-only | expected on a PC; read the word timings in `timings.json` yourself |
| Sound build crashes on a new film | slug starts with `pet-` or shares a first word with another film | rename the slug |
| A prop still shows old lettering after adding fonts | lettering is cached | delete `films/pet-rock/fit/props/cache/` |
| Minutes of rebuilding after a small edit | a library file was edited; its hash is a cache key | do not edit `toon/toon/films/pet_rock/`, `stage/` or `draw/` during a film |
| A word lookup lands on the wrong word | `wf("one")` matched "stones" (substring match) | match the exact word; print the frame and check |
| Subject blurred at the start of a shot | rack focus placed at the shot's start | open with focus on the subject |
| Caption covers the object mid-move | fixed caption height while the object travels | set `caption_y` for the shot and check three frames across it |
| The joke's hold is cut short | a whip into the next shot starts 2 frames early | use a hard cut after a hold |
| Prop hidden behind set dressing | a mug, lamp or stone in front | filter that item out of the set's list for the shot |
| Facts wrong in the script | written before checking | fact sheet with sources first; unsure numbers become safe wording |
| Film runs long | comic pauses in the narration plan | cut `gap` values in the plan and rebuild with `--renarrate` before animating, never after |

---

## Part 6. Limits you should know

- **Tested on macOS:** the whole pipeline from a clean copy of the bundle. Renders are pixel-identical to the delivered film; the sound rebuild is bit-identical.
- **Tested on Ubuntu 24.04 (a container on an Apple chip), from zero, with no manual steps:** the exact commands in Part 1, with both bundles. Drawings, sets, colours and camera are identical to the Mac; only lettering in stand-in fonts differs. The test film's word timings are identical to the Mac's, and the Pet Rock sound rebuild matches the delivered mix.
- **Not yet proven:** real WSL2 on an Intel or AMD chip, a real Windows fonts folder, and the `.wslconfig` memory setting. `tools/check_setup.py` is there to catch any difference on first run, and each failure prints its fix.
- **New characters and sets** need a drawing from you. Designing hero characters purely in code has not reached the quality of the fitted ones.
- **Claude reviews still frames.** It does not watch motion and cannot hear the mix. Watch every film yourself before posting.
- **Speed of a new film has not been measured.** The 30–40 minute figure for a reuse film is an estimate from the Pet Rock stage times, not a timed run.
- **Usage:** the Pet Rock production used roughly a tenth of a weekly top-tier allowance. A reuse film should use much less, but this has not been measured yet.
