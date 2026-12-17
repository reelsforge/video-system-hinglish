#!/usr/bin/env python3
"""Start a new film that reuses the pet-rock library (Gary, the cast, the props, the bar/desk/beach/store/xmas/tv sets).

    python3 tools/new_film.py <slug> [--line "First line." --line "Second line."] [--title "..."] [--force]

Creates (nothing is overwritten unless --force):
    films/<slug>/film.json                 same schema as films/pet-rock/film.json (script lines + one shot per line)
    films/<slug>/refs/  notes/  out/
    audio/plans/<slug>.json                narration plan: one segment per script line, no sound events yet
    toon/toon/films/<module>/              __init__.py, common.py, shots.py (two working example shots), film.py

Then (from video-system/):
    cd audio && ./build.sh ../films/<slug> --scratch      # Kokoro voice -> timings.json + scratch_mix.wav
    ./build.sh ../films/<slug>                            # final sound: score/sfx (or the scratch bed) -> mix.wav
    cd ../toon && PYTHONPATH=. uv run python -m toon.stage.render toon.films.<module>.film --workers 4

Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]           # video-system/
TEMPLATE = Path(__file__).resolve().parent / "film_template"
DEFAULT_LINES = ["This is a rock.", "It does nothing."]


def film_json(slug: str, title: str, lines: list[str]) -> dict:
    shots = []
    for n, line in enumerate(lines):
        example = n == 0 and {"framing": "bust, medium close", "on_screen": "Gary at the bar, tired.",
                              "expression": "gary: tired, one blink", "action": "He breathes; a blink.",
                              "camera": "Slow push-in with a small orbit.", "set": "bar"} or \
            n == 1 and {"framing": "extreme close-up", "on_screen": "The rock alone in the desk lamp pool.",
                        "expression": "none", "action": "Nothing. It is a rock.",
                        "camera": "Constant-rate push-in.", "set": "desk"} or \
            {"framing": "", "on_screen": "", "expression": "", "action": "", "camera": "", "set": ""}
        shots.append(dict(id=f"S{n + 1}", line=n, words=line, **example))
    return {
        "slug": slug,
        "titles": [title],
        "fps": 24,
        "width": 1080,
        "height": 1920,
        "pace_words_per_second": 3.5,
        "tailSeconds": 3.0,
        "end_card": "",
        "facts_to_verify": [],
        "script": lines,
        "shots": shots,
        "cast": {
            "gary": "From the pet-rock library (toon.films.pet_rock.gary): bust expressions tired, blink, idea, grin; "
                    "figure poses in gary_fig.",
            "rock": "The pet rock prop (toon.films.pet_rock.props.rock).",
        },
        "colour_script": [{"scene": "bar / desk", "shots": "S1-S2", "light": "as pet-rock S5 and S13"}],
        "fact_check": {"date": "", "verdict": "", "safe_numbers": []},
    }


def plan_json(lines: list[str]) -> dict:
    return {
        "voice": "en-IN-PrabhatNeural",
        "tailSeconds": 3.0,
        "segments": [{"text": line, "speed": 1.15, "gap": 0.1 if n == 0 else 0.15} for n, line in enumerate(lines)],
        "shot_beats": {},
        "events": [],
        "_events_example": {"id": "rock_clunk", "kind": "rock lands", "shot": "S2", "line": 1, "w": "nothing.",
                            "edge": "start", "offset": 0.0, "nth": 0, "note": "copy into events[] to get EV['rock_clunk']"},
        "scratch_bed": "lounge",
        "bed_silent_shots": [],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("slug", help="folder name, lowercase words joined by hyphens, e.g. smoke-test")
    ap.add_argument("--line", action="append", help="a script line (repeat; one shot per line). "
                                                    f"Default: {' / '.join(DEFAULT_LINES)}")
    ap.add_argument("--title", default=None)
    ap.add_argument("--force", action="store_true", help="overwrite existing files")
    a = ap.parse_args(argv)
    slug = a.slug
    if not re.fullmatch(r"[a-z][a-z0-9]*(-[a-z0-9]+)*", slug):
        ap.error("slug must be lowercase letters/digits joined by single hyphens, starting with a letter")
    module = slug.replace("-", "_")
    first = slug.split("-")[0]
    audio = ROOT / "audio"
    # audio/build.sh picks score_<slug>.py, then score_<first word>.py: a new film must not inherit another film's cues
    for kind in ("score", "sfx"):
        hit = audio / f"{kind}_{first}.py"
        if hit.exists() and not (audio / f"{kind}_{module}.py").exists() and first != module:
            ap.error(f"slug '{slug}' starts with '{first}', so audio/build.sh would use {hit.name} (another film's "
                     f"cue sheet). Pick a slug whose first word is not '{first}'.")
    lines = a.line or DEFAULT_LINES
    title = a.title or slug.replace("-", " ").title()

    film_dir = ROOT / "films" / slug
    plan = audio / "plans" / f"{slug}.json"
    pkg = ROOT / "toon" / "toon" / "films" / module
    targets = [film_dir / "film.json", plan, pkg / "common.py", pkg / "shots.py", pkg / "film.py", pkg / "__init__.py"]
    clash = [p for p in targets if p.exists()]
    if clash and not a.force:
        print("already exists (use --force to overwrite):\n  " + "\n  ".join(map(str, clash)), file=sys.stderr)
        return 1

    for d in (film_dir / "refs", film_dir / "notes", film_dir / "out", pkg, plan.parent):
        d.mkdir(parents=True, exist_ok=True)
    (film_dir / "film.json").write_text(json.dumps(film_json(slug, title, lines), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    plan.write_text(json.dumps(plan_json(lines), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def fill(text: str) -> str:
        return text.replace("__SLUG__", slug).replace("__MODULE__", module)

    (pkg / "__init__.py").write_text(f'"""{title}: a film on the pet-rock library (made by tools/new_film.py)."""\n', encoding="utf-8")
    (pkg / "common.py").write_text(fill((TEMPLATE / "common.py").read_text(encoding="utf-8")), encoding="utf-8")
    (pkg / "film.py").write_text(fill((TEMPLATE / "film.py").read_text(encoding="utf-8")), encoding="utf-8")
    shots = fill((TEMPLATE / "shots.py").read_text(encoding="utf-8"))
    if len(lines) > 2:  # placeholder shots for the extra lines: the rock push-in until they are staged
        extra = "".join(f'    ShotDef("S{n + 1}", scene_s2, cam2, clamp=clamp2, name="S{n + 1} TODO: stage this shot"),\n'
                        for n in range(2, len(lines)))
        shots = shots.replace('name="S2 the rock in the lamp pool"),\n', 'name="S2 the rock in the lamp pool"),\n' + extra)
    elif len(lines) == 1:
        shots = shots.replace('    ShotDef("S2", scene_s2, cam2, clamp=clamp2, name="S2 the rock in the lamp pool"),\n', "")
        shots = shots.replace('S2 = R["S2"]', 'S2 = R.get("S2", (0, 1))')
    (pkg / "shots.py").write_text(shots)

    rel = lambda p: p.relative_to(ROOT)  # noqa: E731
    print(f"created film '{slug}' ({len(lines)} lines, {len(lines)} shots):")
    for p in targets + [film_dir / "refs", film_dir / "notes"]:
        print(f"  {rel(p)}")
    print(f"""
next (from {ROOT}):
  cd audio && ./build.sh ../films/{slug} --scratch     # narrate (Edge TTS en-IN) -> films/{slug}/timings.json + scratch_mix.wav
  ./build.sh ../films/{slug}                           # final mix (no score_/sfx_ script: the lounge scratch bed)
  cd ../toon && PYTHONPATH=. uv run python -m toon.stage.render toon.films.{module}.film --still 0
  PYTHONPATH=. uv run python -m toon.stage.render toon.films.{module}.film --workers 4
""")
    return 0


if __name__ == "__main__":
    sys.exit(main())
