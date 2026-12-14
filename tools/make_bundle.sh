#!/usr/bin/env bash
# Pack everything needed to render pet-rock and start new films on another machine (macOS, WSL2/Ubuntu).
#
#   tools/make_bundle.sh                 -> dist/video-system-bundle.tar.gz              (lean: caches rebuild on first render)
#   tools/make_bundle.sh --with-caches   -> dist/video-system-bundle-with-caches.tar.gz  (+ pet-rock's raster caches)
#
# The archive unpacks to video-system/. A manifest (sizes per part, every file) is printed and written next to it.
# Included: toon sources + uv.lock + .python-version; audio scripts, plans, Kokoro base model + voices; films/pet-rock
# (film.json, timings.json, refs, fitted JSON/PNG under fit/, audio incl. work/, notes, out/pet_rock.mp4);
# films/smoke-test; tools/; dist/ref_stills; fonts/ if present; root docs (*.md), skills/, GUIDE.md / CLAUDE.md.
# Excluded: raster caches (fit/*/cache, fit/*/sprites, toon/.cache), .venv, __pycache__, engine/, research/, other films.
# --with-caches adds exactly the cache files a pet-rock render uses (films/pet-rock/fit/*/{cache,sprites} and toon/.cache/svg
# entries), as listed in tools/cache_manifests/pet-rock.txt, made from a cold render; stale cache entries are left out.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NAME="$(basename "$ROOT")"
PARENT="$(dirname "$ROOT")"
WITH_CACHES=0
for a in "$@"; do
  case "$a" in
    --with-caches) WITH_CACHES=1 ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "unknown option $a" >&2; exit 2 ;;
  esac
done
OUT="$ROOT/dist/video-system-bundle.tar.gz"
[[ $WITH_CACHES == 1 ]] && OUT="$ROOT/dist/video-system-bundle-with-caches.tar.gz"
mkdir -p "$ROOT/dist"
LIST="$(mktemp)"
trap 'rm -f "$LIST"' EXIT
cd "$ROOT"

add() { [[ -e "$1" ]] && echo "$1" >> "$LIST" || true; }
addtree() {  # addtree DIR [extra find args]: regular files, no caches / bytecode / venvs / Finder litter
  local d="$1"; shift
  [[ -d "$d" ]] || return 0
  find "$d" -type f ! -name '.DS_Store' ! -name '*.pyc' ! -path '*/__pycache__/*' ! -path '*/.venv/*' \
       ! -path '*/.ruff_cache/*' ! -path '*/.cache/*' "$@" >> "$LIST"
}

# toon: sources, lock, python pin
add toon/pyproject.toml; add toon/uv.lock; add toon/.python-version
addtree toon/toon
# audio: scripts, plans, Kokoro base model + voices (the timed model is derived on first use)
find audio -maxdepth 1 -type f \( -name '*.py' -o -name '*.sh' \) >> "$LIST"
addtree audio/plans
add audio/models/kokoro-v1.0.onnx; add audio/models/voices-v1.0.bin
# pet-rock: everything but the raster caches and the other renders
for f in film.json timings.json; do add "films/pet-rock/$f"; done
addtree films/pet-rock/refs
addtree films/pet-rock/notes
addtree films/pet-rock/audio
addtree films/pet-rock/fit ! -path '*/cache/*' ! -path '*/sprites/*'
add films/pet-rock/out/pet_rock.mp4
# the installation test film, tools, reference stills, fonts, docs
addtree films/smoke-test
addtree tools
addtree dist/ref_stills
addtree fonts
addtree skills
find . -maxdepth 1 -type f -name '*.md' | sed 's|^\./||' >> "$LIST"
add GUIDE.md; add CLAUDE.md

if [[ $WITH_CACHES == 1 ]]; then
  M="tools/cache_manifests/pet-rock.txt"
  [[ -f "$M" ]] || { echo "missing $M (list of the cache files a pet-rock render uses)" >&2; exit 1; }
  n=0; miss=0
  while IFS= read -r rel; do
    [[ -z "$rel" || "$rel" == \#* ]] && continue
    if [[ -f "$rel" ]]; then echo "$rel" >> "$LIST"; n=$((n+1)); else miss=$((miss+1)); fi
  done < "$M"
  echo "caches: $n files from $M ($miss listed files not present here; those rebuild on first render)"
fi

sort -u "$LIST" -o "$LIST"
sed -i.bak "s|^|$NAME/|" "$LIST" && rm -f "$LIST.bak"
T0=$(date +%s)
COPYFILE_DISABLE=1 tar -C "$PARENT" -czf "$OUT" -T "$LIST"
T1=$(date +%s)

MAN="${OUT%.tar.gz}.manifest.txt"
{
  echo "bundle: $OUT"
  echo "made:   $(date '+%Y-%m-%d %H:%M') from $ROOT"
  echo
  echo "part                                   files      MB (uncompressed)"
  sed "s|^$NAME/||" "$LIST" | while IFS= read -r f; do
    case "$f" in
      films/*/fit/*/cache/*|films/*/fit/*/sprites/*) k="$(echo "$f" | cut -d/ -f1-2)/fit (raster caches)";;
      toon/.cache/*) k="toon/.cache (pet-rock entries)";;
      films/*/*/*) k="$(echo "$f" | cut -d/ -f1-3)";;
      films/*) k="$(echo "$f" | cut -d/ -f1-2) (files)";;
      audio/models/*|audio/plans/*|toon/toon/*|dist/*|skills/*|fonts/*) k="$(echo "$f" | cut -d/ -f1-2)";;
      audio/*) k="audio (scripts)";;
      tools/*) k="tools";;
      toon/*) k="toon (project files)";;
      *) k="(root docs)";;
    esac
    printf '%s\t%s\n' "$k" "$(stat -f %z "$ROOT/$f" 2>/dev/null || stat -c %s "$ROOT/$f")"
  done | awk -F'\t' '{n[$1]++; s[$1]+=$2; tn++; ts+=$2} END {for (k in n) printf "%-38s %6d %9.1f\n", k, n[k], s[k]/1048576 | "sort"; close("sort"); printf "%-38s %6d %9.1f\n", "TOTAL", tn, ts/1048576}'
  echo
  echo "files:"
  sed "s|^$NAME/||" "$LIST"
} > "$MAN"
sed -n '1,/^files:/p' "$MAN" | sed '$d'
SIZE=$(du -h "$OUT" | cut -f1)
echo "archive: $OUT  $SIZE ($(wc -l < "$LIST" | tr -d ' ') files, packed in $((T1 - T0)) s); full file list in $MAN"
