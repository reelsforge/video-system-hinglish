#!/usr/bin/env bash
# Rebuild a film's soundtrack.  Usage: ./build.sh FILM_DIR [--renarrate] [--scratch]
#   FILM_DIR      e.g. ../films/pet-rock or ../films/whale-test (default ../films/kontiki)
#   --renarrate   re-synthesise the voice and REWRITE FILM_DIR/timings.json. Only when the narration changes:
#                 the picture is cut to those timings. A film with no voice yet is narrated automatically.
#   --scratch     animatic sound only: voice + scratch bed -> FILM_DIR/audio/scratch_mix.wav (and voice.wav)
# Per-film pieces are picked by the folder name (slug): plans/<slug>.json (narration plan + sound events),
# score_<slug>.py / sfx_<slug>.py (also score_<first word of slug>.py, e.g. score_pet.py for pet-rock).
# A film with neither gets scratch_bed.py for both music and effects (plan "scratch_bed": "lounge" or the
# default soft sea + pad). The old Kon-Tiki cue sheet (score.py / sfx.py) is used only for kontiki itself.
# The whisper cross-check of the word timings runs only on macOS with Apple Silicon (mlx-whisper); elsewhere
# align.py skips it and says so.
set -euo pipefail
cd "$(dirname "$0")"
FILM="${1:-../films/kontiki}"
shift || true
SLUG="$(basename "$FILM")"
RENARRATE=0
SCRATCH=0
for arg in "$@"; do
  case "$arg" in
    --renarrate) RENARRATE=1 ;;
    --scratch) SCRATCH=1 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done
[[ ! -f "$FILM/audio/work/voice_raw.wav" ]] && RENARRATE=1
mkdir -p "$FILM/audio/work"
# Linux numpy uses OpenBLAS: its threads turn the long np.convolve smoothing calls into minutes of spinning
# (scratch_bed.py: 6 min on 10 cores instead of 3 s). One thread is fastest here; macOS (Accelerate) ignores it.
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

# versions that produced the delivered pet-rock soundtrack
PY=(--python 3.12)
NP=(--with numpy==2.5.5 --with scipy==1.18.1 --with soundfile==0.14.0)
VOICE="en-IN-PrabhatNeural"
if [[ -f "plans/${SLUG}.json" ]]; then
  PLAN_VOICE="$(uv run -q --no-project "${PY[@]}" python -c "import json,sys; d=json.load(open(sys.argv[1],encoding='utf-8')); print(d.get('voice',''))" "plans/${SLUG}.json" 2>/dev/null || true)"
  [[ -n "$PLAN_VOICE" ]] && VOICE="$PLAN_VOICE"
fi
if [[ "$VOICE" == *Neural* || "$VOICE" == edge:* ]]; then
  TTS=(--with edge-tts --with numpy==2.5.5 --with soundfile==0.14.0 --with soxr==1.2.0)
else
  TTS=(--with kokoro-onnx==0.6.1 --with onnxruntime==1.32.0 --with onnx==1.23.2 --with soundfile==0.14.0 --with soxr==1.2.0)
fi
ALIGN=(--with numpy==2.5.5 --with soundfile==0.14.0 --with soxr==1.2.0)
if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]]; then
  ALIGN+=(--with mlx-whisper==0.4.3)
fi
LOUD=(--with pyloudnorm==0.2.0)

if [[ $RENARRATE == 1 ]]; then
  uv run -q --no-project "${PY[@]}" "${TTS[@]}" narrate.py "$FILM" --voice "$VOICE"
  uv run -q --no-project "${PY[@]}" "${ALIGN[@]}" align.py "$FILM"
fi

if [[ $SCRATCH == 1 ]]; then
  uv run -q --no-project "${PY[@]}" "${NP[@]}" scratch_bed.py "$FILM"
  uv run -q --no-project "${PY[@]}" "${NP[@]}" "${LOUD[@]}" mix.py "$FILM" --scratch
  echo "scratch mix: $FILM/audio/scratch_mix.wav"
  exit 0
fi

pick() {  # pick KIND -> per-film script, or empty
  local kind="$1" f=""
  [[ -f "${kind}_${SLUG//-/_}.py" ]] && f="${kind}_${SLUG//-/_}.py"
  [[ -z "$f" && -f "${kind}_${SLUG%%-*}.py" ]] && f="${kind}_${SLUG%%-*}.py"
  [[ -z "$f" && "$SLUG" == kontiki* ]] && f="${kind}.py"
  echo "$f"
}
SCORE="$(pick score)"
SFX="$(pick sfx)"
if [[ -n "$SCORE" ]]; then
  uv run -q --no-project "${PY[@]}" "${NP[@]}" "$SCORE" "$FILM"
fi
if [[ -n "$SFX" ]]; then
  uv run -q --no-project "${PY[@]}" "${NP[@]}" "$SFX" "$FILM"
fi
if [[ -z "$SCORE" || -z "$SFX" ]]; then
  # no score/sfx of its own: the scratch bed writes music_raw.wav and sfx_raw.wav (a per-film one wins after it)
  echo "no score_/sfx_ script for '$SLUG': using scratch_bed.py for the missing stem(s)"
  WORK="$FILM/audio/work"
  [[ -n "$SCORE" ]] && cp "$WORK/music_raw.wav" "$WORK/music_raw.keep.wav"
  [[ -n "$SFX" ]] && cp "$WORK/sfx_raw.wav" "$WORK/sfx_raw.keep.wav"
  uv run -q --no-project "${PY[@]}" "${NP[@]}" scratch_bed.py "$FILM"
  [[ -n "$SCORE" ]] && mv "$WORK/music_raw.keep.wav" "$WORK/music_raw.wav"
  [[ -n "$SFX" ]] && mv "$WORK/sfx_raw.keep.wav" "$WORK/sfx_raw.wav"
fi
KEEP=""; [[ $RENARRATE == 0 && -f "$FILM/audio/voice.wav" ]] && KEEP="--keep-voice"  # delivered voice is picture-locked
uv run -q --no-project "${PY[@]}" "${NP[@]}" "${LOUD[@]}" mix.py "$FILM" $KEEP
uv run -q --no-project "${PY[@]}" "${NP[@]}" "${LOUD[@]}" phonecheck.py "$FILM"
ffmpeg -hide_banner -nostats -i "$FILM/audio/mix.wav" -af ebur128=peak=true -f null - 2>&1 | grep -E "^\s+(I|Peak):"
