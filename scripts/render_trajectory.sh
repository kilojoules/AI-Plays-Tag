#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: GODOT_BIN=/path/to/Godot AI_REPLAY_PATH=/path/to/trajectory.jsonl ./scripts/render_trajectory.sh [quality] [options]

Positional (legacy):
  quality   Optional initial argument ('low' or 'high'); defaults to high.

Options:
  --quality {low,high}                   Render quality preset (overrides positional argument)
  --artifact {movie,paths,both,overlay}  Artifact bundle to generate (default: both)
  --camera-preset PRESET                 Camera preset to apply during replay capture
  --fps FPS                              Recording FPS when capturing video (default: 60)
  --output PATH                          Base output path or directory for artifacts
  --label NAME                           Stem label when --output is omitted (default: replay-<timestamp>)
  --title TEXT                           Custom title for the path plot (default: Trajectory Replay)
  --overlay                              Produce an overlay video even if --artifact != overlay
  --help                                 Show this message
USAGE
}

normalize_quality() {
  printf '%s' "$1" | tr '[:upper:]' '[:lower:]'
}

QUALITY="high"
ARTIFACT="both"
CAMERA_PRESET=""
FPS=60
OUTPUT=""
LABEL=""
TITLE=""
EXTRA_OVERLAY=0

if [[ $# -gt 0 && $1 != --* ]]; then
  QUALITY="$(normalize_quality "$1")"
  shift
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --quality)
      QUALITY="$(normalize_quality "$2")"; shift 2 ;;
    --artifact)
      ARTIFACT="$2"; shift 2 ;;
    --camera-preset)
      CAMERA_PRESET="$2"; shift 2 ;;
    --fps)
      FPS="$2"; shift 2 ;;
    --output)
      OUTPUT="$2"; shift 2 ;;
    --label)
      LABEL="$2"; shift 2 ;;
    --title)
      TITLE="$2"; shift 2 ;;
    --overlay)
      EXTRA_OVERLAY=1; shift ;;
    --help)
      usage; exit 0 ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      exit 1 ;;
  esac
done

if [[ "$QUALITY" != "low" && "$QUALITY" != "high" ]]; then
  echo "Quality must be 'low' or 'high' (got '$QUALITY')" >&2
  exit 1
fi

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")"/.. && pwd)"

if [[ -z "${GODOT_BIN:-}" ]]; then
  echo "Set GODOT_BIN to your Godot 4 binary (e.g., /Applications/Godot.app/Contents/MacOS/Godot)" >&2
  exit 1
fi

if [[ -z "${AI_REPLAY_PATH:-}" ]]; then
  echo "Set AI_REPLAY_PATH to a trajectory (user://trajectories/ep_XXXXX.jsonl)." >&2
  exit 1
fi

LABEL_DEFAULT="replay"
if [[ -z "$LABEL" ]]; then
  LABEL="$LABEL_DEFAULT"
fi
if [[ -z "$TITLE" ]]; then
  TITLE="Trajectory Replay"
fi

produce_paths=0
produce_video=0
case "$ARTIFACT" in
  movie) produce_video=1 ;;
  paths) produce_paths=1 ;;
  both) produce_paths=1; produce_video=1 ;;
  overlay) produce_paths=1; produce_video=1 ;;
  *)
    echo "Unsupported artifact mode: $ARTIFACT" >&2
    exit 1 ;;
esac
if [[ $EXTRA_OVERLAY -eq 1 ]]; then
  produce_paths=1
  produce_video=1
fi

if [[ $produce_video -eq 1 ]]; then
  PYTHONPATH="$ROOT_DIR" python3 - <<'PY'
from scripts.capture_utils import clean_frames_dir, resolve_frames_dir
clean_frames_dir(resolve_frames_dir())
PY
fi

export AI_RECORD=$(( produce_video ))
export AI_RECORD_FPS="$FPS"
export AI_RENDER_QUALITY="$QUALITY"
export AI_LOG_TRAJECTORIES=$(( produce_paths ))
if [[ -n "$CAMERA_PRESET" ]]; then
  export AI_CAMERA_PRESET="$CAMERA_PRESET"
fi

echo "Launching Replay scene with recording enabled (quality: $QUALITY, artifact: $ARTIFACT)"
"$GODOT_BIN" --path "$ROOT_DIR/godot" "res://scenes/Replay.tscn"
echo "Replay complete. Generating capture artifacts..."

cmd=(python3 "$ROOT_DIR/scripts/generate_capture_artifacts.py" --artifact "$ARTIFACT" --fps "$FPS" --label "$LABEL" --title "$TITLE" --trajectory "$AI_REPLAY_PATH")
if [[ -n "$OUTPUT" ]]; then
  cmd+=(--output "$OUTPUT")
fi
if [[ $EXTRA_OVERLAY -eq 1 && "$ARTIFACT" != "overlay" ]]; then
  cmd+=(--overlay)
fi
"${cmd[@]}"

echo "Artifacts ready."
