#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: GODOT_BIN=/path/to/Godot ./scripts/record_gui.sh [role] [options]

Roles:
  chaser (default) | runner

Options:
  --artifact {movie,paths,both,overlay}  Artifact bundle to generate (default: both)
  --camera-preset PRESET                 Camera preset to apply (e.g., showcase, topdown)
  --fps FPS                              Recording FPS (default: 60)
  --quality {high,low}                   Render quality preset (default: high)
  --output PATH                          Base output path or directory for artifacts
  --label NAME                           Stem label when --output is omitted (default: showcase-<role>)
  --title TEXT                           Custom title for path plot overlay
  --overlay                              Produce overlay video even if --artifact != overlay
  --help                                 Show this message
USAGE
}

ROLE="chaser"
if [[ $# -gt 0 && $1 != --* ]]; then
  ROLE="$1"
  shift
fi

ARTIFACT="both"
CAMERA_PRESET=""
FPS=60
QUALITY="high"
OUTPUT=""
LABEL=""
TITLE=""
EXTRA_OVERLAY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --artifact)
      ARTIFACT="$2"; shift 2 ;;
    --camera-preset)
      CAMERA_PRESET="$2"; shift 2 ;;
    --fps)
      FPS="$2"; shift 2 ;;
    --quality)
      QUALITY="$2"; shift 2 ;;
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

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")"/.. && pwd)"

if [[ -z "${GODOT_BIN:-}" ]]; then
  echo "Set GODOT_BIN to your Godot 4 binary path (e.g., /Applications/Godot.app/Contents/MacOS/Godot)." >&2
  exit 1
fi

LABEL_DEFAULT="showcase-${ROLE}"
if [[ -z "$LABEL" ]]; then
  LABEL="$LABEL_DEFAULT"
fi
if [[ -z "$TITLE" ]]; then
  TITLE="Showcase (${ROLE})"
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

export AI_TRAINING_MODE=1
export AI_CONTROL_ALL_AGENTS=1
export AI_RECORD=$(( produce_video ))
export AI_RECORD_FPS="$FPS"
export AI_RENDER_QUALITY="$QUALITY"
if [[ $produce_paths -eq 1 ]]; then
  export AI_LOG_TRAJECTORIES=1
fi
if [[ -n "$CAMERA_PRESET" ]]; then
  export AI_CAMERA_PRESET="$CAMERA_PRESET"
fi

if [[ "$ROLE" == "runner" ]]; then
  export AI_IS_IT=0
else
  export AI_IS_IT=1
fi

echo "Launching Godot GUI with recording enabled (role: $ROLE, artifact: $ARTIFACT)"
"$GODOT_BIN" --path "$ROOT_DIR/godot"
echo "Godot exited. Generating capture artifacts..."

cmd=(python3 "$ROOT_DIR/scripts/generate_capture_artifacts.py" --artifact "$ARTIFACT" --fps "$FPS" --label "$LABEL" --title "$TITLE")
if [[ -n "$OUTPUT" ]]; then
  cmd+=(--output "$OUTPUT")
fi
if [[ $EXTRA_OVERLAY -eq 1 && "$ARTIFACT" != "overlay" ]]; then
  cmd+=(--overlay)
fi
"${cmd[@]}"

echo "Capture complete. Check generated files for the requested artifacts."
