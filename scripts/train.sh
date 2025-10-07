#!/usr/bin/env bash
set -euo pipefail

# Train the agents using the Pixi environment.
usage() {
  cat <<'USAGE'
Usage: scripts/train.sh [mode] [options]

Modes:
  live-seeker (default) | live-hider

Options:
  --artifact {movie,paths,both,overlay}  Artifact bundle to produce after the run (default: overlay)
  --camera-preset PRESET                 Camera preset for capture scenes
  --fps FPS                              Recording FPS when capturing video (default: 60)
  --output PATH                          Base output path or directory for artifacts
  --label NAME                           Stem label when --output is omitted (default: run-<mode>-<id>)
  --title TEXT                           Custom title for generated path plot
  --overlay                              Produce an overlay video even if --artifact != overlay
  --help                                 Show this message
USAGE
}

# Modes:
#   live-seeker (default): Run server (PyTorch) and Godot headless with AI as seeker
#   live-hider:            Run server (PyTorch) and Godot headless with AI as hider

MODE="live-seeker"
if [[ $# -gt 0 && $1 != --* ]]; then
  MODE="$1"
  shift
fi

ARTIFACT="overlay"
CAMERA_PRESET=""
OUTPUT=""
LABEL=""
TITLE=""
EXTRA_OVERLAY=0
RECORD_FPS="${AI_RECORD_FPS:-60}"
TRAIN_CONTROL_ALL="${AI_CONTROL_ALL_AGENTS:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --artifact)
      ARTIFACT="$2"; shift 2 ;;
    --camera-preset)
      CAMERA_PRESET="$2"; shift 2 ;;
    --output)
      OUTPUT="$2"; shift 2 ;;
    --label)
      LABEL="$2"; shift 2 ;;
    --title)
      TITLE="$2"; shift 2 ;;
    --fps)
      RECORD_FPS="$2"; shift 2 ;;
    --overlay)
      EXTRA_OVERLAY=1; shift ;;
    --help)
      usage; exit 0 ;;
    *)
      echo "[train.sh] Unknown option: $1" >&2
      usage
      exit 1 ;;
  esac
done

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")"/.. && pwd)"
PORT=8765
RUN_ID="${TRAIN_RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
DEBUG_DIR="$ROOT_DIR/debug/$RUN_ID"
SERVER_LOG_PATH="$DEBUG_DIR/server.log"
GODOT_LOG_PATH="$DEBUG_DIR/godot.log"
COLLECTED_DEBUG=0

LABEL_DEFAULT="run-${MODE}-${RUN_ID}"
if [[ -z "$LABEL" ]]; then
  LABEL="$LABEL_DEFAULT"
fi
if [[ -z "$TITLE" ]]; then
  TITLE="Training Run (${MODE})"
fi

produce_paths=0
produce_video=0
case "$ARTIFACT" in
  movie) produce_video=1 ;;
  paths) produce_paths=1 ;;
  both) produce_paths=1; produce_video=1 ;;
  overlay) produce_paths=1; produce_video=1 ;;
  *)
    echo "[train.sh] Unsupported artifact mode: $ARTIFACT" >&2
    exit 1 ;;
esac
if [[ $EXTRA_OVERLAY -eq 1 ]]; then
  produce_paths=1
  produce_video=1
fi

mkdir -p "$DEBUG_DIR"
echo "[train.sh] Debug artifacts directory: $DEBUG_DIR"
echo "$DEBUG_DIR" > "$ROOT_DIR/.server.debugdir"

abort() { echo "[train.sh] $*" >&2; exit 1; }

need_cmd() { command -v "$1" >/dev/null 2>&1 || abort "Missing required command: $1"; }

if [[ $produce_video -eq 1 ]]; then
  PYTHONPATH="$ROOT_DIR" python3 - <<'PYTHON'
from scripts.capture_utils import clean_frames_dir, resolve_frames_dir
clean_frames_dir(resolve_frames_dir())
PYTHON
fi

if [[ $produce_video -eq 1 ]]; then
  export AI_RECORD=1
else
  export AI_RECORD=0
fi
export AI_RECORD_FPS="$RECORD_FPS"
if [[ $produce_paths -eq 1 ]]; then
  export AI_LOG_TRAJECTORIES=1
  PYTHONPATH="$ROOT_DIR" python3 - <<'PYTHON'
from scripts.capture_utils import resolve_trajectory_dir
resolve_trajectory_dir().mkdir(parents=True, exist_ok=True)
PYTHON
fi
if [[ -n "$CAMERA_PRESET" ]]; then
  export AI_CAMERA_PRESET="$CAMERA_PRESET"
fi

start_server_bg() {
  echo "[train.sh] Starting training server (Pixi env: train) ..."
  # If port already in use, skip starting a duplicate server
  if lsof -i TCP:$PORT -sTCP:LISTEN >/dev/null 2>&1; then
    echo "[train.sh] Port $PORT already in use; assuming server is running."
    return 0
  fi
  echo "[train.sh] Streaming server output to $SERVER_LOG_PATH"
  echo "[train.sh] Tip: run 'tail -f $SERVER_LOG_PATH' for live logs"
  (
    cd "$ROOT_DIR"
    exec pixi run -e train server
  ) >"$SERVER_LOG_PATH" 2>&1 &
  SERVER_PID=$!
  echo "$SERVER_PID" > "$ROOT_DIR/.server.pid"
  echo "[train.sh] Server PID: $SERVER_PID"
}

wait_for_port() {
  echo "[train.sh] Waiting for ws://127.0.0.1:$PORT ..."
  python3 - "$PORT" <<'PY'
import socket, sys, time
port=int(sys.argv[1])
deadline=time.time()+600  # allow long time on first pixi environment build
while time.time()<deadline:
    s=socket.socket(); s.settimeout(1.0)
    try:
        s.connect(("127.0.0.1", port)); s.close(); print("ready"); sys.exit(0)
    except Exception:
        time.sleep(0.5)
print("timeout")
sys.exit(1)
PY
}

run_godot_headless() {
  local role=$1 # seeker|hider
  local godot_bin="${GODOT_BIN:-}"
  # Try PATH names
  if [[ -z "$godot_bin" ]] && command -v godot4 >/dev/null 2>&1; then godot_bin="godot4"; fi
  if [[ -z "$godot_bin" ]] && command -v godot >/dev/null 2>&1; then godot_bin="godot"; fi
  # Try common macOS app bundle locations
  if [[ -z "$godot_bin" ]] && [[ -x "/Applications/Godot.app/Contents/MacOS/Godot" ]]; then godot_bin="/Applications/Godot.app/Contents/MacOS/Godot"; fi
  if [[ -z "$godot_bin" ]] && [[ -x "/Applications/Godot4.app/Contents/MacOS/Godot" ]]; then godot_bin="/Applications/Godot4.app/Contents/MacOS/Godot"; fi
  # Try user-provided Downloads path (macOS)
  if [[ -z "$godot_bin" ]] && [[ -x "/Users/julianquick/Downloads/Godot.app/Contents/MacOS/Godot" ]]; then godot_bin="/Users/julianquick/Downloads/Godot.app/Contents/MacOS/Godot"; fi
  # If still not found, keep server running and prompt user
  if [[ -z "$godot_bin" ]]; then
    cat <<MSG
[train.sh] Godot 4 binary not found in PATH.
[train.sh] Start the Editor manually and run the project:
[train.sh]   Project path: $ROOT_DIR/godot
[train.sh] Or set GODOT_BIN to your binary path, e.g.:
[train.sh]   export GODOT_BIN="/Applications/Godot.app/Contents/MacOS/Godot"
[train.sh] Press ENTER when done training to stop the server.
MSG
    read -r _
    return 0
  fi
  echo "[train.sh] Launching Godot headless ($godot_bin) with AI role: $role"
  local AI_IS_IT=1
  if [[ "$role" == "hider" ]]; then AI_IS_IT=0; fi
  local DURATION="${AI_TRAIN_DURATION:-0}"
  echo "[train.sh] Streaming Godot output to $GODOT_LOG_PATH"
  (
    cd "$ROOT_DIR"
    env \
      AI_TRAINING_MODE=1 \
      AI_IS_IT=$AI_IS_IT \
      AI_CONTROL_ALL_AGENTS=${TRAIN_CONTROL_ALL} \
      AI_MAX_STEPS_PER_EPISODE=${AI_MAX_STEPS_PER_EPISODE:-300} \
      AI_STEP_TICK_INTERVAL=${AI_STEP_TICK_INTERVAL:-1} \
      AI_RECORD=${AI_RECORD:-0} \
      AI_RECORD_FPS=${AI_RECORD_FPS:-$RECORD_FPS} \
      AI_LOG_TRAJECTORIES=${AI_LOG_TRAJECTORIES:-0} \
      "$godot_bin" --headless --display-driver headless --audio-driver Dummy --path "$ROOT_DIR/godot"
  ) >"$GODOT_LOG_PATH" 2>&1 &
  GODO_PID=$!
  if [[ "$DURATION" == "0" ]]; then
    echo "[train.sh] Godot PID: $GODO_PID (press Ctrl+C when you want to stop)"
    wait "$GODO_PID"
  else
    echo "[train.sh] Godot PID: $GODO_PID (will run for ${DURATION}s)"
    sleep "$DURATION"
    kill "$GODO_PID" 2>/dev/null || true
    wait "$GODO_PID" 2>/dev/null || true
  fi
}



generate_capture_artifacts() {
  local artifact_mode="$1"
  local label="$2"
  local title="$3"
  local overlay_flag="$4"
  local output_base="$5"
  local fps="$6"
  local copy_dir="$7"

  local cmd=(pixi run -e train python "$ROOT_DIR/scripts/generate_capture_artifacts.py" --artifact "$artifact_mode" --fps "$fps" --label "$label")
  if [[ -n "$title" ]]; then
    cmd+=(--title "$title")
  fi
  if [[ -n "$output_base" ]]; then
    cmd+=(--output "$output_base")
  fi
  if [[ -n "$copy_dir" ]]; then
    cmd+=(--copy-to "$copy_dir")
  fi
  if [[ "$overlay_flag" == "1" && "$artifact_mode" != "overlay" ]]; then
    cmd+=(--overlay)
  fi
  "${cmd[@]}"
}


cleanup() {
  if [[ -f "$ROOT_DIR/.server.pid" ]]; then
    local pid; pid="$(cat "$ROOT_DIR/.server.pid" || true)"
    if [[ -n "${pid}" ]] && ps -p "$pid" >/dev/null 2>&1; then
      echo "[train.sh] Stopping server (PID $pid)"
      kill "$pid" 2>/dev/null || true
    fi
    rm -f "$ROOT_DIR/.server.pid"
  fi
  if [[ $COLLECTED_DEBUG -eq 0 ]]; then
    bash "$ROOT_DIR/scripts/collect_debug_artifacts.sh" "$DEBUG_DIR" --server-log "$SERVER_LOG_PATH" --godot-log "$GODOT_LOG_PATH" || true
  fi
  rm -f "$ROOT_DIR/.server.debugdir"
  echo "[train.sh] Debug bundle: $DEBUG_DIR"
}
trap cleanup EXIT

case "$MODE" in
  live-seeker)
    need_cmd pixi
    echo "[train.sh] Pre-warming Pixi environment (train) ..."
    ( cd "$ROOT_DIR" && pixi run -e train python -c "import sys" )
    start_server_bg
    wait_for_port
    run_godot_headless "seeker"
    if [[ $produce_video -eq 1 || $produce_paths -eq 1 ]]; then
      generate_capture_artifacts "$ARTIFACT" "$LABEL" "$TITLE" "$EXTRA_OVERLAY" "$OUTPUT" "$RECORD_FPS" "$DEBUG_DIR"
    fi
    bash "$ROOT_DIR/scripts/collect_debug_artifacts.sh" "$DEBUG_DIR" --server-log "$SERVER_LOG_PATH" --godot-log "$GODOT_LOG_PATH"
    COLLECTED_DEBUG=1
    ;;
  live-hider)
    need_cmd pixi
    echo "[train.sh] Pre-warming Pixi environment (train) ..."
    ( cd "$ROOT_DIR" && pixi run -e train python -c "import sys" )
    start_server_bg
    wait_for_port
    run_godot_headless "hider"
    if [[ $produce_video -eq 1 || $produce_paths -eq 1 ]]; then
      generate_capture_artifacts "$ARTIFACT" "$LABEL" "$TITLE" "$EXTRA_OVERLAY" "$OUTPUT" "$RECORD_FPS" "$DEBUG_DIR"
    fi
    bash "$ROOT_DIR/scripts/collect_debug_artifacts.sh" "$DEBUG_DIR" --server-log "$SERVER_LOG_PATH" --godot-log "$GODOT_LOG_PATH"
    COLLECTED_DEBUG=1
    ;;
  *)
    echo "Usage: $0 [live-seeker|live-hider]"; exit 1;
    ;;
esac
