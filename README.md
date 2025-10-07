AI Tag Game (Godot + Python RL)

Overview
- Godot 4 project with a 3D tag arena, controllable agents, and core tag mechanics.
- Phase 2 introduces a Python WebSocket bridge and RL training stubs (PyTorch-ready).
- Entirely open-source stack: Godot, Python, PyTorch/TensorFlow optional, websockets, Blender/Krita/GIMP.

Structure
- `godot/`: Godot 4 project with scenes and scripts.
- `trainer/`: Python bridge and RL training scaffolding.

Quick Start (Phase 1: Manual Control)
- Open `godot/` in Godot 4.x.
- Run the main scene `scenes/Main.tscn`.
- Controls: WASD to move, Space to jump. Tab switches camera target.

Tag Rules
- One agent starts as "it". If the "it" agent’s tag area touches another agent that is not immune, the "it" status is transferred.
- Newly tagged agents gain short immunity to prevent immediate tag-back.

Phase 2 Bridge (Preview)
- Godot side can be wired to a WebSocket client (`scripts/rl_client.gd`).
- Python side launches a WebSocket server (`trainer/server.py`) that serves `act`/`act_batch` requests and consumes `transition_batch` payloads streamed from Godot.
- PPO/training scaffolding included (`trainer/ppo.py`) as a starting point.

End-to-End Training with Godot (Live)
- The server can learn from Godot by collecting transitions and updating a policy online (simple PPO-style update).
- In Godot, select the `RLEnv` node and set:
  - `training_mode = true`
  - `control_all_agents = true` (both agents are controlled by the policy; they learn together)
  - `ai_is_it = true` or `false` picks which agent starts as "it" on reset (roles still change through tagging).
  - Optional: adjust `step_tick_interval`, `tag_bonus`, `progress_reward_scale`.
  - Optional: `legacy_act_fallback` sends one-agent `act` requests for older Python bridges (default disabled).
- Start the training server with PyTorch:
  - `pixi run -e train server`
- Run the Godot scene `scenes/Main.tscn` and watch the learning progress. The server periodically saves `trainer/policy.pt`.

Python Environment (Pixi preferred)
- Why Pixi: pip on Python 3.13 lacks PyTorch wheels; Pixi pins a compatible Python and installs from conda-forge/pytorch channels.
- Install Pixi (see https://pixi.sh for platform-specific install), then from repo root:
  - `pixi run -e default server`  # runs `trainer/server.py` with Python 3.11, websockets, numpy
  - `pixi run -e train server`    # starts the server and loads `policy.pt` for inference
  - `pixi run -e train plot`      # regenerate charts from `trainer/logs/metrics.csv`
  - `pixi run tests`              # headless Godot test suite (uses `scripts/run_godot_tests.sh`)
  - `pixi run collect-debug`      # gather logs/metrics into `debug/<timestamp>/`

Pip (optional, server-only)
- If you only need the WebSocket server (no PyTorch), you can also do:
  - `cd trainer && python3 -m venv .venv && source .venv/bin/activate`
  - `pip install websockets numpy`  # skip torch for now
  - `python server.py`

Wire Godot to the Server
- The main scene now includes an `RLClient` (auto-connects to `ws://127.0.0.1:8765`) and an `RLEnv` that requests actions.
- Start the Python server first (`pixi run -e default server`), then run the Godot scene `scenes/Main.tscn`.
- With `control_all_agents=true`, both agents use the shared policy (self-play). With training enabled, the server updates the policy over time; otherwise it uses random or a saved `policy.pt`.

Recording an Animation (Open-Source)
- Add a `Node` to the scene and attach `scripts/recorder.gd`.
- Set `enabled=true` to dump frames into `user://frames` while the scene runs.
- Encode to video:
  - macOS/Linux: `ffmpeg -r 60 -i $HOME/Library/Application\ Support/Godot/app_userdata/AI\ Tag\ Game/frames/frame_%05d.png -c:v libx264 -pix_fmt yuv420p out.mp4`
  - Windows: adjust the `app_userdata` path under `%APPDATA%/Godot/app_userdata/AI Tag Game/frames`.

Minimal “Learning” Demo
- Enable `RLEnv.training_mode`, run `pixi run -e train server`, then run the Godot scene. Policy updates online and is saved as `trainer/policy.pt`.
- Record frames with `recorder.gd` or screen capture; stitch multiple runs to show progression.
- Role-specific checkpoints are saved as `trainer/policy_seeker.pt` and `trainer/policy_hider.pt`; the debug collector copies both for post-run analysis.

Reward Notes
- Reward-shaping decisions, open questions, and tuning history live in `REWARD_NOTES.md`. Update it whenever you adjust parameters in `godot/scripts/rl_env.gd`.

Additional Docs
- `docs/trajectory_rendering.md` walks through replay generation with `scripts/render_trajectory.sh` and `Replay.tscn`.
- `docs/ws_protocol.md` captures the JSON contract between Godot and the Python trainer.

Debug Artifacts
- `bash scripts/train.sh live-seeker` and `live-hider` now stream Godot/server logs to `debug/<timestamp>/` dirs and automatically snapshot metrics, policies, and encodes.
- Use `bash scripts/collect_debug_artifacts.sh [dest]` (or `pixi run collect-debug`) to bundle logs manually; pass `--server-log/--godot-log` to add extra files.
- Collected bundles include `metadata.txt` with git revision, making bug triage reproducible.
- Trainer metrics now track advantage statistics and PPO losses; rerun `pixi run -e train plot` to render the new charts (`advantage_mean.png`, `policy_loss.png`, etc.).

Shell Script (one command training)
- Use `scripts/train.sh` to orchestrate server + Godot headless; the command now handles artifact capture directly. Examples:
  - `bash scripts/train.sh live-seeker --artifact overlay --camera-preset showcase` # produces MP4, path plot, and picture-in-picture overlay
  - `bash scripts/train.sh live-hider --artifact paths --output debug/highlights`    # skips video, writes only the 2-D map to the target directory
- `--artifact` accepts `movie`, `paths`, `both`, or `overlay` (overlay emits the base MP4, the path PNG, and a composite overlay video).
- `--camera-preset` forwards to `AI_CAMERA_PRESET` (`showcase`, `follow`, `topdown`, ...); presets are shared with the GUI capture scripts.
- `--label`, `--output`, and `--title` let you control artifact naming without renaming files after the fact.
- The script requires Pixi and forces Godot into true headless mode (`--display-driver headless --audio-driver Dummy`). Training should **never** surface a GUI window; if one appears, treat it as a bug.
- Environment overrides for headless tuning (optional):
  - `AI_DISTANCE_REWARD_SCALE`, `AI_SEEKER_TIME_PENALTY`, `AI_WIN_BONUS`, `AI_STEP_TICK_INTERVAL`
  - `AI_TRAIN_DURATION` (seconds to run the headless client before shutting down)
  - Most capture flags (`AI_RECORD`, `AI_LOG_TRAJECTORIES`, `AI_CAMERA_PRESET`) are auto-managed according to `--artifact`, but you can still force them manually if you need custom behaviour.

Record With GUI
- `scripts/record_gui.sh` accepts the same capture switches as `train.sh` (`--artifact`, `--camera-preset`, `--overlay`, etc.). Example: `GODOT_BIN=/Applications/Godot.app/Contents/MacOS/Godot bash scripts/record_gui.sh chaser --artifact overlay`.
- The script clears stale frames, launches the GUI client, and runs `scripts/generate_capture_artifacts.py` as soon as you close Godot—no need to call `encode_frames.sh` manually unless you want ad-hoc control.
- Artifacts default to `showcase-<role>-<timestamp>.*`. Override with `--output` or `--label` if you prefer dedicated folders.
- For a quick random-behaviour showcase, use the Pixi helper: `GODOT_BIN=/Applications/Godot.app/Contents/MacOS/Godot pixi run random-animation -- --artifact overlay`. It spins up a lightweight random-policy server, records frames with a progress bar, and outputs both the 2-D top-down path map and an overlay video by default.
- Trajectory plots come from `scripts/plot_episode_paths.py`. You can rerun it directly (`python scripts/plot_episode_paths.py <ep.jsonl> replay_paths.png --title "Custom"`) to experiment with styling.
- Trade fidelity for speed with flags like `--quality low`, `--fps 30`, or a smaller frame count; the helpers propagate these to Godot and ffmpeg for you.


About the WebSocket Error
- Seeing `opening handshake failed ... invalid Connection header: keep-alive` means something tried to open the port with plain HTTP (e.g., a browser). It’s normal.
- Run the Godot scene (which uses a proper WebSocket client) to establish a valid connection.

Open-Source Only
- Uses only open-source tools; no proprietary dependencies.

Version Control
- A `.gitignore` is included. Initialize your repo with `git init` in the project root.
