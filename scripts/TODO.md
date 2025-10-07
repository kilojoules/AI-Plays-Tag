# Scripts TODO

- [x] Extend `run_godot_tests.sh` and headless test scenes to cover physics and observation sanity checks (`tests/run_tests.gd` now validates obs length + ray masks).
- [x] Add a helper to collect debug artifacts under `debug/YYYYMMDD_HHmmss/` after failures (server and Godot logs). Implemented `scripts/collect_debug_artifacts.sh` with bundling support.
- [x] Provide a Pixi task (e.g., `pixi run plot`) that regenerates charts from `trainer/logs/metrics.csv`. Added `plot`, `tests`, `collect-debug` tasks to `pixi.toml`.
- [x] Teach `train.sh` to capture server stdout/stderr to `debug/` when runs are interrupted (logs now streamed to per-run directories with automatic bundling).
- [x] Add a script that records a random-behavior agent animation and surfaces a loading bar while frames encode. (`scripts/record_random_animation.py` now shares capture utilities, progress bars cover capture + encoding, and `pixi run random-animation` defaults to overlay artefacts.)
- [x] Extend capture scripts to output 2-D path plots (and optional movies) for trained vs. random showcases; integrate new `plot_episode_paths.py` helper. (`train.sh`, `record_gui.sh`, and `render_trajectory.sh` now call `generate_capture_artifacts.py` with overlay support.)
