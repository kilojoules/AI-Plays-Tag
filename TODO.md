# Master TODO

Legend:
- [ ] not started
- [I] in progress
- [x] done / merged

# Fill in TODOS here:

## Notes
- Update the checkboxes in the sub TODO files directly; reflect high-level status flips here once merged.

- [x] Train the seeker and hider agents *(latest policies saved to `trainer/policy_seeker.pt` / `trainer/policy_hider.pt`; metrics/charts updated via `pixi run plot`)*
- [x] Wire the capture tooling (shell + Python) to accept camera presets and artifact selection consistently. *(Shared CLI options + `generate_capture_artifacts.py` underpin train/gui/replay scripts.)*
- [x] Add automated coverage for the new trajectory plotter and ensure it runs in `pixi run tests`. *(Added `tests/test_plot_episode_paths.py` and hooked into `scripts/run_godot_tests.sh`.)*
- [x] Explore richer showcase outputs (overlay the path map onto video frames, branded legend, etc.). *(Overlay mode + branding hooks now available via capture scripts.)*
- [I] Clean git status and sync back to `main` once capture tooling changes are recorded.
