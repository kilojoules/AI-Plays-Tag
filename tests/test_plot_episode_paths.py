#!/usr/bin/env python3
"""Smoke-test the trajectory plotting helper."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
import sys
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.plot_episode_paths import render_episode_paths


SAMPLE_STEPS = [
    {"type": "meta", "episode": 0},
    {"type": "step", "episode": 1, "agent": "Agent1", "pos": [0.0, 0.0, 0.0]},
    {"type": "step", "episode": 1, "agent": "Agent1", "pos": [1.0, 0.0, 0.5]},
    {"type": "step", "episode": 1, "agent": "Agent2", "pos": [-1.0, 0.0, -0.5]},
    {"type": "step", "episode": 1, "agent": "Agent2", "pos": [-1.5, 0.0, -1.0]},
    {"type": "step", "episode": 2, "agent": "Agent1", "pos": [2.0, 0.0, 1.0]},
]


def write_sample(path: Path) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in SAMPLE_STEPS:
            fh.write(json.dumps(row))
            fh.write("\n")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        traj_path = tmp / "ep_sample.jsonl"
        output_path = tmp / "sample_paths.png"
        write_sample(traj_path)
        render_episode_paths(traj_path, output_path, episode=1, title="Smoke Test")
        if not output_path.exists():
            raise SystemExit("expected plot output to be created")
        if output_path.stat().st_size < 1024:
            raise SystemExit("plot output too small; rendering likely failed")
    print("[tests] plot_episode_paths smoke test passed")


if __name__ == "__main__":
    main()
