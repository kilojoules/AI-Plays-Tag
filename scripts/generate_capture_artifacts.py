#!/usr/bin/env python3
"""Encode recorded frames and render path plots with optional overlays."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, List

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.capture_utils import (  # noqa: E402
    copy_artifacts,
    encode_frames_with_progress,
    latest_trajectory_path,
    overlay_paths_on_video,
    project_root,
    resolve_frames_dir,
    resolve_trajectory_dir,
    timestamp,
)
from scripts.plot_episode_paths import render_episode_paths  # noqa: E402

ARTIFACT_CHOICES = ("movie", "paths", "both", "overlay")


def compute_base_stem(output: Path | None, label: str) -> Path:
    base_output = output
    if base_output is None:
        return project_root() / f"{label}-{timestamp()}"
    base_output = base_output.expanduser().resolve()
    if base_output.is_dir():
        return base_output / f"{label}-{timestamp()}"
    if base_output.suffix:
        return base_output.with_suffix("")
    return base_output


def render_paths(trajectory: Path, output: Path, title: str | None) -> None:
    if not trajectory.exists():
        raise RuntimeError(f"Trajectory not found: {trajectory}")
    output.parent.mkdir(parents=True, exist_ok=True)
    render_episode_paths(trajectory, output, title=title)


def main() -> None:
    parser = argparse.ArgumentParser(description="Produce capture artifacts from recorded frames and trajectories.")
    parser.add_argument("--artifact", choices=ARTIFACT_CHOICES, default="both", help="Which artifact bundle to generate")
    parser.add_argument("--output", type=Path, default=None, help="Base output path or directory")
    parser.add_argument("--label", type=str, default="capture", help="Stem label used when --output is not provided")
    parser.add_argument("--fps", type=int, default=60, help="FPS used for encoding frames")
    parser.add_argument("--title", type=str, default=None, help="Optional title for the path plot")
    parser.add_argument("--trajectory", type=Path, default=None, help="Explicit trajectory file to render")
    parser.add_argument("--frames-dir", type=Path, default=None, help="Override frames directory")
    parser.add_argument(
        "--trajectories-dir",
        type=Path,
        default=None,
        help="Override trajectories directory when --trajectory is not supplied",
    )
    parser.add_argument(
        "--copy-to",
        type=Path,
        default=None,
        help="Directory where produced artifacts are copied (e.g., debug bundles)",
    )
    parser.add_argument(
        "--overlay",
        action="store_true",
        help="Also generate an overlay video even when --artifact is not 'overlay'.",
    )
    args = parser.parse_args()

    artifact = args.artifact
    produce_video = artifact in ("movie", "both", "overlay")
    produce_paths = artifact in ("paths", "both", "overlay")
    produce_overlay = artifact == "overlay" or args.overlay

    frames_dir = (args.frames_dir or resolve_frames_dir()).expanduser().resolve()
    traj_dir = (args.trajectories_dir or resolve_trajectory_dir()).expanduser().resolve()

    base_stem = compute_base_stem(args.output, args.label)

    movie_path: Path | None = base_stem.with_suffix(".mp4") if produce_video else None
    path_plot_path: Path | None = (
        base_stem.with_name(base_stem.name + "_paths").with_suffix(".png") if produce_paths else None
    )
    overlay_path: Path | None = (
        base_stem.with_name(base_stem.name + "_overlay").with_suffix(".mp4") if produce_overlay else None
    )

    trajectory_path: Path | None = None
    if produce_paths or produce_overlay:
        if args.trajectory is not None:
            trajectory_path = args.trajectory.expanduser().resolve()
        else:
            trajectory_path = latest_trajectory_path(traj_dir)
        if trajectory_path is None:
            raise RuntimeError("No trajectory file found to render paths")

    produced: List[Path] = []

    if produce_video:
        if movie_path is None:
            raise RuntimeError("Internal error: movie output path missing")
        encode_frames_with_progress(frames_dir, movie_path, args.fps)
        produced.append(movie_path)
        print(f"[capture] video saved to {movie_path}")

    if produce_paths:
        if path_plot_path is None or trajectory_path is None:
            raise RuntimeError("Internal error: path plot configuration incomplete")
        render_paths(trajectory_path, path_plot_path, title=args.title)
        produced.append(path_plot_path)
        print(f"[capture] path plot saved to {path_plot_path}")

    if produce_overlay:
        if overlay_path is None or movie_path is None or path_plot_path is None:
            raise RuntimeError("Cannot produce overlay without both video and path plot")
        overlay_paths_on_video(movie_path, path_plot_path, overlay_path)
        produced.append(overlay_path)
        print(f"[capture] overlay video saved to {overlay_path}")

    if args.copy_to and produced:
        copy_artifacts(produced, args.copy_to.expanduser().resolve())
        print(f"[capture] copied artifacts to {args.copy_to}")

    if not produced:
        raise RuntimeError("No artifacts were produced. Did you request --artifact=paths without trajectories?")


if __name__ == "__main__":
    main()
