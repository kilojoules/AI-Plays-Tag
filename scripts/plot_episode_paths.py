#!/usr/bin/env python3
"""Generate a 2-D overhead plot of agent paths from a trajectory JSONL file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

AgentPath = List[Tuple[float, float]]


def _normalize_base_path(path: Path) -> Path:
    if path.suffix:
        return path.with_suffix("")
    return path


def _load_paths(lines: Iterable[str], episode: int | None = None) -> Dict[str, AgentPath]:
    paths: Dict[str, AgentPath] = {}
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if payload.get("type") != "step":
            continue
        ep_id = payload.get("episode")
        if episode is not None and ep_id != episode:
            continue
        agent = str(payload.get("agent", ""))
        pos = payload.get("pos")
        if not (isinstance(pos, list) and len(pos) >= 3):
            continue
        paths.setdefault(agent, []).append((float(pos[0]), float(pos[2])))
    return paths


def render_episode_paths(
    input_path: Path,
    output_path: Path,
    episode: int | None = None,
    title: str | None = None,
    cmap: Dict[str, str] | None = None,
    arena_half_size: float | None = None,
) -> None:
    data = _load_paths(input_path.read_text().splitlines(), episode)
    if not data:
        raise RuntimeError(f"No step data found in {input_path}")

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_aspect("equal", adjustable="box")

    colors = cmap or {
        "Agent1": "tab:blue",
        "Agent2": "tab:orange",
    }

    for agent, points in data.items():
        if not points:
            continue
        xs, zs = zip(*points)
        color = colors.get(agent, None)
        ax.plot(xs, zs, label=agent, color=color, linewidth=2.0)
        ax.scatter([xs[0]], [zs[0]], marker="o", color=color, edgecolor="white", s=60, zorder=3)
        ax.scatter([xs[-1]], [zs[-1]], marker="X", color=color, edgecolor="white", s=80, zorder=3)

    if arena_half_size is not None and arena_half_size > 0:
        size = arena_half_size * 2
        lower_left = (-arena_half_size, -arena_half_size)
        rect = Rectangle(lower_left, size, size, linewidth=1.5, edgecolor="black", facecolor="none", linestyle="--")
        ax.add_patch(rect)

    ax.set_xlabel("X (meters)")
    ax.set_ylabel("Z (meters)")
    if title:
        ax.set_title(title)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(True, alpha=0.3)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a path plot from a trajectory JSONL file.")
    parser.add_argument("input", type=Path, help="Trajectory JSONL to plot")
    parser.add_argument("output", type=Path, help="PNG path to write")
    parser.add_argument("--episode", type=int, default=None, help="Episode number to filter (default: latest in file)")
    parser.add_argument("--title", type=str, default=None, help="Custom title for the plot")
    parser.add_argument(
        "--arena-half-size",
        type=float,
        default=8.0,
        help="Half-width of the playable arena; draws a dashed bounding box (default: 8.0). Pass 0 to disable.",
    )
    args = parser.parse_args()

    episode = args.episode
    if episode is None:
        # Determine the last episode id in the file
        last_ep = None
        for line in args.input.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if payload.get("type") == "step" and "episode" in payload:
                last_ep = payload["episode"]
        episode = last_ep

    if episode is None:
        raise RuntimeError("Could not determine an episode to render")

    arena_half = None if args.arena_half_size <= 0 else args.arena_half_size
    render_episode_paths(
        args.input,
        args.output,
        episode=episode,
        title=args.title,
        arena_half_size=arena_half,
    )


if __name__ == "__main__":
    main()
