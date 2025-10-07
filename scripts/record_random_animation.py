#!/usr/bin/env python3
"""Automate recording a random-behaviour tag animation with a progress bar.

This script spins up a lightweight WebSocket server that returns random actions,
launches Godot with recording enabled, watches the captured frame count, and
finally encodes frames into an MP4 while displaying a loading bar so the user
knows the job is advancing. Pass `--quality low` or lower the FPS/frame count to
trade fidelity for much faster turnaround when you only need a preview.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import platform
import random
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional

import websockets

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.capture_utils import (
    clean_frames_dir,
    count_frames,
    encode_frames_with_progress,
    ensure_godot_bin,
    format_bar,
    latest_trajectory_path,
    resolve_frames_dir,
    resolve_trajectory_dir,
    timestamp,
)

# Constants
DEFAULT_PORT = 8765
DEFAULT_FRAMES = 900  # 15 seconds at 60 FPS
DEFAULT_FPS = 60

ARTIFACT_CHOICES = ("paths", "movie", "both")


@dataclass
class RandomServerConfig:
    host: str = "127.0.0.1"
    port: int = DEFAULT_PORT
    jump_chance: float = 0.15
    seed: Optional[int] = None


class RandomPolicyServer:
    """Minimal server that returns uniform random actions for each agent."""

    def __init__(self, config: RandomServerConfig) -> None:
        self.config = config
        self._rng = random.Random(config.seed if config.seed is not None else time.time())
    def sample_action(self) -> list[float]:
        move_x = self._rng.uniform(-1.0, 1.0)
        move_z = self._rng.uniform(-1.0, 1.0)
        jump = 1.0 if self._rng.random() < self.config.jump_chance else 0.0
        return [move_x, move_z, jump]

    async def handler(self, websocket: websockets.WebSocketServerProtocol) -> None:
        name = f"{websocket.remote_address}" if websocket.remote_address else "client"
        print(f"[server] client connected: {name}")
        try:
            async for message in websocket:
                try:
                    payload = json.loads(message)
                except json.JSONDecodeError:
                    continue
                msg_type = payload.get("type")
                if msg_type == "act_batch":
                    obs: Dict[str, Iterable[float]] = payload.get("obs", {})
                    actions = {agent: self.sample_action() for agent in obs.keys()}
                    await websocket.send(json.dumps({"type": "action_batch", "actions": actions}))
                elif msg_type == "act":
                    await websocket.send(json.dumps({"type": "action", "action": self.sample_action()}))
                else:
                    # Ignore transition batches and other bookkeeping messages.
                    continue
        except websockets.ConnectionClosedOK:
            pass
        except websockets.ConnectionClosedError:
            pass
        finally:
            print(f"[server] client disconnected: {name}")

    @contextlib.asynccontextmanager
    async def run(self) -> Iterable[None]:
        async with websockets.serve(self.handler, self.config.host, self.config.port):
            print(f"[server] listening on ws://{self.config.host}:{self.config.port}")
            yield





async def launch_godot(
    root_dir: Path,
    fps: int,
    target_frames: int,
    quality: str,
    record_frames: bool,
    log_trajectories: bool,
    camera_preset: str | None,
) -> None:
    frames_dir = resolve_frames_dir()
    if record_frames:
        clean_frames_dir(frames_dir)
    godot_bin = ensure_godot_bin()

    env = os.environ.copy()
    env.update(
        {
            "AI_TRAINING_MODE": "1",
            "AI_CONTROL_ALL_AGENTS": "1",
            "AI_RECORD": "1" if record_frames else "0",
            "AI_RECORD_FPS": str(fps),
            "AI_RENDER_QUALITY": quality,
            "DISABLE_POLICY_LOAD": "1",
        }
    )
    if log_trajectories:
        env["AI_LOG_TRAJECTORIES"] = "1"
    if camera_preset:
        env["AI_CAMERA_PRESET"] = camera_preset

    print("[run] launching Godot GUI with recording enabled")
    proc = await asyncio.create_subprocess_exec(
        str(godot_bin),
        "--path",
        str(root_dir / "godot"),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
    )

    async def _drain(stream: asyncio.StreamReader, label: str) -> None:
        while True:
            line = await stream.readline()
            if not line:
                break
            text = line.decode(errors="ignore").rstrip()
            if text:
                print(f"[{label}] {text}")

    drain_stdout = asyncio.create_task(_drain(proc.stdout, "godot"))
    drain_stderr = asyncio.create_task(_drain(proc.stderr, "godot"))

    recorded = 0
    target_seconds = target_frames / max(1, fps)
    start_time = time.time()
    try:
        while True:
            if proc.returncode is not None:
                break
            if record_frames:
                recorded = count_frames(frames_dir)
                progress = min(recorded / target_frames, 1.0)
                print(f"\r[run] capturing frames {format_bar(progress)} ({recorded}/{target_frames})", end="", flush=True)
                if recorded >= target_frames:
                    print("\n[run] target reached; stopping Godot")
                    if platform.system().lower() == "windows":
                        proc.send_signal(signal.CTRL_BREAK_EVENT)  # type: ignore[attr-defined]
                    else:
                        proc.send_signal(signal.SIGINT)
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=5.0)
                    except asyncio.TimeoutError:
                        proc.kill()
                    break
            else:
                elapsed = time.time() - start_time
                progress = min(elapsed / target_seconds, 1.0)
                print(f"\r[run] simulating episode {format_bar(progress)} ({elapsed:4.1f}s/{target_seconds:4.1f}s)", end="", flush=True)
                if elapsed >= target_seconds:
                    print("\n[run] target reached; stopping Godot")
                    if platform.system().lower() == "windows":
                        proc.send_signal(signal.CTRL_BREAK_EVENT)  # type: ignore[attr-defined]
                    else:
                        proc.send_signal(signal.SIGINT)
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=5.0)
                    except asyncio.TimeoutError:
                        proc.kill()
                    break
            await asyncio.sleep(0.5)
    finally:
        print("\r", end="")
        await asyncio.sleep(0.1)
        if proc.returncode is None:
            proc.kill()
        await proc.wait()
        await drain_stdout
        await drain_stderr
    print(f"[run] Godot exited with code {proc.returncode}")





async def main() -> None:
    parser = argparse.ArgumentParser(description="Record a random-behaviour tag animation with a loading bar.")
    parser.add_argument(
        "--artifact",
        choices=ARTIFACT_CHOICES,
        default="paths",
        help="Which artifact(s) to produce: 2D path plot, MP4 movie, or both (default: paths).",
    )
    parser.add_argument(
        "--allow-gui",
        action="store_true",
        help="Explicitly acknowledge that this script launches the Godot GUI and may steal focus.",
    )
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES, help="Number of frames to capture (default: 900)")
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS, help="Recording FPS (default: 60)")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Base output path. If a file is provided, its stem is used for all artifacts (default: capture-<timestamp>).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Seed for random policy server")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="WebSocket port for the temporary server")
    parser.add_argument("--jump-chance", type=float, default=0.15, help="Probability of issuing a jump each step")
    parser.add_argument(
        "--quality",
        choices=["high", "low"],
        default="high",
        help="Render quality preset; 'low' disables expensive lighting for faster capture",
    )
    parser.add_argument(
        "--camera-preset",
        type=str,
        default=None,
        help="Camera preset to apply (e.g., showcase, topdown). Defaults to showcase for video, topdown for path-only runs.",
    )
    args = parser.parse_args()
    if not args.allow_gui:
        parser.error("This command opens the Godot GUI. Re-run with --allow-gui when you are ready for that focus change.")

    root_dir = ROOT_DIR
    frames_dir = resolve_frames_dir()
    trajectories_dir = resolve_trajectory_dir()
    trajectories_dir.mkdir(parents=True, exist_ok=True)

    stamp = timestamp()
    base_output = args.output
    if base_output is None:
        base_stem = root_dir / f"capture-{stamp}"
    else:
        base_output = base_output.expanduser().resolve()
        if base_output.is_dir():
            base_stem = base_output / f"capture-{stamp}"
        elif base_output.suffix:
            base_stem = base_output.with_suffix("")
        else:
            base_stem = base_output

    movie_path: Path | None = None
    path_plot_path: Path | None = None
    if args.artifact in ("movie", "both"):
        movie_path = base_stem.with_suffix(".mp4")
    if args.artifact in ("paths", "both"):
        path_plot_path = base_stem.with_name(base_stem.name + "_paths").with_suffix(".png")

    server_cfg = RandomServerConfig(port=args.port, jump_chance=args.jump_chance, seed=args.seed)
    server = RandomPolicyServer(server_cfg)

    camera_preset = args.camera_preset
    if camera_preset is None:
        camera_preset = "showcase" if movie_path else "topdown"
    log_trajectories = path_plot_path is not None
    record_frames = movie_path is not None

    try:
        async with server.run():
            await launch_godot(
                root_dir,
                args.fps,
                args.frames,
                args.quality,
                record_frames=record_frames,
                log_trajectories=log_trajectories,
                camera_preset=camera_preset,
            )
    finally:
        # Ensure existing clients are closed by briefly waiting.
        await asyncio.sleep(0.5)

    if movie_path:
        await asyncio.to_thread(encode_frames_with_progress, frames_dir, movie_path, args.fps)
        print(f"[done] saved animation to {movie_path}")
    else:
        print("[done] movie capture skipped (artifact mode)")

    if path_plot_path:
        from plot_episode_paths import render_episode_paths  # local import

        traj_path = latest_trajectory_path(trajectories_dir)
        if traj_path is None:
            raise RuntimeError("No trajectory file found to render paths. Ensure AI_LOG_TRAJECTORIES=1.")
        render_episode_paths(traj_path, path_plot_path, title="Agent Paths")
        print(f"[done] saved path plot to {path_plot_path}")



if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(1)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
