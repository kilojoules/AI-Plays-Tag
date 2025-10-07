#!/usr/bin/env python3
"""Shared helpers for capture/recording scripts."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable, Optional, Tuple

BAR_WIDTH_DEFAULT = 36


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_godot_user_subdir(subdir: str) -> Path:
    system = platform.system().lower()
    if system == "darwin":
        base = Path.home() / "Library/Application Support/Godot/app_userdata/AI Tag Game"
    elif system == "linux":
        base = Path.home() / ".local/share/godot/app_userdata/AI Tag Game"
    elif system == "windows":
        appdata = os.environ.get("APPDATA")
        if not appdata:
            raise RuntimeError("APPDATA not set; cannot locate Godot userdata directory on Windows")
        base = Path(appdata) / "Godot" / "app_userdata" / "AI Tag Game"
    else:
        raise RuntimeError(f"Unsupported platform: {system}")
    return base / subdir


def resolve_frames_dir() -> Path:
    return resolve_godot_user_subdir("frames")


def resolve_trajectory_dir() -> Path:
    return resolve_godot_user_subdir("trajectories")


def ensure_godot_bin() -> Path:
    godot_bin = os.environ.get("GODOT_BIN")
    if not godot_bin:
        raise RuntimeError(
            "Set GODOT_BIN to your Godot 4 binary (e.g., /Applications/Godot.app/Contents/MacOS/Godot)."
        )
    path = Path(godot_bin)
    if not path.exists():
        raise RuntimeError(f"GODOT_BIN points to missing file: {path}")
    return path


def clean_frames_dir(frames_dir: Path) -> None:
    frames_dir.mkdir(parents=True, exist_ok=True)
    for png in frames_dir.glob("frame_*.png"):
        png.unlink()


def count_frames(frames_dir: Path) -> int:
    if not frames_dir.exists():
        return 0
    return sum(1 for _ in frames_dir.glob("frame_*.png"))


def latest_trajectory_path(traj_dir: Optional[Path] = None) -> Optional[Path]:
    directory = traj_dir or resolve_trajectory_dir()
    if not directory.exists():
        return None
    files = sorted(directory.glob("ep_*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    for candidate in files:
        try:
            if candidate.stat().st_size > 0:
                return candidate
        except FileNotFoundError:
            continue
    return files[0] if files else None


def format_bar(progress: float, width: int = BAR_WIDTH_DEFAULT) -> str:
    progress = max(0.0, min(1.0, progress))
    filled = int(progress * width)
    bar = "#" * filled + "-" * (width - filled)
    return f"[{bar}] {progress * 100:5.1f}%"


def timestamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def resolve_ffmpeg_command() -> Tuple[list[str], bool]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return [ffmpeg], False
    pixi = shutil.which("pixi")
    if pixi:
        return ["pixi", "run", "-e", "train", "ffmpeg"], True
    raise RuntimeError("ffmpeg not found and pixi unavailable; cannot encode video")


def _run_ffmpeg_with_progress(
    cmd: list[str],
    total_frames: Optional[int] = None,
    label: str = "ffmpeg",
    cwd: Optional[Path] = None,
) -> None:
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    frames_done = 0
    try:
        if not proc.stdout:
            raise RuntimeError("ffmpeg did not provide stdout for progress updates")
        while True:
            line = proc.stdout.readline()
            if not line:
                break
            text = line.strip()
            if not text:
                continue
            if text.startswith("frame="):
                try:
                    frames_done = int(text.split("=", 1)[1])
                except ValueError:
                    continue
                progress = min(frames_done / total_frames, 1.0) if total_frames else 0.0
                if total_frames:
                    print(f"\r[{label}] {format_bar(progress)} ({frames_done}/{total_frames})", end="", flush=True)
                else:
                    print(f"\r[{label}] frame={frames_done}", end="", flush=True)
            elif text.startswith("progress=") and text.endswith("end"):
                break
            else:
                print(f"\n[{label}] {text}")
    finally:
        stdout_data, stderr_data = proc.communicate()
        if total_frames:
            print("\r", end="")
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {stderr_data.strip()}")
        if total_frames:
            print(f"[{label}] done ({frames_done} frames)")


def encode_frames_with_progress(frames_dir: Path, output_path: Path, fps: int) -> None:
    total_frames = count_frames(frames_dir)
    if total_frames == 0:
        raise RuntimeError("No frames captured; nothing to encode")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd, _ = resolve_ffmpeg_command()
    cmd = cmd + [
        "-y",
        "-r",
        str(fps),
        "-i",
        "frame_%05d.png",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-progress",
        "pipe:1",
        "-nostats",
        str(output_path),
    ]
    _run_ffmpeg_with_progress(cmd, total_frames=total_frames, label="encode", cwd=frames_dir)


def overlay_paths_on_video(
    video_path: Path,
    path_image: Path,
    output_path: Path,
    scale: float = 0.35,
    margin: int = 48,
    alpha: float = 0.85,
) -> None:
    if not video_path.exists():
        raise RuntimeError(f"Video not found for overlay: {video_path}")
    if not path_image.exists():
        raise RuntimeError(f"Path plot not found for overlay: {path_image}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd, _ = resolve_ffmpeg_command()
    filter_complex = (
        f"[1:v]format=rgba,colorchannelmixer=aa={alpha},scale=iw*{scale}:-1[paths];"
        f"[0:v][paths]overlay=W-w-{margin}:H-h-{margin}"
    )
    cmd = cmd + [
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(path_image),
        "-filter_complex",
        filter_complex,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-progress",
        "pipe:1",
        "-nostats",
        str(output_path),
    ]
    _run_ffmpeg_with_progress(cmd, total_frames=None, label="overlay")


def copy_artifacts(paths: Iterable[Path], destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for path in paths:
        if path and path.exists():
            shutil.copy2(path, destination / path.name)
