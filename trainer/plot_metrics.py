#!/usr/bin/env python3
import csv
import os
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOG_DIR = os.path.join(os.path.dirname(__file__), "logs")
CSV_PATH = os.path.join(LOG_DIR, "metrics.csv")
OUT_DIR = os.path.join(os.path.dirname(__file__), "charts")
os.makedirs(OUT_DIR, exist_ok=True)

MOVING_AVERAGE_WINDOW = max(1, int(os.environ.get("PLOT_MOVING_AVG_WINDOW", "20")))
ROLE_COLORS = {
    "seeker": ("#1f77b4", "#17becf"),
    "hider": ("#d62728", "#ff9896"),
}
DEFAULT_COLORS = ("#7f7f7f", "#c7c7c7")

Series = Tuple[Sequence[int], Sequence[float], str, str]

METRIC_LABELS = {
    "reward_mean": "Reward Mean",
    "reward_sum": "Reward Sum",
    "steps": "Episode Length",
    "updates": "Policy Updates",
    "adv_mean": "Advantage Mean",
    "adv_std": "Advantage Std",
    "policy_loss": "Policy Loss",
    "value_loss": "Value Loss",
}

PLOT_CONFIG = [
    ("reward_mean", "Reward Mean per Episode", "Reward Mean", "reward_mean.png"),
    ("reward_sum", "Reward Sum per Episode", "Reward Sum", "reward_sum.png"),
    ("steps", "Episode Length", "Steps", "steps.png"),
    ("updates", "Policy Updates", "Updates", "updates.png"),
    ("adv_mean", "Advantage Mean", "Advantage Mean", "advantage_mean.png"),
    ("adv_std", "Advantage Std Dev", "Advantage Std", "advantage_std.png"),
    ("policy_loss", "Policy Loss", "Loss", "policy_loss.png"),
    ("value_loss", "Value Loss", "Loss", "value_loss.png"),
]

def parse_float(row: Dict[str, str], key: str, default: float = 0.0) -> float:
    val = row.get(key)
    if val in (None, ""):
        return default
    try:
        return float(val)
    except ValueError:
        return default

def moving_average(x_vals: Sequence[int], series: Sequence[float], window: int) -> Tuple[List[int], List[float]]:
    if window <= 1 or len(series) < window:
        return [], []
    rolling: List[float] = []
    x_out: List[int] = []
    acc = sum(series[:window])
    rolling.append(acc / window)
    x_out.append(x_vals[window - 1])
    for idx in range(window, len(series)):
        acc += series[idx] - series[idx - window]
        rolling.append(acc / window)
        x_out.append(x_vals[idx])
    return x_out, rolling

def series_with_style(
    x_vals: Sequence[int],
    series: Sequence[float],
    label: str,
    base_color: str,
    ma_color: str,
) -> List[Series]:
    if not x_vals or not series:
        return []
    lines: List[Series] = [(x_vals, series, label, base_color)]
    ma_x, ma_y = moving_average(x_vals, series, MOVING_AVERAGE_WINDOW)
    if ma_x:
        lines.append((ma_x, ma_y, f"{label} (MA{MOVING_AVERAGE_WINDOW})", ma_color))
    return lines

def plot_series(lines: Iterable[Series], title: str, ylabel: str, filename: str) -> None:
    plotted = False
    plt.figure(figsize=(8, 4))
    for x_vals, series, label, color in lines:
        if not x_vals or not series:
            continue
        plt.plot(x_vals, series, label=label, color=color, linewidth=1.8)
        plotted = True
    if not plotted:
        plt.close()
        return
    plt.title(title)
    plt.xlabel("Episode")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend(frameon=False)
    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, filename)
    plt.savefig(out_path)
    plt.close()
    print("Saved:", out_path)

def read_metrics(csv_path: str) -> Dict[str, Dict[str, List[float]]]:
    if not os.path.exists(csv_path):
        print(f"No metrics found at {csv_path}")
        raise SystemExit(0)
    metrics: Dict[str, Dict[str, List[float]]] = {}
    with open(csv_path, "r") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return metrics
        for row in reader:
            try:
                episode = int(float(row.get("episode", "0") or 0))
            except ValueError:
                continue
            role = (row.get("role") or "unknown").strip().lower()
            if not role:
                role = "unknown"
            role_metrics = metrics.setdefault(
                role,
                {
                    "episode": [],
                    "reward_mean": [],
                    "reward_sum": [],
                    "steps": [],
                    "updates": [],
                    "adv_mean": [],
                    "adv_std": [],
                    "policy_loss": [],
                    "value_loss": [],
                },
            )
            role_metrics["episode"].append(episode)
            role_metrics["reward_mean"].append(parse_float(row, "reward_mean"))
            role_metrics["reward_sum"].append(parse_float(row, "reward_sum"))
            role_metrics["steps"].append(parse_float(row, "steps"))
            role_metrics["updates"].append(parse_float(row, "updates"))
            role_metrics["adv_mean"].append(parse_float(row, "advantage_mean"))
            role_metrics["adv_std"].append(parse_float(row, "advantage_std"))
            role_metrics["policy_loss"].append(parse_float(row, "policy_loss"))
            role_metrics["value_loss"].append(parse_float(row, "value_loss"))
    return metrics

def plot_metric(metrics_by_role: Dict[str, Dict[str, List[float]]], metric_key: str, title: str, ylabel: str, filename: str) -> None:
    lines: List[Series] = []
    display_name = METRIC_LABELS.get(metric_key, metric_key)
    for role, data in metrics_by_role.items():
        x_vals = data.get("episode", [])
        series = data.get(metric_key, [])
        if not x_vals or not series:
            continue
        base_color, ma_color = ROLE_COLORS.get(role, DEFAULT_COLORS)
        label = f"{role.capitalize()} {display_name}" if role != "unknown" else display_name
        lines.extend(series_with_style(x_vals, series, label, base_color, ma_color))
    plot_series(lines, title, ylabel, filename)

def main() -> None:
    metrics_by_role = read_metrics(CSV_PATH)
    if not metrics_by_role:
        print("No metrics to plot.")
        return
    for metric_key, title, ylabel, filename in PLOT_CONFIG:
        plot_metric(metrics_by_role, metric_key, title, ylabel, filename)

if __name__ == "__main__":
    main()
