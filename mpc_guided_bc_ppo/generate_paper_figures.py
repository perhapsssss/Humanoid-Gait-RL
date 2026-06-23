from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_DIR = PROJECT_ROOT / "mpc_guided_bc_ppo" / "comparison_outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"

CSV_BUDGET_MULTI = OUTPUT_DIR / "budget_compare_multiseed_5seeds.csv"
CSV_MATCHED = OUTPUT_DIR / "warmstart_vs_residual_all_checkpoints_metrics.csv"
CSV_DISTURBANCE_MULTI = OUTPUT_DIR / "multi_seed_disturbance_5120_metrics.csv"
CSV_SLOPE = OUTPUT_DIR / "slope2_baselines.csv"
CSV_SLOPE_DIST = OUTPUT_DIR / "slope2_disturbance_baselines.csv"

METHOD_LABELS = {
    "pure_mpc": "pure MPC",
    "residual_ppo": "Residual PPO",
    "bc_ppo": "BC warm start + PPO",
}
METHOD_COLORS = {
    "pure_mpc": "#355C7D",
    "residual_ppo": "#F28C28",
    "bc_ppo": "#2A9D8F",
}


def read_csv_rows(csv_path: Path) -> List[Dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def to_float(value: str) -> float:
    return float(value)


def grouped_mean(rows: Sequence[Dict[str, str]], group_keys: Sequence[str], metric: str) -> Dict[tuple, float]:
    bucket: Dict[tuple, List[float]] = defaultdict(list)
    for row in rows:
        key = tuple(row[name] for name in group_keys)
        bucket[key].append(to_float(row[metric]))
    return {key: mean(values) for key, values in bucket.items()}


def apply_common_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["figure.dpi"] = 160
    plt.rcParams["savefig.dpi"] = 200
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["legend.fontsize"] = 10


def save_figure(fig: plt.Figure, filename: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    output_path = FIGURES_DIR / filename
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_budget_metric(metric: str, ylabel: str, title: str, filename: str) -> Path:
    rows = read_csv_rows(CSV_BUDGET_MULTI)
    grouped = grouped_mean(rows, group_keys=("timesteps", "method"), metric=metric)
    timesteps = [2560, 5120]
    methods = ["residual_ppo", "bc_ppo"]

    x = np.arange(len(timesteps))
    width = 0.34
    fig, ax = plt.subplots(figsize=(6.6, 4.2))

    for index, method in enumerate(methods):
        values = [grouped[(str(step), method)] for step in timesteps]
        ax.bar(
            x + (index - 0.5) * width,
            values,
            width=width,
            label=METHOD_LABELS[method],
            color=METHOD_COLORS[method],
        )

    ax.set_xticks(x, [str(step) for step in timesteps])
    ax.set_xlabel("Training timesteps")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=True)
    return save_figure(fig, filename)


def plot_matched_checkpoint_metric(metric: str, ylabel: str, title: str, filename: str) -> Path:
    rows = read_csv_rows(CSV_MATCHED)
    timesteps = [2560, 5120]
    checkpoint_types = ["best_deterministic", "last"]
    methods = ["residual_ppo", "bc_ppo"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), sharey=True)
    for ax, checkpoint_type in zip(axes, checkpoint_types):
        subset = [row for row in rows if row["checkpoint_type"] == checkpoint_type]
        x = np.arange(len(timesteps))
        width = 0.34
        for index, method in enumerate(methods):
            values = []
            for step in timesteps:
                match = next(
                    row for row in subset if int(row["timesteps"]) == step and row["method"] == method
                )
                values.append(to_float(match[metric]))
            ax.bar(
                x + (index - 0.5) * width,
                values,
                width=width,
                label=METHOD_LABELS[method],
                color=METHOD_COLORS[method],
            )
        ax.set_xticks(x, [str(step) for step in timesteps])
        ax.set_xlabel("Training timesteps")
        ax.set_title(checkpoint_type.replace("_", " "))
        ax.grid(axis="y", linestyle="--", alpha=0.5)

    axes[0].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=True)
    fig.suptitle(title, y=1.04)
    return save_figure(fig, filename)


def plot_disturbance_multiseed(filename: str) -> Path:
    rows = read_csv_rows(CSV_DISTURBANCE_MULTI)
    methods = ["residual_ppo", "bc_ppo"]
    seeds = sorted({int(row["seed"]) for row in rows})

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))

    for method in methods:
        method_rows = [row for row in rows if row["method"] == method]
        recovery_steps = [int(next(row for row in method_rows if int(row["seed"]) == seed)["recovery_steps"]) for seed in seeds]
        axes[0].plot(
            seeds,
            recovery_steps,
            marker="o",
            linewidth=2,
            label=METHOD_LABELS[method],
            color=METHOD_COLORS[method],
        )
    axes[0].set_xlabel("Seed")
    axes[0].set_ylabel("Recovery steps")
    axes[0].set_title("Multi-seed recovery steps")
    axes[0].set_xticks(seeds)

    summary_metrics = {
        "Recovery steps": [mean([int(row["recovery_steps"]) for row in rows if row["method"] == method]) for method in methods],
        "Forward distance": [mean([to_float(row["forward_distance"]) for row in rows if row["method"] == method]) for method in methods],
    }
    x = np.arange(len(summary_metrics))
    width = 0.34
    for index, method in enumerate(methods):
        values = [summary_metrics[metric][index] for metric in summary_metrics]
        axes[1].bar(
            x + (index - 0.5) * width,
            values,
            width=width,
            label=METHOD_LABELS[method],
            color=METHOD_COLORS[method],
        )
    axes[1].set_xticks(x, list(summary_metrics.keys()))
    axes[1].set_title("Mean disturbance metrics")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=True)
    return save_figure(fig, filename)


def plot_slope_baselines(csv_path: Path, title: str, filename: str, include_recovery: bool) -> Path:
    rows = read_csv_rows(csv_path)
    methods = [row["method"] for row in rows]

    if include_recovery:
        metric_names = ["survival_steps", "forward_distance", "recovery_steps"]
        ylabels = ["Survival steps", "Forward distance (m)", "Recovery steps"]
        subplot_count = 3
        figsize = (12.5, 4.2)
    else:
        metric_names = ["survival_steps", "forward_distance", "max_abs_pitch_deg", "max_abs_roll_deg"]
        ylabels = ["Survival steps", "Forward distance (m)", "Max abs pitch (deg)", "Max abs roll (deg)"]
        subplot_count = 4
        figsize = (14.0, 4.2)

    fig, axes = plt.subplots(1, subplot_count, figsize=figsize)
    if subplot_count == 1:
        axes = [axes]
    x = np.arange(len(methods))

    for ax, metric, ylabel in zip(axes, metric_names, ylabels):
        values = []
        for row in rows:
            if metric == "recovery_steps":
                values.append(int(row["recovery_steps"]))
            else:
                values.append(to_float(row[metric]))
        colors = [METHOD_COLORS[method] for method in methods]
        ax.bar(x, values, color=colors, width=0.62)
        ax.set_xticks(x, [METHOD_LABELS[method] for method in methods], rotation=15, ha="right")
        ax.set_title(ylabel)
        ax.grid(axis="y", linestyle="--", alpha=0.5)

    fig.suptitle(title, y=1.04)
    return save_figure(fig, filename)


def main() -> None:
    apply_common_style()
    generated_paths: List[Path] = []

    generated_paths.append(
        plot_budget_metric(
            metric="survival_steps",
            ylabel="Mean survival steps",
            title="Fig. 5-1 Early-budget survival comparison",
            filename="fig5_1_budget_survival.png",
        )
    )
    generated_paths.append(
        plot_budget_metric(
            metric="forward_distance",
            ylabel="Mean forward distance (m)",
            title="Fig. 5-2 Early-budget forward-distance comparison",
            filename="fig5_2_budget_forward_distance.png",
        )
    )
    generated_paths.append(
        plot_budget_metric(
            metric="max_abs_pitch_deg",
            ylabel="Mean max abs pitch (deg)",
            title="Fig. 5-3 Early-budget pitch comparison",
            filename="fig5_3_budget_pitch.png",
        )
    )
    generated_paths.append(
        plot_budget_metric(
            metric="max_abs_roll_deg",
            ylabel="Mean max abs roll (deg)",
            title="Fig. 5-4 Early-budget roll comparison",
            filename="fig5_4_budget_roll.png",
        )
    )
    generated_paths.append(
        plot_matched_checkpoint_metric(
            metric="survival_steps",
            ylabel="Survival steps",
            title="Fig. 5-5 Matched-budget survival comparison",
            filename="fig5_5_matched_budget_survival.png",
        )
    )
    generated_paths.append(
        plot_matched_checkpoint_metric(
            metric="forward_distance",
            ylabel="Forward distance (m)",
            title="Fig. 5-6 Matched-budget forward-distance comparison",
            filename="fig5_6_matched_budget_forward_distance.png",
        )
    )
    generated_paths.append(
        plot_disturbance_multiseed(
            filename="fig5_7_multiseed_disturbance_recovery.png",
        )
    )
    generated_paths.append(
        plot_slope_baselines(
            csv_path=CSV_SLOPE,
            title="Fig. 5-8 2 degree slope comparison",
            filename="fig5_8_slope2_baselines.png",
            include_recovery=False,
        )
    )
    generated_paths.append(
        plot_slope_baselines(
            csv_path=CSV_SLOPE_DIST,
            title="Fig. 5-9 2 degree slope disturbance comparison",
            filename="fig5_9_slope2_disturbance_baselines.png",
            include_recovery=True,
        )
    )

    print("Generated paper figures:")
    for path in generated_paths:
        print(path)


if __name__ == "__main__":
    main()
