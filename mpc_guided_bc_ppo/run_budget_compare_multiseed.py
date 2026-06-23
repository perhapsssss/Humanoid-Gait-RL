from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mpc_guided_bc_ppo.compare_warmstart_vs_residual import (
    DEFAULT_BC_CHECKPOINT,
    DEFAULT_OUTPUT_DIR,
    MULTI_SEED_TIMESTEPS,
    MultiSeedRow,
    build_multi_seed_console_table,
    resolve_path,
    run_one_multi_seed_trial,
    sorted_multi_seed_rows,
    summarize_multi_seed_rows,
)


DEFAULT_NUM_SEEDS = 5


def output_paths(output_dir: str | Path) -> tuple[Path, Path]:
    output_dir_path = resolve_path(output_dir)
    return (
        output_dir_path / "budget_compare_multiseed_5seeds.csv",
        output_dir_path / "budget_compare_multiseed_5seeds.md",
    )


def write_csv(rows: Sequence[MultiSeedRow], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "timesteps",
                "method",
                "seed",
                "survival_steps",
                "forward_distance",
                "max_abs_pitch_deg",
                "max_abs_roll_deg",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row.timesteps,
                    row.method,
                    row.seed,
                    f"{row.survival_steps:.6f}",
                    f"{row.forward_distance:.6f}",
                    f"{row.max_abs_pitch_deg:.6f}",
                    f"{row.max_abs_roll_deg:.6f}",
                ]
            )


def build_conclusion(summary_rows: Sequence[Dict[str, float | str]]) -> str:
    by_key = {(int(row["timesteps"]), str(row["method"])): row for row in summary_rows}
    bc_better_or_equal = True
    bc_stronger = False
    for timesteps in MULTI_SEED_TIMESTEPS:
        bc_row = by_key[(timesteps, "bc_ppo")]
        residual_row = by_key[(timesteps, "residual_ppo")]
        bc_mean_survival = float(bc_row["mean_survival_steps"])
        residual_mean_survival = float(residual_row["mean_survival_steps"])
        bc_std_survival = float(bc_row["std_survival_steps"])
        residual_std_survival = float(residual_row["std_survival_steps"])
        if bc_mean_survival < residual_mean_survival:
            bc_better_or_equal = False
        if bc_mean_survival > residual_mean_survival or bc_std_survival < residual_std_survival:
            bc_stronger = True

    if bc_better_or_equal and bc_stronger:
        return "BC warm start does help the policy reach a stable gait faster under small training budgets."
    if bc_better_or_equal:
        return "BC warm start is at least competitive for reaching a stable gait under small training budgets, but the advantage is not uniformly strong."
    return "BC warm start does not consistently reach a stable gait faster than residual PPO under the current small-budget setting."


def build_markdown(
    rows: Sequence[MultiSeedRow],
    summary_rows: Sequence[Dict[str, float | str]],
    csv_path: Path,
    num_seeds: int,
) -> str:
    lines: List[str] = []
    lines.append("# Formal Multi-Seed Early-Budget Comparison")
    lines.append("")
    lines.append(f"- Project root: `{PROJECT_ROOT}`")
    lines.append(f"- CSV: `{csv_path.relative_to(PROJECT_ROOT)}`")
    lines.append(f"- Timesteps: `{list(MULTI_SEED_TIMESTEPS)}`")
    lines.append(f"- Number of seeds: `{num_seeds}`")
    lines.append("")
    lines.append("## Per-Seed Results")
    lines.append("")
    lines.append("| timesteps | method | seed | survival_steps | forward_distance | max_abs_pitch_deg | max_abs_roll_deg |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        lines.append(
            f"| {row.timesteps} | {row.method} | {row.seed} | {row.survival_steps:.4f} | "
            f"{row.forward_distance:.4f} | {row.max_abs_pitch_deg:.4f} | {row.max_abs_roll_deg:.4f} |"
        )
    lines.append("")
    lines.append("## Aggregated Statistics")
    lines.append("")
    lines.append("| timesteps | method | mean_survival_steps | std_survival_steps | mean_forward_distance | std_forward_distance | mean_max_abs_pitch_deg | std_max_abs_pitch_deg | mean_max_abs_roll_deg | std_max_abs_roll_deg |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in summary_rows:
        lines.append(
            f"| {int(row['timesteps'])} | {row['method']} | "
            f"{float(row['mean_survival_steps']):.4f} | {float(row['std_survival_steps']):.4f} | "
            f"{float(row['mean_forward_distance']):.4f} | {float(row['std_forward_distance']):.4f} | "
            f"{float(row['mean_max_abs_pitch_deg']):.4f} | {float(row['std_max_abs_pitch_deg']):.4f} | "
            f"{float(row['mean_max_abs_roll_deg']):.4f} | {float(row['std_max_abs_roll_deg']):.4f} |"
        )
    lines.append("")
    lines.append("## Conclusion")
    lines.append("")
    lines.append(f"- {build_conclusion(summary_rows)}")
    return "\n".join(lines) + "\n"


def write_markdown(
    rows: Sequence[MultiSeedRow],
    summary_rows: Sequence[Dict[str, float | str]],
    markdown_path: Path,
    csv_path: Path,
    num_seeds: int,
) -> None:
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(
        build_markdown(
            rows=rows,
            summary_rows=summary_rows,
            csv_path=csv_path,
            num_seeds=num_seeds,
        ),
        encoding="utf-8",
    )


def run_formal_multiseed_budget_compare(
    bc_checkpoint: str | Path,
    output_dir: str | Path,
    num_seeds: int = DEFAULT_NUM_SEEDS,
) -> list[MultiSeedRow]:
    bc_checkpoint_path = resolve_path(bc_checkpoint)
    if not bc_checkpoint_path.exists():
        raise FileNotFoundError(f"BC checkpoint not found: {bc_checkpoint_path}")

    rows: List[MultiSeedRow] = []
    for timesteps in MULTI_SEED_TIMESTEPS:
        for seed in range(num_seeds):
            rows.extend(run_one_multi_seed_trial(timesteps=timesteps, seed=seed, bc_checkpoint=bc_checkpoint_path))

    rows = sorted_multi_seed_rows(rows)
    summary_rows = summarize_multi_seed_rows(rows)
    csv_path, markdown_path = output_paths(output_dir)

    write_csv(rows=rows, csv_path=csv_path)
    write_markdown(
        rows=rows,
        summary_rows=summary_rows,
        markdown_path=markdown_path,
        csv_path=csv_path,
        num_seeds=num_seeds,
    )

    print("\n=== Formal Multi-Seed Budget Summary ===")
    print(build_multi_seed_console_table(summary_rows))
    print(f"\nCSV saved to: {csv_path}")
    print(f"Markdown saved to: {markdown_path}")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Formal 5-seed early-budget comparison for paper-ready reporting.")
    parser.add_argument("--bc-checkpoint", type=str, default=DEFAULT_BC_CHECKPOINT)
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-seeds", type=int, default=DEFAULT_NUM_SEEDS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_formal_multiseed_budget_compare(
        bc_checkpoint=args.bc_checkpoint,
        output_dir=args.output_dir,
        num_seeds=args.num_seeds,
    )


if __name__ == "__main__":
    main()
