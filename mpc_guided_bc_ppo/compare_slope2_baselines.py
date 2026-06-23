from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from terrain_disturbance_validation.evaluate_terrain_case import (
    evaluate_pure_mpc_terrain_case,
    evaluate_residual_terrain_case,
)
from terrain_disturbance_validation.terrain_types import create_slope_config


DEFAULT_SLOPE_DEG = 2.0
DEFAULT_MAX_STEPS = 200
DEFAULT_OUTPUT_DIR = "mpc_guided_bc_ppo/comparison_outputs"
DEFAULT_RESIDUAL_CHECKPOINT = "mpc_guided_drl/checkpoints/residual_ppo_run3_best_deterministic.pt"
DEFAULT_BC_PPO_CHECKPOINT = "mpc_guided_bc_ppo/checkpoints/bc_ppo_finetune_best_deterministic.pt"


@dataclass(frozen=True)
class SlopeComparisonRow:
    method: str
    survival_steps: float
    forward_distance: float
    final_height: float
    final_pitch_deg: float
    final_roll_deg: float
    max_abs_pitch_deg: float
    max_abs_roll_deg: float
    terminated_reason: str


def resolve_path(path_like: str | Path) -> Path:
    path = Path(path_like)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def build_slope_config(slope_deg: float, max_steps: int):
    terrain_config = create_slope_config(float(slope_deg))
    terrain_config.max_steps = int(max_steps)
    terrain_config.inject_push_disturbance = False
    return terrain_config


def extract_row(method: str, summary: Dict[str, Any]) -> SlopeComparisonRow:
    return SlopeComparisonRow(
        method=method,
        survival_steps=float(summary["survival_steps"]),
        forward_distance=float(summary["forward_distance"]),
        final_height=float(summary["final_height"]),
        final_pitch_deg=float(summary["final_pitch_deg"]),
        final_roll_deg=float(summary["final_roll_deg"]),
        max_abs_pitch_deg=float(summary["max_abs_pitch_deg"]),
        max_abs_roll_deg=float(summary["max_abs_roll_deg"]),
        terminated_reason=str(summary["terminated_reason"]),
    )


def build_console_table(rows: Sequence[SlopeComparisonRow]) -> str:
    headers = (
        "method",
        "survival_steps",
        "forward_distance",
        "final_height",
        "final_pitch_deg",
        "final_roll_deg",
        "max_abs_pitch_deg",
        "max_abs_roll_deg",
        "terminated_reason",
    )
    table_rows = [
        (
            row.method,
            f"{row.survival_steps:.4f}",
            f"{row.forward_distance:.4f}",
            f"{row.final_height:.4f}",
            f"{row.final_pitch_deg:.4f}",
            f"{row.final_roll_deg:.4f}",
            f"{row.max_abs_pitch_deg:.4f}",
            f"{row.max_abs_roll_deg:.4f}",
            row.terminated_reason,
        )
        for row in rows
    ]
    widths = [len(header) for header in headers]
    for values in table_rows:
        for index, value in enumerate(values):
            widths[index] = max(widths[index], len(value))

    def format_line(values: Sequence[str]) -> str:
        return " | ".join(value.ljust(widths[index]) for index, value in enumerate(values))

    divider = "-+-".join("-" * width for width in widths)
    output_lines = [format_line(headers), divider]
    output_lines.extend(format_line(values) for values in table_rows)
    return "\n".join(output_lines)


def write_csv(rows: Sequence[SlopeComparisonRow], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "method",
                "survival_steps",
                "forward_distance",
                "final_height",
                "final_pitch_deg",
                "final_roll_deg",
                "max_abs_pitch_deg",
                "max_abs_roll_deg",
                "terminated_reason",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row.method,
                    f"{row.survival_steps:.6f}",
                    f"{row.forward_distance:.6f}",
                    f"{row.final_height:.6f}",
                    f"{row.final_pitch_deg:.6f}",
                    f"{row.final_roll_deg:.6f}",
                    f"{row.max_abs_pitch_deg:.6f}",
                    f"{row.max_abs_roll_deg:.6f}",
                    row.terminated_reason,
                ]
            )


def build_markdown_summary(
    rows: Sequence[SlopeComparisonRow],
    csv_path: Path,
    slope_deg: float,
    max_steps: int,
) -> str:
    pure_row = next(row for row in rows if row.method == "pure_mpc")
    residual_row = next(row for row in rows if row.method == "residual_ppo")
    bc_row = next(row for row in rows if row.method == "bc_ppo")

    slope_ran = all(row.survival_steps > 0 for row in rows)
    bc_better_than_pure = (
        bc_row.survival_steps >= pure_row.survival_steps
        and bc_row.forward_distance >= pure_row.forward_distance
    )
    bc_better_than_residual = (
        bc_row.survival_steps >= residual_row.survival_steps
        and bc_row.forward_distance >= residual_row.forward_distance
    )

    lines: List[str] = []
    lines.append("# 2 Degree Slope Comparison")
    lines.append("")
    lines.append(f"- Project root: `{PROJECT_ROOT}`")
    lines.append(f"- CSV: `{csv_path.relative_to(PROJECT_ROOT)}`")
    lines.append(f"- Terrain: `slope`")
    lines.append(f"- Slope degree: `{slope_deg}`")
    lines.append(f"- Max steps: `{max_steps}`")
    lines.append("")
    lines.append("| method | survival_steps | forward_distance | final_height | final_pitch_deg | final_roll_deg | max_abs_pitch_deg | max_abs_roll_deg | terminated_reason |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for row in rows:
        lines.append(
            f"| {row.method} | {row.survival_steps:.4f} | {row.forward_distance:.4f} | "
            f"{row.final_height:.4f} | {row.final_pitch_deg:.4f} | {row.final_roll_deg:.4f} | "
            f"{row.max_abs_pitch_deg:.4f} | {row.max_abs_roll_deg:.4f} | {row.terminated_reason} |"
        )
    lines.append("")
    lines.append("## Conclusion")
    lines.append("")
    lines.append(f"- 2° slope has {'run through successfully' if slope_ran else 'not run through successfully'}.")
    lines.append(
        f"- `bc_ppo` {'is' if bc_better_than_pure else 'is not'} better than `pure_mpc` under the current survival-plus-progress comparison."
    )
    lines.append(
        f"- `bc_ppo` {'is' if bc_better_than_residual else 'is not'} better than `residual_ppo` under the current survival-plus-progress comparison."
    )
    return "\n".join(lines) + "\n"


def write_markdown(
    rows: Sequence[SlopeComparisonRow],
    markdown_path: Path,
    csv_path: Path,
    slope_deg: float,
    max_steps: int,
) -> None:
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(
        build_markdown_summary(
            rows=rows,
            csv_path=csv_path,
            slope_deg=slope_deg,
            max_steps=max_steps,
        ),
        encoding="utf-8",
    )


def output_paths(output_dir: str | Path) -> tuple[Path, Path]:
    output_dir_path = resolve_path(output_dir)
    return (
        output_dir_path / "slope2_baselines.csv",
        output_dir_path / "slope2_baselines.md",
    )


def run_slope2_comparison(
    residual_checkpoint: str | Path,
    bc_ppo_checkpoint: str | Path,
    output_dir: str | Path,
    slope_deg: float = DEFAULT_SLOPE_DEG,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> list[SlopeComparisonRow]:
    residual_checkpoint_path = resolve_path(residual_checkpoint)
    bc_ppo_checkpoint_path = resolve_path(bc_ppo_checkpoint)
    for checkpoint in (residual_checkpoint_path, bc_ppo_checkpoint_path):
        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    terrain_config = build_slope_config(slope_deg=slope_deg, max_steps=max_steps)

    print(f"[1/3] evaluate pure_mpc on {slope_deg} degree slope")
    pure_summary = evaluate_pure_mpc_terrain_case(
        terrain_config=terrain_config,
        max_steps=max_steps,
    )

    print(f"[2/3] evaluate residual_ppo on {slope_deg} degree slope")
    residual_summary = evaluate_residual_terrain_case(
        terrain_config=terrain_config,
        max_steps=max_steps,
        checkpoint=str(residual_checkpoint_path),
        deterministic=True,
    )

    print(f"[3/3] evaluate bc_ppo on {slope_deg} degree slope")
    bc_summary = evaluate_residual_terrain_case(
        terrain_config=terrain_config,
        max_steps=max_steps,
        checkpoint=str(bc_ppo_checkpoint_path),
        deterministic=True,
    )

    rows = [
        extract_row("pure_mpc", pure_summary),
        extract_row("residual_ppo", residual_summary),
        extract_row("bc_ppo", bc_summary),
    ]
    csv_path, markdown_path = output_paths(output_dir)
    write_csv(rows=rows, csv_path=csv_path)
    write_markdown(
        rows=rows,
        markdown_path=markdown_path,
        csv_path=csv_path,
        slope_deg=slope_deg,
        max_steps=max_steps,
    )

    print("\n=== 2 Degree Slope Summary ===")
    print(build_console_table(rows))
    print(f"\nCSV saved to: {csv_path}")
    print(f"Markdown saved to: {markdown_path}")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare pure_mpc, residual_ppo, and bc_ppo on 2 degree slope.")
    parser.add_argument("--residual-checkpoint", type=str, default=DEFAULT_RESIDUAL_CHECKPOINT)
    parser.add_argument("--bc-ppo-checkpoint", type=str, default=DEFAULT_BC_PPO_CHECKPOINT)
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--slope-deg", type=float, default=DEFAULT_SLOPE_DEG)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_slope2_comparison(
        residual_checkpoint=args.residual_checkpoint,
        bc_ppo_checkpoint=args.bc_ppo_checkpoint,
        output_dir=args.output_dir,
        slope_deg=args.slope_deg,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()
