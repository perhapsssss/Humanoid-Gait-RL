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
DEFAULT_MAX_STEPS = 240
DEFAULT_PUSH_FORCE_X = 35.0
DEFAULT_PUSH_FORCE_Y = 0.0
DEFAULT_PUSH_START_STEP = 120
DEFAULT_PUSH_DURATION_STEPS = 1
DEFAULT_OUTPUT_DIR = "mpc_guided_bc_ppo/comparison_outputs"
DEFAULT_RESIDUAL_CHECKPOINT = "mpc_guided_drl/checkpoints/residual_ppo_run3_best_deterministic.pt"
DEFAULT_BC_PPO_CHECKPOINT = "mpc_guided_bc_ppo/checkpoints/bc_ppo_finetune_best_deterministic.pt"


@dataclass(frozen=True)
class SlopeDisturbanceComparisonRow:
    method: str
    survival_steps: float
    forward_distance: float
    final_height: float
    final_pitch_deg: float
    final_roll_deg: float
    max_abs_pitch_deg: float
    max_abs_roll_deg: float
    terminated_reason: str
    disturbance_applied_step: int
    recovery_success: bool
    recovery_steps: int


def resolve_path(path_like: str | Path) -> Path:
    path = Path(path_like)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def build_slope_disturbance_config(
    slope_deg: float,
    max_steps: int,
    push_force_x: float,
    push_force_y: float,
    push_start_step: int,
    push_duration_steps: int,
):
    terrain_config = create_slope_config(float(slope_deg))
    terrain_config.max_steps = int(max_steps)
    terrain_config.inject_push_disturbance = True
    terrain_config.push_force_x = float(push_force_x)
    terrain_config.push_force_y = float(push_force_y)
    terrain_config.push_start_step = int(push_start_step)
    terrain_config.push_duration_steps = int(push_duration_steps)
    return terrain_config


def extract_row(method: str, summary: Dict[str, Any]) -> SlopeDisturbanceComparisonRow:
    raw_recovery_success = bool(summary.get("recovery_success", False))
    terminated_reason = str(summary["terminated_reason"])
    strict_recovery_success = raw_recovery_success and terminated_reason == "max_steps_reached"
    strict_recovery_steps = int(summary.get("recovery_steps", -1)) if strict_recovery_success else -1

    return SlopeDisturbanceComparisonRow(
        method=method,
        survival_steps=float(summary["survival_steps"]),
        forward_distance=float(summary["forward_distance"]),
        final_height=float(summary["final_height"]),
        final_pitch_deg=float(summary["final_pitch_deg"]),
        final_roll_deg=float(summary["final_roll_deg"]),
        max_abs_pitch_deg=float(summary["max_abs_pitch_deg"]),
        max_abs_roll_deg=float(summary["max_abs_roll_deg"]),
        terminated_reason=terminated_reason,
        disturbance_applied_step=int(summary.get("disturbance_applied_step", -1)),
        recovery_success=strict_recovery_success,
        recovery_steps=strict_recovery_steps,
    )


def build_console_table(rows: Sequence[SlopeDisturbanceComparisonRow]) -> str:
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
        "recovery_success",
        "recovery_steps",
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
            str(row.recovery_success),
            str(row.recovery_steps),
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


def write_csv(rows: Sequence[SlopeDisturbanceComparisonRow], csv_path: Path) -> None:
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
                "disturbance_applied_step",
                "recovery_success",
                "recovery_steps",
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
                    row.disturbance_applied_step,
                    str(row.recovery_success),
                    row.recovery_steps,
                ]
            )


def build_markdown_summary(
    rows: Sequence[SlopeDisturbanceComparisonRow],
    csv_path: Path,
    slope_deg: float,
    max_steps: int,
    push_force_x: float,
    push_force_y: float,
    push_start_step: int,
    push_duration_steps: int,
) -> str:
    pure_row = next(row for row in rows if row.method == "pure_mpc")
    residual_row = next(row for row in rows if row.method == "residual_ppo")
    bc_row = next(row for row in rows if row.method == "bc_ppo")

    slope_ran = all(row.survival_steps > 0 for row in rows)
    all_recovered = all(row.recovery_success for row in rows)
    bc_better_than_pure = (
        bc_row.recovery_success >= pure_row.recovery_success
        and bc_row.survival_steps >= pure_row.survival_steps
        and bc_row.forward_distance >= pure_row.forward_distance
    )
    bc_better_than_residual = (
        bc_row.recovery_success >= residual_row.recovery_success
        and bc_row.survival_steps >= residual_row.survival_steps
        and bc_row.forward_distance >= residual_row.forward_distance
    )

    def recovery_winner(a: SlopeDisturbanceComparisonRow, b: SlopeDisturbanceComparisonRow) -> str:
        if a.recovery_success and not b.recovery_success:
            return a.method
        if b.recovery_success and not a.recovery_success:
            return b.method
        if a.recovery_steps >= 0 and b.recovery_steps >= 0:
            return a.method if a.recovery_steps <= b.recovery_steps else b.method
        return a.method

    lines: List[str] = []
    lines.append("# 2 Degree Slope Disturbance Comparison")
    lines.append("")
    lines.append(f"- Project root: `{PROJECT_ROOT}`")
    lines.append(f"- CSV: `{csv_path.relative_to(PROJECT_ROOT)}`")
    lines.append("- Terrain: `slope`")
    lines.append(f"- Slope degree: `{slope_deg}`")
    lines.append(f"- Max steps: `{max_steps}`")
    lines.append(
        f"- Disturbance: `push_force_x={push_force_x}`, `push_force_y={push_force_y}`, "
        f"`push_start_step={push_start_step}`, `push_duration_steps={push_duration_steps}`"
    )
    lines.append("")
    lines.append("| method | survival_steps | forward_distance | final_height | final_pitch_deg | final_roll_deg | max_abs_pitch_deg | max_abs_roll_deg | terminated_reason | recovery_success | recovery_steps |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |")
    for row in rows:
        lines.append(
            f"| {row.method} | {row.survival_steps:.4f} | {row.forward_distance:.4f} | "
            f"{row.final_height:.4f} | {row.final_pitch_deg:.4f} | {row.final_roll_deg:.4f} | "
            f"{row.max_abs_pitch_deg:.4f} | {row.max_abs_roll_deg:.4f} | {row.terminated_reason} | "
            f"{row.recovery_success} | {row.recovery_steps} |"
        )
    lines.append("")
    lines.append("## Conclusion")
    lines.append("")
    lines.append(f"- 2° slope with push disturbance has {'run through successfully' if slope_ran else 'not run through successfully'}.")
    lines.append("- Recovery here uses a stricter paper-facing rule: the policy must both enter the stable recovery window and still finish without falling.")
    lines.append(f"- All methods {'achieved' if all_recovered else 'did not all achieve'} strict recovery success.")
    lines.append(
        f"- Faster recovery between `pure_mpc` and `bc_ppo`: `{recovery_winner(pure_row, bc_row)}`."
    )
    lines.append(
        f"- Faster recovery between `residual_ppo` and `bc_ppo`: `{recovery_winner(residual_row, bc_row)}`."
    )
    lines.append(
        f"- `bc_ppo` {'is' if bc_better_than_pure else 'is not'} better than `pure_mpc` under the current recovery-plus-progress comparison."
    )
    lines.append(
        f"- `bc_ppo` {'is' if bc_better_than_residual else 'is not'} better than `residual_ppo` under the current recovery-plus-progress comparison."
    )
    return "\n".join(lines) + "\n"


def write_markdown(
    rows: Sequence[SlopeDisturbanceComparisonRow],
    markdown_path: Path,
    csv_path: Path,
    slope_deg: float,
    max_steps: int,
    push_force_x: float,
    push_force_y: float,
    push_start_step: int,
    push_duration_steps: int,
) -> None:
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(
        build_markdown_summary(
            rows=rows,
            csv_path=csv_path,
            slope_deg=slope_deg,
            max_steps=max_steps,
            push_force_x=push_force_x,
            push_force_y=push_force_y,
            push_start_step=push_start_step,
            push_duration_steps=push_duration_steps,
        ),
        encoding="utf-8",
    )


def output_paths(output_dir: str | Path) -> tuple[Path, Path]:
    output_dir_path = resolve_path(output_dir)
    return (
        output_dir_path / "slope2_disturbance_baselines.csv",
        output_dir_path / "slope2_disturbance_baselines.md",
    )


def run_slope2_disturbance_comparison(
    residual_checkpoint: str | Path,
    bc_ppo_checkpoint: str | Path,
    output_dir: str | Path,
    slope_deg: float = DEFAULT_SLOPE_DEG,
    max_steps: int = DEFAULT_MAX_STEPS,
    push_force_x: float = DEFAULT_PUSH_FORCE_X,
    push_force_y: float = DEFAULT_PUSH_FORCE_Y,
    push_start_step: int = DEFAULT_PUSH_START_STEP,
    push_duration_steps: int = DEFAULT_PUSH_DURATION_STEPS,
) -> list[SlopeDisturbanceComparisonRow]:
    residual_checkpoint_path = resolve_path(residual_checkpoint)
    bc_ppo_checkpoint_path = resolve_path(bc_ppo_checkpoint)
    for checkpoint in (residual_checkpoint_path, bc_ppo_checkpoint_path):
        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    terrain_config = build_slope_disturbance_config(
        slope_deg=slope_deg,
        max_steps=max_steps,
        push_force_x=push_force_x,
        push_force_y=push_force_y,
        push_start_step=push_start_step,
        push_duration_steps=push_duration_steps,
    )

    print(f"[1/3] evaluate pure_mpc on {slope_deg} degree slope with disturbance")
    pure_summary = evaluate_pure_mpc_terrain_case(
        terrain_config=terrain_config,
        max_steps=max_steps,
    )

    print(f"[2/3] evaluate residual_ppo on {slope_deg} degree slope with disturbance")
    residual_summary = evaluate_residual_terrain_case(
        terrain_config=terrain_config,
        max_steps=max_steps,
        checkpoint=str(residual_checkpoint_path),
        deterministic=True,
    )

    print(f"[3/3] evaluate bc_ppo on {slope_deg} degree slope with disturbance")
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
        push_force_x=push_force_x,
        push_force_y=push_force_y,
        push_start_step=push_start_step,
        push_duration_steps=push_duration_steps,
    )

    print("\n=== 2 Degree Slope Disturbance Summary ===")
    print(build_console_table(rows))
    print(f"\nCSV saved to: {csv_path}")
    print(f"Markdown saved to: {markdown_path}")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare pure_mpc, residual_ppo, and bc_ppo on 2 degree slope with push disturbance."
    )
    parser.add_argument("--residual-checkpoint", type=str, default=DEFAULT_RESIDUAL_CHECKPOINT)
    parser.add_argument("--bc-ppo-checkpoint", type=str, default=DEFAULT_BC_PPO_CHECKPOINT)
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--slope-deg", type=float, default=DEFAULT_SLOPE_DEG)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--push-force-x", type=float, default=DEFAULT_PUSH_FORCE_X)
    parser.add_argument("--push-force-y", type=float, default=DEFAULT_PUSH_FORCE_Y)
    parser.add_argument("--push-start-step", type=int, default=DEFAULT_PUSH_START_STEP)
    parser.add_argument("--push-duration-steps", type=int, default=DEFAULT_PUSH_DURATION_STEPS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_slope2_disturbance_comparison(
        residual_checkpoint=args.residual_checkpoint,
        bc_ppo_checkpoint=args.bc_ppo_checkpoint,
        output_dir=args.output_dir,
        slope_deg=args.slope_deg,
        max_steps=args.max_steps,
        push_force_x=args.push_force_x,
        push_force_y=args.push_force_y,
        push_start_step=args.push_start_step,
        push_duration_steps=args.push_duration_steps,
    )


if __name__ == "__main__":
    main()
