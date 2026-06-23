from __future__ import annotations

import argparse
import csv
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mpc_guided_bc_ppo.residual_env import ResidualMPCEnv as BCResidualMPCEnv
from mpc_guided_bc_ppo.run_trained_policy import (
    build_policy_from_checkpoint as build_bc_policy_from_checkpoint,
    build_residual_config_from_checkpoint as build_bc_residual_config_from_checkpoint,
    load_checkpoint as load_bc_checkpoint,
    run_trained_policy as run_bc_ppo_policy,
)
from mpc_guided_bc_ppo.train_residual_ppo import (
    read_env_base_state as read_bc_env_base_state,
    select_policy_action as select_bc_policy_action,
)
from mpc_guided_bc_ppo.train_bc_ppo_finetune import train_bc_ppo_finetune
from mpc_guided_drl.residual_env import ResidualMPCEnv as DRLResidualMPCEnv
from mpc_guided_drl.run_trained_policy import (
    build_policy_from_checkpoint as build_residual_policy_from_checkpoint,
    build_residual_config_from_checkpoint as build_residual_config_from_checkpoint_drl,
    load_checkpoint as load_residual_checkpoint,
    run_trained_policy as run_residual_ppo_policy,
)
from mpc_guided_drl.train_residual_ppo import (
    read_env_base_state as read_residual_env_base_state,
    select_policy_action as select_residual_policy_action,
    train_residual_ppo,
)


DEFAULT_TIMESTEPS: tuple[int, ...] = (2560, 5120, 10240)
DEFAULT_BC_CHECKPOINT = "mpc_guided_bc_ppo/checkpoints/bc_policy.pt"
DEFAULT_OUTPUT_DIR = "mpc_guided_bc_ppo/comparison_outputs"
MULTI_SEED_TIMESTEPS: tuple[int, ...] = (2560, 5120)
DISTURBANCE_TIMESTEPS = 5120
DISTURBANCE_PUSH_FORCE_X = 35.0
DISTURBANCE_PUSH_FORCE_Y = 0.0
DISTURBANCE_PUSH_START_STEP = 120
DISTURBANCE_PUSH_DURATION_STEPS = 1
DISTURBANCE_MAX_STEPS = 240
DISTURBANCE_STABLE_PITCH_DEG = 3.0
DISTURBANCE_STABLE_ROLL_DEG = 3.0
DISTURBANCE_STABLE_BASE_HEIGHT = 0.68
DISTURBANCE_STABLE_WINDOW_STEPS = 20


@dataclass(frozen=True)
class ComparisonRow:
    timesteps: int
    method: str
    checkpoint_type: str
    checkpoint_name: str
    survival_steps: float
    forward_distance: float
    max_abs_pitch_deg: float
    max_abs_roll_deg: float


@dataclass(frozen=True)
class DisturbanceComparisonRow:
    method: str
    checkpoint_name: str
    survival_steps: float
    forward_distance: float
    max_abs_pitch_deg: float
    max_abs_roll_deg: float
    terminated_reason: str
    recovery_success: bool
    recovery_steps: int


@dataclass(frozen=True)
class MultiSeedRow:
    timesteps: int
    method: str
    seed: int
    survival_steps: float
    forward_distance: float
    max_abs_pitch_deg: float
    max_abs_roll_deg: float


@dataclass(frozen=True)
class MultiSeedDisturbanceRow:
    timesteps: int
    method: str
    seed: int
    checkpoint_name: str
    survival_steps: float
    forward_distance: float
    max_abs_pitch_deg: float
    max_abs_roll_deg: float
    terminated_reason: str
    recovery_success: bool
    recovery_steps: int


def checkpoint_variant_path(base_save_path: str | Path, variant: str) -> Path:
    base_path = resolve_path(base_save_path)
    if not base_path.suffix:
        base_path = base_path.with_suffix(".pt")
    return base_path.with_name(f"{base_path.stem}_{variant}{base_path.suffix}")


def resolve_path(path_like: str | Path) -> Path:
    path = Path(path_like)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def cleanup_checkpoint_family(base_save_path: str | Path) -> None:
    for candidate in (
        checkpoint_variant_path(base_save_path, "last"),
        checkpoint_variant_path(base_save_path, "best_deterministic"),
        checkpoint_variant_path(base_save_path, "best_stochastic"),
    ):
        if candidate.exists():
            candidate.unlink()


def extract_metrics(
    timesteps: int,
    method: str,
    checkpoint_type: str,
    checkpoint_path: Path,
    summary: Dict[str, Any],
) -> ComparisonRow:
    return ComparisonRow(
        timesteps=int(timesteps),
        method=str(method),
        checkpoint_type=str(checkpoint_type),
        checkpoint_name=checkpoint_path.name,
        survival_steps=float(summary["survival_steps"]),
        forward_distance=float(summary["forward_distance"]),
        max_abs_pitch_deg=float(summary["max_abs_pitch_deg"]),
        max_abs_roll_deg=float(summary["max_abs_roll_deg"]),
    )


def format_metric(value: float) -> str:
    return f"{value:.4f}"


def build_console_table(rows: Sequence[ComparisonRow]) -> str:
    headers = (
        "timesteps",
        "method",
        "checkpoint_type",
        "checkpoint",
        "survival_steps",
        "forward_distance",
        "max_abs_pitch_deg",
        "max_abs_roll_deg",
    )
    table_rows = [
        (
            str(row.timesteps),
            row.method,
            row.checkpoint_type,
            row.checkpoint_name,
            format_metric(row.survival_steps),
            format_metric(row.forward_distance),
            format_metric(row.max_abs_pitch_deg),
            format_metric(row.max_abs_roll_deg),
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


def build_disturbance_console_table(rows: Sequence[DisturbanceComparisonRow]) -> str:
    headers = (
        "method",
        "checkpoint",
        "survival_steps",
        "forward_distance",
        "max_abs_pitch_deg",
        "max_abs_roll_deg",
        "terminated_reason",
        "recovery_success",
        "recovery_steps",
    )
    table_rows = [
        (
            row.method,
            row.checkpoint_name,
            format_metric(row.survival_steps),
            format_metric(row.forward_distance),
            format_metric(row.max_abs_pitch_deg),
            format_metric(row.max_abs_roll_deg),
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


def write_csv(rows: Sequence[ComparisonRow], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "timesteps",
                "method",
                "checkpoint_type",
                "checkpoint_name",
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
                    row.checkpoint_type,
                    row.checkpoint_name,
                    f"{row.survival_steps:.6f}",
                    f"{row.forward_distance:.6f}",
                    f"{row.max_abs_pitch_deg:.6f}",
                    f"{row.max_abs_roll_deg:.6f}",
                ]
            )


def write_disturbance_csv(rows: Sequence[DisturbanceComparisonRow], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "timesteps",
                "method",
                "checkpoint_type",
                "checkpoint_name",
                "survival_steps",
                "forward_distance",
                "max_abs_pitch_deg",
                "max_abs_roll_deg",
                "terminated_reason",
                "recovery_success",
                "recovery_steps",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    DISTURBANCE_TIMESTEPS,
                    row.method,
                    "best_deterministic",
                    row.checkpoint_name,
                    f"{row.survival_steps:.6f}",
                    f"{row.forward_distance:.6f}",
                    f"{row.max_abs_pitch_deg:.6f}",
                    f"{row.max_abs_roll_deg:.6f}",
                    row.terminated_reason,
                    str(row.recovery_success),
                    row.recovery_steps,
                ]
            )


def build_markdown_summary(rows: Sequence[ComparisonRow], csv_path: Path) -> str:
    lines: List[str] = []
    lines.append("# Warm Start vs Residual PPO Comparison")
    lines.append("")
    lines.append(f"- Project root: `{PROJECT_ROOT}`")
    lines.append(f"- CSV: `{csv_path.relative_to(PROJECT_ROOT)}`")
    lines.append("")
    for checkpoint_type in ("best_deterministic", "last"):
        lines.append(f"## {checkpoint_type} checkpoint comparison")
        lines.append("")
        lines.append("| timesteps | method | checkpoint | survival_steps | forward_distance | max_abs_pitch_deg | max_abs_roll_deg |")
        lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: |")
        type_rows = [row for row in rows if row.checkpoint_type == checkpoint_type]
        for row in type_rows:
            lines.append(
                f"| {row.timesteps} | {row.method} | `{row.checkpoint_name}` | "
                f"{row.survival_steps:.4f} | {row.forward_distance:.4f} | "
                f"{row.max_abs_pitch_deg:.4f} | {row.max_abs_roll_deg:.4f} |"
            )
        lines.append("")
        lines.append(f"### {checkpoint_type} brief summary")
        lines.append("")
        for timestep in sorted({row.timesteps for row in type_rows}):
            timestep_rows = [row for row in type_rows if row.timesteps == timestep]
            residual_row = next(row for row in timestep_rows if row.method == "residual_ppo")
            warmstart_row = next(row for row in timestep_rows if row.method == "bc_ppo")
            better_survival = "bc_ppo" if warmstart_row.survival_steps > residual_row.survival_steps else "residual_ppo"
            better_forward = "bc_ppo" if warmstart_row.forward_distance > residual_row.forward_distance else "residual_ppo"
            lines.append(
                f"- `{timestep}` steps: survival winner = `{better_survival}`, "
                f"forward-distance winner = `{better_forward}`."
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def build_disturbance_markdown_summary(
    rows: Sequence[DisturbanceComparisonRow],
    csv_path: Path,
) -> str:
    lines: List[str] = []
    lines.append("# 5120-Step Disturbance Recovery Comparison")
    lines.append("")
    lines.append(f"- Project root: `{PROJECT_ROOT}`")
    lines.append(f"- CSV: `{csv_path.relative_to(PROJECT_ROOT)}`")
    lines.append(f"- Timesteps: `{DISTURBANCE_TIMESTEPS}`")
    lines.append(
        f"- Disturbance: `push_force_x={DISTURBANCE_PUSH_FORCE_X}`, "
        f"`push_force_y={DISTURBANCE_PUSH_FORCE_Y}`, "
        f"`push_start_step={DISTURBANCE_PUSH_START_STEP}`, "
        f"`push_duration_steps={DISTURBANCE_PUSH_DURATION_STEPS}`, "
        f"`max_steps={DISTURBANCE_MAX_STEPS}`"
    )
    lines.append("")
    lines.append("| method | checkpoint | survival_steps | forward_distance | max_abs_pitch_deg | max_abs_roll_deg | terminated_reason | recovery_success | recovery_steps |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |")
    for row in rows:
        lines.append(
            f"| {row.method} | `{row.checkpoint_name}` | {row.survival_steps:.4f} | "
            f"{row.forward_distance:.4f} | {row.max_abs_pitch_deg:.4f} | "
            f"{row.max_abs_roll_deg:.4f} | {row.terminated_reason} | "
            f"{row.recovery_success} | {row.recovery_steps} |"
        )

    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append(
        f"- This mode now uses a stricter recovery definition than the previous version: it does not only check whether the episode survives to the end."
    )
    lines.append(
        f"- `recovery_success=True` only if, after `push_start_step={DISTURBANCE_PUSH_START_STEP}`, the policy enters a stable window with `abs(pitch_deg) <= {DISTURBANCE_STABLE_PITCH_DEG}`, `abs(roll_deg) <= {DISTURBANCE_STABLE_ROLL_DEG}`, and `base_height >= {DISTURBANCE_STABLE_BASE_HEIGHT}` for `{DISTURBANCE_STABLE_WINDOW_STEPS}` consecutive steps."
    )
    lines.append(
        f"- `recovery_steps` is the first stable-window start step minus `push_start_step`; if no such window appears before episode end, `recovery_steps=-1`."
    )
    return "\n".join(lines) + "\n"


def write_markdown(rows: Sequence[ComparisonRow], markdown_path: Path, csv_path: Path) -> None:
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(build_markdown_summary(rows=rows, csv_path=csv_path), encoding="utf-8")


def write_disturbance_markdown(
    rows: Sequence[DisturbanceComparisonRow],
    markdown_path: Path,
    csv_path: Path,
) -> None:
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(build_disturbance_markdown_summary(rows=rows, csv_path=csv_path), encoding="utf-8")


@contextmanager
def force_training_seed(seed: int):
    original_np_seed = np.random.seed
    original_torch_seed = torch.manual_seed

    def patched_np_seed(_: Any = None) -> None:
        original_np_seed(int(seed))

    def patched_torch_seed(_: Any = None) -> torch.Tensor:
        return original_torch_seed(int(seed))

    np.random.seed = patched_np_seed
    torch.manual_seed = patched_torch_seed
    try:
        yield
    finally:
        np.random.seed = original_np_seed
        torch.manual_seed = original_torch_seed


def extract_multi_seed_metrics(
    timesteps: int,
    method: str,
    seed: int,
    summary: Dict[str, Any],
) -> MultiSeedRow:
    return MultiSeedRow(
        timesteps=int(timesteps),
        method=str(method),
        seed=int(seed),
        survival_steps=float(summary["survival_steps"]),
        forward_distance=float(summary["forward_distance"]),
        max_abs_pitch_deg=float(summary["max_abs_pitch_deg"]),
        max_abs_roll_deg=float(summary["max_abs_roll_deg"]),
    )


def extract_multi_seed_disturbance_metrics(
    timesteps: int,
    method: str,
    seed: int,
    checkpoint_path: Path,
    summary: Dict[str, Any],
) -> MultiSeedDisturbanceRow:
    return MultiSeedDisturbanceRow(
        timesteps=int(timesteps),
        method=str(method),
        seed=int(seed),
        checkpoint_name=checkpoint_path.name,
        survival_steps=float(summary["survival_steps"]),
        forward_distance=float(summary["forward_distance"]),
        max_abs_pitch_deg=float(summary["max_abs_pitch_deg"]),
        max_abs_roll_deg=float(summary["max_abs_roll_deg"]),
        terminated_reason=str(summary["terminated_reason"]),
        recovery_success=bool(summary["recovery_success"]),
        recovery_steps=int(summary["recovery_steps"]),
    )


def run_one_comparison(
    timesteps: int,
    bc_checkpoint: str | Path,
) -> list[ComparisonRow]:
    residual_save_path = Path("mpc_guided_drl/checkpoints") / f"residual_ppo_cmp_{timesteps}.pt"
    bc_ppo_save_path = Path("mpc_guided_bc_ppo/checkpoints") / f"bc_ppo_cmp_{timesteps}.pt"

    print(f"\n=== Compare timesteps={timesteps} ===")
    cleanup_checkpoint_family(residual_save_path)
    cleanup_checkpoint_family(bc_ppo_save_path)

    print(f"[1/4] train residual PPO -> {residual_save_path}")
    train_residual_ppo(total_timesteps=timesteps, save_path=residual_save_path, resume_from=None, render=False)

    residual_last_path = checkpoint_variant_path(residual_save_path, "last")
    residual_best_path = checkpoint_variant_path(residual_save_path, "best_deterministic")
    if not residual_last_path.exists():
        raise FileNotFoundError(f"Residual PPO last checkpoint not found: {residual_last_path}")
    if not residual_best_path.exists():
        raise FileNotFoundError(f"Residual PPO best deterministic checkpoint not found: {residual_best_path}")

    print(f"[2/4] replay residual PPO last + best_deterministic")
    residual_last_summary = run_residual_ppo_policy(
        checkpoint_path=residual_last_path,
        render=False,
        deterministic=True,
    )
    residual_best_summary = run_residual_ppo_policy(
        checkpoint_path=residual_best_path,
        render=False,
        deterministic=True,
    )

    print(f"[3/4] train BC->PPO -> {bc_ppo_save_path}")
    train_bc_ppo_finetune(
        bc_checkpoint=bc_checkpoint,
        total_timesteps=timesteps,
        save_path=bc_ppo_save_path,
        resume_from=None,
        render=False,
    )

    bc_last_path = checkpoint_variant_path(bc_ppo_save_path, "last")
    bc_best_path = checkpoint_variant_path(bc_ppo_save_path, "best_deterministic")
    if not bc_last_path.exists():
        raise FileNotFoundError(f"BC->PPO last checkpoint not found: {bc_last_path}")
    if not bc_best_path.exists():
        raise FileNotFoundError(f"BC->PPO best deterministic checkpoint not found: {bc_best_path}")

    print(f"[4/4] replay BC->PPO last + best_deterministic")
    bc_last_summary = run_bc_ppo_policy(
        checkpoint_path=bc_last_path,
        render=False,
        deterministic=True,
    )
    bc_best_summary = run_bc_ppo_policy(
        checkpoint_path=bc_best_path,
        render=False,
        deterministic=True,
    )

    return [
        extract_metrics(
            timesteps=timesteps,
            method="residual_ppo",
            checkpoint_type="last",
            checkpoint_path=residual_last_path,
            summary=residual_last_summary,
        ),
        extract_metrics(
            timesteps=timesteps,
            method="residual_ppo",
            checkpoint_type="best_deterministic",
            checkpoint_path=residual_best_path,
            summary=residual_best_summary,
        ),
        extract_metrics(
            timesteps=timesteps,
            method="bc_ppo",
            checkpoint_type="last",
            checkpoint_path=bc_last_path,
            summary=bc_last_summary,
        ),
        extract_metrics(
            timesteps=timesteps,
            method="bc_ppo",
            checkpoint_type="best_deterministic",
            checkpoint_path=bc_best_path,
            summary=bc_best_summary,
        ),
    ]


def sorted_rows(rows: Sequence[ComparisonRow]) -> list[ComparisonRow]:
    checkpoint_order = {"best_deterministic": 0, "last": 1}
    method_order = {"residual_ppo": 0, "bc_ppo": 1}
    return sorted(
        rows,
        key=lambda row: (
            row.timesteps,
            checkpoint_order.get(row.checkpoint_type, 99),
            method_order.get(row.method, 99),
        ),
    )


def output_file_paths(output_dir: Path) -> tuple[Path, Path]:
    return (
        output_dir / "warmstart_vs_residual_all_checkpoints_metrics.csv",
        output_dir / "warmstart_vs_residual_all_checkpoints_summary.md",
    )


def disturbance_output_file_paths(output_dir: Path) -> tuple[Path, Path]:
    return (
        output_dir / "disturbance_recovery_5120_metrics.csv",
        output_dir / "disturbance_recovery_5120_summary.md",
    )


def multi_seed_output_file_paths(output_dir: Path) -> tuple[Path, Path]:
    return (
        output_dir / "multi_seed_budget_compare_metrics.csv",
        output_dir / "multi_seed_budget_compare_summary.md",
    )


def multi_seed_disturbance_output_file_paths(output_dir: Path) -> tuple[Path, Path]:
    return (
        output_dir / "multi_seed_disturbance_5120_metrics.csv",
        output_dir / "multi_seed_disturbance_5120_summary.md",
    )


def evaluate_strict_disturbance_recovery(
    checkpoint_path: Path,
    load_checkpoint_fn: Any,
    build_config_fn: Any,
    build_policy_fn: Any,
    env_cls: Any,
    select_action_fn: Any,
    read_base_state_fn: Any,
) -> Dict[str, Any]:
    checkpoint = load_checkpoint_fn(checkpoint_path)
    residual_cfg = build_config_fn(checkpoint["training_config"])
    residual_cfg.env.inject_push_disturbance = True
    residual_cfg.env.push_force_x = DISTURBANCE_PUSH_FORCE_X
    residual_cfg.env.push_force_y = DISTURBANCE_PUSH_FORCE_Y
    residual_cfg.env.push_start_step = DISTURBANCE_PUSH_START_STEP
    residual_cfg.env.push_duration_steps = DISTURBANCE_PUSH_DURATION_STEPS
    residual_cfg.env.push_repeat_interval = 0

    policy = build_policy_fn(checkpoint)
    env = env_cls(
        render=False,
        max_steps=DISTURBANCE_MAX_STEPS,
        target_vx=residual_cfg.env.target_vx,
        residual_config=residual_cfg,
    )

    stable_run_length = 0
    stable_window_start_step: int | None = None
    recovery_success = False
    recovery_steps = -1
    max_abs_pitch_deg = 0.0
    max_abs_roll_deg = 0.0
    terminated_reason = "unknown"
    initial_base_x = 0.0

    try:
        observation, _ = env.reset()
        initial_base_x = float(env.base_x_origin)

        while True:
            action = select_action_fn(
                policy=policy,
                observation=np.asarray(observation, dtype=np.float32),
                deterministic=True,
            )
            next_observation, _, done, info = env.step(action)
            observation = np.asarray(next_observation, dtype=np.float32)

            base_state = read_base_state_fn(env)
            pitch_deg = float(np.degrees(float(base_state["pitch"])))
            roll_deg = float(np.degrees(float(base_state["roll"])))
            base_height = float(base_state["base_pos"][2])
            max_abs_pitch_deg = max(max_abs_pitch_deg, abs(pitch_deg))
            max_abs_roll_deg = max(max_abs_roll_deg, abs(roll_deg))

            if env.step_count > DISTURBANCE_PUSH_START_STEP:
                is_stable = (
                    abs(pitch_deg) <= DISTURBANCE_STABLE_PITCH_DEG
                    and abs(roll_deg) <= DISTURBANCE_STABLE_ROLL_DEG
                    and base_height >= DISTURBANCE_STABLE_BASE_HEIGHT
                )
                if is_stable:
                    stable_run_length += 1
                    if stable_run_length == 1:
                        stable_window_start_step = int(env.step_count)
                    if stable_run_length >= DISTURBANCE_STABLE_WINDOW_STEPS and stable_window_start_step is not None:
                        recovery_success = True
                        recovery_steps = stable_window_start_step - DISTURBANCE_PUSH_START_STEP
                else:
                    stable_run_length = 0
                    stable_window_start_step = None

            if done:
                terminated_reason = str(info.get("terminated_reason", env.last_terminated_reason))
                break

        final_state = read_base_state_fn(env)
        final_x = float(final_state["base_pos"][0])
        return {
            "survival_steps": int(env.step_count),
            "forward_distance": final_x - initial_base_x,
            "max_abs_pitch_deg": max_abs_pitch_deg,
            "max_abs_roll_deg": max_abs_roll_deg,
            "terminated_reason": terminated_reason,
            "recovery_success": recovery_success,
            "recovery_steps": int(recovery_steps),
        }
    finally:
        env.close()


def build_disturbance_row(
    method: str,
    checkpoint_path: Path,
    summary: Dict[str, Any],
) -> DisturbanceComparisonRow:
    return DisturbanceComparisonRow(
        method=method,
        checkpoint_name=checkpoint_path.name,
        survival_steps=float(summary["survival_steps"]),
        forward_distance=float(summary["forward_distance"]),
        max_abs_pitch_deg=float(summary["max_abs_pitch_deg"]),
        max_abs_roll_deg=float(summary["max_abs_roll_deg"]),
        terminated_reason=str(summary["terminated_reason"]),
        recovery_success=bool(summary["recovery_success"]),
        recovery_steps=int(summary["recovery_steps"]),
    )


def run_disturbance_recovery_comparison(output_dir: str | Path) -> list[DisturbanceComparisonRow]:
    residual_checkpoint = resolve_path(
        f"mpc_guided_drl/checkpoints/residual_ppo_cmp_{DISTURBANCE_TIMESTEPS}_best_deterministic.pt"
    )
    bc_checkpoint = resolve_path(
        f"mpc_guided_bc_ppo/checkpoints/bc_ppo_cmp_{DISTURBANCE_TIMESTEPS}_best_deterministic.pt"
    )

    for checkpoint in (residual_checkpoint, bc_checkpoint):
        if not checkpoint.exists():
            raise FileNotFoundError(f"Required disturbance checkpoint not found: {checkpoint}")

    print(f"\n=== 5120-Step Disturbance Recovery Comparison ===")
    print("[1/2] replay residual PPO best_deterministic with fixed push")
    residual_summary = evaluate_strict_disturbance_recovery(
        checkpoint_path=residual_checkpoint,
        load_checkpoint_fn=load_residual_checkpoint,
        build_config_fn=build_residual_config_from_checkpoint_drl,
        build_policy_fn=build_residual_policy_from_checkpoint,
        env_cls=DRLResidualMPCEnv,
        select_action_fn=select_residual_policy_action,
        read_base_state_fn=read_residual_env_base_state,
    )

    print("[2/2] replay BC->PPO best_deterministic with fixed push")
    bc_summary = evaluate_strict_disturbance_recovery(
        checkpoint_path=bc_checkpoint,
        load_checkpoint_fn=load_bc_checkpoint,
        build_config_fn=build_bc_residual_config_from_checkpoint,
        build_policy_fn=build_bc_policy_from_checkpoint,
        env_cls=BCResidualMPCEnv,
        select_action_fn=select_bc_policy_action,
        read_base_state_fn=read_bc_env_base_state,
    )

    rows = [
        build_disturbance_row("residual_ppo", residual_checkpoint, residual_summary),
        build_disturbance_row("bc_ppo", bc_checkpoint, bc_summary),
    ]
    output_dir_path = resolve_path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)
    csv_path, markdown_path = disturbance_output_file_paths(output_dir_path)

    write_disturbance_csv(rows=rows, csv_path=csv_path)
    write_disturbance_markdown(rows=rows, markdown_path=markdown_path, csv_path=csv_path)

    print("\n=== Disturbance Recovery Summary ===")
    print(build_disturbance_console_table(rows))
    print(f"\nCSV saved to: {csv_path}")
    print(f"Markdown saved to: {markdown_path}")
    return rows


def run_one_multi_seed_trial(
    timesteps: int,
    seed: int,
    bc_checkpoint: Path,
) -> list[MultiSeedRow]:
    residual_save_path = Path("mpc_guided_drl/checkpoints") / f"residual_ppo_cmp_{timesteps}_seed{seed:02d}.pt"
    bc_ppo_save_path = Path("mpc_guided_bc_ppo/checkpoints") / f"bc_ppo_cmp_{timesteps}_seed{seed:02d}.pt"

    print(f"\n=== Multi-seed timesteps={timesteps} | seed={seed} ===")
    cleanup_checkpoint_family(residual_save_path)
    cleanup_checkpoint_family(bc_ppo_save_path)

    print(f"[1/4] train residual PPO -> {residual_save_path}")
    with force_training_seed(seed):
        train_residual_ppo(total_timesteps=timesteps, save_path=residual_save_path, resume_from=None, render=False)

    residual_best_path = checkpoint_variant_path(residual_save_path, "best_deterministic")
    if not residual_best_path.exists():
        raise FileNotFoundError(f"Residual PPO best deterministic checkpoint not found: {residual_best_path}")

    print(f"[2/4] replay residual PPO best_deterministic -> {residual_best_path}")
    residual_summary = run_residual_ppo_policy(
        checkpoint_path=residual_best_path,
        render=False,
        deterministic=True,
    )

    print(f"[3/4] train BC->PPO -> {bc_ppo_save_path}")
    with force_training_seed(seed):
        train_bc_ppo_finetune(
            bc_checkpoint=bc_checkpoint,
            total_timesteps=timesteps,
            save_path=bc_ppo_save_path,
            resume_from=None,
            render=False,
        )

    bc_best_path = checkpoint_variant_path(bc_ppo_save_path, "best_deterministic")
    if not bc_best_path.exists():
        raise FileNotFoundError(f"BC->PPO best deterministic checkpoint not found: {bc_best_path}")

    print(f"[4/4] replay BC->PPO best_deterministic -> {bc_best_path}")
    bc_summary = run_bc_ppo_policy(
        checkpoint_path=bc_best_path,
        render=False,
        deterministic=True,
    )

    return [
        extract_multi_seed_metrics(timesteps=timesteps, method="residual_ppo", seed=seed, summary=residual_summary),
        extract_multi_seed_metrics(timesteps=timesteps, method="bc_ppo", seed=seed, summary=bc_summary),
    ]


def ensure_multi_seed_best_checkpoints(
    timesteps: int,
    seed: int,
    bc_checkpoint: Path,
) -> tuple[Path, Path]:
    residual_save_path = Path("mpc_guided_drl/checkpoints") / f"residual_ppo_cmp_{timesteps}_seed{seed:02d}.pt"
    bc_ppo_save_path = Path("mpc_guided_bc_ppo/checkpoints") / f"bc_ppo_cmp_{timesteps}_seed{seed:02d}.pt"
    residual_best_path = checkpoint_variant_path(residual_save_path, "best_deterministic")
    bc_best_path = checkpoint_variant_path(bc_ppo_save_path, "best_deterministic")

    if residual_best_path.exists() and bc_best_path.exists():
        return residual_best_path, bc_best_path

    print(f"\n=== Ensure checkpoints timesteps={timesteps} | seed={seed} ===")
    if not residual_best_path.exists():
        cleanup_checkpoint_family(residual_save_path)
        print(f"[1/2] train residual PPO -> {residual_save_path}")
        with force_training_seed(seed):
            train_residual_ppo(total_timesteps=timesteps, save_path=residual_save_path, resume_from=None, render=False)
        if not residual_best_path.exists():
            raise FileNotFoundError(f"Residual PPO best deterministic checkpoint not found after training: {residual_best_path}")

    if not bc_best_path.exists():
        cleanup_checkpoint_family(bc_ppo_save_path)
        print(f"[2/2] train BC->PPO -> {bc_ppo_save_path}")
        with force_training_seed(seed):
            train_bc_ppo_finetune(
                bc_checkpoint=bc_checkpoint,
                total_timesteps=timesteps,
                save_path=bc_ppo_save_path,
                resume_from=None,
                render=False,
            )
        if not bc_best_path.exists():
            raise FileNotFoundError(f"BC->PPO best deterministic checkpoint not found after training: {bc_best_path}")

    return residual_best_path, bc_best_path


def sorted_multi_seed_rows(rows: Sequence[MultiSeedRow]) -> list[MultiSeedRow]:
    method_order = {"residual_ppo": 0, "bc_ppo": 1}
    return sorted(
        rows,
        key=lambda row: (row.timesteps, row.seed, method_order.get(row.method, 99)),
    )


def summarize_multi_seed_rows(rows: Sequence[MultiSeedRow]) -> list[Dict[str, float | str]]:
    summary_rows: List[Dict[str, float | str]] = []
    for timesteps in sorted({row.timesteps for row in rows}):
        for method in ("residual_ppo", "bc_ppo"):
            group = [row for row in rows if row.timesteps == timesteps and row.method == method]
            if not group:
                continue
            summary_rows.append(
                {
                    "timesteps": timesteps,
                    "method": method,
                    "mean_survival_steps": float(np.mean([row.survival_steps for row in group])),
                    "std_survival_steps": float(np.std([row.survival_steps for row in group], ddof=0)),
                    "mean_forward_distance": float(np.mean([row.forward_distance for row in group])),
                    "std_forward_distance": float(np.std([row.forward_distance for row in group], ddof=0)),
                    "mean_max_abs_pitch_deg": float(np.mean([row.max_abs_pitch_deg for row in group])),
                    "std_max_abs_pitch_deg": float(np.std([row.max_abs_pitch_deg for row in group], ddof=0)),
                    "mean_max_abs_roll_deg": float(np.mean([row.max_abs_roll_deg for row in group])),
                    "std_max_abs_roll_deg": float(np.std([row.max_abs_roll_deg for row in group], ddof=0)),
                }
            )
    return summary_rows


def build_multi_seed_console_table(summary_rows: Sequence[Dict[str, float | str]]) -> str:
    headers = (
        "timesteps",
        "method",
        "mean_survival_steps",
        "std_survival_steps",
        "mean_forward_distance",
        "std_forward_distance",
        "mean_max_abs_pitch_deg",
        "std_max_abs_pitch_deg",
        "mean_max_abs_roll_deg",
        "std_max_abs_roll_deg",
    )
    table_rows = [
        (
            str(int(row["timesteps"])),
            str(row["method"]),
            format_metric(float(row["mean_survival_steps"])),
            format_metric(float(row["std_survival_steps"])),
            format_metric(float(row["mean_forward_distance"])),
            format_metric(float(row["std_forward_distance"])),
            format_metric(float(row["mean_max_abs_pitch_deg"])),
            format_metric(float(row["std_max_abs_pitch_deg"])),
            format_metric(float(row["mean_max_abs_roll_deg"])),
            format_metric(float(row["std_max_abs_roll_deg"])),
        )
        for row in summary_rows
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


def write_multi_seed_csv(rows: Sequence[MultiSeedRow], csv_path: Path) -> None:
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


def build_multi_seed_markdown_summary(
    rows: Sequence[MultiSeedRow],
    summary_rows: Sequence[Dict[str, float | str]],
    csv_path: Path,
    num_seeds: int,
) -> str:
    lines: List[str] = []
    lines.append("# Multi-Seed Budget Comparison")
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
    lines.append("## Mean And Std Summary")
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
    return "\n".join(lines) + "\n"


def write_multi_seed_markdown(
    rows: Sequence[MultiSeedRow],
    summary_rows: Sequence[Dict[str, float | str]],
    markdown_path: Path,
    csv_path: Path,
    num_seeds: int,
) -> None:
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(
        build_multi_seed_markdown_summary(
            rows=rows,
            summary_rows=summary_rows,
            csv_path=csv_path,
            num_seeds=num_seeds,
        ),
        encoding="utf-8",
    )


def build_multi_seed_disturbance_console_table(summary_rows: Sequence[Dict[str, float | str]]) -> str:
    headers = (
        "method",
        "recovery_success_rate",
        "mean_recovery_steps",
        "mean_forward_distance",
        "mean_max_abs_pitch_deg",
        "mean_max_abs_roll_deg",
    )
    table_rows = [
        (
            str(row["method"]),
            format_metric(float(row["recovery_success_rate"])),
            format_metric(float(row["mean_recovery_steps"])),
            format_metric(float(row["mean_forward_distance"])),
            format_metric(float(row["mean_max_abs_pitch_deg"])),
            format_metric(float(row["mean_max_abs_roll_deg"])),
        )
        for row in summary_rows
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


def write_multi_seed_disturbance_csv(rows: Sequence[MultiSeedDisturbanceRow], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "timesteps",
                "method",
                "seed",
                "checkpoint_name",
                "survival_steps",
                "forward_distance",
                "max_abs_pitch_deg",
                "max_abs_roll_deg",
                "terminated_reason",
                "recovery_success",
                "recovery_steps",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row.timesteps,
                    row.method,
                    row.seed,
                    row.checkpoint_name,
                    f"{row.survival_steps:.6f}",
                    f"{row.forward_distance:.6f}",
                    f"{row.max_abs_pitch_deg:.6f}",
                    f"{row.max_abs_roll_deg:.6f}",
                    row.terminated_reason,
                    str(row.recovery_success),
                    row.recovery_steps,
                ]
            )


def summarize_multi_seed_disturbance_rows(
    rows: Sequence[MultiSeedDisturbanceRow],
) -> list[Dict[str, float | str]]:
    summary_rows: List[Dict[str, float | str]] = []
    for method in ("residual_ppo", "bc_ppo"):
        group = [row for row in rows if row.method == method]
        if not group:
            continue
        successful_steps = [row.recovery_steps for row in group if row.recovery_success]
        mean_recovery_steps = float(np.mean(successful_steps)) if successful_steps else -1.0
        summary_rows.append(
            {
                "timesteps": DISTURBANCE_TIMESTEPS,
                "method": method,
                "recovery_success_rate": float(np.mean([1.0 if row.recovery_success else 0.0 for row in group])),
                "mean_recovery_steps": mean_recovery_steps,
                "mean_forward_distance": float(np.mean([row.forward_distance for row in group])),
                "mean_max_abs_pitch_deg": float(np.mean([row.max_abs_pitch_deg for row in group])),
                "mean_max_abs_roll_deg": float(np.mean([row.max_abs_roll_deg for row in group])),
            }
        )
    return summary_rows


def build_multi_seed_disturbance_conclusion(summary_rows: Sequence[Dict[str, float | str]]) -> list[str]:
    residual = next(row for row in summary_rows if row["method"] == "residual_ppo")
    bc = next(row for row in summary_rows if row["method"] == "bc_ppo")
    rate_winner = "bc_ppo" if float(bc["recovery_success_rate"]) > float(residual["recovery_success_rate"]) else "residual_ppo"

    residual_recovery = float(residual["mean_recovery_steps"])
    bc_recovery = float(bc["mean_recovery_steps"])
    if residual_recovery < 0.0 and bc_recovery < 0.0:
        faster_recovery = "neither"
    elif residual_recovery < 0.0:
        faster_recovery = "bc_ppo"
    elif bc_recovery < 0.0:
        faster_recovery = "residual_ppo"
    else:
        faster_recovery = "bc_ppo" if bc_recovery < residual_recovery else "residual_ppo"

    residual_stability = float(residual["mean_max_abs_pitch_deg"]) + float(residual["mean_max_abs_roll_deg"])
    bc_stability = float(bc["mean_max_abs_pitch_deg"]) + float(bc["mean_max_abs_roll_deg"])
    more_stable = "bc_ppo" if bc_stability < residual_stability else "residual_ppo"
    more_progressive = "bc_ppo" if float(bc["mean_forward_distance"]) > float(residual["mean_forward_distance"]) else "residual_ppo"
    return [
        f"- Higher `recovery_success_rate`: `{rate_winner}`.",
        f"- Smaller `mean_recovery_steps`: `{faster_recovery}`.",
        f"- More stability-oriented under disturbance: `{more_stable}`; more forward-progress oriented: `{more_progressive}`.",
    ]


def build_multi_seed_disturbance_markdown_summary(
    rows: Sequence[MultiSeedDisturbanceRow],
    summary_rows: Sequence[Dict[str, float | str]],
    csv_path: Path,
    num_seeds: int,
) -> str:
    lines: List[str] = []
    lines.append("# Multi-Seed Disturbance Recovery Comparison")
    lines.append("")
    lines.append(f"- Project root: `{PROJECT_ROOT}`")
    lines.append(f"- CSV: `{csv_path.relative_to(PROJECT_ROOT)}`")
    lines.append(f"- Timesteps: `{DISTURBANCE_TIMESTEPS}`")
    lines.append(f"- Number of seeds: `{num_seeds}`")
    lines.append(
        f"- Disturbance: `push_force_x={DISTURBANCE_PUSH_FORCE_X}`, `push_force_y={DISTURBANCE_PUSH_FORCE_Y}`, `push_start_step={DISTURBANCE_PUSH_START_STEP}`, `push_duration_steps={DISTURBANCE_PUSH_DURATION_STEPS}`, `max_steps={DISTURBANCE_MAX_STEPS}`"
    )
    lines.append("")
    lines.append("## Per-Seed Results")
    lines.append("")
    lines.append("| timesteps | method | seed | checkpoint_name | survival_steps | forward_distance | max_abs_pitch_deg | max_abs_roll_deg | terminated_reason | recovery_success | recovery_steps |")
    lines.append("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |")
    for row in rows:
        lines.append(
            f"| {row.timesteps} | {row.method} | {row.seed} | `{row.checkpoint_name}` | "
            f"{row.survival_steps:.4f} | {row.forward_distance:.4f} | {row.max_abs_pitch_deg:.4f} | "
            f"{row.max_abs_roll_deg:.4f} | {row.terminated_reason} | {row.recovery_success} | {row.recovery_steps} |"
        )
    lines.append("")
    lines.append("## Aggregated Summary")
    lines.append("")
    lines.append("| method | recovery_success_rate | mean_recovery_steps | mean_forward_distance | mean_max_abs_pitch_deg | mean_max_abs_roll_deg |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for row in summary_rows:
        lines.append(
            f"| {row['method']} | {float(row['recovery_success_rate']):.4f} | "
            f"{float(row['mean_recovery_steps']):.4f} | {float(row['mean_forward_distance']):.4f} | "
            f"{float(row['mean_max_abs_pitch_deg']):.4f} | {float(row['mean_max_abs_roll_deg']):.4f} |"
        )
    lines.append("")
    lines.append("## Short Summary")
    lines.append("")
    lines.extend(build_multi_seed_disturbance_conclusion(summary_rows))
    return "\n".join(lines) + "\n"


def write_multi_seed_disturbance_markdown(
    rows: Sequence[MultiSeedDisturbanceRow],
    summary_rows: Sequence[Dict[str, float | str]],
    markdown_path: Path,
    csv_path: Path,
    num_seeds: int,
) -> None:
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(
        build_multi_seed_disturbance_markdown_summary(
            rows=rows,
            summary_rows=summary_rows,
            csv_path=csv_path,
            num_seeds=num_seeds,
        ),
        encoding="utf-8",
    )


def run_multi_seed_budget_comparison(
    num_seeds: int,
    bc_checkpoint: str | Path,
    output_dir: str | Path,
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
    output_dir_path = resolve_path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)
    csv_path, markdown_path = multi_seed_output_file_paths(output_dir_path)

    write_multi_seed_csv(rows=rows, csv_path=csv_path)
    write_multi_seed_markdown(
        rows=rows,
        summary_rows=summary_rows,
        markdown_path=markdown_path,
        csv_path=csv_path,
        num_seeds=num_seeds,
    )

    print("\n=== Multi-Seed Summary ===")
    print(build_multi_seed_console_table(summary_rows))
    print(f"\nCSV saved to: {csv_path}")
    print(f"Markdown saved to: {markdown_path}")
    return rows


def run_multi_seed_disturbance_comparison(
    num_seeds: int,
    bc_checkpoint: str | Path,
    output_dir: str | Path,
) -> list[MultiSeedDisturbanceRow]:
    bc_checkpoint_path = resolve_path(bc_checkpoint)
    if not bc_checkpoint_path.exists():
        raise FileNotFoundError(f"BC checkpoint not found: {bc_checkpoint_path}")

    rows: List[MultiSeedDisturbanceRow] = []
    for seed in range(num_seeds):
        residual_checkpoint, bc_policy_checkpoint = ensure_multi_seed_best_checkpoints(
            timesteps=DISTURBANCE_TIMESTEPS,
            seed=seed,
            bc_checkpoint=bc_checkpoint_path,
        )

        print(f"\n=== Multi-seed disturbance timesteps={DISTURBANCE_TIMESTEPS} | seed={seed} ===")
        print(f"[1/2] replay residual PPO best_deterministic -> {residual_checkpoint}")
        residual_summary = evaluate_strict_disturbance_recovery(
            checkpoint_path=residual_checkpoint,
            load_checkpoint_fn=load_residual_checkpoint,
            build_config_fn=build_residual_config_from_checkpoint_drl,
            build_policy_fn=build_residual_policy_from_checkpoint,
            env_cls=DRLResidualMPCEnv,
            select_action_fn=select_residual_policy_action,
            read_base_state_fn=read_residual_env_base_state,
        )
        print(f"[2/2] replay BC->PPO best_deterministic -> {bc_policy_checkpoint}")
        bc_summary = evaluate_strict_disturbance_recovery(
            checkpoint_path=bc_policy_checkpoint,
            load_checkpoint_fn=load_bc_checkpoint,
            build_config_fn=build_bc_residual_config_from_checkpoint,
            build_policy_fn=build_bc_policy_from_checkpoint,
            env_cls=BCResidualMPCEnv,
            select_action_fn=select_bc_policy_action,
            read_base_state_fn=read_bc_env_base_state,
        )

        rows.append(
            extract_multi_seed_disturbance_metrics(
                timesteps=DISTURBANCE_TIMESTEPS,
                method="residual_ppo",
                seed=seed,
                checkpoint_path=residual_checkpoint,
                summary=residual_summary,
            )
        )
        rows.append(
            extract_multi_seed_disturbance_metrics(
                timesteps=DISTURBANCE_TIMESTEPS,
                method="bc_ppo",
                seed=seed,
                checkpoint_path=bc_policy_checkpoint,
                summary=bc_summary,
            )
        )

    rows = sorted(rows, key=lambda row: (row.seed, 0 if row.method == "residual_ppo" else 1))
    summary_rows = summarize_multi_seed_disturbance_rows(rows)
    output_dir_path = resolve_path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)
    csv_path, markdown_path = multi_seed_disturbance_output_file_paths(output_dir_path)

    write_multi_seed_disturbance_csv(rows=rows, csv_path=csv_path)
    write_multi_seed_disturbance_markdown(
        rows=rows,
        summary_rows=summary_rows,
        markdown_path=markdown_path,
        csv_path=csv_path,
        num_seeds=num_seeds,
    )

    print("\n=== Multi-Seed Disturbance Summary ===")
    print(build_multi_seed_disturbance_console_table(summary_rows))
    print(f"\nCSV saved to: {csv_path}")
    print(f"Markdown saved to: {markdown_path}")
    return rows


def run_comparison(
    timesteps_list: Iterable[int],
    bc_checkpoint: str | Path,
    output_dir: str | Path,
) -> list[ComparisonRow]:
    bc_checkpoint_path = resolve_path(bc_checkpoint)
    if not bc_checkpoint_path.exists():
        raise FileNotFoundError(f"BC checkpoint not found: {bc_checkpoint_path}")

    rows: List[ComparisonRow] = []
    for timesteps in timesteps_list:
        rows.extend(run_one_comparison(timesteps=int(timesteps), bc_checkpoint=bc_checkpoint_path))

    rows = sorted_rows(rows)
    output_dir_path = resolve_path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)
    csv_path, markdown_path = output_file_paths(output_dir_path)

    write_csv(rows=rows, csv_path=csv_path)
    write_markdown(rows=rows, markdown_path=markdown_path, csv_path=csv_path)

    print("\n=== Comparison Summary ===")
    print(build_console_table(rows))
    print(f"\nCSV saved to: {csv_path}")
    print(f"Markdown saved to: {markdown_path}")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare old residual PPO with BC warm start + PPO under matched training timesteps."
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="budget_compare",
        choices=("budget_compare", "disturbance_recovery_5120", "multi_seed_budget_compare", "multi_seed_disturbance_5120"),
        help="Run the matched-budget comparison, the fixed 5120-step disturbance-recovery comparison, the multi-seed early-budget comparison, or the multi-seed disturbance comparison.",
    )
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=5,
        help="Number of repeated seeds for multi_seed_budget_compare mode.",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        nargs="+",
        default=list(DEFAULT_TIMESTEPS),
        help="Matched training timesteps to compare.",
    )
    parser.add_argument(
        "--bc-checkpoint",
        type=str,
        default=DEFAULT_BC_CHECKPOINT,
        help="BC checkpoint used to initialize the BC->PPO branch.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for CSV and Markdown outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "disturbance_recovery_5120":
        run_disturbance_recovery_comparison(output_dir=args.output_dir)
        return
    if args.mode == "multi_seed_budget_compare":
        run_multi_seed_budget_comparison(
            num_seeds=args.num_seeds,
            bc_checkpoint=args.bc_checkpoint,
            output_dir=args.output_dir,
        )
        return
    if args.mode == "multi_seed_disturbance_5120":
        run_multi_seed_disturbance_comparison(
            num_seeds=args.num_seeds,
            bc_checkpoint=args.bc_checkpoint,
            output_dir=args.output_dir,
        )
        return

    run_comparison(
        timesteps_list=args.timesteps,
        bc_checkpoint=args.bc_checkpoint,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
