"""地形与扰动验证批量 benchmark 脚本。

用途：
1. 统一批量运行“多地形 + 扰动”实验；
2. 比较 pure MPC、residual deterministic、residual stochastic；
3. 输出每次 trial 明细，并按模式汇总平均指标；
4. 支持保存 CSV。
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from terrain_disturbance_validation.evaluate_terrain_case import (
    evaluate_pure_mpc_terrain_case,
    evaluate_residual_terrain_case,
)
from terrain_disturbance_validation.terrain_config import TerrainExperimentConfig
from terrain_disturbance_validation.terrain_types import (
    create_flat_config,
    create_rough_config,
    create_slope_config,
    create_stairs_config,
)


def build_terrain_config_from_args(args: argparse.Namespace) -> TerrainExperimentConfig:
    """根据命令行参数构建地形与扰动验证场景配置。"""

    if args.terrain == "flat":
        terrain_config = create_flat_config()
    elif args.terrain == "slope":
        terrain_config = create_slope_config(args.slope_deg)
    elif args.terrain == "stairs":
        terrain_config = create_stairs_config(args.stair_height, args.stair_count)
    elif args.terrain == "rough":
        terrain_config = create_rough_config(args.rough_height)
    else:
        raise ValueError(f"不支持的 terrain: {args.terrain}")

    terrain_config.max_steps = int(args.max_steps)
    terrain_config.inject_push_disturbance = abs(float(args.push_force_x)) > 1.0e-9
    terrain_config.push_force_x = float(args.push_force_x)
    terrain_config.push_force_y = 0.0
    terrain_config.push_start_step = int(args.push_start_step)
    terrain_config.push_duration_steps = int(args.push_duration_steps)
    return terrain_config


def run_terrain_benchmark(
    checkpoint: str,
    terrain_config: TerrainExperimentConfig,
    num_trials: int,
    include_stochastic: bool = False,
    output_csv: str | None = None,
) -> Dict[str, Dict[str, float]]:
    """批量运行地形与扰动验证 benchmark。"""

    trial_records: List[Dict[str, Any]] = []
    mode_specs = _build_mode_specs(checkpoint=checkpoint, include_stochastic=include_stochastic)

    for mode_name, mode_kwargs in mode_specs:
        for trial_id in range(1, max(1, int(num_trials)) + 1):
            summary = _run_single_trial(
                mode_name=mode_name,
                terrain_config=terrain_config,
                mode_kwargs=mode_kwargs,
            )
            trial_records.append(
                {
                    "trial_id": trial_id,
                    "mode": mode_name,
                    "terrain_type": terrain_config.terrain_type,
                    "slope_deg": float(terrain_config.slope_deg),
                    "stair_height": float(terrain_config.stair_height),
                    "rough_height": float(terrain_config.rough_height),
                    "inject_push_disturbance": bool(terrain_config.inject_push_disturbance),
                    "survival_steps": int(summary["survival_steps"]),
                    "forward_distance": float(summary["forward_distance"]),
                    "final_height": float(summary["final_height"]),
                    "max_abs_pitch_deg": float(summary["max_abs_pitch_deg"]),
                    "max_abs_roll_deg": float(summary["max_abs_roll_deg"]),
                    "terminated_reason": str(summary["terminated_reason"]),
                    "recovery_success": bool(summary.get("recovery_success", False)),
                    "recovery_steps": int(summary.get("recovery_steps", -1)),
                }
            )

    if output_csv:
        write_trial_records_csv(trial_records=trial_records, output_csv=output_csv)

    aggregated = aggregate_trial_records(trial_records)
    print_benchmark_summary(aggregated)
    return aggregated


def _build_mode_specs(checkpoint: str, include_stochastic: bool) -> List[Tuple[str, Dict[str, Any]]]:
    """构建 benchmark 模式列表。"""

    mode_specs: List[Tuple[str, Dict[str, Any]]] = [
        ("pure_mpc", {"checkpoint": None, "deterministic": True}),
        ("residual_deterministic", {"checkpoint": checkpoint, "deterministic": True}),
    ]
    if include_stochastic:
        mode_specs.append(
            ("residual_stochastic", {"checkpoint": checkpoint, "deterministic": False})
        )
    return mode_specs


def _run_single_trial(
    mode_name: str,
    terrain_config: TerrainExperimentConfig,
    mode_kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    """运行单次 trial。"""

    if mode_name == "pure_mpc":
        return evaluate_pure_mpc_terrain_case(
            terrain_config=terrain_config,
            max_steps=terrain_config.max_steps,
        )

    return evaluate_residual_terrain_case(
        terrain_config=terrain_config,
        max_steps=terrain_config.max_steps,
        checkpoint=mode_kwargs["checkpoint"],
        deterministic=bool(mode_kwargs["deterministic"]),
    )


def aggregate_trial_records(trial_records: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """按模式聚合 benchmark 结果。"""

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for record in trial_records:
        grouped.setdefault(str(record["mode"]), []).append(record)

    aggregated: Dict[str, Dict[str, float]] = {}
    for mode_name, records in grouped.items():
        success_count = sum(1 for record in records if bool(record["recovery_success"]))
        recovery_values = [
            float(record["recovery_steps"])
            for record in records
            if int(record["recovery_steps"]) >= 0
        ]

        aggregated[mode_name] = {
            "mean_survival_steps": _mean(float(record["survival_steps"]) for record in records),
            "mean_forward_distance": _mean(float(record["forward_distance"]) for record in records),
            "mean_final_height": _mean(float(record["final_height"]) for record in records),
            "mean_max_abs_pitch_deg": _mean(float(record["max_abs_pitch_deg"]) for record in records),
            "mean_max_abs_roll_deg": _mean(float(record["max_abs_roll_deg"]) for record in records),
            "recovery_success_rate": float(success_count) / float(len(records)),
            "mean_recovery_steps": _mean(recovery_values) if recovery_values else -1.0,
        }

    return aggregated


def write_trial_records_csv(trial_records: List[Dict[str, Any]], output_csv: str | Path) -> Path:
    """把每次 trial 的记录保存为 CSV。"""

    resolved_path = Path(output_csv)
    if not resolved_path.is_absolute():
        resolved_path = PROJECT_ROOT / resolved_path
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "trial_id",
        "mode",
        "terrain_type",
        "slope_deg",
        "stair_height",
        "rough_height",
        "inject_push_disturbance",
        "survival_steps",
        "forward_distance",
        "final_height",
        "max_abs_pitch_deg",
        "max_abs_roll_deg",
        "terminated_reason",
        "recovery_success",
        "recovery_steps",
    ]

    with resolved_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for record in trial_records:
            writer.writerow(record)

    print(f"trial records saved to: {resolved_path}")
    return resolved_path


def print_benchmark_summary(aggregated: Dict[str, Dict[str, float]]) -> None:
    """打印聚合后的 benchmark 结果。"""

    print("Terrain Disturbance Benchmark Summary:")
    for mode_name in ("pure_mpc", "residual_deterministic", "residual_stochastic"):
        if mode_name not in aggregated:
            continue
        stats = aggregated[mode_name]
        print(f"  mode: {mode_name}")
        print(f"    mean_survival_steps: {stats['mean_survival_steps']:.4f}")
        print(f"    mean_forward_distance: {stats['mean_forward_distance']:.6f}")
        print(f"    mean_final_height: {stats['mean_final_height']:.6f}")
        print(f"    mean_max_abs_pitch_deg: {stats['mean_max_abs_pitch_deg']:.4f}")
        print(f"    mean_max_abs_roll_deg: {stats['mean_max_abs_roll_deg']:.4f}")
        print(f"    recovery_success_rate: {stats['recovery_success_rate']:.4f}")
        print(f"    mean_recovery_steps: {stats['mean_recovery_steps']:.4f}")


def _mean(values: Iterable[float]) -> float:
    """计算标量均值。"""

    values_list = list(values)
    if not values_list:
        return 0.0
    return float(sum(values_list) / len(values_list))


def _parse_args() -> argparse.Namespace:
    """构建命令行参数。"""

    parser = argparse.ArgumentParser(description="地形与扰动验证多地形 + 扰动统一 benchmark 脚本。")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="residual 模式使用的 checkpoint 路径。",
    )
    parser.add_argument("--num-trials", type=int, default=5, help="每组重复试验次数。")
    parser.add_argument(
        "--terrain",
        type=str,
        choices=("flat", "slope", "stairs", "rough"),
        required=True,
        help="地形类型。",
    )
    parser.add_argument("--slope-deg", type=float, default=0.0, help="坡地角度。")
    parser.add_argument("--stair-height", type=float, default=0.0, help="台阶高度。")
    parser.add_argument("--stair-count", type=int, default=0, help="台阶数量。")
    parser.add_argument("--rough-height", type=float, default=0.0, help="粗糙地形高度幅值。")
    parser.add_argument("--push-force-x", type=float, default=0.0, help="x 方向扰动力。")
    parser.add_argument("--push-start-step", type=int, default=120, help="扰动开始施加的控制步。")
    parser.add_argument(
        "--push-duration-steps",
        type=int,
        default=1,
        help="扰动持续的控制步数。",
    )
    parser.add_argument("--max-steps", type=int, default=200, help="单个 episode 最大控制步数。")
    parser.add_argument(
        "--include-stochastic",
        action="store_true",
        help="是否把 residual_stochastic 也纳入 benchmark。",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=None,
        help="若提供，则把每次 trial 记录保存为 CSV。",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    terrain_config = build_terrain_config_from_args(args)
    run_terrain_benchmark(
        checkpoint=args.checkpoint,
        terrain_config=terrain_config,
        num_trials=args.num_trials,
        include_stochastic=args.include_stochastic,
        output_csv=args.output_csv,
    )

    # Windows PowerShell 使用示例：
    # 平地 + 扰动
    # python terrain_disturbance_validation/run_terrain_benchmark.py --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt --num-trials 5 --terrain flat --push-force-x 35 --push-start-step 120 --push-duration-steps 1 --include-stochastic --output-csv terrain_disturbance_validation/results_flat_push.csv
    #
    # 斜坡无扰动
    # python terrain_disturbance_validation/run_terrain_benchmark.py --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt --num-trials 5 --terrain slope --slope-deg 5 --max-steps 200 --output-csv terrain_disturbance_validation/results_slope.csv
    #
    # 台阶无扰动
    # python terrain_disturbance_validation/run_terrain_benchmark.py --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt --num-trials 5 --terrain stairs --stair-height 0.05 --stair-count 4 --max-steps 200 --output-csv terrain_disturbance_validation/results_stairs.csv
    #
    # 粗糙地面 + 扰动
    # python terrain_disturbance_validation/run_terrain_benchmark.py --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt --num-trials 5 --terrain rough --rough-height 0.02 --push-force-x 35 --push-start-step 120 --push-duration-steps 1 --include-stochastic --output-csv terrain_disturbance_validation/results_rough_push.csv


__all__ = [
    "build_terrain_config_from_args",
    "run_terrain_benchmark",
    "aggregate_trial_records",
    "write_trial_records_csv",
]
