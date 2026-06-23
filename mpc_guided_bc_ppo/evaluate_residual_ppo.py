"""第三阶段 residual RL 环境评估脚本。

本文件当前不依赖任何训练结果文件，只做两类环境正确性验证：
1. 零残差一致性测试：action 始终为 0，检查其行为是否接近 pure MPC baseline。
2. 随机残差测试：action 为小随机值，检查系统是否明显更差或更容易失稳。
"""

from __future__ import annotations

import argparse
import io
import sys
from contextlib import redirect_stdout
from math import inf
from pathlib import Path
from typing import Dict, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from mpc_guided_bc_ppo.residual_config import create_default_residual_config
    from mpc_guided_bc_ppo.residual_env import ResidualMPCEnv
    from pure_mpc_baseline.pybullet_runner import read_base_state
    from pure_mpc_baseline.test_mpc_walk import run_walk
except ImportError:
    from residual_config import create_default_residual_config
    from residual_env import ResidualMPCEnv
    from pure_mpc_baseline.pybullet_runner import read_base_state
    from pure_mpc_baseline.test_mpc_walk import run_walk


def evaluate_zero_residual(
    render: bool = False,
    max_steps: Optional[int] = None,
    target_vx: Optional[float] = None,
) -> Dict[str, float | str]:
    """运行一个零残差 episode，验证 residual 环境是否接近 pure MPC baseline。"""

    env = ResidualMPCEnv(render=render, max_steps=max_steps, target_vx=target_vx)
    try:
        env.reset()
        initial_base_x = float(env.base_x_origin)
        max_abs_pitch_deg = 0.0
        max_abs_roll_deg = 0.0
        last_info: Dict[str, object] = {"terminated_reason": "not_started"}

        while True:
            zero_action = np.zeros(env.action_dim, dtype=np.float32)
            _, _, done, info = env.step(zero_action)
            last_info = info
            max_abs_pitch_deg = max(max_abs_pitch_deg, abs(float(info.get("pitch_deg", 0.0))))
            max_abs_roll_deg = max(max_abs_roll_deg, abs(float(info.get("roll_deg", 0.0))))
            if done:
                break

        final_state = read_base_state(env.episode.robot_id)
        return {
            "survival_steps": int(env.step_count),
            "forward_distance": float(final_state["base_pos"][0]) - initial_base_x,
            "final_height": float(final_state["base_pos"][2]),
            "final_pitch_deg": float(last_info.get("pitch_deg", 0.0)),
            "final_roll_deg": float(last_info.get("roll_deg", 0.0)),
            "max_abs_pitch_deg": float(max_abs_pitch_deg),
            "max_abs_roll_deg": float(max_abs_roll_deg),
            "terminated_reason": str(last_info.get("terminated_reason", "unknown")),
        }
    finally:
        env.close()


def evaluate_random_residual(
    render: bool = False,
    max_steps: Optional[int] = None,
    target_vx: Optional[float] = None,
    seed: int = 0,
    random_scale: float = 0.60,
) -> Dict[str, float | str]:
    """运行一个小随机残差 episode，检查系统是否更差或更容易失稳。

    `random_scale` 作用在归一化动作空间上：
    - 0.60 表示每一维 raw action 从 [-0.60, 0.60] 采样；
    - 真正叠加到关节上的残差幅值仍受 action_wrapper 中的关节上限约束。
    """

    env = ResidualMPCEnv(render=render, max_steps=max_steps, target_vx=target_vx)
    rng = np.random.default_rng(seed)

    try:
        env.reset()
        initial_base_x = float(env.base_x_origin)
        max_abs_pitch_deg = 0.0
        max_abs_roll_deg = 0.0
        last_info: Dict[str, object] = {"terminated_reason": "not_started"}

        while True:
            raw_action = rng.uniform(
                low=-float(random_scale),
                high=float(random_scale),
                size=env.action_dim,
            ).astype(np.float32)
            _, _, done, info = env.step(raw_action)
            last_info = info
            max_abs_pitch_deg = max(max_abs_pitch_deg, abs(float(info.get("pitch_deg", 0.0))))
            max_abs_roll_deg = max(max_abs_roll_deg, abs(float(info.get("roll_deg", 0.0))))
            if done:
                break

        final_state = read_base_state(env.episode.robot_id)
        return {
            "survival_steps": int(env.step_count),
            "forward_distance": float(final_state["base_pos"][0]) - initial_base_x,
            "final_height": float(final_state["base_pos"][2]),
            "final_pitch_deg": float(last_info.get("pitch_deg", 0.0)),
            "final_roll_deg": float(last_info.get("roll_deg", 0.0)),
            "max_abs_pitch_deg": float(max_abs_pitch_deg),
            "max_abs_roll_deg": float(max_abs_roll_deg),
            "terminated_reason": str(last_info.get("terminated_reason", "unknown")),
        }
    finally:
        env.close()


def evaluate_pure_mpc_baseline(
    max_steps: Optional[int] = None,
    target_vx: Optional[float] = None,
) -> Dict[str, float | str]:
    """运行 pure MPC baseline，用于和零残差结果做对比。

    这里固定 `render=False`，避免在评估脚本里重复打开多个 GUI 窗口。
    同时屏蔽 baseline 内部的默认打印，保持评估输出简洁。
    """

    with io.StringIO() as buffer, redirect_stdout(buffer):
        summary = run_walk(render=False, max_steps=max_steps, target_vx=target_vx)
    return {
        "survival_steps": int(summary["survival_steps"]),
        "forward_distance": float(summary["forward_distance"]),
        "final_height": float(summary["final_height"]),
        "final_pitch_deg": float(summary["final_pitch_deg"]),
        "final_roll_deg": float(summary["final_roll_deg"]),
        "max_abs_pitch_deg": float(summary["max_abs_pitch_deg"]),
        "max_abs_roll_deg": float(summary["max_abs_roll_deg"]),
        "terminated_reason": str(summary["terminated_reason"]),
    }


def print_summary(title: str, summary: Dict[str, float | str]) -> None:
    """按固定字段顺序打印 summary。"""

    print(title)
    for key in (
        "survival_steps",
        "forward_distance",
        "final_height",
        "final_pitch_deg",
        "final_roll_deg",
        "max_abs_pitch_deg",
        "max_abs_roll_deg",
        "terminated_reason",
    ):
        print(f"  {key}: {summary[key]}")


def print_zero_residual_comparison(
    zero_summary: Dict[str, float | str],
    baseline_summary: Dict[str, float | str],
) -> None:
    """打印零残差与 pure MPC baseline 的一致性说明。"""

    survival_ratio = _safe_ratio(
        float(zero_summary["survival_steps"]),
        float(baseline_summary["survival_steps"]),
    )
    distance_gap = abs(float(zero_summary["forward_distance"]) - float(baseline_summary["forward_distance"]))
    pitch_gap = abs(float(zero_summary["max_abs_pitch_deg"]) - float(baseline_summary["max_abs_pitch_deg"]))
    roll_gap = abs(float(zero_summary["max_abs_roll_deg"]) - float(baseline_summary["max_abs_roll_deg"]))

    is_close = (
        survival_ratio >= 0.90
        and distance_gap <= max(0.03, 0.35 * abs(float(baseline_summary["forward_distance"])) + 1.0e-6)
        and pitch_gap <= 5.0
        and roll_gap <= 5.0
    )

    print("\n一致性判断：")
    if is_close:
        print("  零残差结果总体接近 pure MPC baseline，说明 residual 接入位置基本正确。")
    else:
        print("  零残差结果与 pure MPC baseline 存在明显差异，需要继续检查 residual 接入一致性。")

    print(f"  survival_ratio: {survival_ratio:.3f}")
    print(f"  forward_distance_gap: {distance_gap:.6f}")
    print(f"  max_abs_pitch_gap_deg: {pitch_gap:.3f}")
    print(f"  max_abs_roll_gap_deg: {roll_gap:.3f}")


def print_random_residual_comparison(
    zero_summary: Dict[str, float | str],
    random_summary: Dict[str, float | str],
) -> None:
    """打印随机残差是否明显更差。"""

    zero_survival = float(zero_summary["survival_steps"])
    random_survival = float(random_summary["survival_steps"])
    zero_pitch = float(zero_summary["max_abs_pitch_deg"])
    random_pitch = float(random_summary["max_abs_pitch_deg"])
    zero_roll = float(zero_summary["max_abs_roll_deg"])
    random_roll = float(random_summary["max_abs_roll_deg"])

    random_is_worse = (
        random_survival < zero_survival
        or random_pitch > zero_pitch + 2.0
        or random_roll > zero_roll + 2.0
        or (
            str(random_summary["terminated_reason"]) == "fall_detected"
            and str(zero_summary["terminated_reason"]) != "fall_detected"
        )
    )

    print("\n随机残差对比判断：")
    if random_is_worse:
        print("  小随机残差结果明显更差，说明 residual 动作确实会影响系统稳定性。")
    else:
        print("  小随机残差没有明显更差，说明当前 baseline 对小扰动仍较稳，但 residual 通道已接通。")

    print(f"  zero_survival_steps: {int(zero_survival)}")
    print(f"  random_survival_steps: {int(random_survival)}")
    print(f"  zero_max_abs_pitch_deg: {zero_pitch:.3f}")
    print(f"  random_max_abs_pitch_deg: {random_pitch:.3f}")
    print(f"  zero_max_abs_roll_deg: {zero_roll:.3f}")
    print(f"  random_max_abs_roll_deg: {random_roll:.3f}")


def _safe_ratio(numerator: float, denominator: float) -> float:
    """避免除零的比例计算。"""

    if abs(denominator) < 1.0e-9:
        return inf if numerator > 0.0 else 1.0
    return numerator / denominator


def _parse_args() -> argparse.Namespace:
    """构建命令行参数。"""

    parser = argparse.ArgumentParser(description="评估 residual RL 环境的零残差一致性和随机残差稳定性。")
    parser.add_argument("--render", action="store_true", help="使用 PyBullet GUI 运行 residual 环境。")
    parser.add_argument("--max-steps", type=int, default=None, help="单个 episode 的最大控制步数。")
    parser.add_argument("--random", action="store_true", help="额外运行小随机残差测试。")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    residual_cfg = create_default_residual_config()

    zero_summary = evaluate_zero_residual(
        render=args.render,
        max_steps=args.max_steps,
        target_vx=residual_cfg.env.target_vx,
    )
    baseline_summary = evaluate_pure_mpc_baseline(
        max_steps=args.max_steps,
        target_vx=residual_cfg.env.target_vx,
    )

    print_summary("Zero Residual Summary:", zero_summary)
    print_summary("\nPure MPC Baseline Summary:", baseline_summary)
    print_zero_residual_comparison(zero_summary, baseline_summary)

    if args.random:
        random_summary = evaluate_random_residual(
            render=args.render,
            max_steps=args.max_steps,
            target_vx=residual_cfg.env.target_vx,
        )
        print_summary("\nRandom Residual Summary:", random_summary)
        print_random_residual_comparison(zero_summary, random_summary)

    # 如何运行：
    #   python mpc_guided_bc_ppo/evaluate_residual_ppo.py
    #   python mpc_guided_bc_ppo/evaluate_residual_ppo.py --max-steps 200
    #   python mpc_guided_bc_ppo/evaluate_residual_ppo.py --random
    #   python mpc_guided_bc_ppo/evaluate_residual_ppo.py --render --random --max-steps 200

