"""加载 BC 初始化后 PPO 微调得到的策略，并在环境中回放。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from mpc_guided_bc_ppo.run_trained_policy import (
        apply_replay_disturbance_overrides,
        build_residual_config_from_checkpoint,
        load_checkpoint,
        print_checkpoint_metadata,
        print_summary,
    )
    from mpc_guided_bc_ppo.train_bc_ppo_finetune import train_bc_ppo_finetune
    from mpc_guided_bc_ppo.train_residual_ppo import ActorCritic, evaluate_policy_once
except ImportError:
    from run_trained_policy import (
        apply_replay_disturbance_overrides,
        build_residual_config_from_checkpoint,
        load_checkpoint,
        print_checkpoint_metadata,
        print_summary,
    )
    from train_bc_ppo_finetune import train_bc_ppo_finetune
    from train_residual_ppo import ActorCritic, evaluate_policy_once

import torch


def build_policy_from_checkpoint(checkpoint: Dict[str, Any]) -> ActorCritic:
    """根据 fine-tune checkpoint 重建策略网络。"""

    training_config = checkpoint["training_config"]
    obs_dim = int(training_config["obs_dim"])
    action_dim = int(training_config["action_dim"])

    policy = ActorCritic(obs_dim=obs_dim, action_dim=action_dim)
    policy.load_state_dict(checkpoint["model_state_dict"])
    policy.eval()
    return policy


def run_bc_ppo_policy(
    checkpoint_path: str | Path,
    render: bool = False,
    max_steps: Optional[int] = None,
    deterministic: bool = True,
    push_force_x: Optional[float] = None,
    push_force_y: Optional[float] = None,
    push_start_step: Optional[int] = None,
    push_duration_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """回放 BC warm start + PPO fine-tune 后的策略。"""

    checkpoint = load_checkpoint(checkpoint_path)
    print_checkpoint_metadata(checkpoint)

    training_config = checkpoint.get("training_config", {})
    bc_initialization = training_config.get("bc_initialization")
    if bc_initialization is not None:
        print("BC Initialization Metadata:")
        for key, value in bc_initialization.items():
            print(f"  {key}: {value}")

    residual_cfg = build_residual_config_from_checkpoint(training_config)
    residual_cfg.observation.use_terrain_slope = False
    apply_replay_disturbance_overrides(
        residual_cfg=residual_cfg,
        push_force_x=push_force_x,
        push_force_y=push_force_y,
        push_start_step=push_start_step,
        push_duration_steps=push_duration_steps,
    )

    policy = build_policy_from_checkpoint(checkpoint)
    core_summary = evaluate_policy_once(
        policy=policy,
        residual_config=residual_cfg,
        max_steps=max_steps if max_steps is not None else residual_cfg.env.max_steps,
        deterministic=deterministic,
        render=render,
    )

    summary = {
        "checkpoint_path": checkpoint["resolved_path"],
        "deterministic": str(bool(deterministic)),
        "inject_push_disturbance": bool(residual_cfg.env.inject_push_disturbance),
        "push_force_x": float(residual_cfg.env.push_force_x),
        "push_force_y": float(residual_cfg.env.push_force_y),
        "push_start_step": int(residual_cfg.env.push_start_step),
        "push_duration_steps": int(residual_cfg.env.push_duration_steps),
        **core_summary,
    }
    print_summary("BC-PPO Policy Summary:", summary)
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="回放 BC 初始化后 PPO 微调得到的策略。")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="mpc_guided_bc_ppo/checkpoints/bc_ppo_finetune_last.pt",
        help="fine-tune checkpoint 路径。",
    )
    parser.add_argument("--render", action="store_true", help="使用 PyBullet GUI 回放策略。")
    parser.add_argument("--max-steps", type=int, default=None, help="单个 episode 的最大控制步数。")
    parser.add_argument("--stochastic", action="store_true", help="使用随机采样动作回放。")
    parser.add_argument("--push-force-x", type=float, default=None, help="回放时沿 x 方向施加扰动力。")
    parser.add_argument("--push-force-y", type=float, default=None, help="回放时沿 y 方向施加扰动力。")
    parser.add_argument("--push-start-step", type=int, default=None, help="回放时首次施加扰动的控制步。")
    parser.add_argument("--push-duration-steps", type=int, default=None, help="回放时单次扰动持续步数。")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_bc_ppo_policy(
        checkpoint_path=args.checkpoint,
        render=args.render,
        max_steps=args.max_steps,
        deterministic=not args.stochastic,
        push_force_x=args.push_force_x,
        push_force_y=args.push_force_y,
        push_start_step=args.push_start_step,
        push_duration_steps=args.push_duration_steps,
    )


if __name__ == "__main__":
    main()


__all__ = [
    "build_policy_from_checkpoint",
    "run_bc_ppo_policy",
]
