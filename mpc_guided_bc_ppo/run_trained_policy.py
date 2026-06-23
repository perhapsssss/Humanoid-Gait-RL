"""加载训练好的 residual PPO 策略，并在 PyBullet 中回放。

本文件的定位：
1. 加载 `train_residual_ppo.py` 保存的 checkpoint。
2. 重建 ActorCritic 网络。
3. 在 `ResidualMPCEnv` 中回放一个 episode。
4. 支持 PyBullet GUI，可用于可视化“当前训练好的策略”。

说明：
- 这里回放的是 MPC-guided residual PPO 策略。
- 它不是纯 PPO gait learning 的独立行走器。
- 最终控制形式仍然是：
  `q_final = q_mpc_stabilized + delta_q_rl`
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from mpc_guided_bc_ppo.residual_config import (
        ResidualActionConfig,
        ResidualConfig,
        ResidualEnvConfig,
        ResidualObservationConfig,
        ResidualRewardConfig,
        TrainingConfig,
        create_default_residual_config,
    )
    from mpc_guided_bc_ppo.residual_env import ResidualMPCEnv
    from mpc_guided_bc_ppo.train_residual_ppo import ActorCritic, evaluate_policy_once
except ImportError:
    from residual_config import (
        ResidualActionConfig,
        ResidualConfig,
        ResidualEnvConfig,
        ResidualObservationConfig,
        ResidualRewardConfig,
        TrainingConfig,
        create_default_residual_config,
    )
    from residual_env import ResidualMPCEnv
    from train_residual_ppo import ActorCritic, evaluate_policy_once


def load_checkpoint(checkpoint_path: str | Path) -> Dict[str, Any]:
    """加载 PPO checkpoint。"""

    resolved_path = Path(checkpoint_path)
    if not resolved_path.is_absolute():
        resolved_path = PROJECT_ROOT / resolved_path
    if not resolved_path.exists():
        raise FileNotFoundError(f"未找到 checkpoint 文件：{resolved_path}")

    checkpoint = torch.load(resolved_path, map_location="cpu")
    if "model_state_dict" not in checkpoint:
        raise KeyError("checkpoint 中缺少 `model_state_dict`。")
    if "training_config" not in checkpoint:
        raise KeyError("checkpoint 中缺少 `training_config`。")

    checkpoint["resolved_path"] = str(resolved_path)
    return checkpoint


def print_checkpoint_metadata(checkpoint: Dict[str, Any]) -> None:
    """打印 checkpoint 中附带的保存类型和评估摘要。"""

    save_type = checkpoint.get("save_type")
    evaluation_summary = checkpoint.get("evaluation_summary")

    if save_type is None and evaluation_summary is None:
        return

    print("Checkpoint Metadata:")
    if save_type is not None:
        print(f"  checkpoint type: {save_type}")
    if evaluation_summary is not None:
        print("  stored evaluation summary:")
        if isinstance(evaluation_summary, dict):
            for key, value in evaluation_summary.items():
                print(f"    {key}: {value}")
        else:
            print(f"    {evaluation_summary}")


def build_residual_config_from_checkpoint(training_config: Dict[str, Any]) -> ResidualConfig:
    """从 checkpoint 中恢复 residual 配置。

    如果 checkpoint 中没有完整配置，则回退到当前默认配置。
    """

    default_cfg = create_default_residual_config()
    residual_cfg_dict = training_config.get("residual_config")
    if not isinstance(residual_cfg_dict, dict):
        return default_cfg

    action_dict = residual_cfg_dict.get("action", {})
    observation_dict = residual_cfg_dict.get("observation", {})
    reward_dict = residual_cfg_dict.get("reward", {})
    training_dict = residual_cfg_dict.get("training", {})
    env_dict = residual_cfg_dict.get("env", {})

    return ResidualConfig(
        action=ResidualActionConfig(
            controlled_joints=tuple(action_dict.get("controlled_joints", default_cfg.action.controlled_joints)),
            action_limit_roll=float(action_dict.get("action_limit_roll", default_cfg.action.action_limit_roll)),
            action_limit_pitch=float(action_dict.get("action_limit_pitch", default_cfg.action.action_limit_pitch)),
            action_smoothing_alpha=float(
                action_dict.get("action_smoothing_alpha", default_cfg.action.action_smoothing_alpha)
            ),
        ),
        observation=ResidualObservationConfig(
            use_joint_pos=bool(observation_dict.get("use_joint_pos", default_cfg.observation.use_joint_pos)),
            use_joint_vel=bool(observation_dict.get("use_joint_vel", default_cfg.observation.use_joint_vel)),
            use_base_orientation=bool(
                observation_dict.get("use_base_orientation", default_cfg.observation.use_base_orientation)
            ),
            use_base_velocity=bool(
                observation_dict.get("use_base_velocity", default_cfg.observation.use_base_velocity)
            ),
            use_mpc_reference=bool(
                observation_dict.get("use_mpc_reference", default_cfg.observation.use_mpc_reference)
            ),
            use_tracking_error=bool(
                observation_dict.get("use_tracking_error", default_cfg.observation.use_tracking_error)
            ),
            use_terrain_slope=bool(
                observation_dict.get("use_terrain_slope", default_cfg.observation.use_terrain_slope)
            ),
        ),
        reward=ResidualRewardConfig(
            alive_bonus=float(reward_dict.get("alive_bonus", default_cfg.reward.alive_bonus)),
            com_tracking_weight=float(
                reward_dict.get("com_tracking_weight", default_cfg.reward.com_tracking_weight)
            ),
            velocity_tracking_weight=float(
                reward_dict.get("velocity_tracking_weight", default_cfg.reward.velocity_tracking_weight)
            ),
            roll_stability_weight=float(
                reward_dict.get("roll_stability_weight", default_cfg.reward.roll_stability_weight)
            ),
            pitch_stability_weight=float(
                reward_dict.get("pitch_stability_weight", default_cfg.reward.pitch_stability_weight)
            ),
            action_penalty_weight=float(
                reward_dict.get("action_penalty_weight", default_cfg.reward.action_penalty_weight)
            ),
            action_smoothness_weight=float(
                reward_dict.get("action_smoothness_weight", default_cfg.reward.action_smoothness_weight)
            ),
            fall_penalty=float(reward_dict.get("fall_penalty", default_cfg.reward.fall_penalty)),
            slope_progress_weight=float(
                reward_dict.get("slope_progress_weight", default_cfg.reward.slope_progress_weight)
            ),
            slope_pitch_alignment_weight=float(
                reward_dict.get(
                    "slope_pitch_alignment_weight",
                    default_cfg.reward.slope_pitch_alignment_weight,
                )
            ),
            slope_pitch_reference_gain=float(
                reward_dict.get("slope_pitch_reference_gain", default_cfg.reward.slope_pitch_reference_gain)
            ),
            slope_pitch_reference_max_deg=float(
                reward_dict.get(
                    "slope_pitch_reference_max_deg",
                    default_cfg.reward.slope_pitch_reference_max_deg,
                )
            ),
        ),
        training=TrainingConfig(
            total_timesteps=int(training_dict.get("total_timesteps", default_cfg.training.total_timesteps)),
            learning_rate=float(training_dict.get("learning_rate", default_cfg.training.learning_rate)),
            gamma=float(training_dict.get("gamma", default_cfg.training.gamma)),
            gae_lambda=float(training_dict.get("gae_lambda", default_cfg.training.gae_lambda)),
            clip_range=float(training_dict.get("clip_range", default_cfg.training.clip_range)),
            batch_size=int(training_dict.get("batch_size", default_cfg.training.batch_size)),
            n_steps=int(training_dict.get("n_steps", default_cfg.training.n_steps)),
            entropy_coef=float(training_dict.get("entropy_coef", default_cfg.training.entropy_coef)),
        ),
        env=ResidualEnvConfig(
            render=bool(env_dict.get("render", default_cfg.env.render)),
            max_steps=int(env_dict.get("max_steps", default_cfg.env.max_steps)),
            target_vx=float(env_dict.get("target_vx", default_cfg.env.target_vx)),
            zero_action_baseline_check=bool(
                env_dict.get("zero_action_baseline_check", default_cfg.env.zero_action_baseline_check)
            ),
            inject_push_disturbance=bool(
                env_dict.get("inject_push_disturbance", default_cfg.env.inject_push_disturbance)
            ),
            push_force_x=float(env_dict.get("push_force_x", default_cfg.env.push_force_x)),
            push_force_y=float(env_dict.get("push_force_y", default_cfg.env.push_force_y)),
            push_force_z=float(env_dict.get("push_force_z", default_cfg.env.push_force_z)),
            push_start_step=int(env_dict.get("push_start_step", default_cfg.env.push_start_step)),
            push_duration_steps=int(env_dict.get("push_duration_steps", default_cfg.env.push_duration_steps)),
            push_repeat_interval=int(env_dict.get("push_repeat_interval", default_cfg.env.push_repeat_interval)),
            push_body_frame=bool(env_dict.get("push_body_frame", default_cfg.env.push_body_frame)),
        ),
    )


def apply_replay_disturbance_overrides(
    residual_cfg: ResidualConfig,
    push_force_x: Optional[float],
    push_force_y: Optional[float],
    push_start_step: Optional[int],
    push_duration_steps: Optional[int],
) -> None:
    """按命令行参数覆盖回放时的扰动配置。"""

    disturbance_requested = any(
        value is not None
        for value in (push_force_x, push_force_y, push_start_step, push_duration_steps)
    )
    if not disturbance_requested:
        return

    residual_cfg.env.inject_push_disturbance = True
    if push_force_x is not None:
        residual_cfg.env.push_force_x = float(push_force_x)
    if push_force_y is not None:
        residual_cfg.env.push_force_y = float(push_force_y)
    if push_start_step is not None:
        residual_cfg.env.push_start_step = int(push_start_step)
    if push_duration_steps is not None:
        residual_cfg.env.push_duration_steps = int(push_duration_steps)
    residual_cfg.env.push_repeat_interval = 0


def build_policy_from_checkpoint(checkpoint: Dict[str, Any]) -> ActorCritic:
    """根据 checkpoint 重建并加载策略网络。"""

    training_config = checkpoint["training_config"]
    obs_dim = int(training_config["obs_dim"])
    action_dim = int(training_config["action_dim"])

    policy = ActorCritic(obs_dim=obs_dim, action_dim=action_dim)
    policy.load_state_dict(checkpoint["model_state_dict"])
    policy.eval()
    return policy


def run_trained_policy(
    checkpoint_path: str | Path,
    render: bool = False,
    max_steps: Optional[int] = None,
    deterministic: bool = True,
    push_force_x: Optional[float] = None,
    push_force_y: Optional[float] = None,
    push_start_step: Optional[int] = None,
    push_duration_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """运行训练好的 residual PPO 策略，并返回回放 summary。"""

    checkpoint = load_checkpoint(checkpoint_path)
    print_checkpoint_metadata(checkpoint)
    residual_cfg = build_residual_config_from_checkpoint(checkpoint["training_config"])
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

    print_summary("Trained Policy Summary:", summary)
    return summary


def print_summary(title: str, summary: Dict[str, Any]) -> None:
    """打印回放 summary。"""

    print(title)
    for key in (
        "checkpoint_path",
        "deterministic",
        "inject_push_disturbance",
        "push_force_x",
        "push_force_y",
        "push_start_step",
        "push_duration_steps",
        "survival_steps",
        "episode_reward",
        "forward_distance",
        "final_x",
        "final_height",
        "final_pitch_deg",
        "final_roll_deg",
        "max_abs_pitch_deg",
        "max_abs_roll_deg",
        "terminated_reason",
    ):
        print(f"  {key}: {summary[key]}")


def _parse_args() -> argparse.Namespace:
    """构建命令行参数。"""

    parser = argparse.ArgumentParser(description="加载 residual PPO checkpoint，并在 PyBullet 中回放。")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="mpc_guided_bc_ppo/checkpoints/residual_ppo_latest.pt",
        help="checkpoint 路径。",
    )
    parser.add_argument("--render", action="store_true", help="使用 PyBullet GUI 回放策略。")
    parser.add_argument("--max-steps", type=int, default=None, help="单个 episode 的最大控制步数。")
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="使用随机采样动作回放；默认使用确定性动作。",
    )
    parser.add_argument("--push-force-x", type=float, default=None, help="回放时沿 x 方向施加的扰动力。")
    parser.add_argument("--push-force-y", type=float, default=None, help="回放时沿 y 方向施加的扰动力。")
    parser.add_argument("--push-start-step", type=int, default=None, help="回放时首次施加扰动的控制步。")
    parser.add_argument(
        "--push-duration-steps",
        type=int,
        default=None,
        help="回放时单次扰动持续的控制步数。",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_trained_policy(
        checkpoint_path=args.checkpoint,
        render=args.render,
        max_steps=args.max_steps,
        deterministic=not args.stochastic,
        push_force_x=args.push_force_x,
        push_force_y=args.push_force_y,
        push_start_step=args.push_start_step,
        push_duration_steps=args.push_duration_steps,
    )

    # 如何运行：
    #   python mpc_guided_bc_ppo/run_trained_policy.py --checkpoint mpc_guided_bc_ppo/checkpoints/residual_ppo_latest.pt
    #   python mpc_guided_bc_ppo/run_trained_policy.py --checkpoint mpc_guided_bc_ppo/checkpoints/residual_ppo_smoketest.pt --render
    #   python mpc_guided_bc_ppo/run_trained_policy.py --checkpoint mpc_guided_bc_ppo/checkpoints/residual_ppo_run1.pt --max-steps 200
    #   python mpc_guided_bc_ppo/run_trained_policy.py --checkpoint mpc_guided_bc_ppo/checkpoints/residual_ppo_run1.pt --stochastic
