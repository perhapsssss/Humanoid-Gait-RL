"""回放行为克隆 BC policy。

注意：
- BC policy 预测的是 expert joint targets；
- 它不是 residual action；
- 因此这里不会调用 `env.step(residual_action)`，
  而是直接把 BC 预测的 8 个关键关节目标下发到环境中。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pybullet as p
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from mpc_guided_bc_ppo.observation_builder import build_observation
    from mpc_guided_bc_ppo.residual_config import create_default_residual_config
    from mpc_guided_bc_ppo.residual_env import ResidualMPCEnv
    from mpc_guided_bc_ppo.train_bc_policy import BCPolicy
    from mpc_guided_bc_ppo.train_residual_ppo import build_episode_summary, read_env_base_state
except ImportError:
    from observation_builder import build_observation
    from residual_config import create_default_residual_config
    from residual_env import ResidualMPCEnv
    from train_bc_policy import BCPolicy
    from train_residual_ppo import build_episode_summary, read_env_base_state


def load_bc_checkpoint(checkpoint_path: str | Path) -> Dict[str, Any]:
    resolved_path = Path(checkpoint_path)
    if not resolved_path.is_absolute():
        resolved_path = PROJECT_ROOT / resolved_path
    if not resolved_path.exists():
        raise FileNotFoundError(f"未找到 BC checkpoint: {resolved_path}")

    checkpoint = torch.load(resolved_path, map_location="cpu")
    if "model_state_dict" not in checkpoint:
        raise KeyError("BC checkpoint 中缺少 `model_state_dict`。")
    checkpoint["resolved_path"] = str(resolved_path)
    return checkpoint


def build_bc_policy_from_checkpoint(checkpoint: Dict[str, Any]) -> BCPolicy:
    training_config = checkpoint.get("training_config", {})
    obs_dim = int(training_config["obs_dim"])
    action_dim = int(training_config["action_dim"])
    hidden_sizes = tuple(training_config.get("hidden_sizes", (128, 128)))

    policy = BCPolicy(obs_dim=obs_dim, action_dim=action_dim, hidden_sizes=hidden_sizes)
    policy.load_state_dict(checkpoint["model_state_dict"])
    policy.eval()
    return policy


def run_bc_policy(
    checkpoint_path: str | Path,
    render: bool = False,
    max_steps: Optional[int] = None,
) -> Dict[str, Any]:
    checkpoint = load_bc_checkpoint(checkpoint_path)
    training_config = checkpoint.get("training_config", {})
    joint_names = tuple(
        training_config.get(
            "joint_names",
            create_default_residual_config().action.controlled_joints,
        )
    )

    policy = build_bc_policy_from_checkpoint(checkpoint)
    residual_cfg = create_default_residual_config()
    residual_cfg.observation.use_terrain_slope = False
    env = ResidualMPCEnv(
        render=render,
        max_steps=residual_cfg.env.max_steps if max_steps is None else int(max_steps),
        target_vx=residual_cfg.env.target_vx,
        residual_config=residual_cfg,
    )

    try:
        observation, _ = env.reset()
        initial_base_x = float(env.base_x_origin)
        max_abs_pitch_deg = 0.0
        max_abs_roll_deg = 0.0

        while not env.last_done:
            predicted_targets = predict_expert_targets(policy, observation, joint_names)
            done, next_observation = step_with_bc_targets(env, predicted_targets, joint_names)
            observation = next_observation

            post_state = read_env_base_state(env)
            post_pitch_deg = float(np.degrees(float(post_state["pitch"])))
            post_roll_deg = float(np.degrees(float(post_state["roll"])))
            max_abs_pitch_deg = max(max_abs_pitch_deg, abs(post_pitch_deg))
            max_abs_roll_deg = max(max_abs_roll_deg, abs(post_roll_deg))

            if done:
                break

        final_state = read_env_base_state(env)
        summary = build_episode_summary(
            initial_base_x=initial_base_x,
            total_reward=0.0,
            survival_steps=env.step_count,
            terminated_reason=str(env.last_terminated_reason),
            final_base_state=final_state,
            max_abs_pitch_deg=max_abs_pitch_deg,
            max_abs_roll_deg=max_abs_roll_deg,
        )
        summary.update(
            {
                "checkpoint_path": checkpoint["resolved_path"],
                "policy_type": "bc_expert_joint_target_policy",
                "joint_names": joint_names,
            }
        )
        print_summary("BC Policy Summary:", summary)
        return summary
    finally:
        env.close()


def predict_expert_targets(
    policy: BCPolicy,
    observation: np.ndarray,
    joint_names: Sequence[str],
) -> Dict[str, float]:
    with torch.no_grad():
        obs_tensor = torch.as_tensor(np.asarray(observation, dtype=np.float32), dtype=torch.float32).unsqueeze(0)
        prediction = policy(obs_tensor).squeeze(0).cpu().numpy().astype(np.float32)
    return {
        joint_name: float(prediction[index])
        for index, joint_name in enumerate(joint_names)
    }


def step_with_bc_targets(
    env: ResidualMPCEnv,
    predicted_targets: Dict[str, float],
    joint_names: Sequence[str],
) -> Tuple[bool, np.ndarray]:
    env._apply_joint_targets(predicted_targets)

    for _ in range(env._substeps_per_control()):
        p.stepSimulation(physicsClientId=env.episode.client_id)
        if env.render:
            time.sleep(env.baseline_cfg.gait.sim_dt)

    post_state = env._read_base_state()
    terminated_reason = env._check_termination(post_state)
    done = terminated_reason != "running"

    env.prev_applied_residual_action = {joint_name: 0.0 for joint_name in env.action_spec.joint_names}
    env.last_teacher_targets = {joint_name: 0.0 for joint_name in env.action_spec.joint_names}
    env.last_final_targets = {
        joint_name: float(predicted_targets.get(joint_name, 0.0))
        for joint_name in env.action_spec.joint_names
    }
    env.step_count += 1
    env.last_done = done
    env.last_terminated_reason = terminated_reason

    next_observation = build_bc_observation(env, joint_names)
    return done, next_observation


def build_bc_observation(env: ResidualMPCEnv, joint_names: Sequence[str]) -> np.ndarray:
    base_state = env._read_base_state()
    sim_time = env.step_count * env.baseline_cfg.gait.control_dt
    teacher_state = env._compute_teacher_chain(sim_time=sim_time, base_state=base_state)
    joint_positions, joint_velocities = env._read_control_joint_states()

    return build_observation(
        base_pos=base_state["base_pos"],
        base_lin_vel=base_state["base_lin_vel"],
        base_ang_vel=base_state["base_ang_vel"],
        roll=float(base_state["roll"]),
        pitch=float(base_state["pitch"]),
        joint_positions=joint_positions,
        joint_velocities=joint_velocities,
        support_leg=teacher_state["gait_state"].support_leg,
        is_double_support=teacher_state["gait_state"].is_double_support,
        phase=teacher_state["gait_state"].phase,
        support_blend=teacher_state["gait_state"].support_blend,
        com_x_ref=float(teacher_state["preview_output"].com_x_ref),
        com_vx_ref=float(teacher_state["preview_output"].com_vx_ref),
        zmp_x_cmd=float(teacher_state["preview_output"].zmp_x_cmd),
        pelvis_x_cmd=float(env.pelvis_x_cmd),
        pelvis_z_cmd=float(env.pelvis_z_cmd),
        left_foot_target=(
            teacher_state["feet_targets"].left.x,
            teacher_state["feet_targets"].left.y,
            teacher_state["feet_targets"].left.z,
        ),
        right_foot_target=(
            teacher_state["feet_targets"].right.x,
            teacher_state["feet_targets"].right.y,
            teacher_state["feet_targets"].right.z,
        ),
        mpc_joint_targets=teacher_state["stabilized_targets"],
        nominal_roll=0.0,
        nominal_pitch=0.0,
        slope_deg=float(env.terrain_slope_deg),
        observation_config=env.residual_cfg.observation,
        controlled_joints=joint_names,
    )


def print_summary(title: str, summary: Dict[str, Any]) -> None:
    print(title)
    for key in (
        "checkpoint_path",
        "policy_type",
        "survival_steps",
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
    parser = argparse.ArgumentParser(description="回放行为克隆 BC policy。")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="mpc_guided_bc_ppo/checkpoints/bc_policy.pt",
        help="BC checkpoint 路径。",
    )
    parser.add_argument("--render", action="store_true", help="使用 PyBullet GUI 回放策略。")
    parser.add_argument("--max-steps", type=int, default=None, help="单个 episode 的最大控制步数。")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_bc_policy(
        checkpoint_path=args.checkpoint,
        render=args.render,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()


__all__ = [
    "build_bc_policy_from_checkpoint",
    "run_bc_policy",
]
