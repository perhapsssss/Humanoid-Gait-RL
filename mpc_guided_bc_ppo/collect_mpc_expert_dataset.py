"""采集 pure MPC teacher 的 BC 专家数据集。

设计目标：
1. 不修改 `pure_mpc_baseline/*`；
2. 不修改旧分支 `mpc_guided_drl/*`；
3. 复用 `ResidualMPCEnv` 与 `build_observation(...)`；
4. 显式采集 `(observation, expert_action)`，其中 `expert_action`
   是 teacher 当前 8 个关键关节的目标角，而不是 residual。
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from mpc_guided_bc_ppo.observation_builder import build_observation, get_observation_dim
    from mpc_guided_bc_ppo.residual_config import create_default_residual_config
    from mpc_guided_bc_ppo.residual_env import ResidualMPCEnv
except ImportError:
    from observation_builder import build_observation, get_observation_dim
    from residual_config import create_default_residual_config
    from residual_env import ResidualMPCEnv


def collect_mpc_expert_dataset(
    num_episodes: int,
    max_steps: int,
    output_path: str | Path,
    render: bool = False,
) -> Dict[str, object]:
    """运行多个 episode，采集 pure MPC teacher 数据并保存为 npz。"""

    if num_episodes <= 0:
        raise ValueError("num_episodes 必须为正整数。")
    if max_steps <= 0:
        raise ValueError("max_steps 必须为正整数。")

    residual_cfg = create_default_residual_config()
    joint_names = tuple(residual_cfg.action.controlled_joints)
    observations: List[np.ndarray] = []
    expert_actions: List[np.ndarray] = []
    episode_lengths: List[int] = []
    terminated_reason_counter: Counter[str] = Counter()

    env = ResidualMPCEnv(render=render, max_steps=max_steps, residual_config=residual_cfg)
    try:
        for episode_index in range(num_episodes):
            env.reset()
            samples_in_episode = 0

            while not env.last_done:
                observation, expert_action, teacher_state = _build_current_teacher_sample(env, joint_names)
                observations.append(observation)
                expert_actions.append(expert_action)
                samples_in_episode += 1

                done, terminated_reason = _advance_teacher_only_step(env, teacher_state)
                if done:
                    terminated_reason_counter[terminated_reason] += 1

            episode_lengths.append(samples_in_episode)
            print(
                f"[collect] episode {episode_index + 1}/{num_episodes} | "
                f"samples={samples_in_episode} | terminated={env.last_terminated_reason}"
            )
    finally:
        env.close()

    if not observations:
        raise RuntimeError("未采集到任何样本，数据集为空。")

    observations_array = np.asarray(observations, dtype=np.float32)
    expert_actions_array = np.asarray(expert_actions, dtype=np.float32)

    metadata = {
        "obs_dim": int(observations_array.shape[1]),
        "action_dim": int(expert_actions_array.shape[1]),
        "joint_names": joint_names,
        "num_samples": int(observations_array.shape[0]),
        "num_episodes": int(num_episodes),
        "max_steps": int(max_steps),
        "render": bool(render),
        "observation_builder_dim": int(
            get_observation_dim(
                observation_config=residual_cfg.observation,
                controlled_joints=joint_names,
            )
        ),
        "episode_lengths": tuple(int(length) for length in episode_lengths),
        "terminated_reason_counts": dict(sorted(terminated_reason_counter.items())),
        "expert_action_definition": "teacher current joint targets for 8 controlled joints",
        "expert_action_is_residual": False,
        "source_env": "ResidualMPCEnv teacher-only rollout",
    }

    resolved_output_path = Path(output_path).resolve()
    resolved_output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        resolved_output_path,
        observations=observations_array,
        expert_actions=expert_actions_array,
        metadata=np.asarray(metadata, dtype=object),
    )

    summary = {
        "output_path": str(resolved_output_path),
        "num_samples": int(metadata["num_samples"]),
        "obs_dim": int(metadata["obs_dim"]),
        "action_dim": int(metadata["action_dim"]),
        "num_episodes": int(metadata["num_episodes"]),
        "joint_names": joint_names,
        "terminated_reason_counts": metadata["terminated_reason_counts"],
    }
    print("[collect] saved dataset summary:", summary)
    return summary


def _build_current_teacher_sample(
    env: ResidualMPCEnv,
    joint_names: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """基于当前时刻状态构建一个 BC 监督样本。"""

    base_state = env._read_base_state()
    sim_time = env.step_count * env.baseline_cfg.gait.control_dt
    teacher_state = env._compute_teacher_chain(sim_time=sim_time, base_state=base_state)
    joint_positions, joint_velocities = env._read_control_joint_states()

    observation = build_observation(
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
    expert_action = _extract_expert_action(
        joint_targets=teacher_state["stabilized_targets"],
        joint_names=joint_names,
    )
    return observation, expert_action, teacher_state


def _extract_expert_action(
    joint_targets: Mapping[str, float],
    joint_names: Sequence[str],
) -> np.ndarray:
    """按固定顺序抽取 teacher 关节目标，作为 BC 标签。"""

    return np.asarray(
        [float(joint_targets.get(joint_name, 0.0)) for joint_name in joint_names],
        dtype=np.float32,
    )


def _advance_teacher_only_step(env: ResidualMPCEnv, teacher_state: Mapping[str, object]) -> Tuple[bool, str]:
    """只执行 pure MPC + stabilizer 的 teacher 控制，不叠加 residual。"""

    teacher_targets = {
        joint_name: float(teacher_state["stabilized_targets"].get(joint_name, 0.0))
        for joint_name in env.action_spec.joint_names
    }
    env._apply_joint_targets(teacher_state["stabilized_targets"])

    for _ in range(env._substeps_per_control()):
        env._maybe_apply_push_disturbance()
        import pybullet as p  # 延迟导入，避免模块顶层额外依赖。

        p.stepSimulation(physicsClientId=env.episode.client_id)
        if env.render:
            import time

            time.sleep(env.baseline_cfg.gait.sim_dt)

    post_state = env._read_base_state()
    terminated_reason = env._check_termination(post_state)
    done = terminated_reason != "running"

    env.prev_applied_residual_action = {joint_name: 0.0 for joint_name in env.action_spec.joint_names}
    env.last_teacher_targets = dict(teacher_targets)
    env.last_final_targets = dict(teacher_targets)
    env.step_count += 1
    env.last_done = done
    env.last_terminated_reason = terminated_reason
    return done, terminated_reason


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="采集 pure MPC teacher 的 BC 专家数据集。")
    parser.add_argument("--num-episodes", type=int, default=10, help="采集 episode 数量。")
    parser.add_argument("--max-steps", type=int, default=400, help="每个 episode 最大步数。")
    parser.add_argument(
        "--output-path",
        type=str,
        default="mpc_guided_bc_ppo/datasets/mpc_expert_dataset.npz",
        help="输出 npz 路径。",
    )
    parser.add_argument("--render", action="store_true", help="是否开启 PyBullet GUI 渲染。")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    collect_mpc_expert_dataset(
        num_episodes=args.num_episodes,
        max_steps=args.max_steps,
        output_path=args.output_path,
        render=bool(args.render),
    )


if __name__ == "__main__":
    main()


__all__ = [
    "collect_mpc_expert_dataset",
]
