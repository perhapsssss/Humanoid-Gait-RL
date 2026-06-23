"""第三阶段 residual RL 奖励设计。

核心目标不是从零学习走路，而是在 pure MPC baseline 已经可运行的基础上：
1. 更稳定；
2. 更贴近 MPC 参考；
3. 在扰动下恢复得更好；
4. 用更小、更平滑的 residual 完成补偿。
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Tuple

import numpy as np

try:
    from mpc_guided_bc_ppo.residual_config import ResidualRewardConfig, create_default_residual_config
except ImportError:
    from residual_config import ResidualRewardConfig, create_default_residual_config


def compute_residual_reward(
    base_x: float,
    base_vx: float,
    roll: float,
    pitch: float,
    com_x_ref: float,
    com_vx_ref: float,
    residual_action: Mapping[str, float],
    prev_residual_action: Optional[Mapping[str, float]] = None,
    terminated: bool = False,
    reward_config: Optional[ResidualRewardConfig] = None,
    slope_deg: float = 0.0,
) -> Tuple[float, Dict[str, float]]:
    """计算 residual RL 的总奖励及其分项。"""

    cfg = reward_config or create_default_residual_config().reward

    base_x_value = float(base_x)
    base_vx_value = float(base_vx)
    roll_value = float(roll)
    pitch_value = float(pitch)
    com_x_ref_value = float(com_x_ref)
    com_vx_ref_value = float(com_vx_ref)
    slope_deg_value = float(slope_deg)

    residual_vec = _action_dict_to_vector(residual_action)
    prev_residual_vec = _action_dict_to_vector(prev_residual_action or {})

    com_error = base_x_value - com_x_ref_value
    velocity_error = base_vx_value - com_vx_ref_value

    alive_reward = float(cfg.alive_bonus)
    com_tracking_reward = float(cfg.com_tracking_weight) * float(np.exp(-20.0 * com_error * com_error))
    velocity_tracking_reward = float(cfg.velocity_tracking_weight) * float(
        np.exp(-10.0 * velocity_error * velocity_error)
    )
    roll_stability_reward = float(cfg.roll_stability_weight) * float(np.exp(-12.0 * roll_value * roll_value))
    pitch_stability_reward = float(cfg.pitch_stability_weight) * float(np.exp(-12.0 * pitch_value * pitch_value))

    # 只在 slope 场景下生效的轻量定向奖励：
    # 1. uphill progress：鼓励沿上坡方向保持有效前进；
    # 2. slope pitch alignment：鼓励 pitch 靠近一个温和的坡地参考，而不是继续前扑。
    slope_progress_reward = 0.0
    slope_pitch_alignment_reward = 0.0
    slope_abs = abs(slope_deg_value)
    if slope_abs > 1.0e-9:
        uphill_direction = 1.0 if slope_deg_value >= 0.0 else -1.0
        uphill_velocity = uphill_direction * base_vx_value
        slope_progress_reward = float(cfg.slope_progress_weight) * max(0.0, uphill_velocity)

        target_pitch_deg = -np.sign(slope_deg_value) * min(
            float(cfg.slope_pitch_reference_max_deg),
            float(cfg.slope_pitch_reference_gain) * slope_abs,
        )
        target_pitch_rad = float(np.deg2rad(target_pitch_deg))
        pitch_error = pitch_value - target_pitch_rad
        slope_pitch_alignment_reward = float(cfg.slope_pitch_alignment_weight) * float(
            np.exp(-25.0 * pitch_error * pitch_error)
        )

    action_penalty = float(cfg.action_penalty_weight) * float(np.sum(residual_vec * residual_vec))
    if prev_residual_vec.shape != residual_vec.shape:
        prev_residual_vec = np.zeros_like(residual_vec)
    action_delta = residual_vec - prev_residual_vec
    action_smoothness_penalty = float(cfg.action_smoothness_weight) * float(np.sum(action_delta * action_delta))
    fall_penalty = float(cfg.fall_penalty) if terminated else 0.0

    total_reward = (
        alive_reward
        + com_tracking_reward
        + velocity_tracking_reward
        + roll_stability_reward
        + pitch_stability_reward
        + slope_progress_reward
        + slope_pitch_alignment_reward
        - action_penalty
        - action_smoothness_penalty
        + fall_penalty
    )

    reward_terms = {
        "alive_reward": alive_reward,
        "com_tracking_reward": com_tracking_reward,
        "velocity_tracking_reward": velocity_tracking_reward,
        "roll_stability_reward": roll_stability_reward,
        "pitch_stability_reward": pitch_stability_reward,
        "slope_progress_reward": slope_progress_reward,
        "slope_pitch_alignment_reward": slope_pitch_alignment_reward,
        "action_penalty": -action_penalty,
        "action_smoothness_penalty": -action_smoothness_penalty,
        "fall_penalty": fall_penalty,
        "total_reward": total_reward,
    }

    return total_reward, reward_terms


def _action_dict_to_vector(action_dict: Mapping[str, float]) -> np.ndarray:
    """将 residual 动作字典转换为固定顺序的向量。"""

    if not action_dict:
        return np.zeros(0, dtype=np.float32)

    ordered_items = sorted((str(name), float(value)) for name, value in action_dict.items())
    return np.asarray([value for _, value in ordered_items], dtype=np.float32)


if __name__ == "__main__":
    current_action = {
        "left_hip_roll": 0.010,
        "right_hip_roll": -0.008,
        "left_ankle_roll": 0.006,
        "right_ankle_roll": -0.005,
        "left_hip_pitch": 0.012,
        "right_hip_pitch": -0.010,
        "left_ankle_pitch": 0.015,
        "right_ankle_pitch": -0.014,
    }
    prev_action = {
        "left_hip_roll": 0.008,
        "right_hip_roll": -0.007,
        "left_ankle_roll": 0.005,
        "right_ankle_roll": -0.004,
        "left_hip_pitch": 0.010,
        "right_hip_pitch": -0.009,
        "left_ankle_pitch": 0.013,
        "right_ankle_pitch": -0.012,
    }

    total_reward, reward_terms = compute_residual_reward(
        base_x=0.052,
        base_vx=0.018,
        roll=0.020,
        pitch=-0.015,
        com_x_ref=0.050,
        com_vx_ref=0.020,
        residual_action=current_action,
        prev_residual_action=prev_action,
        terminated=False,
        slope_deg=5.0,
    )

    print("total_reward:", total_reward)
    print("reward_terms:")
    for name, value in reward_terms.items():
        print(f"  {name}: {value:+.6f}")


__all__ = [
    "compute_residual_reward",
]
