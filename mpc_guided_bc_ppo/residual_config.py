"""第三阶段 residual RL 的统一参数配置。

本文件只负责管理 residual RL 相关参数，不改动 pure MPC baseline。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class ResidualActionConfig:
    """Residual 动作空间配置。"""

    controlled_joints: Tuple[str, ...] = (
        "left_hip_roll",
        "right_hip_roll",
        "left_ankle_roll",
        "right_ankle_roll",
        "left_hip_pitch",
        "right_hip_pitch",
        "left_ankle_pitch",
        "right_ankle_pitch",
    )
    action_limit_roll: float = 0.05
    # 5° 斜坡当前主要表现为前扑，因此只对 pitch 通道保守放宽一点残差权限。
    action_limit_pitch: float = 0.06
    action_smoothing_alpha: float = 0.20


@dataclass
class ResidualObservationConfig:
    """Residual 策略观测项开关。"""

    use_joint_pos: bool = True
    use_joint_vel: bool = True
    use_base_orientation: bool = True
    use_base_velocity: bool = True
    use_mpc_reference: bool = True
    use_tracking_error: bool = True
    # 这是给 slope 微调支线使用的轻量地形上下文。
    # 目的是让 residual 策略知道当前坡度，而不是在不知道坡度的情况下盲目补偿。
    use_terrain_slope: bool = False


@dataclass
class ResidualRewardConfig:
    """Residual RL 奖励权重配置。"""

    alive_bonus: float = 1.0
    com_tracking_weight: float = 1.5
    velocity_tracking_weight: float = 1.0
    roll_stability_weight: float = 0.8
    pitch_stability_weight: float = 0.8
    action_penalty_weight: float = 0.02
    action_smoothness_weight: float = 0.02
    fall_penalty: float = -100.0

    # 只在 slope 场景下生效的轻量定向奖励。
    slope_progress_weight: float = 0.30
    slope_pitch_alignment_weight: float = 0.40
    slope_pitch_reference_gain: float = 0.15
    slope_pitch_reference_max_deg: float = 1.20


@dataclass
class TrainingConfig:
    """PPO 训练超参数。"""

    total_timesteps: int = 1_000_000
    learning_rate: float = 3.0e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.20
    batch_size: int = 256
    n_steps: int = 2048
    entropy_coef: float = 0.01


@dataclass
class ResidualEnvConfig:
    """Residual 环境运行参数。"""

    render: bool = False
    max_steps: int = 400
    target_vx: float = 0.01
    zero_action_baseline_check: bool = True
    inject_push_disturbance: bool = False
    push_force_x: float = 35.0
    push_force_y: float = 0.0
    push_force_z: float = 0.0
    push_start_step: int = 120
    push_duration_steps: int = 1
    push_repeat_interval: int = 0
    push_body_frame: bool = True


@dataclass
class ResidualConfig:
    """Residual RL 总配置。"""

    action: ResidualActionConfig = field(default_factory=ResidualActionConfig)
    observation: ResidualObservationConfig = field(default_factory=ResidualObservationConfig)
    reward: ResidualRewardConfig = field(default_factory=ResidualRewardConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    env: ResidualEnvConfig = field(default_factory=ResidualEnvConfig)


def create_default_residual_config() -> ResidualConfig:
    """创建默认的第三阶段 residual RL 配置。"""

    return ResidualConfig()


__all__ = [
    "ResidualActionConfig",
    "ResidualObservationConfig",
    "ResidualRewardConfig",
    "TrainingConfig",
    "ResidualEnvConfig",
    "ResidualConfig",
    "create_default_residual_config",
]
