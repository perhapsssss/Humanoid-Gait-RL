"""Residual RL 观测构建器。

本文件只负责把机器人当前状态、pure MPC 当前参考、以及跟踪误差
组织成 1D numpy observation，不依赖 gym。
"""

from __future__ import annotations

from typing import Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    from mpc_guided_bc_ppo.residual_config import ResidualObservationConfig, create_default_residual_config
except ImportError:
    from residual_config import ResidualObservationConfig, create_default_residual_config


PHASE_ORDER: Tuple[str, ...] = (
    "double_support_init",
    "single_support",
    "double_support_transfer",
    "double_support_end",
)


def build_observation(
    base_pos: Sequence[float],
    base_lin_vel: Sequence[float],
    base_ang_vel: Sequence[float],
    roll: float,
    pitch: float,
    joint_positions: Mapping[str, float],
    joint_velocities: Mapping[str, float],
    support_leg: str,
    is_double_support: bool,
    phase: str,
    support_blend: float,
    com_x_ref: float,
    com_vx_ref: float,
    zmp_x_cmd: float,
    pelvis_x_cmd: float,
    pelvis_z_cmd: float,
    left_foot_target: Sequence[float],
    right_foot_target: Sequence[float],
    mpc_joint_targets: Mapping[str, float],
    nominal_roll: float = 0.0,
    nominal_pitch: float = 0.0,
    slope_deg: float = 0.0,
    observation_config: Optional[ResidualObservationConfig] = None,
    controlled_joints: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """构建 residual RL 的 1D observation。

    观测向量字段顺序说明（默认所有开关都开启）：

    A. 机器人当前状态
    1. `roll`
    2. `pitch`
    3. `base_ang_vel_x, base_ang_vel_y, base_ang_vel_z`
    4. `base_lin_vel_x, base_lin_vel_y, base_lin_vel_z`
    5. `base_height`
    6. `关键关节位置（按 controlled_joints 顺序）`
    7. `关键关节速度（按 controlled_joints 顺序）`

    B. pure MPC 当前参考
    8. `support_leg_code`
    9. `is_double_support`
    10. `phase_one_hot(4)`
    11. `support_blend`
    12. `com_x_ref`
    13. `com_vx_ref`
    14. `zmp_x_cmd`
    15. `pelvis_x_cmd`
    16. `pelvis_z_cmd`
    17. `left_foot_target_xyz`
    18. `right_foot_target_xyz`
    19. `terrain_slope_deg`，仅在 `use_terrain_slope=True` 时加入

    C. 跟踪误差
    20. `base_x - com_x_ref`
    21. `base_vx - com_vx_ref`
    22. `roll - nominal_roll`
    23. `pitch - nominal_pitch`
    24. `当前关键关节位置 - pure MPC 目标关节位置`
    """

    obs_cfg = observation_config or create_default_residual_config().observation
    joint_names = tuple(controlled_joints or create_default_residual_config().action.controlled_joints)

    base_pos_xyz = _to_xyz(base_pos)
    base_lin_vel_xyz = _to_xyz(base_lin_vel)
    base_ang_vel_xyz = _to_xyz(base_ang_vel)
    left_foot_xyz = _to_xyz(left_foot_target)
    right_foot_xyz = _to_xyz(right_foot_target)

    features = []

    if obs_cfg.use_base_orientation:
        features.extend([float(roll), float(pitch)])

    if obs_cfg.use_base_velocity:
        features.extend(base_ang_vel_xyz)
        features.extend(base_lin_vel_xyz)

    features.append(base_pos_xyz[2])

    if obs_cfg.use_joint_pos:
        features.extend(_gather_joint_values(joint_positions, joint_names))

    if obs_cfg.use_joint_vel:
        features.extend(_gather_joint_values(joint_velocities, joint_names))

    if obs_cfg.use_mpc_reference:
        features.append(_encode_support_leg(support_leg))
        features.append(1.0 if is_double_support else 0.0)
        features.extend(_encode_phase_one_hot(phase))
        features.append(float(support_blend))
        features.append(float(com_x_ref))
        features.append(float(com_vx_ref))
        features.append(float(zmp_x_cmd))
        features.append(float(pelvis_x_cmd))
        features.append(float(pelvis_z_cmd))
        features.extend(left_foot_xyz)
        features.extend(right_foot_xyz)

    if obs_cfg.use_terrain_slope:
        # 这是给 slope 微调支线使用的显式地形上下文。
        # 平地 0° 时这里自然退化为 0，不会破坏 flat 逻辑。
        features.append(float(slope_deg))

    if obs_cfg.use_tracking_error:
        features.append(base_pos_xyz[0] - float(com_x_ref))
        features.append(base_lin_vel_xyz[0] - float(com_vx_ref))
        features.append(float(roll) - float(nominal_roll))
        features.append(float(pitch) - float(nominal_pitch))

        for joint_name in joint_names:
            joint_actual = float(joint_positions.get(joint_name, 0.0))
            joint_target = float(mpc_joint_targets.get(joint_name, 0.0))
            features.append(joint_actual - joint_target)

    return np.asarray(features, dtype=np.float32)


def get_observation_dim(
    observation_config: Optional[ResidualObservationConfig] = None,
    controlled_joints: Optional[Sequence[str]] = None,
) -> int:
    """返回 observation 维度。"""

    obs_cfg = observation_config or create_default_residual_config().observation
    joint_names = tuple(controlled_joints or create_default_residual_config().action.controlled_joints)

    dim = 0

    if obs_cfg.use_base_orientation:
        dim += 2
    if obs_cfg.use_base_velocity:
        dim += 6
    dim += 1
    if obs_cfg.use_joint_pos:
        dim += len(joint_names)
    if obs_cfg.use_joint_vel:
        dim += len(joint_names)

    if obs_cfg.use_mpc_reference:
        dim += 1
        dim += 1
        dim += len(PHASE_ORDER)
        dim += 1
        dim += 1
        dim += 1
        dim += 1
        dim += 1
        dim += 1
        dim += 3
        dim += 3

    if obs_cfg.use_terrain_slope:
        dim += 1

    if obs_cfg.use_tracking_error:
        dim += 1
        dim += 1
        dim += 1
        dim += 1
        dim += len(joint_names)

    return dim


def _to_xyz(value: Sequence[float]) -> Tuple[float, float, float]:
    """将 xyz 序列转换为 3 元 float 元组。"""

    if len(value) < 3:
        raise ValueError("输入序列长度不足 3，无法解析 xyz。")
    return (float(value[0]), float(value[1]), float(value[2]))


def _gather_joint_values(source: Mapping[str, float], joint_names: Sequence[str]) -> list[float]:
    """按固定关节顺序提取值。"""

    return [float(source.get(joint_name, 0.0)) for joint_name in joint_names]


def _encode_support_leg(support_leg: str) -> float:
    """将支撑腿标签编码为数值。"""

    if support_leg == "left":
        return 1.0
    if support_leg == "right":
        return -1.0
    return 0.0


def _encode_phase_one_hot(phase: str) -> list[float]:
    """将 gait phase 编码为 one-hot。"""

    return [1.0 if phase == phase_name else 0.0 for phase_name in PHASE_ORDER]


if __name__ == "__main__":
    cfg = create_default_residual_config()
    joint_names = tuple(cfg.action.controlled_joints)

    joint_positions = {joint_name: 0.10 for joint_name in joint_names}
    joint_velocities = {joint_name: 0.01 for joint_name in joint_names}
    mpc_joint_targets = {joint_name: 0.08 for joint_name in joint_names}

    observation = build_observation(
        base_pos=[0.05, 0.00, 0.71],
        base_lin_vel=[0.02, 0.00, 0.00],
        base_ang_vel=[0.00, 0.01, 0.00],
        roll=0.02,
        pitch=-0.03,
        joint_positions=joint_positions,
        joint_velocities=joint_velocities,
        support_leg="left",
        is_double_support=False,
        phase="single_support",
        support_blend=0.25,
        com_x_ref=0.04,
        com_vx_ref=0.015,
        zmp_x_cmd=0.03,
        pelvis_x_cmd=0.035,
        pelvis_z_cmd=0.62,
        left_foot_target=[0.00, 0.11, 0.00],
        right_foot_target=[0.02, -0.11, 0.00],
        mpc_joint_targets=mpc_joint_targets,
        nominal_roll=0.0,
        nominal_pitch=0.0,
        slope_deg=5.0,
        observation_config=cfg.observation,
    )

    print("observation shape:", observation.shape)
    print("expected dim:", get_observation_dim(cfg.observation))


__all__ = [
    "PHASE_ORDER",
    "build_observation",
    "get_observation_dim",
]
