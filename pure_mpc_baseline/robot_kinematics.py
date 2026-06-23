"""pure MPC baseline 使用的简化下肢运动学层。

本模块只负责把 pelvis 参考和左右脚底中心目标转换成 12 自由度下肢机器人
的关节角目标，不包含 gait 生成和 preview 控制逻辑。
"""

from __future__ import annotations

from dataclasses import dataclass
from math import acos, atan2, pi, sqrt
from typing import Any, Dict, Mapping, MutableMapping, Optional, Tuple


CONTROL_JOINTS = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee_pitch",
    "left_ankle_pitch",
    "left_ankle_roll",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee_pitch",
    "right_ankle_pitch",
    "right_ankle_roll",
)


DEFAULT_STAND_POSE: Dict[str, float] = {
    "left_hip_yaw": 0.0,
    "left_hip_roll": 0.030,
    "left_hip_pitch": -0.180,
    "left_knee_pitch": 0.360,
    "left_ankle_pitch": -0.180,
    "left_ankle_roll": -0.020,
    "right_hip_yaw": 0.0,
    "right_hip_roll": -0.030,
    "right_hip_pitch": -0.180,
    "right_knee_pitch": 0.360,
    "right_ankle_pitch": -0.180,
    "right_ankle_roll": 0.020,
}


DEFAULT_JOINT_LIMITS: Dict[str, Tuple[float, float]] = {
    "left_hip_yaw": (-0.50, 0.50),
    "left_hip_roll": (-0.40, 0.40),
    "left_hip_pitch": (-1.20, 0.60),
    "left_knee_pitch": (0.00, 2.10),
    "left_ankle_pitch": (-1.00, 0.70),
    "left_ankle_roll": (-0.35, 0.35),
    "right_hip_yaw": (-0.50, 0.50),
    "right_hip_roll": (-0.40, 0.40),
    "right_hip_pitch": (-1.20, 0.60),
    "right_knee_pitch": (0.00, 2.10),
    "right_ankle_pitch": (-1.00, 0.70),
    "right_ankle_roll": (-0.35, 0.35),
}


@dataclass
class LegGeometry:
    """12 自由度下肢机器人的基础几何参数。"""

    thigh_length: float
    shank_length: float
    hip_lateral_offset: float
    nominal_base_height: float
    nominal_step_width: float


def clamp(value: float, lower: float, upper: float) -> float:
    """将标量截断到固定区间。"""

    return max(lower, min(upper, float(value)))


def leg_ik_2d(
    hip_to_foot_x: float,
    hip_to_foot_z: float,
    thigh_len: float,
    shank_len: float,
) -> Tuple[float, float, float]:
    """求解一个简化的 sagittal 平面腿部 IK。

    假设 pelvis/hip 位于脚的上方，并让脚底近似保持水平。
    返回角度为 `(hip_pitch, knee_pitch, ankle_pitch)`。
    """

    dx = float(hip_to_foot_x)
    dz = float(hip_to_foot_z)
    l1 = max(1.0e-6, float(thigh_len))
    l2 = max(1.0e-6, float(shank_len))

    distance = sqrt(dx * dx + dz * dz)
    min_reach = max(abs(l1 - l2) + 1.0e-6, 1.0e-6)
    max_reach = max(l1 + l2 - 1.0e-6, min_reach)
    clamped_distance = clamp(distance, min_reach, max_reach)

    if distance > 1.0e-9:
        scale = clamped_distance / distance
        dx *= scale
        dz *= scale

    cos_knee_inner = clamp(
        (l1 * l1 + l2 * l2 - clamped_distance * clamped_distance) / (2.0 * l1 * l2),
        -1.0,
        1.0,
    )
    knee_pitch = pi - acos(cos_knee_inner)

    cos_hip_offset = clamp(
        (l1 * l1 + clamped_distance * clamped_distance - l2 * l2) / (2.0 * l1 * clamped_distance),
        -1.0,
        1.0,
    )
    hip_offset = acos(cos_hip_offset)

    # 髋到脚连线相对竖直向下方向的夹角。
    leg_line_angle = atan2(dx, -dz)
    hip_pitch = leg_line_angle - hip_offset

    # 让脚底相对地面近似保持平。
    ankle_pitch = -(hip_pitch + knee_pitch)

    return hip_pitch, knee_pitch, ankle_pitch


def clip_joint_targets(
    targets: Mapping[str, float],
    joint_limits: Optional[Mapping[str, Tuple[float, float]]] = None,
) -> Dict[str, float]:
    """按可选关节限位裁剪关节目标。"""

    limits = DEFAULT_JOINT_LIMITS if joint_limits is None else joint_limits
    clipped: Dict[str, float] = {}

    for joint_name, value in targets.items():
        if joint_name in limits:
            lower, upper = limits[joint_name]
            clipped[joint_name] = clamp(float(value), float(lower), float(upper))
        else:
            clipped[joint_name] = float(value)

    return clipped


def build_joint_targets(
    pelvis_x: float,
    pelvis_z: float,
    left_foot_target: Any,
    right_foot_target: Any,
    geometry: LegGeometry,
    support_leg: str,
    support_blend: float,
) -> Dict[str, float]:
    """根据 pelvis 和双脚参考生成下肢关节目标。

    说明：
    - `pelvis_x` 与 `pelvis_z` 定义世界坐标系下的 pelvis 参考。
    - 足端目标按世界坐标系下的脚底中心位置处理。
    - 主要 IK 求解发生在 sagittal 平面。
    - hip/ankle roll 只做简化处理，并在默认站姿基础上做轻量调整。
    """

    left_xyz = _to_xyz_tuple(left_foot_target)
    right_xyz = _to_xyz_tuple(right_foot_target)
    blend = clamp(float(support_blend), 0.0, 1.0)

    left_pitch_targets = _solve_leg_pitch_chain(
        leg_name="left",
        pelvis_x=float(pelvis_x),
        pelvis_z=float(pelvis_z),
        foot_xyz=left_xyz,
        geometry=geometry,
    )
    right_pitch_targets = _solve_leg_pitch_chain(
        leg_name="right",
        pelvis_x=float(pelvis_x),
        pelvis_z=float(pelvis_z),
        foot_xyz=right_xyz,
        geometry=geometry,
    )

    targets: Dict[str, float] = dict(DEFAULT_STAND_POSE)
    targets.update(left_pitch_targets)
    targets.update(right_pitch_targets)

    left_support_weight, right_support_weight = _support_weights(support_leg=support_leg, support_blend=blend)
    left_roll, left_ankle_roll = _solve_leg_roll(
        leg_name="left",
        foot_y=left_xyz[1],
        geometry=geometry,
    )
    right_roll, right_ankle_roll = _solve_leg_roll(
        leg_name="right",
        foot_y=right_xyz[1],
        geometry=geometry,
    )

    roll_shift = 0.030 * (left_support_weight - right_support_weight)
    targets["left_hip_roll"] = left_roll + roll_shift
    targets["right_hip_roll"] = right_roll + roll_shift
    targets["left_ankle_roll"] = left_ankle_roll - 0.70 * roll_shift
    targets["right_ankle_roll"] = right_ankle_roll - 0.70 * roll_shift

    # 第一阶段保留 hip yaw 接口，但默认保持中性。
    targets["left_hip_yaw"] = 0.0
    targets["right_hip_yaw"] = 0.0

    return clip_joint_targets(targets)


def _solve_leg_pitch_chain(
    leg_name: str,
    pelvis_x: float,
    pelvis_z: float,
    foot_xyz: Tuple[float, float, float],
    geometry: LegGeometry,
) -> Dict[str, float]:
    """为单腿求解 pitch 链关节目标。"""

    foot_x, _, foot_z = foot_xyz
    hip_to_foot_x = foot_x - pelvis_x
    hip_to_foot_z = foot_z - pelvis_z

    hip_pitch, knee_pitch, ankle_pitch = leg_ik_2d(
        hip_to_foot_x=hip_to_foot_x,
        hip_to_foot_z=hip_to_foot_z,
        thigh_len=geometry.thigh_length,
        shank_len=geometry.shank_length,
    )

    return {
        f"{leg_name}_hip_pitch": hip_pitch,
        f"{leg_name}_knee_pitch": knee_pitch,
        f"{leg_name}_ankle_pitch": ankle_pitch,
    }


def _solve_leg_roll(
    leg_name: str,
    foot_y: float,
    geometry: LegGeometry,
) -> Tuple[float, float]:
    """根据足端 y 目标计算一个小幅横向补偿。"""

    nominal_foot_y = 0.5 * geometry.nominal_step_width if leg_name == "left" else -0.5 * geometry.nominal_step_width
    nominal_hip_y = geometry.hip_lateral_offset if leg_name == "left" else -geometry.hip_lateral_offset
    y_error = float(foot_y) - nominal_foot_y
    hip_to_foot_y = float(foot_y) - nominal_hip_y

    base_hip_roll = DEFAULT_STAND_POSE[f"{leg_name}_hip_roll"]
    base_ankle_roll = DEFAULT_STAND_POSE[f"{leg_name}_ankle_roll"]

    hip_roll = base_hip_roll - 0.60 * hip_to_foot_y - 0.35 * y_error
    ankle_roll = base_ankle_roll + 0.50 * hip_to_foot_y + 0.20 * y_error

    hip_roll = clamp(hip_roll, -0.25, 0.25)
    ankle_roll = clamp(ankle_roll, -0.20, 0.20)
    return hip_roll, ankle_roll


def _support_weights(support_leg: str, support_blend: float) -> Tuple[float, float]:
    """将支撑信息转换为左右腿支撑权重。"""

    blend = clamp(float(support_blend), 0.0, 1.0)
    if support_leg == "right":
        return blend, 1.0 - blend
    return 1.0 - blend, blend


def _to_xyz_tuple(target: Any) -> Tuple[float, float, float]:
    """将 tuple/list/对象形式的目标转换为 xyz 三元组。"""

    if hasattr(target, "x") and hasattr(target, "y") and hasattr(target, "z"):
        return (float(target.x), float(target.y), float(target.z))

    if not hasattr(target, "__getitem__"):
        raise TypeError(f"期望得到 xyz 风格目标，但实际收到 {type(target)!r}")

    return (float(target[0]), float(target[1]), float(target[2]))


if __name__ == "__main__":
    geometry = LegGeometry(
        thigh_length=0.320,
        shank_length=0.320,
        hip_lateral_offset=0.090,
        nominal_base_height=0.620,
        nominal_step_width=0.160,
    )

    pelvis_x_ref = 0.020
    pelvis_z_ref = 0.600
    left_target = (0.000, 0.080, 0.000)
    right_target = (0.060, -0.080, 0.000)

    joint_targets = build_joint_targets(
        pelvis_x=pelvis_x_ref,
        pelvis_z=pelvis_z_ref,
        left_foot_target=left_target,
        right_foot_target=right_target,
        geometry=geometry,
        support_leg="left",
        support_blend=0.0,
    )

    print("计算得到的关节目标：")
    for joint_name in CONTROL_JOINTS:
        print(f"  {joint_name:>18s}: {joint_targets[joint_name]:+.4f}")
