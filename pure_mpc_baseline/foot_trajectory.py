"""pure MPC baseline 的足端轨迹生成模块。

本模块把高层 gait scheduler 的输出转换成平滑的脚底中心位置轨迹，
供 12 自由度下肢机器人后续 IK 使用。输出刻意保持简单，
只生成脚底中心 xyz 位置。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple


@dataclass
class FootPose:
    """简化的脚底中心位置目标。"""

    x: float
    y: float
    z: float


@dataclass
class FootTrajectoryState:
    """当前控制步对应的左右脚目标。"""

    left: FootPose
    right: FootPose


def cubic_interp(p0: float, p1: float, s: float) -> float:
    """使用三次 smooth-step 做零端点速度插值。"""

    s_clamped = _clamp01(s)
    alpha = 3.0 * s_clamped * s_clamped - 2.0 * s_clamped * s_clamped * s_clamped
    return (1.0 - alpha) * float(p0) + alpha * float(p1)


def swing_height_profile(s: float, step_height: float) -> float:
    """带有提前抬脚和短暂空中平台的摆动脚高度曲线。

    峰值高度不变，但脚会更早离地，并在空中停留更久，而不是像普通正弦
    那样看起来更像贴地滑动。touchdown 末段又被拆成低空悬停和缓慢压地
    两段，让脚更像脚掌接地，而不是一个点突然砸到地面。
    """

    s_clamped = _clamp01(s)
    lift_end = 0.28
    cruise_end = 0.58
    pre_touch_end = 0.86
    touchdown_clearance = _touchdown_clearance(step_height)

    if s_clamped <= lift_end:
        return quintic_interp(0.0, float(step_height), s_clamped / lift_end)
    if s_clamped < cruise_end:
        return float(step_height)
    if s_clamped < pre_touch_end:
        pre_touch_progress = (s_clamped - cruise_end) / max(pre_touch_end - cruise_end, 1.0e-9)
        return quintic_interp(float(step_height), touchdown_clearance, pre_touch_progress)

    touchdown_progress = (s_clamped - pre_touch_end) / max(1.0 - pre_touch_end, 1.0e-9)
    return quintic_interp(touchdown_clearance, 0.0, touchdown_progress)


def quintic_interp(p0: float, p1: float, s: float) -> float:
    """使用五次 smooth-step 做更柔和的加速度过渡插值。"""

    s_clamped = _clamp01(s)
    alpha = (
        6.0 * s_clamped * s_clamped * s_clamped * s_clamped * s_clamped
        - 15.0 * s_clamped * s_clamped * s_clamped * s_clamped
        + 10.0 * s_clamped * s_clamped * s_clamped
    )
    return (1.0 - alpha) * float(p0) + alpha * float(p1)


def interpolate_foot_pose(
    start_xyz: Any,
    target_xyz: Any,
    s: float,
    step_height: float,
) -> FootPose:
    """将摆动脚从起点平滑插值到目标点。

    水平方向会重新映射相位：先抬脚，再在空中前摆，最后在 touchdown 前
    完成水平对位。最大摆动高度保持为 `step_height`。
    """

    start_x, start_y, start_z = _to_xyz_tuple(start_xyz)
    target_x, target_y, target_z = _to_xyz_tuple(target_xyz)

    horizontal_s = _horizontal_swing_progress(s)
    x = cubic_interp(start_x, target_x, horizontal_s)
    y = cubic_interp(start_y, target_y, horizontal_s)
    base_z = cubic_interp(start_z, target_z, s)
    z = base_z + swing_height_profile(s, step_height)
    return FootPose(x=x, y=y, z=z)


def generate_feet_targets(gait_state: Any, step_height: float) -> FootTrajectoryState:
    """根据当前 gait 状态生成左右脚目标。

    说明：
    - 双支撑阶段，双脚保持在当前接触点。
    - 单支撑阶段，摆动脚从起点到目标点做平滑插值。
    - 为了获得连续摆动轨迹，`gait_state` 最好提供 `swing_progress`、
      `phase_progress`、`phase_s`、`progress` 或 `s` 之一，且范围为 [0, 1]。
      若缺失，则回退使用 `support_blend`；如果也不可用，摆动脚会基本停留在起点附近。
    """

    left_start = _to_pose(getattr(gait_state, "left_foot_start"))
    right_start = _to_pose(getattr(gait_state, "right_foot_start"))
    left_target = _to_pose(getattr(gait_state, "left_foot_target"))
    right_target = _to_pose(getattr(gait_state, "right_foot_target"))

    is_double_support = _is_double_support(gait_state)
    support_leg = getattr(gait_state, "support_leg", "left")

    if is_double_support:
        return FootTrajectoryState(left=left_start, right=right_start)

    swing_progress = _extract_swing_progress(gait_state)

    if support_leg == "left":
        return FootTrajectoryState(
            left=left_start,
            right=interpolate_foot_pose(
                start_xyz=right_start,
                target_xyz=right_target,
                s=swing_progress,
                step_height=step_height,
            ),
        )

    return FootTrajectoryState(
        left=interpolate_foot_pose(
            start_xyz=left_start,
            target_xyz=left_target,
            s=swing_progress,
            step_height=step_height,
        ),
        right=right_start,
    )


def _extract_swing_progress(gait_state: Any) -> float:
    """从较灵活的 gait_state 接口中读取摆动相位进度。"""

    candidate_names = (
        "swing_progress",
        "phase_progress",
        "phase_s",
        "progress",
        "s",
    )
    for name in candidate_names:
        if hasattr(gait_state, name):
            return _clamp01(float(getattr(gait_state, name)))

    if hasattr(gait_state, "support_blend"):
        return _clamp01(float(getattr(gait_state, "support_blend")))

    return 0.0


def _is_double_support(gait_state: Any) -> bool:
    """判断当前是否处于双支撑阶段。"""

    if hasattr(gait_state, "is_double_support"):
        return bool(getattr(gait_state, "is_double_support"))

    phase = str(getattr(gait_state, "phase", "")).lower()
    return "double_support" in phase


def _to_xyz_tuple(value: Any) -> Tuple[float, float, float]:
    """把 tuple/list/numpy 风格 xyz 输入转成普通 float 三元组。"""

    if isinstance(value, FootPose):
        return (value.x, value.y, value.z)

    if not hasattr(value, "__getitem__"):
        raise TypeError(f"Expected xyz-like input, got {type(value)!r}")

    return (float(value[0]), float(value[1]), float(value[2]))


def _to_pose(value: Any) -> FootPose:
    """将 xyz 风格输入转换成 `FootPose`。"""

    x, y, z = _to_xyz_tuple(value)
    return FootPose(x=x, y=y, z=z)


def _clamp01(value: float) -> float:
    """将标量截断到 [0, 1]。"""

    return max(0.0, min(1.0, float(value)))


def _horizontal_swing_progress(s: float) -> float:
    """让水平位移在离地后再开始，并在最终 touchdown 前完成。"""

    s_clamped = _clamp01(s)
    move_start = 0.15
    move_end = 0.72

    if s_clamped <= move_start:
        return 0.0
    if s_clamped >= move_end:
        return 1.0
    phase_progress = (s_clamped - move_start) / max(move_end - move_start, 1.0e-9)
    return quintic_interp(0.0, 1.0, phase_progress)


def _touchdown_clearance(step_height: float) -> float:
    """最终接地前保持的低空悬停高度。"""

    if step_height <= 0.0:
        return 0.0
    return max(0.001, 0.25 * float(step_height))


if __name__ == "__main__":
    @dataclass
    class FakeGaitState:
        phase: str
        support_leg: str
        is_double_support: bool
        left_foot_start: Tuple[float, float, float]
        right_foot_start: Tuple[float, float, float]
        left_foot_target: Tuple[float, float, float]
        right_foot_target: Tuple[float, float, float]
        support_blend: float = 0.0
        swing_progress: float = 0.0

    step_height_value = 0.04

    states = [
        FakeGaitState(
            phase="double_support_init",
            support_leg="left",
            is_double_support=True,
            left_foot_start=(0.00, 0.08, 0.00),
            right_foot_start=(0.00, -0.08, 0.00),
            left_foot_target=(0.00, 0.08, 0.00),
            right_foot_target=(0.00, -0.08, 0.00),
        ),
        FakeGaitState(
            phase="single_support",
            support_leg="left",
            is_double_support=False,
            left_foot_start=(0.00, 0.08, 0.00),
            right_foot_start=(0.00, -0.08, 0.00),
            left_foot_target=(0.00, 0.08, 0.00),
            right_foot_target=(0.08, -0.08, 0.00),
            swing_progress=0.25,
        ),
        FakeGaitState(
            phase="single_support",
            support_leg="left",
            is_double_support=False,
            left_foot_start=(0.00, 0.08, 0.00),
            right_foot_start=(0.00, -0.08, 0.00),
            left_foot_target=(0.00, 0.08, 0.00),
            right_foot_target=(0.08, -0.08, 0.00),
            swing_progress=0.50,
        ),
        FakeGaitState(
            phase="single_support",
            support_leg="right",
            is_double_support=False,
            left_foot_start=(0.08, 0.08, 0.00),
            right_foot_start=(0.04, -0.08, 0.00),
            left_foot_target=(0.12, 0.08, 0.00),
            right_foot_target=(0.04, -0.08, 0.00),
            swing_progress=0.75,
        ),
        FakeGaitState(
            phase="single_support",
            support_leg="right",
            is_double_support=False,
            left_foot_start=(0.08, 0.08, 0.00),
            right_foot_start=(0.04, -0.08, 0.00),
            left_foot_target=(0.12, 0.08, 0.00),
            right_foot_target=(0.04, -0.08, 0.00),
            swing_progress=0.90,
        ),
        FakeGaitState(
            phase="double_support_transfer",
            support_leg="right",
            is_double_support=True,
            left_foot_start=(0.12, 0.08, 0.00),
            right_foot_start=(0.04, -0.08, 0.00),
            left_foot_target=(0.12, 0.08, 0.00),
            right_foot_target=(0.04, -0.08, 0.00),
            support_blend=0.60,
        ),
    ]

    for state in states:
        result = generate_feet_targets(state, step_height=step_height_value)
        print(
            f"phase={state.phase:<24s} | support={state.support_leg:<5s} | "
            f"L=({result.left.x:.3f}, {result.left.y:.3f}, {result.left.z:.3f}) | "
            f"R=({result.right.x:.3f}, {result.right.y:.3f}, {result.right.z:.3f})"
        )
