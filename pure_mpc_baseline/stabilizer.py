"""pure MPC baseline 使用的最小姿态 stabilizer。

本模块只负责在其它模块给出的关节目标之上再叠加低层姿态补偿。
walking 的生成职责仍属于 `gait_scheduler.py`、`foot_trajectory.py`
和 `preview_controller.py`。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping


@dataclass
class StabilizerParams:
    """用于小幅姿态修正的反馈增益和分配比例。"""

    kp_pitch: float
    kd_pitch: float
    pitch_fb_limit: float
    kp_roll: float
    kd_roll: float
    roll_fb_limit: float
    ankle_pitch_ratio: float
    hip_pitch_ratio: float
    hip_roll_ratio: float
    ankle_roll_ratio: float


def stabilize_joint_targets(
    joint_targets: Mapping[str, float],
    roll: float,
    pitch: float,
    roll_rate: float,
    pitch_rate: float,
    params: StabilizerParams,
) -> Dict[str, float]:
    """对关节目标施加小幅 pitch/roll 反馈修正。

    说明：
    - stabilizer 只在已有运动规划附近做低层补偿。
    - walking 的生成属于 `gait_scheduler`、`foot_trajectory`
      和 `preview_controller`，不在本文件中完成。
    """

    stabilized = {joint_name: float(value) for joint_name, value in joint_targets.items()}

    pitch_feedback = -params.kp_pitch * float(pitch) - params.kd_pitch * float(pitch_rate)
    pitch_feedback = _clamp(pitch_feedback, -params.pitch_fb_limit, params.pitch_fb_limit)

    ankle_pitch_delta = params.ankle_pitch_ratio * pitch_feedback
    hip_pitch_delta = params.hip_pitch_ratio * pitch_feedback

    stabilized["left_ankle_pitch"] = stabilized.get("left_ankle_pitch", 0.0) + ankle_pitch_delta
    stabilized["right_ankle_pitch"] = stabilized.get("right_ankle_pitch", 0.0) + ankle_pitch_delta
    stabilized["left_hip_pitch"] = stabilized.get("left_hip_pitch", 0.0) + hip_pitch_delta
    stabilized["right_hip_pitch"] = stabilized.get("right_hip_pitch", 0.0) + hip_pitch_delta

    roll_feedback = -params.kp_roll * float(roll) - params.kd_roll * float(roll_rate)
    roll_feedback = _clamp(roll_feedback, -params.roll_fb_limit, params.roll_fb_limit)

    hip_roll_delta = params.hip_roll_ratio * roll_feedback
    ankle_roll_delta = params.ankle_roll_ratio * roll_feedback

    # 差分式 roll 修正：左右腿收到相反方向的更新。
    stabilized["left_hip_roll"] = stabilized.get("left_hip_roll", 0.0) + hip_roll_delta
    stabilized["right_hip_roll"] = stabilized.get("right_hip_roll", 0.0) - hip_roll_delta
    stabilized["left_ankle_roll"] = stabilized.get("left_ankle_roll", 0.0) + ankle_roll_delta
    stabilized["right_ankle_roll"] = stabilized.get("right_ankle_roll", 0.0) - ankle_roll_delta

    return stabilized


def _clamp(value: float, lower: float, upper: float) -> float:
    """将标量截断到固定区间。"""

    return max(float(lower), min(float(upper), float(value)))


if __name__ == "__main__":
    base_targets = {
        "left_hip_roll": 0.030,
        "left_hip_pitch": -0.180,
        "left_knee_pitch": 0.360,
        "left_ankle_pitch": -0.180,
        "left_ankle_roll": -0.020,
        "right_hip_roll": -0.030,
        "right_hip_pitch": -0.180,
        "right_knee_pitch": 0.360,
        "right_ankle_pitch": -0.180,
        "right_ankle_roll": 0.020,
    }

    params = StabilizerParams(
        kp_pitch=0.350,
        kd_pitch=0.030,
        pitch_fb_limit=0.100,
        kp_roll=0.300,
        kd_roll=0.025,
        roll_fb_limit=0.080,
        ankle_pitch_ratio=0.65,
        hip_pitch_ratio=0.35,
        hip_roll_ratio=0.45,
        ankle_roll_ratio=0.55,
    )

    corrected = stabilize_joint_targets(
        joint_targets=base_targets,
        roll=0.060,
        pitch=-0.040,
        roll_rate=0.120,
        pitch_rate=-0.080,
        params=params,
    )

    print("修正前：")
    for joint_name, value in base_targets.items():
        print(f"  {joint_name:>18s}: {value:+.4f}")

    print("\n修正后：")
    for joint_name, value in corrected.items():
        print(f"  {joint_name:>18s}: {value:+.4f}")
