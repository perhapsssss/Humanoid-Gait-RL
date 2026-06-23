"""Residual 动作包装层。

本文件只负责三件事：
1. 将 PPO 输出的归一化动作解码为关节残差。
2. 对残差动作做简单平滑。
3. 将残差叠加到 pure MPC baseline 生成的稳定化关节目标上。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Sequence, Tuple

try:
    from mpc_guided_bc_ppo.residual_config import create_default_residual_config
except ImportError:
    from residual_config import create_default_residual_config


@dataclass(frozen=True)
class ActionSpec:
    """Residual 动作规格定义。"""

    joint_names: Tuple[str, ...]
    roll_limit: float
    pitch_limit: float


def build_default_action_spec() -> ActionSpec:
    """根据默认 residual 配置构建动作规格。"""

    cfg = create_default_residual_config()
    return ActionSpec(
        joint_names=tuple(cfg.action.controlled_joints),
        roll_limit=float(cfg.action.action_limit_roll),
        pitch_limit=float(cfg.action.action_limit_pitch),
    )


def decode_action(raw_action: Sequence[float], action_spec: ActionSpec) -> Dict[str, float]:
    """将归一化动作解码为关节残差字典。

    约定：
    - `raw_action` 长度必须与 `joint_names` 一致。
    - 输入动作默认来自 PPO，范围通常为 `[-1, 1]`。
    - roll 关节使用 `roll_limit`；
    - pitch 关节使用 `pitch_limit`。

    这里保留 roll 通道的保守权限，只对 pitch 通道稍微放宽，
    因为当前 5° 斜坡的主要失败模式是前扑，需要给髋/踝 pitch 更多纠偏余量。
    """

    action_values = tuple(float(value) for value in raw_action)
    if len(action_values) != len(action_spec.joint_names):
        raise ValueError(
            f"动作维度不匹配：期望 {len(action_spec.joint_names)} 维，"
            f"实际得到 {len(action_values)} 维。"
        )

    residual_action: Dict[str, float] = {}
    for joint_name, value in zip(action_spec.joint_names, action_values):
        clipped_value = _clamp(value, -1.0, 1.0)
        limit = _joint_limit(joint_name, action_spec)
        residual_action[joint_name] = clipped_value * limit

    return residual_action


def apply_residual_action(
    base_joint_targets: Mapping[str, float],
    residual_action_dict: Mapping[str, float],
) -> Dict[str, float]:
    """将 residual 动作叠加到 baseline 关节目标上。

    严格遵循第三阶段的 residual RL 形式：
    `q_final = q_mpc_stabilized + delta_q_rl`
    """

    final_targets = {joint_name: float(value) for joint_name, value in base_joint_targets.items()}
    for joint_name, residual in residual_action_dict.items():
        final_targets[joint_name] = final_targets.get(joint_name, 0.0) + float(residual)
    return final_targets


def smooth_residual_action(
    prev_action_dict: Mapping[str, float],
    current_action_dict: Mapping[str, float],
    alpha: float,
) -> Dict[str, float]:
    """对 residual 动作做一阶平滑。"""

    blend = _clamp(float(alpha), 0.0, 1.0)
    joint_names = set(prev_action_dict.keys()) | set(current_action_dict.keys())

    smoothed: Dict[str, float] = {}
    for joint_name in joint_names:
        prev_value = float(prev_action_dict.get(joint_name, 0.0))
        current_value = float(current_action_dict.get(joint_name, 0.0))
        smoothed[joint_name] = (1.0 - blend) * prev_value + blend * current_value

    return smoothed


def _joint_limit(joint_name: str, action_spec: ActionSpec) -> float:
    """根据关节名称返回对应的残差幅值上限。"""

    if joint_name.endswith("_roll"):
        return float(action_spec.roll_limit)
    if joint_name.endswith("_pitch"):
        return float(action_spec.pitch_limit)
    raise ValueError(f"不支持的 residual 关节类型：{joint_name}")


def _clamp(value: float, lower: float, upper: float) -> float:
    """将标量截断到指定区间。"""

    return max(float(lower), min(float(upper), float(value)))


if __name__ == "__main__":
    action_spec = build_default_action_spec()
    raw_action = [0.80, -0.60, 0.25, -0.20, 0.50, -0.50, 1.20, -1.50]

    decoded_action = decode_action(raw_action, action_spec)
    smoothed_action = smooth_residual_action(
        prev_action_dict={joint_name: 0.0 for joint_name in action_spec.joint_names},
        current_action_dict=decoded_action,
        alpha=0.20,
    )
    base_joint_targets = {joint_name: 0.10 for joint_name in action_spec.joint_names}
    final_joint_targets = apply_residual_action(base_joint_targets, smoothed_action)

    print("原始 raw_action：")
    print(raw_action)

    print("\n解码后的 residual_action_dict：")
    for joint_name in action_spec.joint_names:
        print(f"{joint_name}: {decoded_action[joint_name]:+.4f}")

    print("\n平滑后的 residual_action_dict：")
    for joint_name in action_spec.joint_names:
        print(f"{joint_name}: {smoothed_action[joint_name]:+.4f}")

    print("\n叠加残差后的 final_joint_targets：")
    for joint_name in action_spec.joint_names:
        print(f"{joint_name}: {final_joint_targets[joint_name]:+.4f}")


__all__ = [
    "ActionSpec",
    "build_default_action_spec",
    "decode_action",
    "apply_residual_action",
    "smooth_residual_action",
]
