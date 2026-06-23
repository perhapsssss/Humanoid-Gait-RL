"""pure MPC 步行 baseline 的统一配置模块。

本模块刻意保持自包含，方便后续组件直接导入共享参数，
而不依赖任何旧项目代码。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class RobotConfig:
    """12 自由度下肢机器人的几何参数与名义站姿。"""

    urdf_path: Path = field(default_factory=lambda: Path("humanoid_12dof_fullbody.urdf"))
    thigh_length: float = 0.320
    shank_length: float = 0.320
    hip_lateral_offset: float = 0.090
    foot_height: float = 0.045
    nominal_base_height: float = 0.780
    nominal_ankle_height: float = 0.080
    nominal_step_width: float = 0.160

    # 一个略微屈膝、更加稳定的名义初始站姿。
    hip_pitch: float = -0.180
    knee_pitch: float = 0.360
    ankle_pitch: float = -0.180
    left_hip_roll: float = 0.030
    right_hip_roll: float = -0.030
    left_ankle_roll: float = -0.020
    right_ankle_roll: float = 0.020


@dataclass
class GaitConfig:
    """慢速平地行走使用的时序与名义步态参数。"""

    sim_dt: float = 1.0 / 240.0
    control_dt: float = 0.050
    t_ss: float = 0.700
    t_ds: float = 0.200
    t_init: float = 1.000
    t_end: float = 1.000
    nominal_step_length: float = 0.006
    nominal_step_width: float = 0.160
    step_height: float = 0.004
    target_vx: float = 0.010
    max_time: float = 20.000


@dataclass
class PreviewConfig:
    """基于保守 LIPM 设置的 preview 控制器参数。"""

    com_height: float = 0.700
    gravity: float = 9.81
    preview_time: float = 2.000
    preview_steps: int = 40
    Qe: float = 1.0e6
    Qx_pos: float = 1.0
    Qx_vel: float = 1.0e-2
    Qx_acc: float = 1.0e-4
    R: float = 1.0e-6
    zmp_x_limit_front: float = 0.080
    zmp_x_limit_back: float = 0.050
    enable_lateral_channel: bool = False


@dataclass
class ControlConfig:
    """低层命令限幅与 pelvis 平滑参数。"""

    force: float = 80.0
    position_gain: float = 0.45
    velocity_gain: float = 0.90
    pelvis_x_alpha: float = 0.05
    pelvis_z_alpha: float = 0.08
    pelvis_x_front_limit: float = 0.015
    pelvis_x_back_limit: float = 0.005
    pelvis_z_min: float = 0.600
    pelvis_z_max: float = 0.715


@dataclass
class StabilizerConfig:
    """用于分配姿态修正的 pitch/roll 反馈增益。"""

    kp_pitch: float = 0.100
    kd_pitch: float = 0.010
    pitch_fb_limit: float = 0.030
    kp_roll: float = 0.100
    kd_roll: float = 0.010
    roll_fb_limit: float = 0.030
    ankle_pitch_ratio: float = 0.55
    hip_pitch_ratio: float = 0.45
    hip_roll_ratio: float = 0.45
    ankle_roll_ratio: float = 0.55


@dataclass
class SafetyConfig:
    """仿真阶段失败检测使用的简单安全阈值。"""

    max_pitch_deg: float = 18.0
    max_roll_deg: float = 15.0
    min_base_height: float = 0.550
    terminate_on_fall: bool = True


@dataclass
class LoggingConfig:
    """调试与实验记录使用的日志开关。"""

    enable_csv: bool = True
    enable_plot: bool = False
    enable_debug_print: bool = True
    log_interval_steps: int = 10
    output_dir: Path = field(default_factory=lambda: Path("pure_mpc_baseline") / "outputs")


@dataclass
class BaselineConfig:
    """供所有 baseline 模块共享的顶层配置容器。"""

    robot: RobotConfig = field(default_factory=RobotConfig)
    gait: GaitConfig = field(default_factory=GaitConfig)
    preview: PreviewConfig = field(default_factory=PreviewConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    stabilizer: StabilizerConfig = field(default_factory=StabilizerConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def create_default_config() -> BaselineConfig:
    """创建适用于第一阶段 MPC 行走的保守默认配置。"""

    robot = RobotConfig()
    gait = GaitConfig(nominal_step_width=robot.nominal_step_width)

    preview = PreviewConfig(
        com_height=robot.nominal_base_height - robot.nominal_ankle_height,
    )
    preview.preview_steps = max(1, int(round(preview.preview_time / gait.control_dt)))

    control = ControlConfig(
        pelvis_z_min=0.600,
        pelvis_z_max=0.640,
    )

    safety = SafetyConfig(min_base_height=robot.nominal_base_height - 0.230)

    return BaselineConfig(
        robot=robot,
        gait=gait,
        preview=preview,
        control=control,
        stabilizer=StabilizerConfig(),
        safety=safety,
        logging=LoggingConfig(),
    )


__all__ = [
    "RobotConfig",
    "GaitConfig",
    "PreviewConfig",
    "ControlConfig",
    "StabilizerConfig",
    "SafetyConfig",
    "LoggingConfig",
    "BaselineConfig",
    "create_default_config",
]
