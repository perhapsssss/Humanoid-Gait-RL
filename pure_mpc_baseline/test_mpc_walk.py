"""第一阶段 pure MPC 步行 baseline 主入口。

主流程：
1. 读取配置。
2. 初始化 PyBullet，并先让机器人在名义站姿下稳定。
3. 初始化 gait scheduler、足端轨迹、preview、运动学和 stabilizer。
4. 进入控制循环：
   base state -> gait scheduler -> foot trajectory -> preview -> IK -> stabilizer -> execute

当前版本的参数刻意偏保守，目标是先在 PyBullet 中稳定走出几步，
优先保证结构正确、链路打通，再考虑更激进的控制效果。
"""

from __future__ import annotations

import argparse
import csv
import time
from math import ceil, cos, degrees
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import pybullet as p

try:
    from pure_mpc_baseline.config import BaselineConfig, create_default_config
    from pure_mpc_baseline.foot_trajectory import generate_feet_targets
    from pure_mpc_baseline.gait_scheduler import GaitScheduler
    from pure_mpc_baseline.preview_controller import (
        PreviewController,
        PreviewControllerParams,
        make_com_reference,
    )
    from pure_mpc_baseline.pybullet_runner import (
        apply_joint_targets,
        check_fall,
        load_world_and_robot,
        read_base_state,
        reset_robot_pose,
        resolve_urdf_path,
    )
    from pure_mpc_baseline.robot_kinematics import (
        DEFAULT_STAND_POSE,
        LegGeometry,
        build_joint_targets,
    )
    from pure_mpc_baseline.stabilizer import StabilizerParams, stabilize_joint_targets
except ImportError:
    from config import BaselineConfig, create_default_config
    from foot_trajectory import generate_feet_targets
    from gait_scheduler import GaitScheduler
    from preview_controller import PreviewController, PreviewControllerParams, make_com_reference
    from pybullet_runner import (
        apply_joint_targets,
        check_fall,
        load_world_and_robot,
        read_base_state,
        reset_robot_pose,
        resolve_urdf_path,
    )
    from robot_kinematics import DEFAULT_STAND_POSE, LegGeometry, build_joint_targets
    from stabilizer import StabilizerParams, stabilize_joint_targets


def run_walk(
    render: bool = False,
    max_steps: Optional[int] = None,
    target_vx: Optional[float] = None,
) -> Dict[str, object]:
    """在 PyBullet 中运行保守版第一阶段 pure MPC baseline。"""

    cfg = create_default_config()
    command_vx = cfg.gait.target_vx if target_vx is None else max(0.0, float(target_vx))
    control_steps = int(ceil(cfg.gait.max_time / cfg.gait.control_dt)) if max_steps is None else int(max_steps)
    control_steps = max(1, control_steps)

    urdf_path = resolve_urdf_path(str(cfg.robot.urdf_path))
    episode = load_world_and_robot(urdf_path=urdf_path, render=render, sim_dt=cfg.gait.sim_dt)

    default_pose = _build_default_pose(cfg)
    reset_robot_pose(
        robot_id=episode.robot_id,
        joint_map=episode.joint_map,
        default_pose=default_pose,
        base_height=cfg.robot.nominal_base_height,
    )
    _settle_robot(episode.robot_id, episode.client_id, episode.joint_map, default_pose, cfg, render)

    stance = _measure_initial_stance(episode.robot_id, episode.link_map, episode.client_id)
    nominal_pelvis_z = _compute_nominal_pelvis_z(cfg)

    # 高层步态时序器。从机器人稳定后的真实站立步宽初始化。
    scheduler = GaitScheduler(
        control_dt=cfg.gait.control_dt,
        t_ss=cfg.gait.t_ss,
        t_ds=cfg.gait.t_ds,
        t_init=cfg.gait.t_init,
        t_end=cfg.gait.t_end,
        nominal_step_length=cfg.gait.nominal_step_length,
        nominal_step_width=stance["step_width"],
        preview_steps=cfg.preview.preview_steps,
        zmp_front_bound=cfg.preview.zmp_x_limit_front,
        zmp_back_bound=cfg.preview.zmp_x_limit_back,
        initial_left_foot=stance["left_foot_model"],
        initial_right_foot=stance["right_foot_model"],
    )

    # Preview 控制器在线运行，但第一阶段只把它当作很小的前馈项，
    # 这样更利于整条控制链先保持稳定、便于调试。
    preview_controller = PreviewController(
        PreviewControllerParams(
            dt=cfg.gait.control_dt,
            com_height=cfg.preview.com_height,
            gravity=cfg.preview.gravity,
            preview_time=cfg.preview.preview_time,
            preview_steps=cfg.preview.preview_steps,
            Qe=cfg.preview.Qe,
            Qx_pos=cfg.preview.Qx_pos,
            Qx_vel=cfg.preview.Qx_vel,
            Qx_acc=cfg.preview.Qx_acc,
            R=cfg.preview.R,
        )
    )

    geometry = LegGeometry(
        thigh_length=cfg.robot.thigh_length,
        shank_length=cfg.robot.shank_length,
        hip_lateral_offset=cfg.robot.hip_lateral_offset,
        nominal_base_height=cfg.robot.nominal_base_height,
        nominal_step_width=stance["step_width"],
    )
    stabilizer_params = StabilizerParams(
        kp_pitch=cfg.stabilizer.kp_pitch,
        kd_pitch=cfg.stabilizer.kd_pitch,
        pitch_fb_limit=cfg.stabilizer.pitch_fb_limit,
        kp_roll=cfg.stabilizer.kp_roll,
        kd_roll=cfg.stabilizer.kd_roll,
        roll_fb_limit=cfg.stabilizer.roll_fb_limit,
        ankle_pitch_ratio=cfg.stabilizer.ankle_pitch_ratio,
        hip_pitch_ratio=cfg.stabilizer.hip_pitch_ratio,
        hip_roll_ratio=cfg.stabilizer.hip_roll_ratio,
        ankle_roll_ratio=cfg.stabilizer.ankle_roll_ratio,
    )

    base_state = read_base_state(episode.robot_id)
    base_x_origin = float(base_state["base_pos"][0])
    preview_controller.reset(initial_com_x=0.0, initial_com_vx=float(base_state["base_lin_vel"][0]))

    pelvis_x_cmd = 0.0
    pelvis_z_cmd = nominal_pelvis_z
    substeps_per_control = max(1, int(round(cfg.gait.control_dt / cfg.gait.sim_dt)))

    initial_x = float(base_state["base_pos"][0])
    log_rows: List[Dict[str, object]] = []
    terminated_reason = "max_steps_reached"
    max_abs_roll_deg = 0.0
    max_abs_pitch_deg = 0.0
    survival_steps = 0

    try:
        for step in range(control_steps):
            sim_time = step * cfg.gait.control_dt

            # 1) 从 PyBullet 读取浮动基座状态。
            base_state = read_base_state(episode.robot_id)
            base_pos = base_state["base_pos"]
            base_lin_vel = base_state["base_lin_vel"]
            base_ang_vel = base_state["base_ang_vel"]
            roll = float(base_state["roll"])
            pitch = float(base_state["pitch"])
            roll_deg = degrees(roll)
            pitch_deg = degrees(pitch)
            max_abs_roll_deg = max(max_abs_roll_deg, abs(roll_deg))
            max_abs_pitch_deg = max(max_abs_pitch_deg, abs(pitch_deg))

            base_x_model = float(base_pos[0]) - base_x_origin

            # 2) 更新高层 gait 相位和脚步目标。
            gait_state = scheduler.update(sim_time, command_vx)
            swing_progress = _compute_swing_progress(
                sim_time=sim_time,
                gait_state=gait_state,
                step_start_time=scheduler.current_step_start_time,
                t_ss=cfg.gait.t_ss,
            )
            gait_state_for_feet = SimpleNamespace(**gait_state.__dict__, swing_progress=swing_progress)

            # 3) 将离散脚步目标转成连续的足底中心轨迹。
            effective_step_height = _compute_effective_step_height(
                sim_time=sim_time,
                gait_state=gait_state,
                cfg=cfg,
            )
            feet_targets = generate_feet_targets(
                gait_state=gait_state_for_feet,
                step_height=effective_step_height,
            )

            # 4) 在整个 horizon 上运行 preview 风格的 sagittal 控制器。
            com_ref_seq = make_com_reference(
                current_x=base_x_model,
                target_vx=command_vx,
                dt=cfg.gait.control_dt,
                horizon=cfg.preview.preview_steps,
            )
            preview_output = preview_controller.update(
                current_com_x=base_x_model,
                current_com_vx=float(base_lin_vel[0]),
                zmp_ref_seq=gait_state.zmp_ref_seq,
                com_ref_seq=com_ref_seq,
            )

            # 5) 为 IK 层生成保守的 pelvis 参考。
            desired_pelvis_x = _compute_conservative_pelvis_x(
                preview_output.com_x_ref,
                back_limit=cfg.control.pelvis_x_back_limit,
                front_limit=cfg.control.pelvis_x_front_limit,
            )
            pelvis_x_cmd += cfg.control.pelvis_x_alpha * (desired_pelvis_x - pelvis_x_cmd)
            pelvis_z_cmd += cfg.control.pelvis_z_alpha * (nominal_pelvis_z - pelvis_z_cmd)
            pelvis_z_cmd = _clamp(pelvis_z_cmd, cfg.control.pelvis_z_min, cfg.control.pelvis_z_max)

            # 6) 在简化局部模型中求解下肢 IK。
            joint_targets = build_joint_targets(
                pelvis_x=pelvis_x_cmd,
                pelvis_z=pelvis_z_cmd,
                left_foot_target=(feet_targets.left.x, feet_targets.left.y, feet_targets.left.z),
                right_foot_target=(feet_targets.right.x, feet_targets.right.y, feet_targets.right.z),
                geometry=geometry,
                support_leg=gait_state.support_leg,
                support_blend=gait_state.support_blend,
            )

            # 7) 在 IK 结果上叠加小幅低层 roll/pitch 补偿。
            stabilized_targets = stabilize_joint_targets(
                joint_targets=joint_targets,
                roll=roll,
                pitch=pitch,
                roll_rate=float(base_ang_vel[0]),
                pitch_rate=float(base_ang_vel[1]),
                params=stabilizer_params,
            )

            # 8) 通过 PyBullet POSITION_CONTROL 下发关节目标。
            apply_joint_targets(
                robot_id=episode.robot_id,
                joint_map=episode.joint_map,
                joint_targets=stabilized_targets,
                force=cfg.control.force,
                position_gain=cfg.control.position_gain,
                velocity_gain=cfg.control.velocity_gain,
            )

            # 9) 每个控制周期记录一条日志。
            log_rows.append(
                {
                    "step": step,
                    "sim_time": sim_time,
                    "support_leg": gait_state.support_leg,
                    "is_double_support": gait_state.is_double_support,
                    "phase": gait_state.phase,
                    "base_x": float(base_pos[0]),
                    "base_vx": float(base_lin_vel[0]),
                    "base_height": float(base_pos[2]),
                    "roll_deg": roll_deg,
                    "pitch_deg": pitch_deg,
                    "pelvis_x_cmd": pelvis_x_cmd,
                    "com_x_ref": preview_output.com_x_ref,
                    "zmp_x_cmd": preview_output.zmp_x_cmd,
                    "step_height_cmd": effective_step_height,
                    "left_foot_x": feet_targets.left.x,
                    "right_foot_x": feet_targets.right.x,
                }
            )

            # 10) 用更细的物理子步推进仿真。
            for _ in range(substeps_per_control):
                p.stepSimulation(physicsClientId=episode.client_id)
                if render:
                    time.sleep(cfg.gait.sim_dt)

            post_state = read_base_state(episode.robot_id)
            post_roll_deg = degrees(float(post_state["roll"]))
            post_pitch_deg = degrees(float(post_state["pitch"]))
            max_abs_roll_deg = max(max_abs_roll_deg, abs(post_roll_deg))
            max_abs_pitch_deg = max(max_abs_pitch_deg, abs(post_pitch_deg))

            survival_steps = step + 1
            if cfg.safety.terminate_on_fall and check_fall(
                base_pos=post_state["base_pos"],
                roll=float(post_state["roll"]),
                pitch=float(post_state["pitch"]),
                max_roll_deg=cfg.safety.max_roll_deg,
                max_pitch_deg=cfg.safety.max_pitch_deg,
                min_base_height=cfg.safety.min_base_height,
            ):
                terminated_reason = "fall_detected"
                base_state = post_state
                break
            base_state = post_state

        final_state = read_base_state(episode.robot_id)
        log_path = _save_csv_logs(log_rows, cfg.logging.output_dir) if cfg.logging.enable_csv else None

        summary = {
            "survival_steps": survival_steps,
            "forward_distance": float(final_state["base_pos"][0]) - initial_x,
            "final_x": float(final_state["base_pos"][0]),
            "final_height": float(final_state["base_pos"][2]),
            "final_pitch_deg": degrees(float(final_state["pitch"])),
            "final_roll_deg": degrees(float(final_state["roll"])),
            "max_abs_pitch_deg": max_abs_pitch_deg,
            "max_abs_roll_deg": max_abs_roll_deg,
            "terminated_reason": terminated_reason,
        }
        if log_path is not None:
            summary["csv_path"] = str(log_path)

        if cfg.logging.enable_debug_print:
            print("Walk summary:")
            for key, value in summary.items():
                print(f"  {key}: {value}")

        return summary
    finally:
        p.disconnect(physicsClientId=episode.client_id)


def _build_default_pose(cfg: BaselineConfig) -> Dict[str, float]:
    """构建行走开始前使用的名义站姿。"""

    default_pose = dict(DEFAULT_STAND_POSE)
    default_pose.update(
        {
            "left_hip_pitch": cfg.robot.hip_pitch,
            "left_knee_pitch": cfg.robot.knee_pitch,
            "left_ankle_pitch": cfg.robot.ankle_pitch,
            "left_hip_roll": cfg.robot.left_hip_roll,
            "left_ankle_roll": cfg.robot.left_ankle_roll,
            "right_hip_pitch": cfg.robot.hip_pitch,
            "right_knee_pitch": cfg.robot.knee_pitch,
            "right_ankle_pitch": cfg.robot.ankle_pitch,
            "right_hip_roll": cfg.robot.right_hip_roll,
            "right_ankle_roll": cfg.robot.right_ankle_roll,
        }
    )
    return default_pose


def _settle_robot(
    robot_id: int,
    client_id: int,
    joint_map: Dict[str, int],
    default_pose: Dict[str, float],
    cfg: BaselineConfig,
    render: bool,
) -> None:
    """在正式行走前，让机器人先在名义站姿下稳定一小段时间。"""

    for _ in range(120):
        apply_joint_targets(
            robot_id=robot_id,
            joint_map=joint_map,
            joint_targets=default_pose,
            force=cfg.control.force,
            position_gain=cfg.control.position_gain,
            velocity_gain=cfg.control.velocity_gain,
        )
        p.stepSimulation(physicsClientId=client_id)
        if render:
            time.sleep(cfg.gait.sim_dt)


def _measure_initial_stance(robot_id: int, link_map: Dict[str, int], client_id: int) -> Dict[str, object]:
    """测量稳定后的站姿，并转换到局部 IK 模型坐标系。"""

    left_pos = p.getLinkState(robot_id, link_map["left_foot_link"], physicsClientId=client_id)[0]
    right_pos = p.getLinkState(robot_id, link_map["right_foot_link"], physicsClientId=client_id)[0]

    left_model = (0.0, float(left_pos[1]), 0.0)
    right_model = (0.0, float(right_pos[1]), 0.0)
    step_width = abs(float(left_pos[1]) - float(right_pos[1]))

    return {
        "left_foot_model": left_model,
        "right_foot_model": right_model,
        "step_width": step_width,
    }


def _compute_nominal_pelvis_z(cfg: BaselineConfig) -> float:
    """为 IK 模型估计一个保守的 sagittal 平面 pelvis 高度。"""

    stance_height = (
        cfg.robot.thigh_length * cos(cfg.robot.hip_pitch)
        + cfg.robot.shank_length * cos(cfg.robot.hip_pitch + cfg.robot.knee_pitch)
        - 0.010
    )
    return _clamp(stance_height, cfg.control.pelvis_z_min, cfg.control.pelvis_z_max)


def _compute_conservative_pelvis_x(preview_com_x_ref: float, back_limit: float, front_limit: float) -> float:
    """把 preview 结果只作为小前馈，而不是主导命令。"""

    return _clamp(0.10 * float(preview_com_x_ref), -float(back_limit), float(front_limit))


def _compute_swing_progress(sim_time: float, gait_state: object, step_start_time: float, t_ss: float) -> float:
    """为足端轨迹层计算归一化单支撑进度。"""

    if bool(getattr(gait_state, "is_double_support", True)):
        return 0.0
    progress = (float(sim_time) - float(step_start_time)) / max(float(t_ss), 1.0e-9)
    return _clamp(progress, 0.0, 1.0)


def _compute_effective_step_height(sim_time: float, gait_state: object, cfg: BaselineConfig) -> float:
    """在行走开始后逐步引入摆动脚高度。

    第一阶段更适合使用非常保守的过渡：
    先以近似零抬脚的方式学会换支撑，再在后续几个 gait 周期里
    逐渐恢复一个很小的摆动高度。
    """

    if bool(getattr(gait_state, "is_double_support", True)):
        return 0.0

    walk_time = max(0.0, float(sim_time) - float(cfg.gait.t_init))
    ramp_duration = max(cfg.gait.t_ss + 2.0 * cfg.gait.t_ds, 1.0)
    ramp_scale = _clamp(walk_time / ramp_duration, 0.0, 1.0)
    return float(cfg.gait.step_height) * ramp_scale


def _save_csv_logs(log_rows: List[Dict[str, object]], output_dir: Path | str) -> Optional[Path]:
    """将控制周期日志保存为 CSV。"""

    if not log_rows:
        return None

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    csv_path = output_path / f"mpc_walk_log_{int(time.time())}.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=list(log_rows[0].keys()))
        writer.writeheader()
        writer.writerows(log_rows)

    return csv_path


def _clamp(value: float, lower: float, upper: float) -> float:
    """将标量截断到固定区间。"""

    return max(float(lower), min(float(upper), float(value)))


def _parse_args() -> argparse.Namespace:
    """构建命令行参数，用于快速运行 baseline。"""

    parser = argparse.ArgumentParser(description="在 PyBullet 中运行 pure MPC 步行 baseline。")
    parser.add_argument("--render", action="store_true", help="是否使用 PyBullet GUI 渲染。")
    parser.add_argument("--max-steps", type=int, default=None, help="控制循环运行的最大步数。")
    parser.add_argument("--target-vx", type=float, default=None, help="期望前进速度，单位 m/s。")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_walk(
        render=args.render,
        max_steps=args.max_steps,
        target_vx=args.target_vx,
    )

    # 运行示例：
    #   python pure_mpc_baseline/test_mpc_walk.py
    #   python pure_mpc_baseline/test_mpc_walk.py --render
    #   python pure_mpc_baseline/test_mpc_walk.py --max-steps 200 --target-vx 0.01
