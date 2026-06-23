"""第三阶段 residual RL 环境。

设计原则：
1. 复用 pure_mpc_baseline 作为 teacher / baseline；
2. residual action 只在 stabilizer 之后叠加；
3. 当 action = 0 时，环境行为应尽量接近 pure MPC baseline；
4. 不依赖 gymnasium，采用简单的 gym-like API。
"""

from __future__ import annotations

import time
from math import cos, degrees
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pybullet as p

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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

try:
    from mpc_guided_bc_ppo.action_wrapper import ActionSpec, apply_residual_action, decode_action, smooth_residual_action
    from mpc_guided_bc_ppo.observation_builder import build_observation
    from mpc_guided_bc_ppo.residual_config import ResidualConfig, create_default_residual_config
    from mpc_guided_bc_ppo.reward_design import compute_residual_reward
except ImportError:
    from action_wrapper import ActionSpec, apply_residual_action, decode_action, smooth_residual_action
    from observation_builder import build_observation
    from residual_config import ResidualConfig, create_default_residual_config
    from reward_design import compute_residual_reward


class ResidualMPCEnv:
    """基于 pure MPC baseline 的 residual RL 环境。"""

    def __init__(
        self,
        render: Optional[bool] = None,
        max_steps: Optional[int] = None,
        target_vx: Optional[float] = None,
        residual_config: Optional[ResidualConfig] = None,
    ) -> None:
        self.residual_cfg = residual_config or create_default_residual_config()
        self.baseline_cfg: Optional[BaselineConfig] = None

        self.render_override = render
        self.max_steps_override = max_steps
        self.target_vx_override = target_vx

        self.render = bool(self.residual_cfg.env.render if render is None else render)
        self.max_steps = int(self.residual_cfg.env.max_steps if max_steps is None else max_steps)
        self.target_vx = float(self.residual_cfg.env.target_vx if target_vx is None else target_vx)

        self.action_spec = ActionSpec(
            joint_names=tuple(self.residual_cfg.action.controlled_joints),
            roll_limit=float(self.residual_cfg.action.action_limit_roll),
            pitch_limit=float(self.residual_cfg.action.action_limit_pitch),
        )
        self.action_dim = len(self.action_spec.joint_names)

        self.episode = None
        self.scheduler: Optional[GaitScheduler] = None
        self.preview_controller: Optional[PreviewController] = None
        self.geometry: Optional[LegGeometry] = None
        self.stabilizer_params: Optional[StabilizerParams] = None

        self.base_x_origin = 0.0
        self.pelvis_x_cmd = 0.0
        self.pelvis_z_cmd = 0.0
        self.nominal_pelvis_z = 0.0
        self.step_count = 0
        self.last_done = False
        self.last_terminated_reason = "not_started"
        self.terrain_slope_deg = 0.0

        self.prev_applied_residual_action = {joint_name: 0.0 for joint_name in self.action_spec.joint_names}
        self.last_teacher_targets = {joint_name: 0.0 for joint_name in self.action_spec.joint_names}
        self.last_final_targets = {joint_name: 0.0 for joint_name in self.action_spec.joint_names}

    def reset(self) -> Tuple[np.ndarray, Dict[str, object]]:
        """重置环境并返回初始 observation 与 info。"""

        self.close()

        self.baseline_cfg = create_default_config()
        self.render = bool(self.residual_cfg.env.render if self.render_override is None else self.render_override)
        self.max_steps = int(self.residual_cfg.env.max_steps if self.max_steps_override is None else self.max_steps_override)
        self.target_vx = float(self.residual_cfg.env.target_vx if self.target_vx_override is None else self.target_vx_override)

        urdf_path = resolve_urdf_path(str(self.baseline_cfg.robot.urdf_path))
        self.episode = load_world_and_robot(
            urdf_path=urdf_path,
            render=self.render,
            sim_dt=self.baseline_cfg.gait.sim_dt,
        )

        default_pose = self._build_default_pose()
        self._reset_robot_pose(
            default_pose=default_pose,
            base_height=self.baseline_cfg.robot.nominal_base_height,
        )
        self._settle_robot(default_pose)

        stance = self._measure_initial_stance()
        self.nominal_pelvis_z = self._compute_nominal_pelvis_z()
        self.pelvis_x_cmd = 0.0
        self.pelvis_z_cmd = self.nominal_pelvis_z
        self.step_count = 0
        self.last_done = False
        self.last_terminated_reason = "running"
        self.prev_applied_residual_action = {joint_name: 0.0 for joint_name in self.action_spec.joint_names}

        self.scheduler = GaitScheduler(
            control_dt=self.baseline_cfg.gait.control_dt,
            t_ss=self.baseline_cfg.gait.t_ss,
            t_ds=self.baseline_cfg.gait.t_ds,
            t_init=self.baseline_cfg.gait.t_init,
            t_end=self.baseline_cfg.gait.t_end,
            nominal_step_length=self.baseline_cfg.gait.nominal_step_length,
            nominal_step_width=stance["step_width"],
            preview_steps=self.baseline_cfg.preview.preview_steps,
            zmp_front_bound=self.baseline_cfg.preview.zmp_x_limit_front,
            zmp_back_bound=self.baseline_cfg.preview.zmp_x_limit_back,
            initial_left_foot=stance["left_foot_model"],
            initial_right_foot=stance["right_foot_model"],
        )

        self.preview_controller = PreviewController(
            PreviewControllerParams(
                dt=self.baseline_cfg.gait.control_dt,
                com_height=self.baseline_cfg.preview.com_height,
                gravity=self.baseline_cfg.preview.gravity,
                preview_time=self.baseline_cfg.preview.preview_time,
                preview_steps=self.baseline_cfg.preview.preview_steps,
                Qe=self.baseline_cfg.preview.Qe,
                Qx_pos=self.baseline_cfg.preview.Qx_pos,
                Qx_vel=self.baseline_cfg.preview.Qx_vel,
                Qx_acc=self.baseline_cfg.preview.Qx_acc,
                R=self.baseline_cfg.preview.R,
            )
        )
        self.geometry = LegGeometry(
            thigh_length=self.baseline_cfg.robot.thigh_length,
            shank_length=self.baseline_cfg.robot.shank_length,
            hip_lateral_offset=self.baseline_cfg.robot.hip_lateral_offset,
            nominal_base_height=self.baseline_cfg.robot.nominal_base_height,
            nominal_step_width=stance["step_width"],
        )
        self.stabilizer_params = StabilizerParams(
            kp_pitch=self.baseline_cfg.stabilizer.kp_pitch,
            kd_pitch=self.baseline_cfg.stabilizer.kd_pitch,
            pitch_fb_limit=self.baseline_cfg.stabilizer.pitch_fb_limit,
            kp_roll=self.baseline_cfg.stabilizer.kp_roll,
            kd_roll=self.baseline_cfg.stabilizer.kd_roll,
            roll_fb_limit=self.baseline_cfg.stabilizer.roll_fb_limit,
            ankle_pitch_ratio=self.baseline_cfg.stabilizer.ankle_pitch_ratio,
            hip_pitch_ratio=self.baseline_cfg.stabilizer.hip_pitch_ratio,
            hip_roll_ratio=self.baseline_cfg.stabilizer.hip_roll_ratio,
            ankle_roll_ratio=self.baseline_cfg.stabilizer.ankle_roll_ratio,
        )

        base_state = self._read_base_state()
        self.base_x_origin = float(base_state["base_pos"][0])
        self.preview_controller.reset(initial_com_x=0.0, initial_com_vx=float(base_state["base_lin_vel"][0]))

        teacher_state = self._compute_teacher_chain(sim_time=0.0, base_state=base_state)
        joint_positions, joint_velocities = self._read_control_joint_states()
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
            pelvis_x_cmd=float(self.pelvis_x_cmd),
            pelvis_z_cmd=float(self.pelvis_z_cmd),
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
            slope_deg=float(self.terrain_slope_deg),
            observation_config=self.residual_cfg.observation,
            controlled_joints=self.action_spec.joint_names,
        )
        info = self._build_info(
            gait_state=teacher_state["gait_state"],
            preview_output=teacher_state["preview_output"],
            terminated_reason="reset",
            reward_terms={},
            disturbance_applied=False,
            disturbance_force=(0.0, 0.0, 0.0),
            disturbance_step=None,
        )
        return observation, info

    def step(self, action: Sequence[float]) -> Tuple[np.ndarray, float, bool, Dict[str, object]]:
        """执行一步 residual RL 控制。"""

        if self.episode is None or self.baseline_cfg is None:
            raise RuntimeError("环境尚未 reset，不能直接 step。")
        if self.last_done:
            raise RuntimeError("当前 episode 已结束，请先调用 reset。")

        base_state = self._read_base_state()
        sim_time = self.step_count * self.baseline_cfg.gait.control_dt

        # 1) 读取 base state
        # 2) scheduler.update(...)
        # 3) generate_feet_targets(...)
        # 4) preview_controller.update(...)
        # 5) 计算 pelvis_x_cmd / pelvis_z_cmd
        # 6) build_joint_targets(...)
        # 7) stabilize_joint_targets(...)
        teacher_state = self._compute_teacher_chain(sim_time=sim_time, base_state=base_state)

        # 8) decode_action(...)
        raw_action = np.asarray(action if action is not None else np.zeros(self.action_dim), dtype=np.float32)
        decoded_action = decode_action(raw_action, self.action_spec)
        smoothed_action = smooth_residual_action(
            prev_action_dict=self.prev_applied_residual_action,
            current_action_dict=decoded_action,
            alpha=self.residual_cfg.action.action_smoothing_alpha,
        )

        # 9) apply_residual_action(...)
        final_targets = apply_residual_action(
            base_joint_targets=teacher_state["stabilized_targets"],
            residual_action_dict=smoothed_action,
        )

        # 10) apply_joint_targets(...)
        self._apply_joint_targets(final_targets)

        disturbance_applied, disturbance_force, disturbance_step = self._maybe_apply_push_disturbance()

        # 11) stepSimulation(...)
        for _ in range(self._substeps_per_control()):
            p.stepSimulation(physicsClientId=self.episode.client_id)
            if self.render:
                time.sleep(self.baseline_cfg.gait.sim_dt)

        post_state = self._read_base_state()
        joint_positions, joint_velocities = self._read_control_joint_states()

        # 12) build_observation(...)
        observation = build_observation(
            base_pos=post_state["base_pos"],
            base_lin_vel=post_state["base_lin_vel"],
            base_ang_vel=post_state["base_ang_vel"],
            roll=float(post_state["roll"]),
            pitch=float(post_state["pitch"]),
            joint_positions=joint_positions,
            joint_velocities=joint_velocities,
            support_leg=teacher_state["gait_state"].support_leg,
            is_double_support=teacher_state["gait_state"].is_double_support,
            phase=teacher_state["gait_state"].phase,
            support_blend=teacher_state["gait_state"].support_blend,
            com_x_ref=float(teacher_state["preview_output"].com_x_ref),
            com_vx_ref=float(teacher_state["preview_output"].com_vx_ref),
            zmp_x_cmd=float(teacher_state["preview_output"].zmp_x_cmd),
            pelvis_x_cmd=float(self.pelvis_x_cmd),
            pelvis_z_cmd=float(self.pelvis_z_cmd),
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
            slope_deg=float(self.terrain_slope_deg),
            observation_config=self.residual_cfg.observation,
            controlled_joints=self.action_spec.joint_names,
        )

        terminated_reason = self._check_termination(post_state)
        done = terminated_reason != "running"

        # 13) compute_residual_reward(...)
        total_reward, reward_terms = compute_residual_reward(
            base_x=float(post_state["base_pos"][0]) - self.base_x_origin,
            base_vx=float(post_state["base_lin_vel"][0]),
            roll=float(post_state["roll"]),
            pitch=float(post_state["pitch"]),
            com_x_ref=float(teacher_state["preview_output"].com_x_ref),
            com_vx_ref=float(teacher_state["preview_output"].com_vx_ref),
            residual_action=smoothed_action,
            prev_residual_action=self.prev_applied_residual_action,
            terminated=terminated_reason == "fall_detected",
            reward_config=self.residual_cfg.reward,
            slope_deg=float(self.terrain_slope_deg),
        )

        info = self._build_info(
            gait_state=teacher_state["gait_state"],
            preview_output=teacher_state["preview_output"],
            terminated_reason=terminated_reason,
            reward_terms=reward_terms,
            disturbance_applied=disturbance_applied,
            disturbance_force=disturbance_force,
            disturbance_step=disturbance_step,
        )
        info.update(
            {
                "step_count": self.step_count,
                "roll_deg": degrees(float(post_state["roll"])),
                "pitch_deg": degrees(float(post_state["pitch"])),
                "base_x": float(post_state["base_pos"][0]),
                "base_vx": float(post_state["base_lin_vel"][0]),
                "base_height": float(post_state["base_pos"][2]),
                "slope_deg": float(self.terrain_slope_deg),
                "residual_action_raw": raw_action.tolist(),
                "residual_action_decoded": dict(decoded_action),
                "residual_action_applied": dict(smoothed_action),
                "teacher_joint_targets": {
                    joint_name: float(teacher_state["stabilized_targets"].get(joint_name, 0.0))
                    for joint_name in self.action_spec.joint_names
                },
                "final_joint_targets": {
                    joint_name: float(final_targets.get(joint_name, 0.0))
                    for joint_name in self.action_spec.joint_names
                },
            }
        )

        self.prev_applied_residual_action = dict(smoothed_action)
        self.last_teacher_targets = dict(teacher_state["stabilized_targets"])
        self.last_final_targets = dict(final_targets)
        self.step_count += 1
        self.last_done = done
        self.last_terminated_reason = terminated_reason

        return observation, float(total_reward), done, info

    def close(self) -> None:
        """关闭环境并断开 PyBullet。"""

        if self.episode is not None:
            p.disconnect(physicsClientId=self.episode.client_id)
        self.episode = None
        self.scheduler = None
        self.preview_controller = None
        self.geometry = None
        self.stabilizer_params = None
        self.last_done = False
        self.last_terminated_reason = "closed"

    def _read_base_state(self) -> Dict[str, object]:
        """读取当前 episode 自己的 floating-base 状态。

        这里显式绑定 `physicsClientId`，避免训练环境与评估环境同时存在时
        误读到其他 PyBullet client 的 base state。
        """

        if self.episode is None:
            raise RuntimeError("PyBullet episode 尚未初始化。")

        base_pos, base_orn = p.getBasePositionAndOrientation(
            self.episode.robot_id,
            physicsClientId=self.episode.client_id,
        )
        base_lin_vel, base_ang_vel = p.getBaseVelocity(
            self.episode.robot_id,
            physicsClientId=self.episode.client_id,
        )
        roll, pitch, yaw = p.getEulerFromQuaternion(base_orn)

        return {
            "base_pos": np.asarray(base_pos, dtype=float),
            "base_orn": np.asarray(base_orn, dtype=float),
            "base_lin_vel": np.asarray(base_lin_vel, dtype=float),
            "base_ang_vel": np.asarray(base_ang_vel, dtype=float),
            "roll": float(roll),
            "pitch": float(pitch),
            "yaw": float(yaw),
        }

    def _reset_robot_pose(self, default_pose: Mapping[str, float], base_height: float) -> None:
        """仅对当前 episode 的 robot 执行 reset。"""

        if self.episode is None:
            raise RuntimeError("PyBullet episode 尚未初始化。")

        p.resetBasePositionAndOrientation(
            self.episode.robot_id,
            [0.0, 0.0, float(base_height)],
            p.getQuaternionFromEuler([0.0, 0.0, 0.0]),
            physicsClientId=self.episode.client_id,
        )
        p.resetBaseVelocity(
            self.episode.robot_id,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            physicsClientId=self.episode.client_id,
        )

        for joint_name, joint_index in self.episode.joint_map.items():
            target = float(default_pose.get(joint_name, 0.0))
            p.resetJointState(
                self.episode.robot_id,
                joint_index,
                targetValue=target,
                targetVelocity=0.0,
                physicsClientId=self.episode.client_id,
            )

    def _apply_joint_targets(self, joint_targets: Mapping[str, float]) -> None:
        """仅对当前 episode 的 robot 下发关节目标。"""

        if self.episode is None or self.baseline_cfg is None:
            raise RuntimeError("PyBullet episode 或 baseline 配置尚未初始化。")

        for joint_name, target in joint_targets.items():
            if joint_name not in self.episode.joint_map:
                continue
            p.setJointMotorControl2(
                bodyUniqueId=self.episode.robot_id,
                jointIndex=self.episode.joint_map[joint_name],
                controlMode=p.POSITION_CONTROL,
                targetPosition=float(target),
                force=float(self.baseline_cfg.control.force),
                positionGain=float(self.baseline_cfg.control.position_gain),
                velocityGain=float(self.baseline_cfg.control.velocity_gain),
                physicsClientId=self.episode.client_id,
            )

    def _compute_teacher_chain(self, sim_time: float, base_state: Mapping[str, object]) -> Dict[str, object]:
        """执行一次 pure MPC teacher 主链，不包含 residual。"""

        if self.baseline_cfg is None or self.scheduler is None or self.preview_controller is None:
            raise RuntimeError("teacher 主链尚未初始化。")
        if self.geometry is None or self.stabilizer_params is None:
            raise RuntimeError("运动学或 stabilizer 尚未初始化。")

        base_pos = base_state["base_pos"]
        base_lin_vel = base_state["base_lin_vel"]
        base_ang_vel = base_state["base_ang_vel"]
        roll = float(base_state["roll"])
        pitch = float(base_state["pitch"])
        base_x_model = float(base_pos[0]) - self.base_x_origin

        gait_state = self.scheduler.update(sim_time, self.target_vx)
        swing_progress = self._compute_swing_progress(sim_time, gait_state, self.scheduler.current_step_start_time)
        gait_state_for_feet = SimpleNamespace(**gait_state.__dict__, swing_progress=swing_progress)
        effective_step_height = self._compute_effective_step_height(sim_time, gait_state)
        feet_targets = generate_feet_targets(gait_state_for_feet, effective_step_height)

        com_ref_seq = make_com_reference(
            current_x=base_x_model,
            target_vx=self.target_vx,
            dt=self.baseline_cfg.gait.control_dt,
            horizon=self.baseline_cfg.preview.preview_steps,
        )
        preview_output = self.preview_controller.update(
            current_com_x=base_x_model,
            current_com_vx=float(base_lin_vel[0]),
            zmp_ref_seq=gait_state.zmp_ref_seq,
            com_ref_seq=com_ref_seq,
        )

        desired_pelvis_x = self._compute_conservative_pelvis_x(preview_output.com_x_ref)
        self.pelvis_x_cmd += self.baseline_cfg.control.pelvis_x_alpha * (desired_pelvis_x - self.pelvis_x_cmd)
        self.pelvis_z_cmd += self.baseline_cfg.control.pelvis_z_alpha * (self.nominal_pelvis_z - self.pelvis_z_cmd)
        self.pelvis_z_cmd = self._clamp(
            self.pelvis_z_cmd,
            self.baseline_cfg.control.pelvis_z_min,
            self.baseline_cfg.control.pelvis_z_max,
        )

        joint_targets = build_joint_targets(
            pelvis_x=self.pelvis_x_cmd,
            pelvis_z=self.pelvis_z_cmd,
            left_foot_target=(feet_targets.left.x, feet_targets.left.y, feet_targets.left.z),
            right_foot_target=(feet_targets.right.x, feet_targets.right.y, feet_targets.right.z),
            geometry=self.geometry,
            support_leg=gait_state.support_leg,
            support_blend=gait_state.support_blend,
        )
        stabilized_targets = stabilize_joint_targets(
            joint_targets=joint_targets,
            roll=roll,
            pitch=pitch,
            roll_rate=float(base_ang_vel[0]),
            pitch_rate=float(base_ang_vel[1]),
            params=self.stabilizer_params,
        )

        return {
            "gait_state": gait_state,
            "feet_targets": feet_targets,
            "preview_output": preview_output,
            "joint_targets": joint_targets,
            "stabilized_targets": stabilized_targets,
        }

    def _build_default_pose(self) -> Dict[str, float]:
        """构建环境 reset 时使用的站立初始姿态。"""

        if self.baseline_cfg is None:
            raise RuntimeError("baseline 配置尚未初始化。")

        default_pose = dict(DEFAULT_STAND_POSE)
        default_pose.update(
            {
                "left_hip_pitch": self.baseline_cfg.robot.hip_pitch,
                "left_knee_pitch": self.baseline_cfg.robot.knee_pitch,
                "left_ankle_pitch": self.baseline_cfg.robot.ankle_pitch,
                "left_hip_roll": self.baseline_cfg.robot.left_hip_roll,
                "left_ankle_roll": self.baseline_cfg.robot.left_ankle_roll,
                "right_hip_pitch": self.baseline_cfg.robot.hip_pitch,
                "right_knee_pitch": self.baseline_cfg.robot.knee_pitch,
                "right_ankle_pitch": self.baseline_cfg.robot.ankle_pitch,
                "right_hip_roll": self.baseline_cfg.robot.right_hip_roll,
                "right_ankle_roll": self.baseline_cfg.robot.right_ankle_roll,
            }
        )
        return default_pose

    def _settle_robot(self, default_pose: Mapping[str, float]) -> None:
        """让机器人在 nominal 站姿下稳定一小段时间。"""

        if self.episode is None or self.baseline_cfg is None:
            raise RuntimeError("PyBullet episode 尚未初始化。")

        for _ in range(120):
            self._apply_joint_targets(default_pose)
            p.stepSimulation(physicsClientId=self.episode.client_id)
            if self.render:
                time.sleep(self.baseline_cfg.gait.sim_dt)

    def _measure_initial_stance(self) -> Dict[str, object]:
        """测量 settle 后的落脚宽度，并映射到局部 IK 模型坐标。"""

        if self.episode is None:
            raise RuntimeError("PyBullet episode 尚未初始化。")

        left_pos = p.getLinkState(
            self.episode.robot_id,
            self.episode.link_map["left_foot_link"],
            physicsClientId=self.episode.client_id,
        )[0]
        right_pos = p.getLinkState(
            self.episode.robot_id,
            self.episode.link_map["right_foot_link"],
            physicsClientId=self.episode.client_id,
        )[0]

        return {
            "left_foot_model": (0.0, float(left_pos[1]), 0.0),
            "right_foot_model": (0.0, float(right_pos[1]), 0.0),
            "step_width": abs(float(left_pos[1]) - float(right_pos[1])),
        }

    def _compute_nominal_pelvis_z(self) -> float:
        """估计 IK 使用的保守 pelvis 高度。"""

        if self.baseline_cfg is None:
            raise RuntimeError("baseline 配置尚未初始化。")

        stance_height = (
            self.baseline_cfg.robot.thigh_length * cos(self.baseline_cfg.robot.hip_pitch)
            + self.baseline_cfg.robot.shank_length
            * cos(self.baseline_cfg.robot.hip_pitch + self.baseline_cfg.robot.knee_pitch)
            - 0.010
        )
        return self._clamp(
            stance_height,
            self.baseline_cfg.control.pelvis_z_min,
            self.baseline_cfg.control.pelvis_z_max,
        )

    def _compute_conservative_pelvis_x(self, preview_com_x_ref: float) -> float:
        """将 preview 参考缩成小前馈，避免 residual 环境破坏 baseline 稳定性。"""

        if self.baseline_cfg is None:
            raise RuntimeError("baseline 配置尚未初始化。")

        return self._clamp(
            0.10 * float(preview_com_x_ref),
            -self.baseline_cfg.control.pelvis_x_back_limit,
            self.baseline_cfg.control.pelvis_x_front_limit,
        )

    def _compute_swing_progress(self, sim_time: float, gait_state: object, step_start_time: float) -> float:
        """计算单支撑归一化相位。"""

        if self.baseline_cfg is None:
            raise RuntimeError("baseline 配置尚未初始化。")
        if bool(getattr(gait_state, "is_double_support", True)):
            return 0.0
        progress = (float(sim_time) - float(step_start_time)) / max(self.baseline_cfg.gait.t_ss, 1.0e-9)
        return self._clamp(progress, 0.0, 1.0)

    def _compute_effective_step_height(self, sim_time: float, gait_state: object) -> float:
        """沿用 pure baseline 的保守抬脚高度渐进策略。"""

        if self.baseline_cfg is None:
            raise RuntimeError("baseline 配置尚未初始化。")
        if bool(getattr(gait_state, "is_double_support", True)):
            return 0.0

        walk_time = max(0.0, float(sim_time) - float(self.baseline_cfg.gait.t_init))
        ramp_duration = max(self.baseline_cfg.gait.t_ss + 2.0 * self.baseline_cfg.gait.t_ds, 1.0)
        ramp_scale = self._clamp(walk_time / ramp_duration, 0.0, 1.0)
        return float(self.baseline_cfg.gait.step_height) * ramp_scale

    def _read_control_joint_states(self) -> Tuple[Dict[str, float], Dict[str, float]]:
        """读取 residual 关键关节的当前位置和速度。"""

        if self.episode is None:
            raise RuntimeError("PyBullet episode 尚未初始化。")

        joint_positions: Dict[str, float] = {}
        joint_velocities: Dict[str, float] = {}
        for joint_name in self.action_spec.joint_names:
            joint_index = self.episode.joint_map[joint_name]
            joint_state = p.getJointState(
                self.episode.robot_id,
                joint_index,
                physicsClientId=self.episode.client_id,
            )
            joint_positions[joint_name] = float(joint_state[0])
            joint_velocities[joint_name] = float(joint_state[1])

        return joint_positions, joint_velocities

    def _substeps_per_control(self) -> int:
        """根据 pure baseline 的时间步长计算每个控制周期的物理子步数。"""

        if self.baseline_cfg is None:
            raise RuntimeError("baseline 配置尚未初始化。")
        return max(1, int(round(self.baseline_cfg.gait.control_dt / self.baseline_cfg.gait.sim_dt)))

    def _maybe_apply_push_disturbance(self) -> Tuple[bool, Tuple[float, float, float], Optional[int]]:
        """按配置注入一个外力扰动，用于扰动恢复实验。"""

        if self.episode is None:
            return False, (0.0, 0.0, 0.0), None

        env_cfg = self.residual_cfg.env
        if not env_cfg.inject_push_disturbance:
            return False, (0.0, 0.0, 0.0), None

        current_step = int(self.step_count)
        start_step = int(env_cfg.push_start_step)
        duration_steps = max(1, int(env_cfg.push_duration_steps))
        repeat_interval = max(0, int(env_cfg.push_repeat_interval))

        if current_step < start_step:
            return False, (0.0, 0.0, 0.0), None

        should_apply = False
        if repeat_interval == 0:
            should_apply = start_step <= current_step < start_step + duration_steps
        else:
            relative_step = current_step - start_step
            should_apply = (relative_step % repeat_interval) < duration_steps

        if not should_apply:
            return False, (0.0, 0.0, 0.0), None

        disturbance_force = (
            float(env_cfg.push_force_x),
            float(env_cfg.push_force_y),
            float(env_cfg.push_force_z),
        )
        force_frame = p.LINK_FRAME if bool(env_cfg.push_body_frame) else p.WORLD_FRAME

        p.applyExternalForce(
            objectUniqueId=self.episode.robot_id,
            linkIndex=-1,
            forceObj=list(disturbance_force),
            posObj=[0.0, 0.0, 0.0],
            flags=force_frame,
            physicsClientId=self.episode.client_id,
        )
        return True, disturbance_force, current_step

    def _check_termination(self, base_state: Mapping[str, object]) -> str:
        """检查 episode 是否结束，并返回结束原因。"""

        if self.baseline_cfg is None:
            raise RuntimeError("baseline 配置尚未初始化。")

        if check_fall(
            base_pos=base_state["base_pos"],
            roll=float(base_state["roll"]),
            pitch=float(base_state["pitch"]),
            max_roll_deg=self.baseline_cfg.safety.max_roll_deg,
            max_pitch_deg=self.baseline_cfg.safety.max_pitch_deg,
            min_base_height=self.baseline_cfg.safety.min_base_height,
        ):
            return "fall_detected"
        if self.step_count + 1 >= self.max_steps:
            return "max_steps_reached"
        return "running"

    def _build_info(
        self,
        gait_state: object,
        preview_output: object,
        terminated_reason: str,
        reward_terms: Mapping[str, float],
        disturbance_applied: bool,
        disturbance_force: Sequence[float],
        disturbance_step: Optional[int],
    ) -> Dict[str, object]:
        """组织调试信息。"""

        return {
            "support_leg": getattr(gait_state, "support_leg", "unknown"),
            "phase": getattr(gait_state, "phase", "unknown"),
            "com_x_ref": float(getattr(preview_output, "com_x_ref", 0.0)),
            "com_vx_ref": float(getattr(preview_output, "com_vx_ref", 0.0)),
            "zmp_x_cmd": float(getattr(preview_output, "zmp_x_cmd", 0.0)),
            "pelvis_x_cmd": float(self.pelvis_x_cmd),
            "pelvis_z_cmd": float(self.pelvis_z_cmd),
            "terminated_reason": terminated_reason,
            "is_double_support": bool(getattr(gait_state, "is_double_support", False)),
            "support_blend": float(getattr(gait_state, "support_blend", 0.0)),
            "reward_terms": dict(reward_terms),
            "disturbance_applied": bool(disturbance_applied),
            "disturbance_force": tuple(float(value) for value in disturbance_force),
            "disturbance_step": disturbance_step,
            "zero_action_baseline_check": bool(self.residual_cfg.env.zero_action_baseline_check),
        }

    def _clamp(self, value: float, lower: float, upper: float) -> float:
        """简单截断函数。"""

        return max(float(lower), min(float(upper), float(value)))


if __name__ == "__main__":
    env = ResidualMPCEnv(render=False)
    try:
        observation, info = env.reset()
        print("reset observation shape:", observation.shape)
        print("reset info:", {key: info[key] for key in ["support_leg", "phase", "terminated_reason"]})

        zero_action = np.zeros(env.action_dim, dtype=np.float32)
        for step in range(10):
            observation, reward, done, info = env.step(zero_action)
            print(
                f"step={step:02d} | reward={reward:+.4f} | done={done} | "
                f"phase={info['phase']} | support={info['support_leg']} | "
                f"com_x_ref={info['com_x_ref']:+.4f} | zmp_x_cmd={info['zmp_x_cmd']:+.4f}"
            )
            if done:
                break
    finally:
        env.close()


__all__ = [
    "ResidualMPCEnv",
]
