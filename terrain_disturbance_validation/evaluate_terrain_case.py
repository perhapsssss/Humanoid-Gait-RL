"""地形与扰动验证统一地形场景评估入口。

本文件只做场景包装、调用、评估和对比：
1. 不重写控制器；
2. 复用 `ResidualMPCEnv`、checkpoint 加载和策略回放逻辑；
3. 在不同地形和扰动开关下统一评估 pure MPC 与 residual PPO。
"""

from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

import numpy as np
import pybullet as p

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MAINLINE_DRL_DIR = PROJECT_ROOT / "mpc_guided_drl"
LEGACY_DRL_EXTRAS_DIR = PROJECT_ROOT / "archive" / "legacy_drl_extras"

# 地形与扰动验证只负责场景包装与统一评估。
# 项目收拢后，主线 residual 控制链保留在 `mpc_guided_drl/`，
# 而旧的抗扰恢复脚本被归档到了 `archive/legacy_drl_extras/`。
# 这里显式补上两条搜索路径，只修复导入，不改控制器或评估逻辑。
for extra_dir in (MAINLINE_DRL_DIR, LEGACY_DRL_EXTRAS_DIR):
    if extra_dir.exists() and str(extra_dir) not in sys.path:
        sys.path.insert(0, str(extra_dir))

import mpc_guided_drl.residual_env as residual_env_module
from mpc_guided_drl.run_trained_policy import (
    build_policy_from_checkpoint,
    build_residual_config_from_checkpoint,
    load_checkpoint,
)
from mpc_guided_drl.observation_builder import build_observation
from mpc_guided_drl.train_residual_ppo import (
    ActorCritic,
    build_episode_summary,
    read_env_base_state,
    select_policy_action,
)

try:
    from mpc_guided_drl.evaluate_disturbance_recovery import (
        RECOVERY_BASE_HEIGHT_MIN,
        RECOVERY_HOLD_STEPS,
        RECOVERY_PITCH_ROLL_LIMIT_DEG,
    )
except ImportError:
    from evaluate_disturbance_recovery import (
        RECOVERY_BASE_HEIGHT_MIN,
        RECOVERY_HOLD_STEPS,
        RECOVERY_PITCH_ROLL_LIMIT_DEG,
    )

from terrain_disturbance_validation.terrain_builder import build_terrain
from terrain_disturbance_validation.terrain_config import TerrainExperimentConfig
from terrain_disturbance_validation.terrain_types import (
    create_flat_config,
    create_rough_config,
    create_slope_config,
    create_stairs_config,
)

SLOPE_INIT_PITCH_GAIN = 0.65
SLOPE_INIT_BASE_LIFT_BASE = 0.016
SLOPE_INIT_BASE_LIFT_PER_DEG = 0.0015
SLOPE_INIT_BASE_LIFT_MAX = 0.030
SLOPE_INIT_SETTLE_STEPS = 45

SLOPE_REF_MIN_T_INIT = 0.20
SLOPE_REF_T_INIT_REDUCTION_PER_DEG = 0.16
SLOPE_REF_MIN_TARGET_VX_SCALE = 1.00
SLOPE_REF_TARGET_VX_SCALE_PER_DEG = 0.00
SLOPE_REF_MIN_STEP_LENGTH_SCALE = 0.25
SLOPE_REF_STEP_LENGTH_SCALE_PER_DEG = 0.15
SLOPE_REF_MAX_EXTRA_T_DS = 0.00
SLOPE_REF_EXTRA_T_DS_PER_DEG = 0.000
SLOPE_REF_MAX_STEP_HEIGHT_ADD = 0.000
SLOPE_REF_STEP_HEIGHT_ADD_PER_DEG = 0.0000
SLOPE_REF_PELVIS_X_BIAS_MAX = 0.012
SLOPE_REF_PELVIS_X_BIAS_PER_DEG = 0.0025
SLOPE_REF_PITCH_BIAS_MAX_DEG = 0.50
SLOPE_REF_PITCH_BIAS_PER_DEG = 0.10


def evaluate_pure_mpc_terrain_case(
    terrain_config: TerrainExperimentConfig,
    max_steps: Optional[int] = None,
    render: bool = False,
) -> Dict[str, Any]:
    """在指定地形与扰动条件下评估 pure MPC。"""

    return _evaluate_terrain_case(
        mode="pure_mpc",
        terrain_config=terrain_config,
        max_steps=max_steps,
        checkpoint=None,
        deterministic=True,
        render=render,
    )


def evaluate_residual_terrain_case(
    terrain_config: TerrainExperimentConfig,
    max_steps: Optional[int] = None,
    checkpoint: Optional[str] = None,
    deterministic: bool = True,
    render: bool = False,
) -> Dict[str, Any]:
    """在指定地形与扰动条件下评估 residual PPO。"""

    if checkpoint is None:
        raise ValueError("residual 模式下必须提供 checkpoint。")

    return _evaluate_terrain_case(
        mode="residual",
        terrain_config=terrain_config,
        max_steps=max_steps,
        checkpoint=checkpoint,
        deterministic=deterministic,
        render=render,
    )


def _evaluate_terrain_case(
    mode: str,
    terrain_config: TerrainExperimentConfig,
    max_steps: Optional[int],
    checkpoint: Optional[str],
    deterministic: bool,
    render: bool,
) -> Dict[str, Any]:
    """统一的地形与扰动验证场景评估实现。"""

    residual_cfg, policy = _build_runtime_components(
        mode=mode,
        terrain_config=terrain_config,
        max_steps=max_steps,
        checkpoint=checkpoint,
        deterministic=deterministic,
    )

    with _patched_terrain_loader(terrain_config):
        env = residual_env_module.ResidualMPCEnv(
            render=bool(render),
            max_steps=residual_cfg.env.max_steps,
            target_vx=residual_cfg.env.target_vx,
            residual_config=residual_cfg,
        )

        was_training = bool(policy.training) if policy is not None else False
        if policy is not None:
            policy.eval()

        try:
            observation, _ = env.reset()
            env.terrain_slope_deg = float(terrain_config.slope_deg) if terrain_config.terrain_type == "slope" else 0.0
            if terrain_config.terrain_type == "slope":
                # 地形与扰动验证场景初始化修正：
                # 这里不改控制器，只在场景层对坡地做 base 姿态/高度/接触稳定修正，
                # 避免“把平地站姿直接放到斜坡上”导致的非控制器失稳。
                observation = apply_slope_aware_initial_pose(env, terrain_config)
                observation = apply_slope_reference_compensation(env, terrain_config, observation)

            initial_state = read_env_base_state(env)
            initial_base_x = float(env.base_x_origin)
            total_reward = 0.0
            max_abs_pitch_deg = abs(float(np.degrees(float(initial_state["pitch"]))))
            max_abs_roll_deg = abs(float(np.degrees(float(initial_state["roll"]))))
            disturbance_applied_step = -1
            recovery_success = False
            recovery_steps = -1
            recovery_hold_counter = 0
            last_info: Dict[str, Any] = {"terminated_reason": "not_started"}

            while True:
                if mode == "pure_mpc":
                    action = np.zeros(env.action_dim, dtype=np.float32)
                else:
                    action = select_policy_action(
                        policy=policy,
                        observation=np.asarray(observation, dtype=np.float32),
                        deterministic=deterministic,
                    )

                observation, reward, done, info = env.step(action)
                total_reward += float(reward)
                last_info = info

                pitch_deg = float(info.get("pitch_deg", 0.0))
                roll_deg = float(info.get("roll_deg", 0.0))
                base_height = float(info.get("base_height", 0.0))
                current_step = int(info.get("step_count", env.step_count))

                max_abs_pitch_deg = max(max_abs_pitch_deg, abs(pitch_deg))
                max_abs_roll_deg = max(max_abs_roll_deg, abs(roll_deg))

                if disturbance_applied_step < 0 and bool(info.get("disturbance_applied", False)):
                    disturbance_applied_step = int(info.get("disturbance_step", current_step))

                if terrain_config.inject_push_disturbance and disturbance_applied_step >= 0:
                    satisfies_recovery = (
                        str(info.get("terminated_reason", "running")) != "fall_detected"
                        and abs(pitch_deg) <= RECOVERY_PITCH_ROLL_LIMIT_DEG
                        and abs(roll_deg) <= RECOVERY_PITCH_ROLL_LIMIT_DEG
                        and base_height >= RECOVERY_BASE_HEIGHT_MIN
                    )
                    if satisfies_recovery:
                        recovery_hold_counter += 1
                        if recovery_hold_counter >= RECOVERY_HOLD_STEPS and not recovery_success:
                            recovery_success = True
                            recovery_steps = current_step - disturbance_applied_step
                    else:
                        recovery_hold_counter = 0

                if done:
                    break

            final_state = read_env_base_state(env)
            core_summary = build_episode_summary(
                initial_base_x=initial_base_x,
                total_reward=total_reward,
                survival_steps=env.step_count,
                terminated_reason=str(last_info.get("terminated_reason", "unknown")),
                final_base_state=final_state,
                max_abs_pitch_deg=max_abs_pitch_deg,
                max_abs_roll_deg=max_abs_roll_deg,
            )
            summary = _augment_summary(
                core_summary=core_summary,
                mode=mode,
                deterministic=deterministic,
                terrain_config=terrain_config,
            )
            if terrain_config.inject_push_disturbance:
                summary["disturbance_applied_step"] = int(disturbance_applied_step)
                summary["recovery_success"] = bool(recovery_success)
                summary["recovery_steps"] = int(recovery_steps)
            return summary
        finally:
            if policy is not None and was_training:
                policy.train()
            env.close()


def apply_slope_aware_initial_pose(
    env: Any,
    terrain_config: TerrainExperimentConfig,
    settle_steps: int = SLOPE_INIT_SETTLE_STEPS,
) -> np.ndarray:
    """对坡地场景应用 slope-aware 初始化修正。

    说明：
    - 这是地形与扰动验证场景层的初始化修正，不修改控制器逻辑；
    - 目的是避免“平地站姿直接放到斜坡上”导致的非控制器失稳；
    - 只对 `terrain_type == "slope"` 生效。
    """

    if terrain_config.terrain_type != "slope":
        return _rebuild_reset_observation(env)

    if env.episode is None:
        raise RuntimeError("环境 episode 尚未初始化。")

    base_state = read_env_base_state(env)
    slope_deg = float(terrain_config.slope_deg)
    # 地形与扰动验证只修场景初始化，不改控制器。
    # 这里要把 base 姿态沿坡面对齐，避免把平地站姿直接“硬放”到斜坡上。
    #
    # 注意：
    # - terrain_builder 里定义 `slope_deg > 0` 表示沿 +x 上坡；
    # - 但在当前 PyBullet/机器人 base Euler pitch 约定下，
    #   要让机身沿坡面对齐，实际需要给 base 一个反号的 pitch。
    # 因此这里使用“与坡度幅值线性关联、但按机器人 pitch 坐标约定取反号”的保守版本。
    aligned_pitch_deg = -slope_deg * SLOPE_INIT_PITCH_GAIN
    pitch_comp_rad = np.deg2rad(aligned_pitch_deg)
    base_height_lift = min(
        SLOPE_INIT_BASE_LIFT_MAX,
        SLOPE_INIT_BASE_LIFT_BASE + SLOPE_INIT_BASE_LIFT_PER_DEG * abs(slope_deg),
    )

    target_position = [
        float(base_state["base_pos"][0]),
        float(base_state["base_pos"][1]),
        float(base_state["base_pos"][2]) + base_height_lift,
    ]
    target_orientation = p.getQuaternionFromEuler([0.0, float(pitch_comp_rad), 0.0])

    p.resetBasePositionAndOrientation(
        env.episode.robot_id,
        target_position,
        target_orientation,
        physicsClientId=env.episode.client_id,
    )
    p.resetBaseVelocity(
        env.episode.robot_id,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        physicsClientId=env.episode.client_id,
    )

    # 继续使用环境已有的站立目标，让机器人在坡面上完成短暂接触稳定。
    stand_pose = env._build_default_pose()
    for _ in range(max(1, int(settle_steps))):
        env._apply_joint_targets(stand_pose)
        p.stepSimulation(physicsClientId=env.episode.client_id)

    # 静置结束后再次清零基座速度，避免把接触收敛阶段的残余速度带入正式实验。
    p.resetBaseVelocity(
        env.episode.robot_id,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        physicsClientId=env.episode.client_id,
    )

    settled_state = read_env_base_state(env)
    env.base_x_origin = float(settled_state["base_pos"][0])

    if getattr(env, "preview_controller", None) is not None:
        env.preview_controller.reset(
            initial_com_x=0.0,
            initial_com_vx=float(settled_state["base_lin_vel"][0]),
        )

    # 保持保守的骨盆参考，避免沿用坡地修正前的状态。
    if hasattr(env, "pelvis_x_cmd"):
        env.pelvis_x_cmd = 0.0
    if hasattr(env, "pelvis_z_cmd") and hasattr(env, "nominal_pelvis_z"):
        env.pelvis_z_cmd = float(env.nominal_pelvis_z)

    return _rebuild_reset_observation(env, base_state=settled_state)


def apply_slope_reference_compensation(
    env: Any,
    terrain_config: TerrainExperimentConfig,
    observation: Optional[np.ndarray] = None,
) -> np.ndarray:
    """对坡地场景应用轻量的 slope-aware reference compensation。

    说明：
    - 这是地形与扰动验证场景层的高层参考补偿，不修改 pure_mpc_baseline 或
      mpc_guided_drl 中的控制器主体。
    - 目标是避免“平地参考直接拿去跑坡地”，给坡地场景一个更合理的
      高层参考起点，优先帮助 5° 左右的保守坡地验证。
    - 补偿只在 `terrain_type == "slope"` 时生效；平地、台阶、粗糙地面保持原逻辑。
    """

    if terrain_config.terrain_type != "slope":
        return observation if observation is not None else _rebuild_reset_observation(env)

    if env.baseline_cfg is None or env.scheduler is None:
        return observation if observation is not None else _rebuild_reset_observation(env)

    slope_deg = float(terrain_config.slope_deg)
    abs_slope_deg = abs(slope_deg)
    if abs_slope_deg <= 1.0e-9:
        return observation if observation is not None else _rebuild_reset_observation(env)

    # 地形与扰动验证场景层的轻量参考补偿：
    # 1. 在更陡的坡地上，缩短初始静站时间，避免平地初始化参考在坡地上持续“站着前扑”；
    # 2. 缩小名义步长，给坡地一个更保守的高层节奏；
    # 3. 给 pelvis_x 一个沿坡向前的小前馈偏置，帮助 CoM 更早向上坡方向建立支撑；
    # 4. 给 stabilizer 使用的 pitch 参考一个很小的坡地偏置，但只在包装层里做，
    #    不改 stabilizer 本体。
    original_t_init = float(env.baseline_cfg.gait.t_init)
    original_target_vx = float(env.target_vx)
    original_step_length = float(env.baseline_cfg.gait.nominal_step_length)
    original_t_ds = float(env.baseline_cfg.gait.t_ds)
    original_step_height = float(env.baseline_cfg.gait.step_height)

    compensated_t_init = max(
        SLOPE_REF_MIN_T_INIT,
        original_t_init - SLOPE_REF_T_INIT_REDUCTION_PER_DEG * abs_slope_deg,
    )
    target_vx_scale = max(
        SLOPE_REF_MIN_TARGET_VX_SCALE,
        1.0 - SLOPE_REF_TARGET_VX_SCALE_PER_DEG * abs_slope_deg,
    )
    step_length_scale = max(
        SLOPE_REF_MIN_STEP_LENGTH_SCALE,
        1.0 - SLOPE_REF_STEP_LENGTH_SCALE_PER_DEG * abs_slope_deg,
    )
    extra_t_ds = min(
        SLOPE_REF_MAX_EXTRA_T_DS,
        SLOPE_REF_EXTRA_T_DS_PER_DEG * abs_slope_deg,
    )
    extra_step_height = min(
        SLOPE_REF_MAX_STEP_HEIGHT_ADD,
        SLOPE_REF_STEP_HEIGHT_ADD_PER_DEG * abs_slope_deg,
    )
    pelvis_x_bias = np.sign(slope_deg) * min(
        SLOPE_REF_PELVIS_X_BIAS_MAX,
        SLOPE_REF_PELVIS_X_BIAS_PER_DEG * abs_slope_deg,
    )
    conceptual_pitch_bias_deg = np.sign(slope_deg) * min(
        SLOPE_REF_PITCH_BIAS_MAX_DEG,
        SLOPE_REF_PITCH_BIAS_PER_DEG * abs_slope_deg,
    )

    env.baseline_cfg.gait.t_init = compensated_t_init
    env.target_vx = original_target_vx * target_vx_scale
    env.baseline_cfg.gait.nominal_step_length = original_step_length * step_length_scale
    env.baseline_cfg.gait.t_ds = original_t_ds + extra_t_ds
    env.baseline_cfg.gait.step_height = original_step_height + extra_step_height

    env.scheduler.t_init = float(env.baseline_cfg.gait.t_init)
    env.scheduler.nominal_step_length = float(env.baseline_cfg.gait.nominal_step_length)
    env.scheduler.t_ds = float(env.baseline_cfg.gait.t_ds)

    if not hasattr(env, "_terrain_original_compute_conservative_pelvis_x"):
        env._terrain_original_compute_conservative_pelvis_x = env._compute_conservative_pelvis_x
    if not hasattr(env, "_terrain_original_compute_teacher_chain"):
        env._terrain_original_compute_teacher_chain = env._compute_teacher_chain

    original_compute_conservative_pelvis_x = env._terrain_original_compute_conservative_pelvis_x

    def _patched_compute_conservative_pelvis_x(preview_com_x_ref: float) -> float:
        base_value = original_compute_conservative_pelvis_x(preview_com_x_ref)
        return env._clamp(
            float(base_value) + float(pelvis_x_bias),
            -env.baseline_cfg.control.pelvis_x_back_limit,
            env.baseline_cfg.control.pelvis_x_front_limit,
        )

    env._compute_conservative_pelvis_x = _patched_compute_conservative_pelvis_x

    original_teacher_chain = env._terrain_original_compute_teacher_chain
    # 概念上这里使用“与 slope_deg 同号关联”的 pitch 参考偏置；
    # 但落到当前机器人 base pitch 坐标约定时，需要做一次符号映射，
    # 才能表示“坡地上允许有一个合理的非零 pitch 参考”。
    robot_pitch_reference_bias_rad = np.deg2rad(-conceptual_pitch_bias_deg)

    def _patched_teacher_chain(sim_time: float, base_state: Dict[str, Any]) -> Dict[str, Any]:
        patched_base_state = dict(base_state)
        patched_base_state["pitch"] = float(base_state["pitch"]) - float(robot_pitch_reference_bias_rad)
        return original_teacher_chain(sim_time, patched_base_state)

    env._compute_teacher_chain = _patched_teacher_chain
    env._terrain_slope_reference_compensation = {
        "target_vx_scale": float(target_vx_scale),
        "nominal_step_length_scale": float(step_length_scale),
        "t_init": float(env.baseline_cfg.gait.t_init),
        "t_ds": float(env.baseline_cfg.gait.t_ds),
        "step_height": float(env.baseline_cfg.gait.step_height),
        "pelvis_x_bias": float(pelvis_x_bias),
        "conceptual_pitch_bias_deg": float(conceptual_pitch_bias_deg),
    }

    return _rebuild_reset_observation(env)


def _build_runtime_components(
    mode: str,
    terrain_config: TerrainExperimentConfig,
    max_steps: Optional[int],
    checkpoint: Optional[str],
    deterministic: bool,
) -> tuple[Any, Optional[ActorCritic]]:
    """准备 residual 环境配置与策略对象。"""

    if mode == "pure_mpc":
        residual_cfg = residual_env_module.create_default_residual_config()
        _apply_scene_overrides(residual_cfg, terrain_config, max_steps)
        return residual_cfg, None

    loaded_checkpoint = load_checkpoint(checkpoint)
    residual_cfg = build_residual_config_from_checkpoint(loaded_checkpoint["training_config"])
    _apply_scene_overrides(residual_cfg, terrain_config, max_steps)
    policy = build_policy_from_checkpoint(loaded_checkpoint)
    if not deterministic:
        policy.eval()
    return residual_cfg, policy


def _apply_scene_overrides(
    residual_cfg: Any,
    terrain_config: TerrainExperimentConfig,
    max_steps: Optional[int],
) -> None:
    """把地形与扰动验证场景配置写入 residual 环境配置。"""

    residual_cfg.env.max_steps = int(terrain_config.max_steps if max_steps is None else max_steps)
    residual_cfg.env.inject_push_disturbance = bool(terrain_config.inject_push_disturbance)
    residual_cfg.env.push_force_x = float(terrain_config.push_force_x)
    residual_cfg.env.push_force_y = float(terrain_config.push_force_y)
    residual_cfg.env.push_force_z = 0.0
    residual_cfg.env.push_start_step = int(terrain_config.push_start_step)
    residual_cfg.env.push_duration_steps = int(terrain_config.push_duration_steps)
    residual_cfg.env.push_repeat_interval = 0
    residual_cfg.env.push_body_frame = True


def _rebuild_reset_observation(env: Any, base_state: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """在场景初始化修正后重建一次 teacher state 和 observation。"""

    current_base_state = read_env_base_state(env) if base_state is None else base_state
    teacher_state = env._compute_teacher_chain(sim_time=0.0, base_state=current_base_state)
    joint_positions, joint_velocities = env._read_control_joint_states()

    env.last_teacher_targets = dict(teacher_state["stabilized_targets"])
    env.last_final_targets = dict(teacher_state["stabilized_targets"])

    return build_observation(
        base_pos=current_base_state["base_pos"],
        base_lin_vel=current_base_state["base_lin_vel"],
        base_ang_vel=current_base_state["base_ang_vel"],
        roll=float(current_base_state["roll"]),
        pitch=float(current_base_state["pitch"]),
        joint_positions=joint_positions,
        joint_velocities=joint_velocities,
        support_leg=teacher_state["gait_state"].support_leg,
        is_double_support=teacher_state["gait_state"].is_double_support,
        phase=teacher_state["gait_state"].phase,
        support_blend=teacher_state["gait_state"].support_blend,
        com_x_ref=float(teacher_state["preview_output"].com_x_ref),
        com_vx_ref=float(teacher_state["preview_output"].com_vx_ref),
        zmp_x_cmd=float(teacher_state["preview_output"].zmp_x_cmd),
        pelvis_x_cmd=float(env.pelvis_x_cmd),
        pelvis_z_cmd=float(env.pelvis_z_cmd),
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
        slope_deg=float(getattr(env, "terrain_slope_deg", 0.0)),
        observation_config=env.residual_cfg.observation,
        controlled_joints=env.action_spec.joint_names,
    )


@contextmanager
def _patched_terrain_loader(terrain_config: TerrainExperimentConfig) -> Iterator[None]:
    """临时替换 residual_env 中的 world loader，使环境创建后自动换成目标地形。"""

    original_loader = residual_env_module.load_world_and_robot

    def _wrapped_loader(urdf_path: Any, render: bool, sim_dt: float) -> Any:
        episode = original_loader(urdf_path=urdf_path, render=render, sim_dt=sim_dt)
        terrain_result = build_terrain(
            client_id=episode.client_id,
            terrain_config=terrain_config,
            remove_body_id=episode.plane_id,
        )
        episode.plane_id = int(terrain_result.primary_body_id)
        return episode

    residual_env_module.load_world_and_robot = _wrapped_loader
    try:
        yield
    finally:
        residual_env_module.load_world_and_robot = original_loader


def _augment_summary(
    core_summary: Dict[str, Any],
    mode: str,
    deterministic: bool,
    terrain_config: TerrainExperimentConfig,
) -> Dict[str, Any]:
    """补充地形与扰动验证场景字段。"""

    if mode == "pure_mpc":
        mode_name = "pure_mpc"
    elif deterministic:
        mode_name = "residual_deterministic"
    else:
        mode_name = "residual_stochastic"

    summary = {
        "mode": mode_name,
        "terrain_type": terrain_config.terrain_type,
        "slope_deg": float(terrain_config.slope_deg),
        "stair_height": float(terrain_config.stair_height),
        "rough_height": float(terrain_config.rough_height),
        "inject_push_disturbance": bool(terrain_config.inject_push_disturbance),
        **core_summary,
    }
    return summary


def print_summary(title: str, summary: Dict[str, Any]) -> None:
    """打印统一场景评估摘要。"""

    print(title)
    ordered_keys = [
        "mode",
        "terrain_type",
        "slope_deg",
        "stair_height",
        "rough_height",
        "inject_push_disturbance",
        "survival_steps",
        "forward_distance",
        "final_height",
        "final_pitch_deg",
        "final_roll_deg",
        "max_abs_pitch_deg",
        "max_abs_roll_deg",
        "terminated_reason",
        "disturbance_applied_step",
        "recovery_success",
        "recovery_steps",
    ]
    for key in ordered_keys:
        if key in summary:
            print(f"  {key}: {summary[key]}")


def _build_terrain_config_from_args(args: argparse.Namespace) -> TerrainExperimentConfig:
    """根据命令行参数构建地形与扰动验证场景配置。"""

    if args.terrain == "flat":
        terrain_config = create_flat_config()
    elif args.terrain == "slope":
        terrain_config = create_slope_config(args.slope_deg)
    elif args.terrain == "stairs":
        terrain_config = create_stairs_config(args.stair_height, args.stair_count)
    elif args.terrain == "rough":
        terrain_config = create_rough_config(args.rough_height)
    else:
        raise ValueError(f"不支持的 terrain: {args.terrain}")

    terrain_config.max_steps = int(args.max_steps)
    disturbance_enabled = abs(float(args.push_force_x)) > 1.0e-9 or abs(float(args.push_force_y)) > 1.0e-9
    terrain_config.inject_push_disturbance = disturbance_enabled
    terrain_config.push_force_x = float(args.push_force_x)
    terrain_config.push_force_y = float(args.push_force_y)
    terrain_config.push_start_step = int(args.push_start_step)
    terrain_config.push_duration_steps = int(args.push_duration_steps)
    return terrain_config


def _parse_bool(value: str) -> bool:
    """解析 true / false 字符串参数。"""

    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("布尔参数必须是 true/false、1/0、yes/no 之一。")


def _parse_args() -> argparse.Namespace:
    """构建命令行参数。"""

    parser = argparse.ArgumentParser(description="地形与扰动验证统一地形与扰动场景评估入口。")
    parser.add_argument("--mode", type=str, choices=("pure_mpc", "residual"), required=True, help="评估模式。")
    parser.add_argument("--checkpoint", type=str, default=None, help="residual 模式下使用的 checkpoint。")
    parser.add_argument(
        "--deterministic",
        type=_parse_bool,
        default=True,
        help="residual 模式是否使用 deterministic 动作，支持 true/false。",
    )
    parser.add_argument(
        "--terrain",
        type=str,
        choices=("flat", "slope", "stairs", "rough"),
        required=True,
        help="地形类型。",
    )
    parser.add_argument("--slope-deg", type=float, default=0.0, help="坡地角度。")
    parser.add_argument("--stair-height", type=float, default=0.0, help="台阶高度。")
    parser.add_argument("--stair-count", type=int, default=0, help="台阶数量。")
    parser.add_argument("--rough-height", type=float, default=0.0, help="粗糙地形高度幅值。")
    parser.add_argument("--push-force-x", type=float, default=0.0, help="x 方向扰动力。")
    parser.add_argument("--push-force-y", type=float, default=0.0, help="y 方向扰动力。")
    parser.add_argument("--push-start-step", type=int, default=120, help="扰动开始施加的控制步。")
    parser.add_argument("--push-duration-steps", type=int, default=1, help="扰动持续的控制步数。")
    parser.add_argument("--max-steps", type=int, default=200, help="最大控制步数。")
    parser.add_argument("--render", action="store_true", help="使用 PyBullet GUI 运行场景评估。")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    terrain_config = _build_terrain_config_from_args(args)

    if args.mode == "pure_mpc":
        summary = evaluate_pure_mpc_terrain_case(
            terrain_config=terrain_config,
            max_steps=args.max_steps,
            render=args.render,
        )
    else:
        summary = evaluate_residual_terrain_case(
            terrain_config=terrain_config,
            max_steps=args.max_steps,
            checkpoint=args.checkpoint,
            deterministic=bool(args.deterministic),
            render=args.render,
        )

    print_summary("Terrain Case Summary:", summary)


__all__ = [
    "evaluate_pure_mpc_terrain_case",
    "evaluate_residual_terrain_case",
]
