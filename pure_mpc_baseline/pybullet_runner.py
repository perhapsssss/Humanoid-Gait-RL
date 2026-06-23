"""pure MPC baseline 使用的 PyBullet 运行辅助模块。

本模块把仿真器初始化和机器人交互相关逻辑集中封装起来，
让上层脚本可以更专注于 gait、preview control 和评估逻辑。
"""

from __future__ import annotations

from dataclasses import dataclass
from math import degrees
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

import numpy as np
import pybullet as p
import pybullet_data


@dataclass
class PyBulletEpisode:
    """单次 PyBullet 仿真 episode 需要的句柄集合。"""

    client_id: int
    robot_id: int
    plane_id: int
    joint_map: Dict[str, int]
    link_map: Dict[str, int]


def resolve_urdf_path(urdf_name: str = "humanoid_12dof_fullbody.urdf") -> Path:
    """从常见项目路径中解析机器人 URDF 路径。"""

    candidate_name = Path(urdf_name)
    search_roots = (
        Path.cwd(),
        Path.cwd() / "pure_mpc_baseline",
        Path.cwd() / "model_and_tests",
    )

    if candidate_name.is_absolute() and candidate_name.exists():
        return candidate_name

    for root in search_roots:
        direct_path = root / candidate_name
        if direct_path.exists():
            return direct_path.resolve()

    for root in search_roots:
        matches = list(root.rglob(candidate_name.name))
        if matches:
            return matches[0].resolve()

    raise FileNotFoundError(f"无法解析 URDF 路径：'{urdf_name}'。")


def connect_pybullet(render: bool) -> int:
    """使用 GUI 或 DIRECT 模式连接 PyBullet。"""

    connection_mode = p.GUI if render else p.DIRECT
    client_id = p.connect(connection_mode)
    if client_id < 0:
        raise RuntimeError("连接 PyBullet 失败。")
    return client_id


def load_world_and_robot(urdf_path: Path | str, render: bool, sim_dt: float) -> PyBulletEpisode:
    """创建 PyBullet 世界、加载地面并生成机器人 URDF。"""

    client_id = connect_pybullet(render=render)
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client_id)
    p.resetSimulation(physicsClientId=client_id)
    p.setGravity(0.0, 0.0, -9.81, physicsClientId=client_id)
    p.setTimeStep(float(sim_dt), physicsClientId=client_id)
    p.setRealTimeSimulation(0, physicsClientId=client_id)

    plane_id = p.loadURDF("plane.urdf", physicsClientId=client_id)

    urdf_file = Path(urdf_path).resolve()
    start_pos = [0.0, 0.0, 0.78]
    start_orn = p.getQuaternionFromEuler([0.0, 0.0, 0.0])
    robot_id = p.loadURDF(
        str(urdf_file),
        basePosition=start_pos,
        baseOrientation=start_orn,
        useFixedBase=False,
        flags=p.URDF_USE_INERTIA_FROM_FILE,
        physicsClientId=client_id,
    )

    joint_map, link_map = get_joint_and_link_maps(robot_id)
    return PyBulletEpisode(
        client_id=client_id,
        robot_id=robot_id,
        plane_id=plane_id,
        joint_map=joint_map,
        link_map=link_map,
    )


def get_joint_and_link_maps(robot_id: int) -> Tuple[Dict[str, int], Dict[str, int]]:
    """构建 joint 和 link 的名称到索引映射。"""

    joint_map: Dict[str, int] = {}
    link_map: Dict[str, int] = {}
    num_joints = p.getNumJoints(robot_id)

    for joint_index in range(num_joints):
        info = p.getJointInfo(robot_id, joint_index)
        joint_name = info[1].decode("utf-8")
        link_name = info[12].decode("utf-8")
        joint_map[joint_name] = joint_index
        link_map[link_name] = joint_index

    return joint_map, link_map


def reset_robot_pose(
    robot_id: int,
    joint_map: Mapping[str, int],
    default_pose: Mapping[str, float],
    base_height: float,
) -> None:
    """将浮动基座和所有已知关节重置到名义姿态。"""

    p.resetBasePositionAndOrientation(
        robot_id,
        [0.0, 0.0, float(base_height)],
        p.getQuaternionFromEuler([0.0, 0.0, 0.0]),
    )
    p.resetBaseVelocity(robot_id, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])

    for joint_name, joint_index in joint_map.items():
        target = float(default_pose.get(joint_name, 0.0))
        p.resetJointState(robot_id, joint_index, targetValue=target, targetVelocity=0.0)


def apply_joint_targets(
    robot_id: int,
    joint_map: Mapping[str, int],
    joint_targets: Mapping[str, float],
    force: float,
    position_gain: float,
    velocity_gain: float,
) -> None:
    """通过 PyBullet POSITION_CONTROL 下发关节位置目标。"""

    for joint_name, target in joint_targets.items():
        if joint_name not in joint_map:
            continue
        p.setJointMotorControl2(
            bodyUniqueId=robot_id,
            jointIndex=joint_map[joint_name],
            controlMode=p.POSITION_CONTROL,
            targetPosition=float(target),
            force=float(force),
            positionGain=float(position_gain),
            velocityGain=float(velocity_gain),
        )


def read_base_state(robot_id: int) -> Dict[str, object]:
    """读取浮动基座的位置、速度和欧拉角姿态。"""

    base_pos, base_orn = p.getBasePositionAndOrientation(robot_id)
    base_lin_vel, base_ang_vel = p.getBaseVelocity(robot_id)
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


def check_fall(
    base_pos: np.ndarray | Tuple[float, float, float],
    roll: float,
    pitch: float,
    max_roll_deg: float,
    max_pitch_deg: float,
    min_base_height: float,
) -> bool:
    """当机器人被认为已经跌倒时返回 True。"""

    pos = np.asarray(base_pos, dtype=float)
    if pos.shape[0] < 3:
        raise ValueError("base_pos 至少需要包含 3 个元素。")

    roll_deg = abs(degrees(float(roll)))
    pitch_deg = abs(degrees(float(pitch)))

    return (
        roll_deg > float(max_roll_deg)
        or pitch_deg > float(max_pitch_deg)
        or float(pos[2]) < float(min_base_height)
    )


if __name__ == "__main__":
    episode: Optional[PyBulletEpisode] = None
    try:
        urdf_path = resolve_urdf_path()
        episode = load_world_and_robot(urdf_path=urdf_path, render=False, sim_dt=1.0 / 240.0)

        print(f"已加载 URDF：{urdf_path}")
        print(f"映射到的 joint 数量：{len(episode.joint_map)}")
        print(f"映射到的 link 数量 ：{len(episode.link_map)}")

        print("\nJoint 映射：")
        for name, index in sorted(episode.joint_map.items(), key=lambda item: item[1]):
            print(f"  {index:>2d} -> {name}")

        print("\nLink 映射：")
        for name, index in sorted(episode.link_map.items(), key=lambda item: item[1]):
            print(f"  {index:>2d} -> {name}")
    finally:
        if episode is not None:
            p.disconnect(physicsClientId=episode.client_id)
