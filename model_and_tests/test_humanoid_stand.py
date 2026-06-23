import math
import time
from pathlib import Path

import pybullet as p
import pybullet_data


URDF_NAME = "humanoid_12dof_fullbody.urdf"

CONTROL_JOINTS = [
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
]

STAND_POSE = {
    "left_hip_yaw": 0.0,
    "left_hip_roll": 0.02,
    "left_hip_pitch": -0.22,
    "left_knee_pitch": 0.44,
    "left_ankle_pitch": -0.22,
    "left_ankle_roll": -0.02,
    "right_hip_yaw": 0.0,
    "right_hip_roll": -0.02,
    "right_hip_pitch": -0.22,
    "right_knee_pitch": 0.44,
    "right_ankle_pitch": -0.22,
    "right_ankle_roll": 0.02,
}


def get_joint_map(robot_id):
    joint_map = {}
    for i in range(p.getNumJoints(robot_id)):
        info = p.getJointInfo(robot_id, i)
        joint_map[info[1].decode("utf-8")] = i
    return joint_map


def print_robot_info(robot_id):
    print("=" * 60)
    print("num joints =", p.getNumJoints(robot_id))
    print("revolute joints:")
    for i in range(p.getNumJoints(robot_id)):
        info = p.getJointInfo(robot_id, i)
        if info[2] == p.JOINT_REVOLUTE:
            print(f"[{i:02d}] {info[1].decode('utf-8')}")
    print("=" * 60)


def reset_pose(robot_id, joint_map, pose):
    for joint_name, target in pose.items():
        p.resetJointState(robot_id, joint_map[joint_name], target)


def hold_pose(robot_id, joint_map, pose):
    for joint_name in CONTROL_JOINTS:
        p.setJointMotorControl2(
            bodyUniqueId=robot_id,
            jointIndex=joint_map[joint_name],
            controlMode=p.POSITION_CONTROL,
            targetPosition=pose[joint_name],
            force=220,
            positionGain=0.6,
            velocityGain=1.0,
        )


def get_base_state(robot_id):
    base_pos, base_orn = p.getBasePositionAndOrientation(robot_id)
    roll, pitch, yaw = p.getEulerFromQuaternion(base_orn)
    return {
        "height": base_pos[2],
        "roll": roll,
        "pitch": pitch,
        "yaw": yaw,
    }


def has_fallen(base_state):
    return (
        base_state["height"] < 0.55
        or abs(base_state["roll"]) > math.radians(35.0)
        or abs(base_state["pitch"]) > math.radians(35.0)
    )


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    urdf_path = base_dir / URDF_NAME

    if not urdf_path.exists():
        raise FileNotFoundError(f"未找到 URDF 文件: {urdf_path}")

    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(1 / 240)

    p.resetDebugVisualizerCamera(
        cameraDistance=2.0,
        cameraYaw=45,
        cameraPitch=-18,
        cameraTargetPosition=[0, 0, 0.9],
    )

    plane_id = p.loadURDF("plane.urdf")
    p.changeDynamics(plane_id, -1, lateralFriction=1.2)

    robot_id = p.loadURDF(
        str(urdf_path),
        basePosition=[0, 0, 1.15],
        baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
        useFixedBase=False,
    )

    print_robot_info(robot_id)

    joint_map = get_joint_map(robot_id)
    reset_pose(robot_id, joint_map, STAND_POSE)

    settle_steps = 240
    for _ in range(settle_steps):
        hold_pose(robot_id, joint_map, STAND_POSE)
        p.stepSimulation()
        time.sleep(1 / 240)

    print("开始站立测试，按 Esc 退出。")
    start_time = time.time()
    last_report_time = start_time
    report_interval = 0.5
    fall_time = None

    while True:
        try:
            if not p.isConnected():
                break

            keys = p.getKeyboardEvents()
            esc_key = 27
            if esc_key in keys and keys[esc_key] & p.KEY_WAS_TRIGGERED:
                print("检测到 Esc，程序退出。")
                break

            hold_pose(robot_id, joint_map, STAND_POSE)
            p.stepSimulation()

            now = time.time()
            base_state = get_base_state(robot_id)

            if now - last_report_time >= report_interval:
                print(
                    "t = {:.2f} s | height = {:.3f} m | pitch = {:.2f} deg | roll = {:.2f} deg".format(
                        now - start_time,
                        base_state["height"],
                        math.degrees(base_state["pitch"]),
                        math.degrees(base_state["roll"]),
                    )
                )
                last_report_time = now

            if has_fallen(base_state):
                fall_time = now - start_time
                print(
                    "机器人跌倒: t = {:.2f} s, height = {:.3f} m, pitch = {:.2f} deg, roll = {:.2f} deg".format(
                        fall_time,
                        base_state["height"],
                        math.degrees(base_state["pitch"]),
                        math.degrees(base_state["roll"]),
                    )
                )
                break

            time.sleep(1 / 240)

        except p.error:
            print("物理服务器已关闭，程序退出。")
            break

    if fall_time is None and p.isConnected():
        elapsed = time.time() - start_time
        base_state = get_base_state(robot_id)
        print(
            "测试结束: 持续 {:.2f} s 未跌倒，最终 height = {:.3f} m, pitch = {:.2f} deg, roll = {:.2f} deg".format(
                elapsed,
                base_state["height"],
                math.degrees(base_state["pitch"]),
                math.degrees(base_state["roll"]),
            )
        )

    try:
        if p.isConnected():
            p.disconnect()
    except Exception:
        pass
