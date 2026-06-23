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


def get_joint_map(robot_id):
    joint_map = {}
    for i in range(p.getNumJoints(robot_id)):
        info = p.getJointInfo(robot_id, i)
        name = info[1].decode("utf-8")
        joint_map[name] = i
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


def set_zero_pose(robot_id, joint_map):
    for joint_name in CONTROL_JOINTS:
        p.resetJointState(robot_id, joint_map[joint_name], 0.0)


def hold_joint(robot_id, joint_index, target):
    p.setJointMotorControl2(
        bodyUniqueId=robot_id,
        jointIndex=joint_index,
        controlMode=p.POSITION_CONTROL,
        targetPosition=target,
        force=150,
        positionGain=0.5,
        velocityGain=1.0,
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
        cameraPitch=-20,
        cameraTargetPosition=[0, 0, 0.9],
    )

    p.loadURDF("plane.urdf")

    robot_id = p.loadURDF(
        str(urdf_path),
        basePosition=[0, 0, 1.15],
        baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
        useFixedBase=True,
    )

    print_robot_info(robot_id)

    joint_map = get_joint_map(robot_id)
    set_zero_pose(robot_id, joint_map)

    test_sequence = [
        ("left_hip_yaw", 0.3),
        ("left_hip_yaw", -0.3),
        ("left_hip_roll", 0.2),
        ("left_hip_roll", -0.2),
        ("left_hip_pitch", 0.4),
        ("left_hip_pitch", -0.4),
        ("left_knee_pitch", 0.8),
        ("left_ankle_pitch", 0.3),
        ("left_ankle_pitch", -0.3),
        ("left_ankle_roll", 0.2),
        ("left_ankle_roll", -0.2),

        ("right_hip_yaw", 0.3),
        ("right_hip_yaw", -0.3),
        ("right_hip_roll", 0.2),
        ("right_hip_roll", -0.2),
        ("right_hip_pitch", 0.4),
        ("right_hip_pitch", -0.4),
        ("right_knee_pitch", 0.8),
        ("right_ankle_pitch", 0.3),
        ("right_ankle_pitch", -0.3),
        ("right_ankle_roll", 0.2),
        ("right_ankle_roll", -0.2),
    ]

    current_step = 0
    step_duration = 2.0
    step_start = time.time()

    while True:
        try:
            if not p.isConnected():
                break

            keys = p.getKeyboardEvents()
            ESC_KEY = 27
            if ESC_KEY in keys and keys[ESC_KEY] & p.KEY_WAS_TRIGGERED:
                print("检测到 Esc，程序退出。")
                break

            # 先全部保持在 0
            for joint_name in CONTROL_JOINTS:
                hold_joint(robot_id, joint_map[joint_name], 0.0)

            # 当前测试关节
            joint_name, target = test_sequence[current_step]
            hold_joint(robot_id, joint_map[joint_name], target)

            elapsed = time.time() - step_start
            if elapsed > step_duration:
                print(f"测试关节: {joint_name}, 目标角度: {target:.2f} rad")
                current_step = (current_step + 1) % len(test_sequence)
                step_start = time.time()

            p.stepSimulation()
            time.sleep(1 / 240)

        except p.error:
            print("物理服务器已关闭，程序退出。")
            break

    try:
        if p.isConnected():
            p.disconnect()
    except Exception:
        pass
