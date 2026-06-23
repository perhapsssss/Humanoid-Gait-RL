from pathlib import Path

import pybullet as p
import pybullet_data

try:
    from PIL import Image
except ImportError as exc:
    raise ImportError("capture_model_screenshots.py requires Pillow to save PNG files.") from exc


URDF_NAME = "humanoid_12dof_fullbody.urdf"
TIME_STEP = 1.0 / 240.0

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
    for joint_index in range(p.getNumJoints(robot_id)):
        info = p.getJointInfo(robot_id, joint_index)
        joint_map[info[1].decode("utf-8")] = joint_index
    return joint_map


def hold_pose(robot_id, joint_map, pose_by_name):
    for joint_name in CONTROL_JOINTS:
        p.setJointMotorControl2(
            bodyUniqueId=robot_id,
            jointIndex=joint_map[joint_name],
            controlMode=p.POSITION_CONTROL,
            targetPosition=pose_by_name[joint_name],
            force=220,
            positionGain=0.6,
            velocityGain=1.0,
        )


def save_camera_image(output_path, camera_target_position, yaw, pitch, distance):
    view_matrix = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=camera_target_position,
        distance=distance,
        yaw=yaw,
        pitch=pitch,
        roll=0,
        upAxisIndex=2,
    )
    projection_matrix = p.computeProjectionMatrixFOV(
        fov=60.0,
        aspect=1.0,
        nearVal=0.1,
        farVal=10.0,
    )
    width, height, rgba_pixels, _, _ = p.getCameraImage(
        width=1024,
        height=1024,
        viewMatrix=view_matrix,
        projectionMatrix=projection_matrix,
        renderer=p.ER_BULLET_HARDWARE_OPENGL,
    )
    image = Image.frombytes("RGBA", (width, height), rgba_pixels)
    image = image.transpose(Image.FLIP_TOP_BOTTOM).convert("RGB")
    image.save(output_path)


def settle(robot_id, joint_map, pose_by_name, steps=480):
    for _ in range(steps):
        hold_pose(robot_id, joint_map, pose_by_name)
        p.stepSimulation()


def main():
    base_dir = Path(__file__).resolve().parent
    urdf_path = base_dir / URDF_NAME
    stand_output = base_dir / "stand_pose.png"
    motion_output = base_dir / "joint_motion_demo.png"

    if not urdf_path.exists():
        raise FileNotFoundError(f"URDF file not found: {urdf_path}")

    client_id = p.connect(p.GUI)
    try:
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(TIME_STEP)

        plane_id = p.loadURDF("plane.urdf")
        p.changeDynamics(plane_id, -1, lateralFriction=1.2)

        robot_id = p.loadURDF(
            str(urdf_path),
            basePosition=[0, 0, 1.15],
            baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
            useFixedBase=False,
        )
        joint_map = get_joint_map(robot_id)

        settle(robot_id, joint_map, STAND_POSE)
        save_camera_image(
            stand_output,
            camera_target_position=[0.0, 0.0, 0.85],
            yaw=35,
            pitch=-18,
            distance=2.0,
        )

        demo_pose = dict(STAND_POSE)
        demo_pose["left_knee_pitch"] = 0.85
        settle(robot_id, joint_map, demo_pose)
        save_camera_image(
            motion_output,
            camera_target_position=[0.0, 0.0, 0.85],
            yaw=35,
            pitch=-18,
            distance=2.0,
        )

        print(f"Saved: {stand_output.name}, {motion_output.name}")
    finally:
        if p.isConnected(client_id):
            p.disconnect(client_id)


if __name__ == "__main__":
    main()
