import csv
import math
from pathlib import Path

import pybullet as p
import pybullet_data


URDF_NAME = "humanoid_12dof_fullbody.urdf"
TIME_STEP = 1.0 / 240.0
STAND_TEST_DURATION = 10.0
LOG_INTERVAL = 0.5
FALL_HEIGHT_THRESHOLD = 0.55
FALL_ANGLE_THRESHOLD_DEG = 35.0
JOINT_CHECK_SETTLE_STEPS = 480
JOINT_CHECK_TOLERANCE_RAD = 0.05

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

DEFAULT_TEST_ANGLES = {
    "left_hip_yaw": 0.30,
    "left_hip_roll": 0.20,
    "left_hip_pitch": -0.40,
    "left_knee_pitch": 0.80,
    "left_ankle_pitch": -0.30,
    "left_ankle_roll": -0.20,
    "right_hip_yaw": -0.30,
    "right_hip_roll": -0.20,
    "right_hip_pitch": -0.40,
    "right_knee_pitch": 0.80,
    "right_ankle_pitch": -0.30,
    "right_ankle_roll": 0.20,
}


def get_joint_details(robot_id):
    joint_details = {}
    revolute_joints = []
    for joint_index in range(p.getNumJoints(robot_id)):
        info = p.getJointInfo(robot_id, joint_index)
        name = info[1].decode("utf-8")
        joint_type = info[2]
        lower_limit = info[8]
        upper_limit = info[9]
        joint_details[name] = {
            "index": joint_index,
            "type": joint_type,
            "lower_limit": lower_limit,
            "upper_limit": upper_limit,
        }
        if joint_type == p.JOINT_REVOLUTE:
            revolute_joints.append((joint_index, name))
    return joint_details, revolute_joints


def reset_control_joints(robot_id, joint_details, pose_by_name=None):
    pose_by_name = pose_by_name or {}
    for joint_name in CONTROL_JOINTS:
        if joint_name not in joint_details:
            continue
        p.resetJointState(
            robot_id,
            joint_details[joint_name]["index"],
            pose_by_name.get(joint_name, 0.0),
        )


def hold_pose(robot_id, joint_details, pose_by_name, force=220.0, position_gain=0.6):
    for joint_name in CONTROL_JOINTS:
        if joint_name not in joint_details:
            continue
        p.setJointMotorControl2(
            bodyUniqueId=robot_id,
            jointIndex=joint_details[joint_name]["index"],
            controlMode=p.POSITION_CONTROL,
            targetPosition=pose_by_name[joint_name],
            force=force,
            positionGain=position_gain,
            velocityGain=1.0,
        )


def get_base_state(robot_id):
    base_position, base_orientation = p.getBasePositionAndOrientation(robot_id)
    roll_rad, pitch_rad, yaw_rad = p.getEulerFromQuaternion(base_orientation)
    return {
        "height": base_position[2],
        "roll_rad": roll_rad,
        "pitch_rad": pitch_rad,
        "yaw_rad": yaw_rad,
        "roll_deg": math.degrees(roll_rad),
        "pitch_deg": math.degrees(pitch_rad),
        "yaw_deg": math.degrees(yaw_rad),
    }


def has_fallen(base_state):
    return (
        base_state["height"] < FALL_HEIGHT_THRESHOLD
        or abs(base_state["pitch_deg"]) > FALL_ANGLE_THRESHOLD_DEG
        or abs(base_state["roll_deg"]) > FALL_ANGLE_THRESHOLD_DEG
    )


def clamp_target_to_limits(target_angle, lower_limit, upper_limit):
    if lower_limit <= upper_limit:
        margin = 0.02
        safe_lower = lower_limit + margin
        safe_upper = upper_limit - margin
        if safe_lower <= safe_upper:
            return min(max(target_angle, safe_lower), safe_upper)
    return target_angle


def run_joint_check(urdf_path, output_csv_path):
    client_id = p.connect(p.DIRECT)
    try:
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(TIME_STEP)
        p.loadURDF("plane.urdf")
        robot_id = p.loadURDF(
            str(urdf_path),
            basePosition=[0, 0, 1.15],
            baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
            useFixedBase=True,
        )

        joint_details, revolute_joints = get_joint_details(robot_id)
        missing_control_joints = [
            joint_name for joint_name in CONTROL_JOINTS if joint_name not in joint_details
        ]

        joint_rows = []
        for joint_name in CONTROL_JOINTS:
            if joint_name not in joint_details:
                continue

            reset_control_joints(robot_id, joint_details)
            joint_info = joint_details[joint_name]
            target_angle = clamp_target_to_limits(
                DEFAULT_TEST_ANGLES[joint_name],
                joint_info["lower_limit"],
                joint_info["upper_limit"],
            )
            command_pose = {name: 0.0 for name in CONTROL_JOINTS if name in joint_details}
            command_pose[joint_name] = target_angle

            for _ in range(JOINT_CHECK_SETTLE_STEPS):
                hold_pose(
                    robot_id,
                    joint_details,
                    command_pose,
                    force=150.0,
                    position_gain=0.5,
                )
                p.stepSimulation()

            final_angle = p.getJointState(robot_id, joint_info["index"])[0]
            joint_rows.append(
                {
                    "joint_name": joint_name,
                    "joint_index": joint_info["index"],
                    "target_angle_rad": target_angle,
                    "final_angle_rad": final_angle,
                    "abs_error_rad": abs(final_angle - target_angle),
                    "within_tolerance": abs(final_angle - target_angle)
                    <= JOINT_CHECK_TOLERANCE_RAD,
                }
            )

        with output_csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=[
                    "joint_name",
                    "joint_index",
                    "target_angle_rad",
                    "final_angle_rad",
                    "abs_error_rad",
                    "within_tolerance",
                ],
            )
            writer.writeheader()
            writer.writerows(joint_rows)

        joint_check_passed = (
            not missing_control_joints
            and len(joint_rows) == len(CONTROL_JOINTS)
            and all(row["within_tolerance"] for row in joint_rows)
        )

        return {
            "client_id": client_id,
            "num_joints": p.getNumJoints(robot_id),
            "revolute_joints": revolute_joints,
            "joint_details": joint_details,
            "missing_control_joints": missing_control_joints,
            "joint_rows": joint_rows,
            "joint_check_passed": joint_check_passed,
        }
    finally:
        if p.isConnected(client_id):
            p.disconnect(client_id)


def run_stand_test(urdf_path, output_csv_path):
    client_id = p.connect(p.DIRECT)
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
        joint_details, _ = get_joint_details(robot_id)

        reset_control_joints(robot_id, joint_details, STAND_POSE)
        hold_pose(robot_id, joint_details, STAND_POSE)

        log_rows = []
        total_steps = int(math.ceil(STAND_TEST_DURATION / TIME_STEP))
        log_step_interval = max(1, int(round(LOG_INTERVAL / TIME_STEP)))
        fallen = False
        fall_time = None
        final_state = get_base_state(robot_id)
        simulated_time = 0.0

        for step in range(total_steps + 1):
            if step % log_step_interval == 0:
                final_state = get_base_state(robot_id)
                log_rows.append(
                    {
                        "time_s": round(simulated_time, 3),
                        "base_height_m": final_state["height"],
                        "pitch_deg": final_state["pitch_deg"],
                        "roll_deg": final_state["roll_deg"],
                        "yaw_deg": final_state["yaw_deg"],
                    }
                )
                if has_fallen(final_state):
                    fallen = True
                    fall_time = simulated_time
                    break

            if step == total_steps:
                break

            hold_pose(robot_id, joint_details, STAND_POSE)
            p.stepSimulation()
            simulated_time += TIME_STEP

        final_state = get_base_state(robot_id)
        if not log_rows or log_rows[-1]["time_s"] != round(simulated_time, 3):
            log_rows.append(
                {
                    "time_s": round(simulated_time, 3),
                    "base_height_m": final_state["height"],
                    "pitch_deg": final_state["pitch_deg"],
                    "roll_deg": final_state["roll_deg"],
                    "yaw_deg": final_state["yaw_deg"],
                }
            )

        with output_csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=[
                    "time_s",
                    "base_height_m",
                    "pitch_deg",
                    "roll_deg",
                    "yaw_deg",
                ],
            )
            writer.writeheader()
            writer.writerows(log_rows)

        duration = fall_time if fall_time is not None else simulated_time
        stand_test_passed = (not fallen) and (
            duration + (TIME_STEP * 0.5) >= STAND_TEST_DURATION
        )

        return {
            "fallen": fallen,
            "stand_test_passed": stand_test_passed,
            "duration_s": duration,
            "final_state": final_state,
            "log_rows": log_rows,
        }
    finally:
        if p.isConnected(client_id):
            p.disconnect(client_id)


def write_summary(
    summary_path,
    urdf_name,
    num_joints,
    revolute_joints,
    active_control_joint_list,
    missing_control_joints,
    joint_check_passed,
    stand_test_passed,
    stand_result,
):
    revolute_joint_text = ", ".join(
        f"{joint_index}:{joint_name}" for joint_index, joint_name in revolute_joints
    )
    active_joint_text = ", ".join(active_control_joint_list)
    missing_joint_text = ", ".join(missing_control_joints) if missing_control_joints else "None"

    final_state = stand_result["final_state"]
    lines = [
        f"URDF file name: {urdf_name}",
        f"num_joints: {num_joints}",
        f"revolute_joint_list: {revolute_joint_text}",
        f"active_control_joint_list: {active_joint_text}",
        f"missing_control_joints: {missing_joint_text}",
        f"joint check passed: {joint_check_passed}",
        f"stand test passed: {stand_test_passed}",
        f"stand test fallen: {stand_result['fallen']}",
        f"stand test duration_s: {stand_result['duration_s']:.3f}",
        f"final height: {final_state['height']:.6f}",
        f"final pitch_deg: {final_state['pitch_deg']:.6f}",
        f"final roll_deg: {final_state['roll_deg']:.6f}",
        f"final yaw_deg: {final_state['yaw_deg']:.6f}",
    ]
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    base_dir = Path(__file__).resolve().parent
    urdf_path = base_dir / URDF_NAME
    joint_check_csv_path = base_dir / "joint_check_results.csv"
    stand_test_csv_path = base_dir / "stand_test_log.csv"
    summary_path = base_dir / "summary.txt"

    if not urdf_path.exists():
        raise FileNotFoundError(f"URDF file not found: {urdf_path}")

    joint_check_result = run_joint_check(urdf_path, joint_check_csv_path)
    stand_result = run_stand_test(urdf_path, stand_test_csv_path)

    write_summary(
        summary_path=summary_path,
        urdf_name=URDF_NAME,
        num_joints=joint_check_result["num_joints"],
        revolute_joints=joint_check_result["revolute_joints"],
        active_control_joint_list=CONTROL_JOINTS,
        missing_control_joints=joint_check_result["missing_control_joints"],
        joint_check_passed=joint_check_result["joint_check_passed"],
        stand_test_passed=stand_result["stand_test_passed"],
        stand_result=stand_result,
    )

    print(f"URDF file: {URDF_NAME}")
    print(f"Total joints: {joint_check_result['num_joints']}")
    print("Revolute joints:")
    for joint_index, joint_name in joint_check_result["revolute_joints"]:
        print(f"  [{joint_index:02d}] {joint_name}")
    print(f"Active joints all present: {not joint_check_result['missing_control_joints']}")
    if joint_check_result["missing_control_joints"]:
        print(
            "Missing control joints: "
            + ", ".join(joint_check_result["missing_control_joints"])
        )
    print(f"Joint check passed: {joint_check_result['joint_check_passed']}")
    print(f"Stand test passed: {stand_result['stand_test_passed']}")
    print(f"Fallen: {stand_result['fallen']}")
    print(f"Final height: {stand_result['final_state']['height']:.4f} m")
    print(f"Final pitch: {stand_result['final_state']['pitch_deg']:.2f} deg")
    print(f"Final roll: {stand_result['final_state']['roll_deg']:.2f} deg")
    print(f"Duration: {stand_result['duration_s']:.2f} s")
    print(f"Saved: {joint_check_csv_path.name}, {stand_test_csv_path.name}, {summary_path.name}")


if __name__ == "__main__":
    main()
