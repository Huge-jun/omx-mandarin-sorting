"""Offline OMX follower forward kinematics from LeRobot joint feedback."""

import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
import math
import xml.etree.ElementTree as ET

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[2]
MOTOR_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
POSITION_FIELDS = tuple(f"{name}.pos" for name in MOTOR_NAMES)
JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "end_effector_joint")
# Present Position units from the OMX ROS2 XL430-W250 and XL330-M288 model files.
RAD_PER_TICK = math.tau / 4096
ZERO_TICK = 2048


def rotation(axis, angle):
    x, y, z = np.asarray(axis) / np.linalg.norm(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * (cross @ cross)


class OmxFollowerFK:
    def __init__(self, calibration_path, urdf_path=WORKSPACE / "models/omx/omx_f.urdf"):
        self.urdf_path = urdf_path
        calibration = json.loads(calibration_path.read_text())
        self.ranges = [(calibration[name]["range_min"], calibration[name]["range_max"])
                       for name in MOTOR_NAMES]
        if any(low >= high for low, high in self.ranges):
            raise ValueError("Invalid calibrated position range")
        joints = {joint.attrib["name"]: joint for joint in ET.parse(urdf_path).getroot().findall("joint")}
        self.chain = []
        parent = "link0"
        for name in JOINT_NAMES:
            joint = joints[name]
            if joint.find("parent").attrib["link"] != parent:
                raise ValueError(f"Unexpected parent for {name}")
            parent = joint.find("child").attrib["link"]
            origin = joint.find("origin")
            xyz = np.fromstring(origin.attrib["xyz"], sep=" ")
            roll, pitch, yaw = map(float, origin.attrib.get("rpy", "0 0 0").split())
            fixed_rotation = rotation((0, 0, 1), yaw) @ rotation((0, 1, 0), pitch) @ rotation((1, 0, 0), roll)
            axis = joint.find("axis")
            self.chain.append((xyz, fixed_rotation, np.fromstring(axis.attrib["xyz"], sep=" ")
                               if axis is not None else None))

    def pose(self, observation):
        normalized = [float(observation[field]) for field in POSITION_FIELDS]
        if not all(math.isfinite(value) and -100 <= value <= 100 for value in normalized):
            raise ValueError("Expected finite LeRobot joint feedback in [-100, 100]")
        # Dynamixel LeRobot reports calibrated range units with apply_drive_mode=False.
        # Present_Position already includes the motor's configured homing offset.
        angles = iter((low + (value + 100) / 200 * (high - low) - ZERO_TICK) * RAD_PER_TICK
                      for value, (low, high) in zip(normalized, self.ranges))
        pose = np.eye(4)
        for xyz, fixed_rotation, axis in self.chain:
            transform = np.eye(4)
            transform[:3, 3] = xyz
            transform[:3, :3] = fixed_rotation
            if axis is not None:
                transform[:3, :3] = fixed_rotation @ rotation(axis, next(angles))
            pose = pose @ transform
        return pose


class LiftCompletion:
    """Check for a raised, settled tool position after the gripper-close stage."""

    def __init__(self, target_z_m, max_vertical_speed_m_s, settle_s):
        if not all(math.isfinite(value) and value > 0
                   for value in (target_z_m, max_vertical_speed_m_s, settle_s)):
            raise ValueError("Lift thresholds must be finite and positive")
        self.target_z_m = target_z_m
        self.max_vertical_speed_m_s = max_vertical_speed_m_s
        self.settle_s = settle_s
        self.previous = None
        self.stable_since = None

    @classmethod
    def for_arm(cls, arm, config_path=WORKSPACE / "config/lift.json"):
        return cls(**json.loads(config_path.read_text())[arm])

    def update(self, timestamp_s, tool_z_m):
        if not math.isfinite(timestamp_s) or not math.isfinite(tool_z_m):
            raise ValueError("Invalid FK sample")
        previous = self.previous
        if previous is not None and timestamp_s <= previous[0]:
            raise ValueError("FK timestamps must increase")
        self.previous = (timestamp_s, tool_z_m)
        if previous is None:
            return False
        speed = abs(tool_z_m - previous[1]) / (timestamp_s - previous[0])
        if tool_z_m < self.target_z_m or speed > self.max_vertical_speed_m_s:
            self.stable_since = None
            return False
        if self.stable_since is None:
            self.stable_since = timestamp_s
        return timestamp_s - self.stable_since >= self.settle_s


def main():
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--arm", choices=("left", "right"), required=True)
    args = parser.parse_args()
    fk = OmxFollowerFK(WORKSPACE / f"calibration/follower/omx_follower_{args.arm}.json")
    info = json.loads((args.dataset / "meta/info.json").read_text())
    names = info["features"]["observation.state"]["names"]
    files = sorted((args.dataset / "data").glob("*/*.parquet"))
    if not files:
        parser.error("Dataset contains no recorded frames")
    print("episode,time_s,tool_x_m,tool_y_m,tool_z_m")
    for path in files:
        rows = pq.read_table(path, columns=["episode_index", "timestamp", "observation.state"])
        for row in rows.to_pylist():
            pose = fk.pose(dict(zip(names, row["observation.state"])))
            x, y, z = pose[:3, 3]
            print(f"{row['episode_index']},{row['timestamp']:.3f},{x:.6f},{y:.6f},{z:.6f}")


if __name__ == "__main__":
    main()
