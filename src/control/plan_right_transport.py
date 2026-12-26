"""Generate an offline right-arm transport preview from a recorded start pose."""

import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json

import numpy as np
import pyarrow.parquet as pq

from src.kinematics.omx_fk import OmxFollowerFK, POSITION_FIELDS, WORKSPACE

DESTINATIONS = ("large-basket", "small-to-left", "discard")
MAX_POSITION_ERROR_M = 0.0005
WAYPOINT_SPACING_M = 0.01


def tool_position(fk, joints):
    return fk.pose(dict(zip(POSITION_FIELDS, joints)))[:3, 3]


def solve_position(fk, target, seed):
    joints = seed.copy()
    for _ in range(100):
        position = tool_position(fk, joints)
        error = target - position
        if np.linalg.norm(error) <= MAX_POSITION_ERROR_M:
            return joints
        jacobian = []
        for index in range(len(joints)):
            shifted = joints.copy()
            shifted[index] = min(100, joints[index] + 0.01)
            if shifted[index] == joints[index]:
                shifted[index] -= 0.01
            jacobian.append((tool_position(fk, shifted) - position) / (shifted[index] - joints[index]))
        jacobian = np.asarray(jacobian).T
        delta = jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + 1e-7 * np.eye(3), error
        )
        joints = np.clip(joints + np.clip(delta, -5, 5), -100, 100)
    raise ValueError(f"No IK solution within tolerance at {target.tolist()}")


def position_waypoints(start, release, level_traverse=True, travel_height_m=None,
                       approach_inset_m=0.0, departure_inset_m=0.0, *, fixed_travel_height=False):
    start, release = np.asarray(start, dtype=float), np.asarray(release, dtype=float)
    if not np.isfinite([*start, *release, approach_inset_m, departure_inset_m]).all():
        raise ValueError("Invalid Cartesian waypoint")
    if travel_height_m is not None and not np.isfinite(travel_height_m):
        raise ValueError("Invalid travel height")
    if fixed_travel_height and (travel_height_m is None or not level_traverse):
        raise ValueError("Fixed traversal requires a travel height")
    stops = [start]
    if level_traverse:
        height = max(start[2], release[2])
        if travel_height_m is not None:
            height = travel_height_m if fixed_travel_height else max(height, travel_height_m)
        # Positive insets bring the horizontal segment closer to the arm base.
        stops.extend([np.array([start[0] - departure_inset_m, start[1], height]),
                      np.array([release[0] - approach_inset_m, release[1], height])])
    stops.append(release)
    waypoints = [start]
    for begin, end in zip(stops, stops[1:]):
        distance = np.linalg.norm(end - begin)
        if distance > 0:
            steps = int(np.ceil(distance / WAYPOINT_SPACING_M))
            waypoints.extend(np.linspace(begin, end, steps + 1)[1:])
    return waypoints


def plan(fk, start_joints, taught_release, level_traverse=True, solver=None, travel_height_m=None,
         approach_inset_m=0.0, departure_inset_m=0.0, *, fixed_travel_height=False):
    release_xyz = np.array(taught_release["xyz_m"])
    release_joint_map = taught_release["joint_positions_normalized"]
    release_joints = np.array([release_joint_map[field] for field in POSITION_FIELDS])
    start_xyz = tool_position(fk, start_joints)
    targets = position_waypoints(start_xyz, release_xyz, level_traverse, travel_height_m,
                                 approach_inset_m, departure_inset_m,
                                 fixed_travel_height=fixed_travel_height)
    rows = []
    for index, target in enumerate(targets):
        fraction = index / max(1, len(targets) - 1)
        seed = start_joints * (1 - fraction) + release_joints * fraction
        joints = solve_position(fk, target, seed) if solver is None else solver(target, seed)
        actual = tool_position(fk, joints)
        if not np.isfinite(actual).all() or np.linalg.norm(target - actual) > MAX_POSITION_ERROR_M:
            raise ValueError("Waypoint exceeds forward kinematics tolerance")
        rows.append({
            "target_xyz_m": target.tolist(),
            "fk_xyz_m": actual.tolist(),
            "position_error_m": float(np.linalg.norm(target - actual)),
            "joint_positions_normalized": dict(zip(POSITION_FIELDS, joints.tolist())),
        })
    if not np.allclose(joints, release_joints):
        raise ValueError("Path did not finish at the taught release joint pose")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    info = json.loads((args.dataset / "meta/info.json").read_text())
    names = info["features"]["observation.state"]["names"]
    paths = sorted((args.dataset / "data").glob("*/*.parquet"))
    if not paths:
        parser.error("Dataset contains no recorded frames")
    states = pq.read_table(paths[-1], columns=["observation.state"])["observation.state"]
    start = dict(zip(names, states[-1].as_py()))
    start_joints = np.array([start[field] for field in POSITION_FIELDS])
    fk = OmxFollowerFK(WORKSPACE / "calibration/follower/omx_follower_right.json")
    paths = {}
    for destination in DESTINATIONS:
        path = WORKSPACE / f"config/destinations/right/{destination}.json"
        record = json.loads(path.read_text())
        try:
            paths[destination] = plan(fk, start_joints, record["release"])
        except ValueError as error:
            parser.error(f"{destination}: {error}")
    with args.output.open("x") as output:
        json.dump({"arm": "right", "source": str(args.dataset), "frame": "link0",
                   "kind": "offline_waypoints", "paths": paths}, output, indent=2)
        output.write("\n")
    for destination, rows in paths.items():
        max_error_mm = max(row["position_error_m"] for row in rows) * 1000
        print(f"{destination}: {len(rows)} waypoints, max error {max_error_mm:.3f} mm")


if __name__ == "__main__":
    main()
