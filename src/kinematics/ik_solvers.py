"""Position IK backends for the OMX follower."""

from functools import partial
import subprocess
import xml.etree.ElementTree as ET

import numpy as np

from src.kinematics.omx_fk import JOINT_NAMES, POSITION_FIELDS, RAD_PER_TICK, WORKSPACE, ZERO_TICK

IK_METHODS = ("dls", "analytic", "pseudoinverse", "jacobian-transpose", "trac-ik")
MAX_POSITION_ERROR_M = 0.0005


def tool_position(fk, joints):
    return fk.pose(dict(zip(POSITION_FIELDS, joints)))[:3, 3]


def position_jacobian(fk, joints, position):
    columns = []
    for index in range(len(joints)):
        shifted = joints.copy()
        shifted[index] = min(100, joints[index] + 0.01)
        if shifted[index] == joints[index]:
            shifted[index] -= 0.01
        columns.append((tool_position(fk, shifted) - position) / (shifted[index] - joints[index]))
    return np.column_stack(columns)


def solve_dls(fk, target, seed):
    joints = seed.copy()
    for _ in range(100):
        position = tool_position(fk, joints)
        error = target - position
        if np.linalg.norm(error) <= MAX_POSITION_ERROR_M:
            return joints
        jacobian = position_jacobian(fk, joints, position)
        delta = jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + 1e-7 * np.eye(3), error
        )
        joints = np.clip(joints + np.clip(delta, -5, 5), -100, 100)
    raise ValueError(f"No IK solution within tolerance at {target.tolist()}")


def pseudoinverse_step(jacobian, error):
    return np.linalg.pinv(jacobian, rcond=1e-4) @ error


def jacobian_transpose_step(jacobian, error):
    direction = jacobian.T @ error
    projected = jacobian @ direction
    projected_squared = projected @ projected
    if projected_squared == 0:
        return direction
    # Minimize the squared position error along this direction in the local linear model.
    return direction * ((direction @ direction) / projected_squared)


def solve_iterative(fk, target, seed, *, step, method):
    joints = np.asarray(seed, dtype=float).copy()
    position = tool_position(fk, joints)
    error = target - position
    distance = np.linalg.norm(error)
    if distance <= MAX_POSITION_ERROR_M:
        return joints
    for _ in range(500):
        jacobian = position_jacobian(fk, joints, position)
        gradient = jacobian.T @ error
        blocked = ((joints >= 100) & (gradient > 0)) | ((joints <= -100) & (gradient < 0))
        free = ~blocked
        if not np.any(free):
            break
        delta = np.zeros_like(joints)
        delta[free] = step(jacobian[:, free], error)
        delta *= 5 / max(5, np.max(np.abs(delta)))
        for scale in (1, 0.5, 0.25, 0.125, 0.0625, 0.03125):
            candidate = np.clip(joints + scale * delta, -100, 100)
            candidate_position = tool_position(fk, candidate)
            candidate_error = target - candidate_position
            candidate_distance = np.linalg.norm(candidate_error)
            if candidate_distance < distance:
                joints = candidate
                position = candidate_position
                error = candidate_error
                distance = candidate_distance
                break
        else:
            break
        if distance <= MAX_POSITION_ERROR_M:
            return joints
    raise ValueError(f"{method} IK found no solution within tolerance at {target.tolist()}")


def joint_radian_limits(fk):
    return (np.asarray(fk.ranges, dtype=float).T - ZERO_TICK) * RAD_PER_TICK


def solve_analytic(fk, target, seed):
    """Use geometric yaw and planar two-link solutions for the OMX joint axes."""
    (base, shoulder, upper, forearm, wrist, tip) = [entry[0] for entry in fk.chain]
    lower, higher = joint_radian_limits(fk)
    seed_rad = lower + (seed + 100) / 200 * (higher - lower)
    upper_length = np.hypot(upper[0], upper[2])
    upper_offset = np.arctan2(upper[2], upper[0])
    forearm_length = forearm[0]
    x, y, z = target - base
    radius = np.hypot(x, y)
    heading = np.arctan2(y, x)

    # Position leaves tool pitch and roll free. Use the seed roll and sample
    # pitch, then solve the remaining joints in closed form for each pitch.
    pitch = np.r_[seed_rad[1:4].sum(), np.linspace(-np.pi, np.pi, 721)]
    cos_pitch, sin_pitch = np.cos(pitch), np.sin(pitch)
    best = None
    for roll in (seed_rad[4], np.clip(0.0, lower[4], higher[4])):
        offset_y = tip[1] * np.cos(roll)
        offset_z = tip[1] * np.sin(roll)
        if radius < abs(offset_y):
            continue
        radial = np.sqrt(max(0.0, radius**2 - offset_y**2))
        for forward in (radial, -radial):
            yaw = heading - np.arctan2(offset_y, forward)
            px = forward - (wrist[0] + tip[0]) * cos_pitch - offset_z * sin_pitch
            pz = z - shoulder[2] + (wrist[0] + tip[0]) * sin_pitch - offset_z * cos_pitch
            elbow_cos = (px**2 + pz**2 - upper_length**2 - forearm_length**2) / (
                2 * upper_length * forearm_length
            )
            reachable = np.abs(elbow_cos) <= 1 + 1e-10
            for bend in (1, -1):
                elbow_relative = bend * np.arccos(np.clip(elbow_cos, -1.0, 1.0))
                shoulder_angle = (
                    np.arctan2(-pz, px)
                    - np.arctan2(forearm_length * np.sin(elbow_relative),
                                 upper_length + forearm_length * np.cos(elbow_relative))
                    + upper_offset
                )
                elbow = elbow_relative - upper_offset
                angles = np.column_stack((
                    np.full(pitch.size, yaw), shoulder_angle, elbow,
                    pitch - shoulder_angle - elbow, np.full(pitch.size, roll),
                ))
                angles = lower + np.mod(angles - lower, 2 * np.pi)
                fits = reachable & np.all(angles <= higher + 1e-10, axis=1)
                if not np.any(fits):
                    continue
                options = angles[fits]
                distance = np.linalg.norm(options - seed_rad, axis=1)
                index = int(np.argmin(distance))
                if best is None or distance[index] < best[0]:
                    best = (distance[index], options[index])
    if best is None:
        raise ValueError(f"Analytic IK found no configuration for {target.tolist()}")
    joints = np.clip(200 * (best[1] - lower) / (higher - lower) - 100, -100, 100)
    if np.linalg.norm(tool_position(fk, joints) - target) > MAX_POSITION_ERROR_M:
        raise ValueError(f"Analytic IK exceeded position tolerance at {target.tolist()}")
    return joints


def make_trac_solver(fk):
    executable = WORKSPACE / "build/trac_ik/omx_trac_ik"
    if not executable.is_file():
        raise ValueError(
            "TRAC-IK helper missing. Build it with CMake from trac_ik/ "
            "after sourcing ROS Jazzy and installing trac_ik_lib."
        )
    motor_lower, motor_higher = joint_radian_limits(fk)
    urdf = ET.parse(fk.urdf_path).getroot()
    limits = [urdf.find(f"joint[@name='{name}']/limit") for name in JOINT_NAMES[:-1]]
    lower = np.maximum(motor_lower, [float(limit.attrib["lower"]) for limit in limits])
    higher = np.minimum(motor_higher, [float(limit.attrib["upper"]) for limit in limits])
    if np.any(lower >= higher):
        raise ValueError("TRAC-IK joint bounds do not overlap the calibrated limits")

    def solve(target, seed):
        seed_rad = motor_lower + (seed + 100) / 200 * (motor_higher - motor_lower)
        values = np.r_[lower, higher, np.clip(seed_rad, lower, higher), target, MAX_POSITION_ERROR_M]
        try:
            completed = subprocess.run(
                [str(executable), str(fk.urdf_path), *map(str, values)],
                capture_output=True, text=True, timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise ValueError(f"Could not run TRAC-IK helper: {error}") from error
        if completed.returncode == 3:
            raise ValueError(f"TRAC-IK found no configuration for {target.tolist()}")
        if completed.returncode != 0:
            raise ValueError(f"TRAC-IK helper failed: {completed.stderr.strip()}")
        line = next((line for line in completed.stdout.splitlines() if line.startswith("solution ")), "")
        radians = np.asarray([float(value) for value in line.split()[1:]])
        if radians.shape != lower.shape or not np.all(
            np.isfinite(radians) & (radians >= lower - 1e-8) & (radians <= higher + 1e-8)
        ):
            raise ValueError("TRAC-IK returned invalid joint angles")
        joints = np.clip(200 * (radians - motor_lower) / (motor_higher - motor_lower) - 100, -100, 100)
        if np.linalg.norm(tool_position(fk, joints) - target) > MAX_POSITION_ERROR_M:
            raise ValueError(f"TRAC-IK exceeded position tolerance at {target.tolist()}")
        return joints

    return solve


def make_solver(method, fk):
    if method == "trac-ik":
        return make_trac_solver(fk)
    if method == "pseudoinverse":
        return partial(solve_iterative, fk, step=pseudoinverse_step, method=method)
    if method == "jacobian-transpose":
        return partial(solve_iterative, fk, step=jacobian_transpose_step, method=method)
    return partial({"dls": solve_dls, "analytic": solve_analytic}[method], fk)
