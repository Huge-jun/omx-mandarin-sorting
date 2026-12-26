"""Time offline OMX transport waypoints using bounded continuous motion."""

import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
import math

import numpy as np

from src.kinematics.omx_fk import MOTOR_NAMES, POSITION_FIELDS, RAD_PER_TICK, WORKSPACE, ZERO_TICK

def monotone_velocities(slopes, durations):
    """Use a weighted harmonic mean where a joint keeps moving in one direction."""
    velocities = np.zeros((len(slopes) + 1, slopes.shape[1]))
    for index, (left, right) in enumerate(zip(slopes, slopes[1:]), start=1):
        same_direction = left * right > 0
        before, after = durations[index - 1:index + 1]
        w1, w2 = 2 * after + before, after + 2 * before
        velocities[index, same_direction] = (w1 + w2) / (
            w1 / left[same_direction] + w2 / right[same_direction]
        )
    return velocities


def spline_profile(delta, durations):
    velocities = monotone_velocities(delta / durations[:, None], durations)
    start_tangent = velocities[:-1] * durations[:, None]
    end_tangent = velocities[1:] * durations[:, None]
    cubic = start_tangent + end_tangent - 2 * delta
    quadratic = 3 * delta - 2 * start_tangent - end_tangent

    # Velocity extrema are endpoints or roots of the linear acceleration.
    critical = np.divide(-quadratic, 3 * cubic,
                         out=np.zeros_like(quadratic), where=cubic != 0)
    critical = np.clip(critical, 0, 1)
    critical_velocity = (3 * cubic * critical + 2 * quadratic) * critical + start_tangent
    peak_speed = max(float(np.abs(velocities).max()),
                     float(np.max(np.abs(critical_velocity) / durations[:, None])))
    peak_acceleration = float(np.max(
        np.maximum(np.abs(2 * quadratic), np.abs(6 * cubic + 2 * quadratic))
        / durations[:, None] ** 2
    ))
    return start_tangent, quadratic, cubic, peak_speed, peak_acceleration


def shorten_segments(delta, durations, speed_limit, acceleration_limit):
    """Shorten each segment while rechecking the whole continuous curve."""
    for factor in (0.90, 0.97):
        for _ in range(12):
            changed = False
            for index in range(len(durations)):
                trial = durations.copy()
                trial[index] *= factor
                _, _, _, speed, acceleration = spline_profile(delta, trial)
                if speed <= speed_limit and acceleration <= acceleration_limit:
                    durations = trial
                    changed = True
            if not changed:
                break
    return durations


def time_waypoints(joints, speed_limit, acceleration_limit, sample_period, min_duration=0.0):
    moving = np.r_[True, np.any(np.diff(joints, axis=0) != 0, axis=1)]
    joints = joints[moving]
    if len(joints) == 1:
        return {"duration_s": 0.0, "peak_joint_speed_rad_s": 0.0,
                "peak_joint_acceleration_rad_s2": 0.0,
                "points": [{"time_s": 0.0, "position_rad": joints[0].tolist()}]}

    delta = np.diff(joints, axis=0)
    durations = np.sqrt(np.max(np.abs(delta), axis=1))
    _, _, _, speed, acceleration = spline_profile(delta, durations)
    durations *= max(speed / speed_limit, math.sqrt(acceleration / acceleration_limit))
    durations = shorten_segments(delta, durations, speed_limit, acceleration_limit)
    start_tangent, quadratic, cubic, peak_speed, peak_acceleration = spline_profile(delta, durations)
    base_duration = float(durations.sum())
    steps = max(1, math.ceil(max(base_duration, min_duration) / sample_period))
    stretch = steps * sample_period / base_duration
    knots = np.r_[0.0, np.cumsum(durations * stretch)]
    points = []
    for step in range(steps + 1):
        timestamp = step * sample_period
        segment = min(np.searchsorted(knots, timestamp, side="right") - 1, len(delta) - 1)
        fraction = np.clip((timestamp - knots[segment]) / (durations[segment] * stretch), 0, 1)
        position = joints[segment] + fraction * (
            start_tangent[segment] + fraction * (quadratic[segment] + fraction * cubic[segment])
        )
        if step == steps:
            position = joints[-1]
        points.append({"time_s": round(timestamp, 9), "position_rad": position.tolist()})
    return {
        "duration_s": points[-1]["time_s"],
        "peak_joint_speed_rad_s": peak_speed / stretch,
        "peak_joint_acceleration_rad_s2": peak_acceleration / stretch**2,
        "points": points,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("waypoints", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--speed", type=float, default=0.4, help="Offline joint speed limit in rad/s")
    parser.add_argument("--acceleration", type=float, default=0.8, help="Offline joint acceleration limit in rad/s²")
    parser.add_argument("--sample-period", type=float, default=0.02, help="Output sample interval in seconds")
    parser.add_argument("--min-duration", type=float, default=0.0, help="Minimum movement duration in seconds")
    args = parser.parse_args()
    if not all(math.isfinite(value) and value > 0 for value in
               (args.speed, args.acceleration, args.sample_period)):
        parser.error("Speed, acceleration and sample period must be finite and positive")
    if not math.isfinite(args.min_duration) or args.min_duration < 0:
        parser.error("Minimum duration must be finite and nonnegative")
    source = json.loads(args.waypoints.read_text())
    if source.get("arm") != "right" or source.get("kind") != "offline_waypoints":
        parser.error("Expected an offline right-arm waypoint file")
    calibration = json.loads(
        (WORKSPACE / "calibration/follower/omx_follower_right.json").read_text()
    )
    ranges = np.array([[calibration[name]["range_min"], calibration[name]["range_max"]]
                       for name in MOTOR_NAMES])
    trajectories = {}
    for destination, path in source["paths"].items():
        normalized = np.array([[point["joint_positions_normalized"][field] for field in POSITION_FIELDS]
                               for point in path["waypoints"]])
        if len(normalized) < 2 or not np.all(np.isfinite(normalized) & (np.abs(normalized) <= 100)):
            parser.error(f"Invalid joints for {destination}")
        joints = (ranges[:, 0] + (normalized + 100) / 200 * np.diff(ranges, axis=1).ravel()
                  - ZERO_TICK) * RAD_PER_TICK
        trajectory = time_waypoints(
            joints, args.speed, args.acceleration, args.sample_period, args.min_duration
        )
        trajectories[destination] = trajectory
        print(f"{destination}: {trajectory['duration_s']:.2f} s, "
              f"{trajectory['peak_joint_speed_rad_s']:.3f} rad/s, "
              f"{trajectory['peak_joint_acceleration_rad_s2']:.3f} rad/s²")
    with args.output.open("x") as output:
        json.dump({
            "arm": "right", "kind": "offline_timed_trajectory", "source": str(args.waypoints),
            "joint_names": MOTOR_NAMES, "sample_period_s": args.sample_period,
            "joint_speed_limit_rad_s": args.speed,
            "joint_acceleration_limit_rad_s2": args.acceleration,
            "paths": trajectories,
        }, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
