"""Preview or execute a short Cartesian move of the right OMX follower."""

import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from collections import deque
import time

import numpy as np

from src.kinematics.ik_solvers import make_solver, tool_position
from src.kinematics.omx_fk import MOTOR_NAMES, RAD_PER_TICK, WORKSPACE, ZERO_TICK, OmxFollowerFK
from src.control.time_right_transport import time_waypoints

PORT = Path("/dev/omx_follower_right")
CALIBRATION = WORKSPACE / "calibration/follower"
PERIOD = 0.05
MAX_MOVE_MM = 20
MAX_JOINT_TRAVEL_DEG = 12
FK_TOLERANCE_MM = 1
ARRIVAL_TOLERANCE_MM = 5
PROGRESS_WINDOW_STEPS = 6
MIN_PROGRESS_DEMAND_TICKS = 8
MIN_PROGRESS_TICKS = 3


def read_ticks(bus):
    values = bus.sync_read("Present_Position", motors=list(MOTOR_NAMES), normalize=False)
    return np.array([values[name] for name in MOTOR_NAMES])


def normalized(fk, ticks):
    low, high = np.asarray(fk.ranges).T
    if np.any((ticks < low) | (ticks > high)):
        raise ValueError("Motor feedback is outside the calibrated range.")
    return 200 * (ticks - low) / (high - low) - 100


def build_move(fk, start_ticks, offset_mm):
    distance = np.linalg.norm(offset_mm)
    if not np.isfinite(distance) or not 1 <= distance <= MAX_MOVE_MM:
        raise ValueError(f"Move must be between 1 and {MAX_MOVE_MM} mm.")
    joints = normalized(fk, start_ticks)
    start = tool_position(fk, joints)
    target = start + np.asarray(offset_mm) / 1000
    solver = make_solver("dls", fk)
    low, high = np.asarray(fk.ranges).T
    knots = [start_ticks]
    count = int(np.ceil(distance / 4))
    for waypoint in np.linspace(start, target, count + 1)[1:]:
        joints = solver(waypoint, joints)
        knots.append(low + (joints + 100) * (high - low) / 200)
    trajectory = time_waypoints((np.array(knots) - ZERO_TICK) * RAD_PER_TICK,
                                0.12, 0.25, PERIOD, min_duration=2)
    ticks = np.rint([np.asarray(p["position_rad"]) / RAD_PER_TICK + ZERO_TICK
                     for p in trajectory["points"]]).astype(int)
    if np.max(abs(ticks - start_ticks)) * 360 / 4096 > MAX_JOINT_TRAVEL_DEG:
        raise ValueError("Joint travel exceeds 12 degrees. Use a smaller move or a different start pose.")
    points = np.array([tool_position(fk, normalized(fk, row)) for row in ticks])
    direction = target - start
    fraction = np.clip((points - start) @ direction / (direction @ direction), 0, 1)
    deviation = np.linalg.norm(points - (start + fraction[:, None] * direction), axis=1) * 1000
    endpoint_error = np.linalg.norm(points[-1] - target) * 1000
    if max(deviation.max(), endpoint_error) > FK_TOLERANCE_MM:
        raise ValueError("The integer motor commands exceed the 1 mm FK tolerance.")
    return start, target, ticks, endpoint_error


def check_progress(history, measured, previous):
    history.append((measured, previous))
    if len(history) <= PROGRESS_WINDOW_STEPS:
        return
    start, start_goal = history[0]
    demand = start_goal - start
    axis = int(np.argmax(abs(demand)))
    direction = np.sign(demand[axis])
    progress = direction * (measured[axis] - start[axis])
    remaining = direction * (previous[axis] - measured[axis])
    if (abs(demand[axis]) >= MIN_PROGRESS_DEMAND_TICKS
            and remaining >= MIN_PROGRESS_DEMAND_TICKS and progress < MIN_PROGRESS_TICKS):
        raise RuntimeError(f"{MOTOR_NAMES[axis]} did not make progress toward its goal. Motion stopped.")


def write_joint_goal(bus, goal, *, verify=False):
    values = dict(zip(MOTOR_NAMES, goal.tolist()))
    bus.sync_write("Goal_Position", values, normalize=False)
    if verify:
        echoed = bus.sync_read("Goal_Position", motors=list(MOTOR_NAMES), normalize=False)
        if echoed != values:
            raise RuntimeError(f"Goal readback mismatch. Sent {values}. Read back {echoed}.")
    return values


def execute(bus, fk, ticks, target, *, feedback_trace=None, monitor_progress=False,
            tracking_limit_ticks=40, verify_commands=False, extra_settle_s=0.0,
            require_arrival=True, command_offset=None):
    names = list(MOTOR_NAMES)
    modes = bus.sync_read("Operating_Mode", motors=names, normalize=False)
    if any(modes[name] not in (3, 4) for name in names):
        raise RuntimeError("Arm motors must already be in position control mode.")
    torque = bus.sync_read("Torque_Enable", motors=names, normalize=False)
    if any(not torque[name] for name in names):
        raise RuntimeError("Arm joint torque must already be on.")
    if np.max(abs(read_ticks(bus) - ticks[0])) > 3:
        raise RuntimeError("Arm moved after preview. Run the preview again.")
    commands = ticks if command_offset is None else ticks + command_offset
    low, high = np.asarray(fk.ranges).T
    if np.any((commands < low) | (commands > high)):
        raise ValueError("The planned motor commands exceed the calibrated range.")

    history = deque(maxlen=PROGRESS_WINDOW_STEPS + 1)
    previous = commands[0]
    try:
        for index, goal in enumerate(commands[1:], start=1):
            if feedback_trace is not None or tracking_limit_ticks is not None or monitor_progress:
                measured_ticks = read_ticks(bus)
                if feedback_trace is not None:
                    feedback_trace.append({
                        "step": index,
                        "present_ticks": measured_ticks.tolist(),
                        "previous_goal_ticks": previous.tolist(),
                        "next_goal_ticks": goal.tolist(),
                    })
                if tracking_limit_ticks is not None and np.max(abs(measured_ticks - previous)) > tracking_limit_ticks:
                    raise RuntimeError(f"Arm joint tracking exceeded {tracking_limit_ticks} ticks.")
                if monitor_progress:
                    check_progress(history, measured_ticks, previous)
            write_joint_goal(bus, goal, verify=verify_commands)
            previous = goal
            time.sleep(PERIOD)
    except (KeyboardInterrupt, RuntimeError, OSError):
        try:
            hold = read_ticks(bus)
            normalized(fk, hold)
            bus.sync_write("Goal_Position", dict(zip(names, hold.tolist())), normalize=False)
        except (RuntimeError, OSError, ValueError) as error:
            print(f"Could not send a hold command: {error}", flush=True)
        raise

    time.sleep(0.5)
    measured = tool_position(fk, normalized(fk, read_ticks(bus)))
    error = np.linalg.norm(measured - target) * 1000
    deadline = time.monotonic() + extra_settle_s
    while error > ARRIVAL_TOLERANCE_MM and time.monotonic() < deadline:
        time.sleep(PERIOD)
        measured = tool_position(fk, normalized(fk, read_ticks(bus)))
        error = np.linalg.norm(measured - target) * 1000
    print(f"Measured FK position (mm): {(measured * 1000).round(1)}. Error: {error:.2f} mm.")
    if require_arrival and error > ARRIVAL_TOLERANCE_MM:
        raise RuntimeError("Measured FK position is more than 5 mm from the target.")
    return measured, error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offset-mm", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        default=[0, 0, 10], help="Relative move along the right arm base axes")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--start-ticks", type=int, nargs=5, metavar="TICK",
                      help="Use saved motor ticks for an offline preview")
    mode.add_argument("--execute", action="store_true", help="Execute after the live preview and confirmation")
    args = parser.parse_args()
    fk = OmxFollowerFK(CALIBRATION / "omx_follower_right.json")
    bus = None
    try:
        if args.start_ticks is not None:
            start_ticks = np.array(args.start_ticks)
        else:
            if not PORT.is_char_device():
                raise RuntimeError(f"Right follower serial device unavailable: {PORT}")
            from lerobot.robots.omx_follower import OmxFollower, OmxFollowerConfig

            follower = OmxFollower(OmxFollowerConfig(
                port=str(PORT), id="omx_follower_right", calibration_dir=CALIBRATION))
            bus = follower.bus
            bus.connect()
            if not bus.is_calibrated:
                raise RuntimeError("Live calibration differs from the workspace calibration.")
            start_ticks = read_ticks(bus)

        start, target, ticks, endpoint_error = build_move(fk, start_ticks, args.offset_mm)
        print(f"Right arm base XYZ (mm): {(start * 1000).round(1)} -> {(target * 1000).round(1)}")
        print(f"Goal ticks: {dict(zip(MOTOR_NAMES, ticks[-1].tolist()))}")
        print(f"Planned FK error: {endpoint_error:.2f} mm.")
        if args.execute:
            if input("Clear the arm's path. Type MOVE to proceed: ").strip() == "MOVE":
                execute(bus, fk, ticks, target)
    except (ValueError, RuntimeError, OSError, EOFError, KeyboardInterrupt) as error:
        parser.exit(1, f"{str(error) or 'Stopped.'}\n")
    finally:
        if bus is not None and bus.is_connected:
            bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
