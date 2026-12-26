"""Move the right-arm joints from their measured pose to a taught destination."""

import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from collections.abc import Callable
from datetime import datetime, timezone
import json
import time

import numpy as np
from lerobot.robots.omx_follower import OmxFollower, OmxFollowerConfig

from src.kinematics.ik_solvers import IK_METHODS, make_solver
from src.control.motor_rate_gate import MotorRateError
from src.kinematics.omx_fk import MOTOR_NAMES, POSITION_FIELDS, RAD_PER_TICK, WORKSPACE, ZERO_TICK, OmxFollowerFK
from src.control.plan_right_transport import DESTINATIONS, plan, solve_position
from src.control.time_right_transport import time_waypoints

PORT = "/dev/omx_follower_right"
PERIOD = 0.02
FRUIT_DESTINATIONS = {"large": "large-basket", "small": "small-to-left", "suspect": "discard"}
ARRIVAL_TOLERANCE_M = 0.005
# Open command at the start of the recorded right-arm large-fruit demonstration.
DEMO_OPEN = 47.17948532104492


class IKPlanningError(ValueError):
    """No trajectory was sent because the IK plan could not be built."""


def raised_release(fk, release, centimeters, inset_m=0.0, solver=None):
    if centimeters == 0 and inset_m == 0:
        return release
    target = np.asarray(release["xyz_m"]) + np.array([-inset_m, 0.0, centimeters / 100])
    seed = np.array([release["joint_positions_normalized"][name] for name in POSITION_FIELDS])
    joints = solve_position(fk, target, seed) if solver is None else solver(target, seed)
    positions = dict(zip(POSITION_FIELDS, joints.tolist()))
    return {**release, "xyz_m": target.tolist(), "joint_positions_normalized": positions,
            "rotation_matrix": fk.pose(positions)[:3, :3].tolist()}


def log_arrival_motor_state(bus, names, goal, measured, log):
    state = {"event": "arrival_motor_state",
             "position_error_ticks": {name: measured[name] - goal[name] for name in names}}
    for register in ("Goal_Position", "Torque_Enable", "Hardware_Error_Status", "Present_PWM", "Goal_PWM"):
        try:
            state[register] = bus.sync_read(register, motors=names, normalize=False)
        except (RuntimeError, ValueError, OSError) as error:
            state[f"{register}_error"] = str(error)
    log(state)


def move(bus, fk, release, log, sleep=time.sleep, *, solver=None, preview=False,
         travel_height_m=None, approach_inset_m=0.0, departure_inset_m=0.0,
         require_arrival_position=True, fixed_travel_height=False, rate_gate=None, fallback_ik=None,
         min_duration_s=12.0,
         compensate_goal: Callable[[dict[str, int]], dict[str, int]] | None = None):
    names = list(MOTOR_NAMES)
    modes = bus.sync_read("Operating_Mode", motors=names, normalize=False)
    if any(modes[name] not in (3, 4) for name in names):
        raise RuntimeError("The arm motors must be in position control mode")

    current = bus.sync_read("Present_Position", motors=names, normalize=False)
    ticks = np.array([current[name] for name in names])
    low, high = np.asarray(fk.ranges).T
    start = 200 * (ticks - low) / (high - low) - 100
    plan_options = {
        "level_traverse": travel_height_m is not None,
        "travel_height_m": travel_height_m,
        "approach_inset_m": approach_inset_m,
        "departure_inset_m": departure_inset_m,
        "fixed_travel_height": fixed_travel_height,
    }
    try:
        waypoints = plan(fk, start, release, solver=solver, **plan_options)
    except ValueError as error:
        if fallback_ik is None:
            raise IKPlanningError(str(error)) from error
        log({"event": "ik_plan_retry", "fallback_ik": fallback_ik,
             "start_ticks": current, "reason": str(error)})
        try:
            waypoints = plan(fk, start, release, solver=make_solver(fallback_ik, fk), **plan_options)
        except ValueError as fallback_error:
            raise IKPlanningError(str(fallback_error)) from fallback_error
        log({"event": "ik_plan_recovered", "solver": fallback_ik})
    normalized = np.array([
        [row["joint_positions_normalized"][field] for field in POSITION_FIELDS]
        for row in waypoints
    ])
    radians = (low + (normalized + 100) / 200 * (high - low) - ZERO_TICK) * RAD_PER_TICK
    trajectory = time_waypoints(radians, 0.22, 0.25, PERIOD, min_duration=min_duration_s)
    log({"event": "plan", "start_ticks": current, "duration_s": trajectory["duration_s"],
         "destination_xyz_m": release["xyz_m"]})

    print(f"Target XYZ in arm base (mm): {np.asarray(release['xyz_m']) * 1000}")
    print(f"Planned duration: {trajectory['duration_s']:.2f} s")
    if preview:
        return

    torque = bus.sync_read("Torque_Enable", motors=names, normalize=False)
    disabled = [name for name in names if not torque[name]]
    if disabled:
        if rate_gate is not None:
            raise MotorRateError(f"Joint torque was lost before IK: {disabled}.")
        for name in disabled:
            bus.write("Goal_Position", name, current[name], normalize=False)
        bus.enable_torque(disabled)

    goal = nominal_goal = current
    peak_offsets = {}
    if rate_gate is not None:
        # Keep the rate gate anchored to its last command during a supported retreat.
        if compensate_goal is None:
            rate_gate.reach(current)
    for point in trajectory["points"][1:]:
        sleep(PERIOD)
        ticks = np.rint(np.asarray(point["position_rad"]) / RAD_PER_TICK + ZERO_TICK).astype(int)
        nominal_goal = dict(zip(names, ticks.tolist()))
        goal = nominal_goal
        if compensate_goal is not None:
            goal = compensate_goal(nominal_goal)
            for name, nominal in nominal_goal.items():
                offset = goal[name] - nominal
                if abs(offset) > abs(peak_offsets.get(name, 0)):
                    peak_offsets[name] = offset
        if rate_gate is None:
            bus.sync_write("Goal_Position", goal, normalize=False)
        else:
            rate_gate.reach(goal)
    immediate = bus.sync_read("Present_Position", motors=names, normalize=False)
    sleep(1.0)
    measured = bus.sync_read("Present_Position", motors=names, normalize=False)
    measured_ticks = np.array([measured[name] for name in names])
    measured_state = 200 * (measured_ticks - low) / (high - low) - 100
    measured_xyz = fk.pose(dict(zip(POSITION_FIELDS, measured_state)))[:3, 3].tolist()
    error = float(np.linalg.norm(np.asarray(measured_xyz) - release["xyz_m"]))
    end = {"event": "end", "goal_ticks": goal, "immediate_ticks": immediate,
           "measured_ticks": measured, "measured_xyz_m": measured_xyz}
    if compensate_goal is not None:
        end.update(nominal_goal_ticks=nominal_goal, peak_compensation_ticks=peak_offsets)
    log(end)
    log({"event": "arrival_check", "position_error_m": error, "within_position_tolerance": error <= ARRIVAL_TOLERANCE_M})
    if error > ARRIVAL_TOLERANCE_M:
        log_arrival_motor_state(bus, names, goal, measured, log)
        if require_arrival_position:
            raise RuntimeError(f"Measured tool position is {error * 1000:.1f} mm from the target.")
        log({"event": "arrival_position_warning", "position_error_m": error})
    print(f"Measured tool height after arrival command: {measured_xyz[2] * 100:.2f} cm")
    print("Final measured joint error (deg):",
          ", ".join(f"{name}={(measured[name] - goal[name]) * 360 / 4096:+.2f}" for name in names))


def open_empty_gripper(bus, log, sleep=time.sleep):
    motor = "gripper"
    if bus.read("Operating_Mode", motor, normalize=False) != 5:
        raise RuntimeError("The gripper must be configured in current-based position mode")
    before = bus.read("Present_Position", motor)
    if not bus.read("Torque_Enable", motor, normalize=False):
        bus.write("Goal_Position", motor, before)
        bus.enable_torque([motor])
    bus.write("Goal_Position", motor, DEMO_OPEN)
    sleep(1.0)
    measured = bus.read("Present_Position", motor)
    log({"event": "gripper_open", "before": before, "command": DEMO_OPEN, "measured": measured})
    print(f"Gripper opening command: {DEMO_OPEN:.1f}; measured: {measured:.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    route = parser.add_mutually_exclusive_group(required=True)
    route.add_argument("destination", nargs="?", choices=DESTINATIONS)
    route.add_argument("--fruit", choices=tuple(FRUIT_DESTINATIONS),
                       help="Route an already classified fruit using the stored destination exactly")
    parser.add_argument("--preview", action="store_true", help="Read current joint positions and plan without moving")
    parser.add_argument("--ik", choices=IK_METHODS, default="dls")
    parser.add_argument("--raise-cm", type=float, help="Raise the taught goal vertically by this many centimeters")
    parser.add_argument("--open-gripper", action="store_true",
                        help="Also test opening the empty gripper after the transport")
    args = parser.parse_args()
    if args.fruit is not None and args.raise_cm is not None:
        parser.error("--fruit uses the stored coordinates exactly")
    if args.preview and args.open_gripper:
        parser.error("--open-gripper requires a move")
    destination = FRUIT_DESTINATIONS[args.fruit] if args.fruit else args.destination
    if not Path(PORT).is_char_device():
        parser.exit(1, f"Right follower serial device unavailable: {PORT}\n")
    release_path = WORKSPACE / f"config/destinations/right/{destination}.json"
    release = json.loads(release_path.read_text())["release"]
    calibration = WORKSPACE / "calibration/follower"
    fk = OmxFollowerFK(calibration / "omx_follower_right.json")
    raise_cm = args.raise_cm if args.raise_cm is not None else 0.0
    inset_m = 0.0
    if args.fruit is None and destination == "large-basket" and args.raise_cm is None:
        raise_cm = 1.0
        inset_m = 0.002
    try:
        solver = make_solver(args.ik, fk)
        release = raised_release(fk, release, raise_cm, inset_m, solver=solver)
    except ValueError as error:
        parser.error(str(error))
    follower = OmxFollower(OmxFollowerConfig(
        port=PORT, id="omx_follower_right", calibration_dir=calibration,
    ))
    bus = follower.bus
    folder = WORKSPACE / "runs"
    folder.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = folder / f"right_ik_{destination}_{stamp}.jsonl"
    with path.open("x", buffering=1) as output:
        def log(event):
            output.write(json.dumps(event) + "\n")

        try:
            log({"event": "ik_solver", "method": args.ik})
            bus.connect()
            if not bus.is_calibrated:
                raise RuntimeError("Live joint calibration differs from workspace calibration.")
            print(f"Right arm destination: {destination}")
            move(bus, fk, release, log, solver=solver, preview=args.preview)
            if args.open_gripper:
                open_empty_gripper(bus, log)
        except (Exception, KeyboardInterrupt) as error:
            message = str(error) or type(error).__name__
            log({"event": "error", "message": message})
            parser.exit(1, f"{message}\nLog: {path}\n")
        finally:
            if bus.is_connected:
                bus.disconnect(disable_torque=False)
    print(f"Log: {path}")


if __name__ == "__main__":
    main()
