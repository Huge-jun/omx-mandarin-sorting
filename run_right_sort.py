"""Pick and sort one fruit in the right-arm workspace."""

import argparse
from datetime import datetime, timezone
import json
from math import radians
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.robots.omx_follower import OmxFollower, OmxFollowerConfig
from lerobot.utils.control_utils import predict_action
from lerobot.vision.inspect_top_view import dark_defects, inspect
from lerobot.vision.pick_observation import prepare_pick_observation
from lerobot.vision.roi_mask import make_arm_masks

from src.policy.act_policy import deployed_policy_path, load_act_policy
from src.vision.capture_camera import recording_camera_settings
from src.kinematics.ik_solvers import IK_METHODS, make_solver
from src.kinematics.omx_fk import LiftCompletion, OmxFollowerFK, POSITION_FIELDS, RAD_PER_TICK, WORKSPACE, ZERO_TICK
from experiments.run_empty_transport import FRUIT_DESTINATIONS, move, raised_release

FIELDS = (*POSITION_FIELDS, "gripper.pos")
TARGET_FIELDS = ("target.cx_norm", "target.cy_norm")
FPS = 10
DEFAULT_SORT_IK = "dls"
MIN_LIFT_M = 0.080
MIN_HANDOFF_HEIGHT_M = 0.120
CONTACT_SETTLE_S = 0.30
CONTACT_POSITION_TOLERANCE = 0.6
MAX_SETTLED_GRIPPER_VELOCITY = 1  # Raw Present_Velocity units.
GRASP_CONFIRM_S = 0.75
GRASP_CONFIRM_FRAMES = 3
WRIST_MAX_AGE_MS = 200
DESTINATIONS_BY_ARM = {
    "right": FRUIT_DESTINATIONS,
    "left": {"large": "large-to-right", "small": "small-basket", "suspect": "discard"},
}
# Retract from the outer edge of the arm's reach at transport height.
APPROACH_INSET_M = {("right", "large-basket"): 0.015, ("left", "small-basket"): 0.02}
RELEASE_HEIGHT_OFFSET_CM = {("left", "small-basket"): 3.0, ("right", "small-to-left"): 0.5}
LEFT_RETURN_APPROACH_OFFSET_M = 0.05
# Opening limit used by the OMX-F teleop controller.
GRIPPER_MAX_OPEN_RAD = 1.1
GRIPPER_RELEASE_MARGIN_DEG = 3
GRIPPER_RELEASE_TOLERANCE_DEG = 1
RETURN_JOINT_TOLERANCE = 3.0  # Normalized joint units, about 61 ticks at full range.
RETURN_GRIPPER_TOLERANCE = 1.5


class GraspHandoff:
    def __init__(self, size):
        self.size = size
        self.opening = 0.0
        self.contact_height = None
        self.stable_since = None
        self.stable_grip = None

    def update(self, now, height, grip, goal):
        self.opening = max(self.opening, grip)
        if goal is None or self.opening - goal < 4 or not grip_contact(self.size, grip, goal):
            self.contact_height = self.stable_since = self.stable_grip = None
            return False
        if self.contact_height is None:
            self.contact_height = height
        if self.stable_grip is None or abs(grip - self.stable_grip) > CONTACT_POSITION_TOLERANCE:
            self.stable_since = now
            self.stable_grip = grip
        return (now - self.stable_since >= CONTACT_SETTLE_S
                and self.rise(height) >= MIN_LIFT_M
                and height >= MIN_HANDOFF_HEIGHT_M)

    def rise(self, height):
        return 0.0 if self.contact_height is None else height - self.contact_height


def select_target(camera, masks, arm):
    previous = None
    stable = []
    last_frame = None
    evidence = None
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        frame = camera.read_latest()
        if frame is last_frame:
            time.sleep(0.02)
            continue
        last_frame = frame
        if frame.shape[:2] != masks[arm].shape:
            raise RuntimeError("Top camera resolution differs from the ROI calibration.")
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        _, saturation, value = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
        detections = [
            (contour, np.array(xy), size, dark_defects(value, contour, saturation))
            for contour, xy, size, candidate_arm in inspect(bgr, masks) if candidate_arm == arm
        ]
        if not detections:
            previous = None
            stable.clear()
            continue
        contour, xy, size, defects = min(detections, key=lambda row: (row[2] != "large", *row[1]))
        if previous is None or size != previous[1] or np.linalg.norm(xy - previous[0]) > 8:
            previous = xy, size
            stable.clear()
            evidence = None
        stable.append((xy, defects))
        if evidence is None or len(defects) > len(evidence[2]):
            evidence = bgr, contour, defects
        if len(stable) == 5:
            center = np.median([point for point, _ in stable], axis=0)
            votes = sum(bool(patches) for _, patches in stable)
            return center, size, votes, evidence, detections
    raise RuntimeError(f"No stable fruit target in the {arm}-arm workspace.")


def save_classification(arm, center, size, votes, destination, evidence, detections):
    folder = WORKSPACE / "runs"
    folder.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = folder / f"{arm}_sort_{stamp}"
    image, contour, defects = evidence
    if not cv2.imwrite(str(path.with_suffix(".png")), image):
        print("Warning: could not save the target frame.", flush=True)
    data = {"arm": arm, "center_px": center.tolist(), "size": size, "suspect": destination == "discard",
            "defect_votes": votes, "destination": destination, "detected_patches_xywh": defects,
            "target_contour": contour.reshape(-1, 2).tolist(),
            "final_frame_candidates": [
                {"center_px": xy.tolist(), "size": candidate_size, "detected_patches_xywh": patches}
                for _, xy, candidate_size, patches in detections
            ]}
    with path.with_suffix(".json").open("x") as output:
        json.dump(data, output, indent=2)
    print(f"Defect votes: {votes}/5 | classification: {path.with_suffix('.json')}", flush=True)
    return path


def fruit_in_jaws(rgb):
    mask = cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), (2, 65, 85), (42, 255, 255))
    height, width = mask.shape
    # Held small fruit appears between the jaws at the bottom of this wrist view.
    jaw_area = mask[height * 4 // 5:, width // 4: width * 3 // 4]
    contours, _ = cv2.findContours(jaw_area, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return any(cv2.contourArea(contour) > jaw_area.size * 0.14 for contour in contours)


def grip_contact(size, grip, close_goal):
    if grip - close_goal < 1.5:
        return False
    if size == "large":
        return grip >= 54
    # Small fruit is confirmed separately using consecutive wrist frames.
    return True


def confirm_large_grasp(bus, sent_goal):
    motor = "gripper"
    goal = bus.read("Goal_Position", motor)
    calibration = bus.calibration[motor]
    position_step = 100 / (calibration.range_max - calibration.range_min)
    if abs(goal - sent_goal) > position_step + 1e-9:
        raise RuntimeError(f"Gripper goal readback {goal:.2f} differs from the sent goal {sent_goal:.2f}.")

    deadline = time.monotonic() + GRASP_CONFIRM_S
    stable_since = None
    stable_position = None
    while time.monotonic() < deadline:
        if bus.read("Goal_Position", motor) != goal:
            raise RuntimeError("Gripper goal changed during the grasp check.")
        grip = bus.read("Present_Position", motor)
        if not grip_contact("large", grip, goal):
            raise RuntimeError("Large-fruit contact lost before IK: "
                               f"goal={goal:.2f}, grip={grip:.2f}, gap={grip - goal:.2f}.")
        velocity = bus.read("Present_Velocity", motor, normalize=False)
        now = time.monotonic()
        if abs(velocity) > MAX_SETTLED_GRIPPER_VELOCITY:
            stable_since = stable_position = None
        elif stable_position is None or abs(grip - stable_position) > CONTACT_POSITION_TOLERANCE:
            stable_since, stable_position = now, grip
        elif now - stable_since >= CONTACT_SETTLE_S:
            print(f"Large-fruit grip verified: goal={goal:.2f} | grip={grip:.2f} | gap={grip - goal:.2f}", flush=True)
            return
        time.sleep(0.05)
    raise RuntimeError("The large-fruit grip did not settle at a fixed goal before IK transport.")


def small_grasp_failure(robot, close_goal, previous):
    camera = robot.cameras["wrist"]
    deadline = time.monotonic() + GRASP_CONFIRM_S
    visible_frames = 0
    while time.monotonic() < deadline:
        grip = robot.bus.read("Present_Position", "gripper")
        if not grip_contact("small", grip, close_goal):
            return f"Gripper contact lost: grip={grip:.2f}, goal={close_goal:.2f}, gap={grip - close_goal:.2f}."
        image = camera.read_latest(max_age_ms=WRIST_MAX_AGE_MS)
        if image is not previous:
            visible_frames = visible_frames + 1 if fruit_in_jaws(image) else 0
            if visible_frames >= GRASP_CONFIRM_FRAMES:
                return None
            previous = image
        time.sleep(0.05)
    return "The wrist camera could not confirm a small fruit in consecutive frames."


def pick(robot, fk, masks, center, arm, size, device, log):
    path = deployed_policy_path(arm, size)
    policy, pre, post = load_act_policy(path, str(device))
    log({"event": "act_policy_loaded", "arm": arm, "size": size, "path": str(path)})
    handoff = GraspHandoff(size)
    last_goal = None
    next_report = 0
    height = grip = 0.0
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        started = time.monotonic()
        observation = robot.get_observation()
        grip = observation["gripper.pos"]
        height = float(fk.pose(observation)[2, 3])
        ready = handoff.update(started, height, grip, last_goal)
        if ready:
            if size == "large":
                print("Checking the gripper at its fixed closing goal before IK.", flush=True)
                confirm_large_grasp(robot.bus, last_goal)
            else:
                print("Checking the wrist camera for a held fruit before IK.", flush=True)
                failure = small_grasp_failure(robot, last_goal, observation["wrist"])
                if failure is not None:
                    raise RuntimeError(failure)
            log({"event": "pick_confirmed", "height_mm": round(height * 1000, 1),
                 "rise_mm": round(handoff.rise(height) * 1000, 1), "grip": grip, "close_goal": last_goal})
            return
        if started >= next_report:
            log({"event": "pick_progress", "height_mm": round(height * 1000, 1),
                 "rise_mm": round(handoff.rise(height) * 1000, 1), "grip": grip, "close_goal": last_goal})
            next_report = started + 2

        obs = prepare_pick_observation(observation, center, arm, masks)
        frame = {"observation.state": np.array([obs[field] for field in (*FIELDS, *TARGET_FIELDS)], dtype=np.float32),
                 "observation.images.top": obs["top"], "observation.images.wrist": obs["wrist"]}
        action = predict_action(frame, policy, device, pre, post, policy.config.use_amp).cpu().numpy().reshape(-1)
        if action.shape != (6,) or not np.isfinite(action).all() or np.max(abs(action[:5])) > 100 or not 0 <= action[5] <= 100:
            raise RuntimeError("ACT returned an invalid motor command.")
        sent = robot.send_action(dict(zip(FIELDS, action.tolist())))
        last_goal = sent["gripper.pos"]
        time.sleep(max(0, 1 / FPS - (time.monotonic() - started)))
    raise RuntimeError(f"Pick timed out before IK. Height={height * 1000:.0f} mm, "
                       f"rise={handoff.rise(height) * 1000:.0f} mm, grip={grip:.2f}, goal={last_goal}.")


def release_fruit(robot, log):
    motor = "gripper"
    camera = robot.cameras["wrist"]
    opening = GRIPPER_MAX_OPEN_RAD - radians(GRIPPER_RELEASE_MARGIN_DEG)
    goal_ticks = round(ZERO_TICK + opening / RAD_PER_TICK)
    tolerance_ticks = radians(GRIPPER_RELEASE_TOLERANCE_DEG) / RAD_PER_TICK
    robot.bus.write("Goal_Position", motor, goal_ticks, normalize=False)
    log({"event": "release_open", "goal_ticks": goal_ticks})
    deadline = time.monotonic() + 3
    clear = 0
    previous = None
    while time.monotonic() < deadline:
        rate_gate.sample_feedback()
        grip_ticks = robot.bus.read("Present_Position", motor, normalize=False)
        if abs(grip_ticks - goal_ticks) <= tolerance_ticks:
            image = camera.read_latest()
            if image is not previous:
                clear = 0 if fruit_in_jaws(image) else clear + 1
                if clear >= 3:
                    log({"event": "release_confirmed", "measured_ticks": grip_ticks})
                    return
                previous = image
        else:
            clear = 0
        time.sleep(0.05)
    grip_ticks = robot.bus.read("Present_Position", motor, normalize=False)
    if abs(grip_ticks - goal_ticks) > tolerance_ticks:
        raise RuntimeError("Gripper did not reach the release position "
                           f"({grip_ticks} ticks measured, {goal_ticks} commanded).")
    raise RuntimeError("Gripper reached the release position, but wrist frames did not confirm the fruit cleared the jaws.")


def connect_arm(robot, log):
    bus = robot.bus
    bus.connect()
    if not bus.is_calibrated:
        raise RuntimeError("Live joint calibration differs from workspace calibration.")
    modes = bus.sync_read("Operating_Mode", normalize=False)
    if modes["gripper"] != 5 or any(modes[field.removesuffix(".pos")] not in (3, 4) for field in POSITION_FIELDS):
        raise RuntimeError("Follower motors are outside the required position-control modes.")
    start = bus.sync_read("Present_Position")
    torque = bus.sync_read("Torque_Enable", normalize=False)
    disabled = [name for name, enabled in torque.items() if not enabled]
    if disabled:
        raw = bus.sync_read("Present_Position", motors=disabled, normalize=False)
        bus.sync_write("Goal_Position", raw, normalize=False)
        bus.enable_torque(disabled)
    for name, camera in robot.cameras.items():
        try:
            camera.connect()
        except (RuntimeError, OSError, cv2.error) as error:
            log({"event": "camera_unavailable", "camera": name, "reason": str(error)})
    return start


def transport_to_destination(bus, fk, arm, destination, travel_height, inset, log, solver):
    path = WORKSPACE / f"config/destinations/{arm}/{destination}.json"
    taught = json.loads(path.read_text())["release"]
    height_offset = RELEASE_HEIGHT_OFFSET_CM.get((arm, destination), 0.0)
    release = raised_release(fk, taught, height_offset, solver=solver)
    log({"event": "ik_destination", "path": str(path), "xyz_m": release["xyz_m"],
         "taught_xyz_m": taught["xyz_m"], "height_offset_cm": height_offset})
    move(bus, fk, release, log, solver=solver, travel_height_m=travel_height, approach_inset_m=inset,
         require_arrival_position=False, fixed_travel_height=arm == "left")
    return True


def return_to_start(robot, fk, start, arm, travel_height, inset, log, solver):
    joints = {field: start[field.removesuffix(".pos")] for field in POSITION_FIELDS}
    home = {"xyz_m": fk.pose(joints)[:3, 3].tolist(), "joint_positions_normalized": joints}
    print("Returning to the measured starting pose before disabling torque.", flush=True)
    left = arm == "left"
    # Approach the folded left-arm home diagonally from farther out in +X.
    approach_inset = -LEFT_RETURN_APPROACH_OFFSET_M if left else 0.0
    move(robot.bus, fk, home, log, solver=solver, travel_height_m=travel_height,
         approach_inset_m=approach_inset, departure_inset_m=inset,
         require_arrival_position=False, fixed_travel_height=left)


def relax_at_start(bus, start):
    deadline = time.monotonic() + 3
    stable = 0
    previous = None
    while time.monotonic() < deadline:
        feedback = bus.sync_read("Present_Position")
        at_start = all(
            abs(feedback[name] - start[name]) <= (
                RETURN_GRIPPER_TOLERANCE if name == "gripper" else RETURN_JOINT_TOLERANCE
            )
            for name in start
        )
        stationary = previous is not None and all(abs(feedback[name] - previous[name]) <= 0.25 for name in start)
        stable = stable + 1 if at_start and stationary else 0
        if stable >= 3:
            bus.disable_torque()
            if any(bus.sync_read("Torque_Enable", normalize=False).values()):
                raise RuntimeError("Follower torque-off could not be verified.")
            print("Start pose reached. All follower motor torque is off.", flush=True)
            return
        previous = feedback
        time.sleep(0.10)
    feedback = previous if previous is not None else bus.sync_read("Present_Position")
    errors = {name: round(feedback[name] - start[name], 2) for name in start}
    raise RuntimeError(f"Return pose could not be confirmed. Normalized joint errors: {errors}. "
                       "Follower torque remains enabled.")


def main(arm="right"):
    parser = argparse.ArgumentParser(description=f"Pick and sort one fruit in the {arm}-arm workspace.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--ik", choices=IK_METHODS, default=DEFAULT_SORT_IK,
                        help="Solver for the outbound and return paths (default: %(default)s)")
    args = parser.parse_args()
    arm_id = f"omx_follower_{arm}"
    port = Path("/dev") / arm_id
    if not port.is_char_device():
        parser.exit(1, f"Follower serial device unavailable: {port}\n")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Choose --device cpu if required.")
    calibration = WORKSPACE / "calibration/follower"
    fk = OmxFollowerFK(calibration / f"{arm_id}.json")
    try:
        solver = make_solver(args.ik, fk)
    except ValueError as error:
        parser.error(str(error))
    cameras = {}
    for name, config in recording_camera_settings(arm).items():
        config.pop("type")
        config["index_or_path"] = Path(config["index_or_path"])
        cameras[name] = OpenCVCameraConfig(**config)
    robot = OmxFollower(OmxFollowerConfig(
        port=str(port), id=arm_id, calibration_dir=calibration,
        max_target_rate=12, disable_torque_on_disconnect=False, cameras=cameras,
    ))
    masks = make_arm_masks(WORKSPACE / "roi_config.json")
    device = torch.device(args.device)
    travel_height = LiftCompletion.for_arm(arm).target_z_m
    log_path = None
    phase = "connect"
    failed_phases = []

    def log(event):
        line = json.dumps({"arm": arm, "phase": phase, "ik": args.ik, **event})
        print(line, flush=True)
        if log_path is not None:
            try:
                with log_path.open("a") as output:
                    print(line, file=output)
            except OSError as error:
                print(f"Could not write run log {log_path}: {error}", flush=True)

    def run_stage(name, action, *args):
        nonlocal phase
        phase = name
        try:
            return action(*args)
        except Exception as error:
            failed_phases.append(name)
            log({"event": "stage_failed", "reason": str(error) or type(error).__name__})
            return None

    try:
        start = connect_arm(robot, log)
        target = run_stage("classify", select_target, robot.cameras["top"], masks, arm)
        departure_inset = 0.0
        if target is not None:
            center, size, votes, evidence, detections = target
            destination = DESTINATIONS_BY_ARM[arm]["suspect" if votes >= 3 else size]
            classification_path = run_stage(
                "classify", save_classification, arm, center, size, votes, destination, evidence, detections,
            )
            if classification_path is not None:
                log_path = classification_path.with_suffix(".jsonl")
            print(f"ACT: {size} | destination: {destination} | target pixels: {center.round(1)}", flush=True)
            inset = APPROACH_INSET_M.get((arm, destination), 0.0)
            run_stage("pick", pick, robot, fk, masks, center, arm, size, device, log)
            arrived = run_stage("ik_transport", transport_to_destination, robot.bus, fk,
                                arm, destination, travel_height, inset, log, solver)
            if arrived:
                departure_inset = inset
            run_stage("release", release_fruit, robot, log)

        run_stage("return", return_to_start, robot, fk, start, arm, travel_height, departure_inset, log, solver)
        run_stage("restore_gripper", robot.bus.write, "Goal_Position", "gripper", start["gripper"])
        run_stage("relax", relax_at_start, robot.bus, start)
        phase = "finish"
        log({"event": "complete", "failed_phases": failed_phases})
        if failed_phases:
            parser.exit(1, f"Sequence finished with failures in: {', '.join(failed_phases)}\n")
    except (RuntimeError, ValueError, OSError, KeyboardInterrupt) as error:
        reason = str(error) or type(error).__name__
        log({"event": "stopped", "reason": reason})
        parser.exit(1, f"Stopped ({phase}): {reason}\n")
    finally:
        try:
            if robot.bus.is_connected:
                robot.bus.disconnect(disable_torque=False)
        finally:
            for camera in robot.cameras.values():
                if camera.is_connected:
                    camera.disconnect()


if __name__ == "__main__":
    main()
