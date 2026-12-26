"""Shared ACT grasp and IK transport stages for either OMX arm."""

import argparse
from datetime import datetime, timezone
from functools import partial
import json
from math import hypot, radians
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
from src.control.motor_rate_gate import MotorRateError, MotorRateGate
from src.kinematics.omx_fk import LiftCompletion, MOTOR_NAMES, OmxFollowerFK, POSITION_FIELDS, RAD_PER_TICK, WORKSPACE, ZERO_TICK
from experiments.right_ik_jog import normalized, read_ticks
from experiments.run_empty_transport import FRUIT_DESTINATIONS, IKPlanningError, move, raised_release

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
TRANSFER_RECIPIENT = {("right", "small-to-left"): "left", ("left", "large-to-right"): "right"}
# Retract from the outer edge of the arm's reach at transport height.
APPROACH_INSET_M = {("right", "large-basket"): 0.015, ("left", "small-basket"): 0.02}
RELEASE_HEIGHT_OFFSET_CM = {("left", "small-basket"): 3.0, ("right", "small-to-left"): 0.5}
LEFT_RETURN_APPROACH_OFFSET_M = 0.05
RIGHT_TRANSFER_RETURN_LIFTS_CM = (9.0, 12.0)
RIGHT_TRANSFER_MIN_RISE_M = 0.03
# Initial correction based on measured positive errors of 89 and 35 ticks (medians).
RIGHT_TRANSFER_SUPPORT_TICKS = {"shoulder_lift": -40, "elbow_flex": -15}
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


def select_target(camera, masks, arm, allow_empty=False):
    previous = None
    stable = []
    last_frame = None
    evidence = None
    frames_seen = 0
    saw_candidate = False
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        frame = camera.read_latest()
        if frame is last_frame:
            time.sleep(0.02)
            continue
        last_frame = frame
        frames_seen += 1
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
        saw_candidate = True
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
    if allow_empty and frames_seen >= 5 and not saw_candidate:
        return None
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


def pick(robot, fk, masks, center, arm, size, device, log, rate_gate):
    path = deployed_policy_path(arm, size)
    policy, pre, post = load_act_policy(path, str(device))
    log({"event": "act_policy_loaded", "arm": arm, "size": size, "path": str(path)})
    handoff = GraspHandoff(size)
    last_goal = None
    sent = {}
    lowest_pose = None
    next_report = 0
    height = grip = 0.0
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        started = time.monotonic()
        observation = robot.get_observation()
        grip = observation["gripper.pos"]
        pose = fk.pose(observation)
        height = float(pose[2, 3])
        if size == "small" and (lowest_pose is None or height < lowest_pose["height_m"]):
            lowest_pose = {
                "event": "pick_lowest_pose",
                "height_m": height,
                "tool_tilt_from_down_deg": round(float(np.degrees(np.arccos(np.clip(-pose[2, 0], -1, 1)))), 1),
                "wrist_flex": observation["wrist_flex.pos"],
                "last_wrist_flex_goal": sent.get("wrist_flex"),
            }
        ready = handoff.update(started, height, grip, last_goal)
        if ready:
            if size == "large":
                print("Checking the gripper at its fixed closing goal before IK.", flush=True)
                confirm_large_grasp(robot.bus, last_goal)
            else:
                log(lowest_pose)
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
        requested = {field.removesuffix(".pos"): value for field, value in zip(FIELDS, action.tolist())}
        sent = rate_gate.step_normalized(requested)
        last_goal = sent["gripper"]
        time.sleep(max(0, 1 / FPS - (time.monotonic() - started)))
    if lowest_pose is not None:
        log(lowest_pose)
    raise RuntimeError(f"Pick timed out before IK. Height={height * 1000:.0f} mm, "
                       f"rise={handoff.rise(height) * 1000:.0f} mm, grip={grip:.2f}, goal={last_goal}.")


def release_fruit(robot, log, rate_gate, allow_deferred_confirmation=False):
    motor = "gripper"
    camera = robot.cameras["wrist"]
    opening = GRIPPER_MAX_OPEN_RAD - radians(GRIPPER_RELEASE_MARGIN_DEG)
    goal_ticks = round(ZERO_TICK + opening / RAD_PER_TICK)
    tolerance_ticks = radians(GRIPPER_RELEASE_TOLERANCE_DEG) / RAD_PER_TICK
    log({"event": "release_open", "goal_ticks": goal_ticks})
    rate_gate.reach({motor: goal_ticks})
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
                    return True
                previous = image
        else:
            clear = 0
        time.sleep(0.05)
    grip_ticks = robot.bus.read("Present_Position", motor, normalize=False)
    if abs(grip_ticks - goal_ticks) > tolerance_ticks:
        raise RuntimeError("Gripper did not reach the release position "
                           f"({grip_ticks} ticks measured, {goal_ticks} commanded).")
    if allow_deferred_confirmation:
        log({"event": "release_confirmation_deferred", "measured_ticks": grip_ticks})
        return False
    raise RuntimeError("Gripper reached the release position, but wrist frames did not confirm the fruit cleared the jaws.")


def matching_centers(bgr, masks, arm, size):
    return [np.array(center) for _, center, fruit_size, fruit_arm in inspect(bgr, masks)
            if fruit_arm == arm and fruit_size == size]


def confirm_transfer_after_return(camera, masks, recipient, size, before, log):
    deadline = time.monotonic() + 3
    previous_frame = None
    candidate = None
    stable = 0
    while time.monotonic() < deadline:
        frame = camera.read_latest(max_age_ms=WRIST_MAX_AGE_MS)
        if frame is previous_frame:
            time.sleep(0.02)
            continue
        previous_frame = frame
        centers = matching_centers(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), masks, recipient, size)
        new = [center for center in centers if all(np.linalg.norm(center - old) > 12 for old in before)]
        if len(centers) <= len(before) or not new:
            candidate, stable = None, 0
            continue
        nearest = None if candidate is None else min(new, key=lambda center: np.linalg.norm(center - candidate))
        if nearest is None or np.linalg.norm(nearest - candidate) > 8:
            candidate, stable = new[0], 1
        else:
            stable += 1
        if stable >= 3:
            log({"event": "release_confirmed", "source": "top_after_return",
                 "recipient_roi": recipient, "center_px": candidate.tolist()})
            return
    raise RuntimeError(f"Could not confirm a newly placed {size} fruit in the {recipient} ROI after return.")


def connect_arm(robot, log, *, strict=False, connect_wrist=True):
    bus = robot.bus
    bus.connect()
    if not bus.is_calibrated:
        raise RuntimeError("Live joint calibration differs from workspace calibration.")
    modes = bus.sync_read("Operating_Mode", normalize=False)
    if modes["gripper"] != 5 or any(modes[field.removesuffix(".pos")] not in (3, 4) for field in POSITION_FIELDS):
        raise RuntimeError("Follower motors are outside the required position-control modes.")
    start = bus.sync_read("Present_Position")
    for name, camera in robot.cameras.items():
        if (name == "wrist" and not connect_wrist) or camera.is_connected:
            continue
        try:
            camera.connect()
        except (RuntimeError, OSError, cv2.error) as error:
            log({"event": "camera_unavailable", "camera": name, "reason": str(error)})
            if strict:
                raise
    return start


def transport_to_destination(bus, fk, arm, destination, travel_height, inset, log, solver, rate_gate,
                             fallback_ik=None):
    path = WORKSPACE / f"config/destinations/{arm}/{destination}.json"
    taught = json.loads(path.read_text())["release"]
    height_offset = RELEASE_HEIGHT_OFFSET_CM.get((arm, destination), 0.0)
    release = raised_release(fk, taught, height_offset, solver=solver)
    log({"event": "ik_destination", "path": str(path), "xyz_m": release["xyz_m"],
         "taught_xyz_m": taught["xyz_m"], "height_offset_cm": height_offset})
    move(bus, fk, release, log, solver=solver, travel_height_m=travel_height, approach_inset_m=inset,
         require_arrival_position=False, fixed_travel_height=arm == "left", rate_gate=rate_gate,
         fallback_ik=fallback_ik)
    return True


def right_transfer_support(fk, goals):
    ticks = np.array([goals[name] for name in MOTOR_NAMES])
    joints = dict(zip(POSITION_FIELDS, normalized(fk, ticks)))
    x, y, z = fk.pose(joints)[:3, 3]
    # Blend in as the arm lifts away from the release surface and taper as it folds.
    extension = float(np.clip((hypot(x, y) - 0.26) / 0.11, 0.0, 1.0))
    clearance = float(np.clip((z - 0.025) / 0.040, 0.0, 1.0))
    weight = extension**2 * (3 - 2 * extension) * clearance**2 * (3 - 2 * clearance)
    corrected = goals.copy()
    for name, offset in RIGHT_TRANSFER_SUPPORT_TICKS.items():
        low, high = fk.ranges[MOTOR_NAMES.index(name)]
        corrected[name] = max(low, goals[name] + round(weight * offset))
    return corrected


def lift_after_right_transfer(bus, fk, solver, rate_gate, log):
    log({"event": "return_support_enabled", "max_offsets_ticks": RIGHT_TRANSFER_SUPPORT_TICKS})
    joints = dict(zip(POSITION_FIELDS, normalized(fk, read_ticks(bus))))
    xyz = fk.pose(joints)[:3, 3].tolist()
    initial_z = xyz[2]
    for attempt, lift_cm in enumerate(RIGHT_TRANSFER_RETURN_LIFTS_CM, start=1):
        start = {"xyz_m": xyz, "joint_positions_normalized": joints}
        remaining_cm = lift_cm - 100 * (xyz[2] - initial_z)
        log({"event": "return_lift_attempt", "attempt": attempt, "target_rise_mm": lift_cm * 10})
        try:
            raised = raised_release(fk, start, remaining_cm, solver=solver)
        except ValueError as error:
            log({"event": "return_lift_plan_unavailable", "attempt": attempt, "reason": str(error)})
            continue
        try:
            move(bus, fk, raised, log, solver=solver, rate_gate=rate_gate,
                 min_duration_s=2.0, require_arrival_position=False,
                 compensate_goal=partial(right_transfer_support, fk))
        except IKPlanningError as error:
            log({"event": "return_lift_plan_unavailable", "attempt": attempt, "reason": str(error)})
            continue
        joints = dict(zip(POSITION_FIELDS, normalized(fk, read_ticks(bus))))
        xyz = fk.pose(joints)[:3, 3].tolist()
        rise_m = xyz[2] - initial_z
        log({"event": "return_lift_measured", "attempt": attempt, "rise_mm": round(rise_m * 1000, 1),
             "minimum_rise_mm": RIGHT_TRANSFER_MIN_RISE_M * 1000})
        if rise_m >= RIGHT_TRANSFER_MIN_RISE_M:
            return
    raise RuntimeError("No right-arm retreat established the required clearance for lateral return.")


def return_to_start(robot, fk, start, arm, travel_height, inset, log, solver, rate_gate,
                    compensate_goal=None):
    joints = {field: start[field.removesuffix(".pos")] for field in POSITION_FIELDS}
    home = {"xyz_m": fk.pose(joints)[:3, 3].tolist(), "joint_positions_normalized": joints}
    print("Returning to the measured starting pose before disabling torque.", flush=True)
    left = arm == "left"
    # Approach the folded left-arm home diagonally from farther out in +X.
    approach_inset = -LEFT_RETURN_APPROACH_OFFSET_M if left else 0.0
    move(robot.bus, fk, home, log, solver=solver, travel_height_m=travel_height,
         approach_inset_m=approach_inset, departure_inset_m=inset,
         require_arrival_position=False, fixed_travel_height=left, rate_gate=rate_gate,
         compensate_goal=compensate_goal)


def at_rest_pose(start, feedback, previous):
    within_pose = all(
        abs(feedback[name] - start[name]) <= (
            RETURN_GRIPPER_TOLERANCE if name == "gripper" else RETURN_JOINT_TOLERANCE
        )
        for name in start
    )
    stationary = previous is not None and all(abs(feedback[name] - previous[name]) <= 0.25 for name in start)
    return within_pose and stationary


def relax_at_start(bus, start):
    deadline = time.monotonic() + 3
    stable = 0
    previous = None
    while time.monotonic() < deadline:
        feedback = bus.sync_read("Present_Position")
        stable = stable + 1 if at_rest_pose(start, feedback, previous) else 0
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


class ArmSorter:
    def __init__(self, arm, device, ik, *, shared_top=None, strict=False):
        self.arm = arm
        self.device = torch.device(device)
        self.ik = ik
        self.strict = strict
        self.log_path = None
        self.phase = "connect"
        self.cycle = self.completed_cycles = 0
        self.failed_phases = []
        arm_id = f"omx_follower_{arm}"
        port = Path("/dev") / arm_id
        if not port.is_char_device():
            raise FileNotFoundError(f"Follower serial device unavailable: {port}")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Choose --device cpu if required.")
        calibration = WORKSPACE / "calibration/follower"
        self.fk = OmxFollowerFK(calibration / f"{arm_id}.json")
        self.solver = make_solver(ik, self.fk)
        cameras = {}
        for name, config in recording_camera_settings(arm).items():
            if name == "top" and shared_top is not None:
                cameras[name] = shared_top.config
                continue
            config.pop("type")
            config["index_or_path"] = Path(config["index_or_path"])
            cameras[name] = OpenCVCameraConfig(**config)
        self.robot = OmxFollower(OmxFollowerConfig(
            port=str(port), id=arm_id, calibration_dir=calibration,
            disable_torque_on_disconnect=False, cameras=cameras,
        ))
        if shared_top is not None:
            self.robot.cameras["top"] = shared_top
        self.masks = make_arm_masks(WORKSPACE / "roi_config.json")
        self.travel_height = LiftCompletion.for_arm(arm).target_z_m

    def log(self, event):
        line = json.dumps({"arm": self.arm, "phase": self.phase, "cycle": self.cycle, "ik": self.ik, **event})
        print(line, flush=True)
        if self.log_path is not None:
            try:
                with self.log_path.open("a") as output:
                    print(line, file=output)
            except OSError as error:
                print(f"Could not write run log {self.log_path}: {error}", flush=True)

    def run_stage(self, name, action, *args):
        self.phase = name
        try:
            return action(*args)
        except MotorRateError:
            raise
        except Exception as error:
            self.failed_phases.append(name)
            self.log({"event": "stage_failed", "reason": str(error) or type(error).__name__})
            if self.strict:
                raise
            return None

    def connect(self):
        self.start = connect_arm(self.robot, self.log, strict=self.strict, connect_wrist=not self.strict)
        self.rate_gate = MotorRateGate(self.robot.bus, self.log)

    def verify_parked(self):
        bus = self.robot.bus
        first = bus.sync_read("Present_Position")
        time.sleep(0.1)
        if not at_rest_pose(self.start, bus.sync_read("Present_Position"), first):
            raise RuntimeError(f"{self.arm.capitalize()} arm is not stationary at its starting pose.")

    def sort_once(self, *, allow_empty=False, before_motion=None):
        self.cycle += 1
        self.log_path = None
        self.failed_phases.clear()
        arm, robot, gate = self.arm, self.robot, self.rate_gate
        if not allow_empty:
            self.phase = "enable_torque"
            gate.arm_at_current_pose()
        target = self.run_stage("classify", select_target, robot.cameras["top"], self.masks, arm, allow_empty)
        if allow_empty and target is None:
            if self.failed_phases:
                raise RuntimeError("Could not confirm the next target.")
            self.log({"event": "no_fruit", "completed_cycles": self.completed_cycles})
            return False

        departure_inset = 0.0
        pending_transfer = None
        compensate_return = None
        wrist = robot.cameras["wrist"]
        try:
            if target is not None:
                center, size, votes, evidence, detections = target
                destination = DESTINATIONS_BY_ARM[arm]["suspect" if votes >= 3 else size]
                recipient = TRANSFER_RECIPIENT.get((arm, destination))
                classification_path = self.run_stage(
                    "classify", save_classification, arm, center, size, votes, destination, evidence, detections,
                )
                if classification_path is not None:
                    self.log_path = classification_path.with_suffix(".jsonl")
                print(f"ACT: {size} | destination: {destination} | target pixels: {center.round(1)}", flush=True)
                inset = APPROACH_INSET_M.get((arm, destination), 0.0)
                if self.strict:
                    self.run_stage("connect_wrist", wrist.connect)
                if before_motion is not None:
                    self.run_stage("verify_workspace", before_motion)
                if allow_empty:
                    self.phase = "enable_torque"
                    gate.arm_at_current_pose()
                self.run_stage("pick", pick, robot, self.fk, self.masks, center, arm, size, self.device, self.log, gate)
                fallback_ik = "dls" if (arm, destination, self.ik) == (
                    "right", "large-basket", "jacobian-transpose"
                ) else None
                arrived = self.run_stage("ik_transport", transport_to_destination, robot.bus, self.fk,
                                         arm, destination, self.travel_height, inset, self.log, self.solver, gate,
                                         fallback_ik)
                if arrived:
                    departure_inset = inset
                released = self.run_stage("release", release_fruit, robot, self.log, gate, recipient is not None)
                if released is False:
                    before = matching_centers(evidence[0], self.masks, recipient, size)
                    pending_transfer = recipient, size, before
                if arm == "right" and destination == "small-to-left" and released is not None:
                    self.phase = "return_clearance"
                    lift_after_right_transfer(robot.bus, self.fk, self.solver, gate, self.log)
                    compensate_return = partial(right_transfer_support, self.fk)

            self.run_stage("return", return_to_start, robot, self.fk, self.start, arm, self.travel_height,
                           departure_inset, self.log, self.solver, gate, compensate_return)
            self.phase = "restore_gripper"
            gate.reach({"gripper": gate.normalized_target("gripper", self.start["gripper"])})
            self.run_stage("relax", relax_at_start, robot.bus, self.start)
            if pending_transfer is not None:
                self.run_stage("confirm_transfer", confirm_transfer_after_return, robot.cameras["top"],
                               self.masks, *pending_transfer, self.log)
            self.phase = "finish"
            self.log({"event": "complete", "failed_phases": self.failed_phases})
            if self.failed_phases:
                raise RuntimeError(f"Sequence finished with failures in: {', '.join(self.failed_phases)}")
            self.completed_cycles += 1
            return True
        finally:
            if self.strict and wrist.is_connected:
                wrist.disconnect()

    def close(self):
        try:
            if self.robot.bus.is_connected:
                self.robot.bus.disconnect(disable_torque=False)
        finally:
            for camera in self.robot.cameras.values():
                if camera.is_connected:
                    camera.disconnect()

    def log_stop(self, error):
        reason = str(error) or type(error).__name__
        self.log({"event": "stopped", "reason": reason})
        return f"Stopped ({self.arm} / {self.phase}): {reason}"


def main(arm="right"):
    parser = argparse.ArgumentParser(description=f"Pick and sort fruit in the {arm}-arm workspace.")
    parser.add_argument("--repeat", action="store_true",
                        help="Keep sorting with this arm until its ROI is empty or a stage fails.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--ik", choices=IK_METHODS, default=DEFAULT_SORT_IK,
                        help="Solver for the outbound and return paths (default: %(default)s)")
    args = parser.parse_args()
    sorter = None
    try:
        sorter = ArmSorter(arm, args.device, args.ik)
        sorter.connect()
        if args.repeat:
            while sorter.sort_once(allow_empty=True):
                pass
        else:
            sorter.sort_once()
    except (RuntimeError, ValueError, OSError, KeyboardInterrupt) as error:
        message = sorter.log_stop(error) if sorter is not None else str(error) or type(error).__name__
        parser.exit(1, f"{message}\n")
    finally:
        if sorter is not None:
            sorter.close()
