"""Replay or trial one small-tangerine pick with left ACT approach and DLS alignment."""

import argparse
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path
import time

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.vision.inspect_top_view import inspect
from lerobot.vision.pick_observation import prepare_pick_observation
from lerobot.vision.pick_target import PickTargetConfig, find_pick_targets
from lerobot.vision.roi_mask import arm_for_center, make_arm_masks

from src.policy.act_policy import deployed_policy_path, load_act_policy
from src.vision.capture_camera import recording_camera_settings, save_png
from src.kinematics.omx_fk import MOTOR_NAMES, POSITION_FIELDS, RAD_PER_TICK, WORKSPACE, OmxFollowerFK
from experiments.preview_left_act import (
    ANCHORS, TOP, WRIST, dataset_frames, pose_sample, predict_action_chunk, valid_joints, xyz_mm,
)
from experiments.right_ik_jog import (
    ARRIVAL_TOLERANCE_MM, FK_TOLERANCE_MM, MAX_JOINT_TRAVEL_DEG, build_move, execute,
    normalized, read_ticks, write_joint_goal,
)
from run_right_sort import FPS, TARGET_FIELDS, fruit_in_jaws

CALIBRATION = WORKSPACE / "calibration/follower"
ARM_ID = "omx_follower_left"
PORT = Path("/dev") / ARM_ID
MANIFEST = WORKSPACE / "runs/left_act_demo_manifest_20261202_162523.json"
# Initial pick settings from the six left-arm demonstrations. Positions are in the left base frame.
GRASP_Z_MM = 12.0
OPEN_GRIP = 58.0
CLOSE_GRIP = 46.6
MIN_OPEN_GRIP = 54.0
GRIP_SETTLE_S = 0.75
MIN_CLEARANCE_MM = 30.0
MAX_DESCENT_MM = 110.0
MAX_ALIGNMENT_MM = 55.0
MAX_PATH_TILT_DEG = 20.0
MAX_GRASP_TILT_DEG = 15.0
ALIGNMENT_TOLERANCE_MM = 3.0
DLS_SEGMENT_MM = 18.0
MAX_ACT_STEP_TICKS = 24
ALIGN_TRIM_STEP_TICKS = 6
ALIGN_TRIM_LIMIT_TICKS = int(np.deg2rad(MAX_JOINT_TRAVEL_DEG) / RAD_PER_TICK)
ALIGN_TRIM_TIMEOUT_S = 4.0
HOLD_GOAL_TOLERANCE_TICKS = 1
PHASE_TIMEOUT_S = 30.0
SMALL_FRUIT_FALLBACK = PickTargetConfig(min_area_px=500)
SHOULDER_LIFT = MOTOR_NAMES.index("shoulder_lift")
# Lowest pre-grasp position and highest starting position in the six left demonstrations.
DEMONSTRATED_SHOULDER_MIN_TICKS = 713
FOLDED_START_SHOULDER_MAX_TICKS = 811


@dataclass
class Move:
    target_mm: np.ndarray
    ticks: np.ndarray


def episode_states(record):
    root = WORKSPACE / record["dataset"]
    rows = pq.read_table(sorted(root.glob("data/*/*.parquet")),
                         columns=["episode_index", "observation.state"])
    return np.asarray([row["observation.state"] for row in rows.to_pylist()
                       if row["episode_index"] == record["episode"]])


def episode_pixel(record, state):
    return np.asarray(record.get("target_px_override", state[-2:] * [1280, 720]))


def target_calibration(fk, manifest):
    pixels = np.array([[*pixel, 1.0] for (_, pixel), _ in ANCHORS])
    xy = np.array([xyz_mm(fk, pose_sample("left", run)[1])[:2] for (run, _), _ in ANCHORS])
    hull_points = [list(row[:2]) for row in pixels]
    for record in manifest["episodes"].values():
        pixel = record.get("target_px_override")
        if pixel is None:
            pixel = episode_pixel(record, episode_states(record)[0])
        hull_points.append(pixel)
    return np.linalg.solve(pixels, xy), cv2.convexHull(np.array(hull_points, dtype=np.float32))


def in_calibration(pixel, hull):
    return cv2.pointPolygonTest(hull, tuple(map(float, pixel)), True) >= -8


def grasp_target(pixel, calibration):
    xy_map, hull = calibration
    if not in_calibration(pixel, hull):
        raise ValueError("Target is outside the region covered by the left calibration and demonstrations.")
    return np.r_[np.r_[pixel, 1.0] @ xy_map, GRASP_Z_MM]


def ticks_from_state(fk, state):
    low, high = np.asarray(fk.ranges).T
    return np.rint(low + (state[:5] + 100) * (high - low) / 200).astype(int)


def tool_pose(fk, ticks):
    return fk.pose(dict(zip(POSITION_FIELDS, normalized(fk, ticks))))


def tilt_deg(pose):
    return float(np.degrees(np.arccos(np.clip(-pose[2, 0], -1, 1))))


def plan_move(fk, start_ticks, target_mm):
    start_mm = tool_pose(fk, start_ticks)[:3, 3] * 1000
    segments = int(np.ceil(np.linalg.norm(target_mm - start_mm) / DLS_SEGMENT_MM))
    commands = [start_ticks[None, :]]
    for waypoint in np.linspace(start_mm, target_mm, segments + 1)[1:]:
        offset = waypoint - tool_pose(fk, commands[-1][-1])[:3, 3] * 1000
        if np.linalg.norm(offset) >= FK_TOLERANCE_MM:
            _, _, ticks, _ = build_move(fk, commands[-1][-1], offset)
            commands.append(ticks[1:])
    ticks = np.concatenate(commands)
    if any(tilt_deg(tool_pose(fk, row)) > MAX_PATH_TILT_DEG for row in np.unique(ticks, axis=0)):
        raise ValueError("The DLS path tilts the tool more than 20 degrees from down.")
    return Move(target_mm, ticks)


def approach_plan(fk, ticks, target_mm, *, include_pick=True):
    pose = tool_pose(fk, ticks)
    start_mm = pose[:3, 3] * 1000
    offset = start_mm - target_mm
    if (np.linalg.norm(offset[:2]) > MAX_ALIGNMENT_MM or not MIN_CLEARANCE_MM <= offset[2] <= MAX_DESCENT_MM
            or tilt_deg(pose) > MAX_PATH_TILT_DEG):
        return None
    hover_mm = np.r_[target_mm[:2], start_mm[2]]
    try:
        align = plan_move(fk, ticks, hover_mm)
        if include_pick:
            down = plan_move(fk, align.ticks[-1], target_mm)
            if tilt_deg(tool_pose(fk, down.ticks[-1])) > MAX_GRASP_TILT_DEG:
                return None
            plan_move(fk, down.ticks[-1], hover_mm)
    except ValueError:
        return None
    return align


def handoff_summary(fk, ticks, target, align):
    start_mm = tool_pose(fk, ticks)[:3, 3] * 1000
    aligned_mm = tool_pose(fk, align.ticks[-1])[:3, 3] * 1000
    return {
        "horizontal_mm": float(np.linalg.norm(start_mm[:2] - target[:2])),
        "clearance_mm": float(start_mm[2] - target[2]),
        "start_xyz_mm": start_mm.tolist(),
        "planned_alignment_error_mm": float(np.linalg.norm(aligned_mm[:2] - target[:2])),
    }


def predict_native_actions(top, wrist, state, pixel, *, masks, model, device):
    if not valid_joints(state):
        raise ValueError("Left joint feedback falls outside the normalized range.")
    observation = prepare_pick_observation({"top": top}, pixel, "left", masks)
    frame = {
        "observation.state": np.array([*state, *(observation[field] for field in TARGET_FIELDS)],
                                      dtype=np.float32),
        TOP: observation["top"],
        WRIST: wrist,
    }
    actions = predict_action_chunk(frame, model, device)
    return actions, [valid_joints(action) for action in actions]


def native_predictor(masks, device, size="small"):
    path = deployed_policy_path("left", size)
    model = load_act_policy(path, device.type)
    predict = partial(predict_native_actions, masks=masks, model=model, device=device)
    return predict, model[0].config.n_action_steps, path


def replay(fk, manifest, calibration, predict, stride, log):
    for name, record in manifest["episodes"].items():
        root = WORKSPACE / record["dataset"]
        closure = record["demonstration_closure_frame"]
        states = episode_states(record)
        pixel = episode_pixel(record, states[0])
        target = grasp_target(pixel, calibration)
        measured = None
        for frame, state in enumerate(states[:closure]):
            ticks = ticks_from_state(fk, state)
            plan = approach_plan(fk, ticks, target)
            if plan is not None:
                measured = {"frame": frame, **handoff_summary(fk, ticks, target, plan)}
                break
        first_prediction = None
        for frame, top, wrist, state, _, _ in dataset_frames(root, record["episode"], stride):
            if frame >= closure:
                break
            actions, valid = predict(top, wrist, state, pixel)
            for step, (action, is_valid) in enumerate(zip(actions, valid)):
                if frame + step >= closure:
                    break
                if not is_valid:
                    continue
                ticks = ticks_from_state(fk, action)
                plan = approach_plan(fk, ticks, target)
                if plan is not None:
                    first_prediction = {
                        "observation_frame": frame, "action_step": step,
                        **handoff_summary(fk, ticks, target, plan),
                    }
                    break
            if first_prediction is not None:
                break
        log("replay_episode", episode=name, target_px=pixel.tolist(), grasp_xyz_mm=target.tolist(),
            recorded_pose_handoff=measured, independently_predicted_handoff=first_prediction)


def target_candidates(rgb, masks, hull):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    detected = list(inspect(bgr, masks))
    small = [center for _, center, size, arm in detected if size == "small" and arm == "left"]
    eligible = [center for center in small if in_calibration(center, hull)]
    if eligible:
        return eligible, {"small_in_left_roi": small, "detector": "standard"}

    # The standard size filter needs 900 orange pixels. The recording detector also
    # recovers smaller or less saturated blobs. Require a compact contour for this fallback.
    fallback = []
    large = [contour for contour, _, size, _ in detected if size == "large"]
    for contour, center in find_pick_targets(rgb, SMALL_FRUIT_FALLBACK):
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if (area <= 5000 and 4 * np.pi * area >= 0.65 * perimeter**2
                and arm_for_center(center, masks) == "left"
                and not any(cv2.pointPolygonTest(region, center, False) >= 0 for region in large)):
            fallback.append(center)
    eligible = [center for center in fallback if in_calibration(center, hull)]
    return eligible, {"small_in_left_roi": small, "fallback_in_left_roi": fallback, "detector": "fallback"}


def detect_target(camera, masks, calibration, evidence_path, log, *, save_frame=False):
    stable = deque(maxlen=5)
    previous_frame = None
    counts = {"none": 0, "unique": 0, "multiple": 0}
    longest_streak = 0
    deadline = time.monotonic() + PHASE_TIMEOUT_S
    while time.monotonic() < deadline:
        frame = camera.read_latest()
        if frame is previous_frame:
            time.sleep(0.02)
            continue
        previous_frame = frame
        if frame.shape[:2] != masks["left"].shape:
            raise ValueError("Top camera resolution differs from the ROI calibration.")
        centers, details = target_candidates(frame, masks, calibration[1])
        counts["none" if not centers else "unique" if len(centers) == 1 else "multiple"] += 1
        if len(centers) != 1:
            stable.clear()
            continue
        center = np.array(centers[0])
        if stable and np.linalg.norm(center - stable[0]) > 8:
            stable.clear()
        stable.append(center)
        longest_streak = max(longest_streak, len(stable))
        if len(stable) == stable.maxlen:
            pixel = np.median(stable, axis=0)
            if save_frame:
                save_png(evidence_path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                log("target_frame", image=str(evidence_path), eligible_centers_px=centers, **details)
            return pixel, grasp_target(pixel, calibration)
    if previous_frame is not None:
        save_png(evidence_path, cv2.cvtColor(previous_frame, cv2.COLOR_RGB2BGR))
        log("target_detection_failed", image=str(evidence_path), frames=counts,
            eligible_centers_px=centers, longest_streak=longest_streak, **details)
    if counts["multiple"] > counts["unique"] + counts["none"]:
        raise RuntimeError("Multiple small-fruit candidates are visible in the calibrated left workspace.")
    if counts["unique"] == 0:
        if previous_frame is not None and not centers and (
            details["small_in_left_roi"] or details.get("fallback_in_left_roi")
        ):
            raise RuntimeError("Small-fruit candidates in the left ROI are outside the calibrated workspace.")
        raise RuntimeError("No unique small fruit was detected in the calibrated left workspace.")
    raise RuntimeError("The small-fruit detection did not stay stable for five camera frames.")


def hold_joints(bus, fk):
    ticks = read_ticks(bus)
    normalized(fk, ticks)
    bus.sync_write("Goal_Position", dict(zip(MOTOR_NAMES, ticks.tolist())), normalize=False)
    return ticks


def act_step(previous, wanted):
    delta = wanted - previous
    scale = min(1.0, MAX_ACT_STEP_TICKS / max(1, np.max(np.abs(delta))))
    return previous + np.rint(delta * scale).astype(int)


def act_approach(bus, cameras, fk, pixel, target, predict, log, *, include_pick=True):
    action_queue = deque()
    previous_goal = read_ticks(bus)
    first_command = True
    # Retain the predicted lifting portion of the chunk and keep the folded start as a lower bound.
    shoulder_floor = max(DEMONSTRATED_SHOULDER_MIN_TICKS,
                         min(previous_goal[SHOULDER_LIFT], FOLDED_START_SHOULDER_MAX_TICKS))
    next_report = time.monotonic()
    deadline = time.monotonic() + PHASE_TIMEOUT_S
    while time.monotonic() < deadline:
        started = time.monotonic()
        raw = bus.sync_read("Present_Position", normalize=False)
        ticks = np.array([raw[name] for name in MOTOR_NAMES])
        normalized(fk, ticks)
        if approach_plan(fk, ticks, target, include_pick=include_pick) is not None:
            previous_goal = hold_joints(bus, fk)
            time.sleep(0.3)
            ticks = read_ticks(bus)
            align = approach_plan(fk, ticks, target, include_pick=include_pick)
            if align is not None:
                log("handoff", **handoff_summary(fk, ticks, target, align))
                return
            action_queue.clear()
            continue

        if not action_queue:
            grip_calibration = bus.calibration["gripper"]
            grip = 100 * (raw["gripper"] - grip_calibration.range_min) / (
                grip_calibration.range_max - grip_calibration.range_min)
            actions, valid = predict(
                cameras["top"].read_latest(), cameras["wrist"].read_latest(),
                np.r_[normalized(fk, ticks), grip], pixel,
            )
            if not all(valid):
                raise RuntimeError("ACT returned an invalid motor command.")
            predictions = np.array([ticks_from_state(fk, action) for action in actions])
            if len(predictions) == 0:
                raise RuntimeError("ACT returned an empty action chunk.")
            allowed = predictions[:, SHOULDER_LIFT] >= shoulder_floor
            if not np.all(allowed):
                log("act_shoulder_goal_filtered", measured_ticks=int(ticks[SHOULDER_LIFT]),
                    lower_bound_ticks=int(shoulder_floor),
                    discarded_goals=int(np.count_nonzero(~allowed)),
                    lowest_predicted_ticks=int(np.min(predictions[:, SHOULDER_LIFT])))
            action_queue.extend(predictions[allowed])
            if not action_queue:
                raise RuntimeError("ACT proposed no shoulder goal within the demonstrated approach range.")

        # Retiming limits how far a command changes per cycle. Measured lag is diagnostic.
        wanted = action_queue[0]
        goal = act_step(previous_goal, wanted)
        if np.array_equal(goal, wanted):
            action_queue.popleft()
        if started >= next_report:
            xyz = tool_pose(fk, ticks)[:3, 3] * 1000
            log("act_progress", measured_xyz_mm=xyz.tolist(), measured_ticks=ticks.tolist(),
                desired_ticks=wanted.tolist(), command_ticks=goal.tolist(),
                max_tracking_ticks=int(np.max(np.abs(ticks - previous_goal))),
                horizontal_mm=float(np.linalg.norm(xyz[:2] - target[:2])),
                clearance_mm=float(xyz[2] - target[2]))
            next_report = started + 1.0
        for fraction in (0.5, 1.0):
            xyz = tool_pose(fk, ticks + fraction * (goal - ticks))[:3, 3] * 1000
            if np.linalg.norm(xyz[:2] - target[:2]) <= MAX_ALIGNMENT_MM and xyz[2] < target[2] + MIN_CLEARANCE_MM:
                raise RuntimeError("ACT commanded a low approach near the fruit before DLS could take over.")
        if time.monotonic() >= deadline:
            break
        echoed = write_joint_goal(bus, goal, verify=True)
        if first_command:
            log("act_goal_verified", goal_ticks=echoed)
            first_command = False
        previous_goal = goal
        time.sleep(max(0, 1 / FPS - (time.monotonic() - started)))
    raise RuntimeError("ACT timed out before reaching a feasible DLS handoff.")


def alignment_reached(offset):
    return (np.linalg.norm(offset[:2]) <= ALIGNMENT_TOLERANCE_MM
            and np.linalg.norm(offset) <= ARRIVAL_TOLERANCE_MM)


def trim_alignment(bus, fk, move, log):
    reference = move.ticks[-1]
    goals = bus.sync_read("Goal_Position", motors=list(MOTOR_NAMES), normalize=False)
    command = np.array([goals[name] for name in MOTOR_NAMES])
    measured = read_ticks(bus)
    limit = np.minimum(ALIGN_TRIM_LIMIT_TICKS, np.abs(command - reference)
                       + 2 * np.abs(reference - measured) + ALIGN_TRIM_STEP_TICKS)
    calibrated_min, calibrated_max = np.asarray(fk.ranges).T
    low = np.maximum(calibrated_min, reference - limit)
    high = np.minimum(calibrated_max, reference + limit)
    clearance_z = GRASP_Z_MM + MIN_CLEARANCE_MM
    deadline = time.monotonic() + ALIGN_TRIM_TIMEOUT_S
    while True:
        xyz_mm = tool_pose(fk, measured)[:3, 3] * 1000
        offset = xyz_mm - move.target_mm
        if alignment_reached(offset):
            return xyz_mm, float(np.linalg.norm(offset))
        if time.monotonic() >= deadline or xyz_mm[2] < clearance_z:
            break
        delta = np.clip(reference - measured, -ALIGN_TRIM_STEP_TICKS, ALIGN_TRIM_STEP_TICKS)
        next_command = np.clip(command + delta, low, high)
        predicted = tool_pose(fk, next_command)
        if np.array_equal(next_command, command) or predicted[2, 3] * 1000 < clearance_z:
            break
        write_joint_goal(bus, next_command, verify=True)
        command = next_command
        time.sleep(1 / FPS)
        measured = read_ticks(bus)
    log("align_trim_unresolved", reference_ticks=reference.tolist(), measured_ticks=measured.tolist(),
        command_ticks=command.tolist(), present_pwm=bus.sync_read("Present_PWM", normalize=False))
    raise RuntimeError("Measured alignment remained outside tolerance after correcting for motor tracking error.")


def run_move(bus, fk, move, stage, log, *, align_at_end=False, carry_hold=False):
    log(f"{stage}_plan", goal_xyz_mm=move.target_mm.tolist(), commands=len(move.ticks) - 1)
    alignment = stage == "align" or align_at_end
    if len(move.ticks) == 1:
        actual_mm = tool_pose(fk, read_ticks(bus))[:3, 3] * 1000
        error = float(np.linalg.norm(actual_mm - move.target_mm))
    else:
        try:
            command_offset = None
            if carry_hold:
                goals = bus.sync_read("Goal_Position", motors=list(MOTOR_NAMES), normalize=False)
                hold = np.array([goals[name] for name in MOTOR_NAMES])
                command_offset = np.clip(hold - move.ticks[0], -ALIGN_TRIM_LIMIT_TICKS, ALIGN_TRIM_LIMIT_TICKS)
                log(f"{stage}_hold_offset", offset_ticks=command_offset.tolist())
            actual, error = execute(bus, fk, move.ticks, move.target_mm / 1000,
                                    tracking_limit_ticks=None, verify_commands=True, extra_settle_s=1.5,
                                    require_arrival=not alignment and stage != "lift",
                                    command_offset=command_offset)
            actual_mm = actual * 1000
            if alignment and not alignment_reached(actual_mm - move.target_mm):
                log(f"{stage}_trim", measured_xyz_mm=actual_mm.tolist(), reference_ticks=move.ticks[-1].tolist(),
                    measured_ticks=read_ticks(bus).tolist())
                actual_mm, error = trim_alignment(bus, fk, move, log)
        except (OSError, RuntimeError, ValueError):
            try:
                measured = tool_pose(fk, read_ticks(bus))[:3, 3] * 1000
                log(f"{stage}_stopped", measured_xyz_mm=measured.tolist(),
                    horizontal_error_mm=float(np.linalg.norm(measured[:2] - move.target_mm[:2])),
                    height_error_mm=float(measured[2] - move.target_mm[2]))
            except (OSError, RuntimeError, ValueError):
                pass
            raise
    log(f"{stage}_arrival", measured_xyz_mm=actual_mm.tolist(), error_mm=error,
        horizontal_error_mm=float(np.linalg.norm(actual_mm[:2] - move.target_mm[:2])))
    return actual_mm
    return actual_mm


def open_gripper(bus):
    bus.write("Goal_Position", "gripper", OPEN_GRIP)
    deadline = time.monotonic() + GRIP_SETTLE_S
    while time.monotonic() < deadline:
        if bus.read("Present_Position", "gripper") >= MIN_OPEN_GRIP:
            return
        time.sleep(0.05)
    raise RuntimeError("The left gripper did not open before DLS motion.")


def confirm_lift(camera):
    deadline = time.monotonic() + 1.5
    previous = None
    count = 0
    while time.monotonic() < deadline:
        frame = camera.read_latest()
        if frame is not previous:
            previous = frame
            count = count + 1 if fruit_in_jaws(frame) else 0
            if count == 3:
                return True
        time.sleep(0.03)
    return False


def finish_pick(bus, cameras, fk, target, pick, log, *, already_aligned=False):
    open_gripper(bus)
    ticks = read_ticks(bus)
    if not already_aligned:
        align = approach_plan(fk, ticks, target, include_pick=pick)
        if align is None:
            raise RuntimeError("The measured pose no longer supports the DLS approach after opening.")
        run_move(bus, fk, align, "align", log, carry_hold=True)
        ticks = read_ticks(bus)
    hover = tool_pose(fk, ticks)[:3, 3] * 1000
    if np.linalg.norm(hover[:2] - target[:2]) > ALIGNMENT_TOLERANCE_MM:
        raise RuntimeError("Measured horizontal error exceeds 3 mm after alignment.")
    if hover[2] - target[2] < MIN_CLEARANCE_MM:
        raise RuntimeError("Measured hover height has less than 30 mm of clearance.")
    if not pick:
        return

    # Confirm XY again above the fruit before executing the final part of the descent.
    descent_xy = hover[:2]
    checkpoint_z = target[2] + MIN_CLEARANCE_MM + 2 * ARRIVAL_TOLERANCE_MM
    if hover[2] - checkpoint_z >= FK_TOLERANCE_MM:
        checkpoint = plan_move(fk, ticks, np.r_[descent_xy, checkpoint_z])
        run_move(bus, fk, checkpoint, "descend_checkpoint", log, align_at_end=True, carry_hold=True)
        ticks = read_ticks(bus)
        checkpoint_mm = tool_pose(fk, ticks)[:3, 3] * 1000
        if (checkpoint_mm[2] - target[2] < MIN_CLEARANCE_MM
                or np.linalg.norm(checkpoint_mm[:2] - target[:2]) > ALIGNMENT_TOLERANCE_MM):
            raise RuntimeError("The descent checkpoint is outside the alignment tolerance.")
    down_goal = np.r_[descent_xy, target[2]]
    down = plan_move(fk, ticks, down_goal)
    if tilt_deg(tool_pose(fk, down.ticks[-1])) > MAX_GRASP_TILT_DEG:
        raise RuntimeError("The planned grasp pose tilts the tool more than 15 degrees from down.")
    plan_move(fk, down.ticks[-1], hover)
    run_move(bus, fk, down, "descend", log, carry_hold=True)
    ticks = read_ticks(bus)
    pose = tool_pose(fk, ticks)
    measured = pose[:3, 3] * 1000
    if (np.linalg.norm(measured[:2] - target[:2]) > ALIGNMENT_TOLERANCE_MM
            or abs(measured[2] - target[2]) > ALIGNMENT_TOLERANCE_MM
            or tilt_deg(pose) > MAX_GRASP_TILT_DEG):
        raise RuntimeError("Measured grasp pose is outside the closing tolerance.")
    bus.write("Goal_Position", "gripper", CLOSE_GRIP)
    time.sleep(GRIP_SETTLE_S)
    log("close", goal=CLOSE_GRIP, measured=float(bus.read("Present_Position", "gripper")))
    ticks = read_ticks(bus)
    grasped = tool_pose(fk, ticks)[:3, 3] * 1000
    lift = plan_move(fk, ticks, np.r_[grasped[:2], hover[2]])
    lifted = run_move(bus, fk, lift, "lift", log, carry_hold=True)
    if lifted[2] - target[2] < MIN_CLEARANCE_MM:
        raise RuntimeError("The lifted gripper did not reach the required clearance above the fruit.")
    if not confirm_lift(cameras["wrist"]):
        raise RuntimeError("Lift completed, but the wrist camera did not confirm a held fruit.")


def enable_left_torque(bus, log):
    torque = bus.sync_read("Torque_Enable", normalize=False)
    disabled = [name for name in (*MOTOR_NAMES, "gripper") if not torque[name]]
    if not disabled:
        return

    positions = bus.sync_read("Present_Position", motors=disabled, normalize=False)
    for name in disabled:
        calibration = bus.calibration[name]
        if not calibration.range_min <= positions[name] <= calibration.range_max:
            raise RuntimeError(f"{name} is outside the calibrated range. Torque was not enabled.")
    bus.sync_write("Goal_Position", positions, normalize=False)
    goals = bus.sync_read("Goal_Position", motors=disabled, normalize=False)
    retry = [name for name in disabled if abs(goals[name] - positions[name]) > HOLD_GOAL_TOLERANCE_TICKS]
    if retry:
        log("hold_goal_retry", expected_ticks={name: positions[name] for name in retry},
            readback_ticks={name: goals[name] for name in retry})
        for name in retry:
            bus.write("Goal_Position", name, positions[name], normalize=False, num_retry=2)
        goals = bus.sync_read("Goal_Position", motors=disabled, normalize=False)
        mismatches = [f"{name} requested {positions[name]}, read {goals[name]}"
                      for name in disabled if abs(goals[name] - positions[name]) > HOLD_GOAL_TOLERANCE_TICKS]
        if mismatches:
            raise RuntimeError("Could not verify holding goal. " + ", ".join(mismatches))
    bus.enable_torque(disabled)
    enabled = bus.sync_read("Torque_Enable", motors=disabled, normalize=False)
    if any(not enabled[name] for name in disabled):
        raise RuntimeError("Could not enable torque on all left follower motors.")
    log("torque_enabled", hold_goal_ticks=goals)


def left_camera_configs():
    configs = {}
    for name, config in recording_camera_settings("left").items():
        config.pop("type")
        config["index_or_path"] = Path(config["index_or_path"])
        configs[name] = OpenCVCameraConfig(**config)
    return configs


def load_completed_alignment(path):
    with path.open() as stream:
        events = [json.loads(line) for line in stream if line.strip()]
    if not events or events[-1].get("event") != "complete" or events[-1].get("mode") != "align":
        raise ValueError("The supplied log must end with a completed --align run.")
    target = next((event.get("grasp_xyz_mm") for event in reversed(events)
                   if event.get("event") == "target"), None)
    hover = next((event.get("measured_xyz_mm") for event in reversed(events)
                  if event.get("event") == "align_arrival"), None)
    target, hover = np.asarray(target, dtype=float), np.asarray(hover, dtype=float)
    if any(point.shape != (3,) or not np.isfinite(point).all() for point in (target, hover)):
        raise ValueError("The alignment log lacks a valid target or measured hover position.")
    return target, hover


def verify_saved_hover(fk, ticks, target, saved_hover):
    hover = tool_pose(fk, ticks)[:3, 3] * 1000
    if np.linalg.norm(hover[:2] - saved_hover[:2]) > ALIGNMENT_TOLERANCE_MM:
        raise RuntimeError("The arm moved away from the saved hover. Run --align again.")
    if (np.linalg.norm(hover[:2] - target[:2]) > ALIGNMENT_TOLERANCE_MM
            or not MIN_CLEARANCE_MM <= hover[2] - target[2] <= MAX_DESCENT_MM):
        raise RuntimeError("The measured hover no longer supports the saved pick.")
    return hover


def recovery_plan(bus, fk, target, saved_hover):
    ticks = read_ticks(bus)
    now = tool_pose(fk, ticks)[:3, 3] * 1000
    if bus.read("Present_Position", "gripper") < MIN_OPEN_GRIP:
        raise RuntimeError("The gripper must be open to recover from the previous descent.")
    if np.linalg.norm(now[:2] - target[:2]) > MAX_ALIGNMENT_MM or now[2] > saved_hover[2]:
        raise RuntimeError("The arm is outside the recovery path from the saved alignment.")
    return plan_move(fk, ticks, np.r_[now[:2], saved_hover[2]])


def live(fk, calibration, masks, predict, pick, evidence_path, log, *, from_align=None, recover_hover=False):
    from lerobot.robots.omx_follower import OmxFollower, OmxFollowerConfig

    configs = left_camera_configs()
    if from_align is not None:
        configs.pop("top")
    robot = OmxFollower(OmxFollowerConfig(port=str(PORT), id=ARM_ID, calibration_dir=CALIBRATION, cameras=configs))
    bus = robot.bus
    with ExitStack() as connections:
        bus.connect()
        connections.callback(bus.disconnect, disable_torque=False)
        if not bus.is_calibrated:
            raise RuntimeError("Live left-arm calibration differs from workspace calibration.")
        modes = bus.sync_read("Operating_Mode", normalize=False)
        if modes["gripper"] != 5 or any(modes[name] not in (3, 4) for name in MOTOR_NAMES):
            raise RuntimeError("The left follower must already be in OMX position-control modes.")
        for camera in robot.cameras.values():
            camera.connect()
            connections.callback(camera.disconnect)
        if from_align is None:
            pixel, target = detect_target(robot.cameras["top"], masks, calibration, evidence_path, log)
            log("target", center_px=pixel.tolist(), grasp_xyz_mm=target.tolist())
        else:
            target, saved_hover = load_completed_alignment(from_align)
            if recover_hover:
                recovery = recovery_plan(bus, fk, target, saved_hover)
                log("recover_alignment", source=str(from_align), grasp_xyz_mm=target.tolist())
            else:
                hover = verify_saved_hover(fk, read_ticks(bus), target, saved_hover)
                log("resume_alignment", source=str(from_align), measured_xyz_mm=hover.tolist(),
                    grasp_xyz_mm=target.tolist())
        enable_left_torque(bus, log)
        try:
            if from_align is None:
                act_approach(bus, robot.cameras, fk, pixel, target, predict, log, include_pick=pick)
            if recover_hover:
                run_move(bus, fk, recovery, "recover_hover", log, align_at_end=True, carry_hold=True)
            finish_pick(bus, robot.cameras, fk, target, pick, log,
                        already_aligned=from_align is not None and not recover_hover)
        except (OSError, RuntimeError, ValueError, KeyboardInterrupt, cv2.error):
            try:
                hold_joints(bus, fk)
            except (OSError, RuntimeError, ValueError) as error:
                log("hold_failed", reason=str(error))
            raise
        log("complete", mode="pick" if pick else "align")


def main(make_predictor=native_predictor, *, description=__doc__, log_prefix="left_pick"):
    parser = argparse.ArgumentParser(description=description)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check-target", action="store_true", help="Check the top camera and save the frame without moving the arm")
    modes.add_argument("--align", action="store_true", help="Move the live arm to hover over a small tangerine")
    modes.add_argument("--pick", action="store_true", help="Also descend, close and lift with the live arm")
    parser.add_argument("--from-align", type=Path, help="Use a completed --align log with the same stationary fruit")
    parser.add_argument("--recover-hover", action="store_true",
                        help="With --from-align, lift the open gripper back to hover after an interrupted descent")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, help="Create a JSONL log; default is a timestamped file in runs/")
    args = parser.parse_args()
    if args.from_align and not args.pick:
        parser.error("--from-align requires --pick")
    if args.recover_hover and not args.from_align:
        parser.error("--recover-hover requires --from-align")
    if args.align or args.pick or args.check_target:
        cameras = left_camera_configs()
        if args.check_target:
            devices = [cameras["top"].index_or_path]
        elif args.from_align:
            devices = [PORT, cameras["wrist"].index_or_path]
        else:
            devices = [PORT, *(camera.index_or_path for camera in cameras.values())]
        missing = [str(path) for path in devices if not path.is_char_device()]
        if missing:
            parser.exit(1, f"Unavailable devices: {', '.join(missing)}\n")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(4)
    name = f"{log_prefix}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.jsonl"
    output = args.output or WORKSPACE / "runs" / name
    evidence_path = output.with_suffix(".target.png")
    try:
        with output.open("x") as stream:
            def log(event, **fields):
                record = json.dumps({"event": event, **fields}, allow_nan=False)
                print(record, flush=True)
                stream.write(record + "\n")
                stream.flush()

            try:
                fk = OmxFollowerFK(CALIBRATION / f"{ARM_ID}.json")
                if args.from_align:
                    live(fk, None, None, None, True, evidence_path, log,
                         from_align=args.from_align, recover_hover=args.recover_hover)
                    print(f"Saved {output}")
                    return
                manifest = json.loads(MANIFEST.read_text())
                calibration = target_calibration(fk, manifest)
                masks = make_arm_masks(WORKSPACE / "roi_config.json")
                if args.check_target:
                    camera = OpenCVCamera(cameras["top"])
                    camera.connect()
                    try:
                        pixel, target = detect_target(camera, masks, calibration, evidence_path, log, save_frame=True)
                        log("target", center_px=pixel.tolist(), grasp_xyz_mm=target.tolist())
                    finally:
                        camera.disconnect()
                else:
                    predict, stride, policy_path = make_predictor(masks, device)
                    log("act_policy_loaded", arm="left", size="small", path=str(policy_path))
                    if args.align or args.pick:
                        live(fk, calibration, masks, predict, args.pick, evidence_path, log)
                    else:
                        replay(fk, manifest, calibration, predict, stride, log)
            except (OSError, RuntimeError, ValueError, KeyboardInterrupt, cv2.error) as error:
                log("failed", reason=str(error) or type(error).__name__)
                raise
    except (OSError, RuntimeError, ValueError, KeyboardInterrupt, cv2.error) as error:
        parser.exit(1, f"{str(error) or type(error).__name__}\n")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
