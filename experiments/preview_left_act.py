"""Preview right ACT predictions on recorded left-arm data without connecting to a robot."""

import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from datetime import datetime, timezone
import json

import cv2
import numpy as np
import torch

from lerobot.utils.control_utils import prepare_observation_for_inference
from lerobot.vision.pick_observation import prepare_pick_observation
from lerobot.vision.roi_mask import arm_for_center, make_arm_masks, mask_for_arm

from src.policy.act_policy import load_act_policy
from src.kinematics.omx_fk import OmxFollowerFK, WORKSPACE
from run_right_sort import FIELDS, TARGET_FIELDS


CALIBRATION_RUNS = WORKSPACE / "runs/arm_calibration"
# Each row gives left and right near-paper recordings and their marker coordinates.
# The third row is held out when fitting both adapters.
ANCHORS = (
    (("20261202T053442783088Z", (1130, 368)), ("20261202T054841796578Z", (337, 367))),
    (("20261202T055724282458Z", (873, 277)), ("20261202T055616715895Z", (569, 277))),
    (("20261202T060521510069Z", (1050, 214)), ("20261202T060559919007Z", (421, 222))),
)
# Sign hypotheses for a mirror in the arm's lateral coordinate.
JOINT_SIGNS = np.array([-1, 1, 1, 1, -1, 1])
TOP = "observation.images.top"
WRIST = "observation.images.wrist"


def transfer_policy_path(size):
    return WORKSPACE / f"outputs/act_{size}_roi/checkpoints/last/pretrained_model"


def pose_sample(arm, run):
    folder = CALIBRATION_RUNS / arm / run
    pose = json.loads((folder / "pose.json").read_text())
    positions = pose["follower_joint_positions_normalized"]
    return folder, np.array([positions[field] for field in FIELDS])


def map_pixel(matrix, point):
    return matrix @ np.array([*point, 1.0])


def fit_adapters():
    left, right = zip(*ANCHORS)
    left_px = np.array([point for _, point in left], dtype=float)
    right_px = np.array([point for _, point in right], dtype=float)
    # Fit a lateral reflection followed by a uniform scale, rotation and translation.
    source = -left_px[:, 0] + 1j * left_px[:, 1]
    target = right_px[:, 0] + 1j * right_px[:, 1]
    scale_rotation = (target[1] - target[0]) / (source[1] - source[0])
    translation = target[0] - scale_rotation * source[0]
    a, b = scale_rotation.real, scale_rotation.imag
    matrix = np.array([[-a, -b, translation.real], [-b, a, translation.imag]])

    left_q = np.stack([pose_sample("left", run)[1] for run, _ in left])
    right_q = np.stack([pose_sample("right", run)[1] for run, _ in right])
    offsets = (right_q[:2] - left_q[:2] * JOINT_SIGNS).mean(0)
    right_fk = OmxFollowerFK(WORKSPACE / "calibration/follower/omx_follower_right.json")
    predicted = left_q[2] * JOINT_SIGNS + offsets
    heldout = {
        "top_pixel_error": float(np.linalg.norm(map_pixel(matrix, left_px[2]) - right_px[2])),
        "right_joint_error_normalized": dict(zip(FIELDS, (predicted - right_q[2]).tolist())),
        "right_fk_position_error_mm": float(np.linalg.norm(
            xyz_mm(right_fk, predicted) - xyz_mm(right_fk, right_q[2])
        )),
    }
    return matrix, offsets, heldout


def image_rgb(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not load camera frame {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def valid_joints(joints):
    return (joints.shape == (6,) and np.isfinite(joints).all()
            and np.max(abs(joints[:5])) <= 100 and 0 <= joints[5] <= 100)


def xyz_mm(fk, joints):
    return fk.pose(dict(zip(FIELDS, joints)))[:3, 3] * 1000


def prepare_left_observation(top, wrist, left_state, left_pixel, matrix, offsets, masks):
    if arm_for_center(left_pixel, masks) != "left":
        raise ValueError(f"Target {left_pixel} is outside the left arm ROI.")
    virtual_pixel = map_pixel(matrix, left_pixel)
    height, width = masks["right"].shape
    source = mask_for_arm(top, "left", masks)
    virtual_top = cv2.warpAffine(source, matrix, (width, height))
    virtual_state = left_state * JOINT_SIGNS + offsets
    if not valid_joints(left_state) or not valid_joints(virtual_state):
        raise ValueError("Left or mapped right joint feedback falls outside the normalized range.")
    obs = prepare_pick_observation({"top": virtual_top}, virtual_pixel, "right", masks)
    frame = {
        "observation.state": np.array([*virtual_state, *(obs[field] for field in TARGET_FIELDS)],
                                      dtype=np.float32),
        TOP: obs["top"],
        WRIST: wrist,
    }
    return frame, virtual_pixel


def predict_left_actions(top, wrist, left_state, left_pixel, matrix, offsets, masks, model, device):
    frame, virtual_pixel = prepare_left_observation(top, wrist, left_state, left_pixel, matrix, offsets, masks)
    actions = predict_action_chunk(frame, model, device)
    return actions, (actions - offsets) * JOINT_SIGNS, virtual_pixel


def predict_action_chunk(frame, model, device):
    policy, pre, post = model
    with torch.inference_mode():
        batch = pre(prepare_observation_for_inference(frame, device))
        queue = policy.predict_action_chunk(batch)[0, :policy.config.n_action_steps]
        return post(queue).cpu().numpy()


def preview_frame(top, wrist, left_state, left_pixel, matrix, offsets, masks, model, device, fk):
    actions, left_actions, virtual_pixel = predict_left_actions(
        top, wrist, left_state, left_pixel, matrix, offsets, masks, model, device
    )
    trajectory = []
    for right_action, left_action in zip(actions, left_actions):
        valid = valid_joints(right_action) and valid_joints(left_action)
        trajectory.append({
            "left_joint_target": left_action.tolist() if np.isfinite(left_action).all() else None,
            "left_fk_xyz_mm": xyz_mm(fk, left_action).tolist() if valid else None,
            "within_normalized_range": bool(valid),
        })
    return {
        "left_target_px": list(left_pixel),
        "virtual_right_target_px": virtual_pixel.tolist(),
        "measured_left_fk_xyz_mm": xyz_mm(fk, left_state).tolist(),
        "trajectory": trajectory,
    }


def recorded_calibration_frames():
    # Paper markers substitute for fruit targets in this static smoke test.
    for (run, pixel), _ in ANCHORS:
        folder, positions = pose_sample("left", run)
        yield run, image_rgb(folder / "top.png"), image_rgb(folder / "wrist.png"), positions, pixel, None


def dataset_frames(root, episode, stride):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    info = json.loads((root / "meta/info.json").read_text())
    if info["features"]["observation.state"]["names"] != list((*FIELDS, *TARGET_FIELDS)):
        raise ValueError("Dataset state fields do not match the ACT inputs.")
    if not 0 <= episode < info["total_episodes"]:
        raise ValueError(f"Episode {episode} does not exist in {root}.")
    dataset = LeRobotDataset(f"local/{root.name}", root=root, episodes=[episode], video_backend="pyav")
    recorded_actions = dataset.hf_dataset.select_columns(["action"])
    for i in range(0, len(dataset), stride):
        row = dataset[i]
        state = row["observation.state"].numpy()
        frame_rgb = [np.rint(row[cam].permute(1, 2, 0).numpy() * 255).astype(np.uint8) for cam in (TOP, WRIST)]
        height, width = frame_rgb[0].shape[:2]
        target = (float(state[-2]) * width, float(state[-1]) * height)
        action_window = recorded_actions[i:min(i + stride, len(dataset))]["action"]
        yield i, *frame_rgb, state[:6], target, np.stack([np.asarray(action) for action in action_window])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="Local left-arm LeRobot dataset; omit for paper-marker checks")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--size", choices=("small", "large"), default="small")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(4)
    output = args.output or WORKSPACE / "runs" / f"left_act_preview_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.json"
    if output.exists():
        parser.error(f"Output already exists: {output}")

    matrix, offsets, heldout = fit_adapters()
    masks = make_arm_masks(WORKSPACE / "roi_config.json")
    fk = OmxFollowerFK(WORKSPACE / "calibration/follower/omx_follower_left.json")
    model = load_act_policy(transfer_policy_path(args.size), device.type)
    frames = (dataset_frames(args.dataset, args.episode, model[0].config.n_action_steps)
              if args.dataset else recorded_calibration_frames())
    results = []
    for frame_id, top, wrist, state, target, demo_actions in frames:
        result = preview_frame(top, wrist, state, target, matrix, offsets, masks, model, device, fk)
        result["frame"] = frame_id
        if demo_actions is not None:
            for step, recorded in zip(result["trajectory"], demo_actions):
                if valid_joints(recorded):
                    reference = xyz_mm(fk, recorded)
                    predicted = step["left_fk_xyz_mm"]
                    step["demo_goal_xyz_mm"] = reference.tolist()
                    step["goal_error_mm"] = (float(np.linalg.norm(predicted - reference))
                                             if predicted is not None else None)
        results.append(result)
    document = {
        "source": str(args.dataset) if args.dataset else "calibration_paper_markers_without_fruit",
        "episode": args.episode if args.dataset else None,
        "size": args.size,
        "top_transform_left_to_right": matrix.tolist(),
        "right_joint_signs": dict(zip(FIELDS, JOINT_SIGNS.tolist())),
        "right_joint_offsets_normalized": dict(zip(FIELDS, offsets.tolist())),
        "heldout": heldout,
        "results": results,
    }
    with output.open("x") as file:
        json.dump(document, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"Saved {len(results)} read-only previews to {output}")


if __name__ == "__main__":
    main()
