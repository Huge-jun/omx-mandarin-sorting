"""Apply the same full-frame ROI mask during data collection and inference."""

import json
from pathlib import Path

import cv2
import numpy as np


def make_arm_masks(config_path: Path) -> dict[str, np.ndarray]:
    config = json.loads(config_path.read_text())
    width = config["image_size"]["width"]
    height = config["image_size"]["height"]
    masks = {}
    for arm, points in config["arm_polygons"].items():
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [np.asarray(points, dtype=np.int32)], 255)
        masks[arm] = mask
    if np.any(masks["left"] & masks["right"]):
        raise ValueError("Arm ROIs overlap")
    return masks


def mask_for_arm(frame: np.ndarray, arm: str, masks: dict[str, np.ndarray]) -> np.ndarray:
    mask = masks[arm]
    if frame.shape[:2] != mask.shape:
        raise ValueError("Frame dimensions do not match the ROI configuration")
    return cv2.bitwise_and(frame, frame, mask=mask)


def arm_for_center(
    center: tuple[float, float], masks: dict[str, np.ndarray]
) -> str | None:
    """Look up the current center in the full-frame ROI masks."""
    x, y = center
    height, width = masks["left"].shape
    if not (0 <= x < width and 0 <= y < height):
        return None
    pixel_x, pixel_y = int(x), int(y)
    for arm, mask in masks.items():
        if mask[pixel_y, pixel_x]:
            return arm
    return None
