"""Prepare the target-conditioned observation shared by recording and inference."""

import numpy as np

from lerobot.vision.roi_mask import arm_for_center, mask_for_arm


def prepare_pick_observation(
    observation: dict,
    center: tuple[float, float],
    active_arm: str,
    masks: dict[str, np.ndarray],
    top_key: str = "top",
) -> dict:
    """Use a center detected in the current original frame before masking it."""
    frame = observation[top_key]
    if arm_for_center(center, masks) != active_arm:
        raise ValueError("The target is outside the active arm's ROI")
    height, width = frame.shape[:2]
    image = mask_for_arm(frame, active_arm, masks)
    x, y = center
    return {
        **observation,
        top_key: image,
        "target.cx_norm": x / width,
        "target.cy_norm": y / height,
    }
