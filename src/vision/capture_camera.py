"""Save one unmodified PNG frame from a project camera."""

import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import os

import cv2

from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
from lerobot.cameras.opencv.configuration_opencv import ColorMode, OpenCVCameraConfig


CAMERAS = {
    "top": (Path("/dev/video4"), 1280, 720, 10),
    "left-wrist": (Path("/dev/video2"), 640, 480, 30),
    "right-wrist": (Path("/dev/video0"), 640, 480, 30),
}


def recording_camera_settings(arm):
    settings = {}
    for key, camera_name, prefix in (("top", "top", "OMX_TOP"), ("wrist", f"{arm}-wrist", "OMX_WRIST")):
        device, width, height, fps = CAMERAS[camera_name]
        camera = {"type": "opencv", "index_or_path": str(device),
                  "width": width, "height": height, "fps": int(os.environ.get(f"{prefix}_FPS", fps))}
        if key == "wrist":
            camera["width"] = int(os.environ.get(f"{prefix}_WIDTH", width))
            camera["height"] = int(os.environ.get(f"{prefix}_HEIGHT", height))
        # Both left-side streams were checked together with MJPG at their recording rates.
        fourcc = os.environ.get(f"{prefix}_FOURCC", "MJPG" if arm == "left" else None)
        if fourcc:
            if len(fourcc) != 4 or not fourcc.isascii() or not fourcc.isalnum():
                raise ValueError(f"{prefix}_FOURCC must be a four-character format such as MJPG or YUYV.")
            camera["fourcc"] = fourcc
        if min(camera["width"], camera["height"], camera["fps"]) <= 0:
            raise ValueError(f"{key} width, height and FPS must be positive.")
        settings[key] = camera
    return settings


def camera_config(camera_name, device_override=None):
    device, width, height, fps = CAMERAS[camera_name]
    device = device_override or device
    if not device.is_char_device():
        raise FileNotFoundError(f"Camera device unavailable: {device}")
    return OpenCVCameraConfig(
        index_or_path=device, width=width, height=height, fps=fps, color_mode=ColorMode.BGR,
    )


def save_png(output, frame):
    success, encoded = cv2.imencode(".png", frame)
    if not success:
        raise RuntimeError("Could not encode the frame as PNG.")
    with output.open("xb") as image:
        image.write(encoded.tobytes())


def capture_png(camera_name, output, device_override=None):
    if output.suffix.lower() != ".png":
        raise ValueError("The output path must end in .png.")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")

    config = camera_config(camera_name, device_override)
    camera = OpenCVCamera(config)
    try:
        camera.connect()
        frame = camera.async_read(timeout_ms=2000)
    finally:
        if camera.is_connected:
            camera.disconnect()

    expected = (config.height, config.width, 3)
    if frame.shape != expected:
        raise RuntimeError(f"Expected a frame with shape {expected}, got {frame.shape}.")
    save_png(output, frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Path to a new PNG file")
    parser.add_argument("--camera", choices=CAMERAS, default="top", help="Camera preset (default: top)")
    parser.add_argument("--device", type=Path, help="Override the preset's camera device path")
    args = parser.parse_args()

    try:
        capture_png(args.camera, args.output, args.device)
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        parser.exit(1, f"Capture failed: {error}\n")
    print(f"Saved {args.camera} frame to {args.output}")


if __name__ == "__main__":
    main()
