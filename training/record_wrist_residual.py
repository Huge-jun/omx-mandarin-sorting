"""Record markerless wrist-camera measurements without sending motor commands."""

import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json

import cv2
from lerobot.robots.omx_follower import OmxFollower, OmxFollowerConfig

from src.kinematics.omx_fk import WORKSPACE


def measure(first, second, fruit):
    reference_x = (first[0] + second[0]) / 2
    return {"finger_tips_px": [first, second], "fruit_center_px": fruit,
            "horizontal_error_px": fruit[0] - reference_x}


def annotate(frame):
    window = "Wrist measurement"
    points = []

    def click(event, x, y, flags, data):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 3:
            points.append((x, y))

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, click)
    print("Click both finger tips, then the fruit center. Enter saves, R clears, Esc skips.")
    try:
        while True:
            preview = frame.copy()
            for point in points:
                cv2.drawMarker(preview, point, (0, 255, 255), markerSize=14, thickness=2)
            cv2.imshow(window, preview)
            key = cv2.waitKey(30) & 0xFF
            if key == 27:
                return None
            if key == ord("r"):
                points.clear()
            if key in (10, 13) and len(points) == 3:
                return measure(*points)
    finally:
        cv2.destroyWindow(window)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("left", "right"), default="left")
    parser.add_argument("--camera", type=Path, default=Path("/dev/video0"))
    parser.add_argument("--output", required=True, type=Path, help="New directory for frames and measurements")
    args = parser.parse_args()

    robot_id = f"omx_follower_{args.arm}"
    port = Path("/dev") / robot_id
    for path in (port, args.camera):
        if not path.is_char_device():
            parser.error(f"Device unavailable: {path}")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    robot = OmxFollower(OmxFollowerConfig(
        port=str(port), id=robot_id, calibration_dir=WORKSPACE / "calibration/follower",
    ))
    bus = robot.bus
    camera = cv2.VideoCapture(str(args.camera), cv2.CAP_V4L2)
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Cannot open {args.camera}")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        bus.connect()
        args.output.mkdir(parents=True)
        with (args.output / "samples.jsonl").open("x") as log:
            index = 0
            while input("Hold the pose. Enter captures, Q finishes: ").strip().lower() != "q":
                before = bus.sync_read("Present_Position", normalize=False)
                for _ in range(4):
                    ok, frame = camera.read()
                    if not ok:
                        raise RuntimeError("Wrist camera frame unavailable")
                after = bus.sync_read("Present_Position", normalize=False)
                if before.keys() != after.keys() or any(abs(before[j] - after[j]) > 2 for j in before):
                    print("Joints moved during capture. Hold the pose and retry.")
                    continue
                annotation = annotate(frame)
                if annotation is None:
                    continue
                name = f"frame_{index:03d}.png"
                if not cv2.imwrite(str(args.output / name), frame):
                    raise RuntimeError(f"Cannot save {name}")
                record = {"arm": args.arm, "camera": str(args.camera), "frame": name,
                          "joint_ticks": before, **annotation}
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(f"{name}: {annotation['horizontal_error_px']:+.1f} px")
                index += 1
    finally:
        camera.release()
        if bus.is_connected:
            bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
