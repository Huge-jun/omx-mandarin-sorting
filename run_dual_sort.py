"""Sort one fruit per turn, alternating right and left arms."""

import argparse
from contextlib import ExitStack
from itertools import cycle


def alternate(right, left):
    def verify_workspace():
        right.verify_parked()
        left.verify_parked()

    verify_workspace()
    empty_turns = 0
    for arm, other in cycle(((right, left), (left, right))):
        arm.phase = "turn"
        arm.log_path = None
        arm.log({"event": "turn_start"})
        try:
            picked = arm.sort_once(allow_empty=True, before_motion=verify_workspace)
            arm.phase = "verify_handoff"
            arm.verify_parked()
        except (RuntimeError, ValueError, OSError, KeyboardInterrupt) as error:
            raise RuntimeError(arm.log_stop(error)) from error

        empty_turns = 0 if picked else empty_turns + 1
        if empty_turns == 2:
            arm.log({"event": "both_rois_empty", "right_cycles": right.completed_cycles,
                     "left_cycles": left.completed_cycles})
            return
        arm.log({"event": "turn_handoff", "next_arm": other.arm, "picked": picked})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    from src.control.arm_sorter import ArmSorter, DESTINATIONS_BY_ARM, WORKSPACE
    paths = [WORKSPACE / "config" / "destinations" / side / f"{name}.json"
             for side, routes in DESTINATIONS_BY_ARM.items() for name in routes.values()]
    missing = [str(p.relative_to(WORKSPACE)) for p in paths if not p.is_file()]
    if missing:
        parser.error("Missing taught destinations: " + ", ".join(missing))
    try:
        with ExitStack() as connections:
            # Use the same MJPG top camera for both turns. Only the active wrist is opened.
            left = ArmSorter("left", args.device, "dls", strict=True)
            connections.callback(left.close)
            right = ArmSorter("right", args.device, "jacobian-transpose",
                              shared_top=left.robot.cameras["top"], strict=True)
            connections.callback(right.close)
            right.connect()
            left.connect()
            alternate(right, left)
    except (RuntimeError, ValueError, OSError, KeyboardInterrupt) as error:
        parser.exit(1, f"{str(error) or type(error).__name__}\n")


if __name__ == "__main__":
    main()
