"""Run the single-arm sorter and retain its existing public imports."""

from src.control.arm_sorter import ArmSorter, FIELDS, FPS, TARGET_FIELDS, fruit_in_jaws, main

__all__ = ["ArmSorter", "FIELDS", "FPS", "TARGET_FIELDS", "fruit_in_jaws", "main"]

if __name__ == "__main__":
    main()
