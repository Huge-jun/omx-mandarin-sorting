"""Offline checks for the turn protocol. No device drivers required."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from run_dual_sort import alternate


class TurnTests(unittest.TestCase):
    def setUp(self):
        self.turns = []
        self.right = self.arm("right")
        self.left = self.arm("left")

    def arm(self, name):
        arm = SimpleNamespace(arm=name, completed_cycles=0, log=Mock(),
                              log_stop=Mock(return_value="stop"), verify_parked=Mock())
        arm.results = iter([False])

        def sort_once(*, allow_empty, before_motion):
            self.assertTrue(allow_empty)
            self.turns.append(name)
            result = next(arm.results)
            if result:
                before_motion()
                arm.completed_cycles += 1
            return result
        arm.sort_once = sort_once
        return arm

    def test_alternates_and_rechecks_after_an_empty_turn(self):
        self.right.results = iter([True, False, False])
        self.left.results = iter([True, True, False])
        alternate(self.right, self.left)
        self.assertEqual(self.turns, ["right", "left"] * 3)
        self.assertEqual((self.right.completed_cycles, self.left.completed_cycles), (1, 2))
        self.left.log.assert_called_with({"event": "both_rois_empty", "right_cycles": 1,
                                          "left_cycles": 2})

    def test_empty_pair_exits_without_motion(self):
        alternate(self.right, self.left)
        self.assertEqual(self.turns, ["right", "left"])
        self.assertEqual(self.right.completed_cycles + self.left.completed_cycles, 0)

    def test_unparked_arm_blocks_start(self):
        self.left.verify_parked.side_effect = RuntimeError("moving")
        with self.assertRaisesRegex(RuntimeError, "moving"):
            alternate(self.right, self.left)
        self.assertFalse(self.turns)

    def test_other_arm_moves_before_pick(self):
        self.right.results = iter([True])
        self.left.verify_parked.side_effect = [None, RuntimeError("moving")]
        with self.assertRaisesRegex(RuntimeError, "stop"):
            alternate(self.right, self.left)
        self.assertEqual(self.right.completed_cycles, 0)
        self.assertEqual(self.turns, ["right"])

    def test_handoff_aborted_if_return_fails(self):
        self.right.verify_parked.side_effect = [None, RuntimeError("return")]
        with self.assertRaisesRegex(RuntimeError, "stop"):
            alternate(self.right, self.left)
        self.assertEqual(self.turns, ["right"])

    def test_camera_failure_does_not_count_as_empty(self):
        with patch.object(self.right, "sort_once", side_effect=OSError("camera")):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                alternate(self.right, self.left)
        self.right.log_stop.assert_called_once()
        self.left.log.assert_not_called()
