import unittest
import numpy as np

from src.control.plan_right_transport import POSITION_FIELDS, plan, position_waypoints


class PathTests(unittest.TestCase):
    def test_offsets_and_spacing(self):
        path = np.array(position_waypoints([.1, 0, .1], [.2, .1, .12], True, .17, -.05, .015))
        for point in [[.085, 0, .17], [.25, .1, .17], [.2, .1, .12]]:
            self.assertTrue(np.isclose(path, point).all(axis=1).any())
        self.assertLessEqual(np.linalg.norm(np.diff(path, axis=0), axis=1).max(), .010001)

    def test_fixed_height_requires_a_value(self):
        with self.assertRaises(ValueError):
            position_waypoints([0]*3, [1]*3, fixed_travel_height=True)

    def test_injected_solver_and_endpoint(self):
        class FK:
            def pose(self, state):
                pose = np.eye(4)
                pose[:3, 3] = list(state.values())[:3]
                return pose
        goal = [.02, .01, .04, 0., 0.]
        release = dict(xyz_m=goal[:3], joint_positions_normalized=dict(zip(POSITION_FIELDS, goal)))
        rows = plan(FK(), np.zeros(5), release, solver=lambda xyz, seed: np.r_[xyz, 0., 0.],
                    travel_height_m=.06, fixed_travel_height=True)
        self.assertEqual(rows[-1]["joint_positions_normalized"], release["joint_positions_normalized"])
        self.assertAlmostEqual(max(r["target_xyz_m"][2] for r in rows), .06)
