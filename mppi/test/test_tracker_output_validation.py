"""Output contract, without native acados or ROS."""
import unittest
from unittest.mock import Mock

import numpy as np

from acados_tracker import AcadosTracker, GRIP_UNLIMITED
from controller_config import MPPIConfig


class TrackerOutputValidationTest(unittest.TestCase):
    def tracker(self, steering):
        tracker = object.__new__(AcadosTracker)
        tracker.cfg = MPPIConfig(H=len(steering))
        tracker.max_steer_rate = 2.
        tracker.solver = Mock()
        controls = np.column_stack((np.zeros(len(steering)), steering))
        tracker.solver.get_flat.return_value = controls.ravel()
        return tracker

    def test_first_step_may_jump_from_the_previous_command(self):
        for steering in (.30, -.30):
            with self.subTest(steering=steering):
                result = self.tracker([steering] * 3)._read_controls()
                np.testing.assert_allclose(result[:, 1], steering)

    def test_later_steps_keep_the_slew_limit(self):
        with self.assertRaisesRegex(RuntimeError, 'steering slew limit violated: stage=1'):
            self.tracker([.2, -.2, -.2])._read_controls()

    def test_grip_limit_is_loaded_as_a_runtime_bound_on_every_controlled_step(self):
        for limit, expected in ((3.1, 3.1), (np.inf, GRIP_UNLIMITED)):
            tracker = self.tracker([0.] * 3)
            tracker.cfg = MPPIConfig(H=3, MAX_LAT_ACCEL=limit)
            tracker._load_static_limits()
            upper = {call.args[0]: call.args[2] for call in tracker.solver.constraints_set.call_args_list
                     if call.args[1] == 'uh'}
            np.testing.assert_allclose(upper[0], [expected])
            for stage in (1, 2):
                self.assertEqual(upper[stage][-1], expected)
            self.assertEqual(len(upper[3]), 1)  # terminal: corridor ball only

    def test_non_finite_and_out_of_bounds_controls_are_rejected(self):
        for action in ([np.nan, 0.], [0., np.inf], [4., 0.], [-4., 0.], [0., .36], [0., -.36]):
            with self.subTest(action=action):
                tracker = self.tracker([0.] * 3)
                tracker.solver.get_flat.return_value = np.tile(action, (3, 1)).ravel()
                with self.assertRaisesRegex(RuntimeError, 'invalid or out-of-bounds controls'):
                    tracker._read_controls()


if __name__ == '__main__':
    unittest.main()
