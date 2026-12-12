"""Acados tracker target selection from the MPPI nominal and sampled reference."""
import unittest

import numpy as np

from test_control_step import controller as c
from acados_tracker import prepare_reference


class TrackerReferenceTest(unittest.TestCase):
    def setUp(self):
        self.cfg = c.MPPIConfig(H=4)
        self.x0 = np.array([0., 0., np.pi - 0.05, 1.])
        self.states = np.tile(self.x0, (5, 1))
        self.controls = np.zeros((4, 2))
        self.previous = np.zeros(2)

    def test_nominal_is_target_without_reference(self):
        _, nominal, _, targets = prepare_reference(
            self.x0, self.states, self.controls, self.previous, self.cfg)
        np.testing.assert_allclose(targets, self.states)
        np.testing.assert_allclose(nominal[1:, :4], self.states[1:])

    def test_spline_reference_is_target_with_aligned_yaw(self):
        reference = self.states.copy()
        reference[:, 0] = np.arange(5) * 0.1
        reference[:, 2] = [np.pi - 0.04, -np.pi + 0.02, -np.pi + 0.06, -np.pi + 0.1,
                           -np.pi + 0.14]  # crosses +-pi
        _, nominal, _, targets = prepare_reference(
            self.x0, self.states, self.controls, self.previous, self.cfg, reference)
        np.testing.assert_allclose(targets[:, 0], reference[:, 0])
        self.assertTrue(np.all(np.abs(np.diff(targets[:, 2])) < 0.1))
        self.assertLess(abs(targets[0, 2] - self.x0[2]), 0.1)
        np.testing.assert_allclose(nominal[1:, :4], self.states[1:])

    def test_reference_shape_is_checked(self):
        with self.assertRaisesRegex(ValueError, 'dimensions'):
            prepare_reference(self.x0, self.states, self.controls, self.previous,
                              self.cfg, np.zeros((3, 4)))



if __name__ == '__main__':
    unittest.main()
