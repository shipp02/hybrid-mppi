"""Linear course reference: arc-length sampling and closed-loop waypoint handling."""
import unittest

import jax.numpy as jnp
import numpy as np

from test_control_step import controller as c
import utils

# Straight loop with uneven spacing: 0.2, 0.1, 0.5, 0.2, 1.0, 1.0 m segments.
UNEVEN_X = np.array([0., .2, .3, .8, 1., 2., 3.])
DT, STEPS = 0.1, 5


def uneven_line():
    zeros = np.zeros_like(UNEVEN_X)
    return zeros, np.ones_like(UNEVEN_X), zeros


class LinearReferenceTest(unittest.TestCase):
    def test_reference_advances_by_arc_length_on_uneven_spacing(self):
        cy, cyaw, _ = uneven_line()
        ref = utils.calc_interpolated_ref_trajectory(
            0.15, 0., UNEVEN_X, cy, cyaw, cy + 1., DT, STEPS)
        np.testing.assert_allclose(ref[:, 0], 0.15 + DT * np.arange(STEPS + 1), atol=1e-9)
        np.testing.assert_allclose(ref[:, 1], 0., atol=1e-9)
        np.testing.assert_allclose(ref[:, 3], 1., atol=1e-9)

    def test_gpu_reference_matches_host_on_uneven_spacing(self):
        cy, cyaw, _ = uneven_line()
        host = utils.calc_interpolated_ref_trajectory(
            0.15, 0., UNEVEN_X, cy, cyaw, cy + 1., DT, STEPS, v0=0.9, max_accel=2.0)
        device = utils.calc_interpolated_ref_trajectory_gpu(
            jnp.float32(0.15), jnp.float32(0.), *(jnp.asarray(a, jnp.float32)
                                                  for a in (UNEVEN_X, cy, cyaw, cy + 1.)),
            dt=DT, H=STEPS, v0=jnp.float32(0.9), max_accel=jnp.float32(2.0))
        np.testing.assert_allclose(np.asarray(device), host, atol=1e-5)


class ClosedCourseTest(unittest.TestCase):
    def test_repeated_closing_waypoint_is_dropped(self):
        square = np.array([[0, 0, 0, 1], [1, 0, 0, 1], [1, 1, 0, 1], [0, 1, 0, 1]], float)
        course = c.make_course(np.vstack((square, square[:1])))
        self.assertEqual(len(course.waypoints), len(square))

    def test_coincident_consecutive_waypoints_are_rejected(self):
        square = np.array([[0, 0, 0, 1], [0, 0, 0, 1], [1, 1, 0, 1], [0, 1, 0, 1]], float)
        with self.assertRaisesRegex(ValueError, 'distinct consecutive'):
            c.make_course(square)


if __name__ == '__main__':
    unittest.main()
