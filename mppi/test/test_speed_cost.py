"""Speed cost: the grip keeps a steering rollout slow, and steering never pays."""
import sys
import unittest
from pathlib import Path

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_control_step import controller as c  # noqa: E402


class SpeedCostTest(unittest.TestCase):
    def test_best_speed_for_a_steering_is_its_grip_speed(self):
        speeds = jnp.linspace(0.0, 6.0, 601)
        for wanted, grip_speed, best in ((6.0, 2.5, 2.5), (3.0, 4.0, 3.0), (4.0, 4.0, 4.0)):
            cost = c.speed_error_squared(speeds, wanted, grip_speed)
            self.assertAlmostEqual(float(speeds[jnp.argmin(cost)]), best, places=2)

    def test_steering_more_never_lowers_the_cost(self):
        # Slower than wanted on a straight: with the error taken to min(wanted, grip speed),
        # a rollout that steered more (lower grip speed) came out cheaper.
        grip_speeds = jnp.array([6.0, 5.0, 4.0, 3.1, 2.6, 2.0])   # more and more steering
        for speed in (1.0, 3.0, 4.5, 6.0):
            cost = np.asarray(c.speed_error_squared(speed, 6.0, grip_speeds))
            self.assertTrue(np.all(np.diff(cost) >= -1e-6), (speed, cost))

    def test_without_a_grip_limit_it_is_the_plain_squared_error(self):
        speeds = jnp.linspace(0.0, 6.0, 13)
        cost = c.speed_error_squared(speeds, 4.0, jnp.inf)
        np.testing.assert_allclose(np.asarray(cost), np.asarray((speeds - 4.0) ** 2), atol=1e-5)


if __name__ == '__main__':
    unittest.main()
