"""Compatibility between the Mira tracker and the resident log-odds controller."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from test_control_step import controller as c


class MiraRebaseTest(unittest.TestCase):
    def test_raw_waypoint_arrays_keep_linear_reference(self):
        x = jnp.linspace(0., 5., 20)
        course = jnp.column_stack((x, x * 0, x * 0, x * 0 + 1.))
        cfg = c.MPPIConfig(H=3)
        actual = c.build_reference(jnp.array([0., 0., 0., 1.]), course, cfg)
        self.assertEqual(actual.shape, (4, 4))
        np.testing.assert_allclose(actual[:, 1:3], 0.)

    def test_tracking_step_runs_on_built_reference(self):
        cfg = c.MPPIConfig(H=3, T=4)
        grid = c.og.OccupancyGrid.create(
            width=1., height=2., resolution=.2, num_beams=21,
            inflation_radius=.1, distance_cap=.2)
        state = c.ControllerState(
            jax.random.PRNGKey(0), jnp.zeros((3, 2)), jnp.ones((3, 2)))
        observation = c.ControlObservation(
            jnp.array([.2, 0., 0., 1.]), jnp.full(21, 3.), .05, False)
        x = jnp.linspace(0., 5., 20)
        course = jnp.column_stack((x, x * 0, x * 0, x * 0 + 1.))
        reference = c.build_reference(observation.x0, course, cfg)
        result, _, _ = c.corridor_control_step(
            state, observation, reference, grid, cfg, observation.x0[:3])
        self.assertEqual(result.state.U.shape, (3, 2))
        self.assertTrue(np.isfinite(np.asarray(result.state.U)).all())


if __name__ == '__main__':
    unittest.main()
