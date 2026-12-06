"""Multi-modal sampling, encounter-scoped side classification, and hysteresis mode selection."""
from dataclasses import replace
import sys
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_control_step import controller as c  # noqa: E402


class MultiModalModeSelectionTest(unittest.TestCase):
    def setUp(self):
        self.cfg = c.MPPIConfig(H=20, T=16, MODE_SWITCH_MARGIN=150.0)
        grid = c.og.OccupancyGrid.create(
            width=3.0, height=7.0, middle=(1.5, 1.0), resolution=0.05, num_beams=811,
            inflation_radius=0.22, distance_cap=0.47)
        ranges = np.full(811, 10.0, np.float32)
        ranges[400:411] = 2.0                       # small object 2 m straight ahead
        self.grid = grid.from_scan(jnp.asarray(ranges), jnp.zeros(3))
        self.empty_grid = grid.from_scan(jnp.full(811, 10.0, np.float32), jnp.zeros(3))
        self.x0 = jnp.array([0.0, 0.0, 0.0, 3.0])
        steps = np.arange(self.cfg.H + 1) * self.cfg.DT * 3.0
        self.ref = jnp.asarray(np.column_stack((steps, 0 * steps, 0 * steps, 0 * steps + 3.0)))
        self.straight = self.steer(0.0)

    def steer(self, angle):
        return jnp.zeros((self.cfg.H, 2)).at[:, 1].set(angle)

    def select(self, samples, costs, *, committed_side=0, grid=None, U_route=None, ref=None):
        grid = self.grid if grid is None else grid
        U_route = self.straight if U_route is None else U_route
        ref = self.ref if ref is None else ref
        X = c.rollout(self.x0, samples, self.cfg)
        parts, clearances, laterals = jax.vmap(
            c.evaluate_rollout, in_axes=(0, 0, None, None, None, None, None))(
            X, samples, ref, self.cfg, grid, None, None)
        depths = jnp.max(parts['depth'], axis=1)
        C = jnp.broadcast_to(jnp.asarray(costs, jnp.float32)[:, None], (len(costs), self.cfg.H)) / self.cfg.H
        S = jnp.flip(jnp.cumsum(jnp.flip(C, axis=1), axis=1), axis=1)
        return c.select_best_mode(
            samples, clearances, laterals, S, C, depths, U_route,
            jnp.int32(committed_side), self.x0, ref, self.cfg, grid)

    def test_scenario_is_meaningful(self):
        self.assertTrue(bool(c.plan_collides(self.straight, self.x0, self.cfg, self.grid)))
        self.assertFalse(bool(c.plan_collides(self.steer(0.35), self.x0, self.cfg, self.grid)))
        self.assertFalse(bool(c.plan_collides(self.steer(-0.35), self.x0, self.cfg, self.grid)))

    def test_colliding_mean_picks_cheaper_clear_side(self):
        # Equal costs on +-0.35 make the unconstrained mean steer straight into the obstacle;
        # mode selection splits left vs right and chooses left (closer to ref_left).
        samples = jnp.stack((self.straight, self.steer(0.35), self.steer(-0.35)))
        ref_left = self.ref.at[:, 1].set(0.25)
        U, _, side, one_side, _ = self.select(samples, [1.0, 2.0, 2.0], ref=ref_left)
        self.assertFalse(bool(c.plan_collides(U, self.x0, self.cfg, self.grid)))
        self.assertEqual(int(side), 1)
        self.assertTrue(bool(one_side))
        np.testing.assert_allclose(U, self.steer(0.35))

    def test_clear_track_resets_committed_side_and_keeps_unconstrained_mean(self):
        samples = jnp.stack((self.steer(0.05), self.steer(-0.05)))
        U, _, side, one_side, switched = self.select(
            samples, [1.0, 1.0], committed_side=1, grid=self.empty_grid)
        self.assertEqual(int(side), 0)
        self.assertFalse(bool(one_side))
        self.assertFalse(bool(switched))
        np.testing.assert_allclose(U[:, 1], 0.0, atol=1e-5)

    def test_encounter_scoped_side_ignores_downstream_corner(self):
        # Obstacle encounter is at steps 0..4; downstream corner shifts lateral opposite at steps 5..19.
        clearances = jnp.array([
            [0.40, 0.30, 0.25, 0.35, 0.45, 0.47, 0.47, 0.47],
            [0.40, 0.30, 0.25, 0.35, 0.45, 0.47, 0.47, 0.47],
            [0.47, 0.47, 0.47, 0.47, 0.47, 0.47, 0.47, 0.47],
        ])
        laterals = jnp.array([
            [-0.4, -0.5, -0.5, -0.4, -0.2, +2.0, +2.0, +2.0],  # passed right (-), then turns left (+)
            [+0.4, +0.5, +0.5, +0.4, +0.2, -2.0, -2.0, -2.0],  # passed left (+), then turns right (-)
            [-0.7, -0.8, -0.8, -0.7, -0.5, +2.0, +2.0, +2.0],  # wide right (> distance_cap)
        ])
        fallback = jnp.maximum(0.47 - clearances[0], 0.0)
        sides = c.obstacle_pass_side(clearances, laterals, 0.47, fallback)
        np.testing.assert_array_equal(np.asarray(sides), [-1.0, 1.0, -1.0])

    def test_hysteresis_side_rule_margin_and_validity(self):
        self.assertEqual(int(c.hysteresis_side(jnp.int32(0), 200.0, True, 150.0, True, 150.0)), -1)
        # Right is cheaper by 50 (< 150 margin): keep committed +1.
        self.assertEqual(int(c.hysteresis_side(jnp.int32(1), 200.0, True, 150.0, True, 150.0)), 1)
        # Right is cheaper by 200 (> 150 margin): switch to -1.
        self.assertEqual(int(c.hysteresis_side(jnp.int32(1), 350.0, True, 150.0, True, 150.0)), -1)
        # Left is invalid (collides): switch immediately regardless of cost margin.
        self.assertEqual(int(c.hysteresis_side(jnp.int32(1), 10.0, False, 500.0, True, 1e6)), -1)

    def test_hysteresis_holds_committed_side_within_margin_and_switches_past_margin(self):
        # Reference shifted slightly right (-0.05 m): right is cheaper by < 150, keep +1.
        samples = jnp.stack((self.steer(0.35), self.steer(-0.35)))
        U_hold, _, side_hold, _, sw_hold = self.select(
            samples, [1.0, 1.0], committed_side=1, ref=self.ref.at[:, 1].set(-0.05))
        self.assertEqual(int(side_hold), 1)
        self.assertFalse(bool(sw_hold))
        np.testing.assert_allclose(U_hold, self.steer(0.35))

        # Reference shifted far right (-0.8 m): right is cheaper by > 150, switch to -1.
        U_sw, _, side_sw, _, sw_flag = self.select(
            samples, [1.0, 1.0], committed_side=1, ref=self.ref.at[:, 1].set(-0.8))
        self.assertEqual(int(side_sw), -1)
        self.assertTrue(bool(sw_flag))
        np.testing.assert_allclose(U_sw, self.steer(-0.35))

    def test_committed_side_switches_immediately_when_obstructed(self):
        # Left side is now blocked while right is clear, even with a huge margin.
        cfg = replace(self.cfg, MODE_SWITCH_MARGIN=1e6)
        samples = jnp.stack((self.straight, self.steer(-0.35)))
        X = c.rollout(self.x0, samples, cfg)
        parts, clearances, laterals = jax.vmap(
            c.evaluate_rollout, in_axes=(0, 0, None, None, None, None, None))(
            X, samples, self.ref, cfg, self.grid, None, None)
        depths = jnp.max(parts['depth'], axis=1)
        # Force sample 0 to have positive lateral (+1) and collide while sample 1 (-1) is clear.
        laterals = laterals.at[0].set(0.05)
        C = jnp.broadcast_to(jnp.array([[10.0], [500.0]]), (2, cfg.H)) / cfg.H
        S = jnp.flip(jnp.cumsum(jnp.flip(C, axis=1), axis=1), axis=1)
        U, _, side, _, switched = c.select_best_mode(
            samples, clearances, laterals, S, C, depths, self.straight,
            jnp.int32(1), self.x0, self.ref, cfg, self.grid)
        self.assertEqual(int(side), -1)
        self.assertTrue(bool(switched))
        np.testing.assert_allclose(U, self.steer(-0.35))

    def test_multimodal_sample_controls_partitions_and_narrow_exploit_std(self):
        cfg = replace(self.cfg, T=100, EXPLOIT_FRACTION=0.50, ROUTE_PRIOR_FRACTION=0.20,
                      SIDE_BIAS_STEER=0.25, U_STD=(1.5, 0.3), U_STD_MIN=(0.3, 0.03))
        U = jnp.zeros((cfg.H, cfg.NU))
        U_route = jnp.zeros((cfg.H, cfg.NU))
        U_std = jnp.broadcast_to(jnp.array(cfg.U_STD_MIN), (cfg.H, cfg.NU))
        samples = np.asarray(c.sample_controls(jax.random.PRNGKey(3), U, U_std, cfg, U_route))
        t_left, t_right, t_route, t_exploit = c.sample_partition(cfg)
        self.assertEqual((t_left, t_right, t_route, t_exploit), (15, 15, 20, 50))
        np.testing.assert_allclose(samples[0, :, 0], cfg.MIN_ACCEL)
        np.testing.assert_allclose(samples[-1], np.asarray(U))
        # Left escape partition (excluding sample 0 brake) has positive mean steer; right negative.
        self.assertGreater(float(np.mean(samples[1:t_left, 0, 1])), 0.05)
        self.assertLess(float(np.mean(samples[t_left:t_left + t_right, 0, 1])), -0.05)
        # Exploit partition stays tightly within U +- sqrt(3) * U_STD_MIN.
        exploit = samples[t_left + t_right + t_route:]
        self.assertLessEqual(float(np.max(np.abs(exploit[:, :, 1]))), np.sqrt(3.0) * 0.03 + 1e-6)

    def test_mppi_update_escapes_collapsed_covariance_and_resets_std_on_switch(self):
        # Car committed left (+1) with collapsed std=0.03, but an obstacle now blocks left.
        cfg = replace(self.cfg, T=256, COV_UPDATE=True, U_STD=(1.5, 0.3), U_STD_MIN=(0.3, 0.03))
        ranges = np.full(811, 10.0, np.float32)
        ranges[400:470] = 2.0  # blocks center and left, leaving right open
        grid = c.og.OccupancyGrid.create(
            width=3.0, height=7.0, middle=(1.5, 1.0), resolution=0.05, num_beams=811,
            inflation_radius=0.22, distance_cap=0.47).from_scan(jnp.asarray(ranges), jnp.zeros(3))
        U = self.steer(0.10)
        U_std = jnp.broadcast_to(jnp.array(cfg.U_STD_MIN), (cfg.H, cfg.NU))
        run_update = jax.jit(
            lambda u, std, g: c.mppi_update(
                jax.random.PRNGKey(11), u, std, self.x0, self.ref, cfg, g, committed_side=1))
        update = run_update(U, U_std, grid)
        self.assertEqual(int(update.committed_side), -1)
        self.assertLess(float(update.controls[0, 1]), 0.0)
        self.assertFalse(bool(c.plan_collides(update.controls, self.x0, cfg, grid)))
        np.testing.assert_allclose(update.std, np.broadcast_to(np.array(cfg.U_STD), U_std.shape))

    def test_colliding_plan_brakes_before_contact(self):
        U = c.brake_before_collision(self.straight, self.x0, self.cfg, self.grid)
        self.assertTrue(bool(jnp.all(U[:, 0] <= 0.0)))
        stopped = c.brake_before_collision(self.straight.at[:, 0].set(3.0),
                                           self.x0.at[3].set(0.0), self.cfg, self.grid)
        self.assertTrue(bool(jnp.all(stopped[:, 0] > 0.0)))
        np.testing.assert_allclose(U[:, 1], self.straight[:, 1])

    def test_clear_plan_is_not_braked(self):
        U = self.steer(0.35)
        np.testing.assert_allclose(c.brake_before_collision(U, self.x0, self.cfg, self.grid), U)

    def test_masked_weights_ignore_excluded_samples(self):
        S = jnp.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
        w = c.mppi_weights(S, self.cfg, jnp.array([False, True, True]))
        np.testing.assert_allclose(w[0], [0.0, 0.0])
        np.testing.assert_allclose(jnp.sum(w, axis=0), [1.0, 1.0], rtol=1e-6)


if __name__ == '__main__':
    unittest.main()
