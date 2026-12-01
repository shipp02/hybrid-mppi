"""Race mode (RACE_MODE): faster is cheaper, up to what the grip allows."""
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_control_step import controller as c  # noqa: E402


def circle_course(radius=3.0, n=120, speed=1.0):
    a = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    xy = radius * np.column_stack((np.cos(a), np.sin(a)))
    return c.make_course(np.column_stack((xy, a + np.pi / 2, np.full(n, speed))))


def straight_course(speed=1.0):
    # a long thin loop: 0..40 m out along y = 0, back along y = 6 (the loop closes)
    x = np.r_[np.arange(0.0, 40.0, 0.5), np.arange(40.0, 0.0, -0.5)]
    y = np.r_[np.zeros(80), np.full(80, 6.0)]
    return c.make_course(np.column_stack((x, y, np.zeros(160), np.full(160, speed))))


class RaceModeTest(unittest.TestCase):
    def setUp(self):
        self.cfg = replace(c.MPPIConfig(), RACE_MODE=True, MAX_SPEED=4.0, MAX_LAT_ACCEL=3.7)
        self.grid = c.og.OccupancyGrid.create(width=3.0, height=7.0, middle=(1.5, 1.0), resolution=0.05,
                                              num_beams=21, inflation_radius=0.22, distance_cap=0.47)
        self.grid = self.grid.from_scan(jnp.full((21,), 9.0), jnp.zeros(3))

    def cost(self, course, x0, U):
        X = c.simulate(x0, U, self.cfg)
        ref = c.build_reference(x0, course, self.cfg)
        route = c.route_ahead(x0, course, self.cfg)
        return float(jnp.sum(c.total_cost(c.cost_components(X, U, ref, self.cfg, self.grid, route))))

    def test_route_starts_behind_and_reaches_far_enough(self):
        x0 = jnp.array([10.0, 0.0, 0.0, 2.0])
        route = np.asarray(c.route_ahead(x0, straight_course(), self.cfg))
        self.assertEqual(route.shape, (c.ROUTE_POINTS, 4))
        self.assertAlmostEqual(route[0, 0], 9.7, delta=0.05)
        self.assertGreater(route[-1, 0], 10.0 + self.cfg.MAX_SPEED * self.cfg.H * self.cfg.DT)

    def test_faster_is_cheaper_on_a_straight(self):
        course = straight_course(speed=1.0)          # the waypoint speed does not matter
        x0 = jnp.array([5.0, 0.0, 0.0, 2.0])
        costs = [self.cost(course, x0, jnp.zeros((self.cfg.H, 2)).at[:, 0].set(a)) for a in (-1.0, 0.0, 1.0)]
        self.assertLess(costs[2], costs[1])
        self.assertLess(costs[1], costs[0])

    def test_lateral_error_does_not_grow_when_ahead_of_the_reference(self):
        # at 4 m/s on a circle the time-indexed reference (waypoint speed 1) falls behind;
        # the route error of a rollout that stays on the circle must stay near zero
        radius = 3.0
        course = circle_course(radius, speed=1.0)
        cfg = replace(self.cfg, MAX_LAT_ACCEL=100.0)
        steer = float(np.arctan(cfg.WB / radius))
        x0 = jnp.array([radius, 0.0, np.pi / 2, 4.0])
        X = c.simulate(x0, jnp.zeros((cfg.H, 2)).at[:, 1].set(steer), cfg)
        route = c.route_ahead(x0, course, cfg)
        ref = c.build_reference(x0, course, cfg)
        on_route = c.cost_components(X, jnp.zeros((cfg.H, 2)).at[:, 1].set(steer), ref, cfg, self.grid, route)
        q_lat, q_yaw, _ = cfg.Q
        self.assertLess(float(np.max(on_route['tracking'])), 0.5)   # 4 m/s is MAX_SPEED: no speed error

    def test_too_fast_for_the_grip_costs(self):
        radius = 1.2
        course = circle_course(radius)
        steer = float(np.arctan(self.cfg.WB / radius))
        U = jnp.zeros((self.cfg.H, 2)).at[:, 1].set(steer)
        slow = self.cost(course, jnp.array([radius, 0.0, np.pi / 2, 1.6]), U)   # 2.1 m/s^2
        fast = self.cost(course, jnp.array([radius, 0.0, np.pi / 2, 3.0]), U)   # 7.5 m/s^2: slides
        self.assertLess(slow, fast)


if __name__ == '__main__':
    unittest.main()


class CornerSpeedTest(unittest.TestCase):
    def test_corner_speed_follows_the_route_curvature(self):
        cfg = replace(c.MPPIConfig(), RACE_MODE=True, MAX_SPEED=4.0, MAX_LAT_ACCEL=3.7)
        for radius in (1.2, 3.0):
            route = np.asarray(c.route_ahead(jnp.array([radius, 0.0, np.pi / 2, 2.0]),
                                             circle_course(radius, n=240), cfg))
            expect = np.sqrt(cfg.GRIP_MARGIN * cfg.MAX_LAT_ACCEL * radius)
            np.testing.assert_allclose(np.median(route[:, 3]), expect, rtol=0.05)
        route = np.asarray(c.route_ahead(jnp.array([10.0, 0.0, 0.0, 2.0]), straight_course(), cfg))
        self.assertGreater(route[:20, 3].min(), 10.0)          # straight: no corner limit
