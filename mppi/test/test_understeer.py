"""Understeer: at speed the car turns less than the kinematic bicycle, and the plan knows it."""
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_control_step import controller as c  # noqa: E402


class UndersteerTest(unittest.TestCase):
    def setUp(self):
        self.cfg = replace(c.MPPIConfig(), UNDERSTEER=0.012, MAX_LAT_ACCEL=4.0, GRIP_MARGIN=0.95,
                           MIN_STEER=-0.36, MAX_STEER=0.38, MAX_SPEED=8.0)

    def yaw_rate(self, speed, steering, cfg):
        return float(c.dynamics(jnp.array([0.0, 0.0, 0.0, speed]), jnp.array([0.0, steering]), cfg)[2])

    def test_the_car_turns_as_measured_on_the_race_floor(self):
        """houston2, 2026-12-02: 0.9 of the kinematic yaw rate at 2 m/s, 0.72 at 3.2, 0.56 at 4.2."""
        kinematic = replace(self.cfg, UNDERSTEER=0.0)
        for speed, measured in ((2.0, 0.90), (3.2, 0.72), (4.2, 0.56)):
            steering = 0.5 * np.arctan(2.5 * self.cfg.WB / speed ** 2)        # well inside the grip
            ratio = self.yaw_rate(speed, steering, self.cfg) / self.yaw_rate(speed, steering, kinematic)
            self.assertAlmostEqual(ratio, measured, delta=0.06)

    def test_without_understeer_it_is_the_kinematic_bicycle(self):
        cfg = replace(self.cfg, UNDERSTEER=0.0)
        self.assertAlmostEqual(self.yaw_rate(3.0, 0.1, cfg), 3.0 * np.tan(0.1) / cfg.WB, places=5)

    def test_the_grip_still_caps_the_yaw_rate(self):
        self.assertAlmostEqual(self.yaw_rate(4.0, 0.38, self.cfg), 4.0 / 4.0, places=5)

    def test_grip_speed_is_where_the_steering_reaches_the_grip_margin(self):
        a_lat = self.cfg.GRIP_MARGIN * self.cfg.MAX_LAT_ACCEL
        for steering in (0.08, 0.15, 0.3):
            speed = float(c.steering_grip_speed(jnp.array(steering), self.cfg))
            self.assertAlmostEqual(speed * self.yaw_rate(speed, steering, self.cfg), a_lat, delta=0.02)

    def test_small_steering_never_reaches_the_grip(self):
        """tan(steering) below UNDERSTEER x a_lat: no speed makes that turn use the grip."""
        speed = float(c.steering_grip_speed(jnp.array(0.03), self.cfg))
        self.assertGreater(speed, self.cfg.MAX_SPEED)

    def test_a_bend_the_car_can_steer_keeps_its_grip_speed(self):
        a = np.linspace(0.0, 2 * np.pi, 200, endpoint=False)
        circle = 3.0 * np.column_stack((np.cos(a), np.sin(a)))
        v = c.feasible_speeds(circle, np.full(200, 10.0), self.cfg)
        np.testing.assert_allclose(v, np.sqrt(0.95 * 4.0 * 3.0), rtol=0.02)

    def test_a_bend_tighter_than_full_lock_is_planned_at_the_radius_the_car_can_turn(self):
        """At the grip-limit speed full lock turns a wider circle than the kinematic one."""
        a = np.linspace(0.0, 2 * np.pi, 100, endpoint=False)
        circle = 0.6 * np.column_stack((np.cos(a), np.sin(a)))
        a_lat = 0.95 * 4.0
        radius = self.cfg.WB / (np.tan(0.36) - self.cfg.UNDERSTEER * a_lat)
        v = c.feasible_speeds(circle, np.full(100, 10.0), self.cfg)
        np.testing.assert_allclose(v, np.sqrt(a_lat * radius), rtol=0.02)
        speed = float(v[0])
        self.assertAlmostEqual(speed * self.yaw_rate(speed, 0.36, self.cfg), a_lat, delta=0.05)

    def test_understeer_that_leaves_no_steering_is_rejected(self):
        with self.assertRaises(ValueError):
            replace(self.cfg, UNDERSTEER=0.2)
        with self.assertRaises(ValueError):
            replace(self.cfg, UNDERSTEER=-0.01)


if __name__ == '__main__':
    unittest.main()
