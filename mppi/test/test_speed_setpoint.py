"""Kinematic speed setpoint: starting from rest, lead limit, bounds and loop rate."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_control_step import controller  # noqa: E402


class SpeedSetpointTest(unittest.TestCase):
    def setUp(self):
        self.cfg = controller.MPPIConfig(MAX_SPEED=3.0)  # DT 0.05, lead 1.0

    def setpoint(self, previous, measured, accel, elapsed=0.05):
        return controller.kinematic_speed_setpoint(previous, measured, accel, elapsed, self.cfg)

    def test_rises_from_rest_while_the_car_has_not_moved(self):
        # Recorded stall: measured speed stays 0 and the planner asks for ~2 m/s^2.
        # The old rule (measured + a*dt) published 0.10 m/s forever.
        setpoint = 0.0
        for _ in range(10):  # 0.5 s
            setpoint = self.setpoint(setpoint, 0.0, 2.0)
        self.assertAlmostEqual(setpoint, 1.0)  # 10 * 0.1, at the lead limit

    def test_lead_limit_caps_the_setpoint_above_measured_speed(self):
        self.assertAlmostEqual(self.setpoint(2.5, 1.0, 3.0), 2.0)

    def test_braking_lowers_the_last_setpoint(self):
        self.assertAlmostEqual(self.setpoint(2.0, 2.0, -3.0), 1.85)

    def test_bounds(self):
        self.assertEqual(self.setpoint(0.05, 0.0, -3.0), 0.0)
        self.assertEqual(self.setpoint(2.95, 2.9, 3.0), 3.0)

    def test_changes_at_the_planned_rate_whatever_the_loop_rate(self):
        # On the car the loop took 33 ms where 25 ms were planned; the setpoint then
        # changed at 76 % of the planned acceleration (race, 2026-12-06).
        for period in (0.025, 0.033, 0.05):
            setpoint, measured = 1.0, 1.0
            for _ in range(round(0.5 / period)):
                setpoint = measured = self.setpoint(setpoint, measured, 2.0, period)
            self.assertAlmostEqual(setpoint, 1.0 + 2.0 * round(0.5 / period) * period, places=6)
            self.assertAlmostEqual(self.setpoint(2.0, 2.0, -3.0, period), 2.0 - 3.0 * period)

    def test_full_braking_publishes_zero_and_follows_the_measured_speed(self):
        setpoint, speed = controller.speed_command(2.0, 1.9, self.cfg.MIN_ACCEL, 0.033, self.cfg)
        self.assertEqual(speed, 0.0)
        self.assertAlmostEqual(setpoint, 1.9)

    def test_lead_must_be_positive(self):
        with self.assertRaises(ValueError):
            controller.MPPIConfig(MAX_SPEED_LEAD=0.0)


if __name__ == '__main__':
    unittest.main()
