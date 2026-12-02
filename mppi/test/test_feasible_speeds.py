"""feasible_speeds: route speeds lowered to what the grip, the brakes and the motor allow."""
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_control_step import controller as c  # noqa: E402


def stadium(straight=20.0, radius=2.0, spacing=0.1):
    """Two straights joined by half circles, closed, counter-clockwise."""
    n_s, n_c = int(straight / spacing), int(np.pi * radius / spacing)
    a = np.linspace(-np.pi / 2, np.pi / 2, n_c, endpoint=False)
    x = np.linspace(0.0, straight, n_s, endpoint=False)
    return np.vstack((
        np.column_stack((x, np.full(n_s, -radius))),
        np.column_stack((straight + radius * np.cos(a), radius * np.sin(a))),
        np.column_stack((x[::-1] + spacing, np.full(n_s, radius))),
        np.column_stack((-radius * np.cos(a), -radius * np.sin(a))),
    ))


class FeasibleSpeedsTest(unittest.TestCase):
    def setUp(self):
        self.cfg = replace(c.MPPIConfig(), MAX_LAT_ACCEL=4.0, GRIP_MARGIN=0.8, MIN_ACCEL=-2.5,
                           MAX_ACCEL=2.5, STEERING_DELAY_S=0.0)
        self.xy = stadium()
        self.step = np.hypot(*(np.roll(self.xy, -1, 0) - self.xy).T)

    def test_a_bend_is_driven_at_the_speed_the_grip_allows(self):
        a = np.linspace(0.0, 2 * np.pi, 200, endpoint=False)
        circle = 3.0 * np.column_stack((np.cos(a), np.sin(a)))
        v = c.feasible_speeds(circle, np.full(200, 10.0), self.cfg)
        np.testing.assert_allclose(v, np.sqrt(0.8 * 4.0 * 3.0), rtol=0.02)

    def test_it_brakes_before_the_bend_and_no_harder_than_the_car_can(self):
        v = c.feasible_speeds(self.xy, np.full(len(self.xy), 8.0), self.cfg)
        bend_speed = np.sqrt(0.8 * 4.0 * 2.0)
        self.assertAlmostEqual(v.min(), bend_speed, delta=0.1)
        self.assertGreater(v.max(), 2.0 * bend_speed)            # the straights are faster
        change = (np.roll(v, -1) ** 2 - v ** 2) / (2.0 * self.step)    # longitudinal acceleration
        self.assertGreaterEqual(change.min(), self.cfg.MIN_ACCEL - 1e-6)
        self.assertLessEqual(change.max(), self.cfg.MAX_ACCEL + 1e-6)

    def test_a_higher_cap_changes_the_straights_only(self):
        slow = c.feasible_speeds(self.xy, np.full(len(self.xy), 5.0), self.cfg)
        fast = c.feasible_speeds(self.xy, np.full(len(self.xy), 9.0), self.cfg)
        self.assertGreater(fast.max(), slow.max())
        self.assertAlmostEqual(fast.min(), slow.min(), places=3)

    def test_speeds_are_never_raised_and_drivable_ones_are_kept(self):
        given = np.full(len(self.xy), 1.5)
        np.testing.assert_allclose(c.feasible_speeds(self.xy, given, self.cfg), given)
        wavy = 2.0 + np.sin(np.arange(len(self.xy)) * 0.05)
        self.assertTrue(np.all(c.feasible_speeds(self.xy, wavy, self.cfg) <= wavy + 1e-9))

    def test_braking_starts_earlier_with_a_command_delay(self):
        speeds = np.full(len(self.xy), 8.0)
        now = c.feasible_speeds(self.xy, speeds, self.cfg)
        late = c.feasible_speeds(self.xy, speeds, replace(self.cfg, STEERING_DELAY_S=0.15))
        self.assertTrue(np.all(late <= now + 1e-9))
        self.assertLess(late.sum(), now.sum())

    def test_a_repeated_first_point_is_kept(self):
        closed = np.vstack((self.xy, self.xy[:1]))
        v = c.feasible_speeds(closed, np.full(len(closed), 8.0), self.cfg)
        self.assertEqual(len(v), len(closed))
        self.assertEqual(v[0], v[-1])


if __name__ == '__main__':
    unittest.main()
