"""The opponent car: found in the scans, followed, and kept clear of by the rollouts."""
from dataclasses import replace
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from test_control_step import controller as c
import opponent_tracker as ot

ANGLE_MIN, BEAMS = -2.356, 811
INCREMENT = 4.712 / (BEAMS - 1)


def straight_route():
    """60 m along +x, closed far away so the near part is a straight."""
    x = np.linspace(0.0, 60.0, 601)
    return np.vstack((np.column_stack((x, 0 * x)), [[60.0, 20.0], [0.0, 20.0]]))


def scan(lidar_x, squares, wall=1.5):
    """Ranges from (lidar_x, 0) facing +x: walls at y = +-wall and squares (x, y, half side)."""
    angles = ANGLE_MIN + np.arange(BEAMS) * INCREMENT
    dx, dy = np.cos(angles), np.sin(angles)
    with np.errstate(divide='ignore', invalid='ignore'):
        ranges = np.minimum(np.abs(wall / dy), 20.0)
        for x, y, half in squares:
            tx = np.stack(((x - half - lidar_x) / dx, (x + half - lidar_x) / dx))
            ty = np.stack(((y - half) / dy, (y + half) / dy))
            near = np.maximum(tx.min(0), ty.min(0))
            far = np.minimum(tx.max(0), ty.max(0))
            ranges = np.where((far >= near) & (near > 0) & (near < ranges), near, ranges)
    return ranges.astype(np.float32)


def follow(tracker, squares_at, seconds=1.0, own_speed=2.0, rate=15.0):
    """Feed scans; squares_at(t) -> the squares in view. -> last cleaned ranges."""
    for i in range(int(seconds * rate) + 1):
        t = i / rate
        cleaned = tracker.observe(t, scan(own_speed * t, squares_at(t)), ANGLE_MIN, INCREMENT,
                                  (own_speed * t, 0.0, 0.0))
    return cleaned, t


class DetectionTest(unittest.TestCase):
    def test_the_target_is_found_where_it_is(self):
        found = ot.small_targets(scan(0.0, [(4.0, 0.3, 0.06)]), ANGLE_MIN, INCREMENT, ot.TrackerConfig())
        self.assertEqual(len(found), 1)
        np.testing.assert_allclose(found[0].centre, (4.0, 0.3), atol=0.03)

    def test_a_box_is_not_the_target(self):
        found = ot.small_targets(scan(0.0, [(4.0, 0.3, 0.15)]), ANGLE_MIN, INCREMENT, ot.TrackerConfig())
        self.assertEqual(found, [])

    def test_walls_alone_give_nothing(self):
        self.assertEqual(ot.small_targets(scan(0.0, []), ANGLE_MIN, INCREMENT, ot.TrackerConfig()), [])


class TrackerTest(unittest.TestCase):
    def test_a_moving_target_becomes_the_opponent_with_its_speed(self):
        tracker = ot.OpponentTracker(straight_route())
        cleaned, t = follow(tracker, lambda t: [(6.0 + 3.0 * t, 0.3, 0.06)])
        x, y, speed, tracked = tracker.opponent_at(t)
        self.assertEqual(tracked, 1.0)
        np.testing.assert_allclose((x, y, speed), (6.0 + 3.0 * t, 0.3, 3.0), atol=0.1)
        self.assertTrue(np.isinf(cleaned).any())          # its beams are out of the scan

    def test_a_standing_target_stays_an_obstacle(self):
        tracker = ot.OpponentTracker(straight_route())
        cleaned, t = follow(tracker, lambda t: [(8.0, 0.3, 0.06)])
        self.assertEqual(tracker.opponent_at(t)[3], 0.0)
        np.testing.assert_array_equal(cleaned, scan(2.0 * t, [(8.0, 0.3, 0.06)]))

    def test_an_opponent_out_of_view_drives_on_then_is_forgotten(self):
        tracker = ot.OpponentTracker(straight_route())
        _, t = follow(tracker, lambda t: [(6.0 + 3.0 * t, 0.3, 0.06)])
        for later in (t + 0.5, t + 1.0):
            tracker.observe(later, scan(2.0 * later, []), ANGLE_MIN, INCREMENT, (2.0 * later, 0.0, 0.0))
        x, _, _, tracked = tracker.opponent_at(t + 1.0)
        self.assertEqual(tracked, 1.0)
        self.assertAlmostEqual(x, 6.0 + 3.0 * (t + 1.0), delta=0.2)
        tracker.observe(t + 3.5, scan(0.0, []), ANGLE_MIN, INCREMENT, (0.0, 0.0, 0.0))
        self.assertEqual(tracker.opponent_at(t + 3.5)[3], 0.0)

    def test_an_opponent_that_stops_is_an_obstacle_again(self):
        tracker = ot.OpponentTracker(straight_route())
        stop = lambda t: [(6.0 + 3.0 * min(t, 1.0), 0.3, 0.06)]
        cleaned, t = follow(tracker, stop, seconds=3.0, own_speed=0.5)
        self.assertEqual(tracker.opponent_at(t)[3], 0.0)
        self.assertFalse(np.isinf(cleaned).any())


class OpponentCostTest(unittest.TestCase):
    def setUp(self):
        self.cfg = c.MPPIConfig(H=20, T=64, MAX_SPEED=5.0, REAR_AXLE_TO_POSE=0.27)
        self.grid = c.og.OccupancyGrid.create(num_beams=21)
        x = np.linspace(0, 60, 601, dtype=np.float32)
        route = np.vstack((np.column_stack((x, 0 * x, 0 * x, 0 * x + 3)),
                           [[60, 20, 0, 3], [0, 20, 0, 3]])).astype(np.float32)
        self.course = jax.device_put(c.make_course(route))

    def opponent(self, x, y, speed, tracked=1.0):
        return c.predict_opponent(jnp.array([x, y, speed, tracked]), self.course, self.cfg)

    def test_it_is_predicted_along_the_route_at_its_speed_and_offset(self):
        poses = self.opponent(5.0, 0.4, 2.0).poses
        steps = np.arange(1, self.cfg.H + 1)
        np.testing.assert_allclose(poses[:, 0], 5.0 + 2.0 * self.cfg.DT * steps, atol=1e-3)
        np.testing.assert_allclose(poses[:, 1], 0.4, atol=1e-3)
        np.testing.assert_allclose(poses[:, 2], 0.0, atol=1e-3)

    def test_the_body_reaches_ahead_of_the_target(self):
        poses = jnp.array([[5.0, 0.0, 0.0]])
        distance = lambda x, y: float(c.distance_to_body(jnp.array([[x, y]]), poses, self.cfg)[0])
        self.assertEqual(distance(5.0 + self.cfg.OPPONENT_FRONT, 0.0), 0.0)        # its nose
        self.assertAlmostEqual(distance(5.0 + self.cfg.OPPONENT_FRONT + 0.2, 0.0), 0.2, places=5)
        self.assertAlmostEqual(distance(5.0, self.cfg.OPPONENT_HALF_WIDTH + 0.1), 0.1, places=5)
        self.assertAlmostEqual(distance(5.0 - self.cfg.OPPONENT_REAR - 0.3, 0.0), 0.3, places=5)

    def test_an_untracked_opponent_changes_nothing(self):
        states = jnp.column_stack((jnp.linspace(0, 4, 20), jnp.zeros(20), jnp.zeros(20), jnp.full(20, 3.0)))
        plain = c.clearance_along(states, self.grid, self.cfg)
        untracked = self.opponent(2.0, 0.0, 1.0, tracked=0.0)
        for poses in (untracked.poses, untracked.braking_poses):
            np.testing.assert_array_equal(
                np.asarray(plain), np.asarray(c.clearance_along(states, self.grid, self.cfg, poses)))

    def test_braking_it_stops_where_this_car_would(self):
        opponent = self.opponent(5.0, 0.0, 2.5)                 # stops after 1 s and 1.25 m
        np.testing.assert_allclose(opponent.braking_travel[-1], 1.25, atol=1e-3)
        np.testing.assert_allclose(opponent.braking_poses[-1, 0], 6.25, atol=1e-3)
        self.assertTrue(np.all(np.diff(np.asarray(opponent.braking_travel)) >= 0))

    def test_a_plan_through_where_it_will_be_is_blocked_and_one_where_it_was_is_not(self):
        cfg = self.cfg
        x0 = jnp.array([0.0, 0.0, 0.0, 3.0])
        U = jnp.zeros((cfg.H, cfg.NU))
        ahead_same_speed = self.opponent(2.0, 0.0, 3.0)      # stays 2 m ahead
        slower = self.opponent(2.0, 0.0, 1.0)                # caught within the horizon
        self.assertFalse(bool(c.plan_collides(U, x0, cfg, self.grid, opponent=ahead_same_speed)))
        self.assertTrue(bool(c.plan_collides(U, x0, cfg, self.grid, opponent=slower)))

    def test_the_gap_kept_behind_a_moving_car_is_the_one_to_stop_in_if_it_brakes(self):
        cfg = self.cfg
        x0 = jnp.array([0.0, 0.0, 0.0, 3.0])
        U = jnp.zeros((cfg.H, cfg.NU))
        speed_after = lambda opponent: float(x0[3] + cfg.DT * c.brake_before_collision(
            U, x0, cfg, self.grid, opponent=opponent)[0, 0])
        # 2.2 m ahead: standing still it must be braked for now; driving 2.5 m/s it
        # stops 1.25 m further on, and this car can still stop behind that
        self.assertLess(speed_after(self.opponent(2.2, 0.0, 0.0)), 3.0)
        self.assertEqual(speed_after(self.opponent(2.2, 0.0, 2.5)), 3.0)
        self.assertLess(speed_after(self.opponent(1.3, 0.0, 2.5)), 3.0)   # too close for that

    def test_the_packed_observation_carries_the_opponent(self):
        cfg = replace(self.cfg, OPPONENT_AVOIDANCE=True)
        observation = c.ControlObservation(
            np.array([0., 0., 0., 1.], np.float32), np.full(21, 3., np.float32), np.float32(0.02),
            np.bool_(False), None, np.zeros(3, np.float32), np.array([5., 0.4, 2., 1.], np.float32))
        unpacked = c.unpack_observation(c.pack_observation(observation), cfg)
        np.testing.assert_array_equal(unpacked.opponent, observation.opponent)
        np.testing.assert_array_equal(unpacked.ranges, observation.ranges)


if __name__ == '__main__':
    unittest.main()
