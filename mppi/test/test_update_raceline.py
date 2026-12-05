"""Live raceline decoding, course building, and stationary checks without mocks or ROS."""
import sys
import types
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_control_step import controller  # noqa: E402


def circle_waypoints(n=60, radius=4.0, speed=2.0):
    theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack((
        radius * np.cos(theta),
        radius * np.sin(theta),
        theta + np.pi / 2.0,
        np.full(n, speed),
    ))


class DecodeRacelineRequestTest(unittest.TestCase):
    def test_decodes_three_and_four_column_row_major_arrays(self):
        four_col = circle_waypoints(n=8)
        decoded_4 = controller.decode_raceline_request(four_col.ravel().tolist(), 8, 4)
        np.testing.assert_allclose(decoded_4, four_col)

        three_col = four_col[:, [0, 1, 3]]
        decoded_3 = controller.decode_raceline_request(three_col.ravel().tolist(), 8, 3)
        np.testing.assert_allclose(decoded_3, three_col)

    def test_rejects_bad_dimensions_or_length(self):
        valid = circle_waypoints(n=6)
        with self.assertRaises(ValueError):
            controller.decode_raceline_request(valid[:1].ravel(), 1, 4)
        with self.assertRaises(ValueError):
            controller.decode_raceline_request(np.zeros(12), 6, 2)
        with self.assertRaises(ValueError):
            controller.decode_raceline_request(np.zeros(54), 6, 9)
        with self.assertRaises(ValueError):
            controller.decode_raceline_request(valid.ravel()[:-1], 6, 4)


class BuildCourseFromWaypointsTest(unittest.TestCase):
    def test_builds_course_with_scaled_and_capped_speeds(self):
        raw = circle_waypoints(n=40, speed=3.0)
        waypoints, course = controller.build_course_from_waypoints(raw[:, [0, 1, 3]], 0.8, 2.0)
        self.assertEqual(waypoints.shape, (40, 4))
        self.assertEqual(course.spline.coeffs.shape[0], 40)
        np.testing.assert_allclose(waypoints[:, 3], 2.0)

        waypoints_unclamped, _ = controller.build_course_from_waypoints(raw, 0.5, 2.0)
        np.testing.assert_allclose(waypoints_unclamped[:, 3], 1.5)

    def test_repeated_endpoint_closes_once(self):
        raw = circle_waypoints(n=40, speed=2.0)
        closed = np.vstack((raw, raw[:1]))
        waypoints, course = controller.build_course_from_waypoints(closed, 1.0, 3.0)
        self.assertEqual(len(waypoints), 41)
        self.assertEqual(course.spline.coeffs.shape[0], 40)

    def test_rejects_invalid_waypoints_or_speed_scale(self):
        raw = circle_waypoints(n=20)
        with self.assertRaises(ValueError):
            controller.build_course_from_waypoints(raw, 0.0, 2.0)
        with self.assertRaises(ValueError):
            controller.build_course_from_waypoints(raw, 2.5, 2.0)

        nan_raw = raw.copy()
        nan_raw[3, 1] = np.nan
        with self.assertRaises(ValueError):
            controller.build_course_from_waypoints(nan_raw, 1.0, 2.0)

        neg_speed = raw.copy()
        neg_speed[0, 3] = -0.1
        with self.assertRaises(ValueError):
            controller.build_course_from_waypoints(neg_speed, 1.0, 2.0)

        dup = raw.copy()
        dup[5, :2] = dup[4, :2]
        with self.assertRaises(ValueError):
            controller.build_course_from_waypoints(dup, 1.0, 2.0)


class CheckStationaryTest(unittest.TestCase):
    def setUp(self):
        self.now_ns = 10_200_000_000
        self.fresh_stamp = types.SimpleNamespace(sec=10, nanosec=0)
        self.stationary_odom = np.array([1.0, 2.0, 0.5, 0.02], dtype=np.float64)

    def test_accepts_stationary_fresh_odom(self):
        ok, reason = controller.check_stationary(
            self.stationary_odom, self.fresh_stamp, self.now_ns,
            commanded_speed=0.0, speed_setpoint=0.0,
            max_speed_tol=0.05, max_odom_age_ms=500.0)
        self.assertTrue(ok)
        self.assertEqual(reason, '')

    def test_rejects_missing_stale_or_nonfinite_odom(self):
        ok, _ = controller.check_stationary(
            None, self.fresh_stamp, self.now_ns, 0.0, 0.0, 0.05, 500.0)
        self.assertFalse(ok)

        bad_odom = np.array([1.0, np.nan, 0.0, 0.0])
        ok, _ = controller.check_stationary(
            bad_odom, self.fresh_stamp, self.now_ns, 0.0, 0.0, 0.05, 500.0)
        self.assertFalse(ok)

        stale_stamp = types.SimpleNamespace(sec=9, nanosec=0)
        ok, _ = controller.check_stationary(
            self.stationary_odom, stale_stamp, self.now_ns, 0.0, 0.0, 0.05, 500.0)
        self.assertFalse(ok)

    def test_rejects_moving_car_or_nonzero_commands(self):
        moving = np.array([1.0, 2.0, 0.5, 0.25], dtype=np.float64)
        ok, _ = controller.check_stationary(
            moving, self.fresh_stamp, self.now_ns, 0.0, 0.0, 0.05, 500.0)
        self.assertFalse(ok)

        ok, _ = controller.check_stationary(
            self.stationary_odom, self.fresh_stamp, self.now_ns, 0.3, 0.0, 0.05, 500.0)
        self.assertFalse(ok)

        ok, _ = controller.check_stationary(
            self.stationary_odom, self.fresh_stamp, self.now_ns, 0.0, 0.2, 0.05, 500.0)
        self.assertFalse(ok)


class LiveCourseSwapControlStepTest(unittest.TestCase):
    def test_packed_control_step_runs_after_same_and_different_waypoint_counts(self):
        cfg = controller.MPPIConfig(H=5, T=8)
        grid = controller.og.OccupancyGrid.create(
            width=1.0, height=2.0, middle=(0.5, 0.3), resolution=0.2,
            num_beams=21, distance_cap=0.2, inflation_radius=0.1)
        state = controller.ControllerState(
            jax.random.PRNGKey(0),
            jnp.zeros((cfg.H, cfg.NU)),
            jnp.broadcast_to(jnp.array(cfg.U_STD), (cfg.H, cfg.NU)),
        )
        obs = controller.ControlObservation(
            np.array([4.0, 0.0, np.pi / 2.0, 0.0], dtype=np.float32),
            np.full(21, 3.0, dtype=np.float32),
            np.float32(cfg.DT),
            np.bool_(True),
        )
        packed = controller.pack_observation(obs)

        for count, radius in ((60, 4.0), (60, 4.5), (80, 5.0)):
            with self.subTest(count=count, radius=radius):
                raw = circle_waypoints(n=count, radius=radius, speed=2.0)
                _, course = controller.build_course_from_waypoints(raw, 1.0, cfg.MAX_SPEED)
                result, readback = controller.packed_control_step(
                    state, packed, course, grid, cfg, export_path=True)
                action, _, path_xy = controller.unpack_readback(readback)
                self.assertTrue(np.isfinite(action).all())
                self.assertEqual(path_xy.shape, (cfg.H + 1, 2))
                self.assertTrue(np.isfinite(path_xy).all())
                state = result.state


if __name__ == '__main__':
    unittest.main()
