"""Live raceline decoding, course building, and stationary checks without mocks or ROS."""
from dataclasses import replace
import sys
import tempfile
import types
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_control_step import controller  # noqa: E402


def circle_waypoints(n=60, radius=4.0, ratio=0.5):
    theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack((
        radius * np.cos(theta),
        radius * np.sin(theta),
        theta + np.pi / 2.0,
        np.full(n, ratio),
    ))


class DecodeRacelineRequestTest(unittest.TestCase):
    def test_decodes_three_and_four_column_row_major_arrays(self):
        four_col = circle_waypoints(n=8)
        decoded_4 = controller.decode_raceline_request(
            four_col.ravel().tolist(), 8, 4, fmt='mppi')
        np.testing.assert_allclose(decoded_4, four_col)

        three_col = four_col[:, [0, 1, 3]]
        decoded_3 = controller.decode_raceline_request(three_col.ravel().tolist(), 8, 3)
        np.testing.assert_allclose(decoded_3, three_col)

    def test_rejects_bad_dimensions_length_or_format(self):
        valid = circle_waypoints(n=6)
        with self.assertRaises(ValueError):
            controller.decode_raceline_request(valid[:1].ravel(), 1, 4)
        with self.assertRaises(ValueError):
            controller.decode_raceline_request(np.zeros(12), 6, 2)
        with self.assertRaises(ValueError):
            controller.decode_raceline_request(np.zeros(54), 6, 9)
        with self.assertRaises(ValueError):
            controller.decode_raceline_request(valid.ravel()[:-1], 6, 4)
        with self.assertRaises(ValueError):
            controller.decode_raceline_request(valid.ravel(), 6, 4, fmt='pure_pursuit')


class LoadRacelineCsvTest(unittest.TestCase):
    def test_loads_speed_ratio_csv_and_rejects_legacy_headers(self):
        raceline = Path(__file__).resolve().parents[1] / 'waypoints' / 'houston2_raceline.csv'
        raw = controller.load_raceline_csv(str(raceline))
        self.assertEqual(raw.shape[1], 4)
        self.assertGreater(len(raw), 10)

        with tempfile.TemporaryDirectory() as tmpdir:
            legacy = Path(tmpdir) / 'legacy.csv'
            legacy.write_text('x,y,yaw,v\n0,0,0,2.0\n1,0,0,2.0\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                controller.load_raceline_csv(str(legacy))

            short = Path(tmpdir) / 'short.csv'
            short.write_text('x,y,yaw,speed_ratio\n0,0,0,0.5\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                controller.load_raceline_csv(str(short))


class BuildCourseFromWaypointsTest(unittest.TestCase):
    def test_maps_speed_ratios_scales_caps_and_applies_feasible_speeds(self):
        cfg = replace(controller.MPPIConfig(), MAX_SPEED=5.0, MAX_LAT_ACCEL=4.0,
                      GRIP_MARGIN=0.85, STEERING_DELAY_S=0.0)
        # Large radius (20 m) keeps lateral acceleration well below grip limit.
        gentle = circle_waypoints(n=80, radius=20.0, ratio=0.5)
        waypoints, course = controller.build_course_from_waypoints(
            gentle[:, [0, 1, 3]], cfg, speed_scale=1.0, v_min=1.5, v_max=5.5)
        self.assertEqual(waypoints.shape, (80, 4))
        self.assertEqual(course.spline.coeffs.shape[0], 80)
        np.testing.assert_allclose(waypoints[:, 3], 3.5, rtol=1e-5)

        capped, _ = controller.build_course_from_waypoints(
            gentle, cfg, speed_scale=1.5, v_min=1.5, v_max=6.0)
        np.testing.assert_allclose(capped[:, 3], 5.0, rtol=1e-5)

        # Tight radius (2 m) lowers speeds below wanted (6.0 m/s) to grip limit.
        tight = circle_waypoints(n=80, radius=2.0, ratio=1.0)
        drivable, _ = controller.build_course_from_waypoints(
            tight, replace(cfg, MAX_SPEED=7.0), speed_scale=1.0, v_min=1.5, v_max=6.0)
        expected_grip = np.sqrt(0.85 * 4.0 * 2.0)
        np.testing.assert_allclose(drivable[:, 3], expected_grip, rtol=0.03)

    def test_repeated_endpoint_closes_once(self):
        cfg = controller.MPPIConfig()
        raw = circle_waypoints(n=60, radius=10.0, ratio=0.5)
        closed = np.vstack((raw, raw[:1]))
        waypoints, course = controller.build_course_from_waypoints(
            closed, cfg, speed_scale=1.0, v_min=1.5, v_max=6.0)
        self.assertEqual(len(waypoints), 61)
        self.assertEqual(course.spline.coeffs.shape[0], 60)

    def test_rejects_invalid_waypoints_bounds_or_ratios(self):
        cfg = controller.MPPIConfig()
        raw = circle_waypoints(n=20, ratio=0.5)
        with self.assertRaises(ValueError):
            controller.build_course_from_waypoints(raw, cfg, 0.0, 1.5, 6.0)
        with self.assertRaises(ValueError):
            controller.build_course_from_waypoints(raw, cfg, 2.5, 1.5, 6.0)
        with self.assertRaises(ValueError):
            controller.build_course_from_waypoints(raw, cfg, 1.0, -0.5, 6.0)
        with self.assertRaises(ValueError):
            controller.build_course_from_waypoints(raw, cfg, 1.0, 6.0, 6.0)

        nan_raw = raw.copy()
        nan_raw[3, 1] = np.nan
        with self.assertRaises(ValueError):
            controller.build_course_from_waypoints(nan_raw, cfg, 1.0, 1.5, 6.0)

        neg_ratio = raw.copy()
        neg_ratio[0, 3] = -0.1
        with self.assertRaises(ValueError):
            controller.build_course_from_waypoints(neg_ratio, cfg, 1.0, 1.5, 6.0)

        mps_like = raw.copy()
        mps_like[0, 3] = 2.5
        with self.assertRaises(ValueError):
            controller.build_course_from_waypoints(mps_like, cfg, 1.0, 1.5, 6.0)

        dup = raw.copy()
        dup[5, :2] = dup[4, :2]
        with self.assertRaises(ValueError):
            controller.build_course_from_waypoints(dup, cfg, 1.0, 1.5, 6.0)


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
                raw = circle_waypoints(n=count, radius=radius, ratio=0.5)
                _, course = controller.build_course_from_waypoints(
                    raw, cfg, 1.0, 1.5, 6.0)
                result, readback = controller.packed_control_step(
                    state, packed, course, grid, cfg, export_path=True)
                action, _, path_xy = controller.unpack_readback(readback)
                self.assertTrue(np.isfinite(action).all())
                self.assertEqual(path_xy.shape, (cfg.H + 1, 2))
                self.assertTrue(np.isfinite(path_xy).all())
                state = result.state


if __name__ == '__main__':
    unittest.main()
