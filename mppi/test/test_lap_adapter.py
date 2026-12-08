"""Unit tests for lap_adapter (ROS-free)."""
import sys
import unittest
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))

import lap_adapter as la  # noqa: E402
import quintic_spline as qs  # noqa: E402


def _oval_waypoints(n=80, rx=5.0, ry=3.0, csv_speed=99.0):
    theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    x = rx * np.cos(theta)
    y = ry * np.sin(theta)
    yaw = np.arctan2(ry * np.cos(theta), -rx * np.sin(theta))
    v = np.full(n, csv_speed)
    return np.column_stack((x, y, yaw, v))


def _circle_waypoints(n=80, radius=4.0, csv_speed=1.0):
    return _oval_waypoints(n=n, rx=radius, ry=radius, csv_speed=csv_speed)


def _corridor_map_field(res=0.05, size=20.0, outer_rx=6.2, outer_ry=4.2,
                        inner_rx=3.8, inner_ry=1.8):
    n_cells = int(round(size / res))
    origin = (-size / 2.0, -size / 2.0, 0.0)
    xs = origin[0] + (np.arange(n_cells) + 0.5) * res
    ys = origin[1] + (np.arange(n_cells) + 0.5) * res
    gx, gy = np.meshgrid(xs, ys)
    outside = (gx / outer_rx) ** 2 + (gy / outer_ry) ** 2 >= 1.0
    inside = (gx / inner_rx) ** 2 + (gy / inner_ry) ** 2 <= 1.0
    return la.MapDistanceField.from_occupied(outside | inside, res, origin)


class LapAdapterTest(unittest.TestCase):
    def test_ignores_csv_speed_and_matches_circular_curvature(self):
        wp = _circle_waypoints(n=100, radius=4.0, csv_speed=12.5)
        cfg = la.LapAdapterConfig(enabled=True, initial_alat=2.0)
        adapter = la.LapAdapter(
            wp, cfg, max_speed=6.0, min_speed=0.0, max_accel=3.0, min_accel=-3.0,
        )
        kappa = la.spline_curvature(adapter.current_spline)
        np.testing.assert_allclose(kappa, 0.25, atol=1e-2)
        expected_v = np.sqrt(2.0 / 0.25)
        np.testing.assert_allclose(adapter.current_waypoints[:, 3], expected_v, atol=0.1)

    def test_forward_backward_speed_profile_respects_accel_limits(self):
        wp = _oval_waypoints(n=120, rx=8.0, ry=2.5, csv_speed=1.0)
        cfg = la.LapAdapterConfig(enabled=True, initial_alat=2.0)
        adapter = la.LapAdapter(
            wp, cfg, max_speed=6.0, min_speed=0.0, max_accel=2.0, min_accel=-2.0,
        )
        v = adapter.current_waypoints[:, 3].astype(np.float64)
        ds = np.diff(np.asarray(adapter.current_spline.knots, dtype=np.float64))
        for i in range(len(v)):
            nxt = (i + 1) % len(v)
            dv2 = v[nxt] ** 2 - v[i] ** 2
            self.assertLessEqual(dv2, 2.0 * 2.0 * ds[i] + 1e-3)
            self.assertGreaterEqual(dv2, -2.0 * 2.0 * ds[i] - 1e-3)

    def test_asymmetric_lateral_tube_from_edt(self):
        # Asymmetric annulus: centerline at (rx=5, ry=3) sits closer to inner wall
        field = _corridor_map_field(outer_rx=6.5, outer_ry=4.5, inner_rx=4.2, inner_ry=2.2)
        wp = _oval_waypoints(n=80, rx=5.0, ry=3.0)
        d_right, d_left = field.lateral_tube(wp[:, :2], wp[:, 2], max_probe_dist=2.5, probe_step=0.05)
        # CCW oval: left normal points inward toward inner wall (~0.8 m), right points outward (~1.5 m)
        self.assertTrue(np.all(d_right < 0.0))
        self.assertTrue(np.all(d_left > 0.0))
        self.assertGreater(np.mean(np.abs(d_right)), np.mean(d_left))

    def test_lap_detection_starts_midtrack_and_ramps_clean_lap(self):
        wp = _oval_waypoints(n=100, rx=5.0, ry=3.0)
        cfg = la.LapAdapterConfig(
            enabled=True, initial_alat=2.0, alat_step_up=0.5, max_alat=5.0,
            adapt_geometry=True,
        )
        field = _corridor_map_field()
        adapter = la.LapAdapter(
            wp, cfg, max_speed=6.0, min_speed=0.0, max_accel=3.0, min_accel=-3.0,
        )
        adapter.set_map_field(field)

        # Stationary at start index 25 should not start the lap.
        self.assertIsNone(adapter.record_step(0.0, wp[25, :2], 0.0, 0.0, 0.35, min_clearance=1.0))

        # Drive one full lap starting at index 25.
        order = np.roll(np.arange(len(wp)), -25)
        t = 0.1
        proposal = None
        for idx in order:
            p = adapter.record_step(t, wp[idx, :2], 2.0, 0.1, 0.35, min_clearance=0.8)
            self.assertIsNone(p)
            t += 0.1
        # Cross back past start index 25.
        proposal = adapter.record_step(t, wp[25, :2], 2.0, 0.1, 0.35, min_clearance=0.8)
        self.assertIsNotNone(proposal)
        self.assertEqual(proposal.lap_index, 1)
        self.assertFalse(proposal.rolled_back)
        self.assertGreater(proposal.summary.clean_bins, 80)
        self.assertGreater(np.mean(adapter.current_alat), 2.0)
        self.assertGreater(np.mean(adapter.current_waypoints[:, 3]), np.mean(wp[:, 3]) * 0.0 + 2.0)
        # Geometry stayed inside map walls.
        new_clr = field.clearance_at(adapter.current_waypoints[:, :2])
        self.assertTrue(np.all(new_clr >= cfg.geometry_wall_margin - 0.06))

    def test_unmapped_obstacle_freezes_nearby_waypoints(self):
        wp = _oval_waypoints(n=80, rx=5.0, ry=3.0)
        cfg = la.LapAdapterConfig(
            enabled=True, initial_alat=2.0, alat_step_up=0.5,
            adapt_around_unmapped=False, unmapped_freeze_radius=0.8,
        )
        adapter = la.LapAdapter(
            wp, cfg, max_speed=6.0, min_speed=0.0, max_accel=3.0, min_accel=-3.0,
        )
        unmapped = np.array([wp[10, :2]])
        t = 0.0
        for i in range(len(wp)):
            adapter.record_step(t, wp[i, :2], 2.0, 0.05, 0.35, min_clearance=0.8,
                                unmapped_points=unmapped if i == 10 else None)
            t += 0.1
        proposal = adapter.record_step(t, wp[0, :2], 2.0, 0.05, 0.35, min_clearance=0.8)
        self.assertIsNotNone(proposal)
        self.assertGreater(proposal.summary.unmapped_bins, 0)
        # Nearby bin stayed at initial_alat while far clean bins ramped up.
        self.assertAlmostEqual(adapter.current_alat[10], 2.0)
        self.assertAlmostEqual(adapter.current_alat[50], 2.5)

    def test_manual_mode_apply_rollback_and_reset(self):
        wp = _oval_waypoints(n=80, rx=5.0, ry=3.0)
        cfg = la.LapAdapterConfig(
            enabled=True, auto_update=False, initial_alat=2.0, alat_step_up=0.5,
        )
        adapter = la.LapAdapter(
            wp, cfg, max_speed=6.0, min_speed=0.0, max_accel=3.0, min_accel=-3.0,
        )
        initial_wp = adapter.current_waypoints.copy()
        t = 0.0
        for i in range(len(wp)):
            adapter.record_step(t, wp[i, :2], 2.0, 0.05, 0.35, min_clearance=0.8)
            t += 0.1
        proposal = adapter.record_step(t, wp[0, :2], 2.0, 0.05, 0.35, min_clearance=0.8)
        self.assertIsNotNone(proposal)
        self.assertIsNotNone(adapter.pending_proposal)
        # Active course unchanged until apply_pending() is called.
        np.testing.assert_allclose(adapter.current_waypoints, initial_wp)

        adapter.apply_pending()
        self.assertIsNone(adapter.pending_proposal)
        self.assertGreater(np.mean(adapter.current_alat), 2.0)

        adapter.rollback()
        np.testing.assert_allclose(adapter.current_waypoints, initial_wp)
        self.assertEqual(len(adapter.history), 1)
        with self.assertRaises(ValueError):
            adapter.rollback()

    def test_pluggable_geometry_optimizer_hook(self):
        called = []

        def custom_opt(xy, yaw, bounds_lr, clean_mask, cfg):
            called.append(len(xy))
            return xy

        wp = _oval_waypoints(n=60, rx=5.0, ry=3.0)
        cfg = la.LapAdapterConfig(enabled=True, adapt_geometry=True)
        adapter = la.LapAdapter(
            wp, cfg, max_speed=6.0, min_speed=0.0, max_accel=3.0, min_accel=-3.0,
            geometry_optimizer=custom_opt,
        )
        adapter.set_map_field(_corridor_map_field())
        t = 0.0
        for i in range(len(wp)):
            adapter.record_step(t, wp[i, :2], 2.0, 0.05, 0.35, min_clearance=0.8)
            t += 0.1
        adapter.record_step(t, wp[0, :2], 2.0, 0.05, 0.35, min_clearance=0.8)
        self.assertEqual(called, [60])


if __name__ == '__main__':
    unittest.main()
