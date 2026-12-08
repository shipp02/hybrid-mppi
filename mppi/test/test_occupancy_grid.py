"""High-signal unit tests for the world-aligned rolling leaky occupancy grid."""
import sys
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from controller_config import MPPIConfig
import occupancy_grid as og


class RollingLeakyGridTest(unittest.TestCase):
    def setUp(self):
        self.grid = og.OccupancyGrid.create(
            width=4.0, height=4.0, resolution=0.1,
            angle_min=-np.pi / 2, angle_max=np.pi / 2, num_beams=181,
            inflation_radius=0.25, distance_cap=0.60,
            decay=0.70, hit_inc=0.60, occ_threshold=0.50,
        )
        self.hit_1m = jnp.full(181, 10.0, jnp.float32).at[90].set(1.0)
        self.clear = jnp.full(181, 10.0, jnp.float32)

    def test_single_bad_read_clears_next_scan_while_confirmed_survives_dropout(self):
        target = jnp.array([[1.05, 0.05]])
        # Immediate appearance on first hit, cleared immediately if next scan disagrees.
        s1 = self.grid.from_scan(self.hit_1m, 5.0, pose=[0.0, 0.0, 0.0], scan_id=1)
        self.assertFalse(bool(s1.is_free(target)[0]))
        s2_miss = s1.from_scan(self.clear, 5.0, pose=[0.0, 0.0, 0.0], scan_id=2)
        self.assertTrue(bool(s2_miss.is_free(target)[0]))

        # Two hits saturate/confirm enough to survive one dropped scan, then decay out.
        s2_hit = s1.from_scan(self.hit_1m, 5.0, pose=[0.0, 0.0, 0.0], scan_id=2)
        s3_drop = s2_hit.from_scan(self.clear, 5.0, pose=[0.0, 0.0, 0.0], scan_id=3)
        self.assertFalse(bool(s3_drop.is_free(target)[0]))
        s4_drop = s3_drop.from_scan(self.clear, 5.0, pose=[0.0, 0.0, 0.0], scan_id=4)
        self.assertTrue(bool(s4_drop.is_free(target)[0]))

    def test_duplicate_scan_id_does_not_decay_and_multiple_beams_cap_at_one_hit(self):
        # Multiple adjacent beams hit the exact same 0.1m cell at (1.05, 0.05).
        multi = jnp.full(181, 10.0, jnp.float32).at[89:92].set(1.0)
        g = og.OccupancyGrid.create(
            width=4.0, height=4.0, resolution=0.1,
            angle_min=-np.pi / 2, angle_max=np.pi / 2, num_beams=181,
            decay=0.70, hit_inc=0.45, occ_threshold=0.50,
        )
        s1 = g.from_scan(multi, 5.0, pose=[0.0, 0.0, 0.0], scan_id=1)
        self.assertFalse(bool(jnp.any(s1.occupied)))
        # Duplicate scan_id keeps state unchanged.
        s1_dup = s1.from_scan(self.clear, 5.0, pose=[0.0, 0.0, 0.0], scan_id=1)
        np.testing.assert_allclose(s1_dup.occ, s1.occ)

    def test_rolling_shift_preserves_world_location_without_warping(self):
        s1 = self.grid.from_scan(self.hit_1m, 5.0, pose=[0.0, 0.0, 0.0], scan_id=1)
        s2 = s1.from_scan(self.hit_1m, 5.0, pose=[0.0, 0.0, 0.0], scan_id=2)
        # Car translates/rotates diagonally across several cells; obstacle stays at (1.05, 0.05).
        s3 = s2.from_scan(self.clear, 5.0, pose=[0.35, -0.25, 0.4], scan_id=3)
        self.assertEqual(int(jnp.sum(s3.occupied)), 1)
        self.assertFalse(bool(s3.is_free(jnp.array([[1.05, 0.05]]))[0]))
        # Out-of-bounds query stays non-blocking (distance_cap).
        far = jnp.array([[50.0, 50.0]])
        self.assertAlmostEqual(float(s3.clearance(far)[0]), self.grid.spec.distance_cap, places=5)

    def test_separable_distance_matches_scipy_edt(self):
        occ = np.zeros(self.grid.spec.shape, dtype=bool)
        occ[0, 0] = True
        occ[15, 20] = True
        occ[39, 38] = True
        expected = np.minimum(
            distance_transform_edt(~occ) * self.grid.spec.resolution,
            self.grid.spec.distance_cap,
        ).astype(np.float32)
        actual = np.asarray(jax.jit(og.capped_distance, static_argnums=(1,))(
            jnp.asarray(occ), self.grid.spec))
        np.testing.assert_allclose(actual, expected, atol=1e-5)

    def test_size_grid_for_horizon_scales_with_max_speed_and_delay(self):
        base = {'width': 10.0, 'height': 10.0, 'resolution': 0.05}
        low = og.size_grid_for_horizon(base, MPPIConfig(MAX_SPEED=2.0, H=40, DT=0.05))
        self.assertEqual((low['width'], low['height']), (10.0, 10.0))

        fast = og.size_grid_for_horizon(base, MPPIConfig(MAX_SPEED=3.5, H=40, DT=0.05))
        self.assertAlmostEqual(fast['width'], 16.0)
        self.assertAlmostEqual(fast['height'], 16.0)

        delayed = og.size_grid_for_horizon(
            base, MPPIConfig(MAX_SPEED=3.5, H=40, DT=0.05, STEERING_DELAY_S=0.18))
        self.assertAlmostEqual(delayed['width'], 17.26)
        self.assertAlmostEqual(delayed['height'], 17.26)

        larger = og.size_grid_for_horizon(
            {'width': 24.0, 'height': 12.0}, MPPIConfig(MAX_SPEED=3.5, H=40, DT=0.05))
        self.assertEqual(larger['width'], 24.0)
        self.assertAlmostEqual(larger['height'], 16.0)

        with self.assertRaises(ValueError):
            og.size_grid_for_horizon({'width': 0.0, 'height': 10.0}, MPPIConfig())


if __name__ == '__main__':
    unittest.main()
