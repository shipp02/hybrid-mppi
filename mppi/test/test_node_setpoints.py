"""Scan-derived grid geometry, no ROS needed."""
import unittest

import numpy as np

from test_control_step import controller as c


class ScanGeometryTest(unittest.TestCase):
    def test_grid_follows_scan_layout(self):
        geometry = dict(num_beams=819, angle_min=-2.356, angle_max=2.356)
        grid = c.og.OccupancyGrid.create(width=3., height=7., resolution=0.05,
                                         inflation_radius=0.15, distance_cap=0.25, **geometry)
        self.assertEqual(grid.spec.num_beams, 819)
        updated = grid.from_scan(np.full(819, 5., np.float32))
        self.assertEqual(updated.occ.shape, grid.spec.shape)


if __name__ == '__main__':
    unittest.main()
