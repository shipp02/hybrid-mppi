"""Speed and latency metric helpers, runnable without ROS."""
import math
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_control_step import controller  # noqa: E402


class MetricsTest(unittest.TestCase):
    def test_route_speed_uses_nearest_waypoint(self):
        waypoints = np.array([[0., 0., 0., 1.0], [1., 0., 0., 2.0], [2., 0., 0., 3.0]])
        self.assertEqual(controller.route_speed_at(waypoints, 1.2, 0.3), 2.0)
        self.assertEqual(controller.route_speed_at(waypoints, -5., 0.), 1.0)

    def test_one_side_counter_accumulates_once_per_tick(self):
        node = Mock()
        node.create_publisher.side_effect = lambda *args: Mock()
        with patch.object(controller, 'Float32', types.SimpleNamespace, create=True):
            metrics = controller.ControlMetricsPublisher(node)
            self.assertEqual(metrics._counts, {'one_side': 0})
            for event in (True, False, True, False):
                metrics.publish({'compute_ms': 2.}, one_side=jnp.bool_(event))
            self.assertEqual(metrics._counts, {'one_side': 2})
            metrics._publishers['one_side'].publish.assert_any_call(types.SimpleNamespace(data=2.))

    def test_callback_forwards_one_side_flag(self):
        result = types.SimpleNamespace()
        node = object.__new__(controller.MPPI)
        node.get_clock = Mock()
        node._prepare_control_observation = Mock(return_value=Mock())
        node.control_state = node.course = node.grid = node.config = Mock()
        node.publish_selected_paths_enabled = node.publish_top_paths_enabled = False
        node._publish_control_result = Mock()
        node._publish_metrics = Mock()
        node._log_control_stats = Mock()
        with patch.object(controller, 'pack_observation'), patch.object(
                controller, 'packed_control_step',
                return_value=(result, np.array([0.5, 0.1, 1.0], np.float32))):
            node.control_callback()
        node._publish_metrics.assert_called_once()
        self.assertIs(node._publish_metrics.call_args.args[-1], True)

    def test_stamp_age(self):
        stamp = types.SimpleNamespace(sec=10, nanosec=500_000_000)
        self.assertAlmostEqual(controller.stamp_age_ms(10_520_000_000, stamp), 20.0)
        self.assertTrue(math.isnan(controller.stamp_age_ms(1, None)))


if __name__ == '__main__':
    unittest.main()
