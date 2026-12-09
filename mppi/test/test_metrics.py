"""Speed and latency metric helpers, runnable without ROS."""
import math
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_control_step import controller  # noqa: E402


class MetricsTest(unittest.TestCase):
    def test_route_speed_uses_nearest_waypoint(self):
        waypoints = np.array([[0., 0., 0., 1.0], [1., 0., 0., 2.0], [2., 0., 0., 3.0]])
        self.assertEqual(controller.route_speed_at(waypoints, 1.2, 0.3), 2.0)
        self.assertEqual(controller.route_speed_at(waypoints, -5., 0.), 1.0)

    def test_host_metrics_publish_without_device_readback(self):
        node = Mock()
        node.create_publisher.side_effect = lambda *args: Mock()
        with patch.object(controller, 'Float32', types.SimpleNamespace, create=True), \
                patch.object(controller.jax, 'device_get', side_effect=AssertionError('Unexpected readback')):
            metrics = controller.ControlMetricsPublisher(node)
            self.assertEqual(len(metrics._publishers), 7)
            metrics.publish({'compute_ms': 2.})
            metrics._publishers['compute_ms'].publish.assert_called_once_with(
                types.SimpleNamespace(data=2.))

    def test_callback_publishes_host_metrics_in_direct_and_tracker_paths(self):
        result = types.SimpleNamespace()
        for tracker in (None, Mock()):
            node = object.__new__(controller.MPPI)
            node.get_clock = Mock()
            node._prepare_control_observation = Mock(return_value=Mock())
            node.tracker = tracker
            node.control_state = node.course = node.grid = node.config = Mock()
            node.publish_selected_paths_enabled = node.publish_top_paths_enabled = False
            node._publish_control_result = Mock()
            node._track_and_publish = Mock(return_value=result)
            node._publish_metrics = Mock()
            node._log_control_stats = Mock()
            with patch.object(controller, 'control_step', return_value=result), \
                    patch.object(controller, 'build_reference', return_value=Mock()):
                node.control_callback()
            node._publish_metrics.assert_called_once()
            self.assertEqual(len(node._publish_metrics.call_args.args), 3)

    def test_stamp_age(self):
        stamp = types.SimpleNamespace(sec=10, nanosec=500_000_000)
        self.assertAlmostEqual(controller.stamp_age_ms(10_520_000_000, stamp), 20.0)
        self.assertTrue(math.isnan(controller.stamp_age_ms(1, None)))


if __name__ == '__main__':
    unittest.main()
