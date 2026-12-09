"""ROS smoke test; run after colcon build/source in a ROS environment."""
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    import rclpy
    from rclpy.node import Node
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.parameter import Parameter
    from hybrid_mppi.msg import WaypointCourse
    from lap_adapter_node import LapAdapterNode
    from lap_adapter_transport import ControllerLapLink
    ROS_AVAILABLE = True
except ImportError:
    ROS_AVAILABLE = False


@unittest.skipUnless(ROS_AVAILABLE, 'Requires ROS and built hybrid_mppi messages')
class LapAdapterRosTest(unittest.TestCase):
    def test_initial_profile_and_reset_are_acknowledged(self):
        rclpy.init()
        controller = Node('lap_transport_smoke')
        controller.declare_parameter('path_frame', 'map')
        angle = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        controller.waypoints = np.column_stack((3 * np.cos(angle), 3 * np.sin(angle),
                                               angle, np.full(24, 2.)))
        controller.config = SimpleNamespace(MIN_SPEED=0., MAX_SPEED=3., MIN_ACCEL=-3.,
                                           MAX_ACCEL=3., MIN_STEER=-.35, MAX_STEER=.35)
        controller._apply_course_waypoints = lambda rows: setattr(controller, 'waypoints', rows)
        link = ControllerLapLink(controller)
        adapter = None
        executor = SingleThreadedExecutor()
        try:
            adapter = LapAdapterNode(parameter_overrides=[
                Parameter('lap_adapt_enabled', value=True),
                Parameter('lap_adapt_auto_update', value=False),
            ])
            executor.add_node(controller)
            executor.add_node(adapter)
            deadline = time.monotonic() + 10.
            while time.monotonic() < deadline:
                executor.spin_once(timeout_sec=.05)
                if link.active.revision == 1 and adapter.pending is None:
                    break
            self.assertEqual(link.active.revision, 1)
            self.assertIsNone(adapter.pending)
            self.assertEqual(len(link.active.waypoints) % 4, 0)
            from std_srvs.srv import Trigger
            response = adapter._reset(Trigger.Request(), Trigger.Response())
            self.assertTrue(response.success)
            deadline = time.monotonic() + 5.
            while time.monotonic() < deadline:
                executor.spin_once(timeout_sec=.05)
                if link.active.revision == 2 and adapter.pending is None:
                    break
            self.assertEqual(link.active.revision, 2)
            self.assertIsNone(adapter.pending)
        finally:
            executor.shutdown()
            if adapter is not None:
                adapter.destroy_node()
            controller.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    unittest.main()
