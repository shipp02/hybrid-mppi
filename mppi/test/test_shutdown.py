"""Stop-on-shutdown: the node leaves the car stopped, no ROS graph needed."""
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np

from test_control_step import controller as c


class Drive:
    """Stand-in for AckermannDriveStamped; the test loader strips ROS imports."""

    def __init__(self):
        self.header = types.SimpleNamespace(stamp=None)
        self.drive = types.SimpleNamespace(speed=None, steering_angle=None)


class StopOnShutdownTest(unittest.TestCase):
    def setUp(self):
        import signal
        for name, value in (('rclpy', Mock()), ('signal', signal), ('AckermannDriveStamped', Drive),
                            ('SignalHandlerOptions', types.SimpleNamespace(NO='NO')),
                            ('ExternalShutdownException', type('ExternalShutdown', (Exception,), {}))):
            patcher = patch.object(c, name, value, create=True)
            patcher.start()
            self.addCleanup(patcher.stop)

    def make_node(self):
        node = object.__new__(c.MPPI)
        node.config = c.MPPIConfig()
        node.drive_publisher = Mock()
        node.get_clock = Mock()
        node._last_tracker_action = node._last_drive_command = None
        return node

    def test_stop_vehicle_publishes_zero_commands(self):
        node = self.make_node()
        with patch.object(c.rclpy, 'ok', return_value=True):
            node.stop_vehicle(repeats=3)
        sent = [call.args[0].drive for call in node.drive_publisher.publish.call_args_list]
        self.assertEqual(len(sent), 3)
        self.assertTrue(all(d.speed == 0.0 and d.steering_angle == 0.0 for d in sent))

    def moving_node(self, speed=3., age=.02):
        node = self.make_node()
        node._last_drive_command = np.array([.23, 3.])
        node._latest_odom = np.array([0., 0., 0., speed])
        node._latest_odom_mono = 10. - age
        return node

    def test_braking_holds_published_steering_and_preserves_tracker_memory(self):
        for speed in (3., -2.):
            with self.subTest(speed=speed), patch.object(c.time, 'monotonic', return_value=10.):
                node = self.moving_node(speed)
                node._last_tracker_action = np.array([1., -.1])  # not necessarily last published command
                node._publish_stop(Mock())
                node._publish_stop(Mock())
                for call in node.drive_publisher.publish.call_args_list:
                    self.assertEqual(call.args[0].drive.speed, 0.)
                    self.assertEqual(call.args[0].drive.steering_angle, .23)
                np.testing.assert_array_equal(node._last_drive_command, [.23, 0.])
                np.testing.assert_array_equal(node._last_tracker_action, [0., .23])
                self.assertEqual(node._last_tracker_action_mono, 10.)

    def test_centers_only_after_fresh_standstill(self):
        with patch.object(c.time, 'monotonic', return_value=10.):
            node = self.moving_node()
            node._publish_stop(Mock())
            node._latest_odom[3] = .05
            node._publish_stop(Mock())
            sent = node.drive_publisher.publish.call_args.args[0].drive
            self.assertEqual(sent.speed, 0.)
            self.assertEqual(sent.steering_angle, 0.)
            np.testing.assert_array_equal(node._last_tracker_action, [0., 0.])

    def test_unknown_stale_or_nonfinite_speed_does_not_release_steering(self):
        for speed, age in ((0., 1.), (np.nan, .02), (np.inf, .02), (0., -.1)):
            with self.subTest(speed=speed, age=age), patch.object(c.time, 'monotonic', return_value=10.):
                node = self.moving_node(speed, age)
                self.assertEqual(node._stop_steering(), .23)
        node = self.moving_node()
        node._latest_odom = None
        self.assertEqual(node._stop_steering(), .23)
        node._latest_odom = np.zeros(4)
        node._latest_odom_mono = None
        self.assertEqual(node._stop_steering(), .23)

    def test_stop_steering_remains_bounded_and_finite(self):
        node = self.moving_node()
        node._latest_odom = None
        node._last_drive_command[0] = 1.
        self.assertEqual(node._stop_steering(), node.config.MAX_STEER)
        node._last_drive_command[0] = np.nan
        self.assertEqual(node._stop_steering(), 0.)

    def test_stop_records_held_steering_in_delay_history(self):
        with patch.object(c.time, 'monotonic', return_value=10.):
            node = self.moving_node()
            node.config = c.replace(node.config, STEERING_DELAY_S=.15)
            node.get_clock().now.return_value.nanoseconds = 123
            node._steering_history = Mock()
            node._publish_stop(Mock())
            node._steering_history.record.assert_called_once_with(123, .23)

    def test_shutdown_while_moving_keeps_braking_steering(self):
        with patch.object(c.time, 'monotonic', return_value=10.), \
                patch.object(c.rclpy, 'ok', return_value=True), patch.object(c.time, 'sleep'):
            node = self.moving_node()
            node.stop_vehicle(repeats=3)
            sent = [call.args[0].drive for call in node.drive_publisher.publish.call_args_list]
            self.assertTrue(all(d.speed == 0. and d.steering_angle == .23 for d in sent))

    def test_stop_release_threshold_is_configurable_and_validated(self):
        for value in (-.01, np.nan, np.inf):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'stop_steer_release_speed'):
                c.MPPIConfig(STOP_STEER_RELEASE_SPEED=value)
        with patch.object(c.time, 'monotonic', return_value=10.):
            node = self.moving_node(speed=.15)
            self.assertEqual(node._stop_steering(), .23)
            node.config = c.replace(node.config, STOP_STEER_RELEASE_SPEED=.2)
            self.assertEqual(node._stop_steering(), 0.)

    def test_stop_vehicle_skips_after_shutdown(self):
        node = self.make_node()
        with patch.object(c.rclpy, 'ok', return_value=False):
            node.stop_vehicle()
        node.drive_publisher.publish.assert_not_called()

    def test_main_stops_vehicle_before_shutdown(self):
        node = Mock()
        order = []
        node.stop_vehicle.side_effect = lambda: order.append('stop')
        node.destroy_node.side_effect = lambda: order.append('destroy')
        with patch.object(c, 'MPPI', return_value=node), \
                patch.object(c.rclpy, 'init') as init, \
                patch.object(c.rclpy, 'spin', side_effect=KeyboardInterrupt), \
                patch.object(c.rclpy, 'try_shutdown', side_effect=lambda: order.append('shutdown')), \
                patch.object(c.signal, 'signal') as handlers:
            c.main()
        self.assertEqual(order, ['stop', 'destroy', 'shutdown'])
        self.assertEqual(init.call_args.kwargs['signal_handler_options'],
                         c.SignalHandlerOptions.NO)
        self.assertEqual({call.args[0] for call in handlers.call_args_list},
                         {c.signal.SIGINT, c.signal.SIGTERM})


if __name__ == '__main__':
    unittest.main()
