"""Versioned host-only ROS transport for lap telemetry and CSV-shaped courses."""
import uuid

import numpy as np


ACTIVE_TOPIC = '/mppi/lap_adapter/active_course'
UPDATE_TOPIC = '/mppi/lap_adapter/waypoints'
TELEMETRY_TOPIC = '/mppi/lap_adapter/telemetry'


def course_qos():
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
    return QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                      reliability=ReliabilityPolicy.RELIABLE)


def telemetry_qos():
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    return QoSProfile(depth=32, reliability=ReliabilityPolicy.BEST_EFFORT)


def decode_waypoints(message):
    """Validate the wire representation before constructing any controller course."""
    data = np.asarray(message.waypoints, dtype=np.float64)
    if data.ndim != 1 or data.size % 4 or data.size < 24:
        raise ValueError('Waypoints must contain at least six x,y,yaw,v rows')
    rows = data.reshape(-1, 4)
    if not np.isfinite(rows).all():
        raise ValueError('Waypoints must be finite')
    if np.any(rows[:, 3] < 0):
        raise ValueError('Waypoint speeds must be nonnegative')
    if not message.header.frame_id or not message.session_id:
        raise ValueError('Course frame and session must be set')
    return rows.copy()


def set_waypoints(message, rows):
    """Serialize exactly the same column order as x,y,yaw,v CSV files."""
    message.waypoints = np.asarray(rows, dtype=np.float64).reshape(-1).tolist()
    return message


def matches_update(active, update):
    return (update.session_id == active.session_id
            and update.header.frame_id == active.header.frame_id
            and update.revision == active.revision + 1
            and bool(update.update_id))


class ControllerLapLink:
    """Keep controller work limited to small publications and approved route installs."""

    def __init__(self, node):
        from hybrid_mppi.msg import LapTelemetry, WaypointCourse
        self.node = node
        self.telemetry_type = LapTelemetry
        self.sequence = 0
        self.active = WaypointCourse()
        self.active.header.frame_id = node.get_parameter('path_frame').value
        self.active.session_id = uuid.uuid4().hex
        self.active.min_speed = float(node.config.MIN_SPEED)
        self.active.max_speed = float(node.config.MAX_SPEED)
        self.active.min_accel = float(node.config.MIN_ACCEL)
        self.active.max_accel = float(node.config.MAX_ACCEL)
        self.active.max_steer = float(max(abs(node.config.MIN_STEER), abs(node.config.MAX_STEER)))
        set_waypoints(self.active, node.waypoints)
        self.active.base_waypoints = list(self.active.waypoints)
        self.active_publisher = node.create_publisher(WaypointCourse, ACTIVE_TOPIC, course_qos())
        self.telemetry_publisher = node.create_publisher(LapTelemetry, TELEMETRY_TOPIC, telemetry_qos())
        self.subscription = node.create_subscription(WaypointCourse, UPDATE_TOPIC,
                                                     self._receive_update, course_qos())
        self.publish_active()

    def publish_active(self):
        self.active.header.stamp = self.node.get_clock().now().to_msg()
        self.active_publisher.publish(self.active)

    def _receive_update(self, message):
        if not matches_update(self.active, message):
            if (message.session_id == self.active.session_id
                    and message.update_id == self.active.update_id):
                self.publish_active()
            return
        try:
            rows = decode_waypoints(message)
            baseline = np.asarray(self.active.base_waypoints, dtype=float).reshape(-1, 4)
            expected_count = len(baseline)
            if np.allclose(baseline[0, :2], baseline[-1, :2]):
                expected_count -= 1
            if len(rows) != expected_count:
                raise ValueError('Lap updates must preserve the number of route waypoints')
            if (np.any(rows[:, 3] > self.active.max_speed + 1e-6)
                    or np.any(rows[:, 3] < self.active.min_speed - 1e-6)):
                raise ValueError('Waypoint speeds exceed controller limits')
            budgets = np.asarray(message.lateral_accel, dtype=float)
            if budgets.size and (budgets.shape != (len(rows),)
                                 or not np.isfinite(budgets).all() or np.any(budgets <= 0)):
                raise ValueError('Invalid lateral acceleration budgets')
            self.node._apply_course_waypoints(rows)
        except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
            self.node.get_logger().error(f'Rejected lap course: {exc}')
            return
        # Limits remain controller-owned; update only the approved route identity.
        set_waypoints(self.active, rows)
        self.active.revision = message.revision
        self.active.update_id = message.update_id
        self.active.lateral_accel = list(message.lateral_accel)
        self.publish_active()

    def record(self, observation, steering, now, min_clearance=np.inf, emergency=False):
        message = self.telemetry_type()
        self.sequence += 1
        message.header.stamp = now.to_msg()
        message.header.frame_id = self.active.header.frame_id
        message.session_id = self.active.session_id
        message.course_revision = self.active.revision
        message.sequence = self.sequence
        message.x, message.y = map(float, observation.x0[:2])
        message.speed = float(np.hypot(*observation.x0[3:5])
                              if self.node.config.DYNAMICS == 'dynamic' else observation.x0[3])
        message.steering = float(steering)
        message.min_clearance = float(min_clearance)
        message.emergency = bool(emergency)
        self.telemetry_publisher.publish(message)
