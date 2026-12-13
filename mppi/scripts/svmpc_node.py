#!/usr/bin/env python3
"""ROS host for svmpc.py: odom and scan in, drive out, waypoints as the reference.

Every SVMPCConfig field is also a ROS parameter (lowercase name, e.g. max_speed, u_std).
Vehicle and simulator values go in a params file; the track is chosen per run, so the
same code and file drive any map:

    python3 svmpc_node.py --ros-args --params-file config/svmpc_sim.yaml -p track:=levine
"""
from dataclasses import fields, replace
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from rcl_interfaces.msg import ParameterDescriptor
from std_msgs.msg import Bool

import svmpc


def load_waypoints(path):
    """(N, 4) [x, y, yaw, v] from a csv with a header row: [x, y, yaw, v] or [x, y, v]
    (yaw then toward the next point of the closed track)."""
    w = np.loadtxt(path, delimiter=',', skiprows=1, dtype=np.float64, ndmin=2)
    if w.shape[1] == 4:
        return w
    if w.shape[1] != 3:
        raise ValueError(f'{path}: need columns x, y, yaw, v or x, y, v')
    d = np.roll(w[:, :2], -1, axis=0) - w[:, :2]
    return np.column_stack((w[:, :2], np.arctan2(d[:, 1], d[:, 0]), w[:, 2]))


def waypoint_path(track, waypoints_dir):
    """track: a csv name in waypoints_dir, with or without .csv, or a path."""
    name = track if track.endswith('.csv') else track + '.csv'
    return os.path.join(waypoints_dir, name)  # an absolute track path wins


def odom_state(msg):
    """[x, y, yaw, v] from Odometry; v is negative when reversing."""
    p, q, v = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist.linear
    yaw = np.arctan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    return np.array([p.x, p.y, yaw, np.copysign(np.hypot(v.x, v.y), v.x)])


FAR = 1e4  # [m] padding for unused scan slots


def scan_points(msg, pose, lidar_offset, stride, max_range):
    """Scan hits in the world frame, a fixed (len(ranges) // stride, 2) array:
    every stride-th beam, invalid or far beams moved FAR away."""
    r = np.asarray(msg.ranges, dtype=np.float64)
    angles = msg.angle_min + msg.angle_increment * np.arange(len(r))
    r, angles = r[::stride], angles[::stride]
    valid = np.isfinite(r) & (r > msg.range_min) & (r < min(msg.range_max, max_range))
    x, y, yaw = pose
    lx, ly = x + lidar_offset * np.cos(yaw), y + lidar_offset * np.sin(yaw)
    px = np.where(valid, lx + r * np.cos(yaw + angles), FAR)
    py = np.where(valid, ly + r * np.sin(yaw + angles), FAR)
    return np.column_stack((px, py)).astype(np.float32)


def build_reference(x0, waypoints, cfg):
    """Time-indexed reference (H+1, NX): from the nearest waypoint, advance by the
    waypoint speed (capped, ramped from v0 with MAX_ACCEL) each DT."""
    xy = waypoints[:, :2]
    step_len = np.hypot(*(np.roll(xy, -1, 0) - xy).T)
    s_cum = np.r_[0.0, np.cumsum(step_len)]
    lap = s_cum[-1]
    i0 = int(np.argmin(np.hypot(*(xy - x0[:2]).T)))
    s, v = s_cum[i0], min(waypoints[i0, 3], cfg.MAX_SPEED)
    v0 = max(x0[3], 0.0)  # reversing: ramp from standstill, never run the reference back
    s_list, v_list = [s], [min(v, v0)]
    for k in range(1, cfg.H + 1):
        s += v_list[-1] * cfg.DT
        idx = np.searchsorted(s_cum, s % lap, side='right') - 1
        v = min(waypoints[idx % len(xy), 3], cfg.MAX_SPEED, v0 + cfg.MAX_ACCEL * k * cfg.DT)
        s_list.append(s)
        v_list.append(v)
    s = np.array(s_list) % lap
    ext = np.vstack((xy, xy[:1]))
    x = np.interp(s, s_cum, ext[:, 0])
    y = np.interp(s, s_cum, ext[:, 1])
    idx = np.clip(np.searchsorted(s_cum, s, side='right') - 1, 0, len(xy) - 1)
    yaw = waypoints[idx, 2]
    yaw = x0[2] + np.arctan2(np.sin(yaw - x0[2]), np.cos(yaw - x0[2]))  # near the car's yaw
    return np.column_stack((x, y, yaw, v_list)).astype(np.float32), i0


# The package's waypoints/ folder, next to scripts/ in the source tree.
WAYPOINTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'waypoints')


def config_from_parameters(node):
    """SVMPCConfig with every field declared as a ROS parameter (lowercase name);
    the dataclass default is the parameter default."""
    defaults = svmpc.SVMPCConfig()
    values = {}
    for f in fields(svmpc.SVMPCConfig):
        default = getattr(defaults, f.name)
        value = node.declare_parameter(
            f.name.lower(), list(default) if isinstance(default, tuple) else default).value
        values[f.name] = tuple(value) if isinstance(default, tuple) else type(default)(value)
    return replace(defaults, **values)


class SVMPCNode(Node):
    def __init__(self):
        super().__init__('svmpc_node')
        self.declare_parameter('track', '', ParameterDescriptor(
            description='waypoint csv: a name in waypoints_dir (.csv optional) or a path'))
        self.declare_parameter('waypoints_dir', WAYPOINTS_DIR)
        self.declare_parameter('odom_topic', '/odom')
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('drive_topic', '/drive')
        self.declare_parameter('collision_topic', '')  # simulator's flag, for the log; '' = none
        self.declare_parameter('speed_lead_time', 0.0)  # [s] speed setpoint = v + a * lead
        self.declare_parameter('lidar_offset', 0.0)  # [m] LiDAR ahead of the odom frame
        self.declare_parameter('scan_stride', 1)  # use every n-th beam
        self.declare_parameter('scan_max_range', float('inf'))  # [m] farther hits are ignored
        self.declare_parameter('seed', 0)  # sampling RNG
        self.declare_parameter('log_period', 2.0)  # [s]
        gp = lambda n: self.get_parameter(n).value

        if not gp('track'):
            raise ValueError('set the track parameter, e.g. -p track:=levine')
        self.cfg = config_from_parameters(self)
        self.waypoints = load_waypoints(waypoint_path(gp('track'), gp('waypoints_dir')))
        self.lead = float(gp('speed_lead_time'))
        self.x = None
        self.points = None
        self.lidar_offset = float(gp('lidar_offset'))
        self.scan_stride = int(gp('scan_stride'))
        self.scan_max_range = float(gp('scan_max_range'))
        self.seed = int(gp('seed'))
        self.state = None
        self.times, self.lat_errs = [], []
        self.start_idx, self.last_idx, self.laps = None, None, 0
        self.collisions, self.colliding = 0, False

        self.create_subscription(Odometry, gp('odom_topic'), self.odom_cb, 10)
        self.create_subscription(LaserScan, gp('scan_topic'), self.scan_cb, 10)
        if gp('collision_topic'):
            self.create_subscription(Bool, gp('collision_topic'), self.collision_cb, 10)
        self.drive_pub = self.create_publisher(AckermannDriveStamped, gp('drive_topic'), 10)
        self.create_timer(self.cfg.DT, self.control_cb)
        self.create_timer(float(gp('log_period')), self.log_cb)
        self.get_logger().info(f'SVMPC on {gp("track")}: {len(self.waypoints)} waypoints, {self.cfg}')

    def odom_cb(self, msg):
        self.x = odom_state(msg)

    def scan_cb(self, msg):
        if self.x is not None:
            self.points = scan_points(msg, self.x[:3], self.lidar_offset,
                                      self.scan_stride, self.scan_max_range)

    def collision_cb(self, msg):
        if msg.data and not self.colliding and self.x is not None:
            self.collisions += 1
            self.get_logger().warn(f'collision #{self.collisions} at '
                                   f'({self.x[0]:.2f}, {self.x[1]:.2f}), v={self.x[3]:.2f}')
        self.colliding = msg.data

    def control_cb(self):
        if self.x is None or self.points is None:
            return
        x0 = self.x.copy()
        ref, i0 = build_reference(x0, self.waypoints, self.cfg)
        x0j, refj = jnp.asarray(x0, jnp.float32), jnp.asarray(ref)
        if self.state is None:
            self.state = svmpc.init_state(jax.random.PRNGKey(self.seed), x0j, refj, self.cfg)
            self.start_idx = self.last_idx = i0
        t0 = time.perf_counter()
        result = svmpc.svmpc_step(self.state, x0j, refj, jnp.asarray(self.points), self.cfg)
        accel, steer = np.asarray(result.action)
        self.times.append(time.perf_counter() - t0)
        self.state = result.state

        msg = AckermannDriveStamped()
        msg.drive.speed = float(np.clip(x0[3] + accel * self.lead, self.cfg.MIN_SPEED, self.cfg.MAX_SPEED))
        msg.drive.steering_angle = float(steer)
        self.drive_pub.publish(msg)
        self.track_progress(x0, i0)

    def track_progress(self, x0, i0):
        """Lateral error to the nearest waypoint and lap count."""
        wx, wy, wyaw = self.waypoints[i0, :3]
        self.lat_errs.append(abs(-np.sin(wyaw) * (x0[0] - wx) + np.cos(wyaw) * (x0[1] - wy)))
        n = len(self.waypoints)
        if self.last_idx > 0.9 * n and i0 < 0.1 * n:
            self.laps += 1
        elif self.last_idx < 0.1 * n and i0 > 0.9 * n:  # reversed back over the line
            self.laps -= 1
        self.last_idx = i0

    def log_cb(self):
        if not self.times:
            return
        t = np.array(self.times[1:] or self.times) * 1e3
        e = np.array(self.lat_errs)
        self.get_logger().info(
            f'v={self.x[3]:.2f} wp={self.last_idx} laps={self.laps} hits={self.collisions} '
            f'|lat| mean={e.mean():.3f} max={e.max():.3f} m, step {t.mean():.1f}/{t.max():.1f} ms')
        self.times, self.lat_errs = self.times[-1:], []

    def stop(self):
        if not rclpy.ok():  # Ctrl-C already shut the context down
            return
        msg = AckermannDriveStamped()
        for _ in range(3):
            self.drive_pub.publish(msg)


def main():
    rclpy.init()
    node = SVMPCNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
