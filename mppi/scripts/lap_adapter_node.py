#!/usr/bin/env python3
"""Lap recording and adaptation in a separate ROS process, never the drive callback."""
from copy import deepcopy
from dataclasses import fields, replace
from pathlib import Path
import uuid

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from sensor_msgs.msg import LaserScan
from std_srvs.srv import SetBool, Trigger
from tf2_ros import Buffer, TransformListener

from hybrid_mppi.msg import LapTelemetry, WaypointCourse
from lap_adapter import LapAdapter, LapAdapterConfig, MapDistanceField
from lap_adapter_transport import (ACTIVE_TOPIC, UPDATE_TOPIC, TELEMETRY_TOPIC,
                                   course_qos, telemetry_qos, decode_waypoints, set_waypoints)
from lap_proposal_visualization import LapProposalVisualization
from map_obstacle_debug import MapObstacleDebug
from quintic_spline import fit_quintic_spline


class LapAdapterNode(Node):
    def __init__(self, **kwargs):
        super().__init__('lap_adapter', **kwargs)
        self.cfg = self._declare_config()
        self.declare_parameter('lap_adapt_max_sample_gap_s', 0.25)
        self.declare_parameter('lap_adapt_output_csv', '')
        self.declare_parameter('publish_occupancy_grid', False)
        self.max_sample_gap = float(self.get_parameter('lap_adapt_max_sample_gap_s').value)
        if not np.isfinite(self.max_sample_gap) or self.max_sample_gap <= 0:
            raise ValueError('lap_adapt_max_sample_gap_s must be positive and finite')
        self.adapter = None
        self.active = None
        self.pending = None
        self.last_sequence = None
        self.last_stamp = None
        self.map_generation = -1
        self.unmapped_stamp = None
        self.preview = None
        self._create_transport()
        self._create_services()
        if self.cfg.enabled:
            self._create_perception()
        self.retry_timer = self.create_timer(1.0, self._retry_update)

    def _declare_config(self):
        values = {}
        for field in fields(LapAdapterConfig):
            name = 'lap_adapt_' + field.name
            self.declare_parameter(name, field.default)
            values[field.name] = self.get_parameter(name).value
        return LapAdapterConfig(**values)

    def _create_transport(self):
        self.publisher = self.create_publisher(WaypointCourse, UPDATE_TOPIC, course_qos())
        self.course_subscription = self.create_subscription(
            WaypointCourse, ACTIVE_TOPIC, self._active_course, course_qos())
        self.telemetry_subscription = self.create_subscription(
            LapTelemetry, TELEMETRY_TOPIC, self._telemetry, telemetry_qos())

    def _create_services(self):
        self._lap_services = [
            self.create_service(Trigger, '/mppi/lap_adapter/apply_update', self._apply),
            self.create_service(Trigger, '/mppi/lap_adapter/rollback', self._rollback),
            self.create_service(Trigger, '/mppi/lap_adapter/reset', self._reset),
            self.create_service(SetBool, '/mppi/lap_adapter/set_auto_update', self._auto),
        ]

    def _create_perception(self):
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.map_obstacles = MapObstacleDebug(
            self, publish_markers=self.get_parameter('publish_occupancy_grid').value)
        self.scan_subscription = self.create_subscription(
            LaserScan, '/scan', self.map_obstacles.observe, 1)

    def _active_course(self, message):
        if not self.cfg.enabled:
            return
        try:
            rows = decode_waypoints(message)
            if self.active is None or message.session_id != self.active.session_id:
                self._initialize_course(message, rows)
            elif self.pending is not None and message.update_id == self.pending.update_id:
                self._acknowledge_course(message, rows)
            elif message.revision > self.active.revision:
                self.get_logger().warning('External course activation; restarting lap history')
                self._initialize_course(message, rows)
        except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
            self.get_logger().error(f'Invalid active lap course: {exc}')

    def _initialize_course(self, message, rows):
        limits = np.array([message.min_speed, message.max_speed, message.min_accel,
                           message.max_accel, message.max_steer])
        if (not np.isfinite(limits).all() or message.min_speed < 0
                or message.max_speed <= message.min_speed or message.min_accel >= 0
                or message.max_accel <= 0 or message.max_steer <= 0):
            raise ValueError('Invalid controller limits')
        baseline = deepcopy(message)
        baseline.waypoints = message.base_waypoints or message.waypoints
        base_rows = decode_waypoints(baseline)
        adapter = LapAdapter(base_rows, self.cfg, max_speed=message.max_speed,
                             min_speed=message.min_speed, max_accel=message.max_accel,
                             min_accel=message.min_accel)
        if message.revision:
            self._restore_active_rows(adapter, message, rows)
        self.adapter = adapter
        self.active, self.pending = deepcopy(message), None
        self.map_generation, self.unmapped_stamp = -1, None
        self._reset_continuity()
        if self.preview is None:
            self.preview = LapProposalVisualization(self, self.adapter, message.header.frame_id)
        else:
            self.preview.adapter = self.adapter
            self.preview.frame = message.header.frame_id
        if message.revision == 0:
            # Initial speed budget also goes through controller validation/acknowledgment.
            self._queue_course()
        else:
            self._save_csv(rows)
        self.get_logger().info('Lap adapter connected; state/history restart with this process')

    @staticmethod
    def _restore_active_rows(adapter, message, rows):
        if len(rows) != len(adapter.current_alat):
            raise ValueError('Active and original route waypoint counts differ')
        budgets = np.asarray(message.lateral_accel, dtype=float)
        if budgets.size:
            if (budgets.shape != (len(rows),) or not np.isfinite(budgets).all()
                    or np.any(budgets <= 0)):
                raise ValueError('Invalid active lateral acceleration budgets')
            adapter.current_alat = budgets.copy()
        adapter.current_waypoints = rows.astype(np.float32)
        adapter.current_spline = fit_quintic_spline(rows)
        adapter.history[-1] = replace(adapter.history[-1],
                                      waypoints=adapter.current_waypoints.copy(),
                                      alat=adapter.current_alat.copy())
        adapter.discard_partial_lap()

    def _acknowledge_course(self, message, rows):
        if (message.revision != self.pending.revision
                or message.header.frame_id != self.pending.header.frame_id
                or not np.allclose(rows, decode_waypoints(self.pending), rtol=0, atol=1e-6)):
            raise ValueError('Controller acknowledgment differs from requested course')
        self.active, self.pending = deepcopy(message), None
        self.adapter.discard_partial_lap()
        self._reset_continuity()
        self._save_csv(rows)
        self.get_logger().info(f'Controller activated lap course revision {message.revision}')

    def _reset_continuity(self):
        self.last_sequence = None
        self.last_stamp = None

    def _queue_course(self):
        message = deepcopy(self.active)
        message.header.stamp = self.get_clock().now().to_msg()
        message.revision += 1
        message.update_id = uuid.uuid4().hex
        set_waypoints(message, self.adapter.current_waypoints)
        message.lateral_accel = self.adapter.current_alat.astype(float).tolist()
        self.pending = message
        self.publisher.publish(message)

    def _retry_update(self):
        if self.pending is not None:
            self.publisher.publish(self.pending)
            self.get_logger().warning(
                'Waiting for controller course acknowledgment; lap recording paused',
                throttle_duration_sec=5.0)

    def _telemetry(self, message):
        if self.adapter is None or self.pending is not None:
            return
        if (message.session_id != self.active.session_id
                or message.course_revision != self.active.revision
                or message.header.frame_id != self.active.header.frame_id):
            return
        stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
        if not self._accept_sample(message, stamp):
            return
        self._refresh_map_observations()
        proposal = self.adapter.record_step(
            stamp, (message.x, message.y), message.speed, message.steering,
            self.active.max_steer, min_clearance=message.min_clearance,
            emergency=message.emergency)
        if proposal is not None:
            self._handle_proposal(proposal)

    def _accept_sample(self, message, stamp):
        values = [message.x, message.y, message.speed, message.steering, stamp]
        if not np.isfinite(values).all() or np.isnan(message.min_clearance):
            self.adapter.discard_partial_lap()
            self._reset_continuity()
            return False
        if self.last_stamp is not None:
            if (message.sequence != self.last_sequence + 1
                    or not 0 < stamp - self.last_stamp <= self.max_sample_gap):
                self.adapter.discard_partial_lap()
                self.get_logger().warning('Telemetry gap; discarded partial lap', throttle_duration_sec=2.0)
        self.last_sequence, self.last_stamp = message.sequence, stamp
        return True

    def _refresh_map_observations(self):
        perception = self.map_obstacles
        if perception.frame != self.active.header.frame_id:
            self.adapter.map_field = None
            return
        if perception.generation != self.map_generation:
            self.adapter.map_field = (MapDistanceField.from_map_matcher(perception.matcher)
                                      if perception.matcher is not None else None)
            self.map_generation = perception.generation
        stamp = perception.last_unmapped_stamp_ns
        if stamp is None or stamp == self.unmapped_stamp:
            return
        self.unmapped_stamp = stamp
        age = (self.get_clock().now().nanoseconds - stamp) * 1e-9
        if 0 <= age <= perception.max_age:
            self.adapter.telemetry.mark_unmapped(
                self.adapter.current_waypoints[:, :2], perception.last_unmapped_points,
                self.adapter.cfg.unmapped_freeze_radius)

    def _handle_proposal(self, proposal):
        summary = proposal.summary
        self.get_logger().info(
            f'Lap {summary.lap_index}: {summary.lap_time_s:.2f}s, '
            f'clean={summary.clean_bins}, struggle={summary.struggling_bins}, '
            f'unmapped={summary.unmapped_bins}, rolled_back={proposal.rolled_back}')
        if proposal.rolled_back or self.adapter.cfg.auto_update:
            self._queue_course()

    def _change_course(self, operation, response):
        if self.adapter is None or self.pending is not None:
            response.success = False
            response.message = 'Adapter not ready or waiting for controller acknowledgment'
            return response
        try:
            operation()
            self._queue_course()
        except ValueError as exc:
            response.success = False
            response.message = str(exc)
            return response
        response.success = True
        response.message = 'Course update queued; activation awaits controller acknowledgment'
        return response

    def _apply(self, request, response):
        return self._change_course(lambda: self.adapter.apply_pending(), response)

    def _rollback(self, request, response):
        return self._change_course(lambda: self.adapter.rollback(), response)

    def _reset(self, request, response):
        return self._change_course(lambda: self.adapter.reset(), response)

    def _auto(self, request, response):
        self.cfg = replace(self.cfg, auto_update=bool(request.data))
        if self.adapter is not None:
            self.adapter.cfg = self.cfg
        response.success = True
        response.message = f'lap_adapt_auto_update={self.cfg.auto_update}'
        return response

    def _save_csv(self, rows):
        filename = self.get_parameter('lap_adapt_output_csv').value
        if not filename:
            return
        path = Path(filename).expanduser()
        temporary = path.with_name(path.name + '.tmp')
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savetxt(temporary, rows, delimiter=',', header='x,y,yaw,v', comments='')
            temporary.replace(path)
        except OSError as exc:
            self.get_logger().error(f'Could not save activated course CSV: {exc}')


def main(args=None):
    rclpy.init(args=args)
    node = LapAdapterNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
