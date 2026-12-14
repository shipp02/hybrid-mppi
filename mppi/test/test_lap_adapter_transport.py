"""Host transport, activation handshake and sample continuity without ROS/CUDA."""
import ast
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import uuid

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
from lap_adapter import LapAdapter, LapAdapterConfig  # noqa: E402
from lap_adapter_transport import (ControllerLapLink, decode_waypoints, matches_update,
                                   set_waypoints)  # noqa: E402
from quintic_spline import fit_quintic_spline  # noqa: E402


def route():
    angle = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    return np.column_stack((3 * np.cos(angle), 3 * np.sin(angle), angle + np.pi / 2,
                            np.full(24, 2.)))


def course():
    return set_waypoints(SimpleNamespace(
        header=SimpleNamespace(frame_id='map', stamp=SimpleNamespace(sec=0, nanosec=0)),
        session_id='controller-session', revision=0, update_id='',
        base_waypoints=route().reshape(-1).tolist(), lateral_accel=[],
        min_speed=0., max_speed=3., min_accel=-3., max_accel=3., max_steer=.35), route())


def load_node():
    path = SCRIPTS / 'lap_adapter_node.py'
    tree = ast.parse(path.read_text(), filename=str(path))
    tree.body = [item for item in tree.body if isinstance(item, ast.ClassDef)]
    node_base = type('RosNodeStub', (), {'services': property(lambda self: ())})
    namespace = dict(Node=node_base, np=np, deepcopy=deepcopy, replace=replace,
                     uuid=uuid, Path=Path, decode_waypoints=decode_waypoints,
                     set_waypoints=set_waypoints, LapAdapter=LapAdapter,
                     MapDistanceField=Mock(), fit_quintic_spline=fit_quintic_spline,
                     LapProposalVisualization=lambda *args: SimpleNamespace())
    exec(compile(tree, str(path), 'exec'), namespace)
    return namespace['LapAdapterNode']


LapNode = load_node()


class LapTransportTest(unittest.TestCase):
    def node(self):
        node = object.__new__(LapNode)
        node.cfg = LapAdapterConfig(enabled=True, auto_update=False, adapt_geometry=False)
        node.active = node.adapter = node.pending = node.preview = None
        node.max_sample_gap = .25
        node.publisher = Mock()
        node.get_logger = Mock()
        node.get_clock = Mock()
        node.get_clock.return_value.now.return_value.to_msg.return_value = SimpleNamespace(sec=0, nanosec=0)
        node._save_csv = Mock()
        return node

    def test_service_handles_do_not_shadow_ros_services_property(self):
        node = self.node()
        node.create_service = Mock(side_effect=lambda *args: Mock())
        with patch.dict(LapNode._create_services.__globals__, Trigger=object, SetBool=object):
            node._create_services()
        self.assertEqual(node.create_service.call_count, 4)
        self.assertEqual(len(node._lap_services), 4)
        self.assertEqual(node.services, ())

    def test_csv_column_order_and_validation(self):
        message = course()
        np.testing.assert_array_equal(decode_waypoints(message), route())
        for data in ([0.] * 23, [float('nan')] * 24, [0., 0., 0., -1.] * 6):
            message.waypoints = data
            with self.assertRaises(ValueError):
                decode_waypoints(message)

    def test_versions_reject_stale_and_other_sessions(self):
        active = course()
        update = deepcopy(active)
        update.revision, update.update_id = 1, 'update'
        self.assertTrue(matches_update(active, update))
        for field, value in [('revision', 0), ('revision', 2), ('session_id', 'old'),
                             ('update_id', ''), ('header', SimpleNamespace(frame_id='odom'))]:
            invalid = deepcopy(update)
            setattr(invalid, field, value)
            self.assertFalse(matches_update(active, invalid))

    def test_controller_validates_and_acknowledges_without_trusting_limits(self):
        link = object.__new__(ControllerLapLink)
        link.active, link.node, link.active_publisher = course(), Mock(), Mock()
        update = deepcopy(link.active)
        update.revision, update.update_id, update.max_speed = 1, 'update', 100.
        link._receive_update(update)
        link.node._apply_course_waypoints.assert_called_once()
        self.assertEqual(link.active.revision, 1)
        self.assertEqual(link.active.max_speed, 3.)
        link._receive_update(update)  # Retry acknowledged, not applied twice.
        link.node._apply_course_waypoints.assert_called_once()
        self.assertEqual(link.active_publisher.publish.call_count, 2)
        update.revision, update.update_id = 2, 'bad'
        update.waypoints[3] = 4.
        link._receive_update(update)
        self.assertEqual(link.active.revision, 1)
        link.node._apply_course_waypoints.assert_called_once()

    def test_initial_profile_waits_for_matching_controller_ack(self):
        node = self.node()
        initial = course()
        node._active_course(initial)
        self.assertEqual(node.active.revision, 0)
        self.assertEqual(node.pending.revision, 1)
        node._telemetry(Mock())  # No recording while activation is pending.
        node._active_course(initial)  # Repeated bootstrap must not replace pending request.
        self.assertEqual(node.pending.revision, 1)
        wrong = deepcopy(node.pending)
        wrong.waypoints[3] += .1
        node._active_course(wrong)
        self.assertIsNotNone(node.pending)
        accepted = deepcopy(node.pending)
        node._active_course(accepted)
        self.assertIsNone(node.pending)
        self.assertEqual(node.active.revision, 1)
        node._save_csv.assert_called_once()
        node.adapter.pending_proposal = Mock()
        response = node._reset(None, SimpleNamespace())
        self.assertTrue(response.success)
        self.assertEqual(node.pending.revision, 2)
        self.assertEqual(node.active.revision, 1)  # Queued != activated.

    def test_restart_adopts_active_course_without_unsolicited_reset(self):
        node = self.node()
        active = course()
        active.revision = 7
        active.lateral_accel = np.full(24, 2.5).tolist()
        node._active_course(active)
        self.assertIsNone(node.pending)
        np.testing.assert_allclose(node.adapter.current_waypoints, route(), atol=1e-6)
        np.testing.assert_array_equal(node.adapter.current_alat, np.full(24, 2.5))

    def test_gaps_discard_partial_lap(self):
        node = self.node()
        node.adapter = Mock()
        node._reset_continuity()
        message = SimpleNamespace(x=0., y=0., speed=1., steering=0.,
                                  min_clearance=np.inf, sequence=1)
        self.assertTrue(node._accept_sample(message, 1.))
        message.sequence = 2
        self.assertTrue(node._accept_sample(message, 1.02))
        node.adapter.discard_partial_lap.assert_not_called()
        message.sequence = 4
        node._accept_sample(message, 1.04)
        message.sequence = 5
        node._accept_sample(message, 2.)
        self.assertEqual(node.adapter.discard_partial_lap.call_count, 2)

    def test_unmapped_association_once_per_scan(self):
        node = self.node()
        node.active, node.adapter = course(), Mock()
        node.map_generation, node.unmapped_stamp = 0, None
        node.map_obstacles = SimpleNamespace(
            frame='map', generation=0, last_unmapped_stamp_ns=1_000_000_000,
            last_unmapped_points=np.array([[1., 2.]]), max_age=.5)
        node.adapter.current_waypoints = route()
        node.adapter.cfg = node.cfg
        node.get_clock.return_value.now.return_value.nanoseconds = 1_100_000_000
        node._refresh_map_observations()
        node._refresh_map_observations()
        node.adapter.telemetry.mark_unmapped.assert_called_once()

    def test_csv_export_uses_exact_header(self):
        import tempfile
        node = self.node()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'active.csv'
            node.get_parameter = Mock(return_value=SimpleNamespace(value=str(path)))
            LapNode._save_csv(node, route())
            self.assertEqual(path.read_text().splitlines()[0], 'x,y,yaw,v')
            np.testing.assert_allclose(np.loadtxt(path, delimiter=',', skiprows=1), route())


if __name__ == '__main__':
    unittest.main()
