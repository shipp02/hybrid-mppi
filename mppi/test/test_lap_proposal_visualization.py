"""Proposal marker geometry, comparisons, and lifecycle without a ROS installation."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np


class Point(SimpleNamespace):
    def __init__(self, x=0., y=0., z=0.):
        super().__init__(x=x, y=y, z=z)


class Color(SimpleNamespace):
    def __init__(self, r=0., g=0., b=0., a=0.):
        super().__init__(r=r, g=g, b=b, a=a)


class Marker:
    ADD, DELETE, LINE_STRIP, TEXT_VIEW_FACING = 0, 2, 4, 9

    def __init__(self):
        self.header = SimpleNamespace(frame_id='', stamp=None)
        self.pose = SimpleNamespace(position=Point(), orientation=SimpleNamespace(w=0.))
        self.scale = Point()
        self.color = Color()
        self.points, self.colors = [], []


def load_visualization():
    """Keep implementation unchanged, replacing only ROS imports/message types."""
    path = Path(__file__).resolve().parents[1] / 'scripts/lap_proposal_visualization.py'
    tree = ast.parse(path.read_text(), filename=str(path))
    tree.body = [node for node in tree.body
                 if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Assign))
                 or isinstance(node, ast.Import)]
    namespace = dict(Marker=Marker, Point=Point, ColorRGBA=Color,
                     MarkerArray=SimpleNamespace, QoSProfile=SimpleNamespace,
                     DurabilityPolicy=SimpleNamespace(TRANSIENT_LOCAL=1),
                     ReliabilityPolicy=SimpleNamespace(RELIABLE=1))
    exec(compile(tree, str(path), 'exec'), namespace)
    return SimpleNamespace(**namespace)


viz = load_visualization()


class ProposalVisualizationTest(unittest.TestCase):
    def adapter(self):
        current = np.array([[0., 0., 0., 1.], [1., 0., 0., 2.], [0., 1., 0., 1.]])
        proposed = current.copy()
        proposed[:, 3] += [.5, -.5, 0.]
        proposed[1, 1] = .1  # Geometry proposal must not overwrite active geometry.
        return SimpleNamespace(
            current_waypoints=current, current_alat=np.array([1.5, 1.5, 1.5]),
            pending_proposal=SimpleNamespace(lap_index=2, waypoints=proposed,
                                            alat=np.array([2., 1., 1.5])))

    def test_preview_closes_geometry_and_encodes_current_to_proposed_values(self):
        adapter = self.adapter()
        before = adapter.current_waypoints.copy()
        message = viz.proposal_markers(adapter, 'map')
        active, proposed, summary = message.markers[:3]
        self.assertEqual(active.points[1].y, 0.)
        self.assertEqual(proposed.points[1].y, .1)
        self.assertEqual(vars(proposed.points[0]), vars(proposed.points[-1]))
        self.assertEqual(len(proposed.colors), len(proposed.points))
        self.assertGreater(proposed.colors[0].g, proposed.colors[0].r)
        self.assertGreater(proposed.colors[1].r, proposed.colors[1].g)
        self.assertEqual(proposed.colors[2].r, proposed.colors[2].g)
        self.assertIn('PENDING lap 2', summary.text)
        self.assertIn('NOT APPLIED', summary.text)
        self.assertIn('v 1.00 -> 1.50 m/s', message.markers[3].text)
        self.assertIn('a_lat 1.50 -> 2.00 m/s²', message.markers[3].text)
        self.assertTrue(all(m.header.frame_id == 'map' for m in message.markers))
        np.testing.assert_array_equal(adapter.current_waypoints, before)
        self.assertEqual(adapter.pending_proposal.lap_index, 2)

    def test_clear_removes_every_namespace_and_label_slot(self):
        adapter = self.adapter()
        previous = viz.proposal_markers(adapter, 'map')
        adapter.pending_proposal = None  # apply, reset, rollback, or automatic update
        cleared = viz.proposal_markers(adapter, 'map')
        self.assertTrue(all(m.action == Marker.DELETE for m in cleared.markers))
        self.assertEqual({(m.ns, m.id) for m in previous.markers},
                         {(m.ns, m.id) for m in cleared.markers})

    def test_labels_cover_sectors_instead_of_clustering_at_one_peak(self):
        speed, alat = np.zeros(120), np.zeros(120)
        speed[3:9] = 1.
        alat[117] = -.75
        indices = viz.label_indices(speed, alat)
        self.assertEqual(len(indices), 12)
        np.testing.assert_array_equal(indices // 10, np.arange(12))
        self.assertEqual(indices[0], 3)
        self.assertEqual(indices[-1], 117)

    def test_timer_refreshes_late_subscribers_and_clears_consumed_proposal(self):
        node, adapter = Mock(), self.adapter()
        preview = viz.LapProposalVisualization(node, adapter, 'map')
        self.assertEqual(node.create_timer.call_args.args[0], 1.)
        preview.publish()
        first = preview.publisher.publish.call_args.args[0]
        preview.publish()
        self.assertIs(preview.publisher.publish.call_args.args[0], first)
        adapter.pending_proposal = None
        preview.publish()
        cleared = preview.publisher.publish.call_args.args[0]
        self.assertIsNot(cleared, first)
        self.assertTrue(all(m.action == Marker.DELETE for m in cleared.markers))
        replacement = self.adapter().pending_proposal
        adapter.pending_proposal = replacement
        preview.publish()
        self.assertTrue(any(m.action == Marker.ADD
                            for m in preview.publisher.publish.call_args.args[0].markers))


if __name__ == '__main__':
    unittest.main()
