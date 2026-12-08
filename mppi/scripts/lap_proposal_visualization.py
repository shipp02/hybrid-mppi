"""Low-rate host-only preview of pending lap proposals; never approves updates."""
import numpy as np

from geometry_msgs.msg import Point
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

MAX_LABELS = 12


def change_color(delta):
    """Green increases, red decreases, gray unchanged; common scale in m/s."""
    if abs(delta) < 1e-3:
        return ColorRGBA(r=0.65, g=0.65, b=0.65, a=1.0)
    strength = min(abs(float(delta)) / 0.5, 1.0)
    low = 0.6 * (1.0 - strength)
    return ColorRGBA(r=low if delta > 0 else 1.0,
                     g=1.0 if delta > 0 else low, b=low, a=1.0)


def preview_marker(frame, namespace, index, kind):
    marker = Marker()
    marker.header.frame_id = frame
    marker.ns, marker.id = namespace, index
    marker.type, marker.action = kind, Marker.ADD
    marker.pose.orientation.w = 1.0
    return marker


def course_line(frame, namespace, waypoints, height, width):
    marker = preview_marker(frame, namespace, 0, Marker.LINE_STRIP)
    marker.scale.x = width
    marker.pose.position.z = height
    xy = np.vstack((waypoints[:, :2], waypoints[:1, :2]))
    marker.points = [Point(x=float(x), y=float(y), z=0.) for x, y in xy]
    return marker


def label_indices(speed_delta, alat_delta):
    """Label largest change in each route sector, avoiding one dense text cluster."""
    count = min(MAX_LABELS, len(speed_delta))
    score = np.maximum(np.abs(speed_delta), np.abs(alat_delta))
    edges = np.linspace(0, len(score), count + 1, dtype=int)
    return np.asarray([start + np.argmax(score[start:end])
                       for start, end in zip(edges[:-1], edges[1:])], dtype=int)


def proposal_markers(adapter, frame):
    """Build complete preview or explicit deletions; caller caches between changes."""
    proposal = adapter.pending_proposal
    if proposal is None:
        markers = [preview_marker(frame, name, 0, Marker.LINE_STRIP)
                   for name in ('active', 'proposed', 'summary')]
        markers.extend(preview_marker(frame, 'values', i, Marker.TEXT_VIEW_FACING)
                       for i in range(MAX_LABELS))
        for marker in markers:
            marker.action = Marker.DELETE
        return MarkerArray(markers=markers)

    current, proposed = adapter.current_waypoints, proposal.waypoints
    dv = proposed[:, 3] - current[:, 3]
    da = proposal.alat - adapter.current_alat
    active = course_line(frame, 'active', current, .08, .10)
    active.color = ColorRGBA(r=0.2, g=0.7, b=1., a=.7)
    line = course_line(frame, 'proposed', proposed, .14, .055)
    line.color.a = 1.
    line.colors = [change_color(delta) for delta in np.r_[dv, dv[:1]]]
    markers = [active, line]
    summary = preview_marker(frame, 'summary', 0, Marker.TEXT_VIEW_FACING)
    summary.pose.position = Point(x=float(proposed[0, 0]), y=float(proposed[0, 1]), z=1.2)
    summary.scale.z = .22
    summary.color = ColorRGBA(r=1., g=1., b=1., a=1.)
    summary.text = (
        f'PENDING lap {proposal.lap_index} — NOT APPLIED\n'
        f'v {np.min(current[:, 3]):.2f}–{np.max(current[:, 3]):.2f} -> '
        f'{np.min(proposed[:, 3]):.2f}–{np.max(proposed[:, 3]):.2f} m/s\n'
        f'delta v [{np.min(dv):+.2f}, {np.max(dv):+.2f}] m/s; '
        f'delta a_lat [{np.min(da):+.2f}, {np.max(da):+.2f}] m/s²\n'
        'green=faster, red=slower, gray=unchanged; blue=active\n'
        '/mppi/lap_adapter/apply_update to approve')
    markers.append(summary)
    selected = label_indices(dv, da)
    for slot in range(MAX_LABELS):
        label = preview_marker(frame, 'values', slot, Marker.TEXT_VIEW_FACING)
        if slot >= len(selected):
            label.action = Marker.DELETE
        else:
            i = selected[slot]
            label.pose.position = Point(x=float(proposed[i, 0]), y=float(proposed[i, 1]), z=.55)
            label.scale.z = .14
            label.color = change_color(dv[i])
            label.text = (f'#{i}: v {current[i, 3]:.2f} -> {proposed[i, 3]:.2f} m/s\n'
                          f'a_lat {adapter.current_alat[i]:.2f} -> {proposal.alat[i]:.2f} m/s²')
        markers.append(label)
    return MarkerArray(markers=markers)


class LapProposalVisualization:
    """Own marker lifecycle on a 1 Hz timer, separate from lap/control callbacks."""

    def __init__(self, node, adapter, frame):
        self.node, self.adapter, self.frame = node, adapter, frame
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         reliability=ReliabilityPolicy.RELIABLE)
        self.publisher = node.create_publisher(MarkerArray, '/mppi/lap_adapter/proposal', qos)
        self._key = None
        self._message = None
        self.timer = node.create_timer(1.0, self.publish)

    def publish(self):
        key = (id(self.adapter.pending_proposal), id(self.adapter.current_waypoints))
        if key != self._key:
            self._message = proposal_markers(self.adapter, self.frame)
            self._key = key
        stamp = self.node.get_clock().now().to_msg()
        for marker in self._message.markers:
            marker.header.stamp = stamp
        self.publisher.publish(self._message)
