"""Find and follow the opponent car in the LiDAR scans (host side, NumPy only).

The LiDAR sees of the other car only a small target at its rear axle (12 x 12 cm).
A scan is searched for clusters of that size that stand in front of what is seen
beside them. Each is followed along the route (arc length, speed, offset from the
route). One that moves along the route is the opponent:

  - its beams are taken out of the scan, so the obstacle grid, which holds every
    hit as standing still for the whole horizon, does not keep it where it was;
  - its position and speed go to the controller, which keeps the rollouts clear of
    its whole body where it will be at each step (mppi_node.predict_opponent).

It is kept for a while after it leaves the view (beside or behind the car), driving
on along the route at its last speed, so the car does not cut in on it after passing.

Anything that stands still is left alone: it stays in the scan and is avoided through
the obstacle grid as before.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TrackerConfig:
    target_size: float = 0.12   # side of the target on the opponent [m]
    max_width: float = 0.25     # a wider cluster is not the target [m] (its diagonal is 0.17)
    min_points: int = 2         # beams on the target (2 at 8 m with 0.33 deg beams)
    stand_out: float = 0.30     # nearer than what is seen on both sides of it by this [m]
    max_range: float = 8.0      # targets farther away are not looked for [m]
    gate: float = 0.6           # a cluster farther from where a track is expected is not that track [m]
    min_speed: float = 0.5      # along the route; slower is not an opponent [m/s]
    min_travel: float = 0.5     # it has driven this far along the route since first seen [m]:
                                # more than pose and scan errors move a standing thing
    track_half_width: float = 1.5   # farther from the route is not on the track [m]
    confirm_s: float = 0.3      # followed this long before it counts [s]
    max_pose_gap: float = 0.1   # a scan this far in time from the pose cannot be placed in the map [s]
    memory_s: float = 2.0       # an opponent out of view is kept this long [s]
    forget_s: float = 0.3       # anything else out of view is dropped after this long [s]
    # Of one measured position along the route [m]. Real runs, 2026-12-05: standing
    # things seen from the driving car shift 0.10-0.12 m from one scan to the next
    # (pose error included), which is 0.08 for each position.
    position_std: float = 0.08
    accel_std: float = 3.0      # how hard the opponent may change its speed [m/s^2]


class Route:
    """The closed route as a polyline: arc length and offset of a point, and back."""

    def __init__(self, xy):
        xy = np.asarray(xy, dtype=float)
        keep = np.r_[True, np.hypot(*np.diff(xy, axis=0).T) > 1e-6]
        self.points = xy[keep]
        if np.allclose(self.points[0], self.points[-1]):
            self.points = self.points[:-1]
        self.chord = np.roll(self.points, -1, axis=0) - self.points
        self.chord_length = np.hypot(*self.chord.T)
        self.arc = np.r_[0.0, np.cumsum(self.chord_length)]
        self.length = self.arc[-1]

    def project(self, point):
        """(arc length, offset to the left) of a point."""
        t = np.clip(((point - self.points) * self.chord).sum(1) / self.chord_length ** 2, 0.0, 1.0)
        foot = self.points + t[:, None] * self.chord
        k = int(np.argmin(((point - foot) ** 2).sum(1)))
        normal = np.array([-self.chord[k, 1], self.chord[k, 0]]) / self.chord_length[k]
        return self.arc[k] + t[k] * self.chord_length[k], float((point - foot[k]) @ normal)

    def point(self, s, offset=0.0):
        """The point at arc length s, `offset` to the left of the route."""
        s = s % self.length
        k = min(max(int(np.searchsorted(self.arc, s, side='right')) - 1, 0), len(self.points) - 1)
        direction = self.chord[k] / self.chord_length[k]
        return (self.points[k] + (s - self.arc[k]) * direction
                + offset * np.array([-direction[1], direction[0]]))

    def heading(self, point):
        """Direction of the route beside a point [rad]."""
        s, _ = self.project(np.asarray(point, dtype=float))
        k = min(max(int(np.searchsorted(self.arc, s % self.length, side='right')) - 1, 0),
                len(self.points) - 1)
        return float(np.arctan2(self.chord[k, 1], self.chord[k, 0]))

    def ahead(self, s_from, s_to):
        """Signed arc length from s_from to s_to, the short way round."""
        return (s_to - s_from + self.length / 2) % self.length - self.length / 2


@dataclass
class Cluster:
    first: int          # beam indices, both included
    last: int
    centre: np.ndarray  # middle of the target in the sensor frame (forward, left) [m]


def small_targets(ranges, angle_min, angle_increment, cfg):
    """Clusters in a scan that could be the target: narrow, and in front of both sides."""
    r = np.asarray(ranges, dtype=float)
    valid = np.isfinite(r) & (r > 0.05)
    joined = valid[1:] & valid[:-1] & (np.abs(np.diff(r)) < cfg.stand_out / 2)
    starts = np.flatnonzero(valid & ~np.r_[False, joined])
    ends = np.flatnonzero(valid & ~np.r_[joined, False])
    found = []
    for first, last in zip(starts, ends):
        if last - first + 1 < cfg.min_points or first == 0 or last == len(r) - 1:
            continue
        beams = np.arange(first, last + 1)
        if r[beams].mean() > cfg.max_range:
            continue
        angles = angle_min + beams * angle_increment
        hits = np.column_stack((r[beams] * np.cos(angles), r[beams] * np.sin(angles)))
        if np.hypot(*(hits[-1] - hits[0])) + r[beams].mean() * angle_increment > cfg.max_width:
            continue
        behind = [not valid[i] or r[i] > r[edge] + cfg.stand_out
                  for i, edge in ((first - 1, first), (last + 1, last))]
        if not all(behind):
            continue
        middle = hits.mean(axis=0)
        found.append(Cluster(int(first), int(last),
                             middle + 0.5 * cfg.target_size * middle / np.hypot(*middle)))
    return found


@dataclass
class Track:
    """One followed target: Kalman filter on [arc length, speed], offset smoothed."""
    s: float
    offset: float
    time: float                       # of the state [s]
    first_seen: float
    last_seen: float
    first_s: float                    # arc length where it was first seen
    speed: float = 0.0
    cov: np.ndarray = None            # of [s, speed]
    is_opponent: bool = False

    def predict(self, t, cfg):
        dt = max(t - self.time, 0.0)
        step = np.array([[1.0, dt], [0.0, 1.0]])
        push = np.array([0.5 * dt * dt, dt])
        self.s += self.speed * dt
        self.cov = step @ self.cov @ step.T + cfg.accel_std ** 2 * np.outer(push, push)
        self.time = t

    def correct(self, error, offset, cfg):
        """error: measured minus expected arc length [m]."""
        gain = self.cov[:, 0] / (self.cov[0, 0] + cfg.position_std ** 2)
        self.s += gain[0] * error
        self.speed += gain[1] * error
        self.cov = self.cov - np.outer(gain, self.cov[0])
        self.offset += 0.5 * (offset - self.offset)
        self.last_seen = self.time


class OpponentTracker:
    def __init__(self, route_xy, cfg=TrackerConfig()):
        self.route = Route(route_xy)
        self.cfg = cfg
        self.tracks = []
        self._viewpoint = np.zeros(2)

    def observe(self, t, ranges, angle_min, angle_increment, lidar_pose, pose_time=None):
        """Take in one scan (taken at time t from lidar_pose [x, y, yaw] in the map).
        -> the ranges without the opponent's target.

        pose_time: when lidar_pose was measured. A scan far from it in time is left out
        (and returned as it is): with a stale pose everything seen appears to move."""
        cfg = self.cfg
        if pose_time is not None and abs(t - pose_time) > cfg.max_pose_gap:
            return ranges
        self._viewpoint = np.asarray(lidar_pose[:2], dtype=float)
        for track in self.tracks:
            track.predict(t, cfg)
        clusters = small_targets(ranges, angle_min, angle_increment, cfg)
        seen = self._match(clusters, lidar_pose, t)
        self.tracks = [track for track in self.tracks if self._keep(track, t)]
        for track in self.tracks:
            self._judge(track, t)
        cleaned = np.array(ranges, dtype=np.float32, copy=True)
        for track, cluster in seen:
            if track.is_opponent:
                cleaned[max(cluster.first - 1, 0):cluster.last + 2] = np.inf
        return cleaned

    def opponent_at(self, t):
        """[x, y, speed, tracked] of the nearest opponent at time t; tracked 0 = none."""
        opponents = [track for track in self.tracks if track.is_opponent]
        if not opponents:
            return np.zeros(4, dtype=np.float32)
        where = [self.route.point(track.s + track.speed * (t - track.time), track.offset)
                 for track in opponents]
        nearest = int(np.argmin([np.hypot(*(p - self._viewpoint)) for p in where]))
        return np.array([*where[nearest], opponents[nearest].speed, 1.0], dtype=np.float32)

    def _match(self, clusters, lidar_pose, t):
        """Give each cluster to the track expected nearest to it, or start a track."""
        x, y, yaw = (float(v) for v in lidar_pose)
        c, s = np.cos(yaw), np.sin(yaw)
        seen, taken = [], set()
        for cluster in clusters:
            forward, left = cluster.centre
            position = np.array([x + c * forward - s * left, y + s * forward + c * left])
            arc, offset = self.route.project(position)
            distance = [np.hypot(*(self.route.point(track.s, track.offset) - position))
                        if i not in taken and self._can_be(track, arc) else np.inf
                        for i, track in enumerate(self.tracks)]
            nearest = int(np.argmin(distance)) if distance else -1
            if nearest >= 0 and distance[nearest] < self.cfg.gate:
                track = self.tracks[nearest]
                track.correct(self.route.ahead(track.s, arc), offset, self.cfg)
                taken.add(nearest)
            else:
                track = Track(arc, offset, t, t, t, arc,
                              cov=np.diag([self.cfg.position_std ** 2, 5.0 ** 2]))
                self.tracks.append(track)
                taken.add(len(self.tracks) - 1)
            seen.append((track, cluster))
        return seen

    def _can_be(self, track, arc):
        """Whether a cluster at arc length `arc` is where the track can be now: within
        three standard deviations of where it is expected. (With a fixed distance alone,
        standing things half a metre apart were strung together into one moving track.)"""
        spread = np.sqrt(track.cov[0, 0] + self.cfg.position_std ** 2)
        return abs(self.route.ahead(track.s, arc)) < 3.0 * spread

    def _keep(self, track, t):
        unseen = t - track.last_seen
        return unseen <= (self.cfg.memory_s if track.is_opponent else self.cfg.forget_s)

    def _judge(self, track, t):
        """An opponent drives along the route, on the track, and has covered ground since
        it was first seen. One that has stopped is an obstacle again."""
        cfg = self.cfg
        if track.is_opponent:
            track.is_opponent = track.speed > 0.5 * cfg.min_speed
            return
        followed = track.last_seen - track.first_seen >= cfg.confirm_s
        on_track = abs(track.offset) < cfg.track_half_width
        travelled = self.route.ahead(track.first_s, track.s)
        moving = track.speed > cfg.min_speed and travelled > cfg.min_travel
        track.is_opponent = followed and on_track and moving
