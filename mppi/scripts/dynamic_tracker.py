"""Host-side non-map LiDAR clustering and 2D [x, y, vx, vy] Kalman obstacle tracker.

Runs purely in vectorized NumPy/SciPy (< 1 ms per 811-beam scan on CPU) so
scan_callback never blocks the single-threaded ROS control loop or invokes JAX.
"""
from __future__ import annotations

from dataclasses import dataclass
import functools

import numpy as np
from scipy.optimize import linear_sum_assignment

from static_map import HostStaticMap

K_MAX = 16
MAX_TRACKS = 32
FAR_AWAY = 1e6


@dataclass(frozen=True)
class DynamicTrackerConfig:
    """Parameters for fast map subtraction, beam clustering, and 2D KF tracking."""

    range_min_obs: float = 0.10
    max_range: float = 8.5
    map_subtraction_margin: float = 0.25
    cluster_gap: float = 0.25
    max_angular_gap: float = 0.20
    min_cluster_points: int = 3
    max_cluster_span: float = 0.45
    min_obstacle_radius: float = 0.12
    assoc_gate: float = 0.60
    pos_std: float = 0.08
    accel_std: float = 3.0
    init_vel_std: float = 3.0
    vel_damping: float = 2.0
    max_obstacle_speed: float = 6.0
    vel_confirm_hits: int = 3
    min_vel_speed: float = 0.35
    wall_vel_suppress_dist: float = 0.45
    stale_vel_s: float = 0.15
    forget_s: float = 0.35
    max_pose_gap: float = 0.10
    radius_ema_alpha: float = 0.35
    corridor_half_width: float | None = None

    def __post_init__(self) -> None:
        if self.range_min_obs < 0.0 or self.max_range <= self.range_min_obs:
            raise ValueError("need 0 <= range_min_obs < max_range")
        if self.min_cluster_points < 1 or self.vel_confirm_hits < 1:
            raise ValueError("min_cluster_points and vel_confirm_hits must be >= 1")
        if self.cluster_gap <= 0.0 or self.max_cluster_span <= 0.0 or self.min_obstacle_radius <= 0.0:
            raise ValueError("cluster geometry thresholds must be positive")
        if self.assoc_gate <= 0.0 or self.pos_std <= 0.0 or self.accel_std < 0.0:
            raise ValueError("invalid Kalman filter noise/gate thresholds")
        if self.forget_s <= 0.0 or self.stale_vel_s < 0.0:
            raise ValueError("invalid track memory thresholds")


@functools.lru_cache(maxsize=8)
def _beam_unit_vectors(num_beams: int, angle_min: float, angle_increment: float):
    """Precompute unit ray directions in the sensor frame for a fixed scan geometry."""
    angles = angle_min + np.arange(num_beams, dtype=np.float64) * angle_increment
    return np.cos(angles), np.sin(angles)


def _project_valid_beams(ranges, angle_min: float, angle_increment: float,
                         lidar_pose, cfg: DynamicTrackerConfig):
    """Filter valid ranges and transform hits to world (wx, wy); return (pts, beam_idx)."""
    r = np.asarray(ranges, dtype=np.float64)
    valid = np.isfinite(r) & (r > cfg.range_min_obs) & (r < cfg.max_range)
    beam_idx = np.flatnonzero(valid)
    if beam_idx.size < cfg.min_cluster_points:
        return np.empty((0, 2), dtype=np.float64), beam_idx
    cos_b, sin_b = _beam_unit_vectors(len(r), float(angle_min), float(angle_increment))
    cb, sb = cos_b[beam_idx], sin_b[beam_idx]
    rv = r[beam_idx]
    lx, ly, lyaw = (float(v) for v in lidar_pose)
    c, s = np.cos(lyaw), np.sin(lyaw)
    pts = np.empty((beam_idx.size, 2), dtype=np.float64)
    pts[:, 0] = lx + rv * (c * cb - s * sb)
    pts[:, 1] = ly + rv * (s * cb + c * sb)
    return pts, beam_idx


def _filter_corridor(pts: np.ndarray, beam_idx: np.ndarray, route_xy: np.ndarray | None,
                     half_width: float | None):
    """Optionally discard points farther than `half_width` from the track centerline."""
    if route_xy is None or half_width is None or len(pts) == 0:
        return pts, beam_idx
    diff = pts[:, None, :] - route_xy[None, :, :]
    dist_sq = np.min(diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2, axis=1)
    keep = dist_sq <= half_width ** 2
    return pts[keep], beam_idx[keep]


def _split_wide_segment(seg: np.ndarray, cfg: DynamicTrackerConfig) -> list[tuple[float, float, float]]:
    """Sub-split a contiguous beam arc into circles of span <= max_cluster_span."""
    n = len(seg)
    if n == 1:
        return [(float(seg[0, 0]), float(seg[0, 1]), cfg.min_obstacle_radius)]
    d = seg[1:] - seg[:-1]
    step = np.hypot(d[:, 0], d[:, 1])
    arc = np.empty(n, dtype=np.float64)
    arc[0] = 0.0
    np.cumsum(step, out=arc[1:])
    total_arc = float(arc[-1])
    if total_arc <= cfg.max_cluster_span:
        cx = float(seg[:, 0].mean())
        cy = float(seg[:, 1].mean())
        half_span = float(np.hypot(seg[:, 0] - cx, seg[:, 1] - cy).max())
        return [(cx, cy, max(half_span, cfg.min_obstacle_radius))]
    n_chunks = int(np.ceil(total_arc / cfg.max_cluster_span))
    targets = np.linspace(0.0, total_arc, n_chunks + 1)[1:-1]
    split_idx = np.unique(np.clip(np.searchsorted(arc, targets, side='right'), 1, n - 1))
    circles = []
    for chunk in np.split(seg, split_idx):
        cx = float(chunk[:, 0].mean())
        cy = float(chunk[:, 1].mean())
        half_span = float(np.hypot(chunk[:, 0] - cx, chunk[:, 1] - cy).max())
        circles.append((cx, cy, max(half_span, cfg.min_obstacle_radius)))
    return circles


def _cluster_beam_points(pts: np.ndarray, beam_idx: np.ndarray, num_beams: int,
                         angle_increment: float, cfg: DynamicTrackerConfig) -> np.ndarray:
    """Group ordered non-map hits into 1D segments and split wide spans into circles."""
    if len(pts) < cfg.min_cluster_points:
        return np.empty((0, 3), dtype=np.float64)
    diffs = pts[1:] - pts[:-1]
    dist_sq = diffs[:, 0] * diffs[:, 0] + diffs[:, 1] * diffs[:, 1]
    ang_inc = abs(float(angle_increment))
    ang_gap = (beam_idx[1:] - beam_idx[:-1]) * ang_inc
    breaks = np.flatnonzero((dist_sq > cfg.cluster_gap * cfg.cluster_gap) | (ang_gap > cfg.max_angular_gap)) + 1
    starts = np.empty(breaks.size + 1, dtype=np.intp)
    ends = np.empty(breaks.size + 1, dtype=np.intp)
    starts[0] = 0
    starts[1:] = breaks
    ends[:-1] = breaks
    ends[-1] = len(pts)

    full_circle = num_beams * ang_inc >= 2.0 * np.pi - 2.0 * ang_inc
    if full_circle and len(starts) > 1:
        wrap_dist_sq = float(np.sum((pts[-1] - pts[0]) ** 2))
        wrap_ang = (num_beams - int(beam_idx[-1]) + int(beam_idx[0])) * ang_inc
        if wrap_dist_sq <= cfg.cluster_gap ** 2 and wrap_ang <= cfg.max_angular_gap:
            merged = np.vstack((pts[starts[-1]:], pts[:ends[0]]))
            pts = np.vstack((merged, pts[ends[0]:starts[-1]])) if len(starts) > 2 else merged
            shift = len(merged) - int(ends[0])
            starts = np.r_[0, starts[1:-1] + shift]
            ends = np.r_[len(merged), ends[1:-1] + shift]

    circles = []
    for start, end in zip(starts, ends):
        if end - start >= cfg.min_cluster_points:
            circles.extend(_split_wide_segment(pts[start:end], cfg))
    if not circles:
        return np.empty((0, 3), dtype=np.float64)
    return np.asarray(circles, dtype=np.float64)


def extract_dynamic_clusters(
    ranges,
    angle_min: float,
    angle_increment: float,
    lidar_pose,
    host_map: HostStaticMap | None = None,
    cfg: DynamicTrackerConfig = DynamicTrackerConfig(),
    *,
    route_xy: np.ndarray | None = None,
) -> np.ndarray:
    """Extract non-map obstacle circles (M, 3) [cx, cy, radius] from one LaserScan."""
    pts, beam_idx = _project_valid_beams(ranges, angle_min, angle_increment, lidar_pose, cfg)
    if len(pts) < cfg.min_cluster_points:
        return np.empty((0, 3), dtype=np.float64)
    if host_map is not None:
        keep = host_map.distances_at(pts) > cfg.map_subtraction_margin
        pts, beam_idx = pts[keep], beam_idx[keep]
    pts, beam_idx = _filter_corridor(pts, beam_idx, route_xy, cfg.corridor_half_width)
    return _cluster_beam_points(pts, beam_idx, len(ranges), angle_increment, cfg)


@dataclass
class Track:
    """Constant-velocity 2D Kalman track [px, py, vx, vy] for one obstacle circle."""

    track_id: int
    x: np.ndarray       # (4,) [px, py, vx, vy]
    P: np.ndarray       # (4, 4) covariance
    radius: float
    hits: int
    first_seen: float
    last_seen: float
    time: float

    @classmethod
    def create(cls, track_id: int, cx: float, cy: float, radius: float, t: float,
               cfg: DynamicTrackerConfig) -> "Track":
        x = np.array([cx, cy, 0.0, 0.0], dtype=np.float64)
        p_var = cfg.pos_std ** 2
        v_var = cfg.init_vel_std ** 2
        P = np.diag([p_var, p_var, v_var, v_var])
        return cls(track_id=track_id, x=x, P=P, radius=float(radius),
                   hits=1, first_seen=t, last_seen=t, time=t)

    def predict(self, t: float, cfg: DynamicTrackerConfig) -> None:
        dt = max(t - self.time, 0.0)
        if dt <= 0.0:
            return
        self.x[0] += self.x[2] * dt
        self.x[1] += self.x[3] * dt
        F = np.array([
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        q_pp = 0.25 * (dt ** 4) * (cfg.accel_std ** 2)
        q_pv = 0.5 * (dt ** 3) * (cfg.accel_std ** 2)
        q_vv = (dt ** 2) * (cfg.accel_std ** 2)
        Q = np.array([
            [q_pp, 0.0, q_pv, 0.0],
            [0.0, q_pp, 0.0, q_pv],
            [q_pv, 0.0, q_vv, 0.0],
            [0.0, q_pv, 0.0, q_vv],
        ], dtype=np.float64)
        self.P = F @ self.P @ F.T + Q
        self.time = t

    def damp_unseen(self, dt: float, t: float, cfg: DynamicTrackerConfig) -> None:
        if dt > 0.0 and cfg.vel_damping > 0.0:
            self.x[2:4] *= np.exp(-cfg.vel_damping * dt)
        if t - self.last_seen > cfg.stale_vel_s:
            self.x[2:4] = 0.0

    def correct(self, cx: float, cy: float, radius: float, t: float,
                cfg: DynamicTrackerConfig) -> None:
        r_var = cfg.pos_std ** 2
        P = self.P
        s00 = P[0, 0] + r_var
        s01 = P[0, 1]
        s11 = P[1, 1] + r_var
        det = s00 * s11 - s01 * s01
        inv_s = np.array([[s11, -s01], [-s01, s00]], dtype=np.float64) / det
        K = P[:, :2] @ inv_s
        innov = np.array([cx - self.x[0], cy - self.x[1]], dtype=np.float64)
        self.x = self.x + K @ innov
        I_KH = np.eye(4)
        I_KH[:, :2] -= K
        self.P = I_KH @ P @ I_KH.T + r_var * (K @ K.T)
        speed = float(np.hypot(self.x[2], self.x[3]))
        if speed > cfg.max_obstacle_speed:
            self.x[2:4] *= cfg.max_obstacle_speed / speed
        alpha = cfg.radius_ema_alpha
        self.radius = (1.0 - alpha) * self.radius + alpha * float(radius)
        self.hits += 1
        self.last_seen = t
        self.time = t


def _cap_nearest(points: np.ndarray, viewpoint: np.ndarray, limit: int) -> np.ndarray:
    """Keep at most `limit` rows nearest to `viewpoint`."""
    if len(points) <= limit:
        return points
    d2 = (points[:, 0] - viewpoint[0]) ** 2 + (points[:, 1] - viewpoint[1]) ** 2
    idx = np.argpartition(d2, limit)[:limit]
    return points[idx]


def _associate_tracks(tracks: list[Track], clusters: np.ndarray, gate: float):
    """Optimal 1-to-1 assignment within Euclidean `gate`; returns (matches, unmatched_t, unmatched_c)."""
    n_t, n_c = len(tracks), len(clusters)
    if n_t == 0 or n_c == 0:
        return [], list(range(n_t)), list(range(n_c))
    track_xy = np.array([tr.x[:2] for tr in tracks], dtype=np.float64)
    diff = track_xy[:, None, :] - clusters[None, :, :2]
    dist = np.hypot(diff[:, :, 0], diff[:, :, 1])
    cost = np.where(dist <= gate, dist, 1e6 + dist)
    rows, cols = linear_sum_assignment(cost)
    matches, matched_t, matched_c = [], set(), set()
    for r, c in zip(rows, cols):
        if dist[r, c] <= gate:
            matches.append((int(r), int(c)))
            matched_t.add(int(r))
            matched_c.add(int(c))
    unmatched_t = [i for i in range(n_t) if i not in matched_t]
    unmatched_c = [j for j in range(n_c) if j not in matched_c]
    return matches, unmatched_t, unmatched_c


class DynamicObstacleTracker:
    """Maintain 2D [x, y, vx, vy] tracks for all non-map obstacles on host CPU."""

    def __init__(
        self,
        host_map: HostStaticMap | None = None,
        cfg: DynamicTrackerConfig = DynamicTrackerConfig(),
        *,
        route_xy: np.ndarray | None = None,
    ) -> None:
        self.host_map = host_map
        self.cfg = cfg
        self.route_xy = None if route_xy is None else np.asarray(route_xy, dtype=np.float64)
        self.tracks: list[Track] = []
        self._next_id = 1
        self._viewpoint = np.zeros(2, dtype=np.float64)
        self._last_t: float | None = None

    def set_map(self, host_map: HostStaticMap | None) -> None:
        self.host_map = host_map

    def reset(self) -> None:
        self.tracks.clear()
        self._last_t = None

    def observe(
        self,
        t: float,
        ranges,
        angle_min: float,
        angle_increment: float,
        lidar_pose,
        pose_time: float | None = None,
    ) -> np.ndarray:
        """Process one LaserScan at timestamp `t` and return fixed-shape (K_MAX, 5) tracks."""
        cfg = self.cfg
        t = float(t)
        if pose_time is not None and abs(t - float(pose_time)) > cfg.max_pose_gap:
            return self.obstacles_at(t)
        if self._last_t is not None and t < self._last_t - 0.1:
            self.reset()
        self._viewpoint = np.asarray(lidar_pose[:2], dtype=np.float64)
        dt_step = 0.0 if self._last_t is None else max(t - self._last_t, 0.0)
        self._last_t = t

        for track in self.tracks:
            track.predict(t, cfg)

        clusters = extract_dynamic_clusters(
            ranges, angle_min, angle_increment, lidar_pose, self.host_map, cfg,
            route_xy=self.route_xy,
        )
        clusters = _cap_nearest(clusters, self._viewpoint, MAX_TRACKS)
        matches, unmatched_t, unmatched_c = _associate_tracks(self.tracks, clusters, cfg.assoc_gate)

        for r, c in matches:
            cx, cy, rad = clusters[c]
            self.tracks[r].correct(cx, cy, rad, t, cfg)
        for r in unmatched_t:
            self.tracks[r].damp_unseen(dt_step, t, cfg)

        self.tracks = [tr for tr in self.tracks if (t - tr.last_seen) <= cfg.forget_s]
        for c in unmatched_c:
            cx, cy, rad = clusters[c]
            self.tracks.append(Track.create(self._next_id, cx, cy, rad, t, cfg))
            self._next_id += 1

        if len(self.tracks) > MAX_TRACKS:
            self.tracks.sort(key=lambda tr: float(np.sum((tr.x[:2] - self._viewpoint) ** 2)))
            self.tracks = self.tracks[:MAX_TRACKS]
        return self.obstacles_at(t)

    def _trusted_velocity(self, track: Track, t: float) -> tuple[float, float]:
        """Apply hit-count, speed deadband, stale-age, and wall-proximity velocity gates."""
        cfg = self.cfg
        unseen = max(0.0, t - track.last_seen)
        if track.hits < cfg.vel_confirm_hits or unseen > cfg.stale_vel_s:
            return 0.0, 0.0
        vx, vy = float(track.x[2]), float(track.x[3])
        if np.hypot(vx, vy) < cfg.min_vel_speed:
            return 0.0, 0.0
        if self.host_map is not None:
            d_wall = self.host_map.distance_at_point(float(track.x[0]), float(track.x[1]))
            if d_wall < cfg.wall_vel_suppress_dist:
                return 0.0, 0.0
        return vx, vy

    def obstacles_at(
        self,
        t: float,
        *,
        k_max: int = K_MAX,
        far_away: float = FAR_AWAY,
    ) -> np.ndarray:
        """Propagate active tracks to `t` and export top `k_max` as [x, y, vx, vy, radius]."""
        out = np.zeros((k_max, 5), dtype=np.float32)
        out[:, :2] = far_away
        t = float(t)
        active = []
        for track in self.tracks:
            if t - track.last_seen > self.cfg.forget_s:
                continue
            vx, vy = self._trusted_velocity(track, t)
            dt = max(0.0, t - track.time)
            px = float(track.x[0]) + vx * dt
            py = float(track.x[1]) + vy * dt
            dist_sq = (px - self._viewpoint[0]) ** 2 + (py - self._viewpoint[1]) ** 2
            active.append((dist_sq, px, py, vx, vy, float(track.radius)))
        if not active:
            return out
        active.sort(key=lambda row: row[0])
        n = min(len(active), k_max)
        for i in range(n):
            _, px, py, vx, vy, rad = active[i]
            out[i] = (px, py, vx, vy, rad)
        return out
