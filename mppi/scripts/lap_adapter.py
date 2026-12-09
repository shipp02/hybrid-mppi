"""Lap-by-lap online raceline and speed adaptation (host-only, ROS-free).

Tracks per-waypoint driving telemetry over each completed lap, extracts
asymmetric wall clearance bounds from the uncapped static map EDT, updates
waypoint geometry via a pluggable optimizer, and recomputes a curvature- and
acceleration-limited speed profile from a per-waypoint lateral acceleration
budget.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np
from scipy.ndimage import distance_transform_edt

from quintic_spline import (
    QuinticSpline,
    _locate_host,
    _project_onto_spline_host,
    fit_quintic_spline,
)


@dataclass(frozen=True)
class LapAdapterConfig:
    """Configuration for lap-by-lap raceline and speed adaptation."""

    enabled: bool = False
    auto_update: bool = True
    adapt_geometry: bool = True
    adapt_speed: bool = True
    adapt_around_unmapped: bool = False

    initial_alat: float = 2.0
    min_alat: float = 1.0
    max_alat: float = 6.5
    alat_step_up: float = 0.5
    alat_step_down: float = 0.75

    max_lateral_error: float = 0.25
    min_clearance: float = 0.25
    max_steer_fraction: float = 0.85
    unmapped_freeze_radius: float = 0.8

    geometry_step_max: float = 0.08
    geometry_smooth_alpha: float = 0.35
    geometry_smooth_iters: int = 3
    geometry_wall_margin: float = 0.28
    min_waypoint_spacing: float = 0.05
    max_probe_dist: float = 2.5
    probe_step: float = 0.05

    min_lap_fraction: float = 0.80
    lap_start_min_speed: float = 0.2
    rollback_on_worse_lap: bool = False

    def __post_init__(self):
        positive = (
            'initial_alat', 'min_alat', 'max_alat', 'alat_step_up', 'alat_step_down',
            'max_lateral_error', 'min_clearance', 'max_steer_fraction',
            'unmapped_freeze_radius', 'geometry_step_max', 'geometry_wall_margin',
            'min_waypoint_spacing', 'max_probe_dist', 'probe_step',
        )
        if any(not np.isfinite(getattr(self, k)) or getattr(self, k) <= 0 for k in positive):
            raise ValueError('lap adapter scales and thresholds must be positive and finite')
        if not 0.0 < self.geometry_smooth_alpha <= 1.0:
            raise ValueError('geometry_smooth_alpha must lie in (0, 1]')
        if self.geometry_smooth_iters < 1:
            raise ValueError('geometry_smooth_iters must be >= 1')
        if not 0.0 < self.min_lap_fraction <= 1.0:
            raise ValueError('min_lap_fraction must lie in (0, 1]')
        if not self.min_alat <= self.initial_alat <= self.max_alat:
            raise ValueError('initial_alat must lie in [min_alat, max_alat]')


class MapDistanceField:
    """Uncapped 2D Euclidean distance field in the map frame."""

    def __init__(self, distance: np.ndarray, resolution: float, origin):
        distance = np.asarray(distance, dtype=np.float64)
        if distance.ndim != 2 or distance.size == 0:
            raise ValueError('distance field must be a non-empty 2D array')
        if not np.isfinite(resolution) or resolution <= 0:
            raise ValueError('resolution must be positive and finite')
        origin = np.asarray(origin, dtype=np.float64)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError('origin must be [x, y, yaw]')
        self.distance = distance
        self.resolution = float(resolution)
        self.origin = origin

    @classmethod
    def from_map_matcher(cls, matcher) -> MapDistanceField:
        """Reuse the uncapped EDT already cached by MapMatcher."""
        return cls(matcher.distance, matcher.resolution, matcher.origin)

    @classmethod
    def from_occupied(cls, occupied: np.ndarray, resolution: float, origin) -> MapDistanceField:
        """Build an uncapped EDT directly from a boolean occupancy mask."""
        occ = np.asarray(occupied, dtype=bool)
        dist = (
            distance_transform_edt(~occ) * float(resolution)
            if occ.any()
            else np.full(occ.shape, 1e3, dtype=np.float64)
        )
        return cls(dist, resolution, origin)

    def clearance_at(self, points: np.ndarray) -> np.ndarray:
        """Distance [m] to nearest static occupied cell; 0 outside map bounds."""
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        delta = pts[:, :2] - self.origin[:2]
        c, s = np.cos(self.origin[2]), np.sin(self.origin[2])
        local = delta @ np.array([[c, -s], [s, c]])
        col = np.floor(local[:, 0] / self.resolution).astype(np.int64)
        row = np.floor(local[:, 1] / self.resolution).astype(np.int64)
        h, w = self.distance.shape
        inside = (row >= 0) & (row < h) & (col >= 0) & (col < w)
        out = np.zeros(len(pts), dtype=np.float64)
        out[inside] = self.distance[row[inside], col[inside]]
        return out

    def lateral_tube(self, xy: np.ndarray, yaw: np.ndarray,
                     max_probe_dist: float, probe_step: float) -> tuple[np.ndarray, np.ndarray]:
        """Signed distance [m] to nearest wall on the right (<=0) and left (>=0)."""
        normals = np.column_stack((-np.sin(yaw), np.cos(yaw)))
        offsets = np.arange(0.0, max_probe_dist + 0.5 * probe_step, probe_step)
        wall_eps = 0.5 * self.resolution
        d_left = _probe_side(self, xy, normals, offsets, wall_eps, sign=1.0)
        d_right = _probe_side(self, xy, normals, offsets, wall_eps, sign=-1.0)
        return -d_right, d_left


def _probe_side(field: MapDistanceField, xy: np.ndarray, normals: np.ndarray,
                offsets: np.ndarray, wall_eps: float, sign: float) -> np.ndarray:
    """Walk outward along sign * normal until hitting the static wall."""
    # Evaluate all (N, K) probe points in one vectorized lookup.
    probes = xy[:, None, :] + (sign * offsets[None, :, None]) * normals[:, None, :]
    clr = field.clearance_at(probes.reshape(-1, 2)).reshape(len(xy), len(offsets))
    hit = clr <= wall_eps
    has_hit = hit.any(axis=1)
    first_idx = np.argmax(hit, axis=1)
    dist = np.where(has_hit, offsets[first_idx], offsets[-1])
    return dist


def spline_curvature(spline: QuinticSpline) -> np.ndarray:
    """Exact signed curvature kappa [1/m] at each waypoint knot of a QuinticSpline."""
    coeffs = np.asarray(spline.coeffs, dtype=np.float64)
    vel = coeffs[:, 1, :]
    acc = 2.0 * coeffs[:, 2, :]
    speed_sq = np.sum(vel ** 2, axis=1)
    cross = vel[:, 0] * acc[:, 1] - vel[:, 1] * acc[:, 0]
    return cross / np.maximum(speed_sq, 1e-8) ** 1.5


def compute_waypoint_yaw(xy: np.ndarray) -> np.ndarray:
    """Closed-loop forward chord yaw at each waypoint."""
    nxt = np.roll(xy, -1, axis=0)
    delta = nxt - xy
    return np.arctan2(delta[:, 1], delta[:, 0])


def compute_speed_profile(spline: QuinticSpline, alat: np.ndarray,
                          max_speed: float, min_speed: float,
                          max_accel: float, min_accel: float) -> np.ndarray:
    """Curvature-limited speed profile with closed-loop forward/backward passes."""
    raw_kappa = np.abs(spline_curvature(spline))
    # Smooth curvature over ~0.5 m so single-chord discretization kinks do not chop speed.
    kappa = (
        0.1 * np.roll(raw_kappa, -2) + 0.2 * np.roll(raw_kappa, -1)
        + 0.4 * raw_kappa
        + 0.2 * np.roll(raw_kappa, 1) + 0.1 * np.roll(raw_kappa, 2)
    )
    v = np.sqrt(np.maximum(alat, 1e-3) / np.maximum(kappa, 1e-4))
    v = np.minimum(v, float(max_speed))
    ds = np.diff(np.asarray(spline.knots, dtype=np.float64))
    n = len(v)
    a_acc = max(float(max_accel), 1e-3)
    a_dec = max(abs(float(min_accel)), 1e-3)
    for _ in range(2):
        for i in range(n):
            nxt = (i + 1) % n
            v[nxt] = min(v[nxt], np.sqrt(max(0.0, v[i] ** 2 + 2.0 * a_acc * ds[i])))
        for i in range(n - 1, -1, -1):
            nxt = (i + 1) % n
            v[i] = min(v[i], np.sqrt(max(0.0, v[nxt] ** 2 + 2.0 * a_dec * ds[i])))
    return np.clip(v, float(min_speed), float(max_speed))


class GeometryOptimizer(Protocol):
    """Pluggable waypoint geometry updater operating in world XY."""

    def __call__(self, xy: np.ndarray, yaw: np.ndarray,
                 bounds_lr: tuple[np.ndarray, np.ndarray],
                 clean_mask: np.ndarray, cfg: LapAdapterConfig) -> np.ndarray:
        ...


class CurvatureSmoothingOptimizer:
    """Bounded lateral curvature smoother constrained inside EDT wall bounds."""

    def __call__(self, xy: np.ndarray, yaw: np.ndarray,
                 bounds_lr: tuple[np.ndarray, np.ndarray],
                 clean_mask: np.ndarray, cfg: LapAdapterConfig) -> np.ndarray:
        d_right, d_left = bounds_lr
        lo = d_right + cfg.geometry_wall_margin
        hi = d_left - cfg.geometry_wall_margin
        narrow = lo > hi
        mid_bound = 0.5 * (lo + hi)
        lo = np.where(narrow, mid_bound, lo)
        hi = np.where(narrow, mid_bound, hi)

        normals = np.column_stack((-np.sin(yaw), np.cos(yaw)))
        curr = xy.copy()
        total_offset = np.zeros(len(xy), dtype=np.float64)
        for _ in range(cfg.geometry_smooth_iters):
            target = 0.5 * (np.roll(curr, -1, axis=0) + np.roll(curr, 1, axis=0))
            step_lat = np.sum((target - curr) * normals, axis=1) * cfg.geometry_smooth_alpha
            step_lat = np.where(clean_mask, step_lat, 0.0)
            cand_offset = total_offset + step_lat
            # Taper transitions into frozen waypoints to avoid single-knot curvature kinks.
            cand_offset = 0.25 * np.roll(cand_offset, -1) + 0.5 * cand_offset + 0.25 * np.roll(cand_offset, 1)
            cand_offset = np.where(clean_mask, cand_offset, total_offset)
            cand_offset = np.clip(cand_offset, lo, hi)
            cand_offset = np.clip(cand_offset, -cfg.geometry_step_max, cfg.geometry_step_max)
            delta = cand_offset - total_offset
            curr = curr + delta[:, None] * normals
            total_offset = cand_offset

        return _preserve_min_spacing(xy, curr, cfg.min_waypoint_spacing)


def _preserve_min_spacing(old_xy: np.ndarray, new_xy: np.ndarray, min_spacing: float) -> np.ndarray:
    """Keep segment lengths positive so periodic quintic spline fitting stays well-posed."""
    d_fwd = np.linalg.norm(np.roll(new_xy, -1, axis=0) - new_xy, axis=1)
    d_bwd = np.roll(d_fwd, 1)
    too_close = (d_fwd < min_spacing) | (d_bwd < min_spacing)
    if not np.any(too_close):
        return new_xy
    return np.where(too_close[:, None], old_xy, new_xy)


@dataclass(frozen=True)
class LapSummary:
    lap_index: int
    lap_time_s: float
    arc_length_m: float
    clean_bins: int
    struggling_bins: int
    unmapped_bins: int
    visited_bins: int
    max_lateral_error: float
    min_clearance: float
    mean_speed_target: float
    had_emergency: bool


@dataclass(frozen=True)
class LapProposal:
    lap_index: int
    waypoints: np.ndarray
    alat: np.ndarray
    summary: LapSummary
    rolled_back: bool = False


@dataclass(frozen=True)
class LapSnapshot:
    waypoints: np.ndarray
    alat: np.ndarray
    summary: LapSummary | None


class _TelemetryBuffer:
    """Per-waypoint accumulator over one active lap."""

    def __init__(self, n_waypoints: int):
        self.n = n_waypoints
        self.reset()

    def reset(self):
        self.visits = np.zeros(self.n, dtype=np.int32)
        self.max_lat_err = np.zeros(self.n, dtype=np.float64)
        self.min_clearance = np.full(self.n, np.inf, dtype=np.float64)
        self.max_steer_frac = np.zeros(self.n, dtype=np.float64)
        self.had_emergency = np.zeros(self.n, dtype=bool)
        self.had_unmapped = np.zeros(self.n, dtype=bool)

    def record(self, idx: int, lat_err: float, clearance: float,
               steer_frac: float, emergency: bool):
        self.visits[idx] += 1
        if lat_err > self.max_lat_err[idx]:
            self.max_lat_err[idx] = lat_err
        if np.isfinite(clearance) and clearance < self.min_clearance[idx]:
            self.min_clearance[idx] = clearance
        if steer_frac > self.max_steer_frac[idx]:
            self.max_steer_frac[idx] = steer_frac
        if emergency:
            self.had_emergency[idx] = True

    def mark_unmapped(self, waypoints_xy: np.ndarray, unmapped_points: np.ndarray, radius: float):
        if unmapped_points is None or len(unmapped_points) == 0:
            return
        pts = np.asarray(unmapped_points, dtype=np.float64)
        diff = waypoints_xy[:, None, :] - pts[None, :, :2]
        min_d2 = np.min(np.sum(diff ** 2, axis=2), axis=1)
        self.had_unmapped |= min_d2 <= radius ** 2


class LapAdapter:
    """Stateful lap-by-lap course adapter with pluggable geometry optimization."""

    def __init__(self, raw_waypoints: np.ndarray, cfg: LapAdapterConfig, *,
                 max_speed: float, min_speed: float,
                 max_accel: float, min_accel: float,
                 geometry_optimizer: GeometryOptimizer | None = None):
        self.cfg = cfg
        self.max_speed = float(max_speed)
        self.min_speed = float(min_speed)
        self.max_accel = float(max_accel)
        self.min_accel = float(min_accel)
        self.geometry_optimizer = (
            CurvatureSmoothingOptimizer() if geometry_optimizer is None else geometry_optimizer
        )
        self._base_xy = self._strip_closed_loop(np.asarray(raw_waypoints, dtype=np.float64))[:, :2].copy()
        self.map_field: MapDistanceField | None = None
        self.reset()

    @staticmethod
    def _strip_closed_loop(waypoints: np.ndarray) -> np.ndarray:
        if len(waypoints) > 1 and np.allclose(waypoints[0, :2], waypoints[-1, :2]):
            return waypoints[:-1]
        return waypoints

    def set_map_field(self, map_field: MapDistanceField):
        """Attach or update the uncapped static map distance field."""
        self.map_field = map_field

    def reset(self):
        """Reset back to Lap 1 initial lateral acceleration budget and base geometry."""
        n = len(self._base_xy)
        self.current_alat = np.full(n, self.cfg.initial_alat, dtype=np.float64)
        self.current_waypoints = self._build_waypoints(self._base_xy, self.current_alat)
        self.current_spline = fit_quintic_spline(self.current_waypoints)
        self.history: list[LapSnapshot] = [
            LapSnapshot(self.current_waypoints.copy(), self.current_alat.copy(), None)
        ]
        self.pending_proposal: LapProposal | None = None
        self.lap_count = 0
        self.telemetry = _TelemetryBuffer(n)
        self._reset_lap_progress()

    def discard_partial_lap(self):
        """Restart collection after missing telemetry or an activated course change."""
        self.telemetry.reset()
        self._reset_lap_progress()

    def _reset_lap_progress(self):
        self._started = False
        self._start_s = 0.0
        self._last_s = 0.0
        self._lap_start_t = 0.0
        self._arc_accum = 0.0

    def _build_waypoints(self, xy: np.ndarray, alat: np.ndarray) -> np.ndarray:
        yaw = compute_waypoint_yaw(xy)
        placeholder = np.column_stack((xy, yaw, np.full(len(xy), self.min_speed)))
        spline = fit_quintic_spline(placeholder)
        speeds = compute_speed_profile(
            spline, alat, self.max_speed, self.min_speed, self.max_accel, self.min_accel,
        )
        return np.column_stack((xy, yaw, speeds)).astype(np.float32)

    def record_step(self, t_sec: float, pose_xy, speed_mps: float,
                    steer_cmd: float, max_steer: float,
                    min_clearance: float = np.inf, emergency: bool = False,
                    unmapped_points: np.ndarray | None = None) -> LapProposal | None:
        """Accumulate telemetry at the current pose; returns a LapProposal on lap wrap."""
        pt = np.asarray(pose_xy[:2], dtype=np.float64)
        s = _project_onto_spline_host(self.current_spline, pt)
        lap_len = float(self.current_spline.knots[-1])

        nearest_idx, lat_err = self._nearest_waypoint(pt, s)
        steer_frac = abs(float(steer_cmd)) / max(float(max_steer), 1e-6)
        self.telemetry.record(nearest_idx, lat_err, float(min_clearance), steer_frac, bool(emergency))
        if unmapped_points is not None:
            self.telemetry.mark_unmapped(
                self.current_waypoints[:, :2].astype(np.float64),
                unmapped_points, self.cfg.unmapped_freeze_radius,
            )

        if not self._started:
            if abs(float(speed_mps)) >= self.cfg.lap_start_min_speed:
                self._started = True
                self._start_s = s
                self._last_s = s
                self._lap_start_t = float(t_sec)
                self._arc_accum = 0.0
            return None

        ds = ((s - self._last_s + 0.5 * lap_len) % lap_len) - 0.5 * lap_len
        self._arc_accum += ds
        prev_rel = (self._last_s - self._start_s) % lap_len
        curr_rel = (s - self._start_s) % lap_len
        self._last_s = s

        wrapped = prev_rel > 0.75 * lap_len and curr_rel < 0.25 * lap_len
        if not (wrapped and self._arc_accum >= self.cfg.min_lap_fraction * lap_len):
            return None

        lap_time = max(0.0, float(t_sec) - self._lap_start_t)
        proposal = self._complete_lap(lap_time, self._arc_accum)
        self._lap_start_t = float(t_sec)
        self._arc_accum = 0.0
        self.telemetry.reset()
        return proposal

    def _nearest_waypoint(self, point_xy: np.ndarray, s: float) -> tuple[int, float]:
        knots = np.asarray(self.current_spline.knots, dtype=np.float64)
        idx = int(np.argmin(np.abs(knots[:-1] - s)))
        pos = _evaluate_pos_host(self.current_spline, s)
        lat_err = float(np.linalg.norm(point_xy - pos))
        return idx, lat_err

    def _complete_lap(self, lap_time_s: float, arc_length_m: float) -> LapProposal:
        self.lap_count += 1
        visited = self.telemetry.visits > 0
        unmapped = self.telemetry.had_unmapped if not self.cfg.adapt_around_unmapped else np.zeros(len(visited), dtype=bool)
        struggling = visited & (
            (self.telemetry.max_lat_err > self.cfg.max_lateral_error)
            | (self.telemetry.min_clearance < self.cfg.min_clearance)
            | (self.telemetry.max_steer_frac > self.cfg.max_steer_fraction)
            | self.telemetry.had_emergency
        )
        clean = visited & (~struggling) & (~unmapped)

        finite_clr = self.telemetry.min_clearance[np.isfinite(self.telemetry.min_clearance)]
        summary = LapSummary(
            lap_index=self.lap_count,
            lap_time_s=float(lap_time_s),
            arc_length_m=float(arc_length_m),
            clean_bins=int(np.sum(clean)),
            struggling_bins=int(np.sum(struggling)),
            unmapped_bins=int(np.sum(unmapped)),
            visited_bins=int(np.sum(visited)),
            max_lateral_error=float(np.max(self.telemetry.max_lat_err[visited])) if np.any(visited) else 0.0,
            min_clearance=float(np.min(finite_clr)) if len(finite_clr) else np.inf,
            mean_speed_target=float(np.mean(self.current_waypoints[:, 3])),
            had_emergency=bool(np.any(self.telemetry.had_emergency)),
        )

        # Check optional automatic rollback against previous completed lap.
        if self.cfg.rollback_on_worse_lap and self._should_auto_rollback(summary):
            rolled_wp, rolled_alat = self.rollback()
            return LapProposal(self.lap_count, rolled_wp, rolled_alat, summary, rolled_back=True)

        next_alat = self._update_alat(clean, struggling, unmapped)
        next_xy = self._update_geometry(clean)
        next_waypoints = self._build_waypoints(next_xy, next_alat)
        proposal = LapProposal(self.lap_count, next_waypoints, next_alat, summary, rolled_back=False)
        self.pending_proposal = proposal
        if self.cfg.auto_update:
            self.apply_pending()
        return proposal

    def _should_auto_rollback(self, summary: LapSummary) -> bool:
        if len(self.history) < 2:
            return False
        prev_summary = self.history[-1].summary
        if prev_summary is None:
            return False
        return summary.had_emergency or summary.lap_time_s > prev_summary.lap_time_s * 1.05

    def _update_alat(self, clean: np.ndarray, struggling: np.ndarray,
                     unmapped: np.ndarray) -> np.ndarray:
        if not self.cfg.adapt_speed:
            return self.current_alat.copy()
        # Dilate struggling/unmapped flags slightly so braking approaches slow down too.
        struggling_pad = _dilate_ring(struggling, radius=2)
        unmapped_pad = _dilate_ring(unmapped, radius=2)
        alat = self.current_alat.copy()
        alat = np.where(clean & (~struggling_pad) & (~unmapped_pad),
                        alat + self.cfg.alat_step_up, alat)
        alat = np.where(struggling_pad & (~unmapped_pad),
                        alat - self.cfg.alat_step_down, alat)
        return np.clip(alat, self.cfg.min_alat, self.cfg.max_alat)

    def _update_geometry(self, clean: np.ndarray) -> np.ndarray:
        xy = self.current_waypoints[:, :2].astype(np.float64)
        if not self.cfg.adapt_geometry or self.map_field is None:
            return xy
        yaw = self.current_waypoints[:, 2].astype(np.float64)
        bounds_lr = self.map_field.lateral_tube(
            xy, yaw, self.cfg.max_probe_dist, self.cfg.probe_step,
        )
        return self.geometry_optimizer(xy, yaw, bounds_lr, clean, self.cfg)

    def apply_pending(self) -> tuple[np.ndarray, np.ndarray]:
        """Promote the pending proposal to active course and push onto history."""
        if self.pending_proposal is None:
            raise ValueError('no pending lap proposal to apply')
        prop = self.pending_proposal
        self.pending_proposal = None
        self.current_waypoints = prop.waypoints.copy()
        self.current_alat = prop.alat.copy()
        self.current_spline = fit_quintic_spline(self.current_waypoints)
        self.history.append(
            LapSnapshot(self.current_waypoints.copy(), self.current_alat.copy(), prop.summary)
        )
        return self.current_waypoints, self.current_alat

    def rollback(self) -> tuple[np.ndarray, np.ndarray]:
        """Revert to the previous course snapshot (if available)."""
        if len(self.history) <= 1:
            raise ValueError('already at initial lap; cannot roll back further')
        self.history.pop()
        snap = self.history[-1]
        self.pending_proposal = None
        self.current_waypoints = snap.waypoints.copy()
        self.current_alat = snap.alat.copy()
        self.current_spline = fit_quintic_spline(self.current_waypoints)
        return self.current_waypoints, self.current_alat


def _evaluate_pos_host(spline: QuinticSpline, s: float) -> np.ndarray:
    """Host NumPy position evaluation on the spline at arc length s."""
    segment, tau = _locate_host(spline, float(s))
    c = np.asarray(spline.coeffs[segment], dtype=np.float64)
    powers = float(tau) ** np.arange(6)
    return powers @ c


def _dilate_ring(mask: np.ndarray, radius: int) -> np.ndarray:
    out = mask.copy()
    for shift in range(1, radius + 1):
        out |= np.roll(mask, shift) | np.roll(mask, -shift)
    return out
