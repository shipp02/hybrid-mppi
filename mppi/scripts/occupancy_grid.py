from __future__ import annotations

import functools
from dataclasses import dataclass, replace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

UNKNOWN, FREE, OCCUPIED = 1, 2, 3


@dataclass(frozen=True)
class GridConfig:
    width: float = 3.0
    height: float = 10.0
    middle: tuple[float, float] = (1.5, 1.0)
    resolution: float = 0.05
    inflation_radius: float = 0.30
    distance_cap: float = 1.0
    angle_min: float = -2.35
    angle_max: float = 2.35
    num_beams: int = 180
    lidar_pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
    min_hit_range: float = 0.05
    spatial_support_enabled: bool = True
    support_window: int = 1
    support_min_neighbors: int = 1
    support_base_gap: float = 0.08
    support_spacing_scale: float = 2.0
    support_max_link: float = 0.30
    clear_scans: int = 3
    obstacle_hold_s: float = 0.30
    max_scan_age_s: float = 0.20

    def __post_init__(self):
        values = (self.width, self.height, self.resolution, self.inflation_radius,
                  self.distance_cap, self.angle_min, self.angle_max, *self.middle,
                  *self.lidar_pose, self.min_hit_range, self.support_base_gap,
                  self.support_spacing_scale, self.support_max_link,
                  self.obstacle_hold_s, self.max_scan_age_s)
        if not np.isfinite(values).all():
            raise ValueError('grid configuration must be finite')
        if min(self.width, self.height, self.resolution, self.distance_cap) <= 0:
            raise ValueError('grid dimensions, resolution and distance cap must be positive')
        if self.inflation_radius < 0 or self.angle_min >= self.angle_max or self.num_beams < 2:
            raise ValueError('invalid inflation or scan geometry')
        if min(self.min_hit_range, self.support_base_gap, self.support_spacing_scale,
               self.support_max_link) < 0:
            raise ValueError('range and support gaps must be nonnegative')
        if not 0 < self.max_scan_age_s <= self.obstacle_hold_s:
            raise ValueError('require 0 < max_scan_age_s <= obstacle_hold_s')
        if not isinstance(self.clear_scans, int) or not 1 <= self.clear_scans < np.iinfo(np.int32).max:
            raise ValueError('clear_scans must fit a positive int32 counter')
        if (not isinstance(self.support_window, int) or
                not isinstance(self.support_min_neighbors, int) or
                (self.spatial_support_enabled and not
                 1 <= self.support_min_neighbors <= 2 * self.support_window)):
            raise ValueError('invalid spatial support window or neighbor count')

    @property
    def shape(self):
        return (int(np.ceil(self.height / self.resolution)),
                int(np.ceil(self.width / self.resolution)))

    @property
    def angle_increment(self):
        return (self.angle_max - self.angle_min) / (self.num_beams - 1)


@functools.lru_cache(maxsize=None)
def _axes(shape, resolution, middle):
    return ((np.arange(shape[0], dtype=np.float32) + .5) * resolution - middle[1],
            (np.arange(shape[1], dtype=np.float32) + .5) * resolution - middle[0])


@functools.lru_cache(maxsize=None)
def _polar(shape, resolution, middle, lidar_pose, angle_min, angle_increment, num_beams):
    forward, left = _axes(shape, resolution, middle)
    df, dl = forward[:, None] - lidar_pose[0], left[None, :] - lidar_pose[1]
    c, s = np.cos(lidar_pose[2]), np.sin(lidar_pose[2])
    f, l = c * df + s * dl, -s * df + c * dl
    beam = np.rint((np.arctan2(l, f) - angle_min) / angle_increment).astype(np.int32)
    return (np.hypot(f, l).astype(np.float32), np.clip(beam, 0, num_beams - 1),
            (beam >= 0) & (beam < num_beams))


@functools.lru_cache(maxsize=None)
def _distance_stencil(resolution, distance_cap):
    radius = int(np.ceil(distance_cap / resolution))
    row, col = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    distance = np.hypot(row, col) * resolution
    inside = distance <= distance_cap
    return row[inside].astype(np.int32), col[inside].astype(np.int32), distance[inside].astype(np.float32)


def classify_ranges(ranges, range_min, range_max, config):
    valid = (jnp.isfinite(ranges) & (ranges > 0) &
             (ranges >= jnp.maximum(range_min, config.min_hit_range)) & (ranges <= range_max))
    return jnp.where(valid, ranges, 0), valid


def supported_returns(ranges, valid, config):
    if not config.spatial_support_enabled:
        return valid
    index = jnp.arange(config.num_beams)
    count = jnp.zeros(config.num_beams, dtype=jnp.int32)
    for offset in range(-config.support_window, config.support_window + 1):
        if offset == 0:
            continue
        neighbor = index + offset
        inside = (neighbor >= 0) & (neighbor < config.num_beams)
        neighbor = jnp.clip(neighbor, 0, config.num_beams - 1)
        other = ranges[neighbor]
        angle = abs(offset) * config.angle_increment
        separation = jnp.maximum(ranges**2 + other**2 - 2 * ranges * other * np.cos(angle), 0)
        gap = jnp.minimum(config.support_max_link,
                          config.support_base_gap + config.support_spacing_scale * jnp.minimum(ranges, other) * angle)
        count += valid & inside & valid[neighbor] & (separation <= gap**2)
    return valid & (count >= config.support_min_neighbors)


def project_scan(ranges, valid, supported, config):
    radius, beam, in_fov = (jnp.asarray(a) for a in _polar(
        config.shape, config.resolution, config.middle, config.lidar_pose,
        config.angle_min, config.angle_increment, config.num_beams))
    observed = in_fov & valid[beam]
    raw_hit = observed & (jnp.abs(radius - ranges[beam]) < config.resolution)
    hit = raw_hit & supported[beam]
    free = observed & (radius < ranges[beam] - config.resolution / 2) & ~raw_hit
    return hit, free


def capped_distance(active, config):
    """Exact capped stencil, vmap backend; outside-grid neighbors are absent."""
    dr, dc, distance = (jnp.asarray(a) for a in _distance_stencil(config.resolution, config.distance_cap))
    rows, cols = config.shape
    def cell(row, col):
        nr, nc = row + dr, col + dc
        inside = (nr >= 0) & (nr < rows) & (nc >= 0) & (nc < cols)
        hits = inside & active[jnp.clip(nr, 0, rows - 1), jnp.clip(nc, 0, cols - 1)]
        return jnp.min(jnp.where(hits, distance, config.distance_cap))
    row, col = jnp.indices(config.shape)
    return jax.vmap(cell)(row.ravel(), col.ravel()).reshape(config.shape)


def _aligned_history(grid, pose):
    """Nearest inverse warp, shared indices for lifetimes and counters."""
    forward, left = (jnp.asarray(a) for a in _axes(grid.spec.shape, grid.spec.resolution, grid.spec.middle))
    dx, dy = pose[0] - grid.pose[0], pose[1] - grid.pose[1]
    c, s = jnp.cos(grid.pose[2]), jnp.sin(grid.pose[2])
    tf, tl = c * dx + s * dy, -s * dx + c * dy
    c, s = jnp.cos(pose[2] - grid.pose[2]), jnp.sin(pose[2] - grid.pose[2])
    old_f = c * forward[:, None] - s * left[None, :] + tf
    old_l = s * forward[:, None] + c * left[None, :] + tl
    row = jnp.rint((old_f + grid.spec.middle[1]) / grid.spec.resolution - .5).astype(jnp.int32)
    col = jnp.rint((old_l + grid.spec.middle[0]) / grid.spec.resolution - .5).astype(jnp.int32)
    rows, cols = grid.spec.shape
    inside = grid.has_pose & (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
    row, col = jnp.clip(row, 0, rows - 1), jnp.clip(col, 0, cols - 1)
    return (jnp.where(inside, grid.remaining_hold_s[row, col], 0),
            jnp.where(inside, grid.clear_count[row, col], 0))


def apply_obstacle_evidence(hold, count, hit, free, age_s, config):
    count = jnp.where((hold > 0) & free & ~hit, jnp.minimum(count + 1, config.clear_scans), 0)
    hold = jnp.where(count >= config.clear_scans, 0, hold)
    hold = jnp.where(hit, jnp.maximum(config.obstacle_hold_s - age_s, 0), hold)
    count = jnp.where(hit | (hold <= 0), 0, count)
    return hold, count


def integrate_new_scan(grid, ranges, range_min, range_max, pose, scan_id, age_s):
    hold, count = _aligned_history(grid, pose)
    safe, valid = classify_ranges(ranges, range_min, range_max, grid.spec)
    supported = supported_returns(safe, valid, grid.spec)
    hit, free = project_scan(safe, valid, supported, grid.spec)
    hold, count = apply_obstacle_evidence(hold, count, hit, free, age_s, grid.spec)
    return replace(grid, remaining_hold_s=hold, clear_count=count, visible_free=free,
                   pose=pose, has_pose=jnp.bool_(True), last_scan_id=scan_id)


class GridObservation(NamedTuple):
    ranges: jax.Array
    range_min: jax.Array
    range_max: jax.Array
    pose: jax.Array
    scan_id: jax.Array
    age_s: jax.Array
    elapsed_s: jax.Array
    reset: jax.Array


@functools.partial(jax.tree_util.register_dataclass,
    data_fields=('remaining_hold_s', 'clear_count', 'visible_free', 'free_distance',
                 'pose', 'has_pose', 'last_scan_id'), meta_fields=('spec',))
@dataclass(frozen=True, eq=False)
class OccupancyGrid:
    """Immutable scan-anchored obstacle history. UNKNOWN remains nonblocking."""
    spec: GridConfig
    remaining_hold_s: jax.Array
    clear_count: jax.Array
    visible_free: jax.Array
    free_distance: jax.Array
    pose: jax.Array
    has_pose: jax.Array
    last_scan_id: jax.Array

    @classmethod
    def create(cls, *, lidar_pose=(0., 0., 0.), **settings):
        spec = GridConfig(lidar_pose=tuple(lidar_pose), **settings)
        return cls(spec, jnp.zeros(spec.shape, jnp.float32), jnp.zeros(spec.shape, jnp.int32),
                   jnp.zeros(spec.shape, jnp.bool_), jnp.full(spec.shape, spec.distance_cap, jnp.float32),
                   jnp.zeros(3, jnp.float32), jnp.bool_(False), jnp.int32(-1))

    @property
    def cells(self):
        return jnp.where(self.remaining_hold_s > 0, jnp.uint8(OCCUPIED),
                         jnp.where(self.visible_free, jnp.uint8(FREE), jnp.uint8(UNKNOWN)))

    def _age_and_reset(self, elapsed_s, reset):
        hold = jnp.where(reset, 0, jnp.maximum(self.remaining_hold_s - elapsed_s, 0))
        return replace(self, remaining_hold_s=hold,
                       clear_count=jnp.where(hold > 0, self.clear_count, 0),
                       visible_free=self.visible_free & ~reset,
                       has_pose=self.has_pose & ~reset,
                       last_scan_id=jnp.where(reset, jnp.int32(-1), self.last_scan_id))

    @jax.jit
    def from_scan(self, ranges, range_max=jnp.inf, *, range_min=0., pose=None,
                  scan_id=None, age_s=0., elapsed_s=0., reset=False):
        """Age every tick; integrate evidence only for a strictly newer scan ID.

        Offline callers omitting scan_id declare each call a distinct scan.
        Production must supply scan identity, scan-associated pose and timing.
        """
        observation = self._prepare_observation(
            ranges, range_min, range_max, pose, scan_id, age_s, elapsed_s, reset)
        aged = self._age_and_reset(observation.elapsed_s, observation.reset)
        updated = aged._integrate_if_new(observation)
        return self._refresh_collision_field(updated, observation)

    def _prepare_observation(self, ranges, range_min, range_max, pose, scan_id, age_s, elapsed_s, reset):
        ranges = jnp.asarray(ranges, jnp.float32)
        if ranges.shape != (self.spec.num_beams,):
            raise ValueError(f'expected ({self.spec.num_beams},) ranges, received {ranges.shape}')
        return GridObservation(
            ranges, jnp.asarray(range_min, jnp.float32), jnp.asarray(range_max, jnp.float32),
            self.pose if pose is None else jnp.asarray(pose, jnp.float32),
            self.last_scan_id + 1 if scan_id is None else jnp.asarray(scan_id, jnp.int32),
            jnp.asarray(age_s, jnp.float32), jnp.asarray(elapsed_s, jnp.float32),
            jnp.asarray(reset, jnp.bool_))

    def _integrate_if_new(self, observation):
        return jax.lax.cond(observation.scan_id > self.last_scan_id,
            lambda g: integrate_new_scan(g, observation.ranges, observation.range_min,
                observation.range_max, observation.pose, observation.scan_id, observation.age_s),
            lambda g: g, self)

    def _refresh_collision_field(self, updated, observation):
        changed = ((observation.scan_id > self.last_scan_id) | observation.reset |
                   jnp.any((updated.remaining_hold_s > 0) != (self.remaining_hold_s > 0)))
        distance = jax.lax.cond(changed,
            lambda _: capped_distance(updated.remaining_hold_s > 0, self.spec),
            lambda _: self.free_distance, operand=None)
        return replace(updated, free_distance=distance)

    def world_to_grid(self, pos):
        dx, dy = pos[:, 0] - self.pose[0], pos[:, 1] - self.pose[1]
        c, s = jnp.cos(self.pose[2]), jnp.sin(self.pose[2])
        return pos.at[:, 0].set(c * dx + s * dy).at[:, 1].set(-s * dx + c * dy)

    def world_to_grid(self, pos):
        """Transform world poses into the last integrated scan frame."""
        dx, dy = pos[:, 0] - self.pose[0], pos[:, 1] - self.pose[1]
        c, s = jnp.cos(self.pose[2]), jnp.sin(self.pose[2])
        return pos.at[:, 0].set(c * dx + s * dy).at[:, 1].set(-s * dx + c * dy)

    def _indices(self, pos):
        row = jnp.floor((pos[:, 0] + self.spec.middle[1]) / self.spec.resolution).astype(jnp.int32)
        col = jnp.floor((pos[:, 1] + self.spec.middle[0]) / self.spec.resolution).astype(jnp.int32)
        return jnp.clip(row, 0, self.spec.shape[0] - 1), jnp.clip(col, 0, self.spec.shape[1] - 1)

    def is_free(self, pos):
        row, col = self._indices(pos)
        return (self.remaining_hold_s[row, col] <= 0) & (self.free_distance[row, col] >= self.spec.inflation_radius)

    def clearance(self, pos):
        row, col = self._indices(pos)
        return self.free_distance[row, col]
