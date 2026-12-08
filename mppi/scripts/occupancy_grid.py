"""World-aligned rolling occupancy grid with leaky-integrator filtering.

Standard ROS nav_msgs/OccupancyGrid layout:
  - shape = (rows, cols) = (height_cells, width_cells)
  - axis 0 (row) = world +y, axis 1 (col) = world +x
  - origin_m = (origin_x, origin_y) of cell (0, 0)'s bottom-left corner,
    snapped to integer multiples of resolution so rolling shifts never warp.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class GridConfig:
    width: float = 10.0
    height: float = 10.0
    resolution: float = 0.05
    inflation_radius: float = 0.22
    distance_cap: float = 0.47
    angle_min: float = -2.35
    angle_max: float = 2.35
    num_beams: int = 811
    lidar_pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
    min_hit_range: float = 0.05
    decay: float = 0.70
    hit_inc: float = 0.60
    occ_threshold: float = 0.50

    def __post_init__(self):
        values = (self.width, self.height, self.resolution, self.inflation_radius,
                  self.distance_cap, self.angle_min, self.angle_max, *self.lidar_pose,
                  self.min_hit_range, self.decay, self.hit_inc, self.occ_threshold)
        if not np.isfinite(values).all():
            raise ValueError('grid configuration must be finite')
        if min(self.width, self.height, self.resolution, self.distance_cap) <= 0:
            raise ValueError('grid dimensions, resolution and distance cap must be positive')
        if self.inflation_radius < 0 or self.angle_min >= self.angle_max or self.num_beams < 2:
            raise ValueError('invalid inflation or scan geometry')
        if self.min_hit_range < 0:
            raise ValueError('min_hit_range must be nonnegative')
        if not 0.0 <= self.decay <= 1.0:
            raise ValueError('decay must lie in [0, 1]')
        if not 0.0 < self.hit_inc <= 1.0 or not 0.0 < self.occ_threshold <= 1.0:
            raise ValueError('hit_inc and occ_threshold must lie in (0, 1]')

    @property
    def shape(self) -> tuple[int, int]:
        return (int(np.ceil(self.height / self.resolution)),
                int(np.ceil(self.width / self.resolution)))

    @property
    def angle_increment(self) -> float:
        return (self.angle_max - self.angle_min) / (self.num_beams - 1)


@functools.lru_cache(maxsize=None)
def _beam_angles(angle_min: float, angle_max: float, num_beams: int) -> np.ndarray:
    return np.linspace(angle_min, angle_max, num_beams, dtype=np.float32)


def _target_origin_cells(pose: jax.Array, spec: GridConfig) -> jax.Array:
    rows, cols = spec.shape
    cx = jnp.floor(pose[0] / spec.resolution).astype(jnp.int32)
    cy = jnp.floor(pose[1] / spec.resolution).astype(jnp.int32)
    return jnp.array([cx - cols // 2, cy - rows // 2], dtype=jnp.int32)


def _shift_grid(occ: jax.Array, old_origin: jax.Array, new_origin: jax.Array,
                active: jax.Array) -> jax.Array:
    rows, cols = occ.shape
    delta = new_origin - old_origin
    src_r = jnp.arange(rows, dtype=jnp.int32)[:, None] + delta[1]
    src_c = jnp.arange(cols, dtype=jnp.int32)[None, :] + delta[0]
    inside = active & (src_r >= 0) & (src_r < rows) & (src_c >= 0) & (src_c < cols)
    gathered = occ[jnp.clip(src_r, 0, rows - 1), jnp.clip(src_c, 0, cols - 1)]
    return jnp.where(inside, gathered, 0.0)


def _scan_hit_mask(ranges: jax.Array, range_min: jax.Array, range_max: jax.Array,
                   pose: jax.Array, origin_cells: jax.Array, spec: GridConfig) -> jax.Array:
    rows, cols = spec.shape
    angles = jnp.asarray(_beam_angles(spec.angle_min, spec.angle_max, spec.num_beams))
    lp = spec.lidar_pose
    c_p, s_p = jnp.cos(pose[2]), jnp.sin(pose[2])
    sx = pose[0] + c_p * lp[0] - s_p * lp[1]
    sy = pose[1] + s_p * lp[0] + c_p * lp[1]
    syaw = pose[2] + lp[2]

    min_r = jnp.maximum(range_min, spec.min_hit_range)
    valid = jnp.isfinite(ranges) & (ranges > 0.0) & (ranges >= min_r) & (ranges <= range_max)
    safe_r = jnp.where(valid, ranges, 0.0)
    theta = syaw + angles
    hx = sx + safe_r * jnp.cos(theta)
    hy = sy + safe_r * jnp.sin(theta)

    col = jnp.floor(hx / spec.resolution).astype(jnp.int32) - origin_cells[0]
    row = jnp.floor(hy / spec.resolution).astype(jnp.int32) - origin_cells[1]
    inside = valid & (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
    flat_idx = jnp.where(inside, row * cols + col, rows * cols)
    return jnp.zeros(rows * cols + 1, dtype=jnp.bool_).at[flat_idx].set(True)[:-1].reshape(rows, cols)


def capped_distance(occupied: jax.Array, spec: GridConfig) -> jax.Array:
    """Exact capped 2D Euclidean distance via two separable 1D passes."""
    rows, cols = spec.shape
    res = np.float32(spec.resolution)
    cap = np.float32(spec.distance_cap)
    cap_sq = cap * cap
    radius = int(np.ceil(spec.distance_cap / spec.resolution))

    d2 = jnp.where(occupied, np.float32(0.0), cap_sq)
    padded_r = jnp.pad(d2, ((radius, radius), (0, 0)), constant_values=cap_sq)

    def row_pass(offset, best):
        dr = offset - radius
        shifted = jax.lax.dynamic_slice(padded_r, (offset, 0), (rows, cols))
        cand = shifted + jnp.asarray(dr * res, jnp.float32) ** 2
        return jnp.minimum(best, cand)

    d2 = jax.lax.fori_loop(0, 2 * radius + 1, row_pass, d2)
    padded_c = jnp.pad(d2, ((0, 0), (radius, radius)), constant_values=cap_sq)

    def col_pass(offset, best):
        dc = offset - radius
        shifted = jax.lax.dynamic_slice(padded_c, (0, offset), (rows, cols))
        cand = shifted + jnp.asarray(dc * res, jnp.float32) ** 2
        return jnp.minimum(best, cand)

    d2 = jax.lax.fori_loop(0, 2 * radius + 1, col_pass, d2)
    return jnp.sqrt(jnp.minimum(d2, cap_sq))


def _integrate_scan(grid: OccupancyGrid, ranges: jax.Array, range_min: jax.Array,
                    range_max: jax.Array, pose: jax.Array, scan_id: jax.Array,
                    reset: jax.Array) -> OccupancyGrid:
    spec = grid.spec
    new_origin = _target_origin_cells(pose, spec)
    shifted = _shift_grid(grid.occ, grid.origin_cells, new_origin, grid.has_origin & ~reset)
    hits = _scan_hit_mask(ranges, range_min, range_max, pose, new_origin, spec)
    occ = jnp.clip(shifted * spec.decay + jnp.where(hits, spec.hit_inc, 0.0), 0.0, 1.0)
    dist = capped_distance(occ >= spec.occ_threshold, spec)
    return replace(grid, occ=occ, free_distance=dist, origin_cells=new_origin,
                   has_origin=jnp.bool_(True), last_scan_id=scan_id)


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=('occ', 'free_distance', 'origin_cells', 'has_origin', 'last_scan_id'),
    meta_fields=('spec',),
)
@dataclass(frozen=True, eq=False)
class OccupancyGrid:
    """World-aligned rolling occupancy grid in [row=y, col=x] layout."""
    spec: GridConfig
    occ: jax.Array
    free_distance: jax.Array
    origin_cells: jax.Array
    has_origin: jax.Array
    last_scan_id: jax.Array

    @classmethod
    def create(cls, *, lidar_pose=(0.0, 0.0, 0.0), **settings) -> OccupancyGrid:
        spec = GridConfig(lidar_pose=tuple(lidar_pose), **settings)
        return cls(
            spec,
            jnp.zeros(spec.shape, jnp.float32),
            jnp.full(spec.shape, spec.distance_cap, jnp.float32),
            jnp.zeros(2, jnp.int32),
            jnp.bool_(False),
            jnp.int32(-1),
        )

    @property
    def origin_m(self) -> jax.Array:
        return self.origin_cells.astype(jnp.float32) * self.spec.resolution

    @property
    def occupied(self) -> jax.Array:
        return self.occ >= self.spec.occ_threshold

    @jax.jit
    def from_scan(self, ranges, range_max=jnp.inf, *, range_min=0.0, pose=None,
                  scan_id=None, reset=False) -> OccupancyGrid:
        """Update occupancy and distance field when a newer scan arrives (or on reset)."""
        ranges = jnp.asarray(ranges, jnp.float32)
        if ranges.shape != (self.spec.num_beams,):
            raise ValueError(f'expected ({self.spec.num_beams},) ranges, received {ranges.shape}')
        pose_arr = jnp.zeros(3, jnp.float32) if pose is None else jnp.asarray(pose, jnp.float32)[:3]
        range_min_arr = jnp.asarray(range_min, jnp.float32)
        range_max_arr = jnp.asarray(range_max, jnp.float32)
        scan_id_arr = self.last_scan_id + 1 if scan_id is None else jnp.asarray(scan_id, jnp.int32)
        reset_arr = jnp.asarray(reset, jnp.bool_)

        def on_new_scan(g):
            return _integrate_scan(g, ranges, range_min_arr, range_max_arr, pose_arr, scan_id_arr, reset_arr)

        def on_same_scan(g):
            return jax.lax.cond(
                reset_arr,
                lambda x: replace(
                    x,
                    occ=jnp.zeros_like(x.occ),
                    free_distance=jnp.full_like(x.free_distance, x.spec.distance_cap),
                    has_origin=jnp.bool_(False),
                    last_scan_id=jnp.int32(-1),
                ),
                lambda x: x,
                g,
            )

        return jax.lax.cond(scan_id_arr > self.last_scan_id, on_new_scan, on_same_scan, self)

    def _lookup_indices(self, pos: jax.Array):
        rows, cols = self.spec.shape
        col = jnp.floor(pos[..., 0] / self.spec.resolution).astype(jnp.int32) - self.origin_cells[0]
        row = jnp.floor(pos[..., 1] / self.spec.resolution).astype(jnp.int32) - self.origin_cells[1]
        inside = self.has_origin & (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
        return jnp.clip(row, 0, rows - 1), jnp.clip(col, 0, cols - 1), inside

    def clearance(self, pos: jax.Array) -> jax.Array:
        """Capped distance [m] to nearest occupied cell for world XY coordinates."""
        row, col, inside = self._lookup_indices(pos)
        return jnp.where(inside, self.free_distance[row, col], self.spec.distance_cap)

    def is_free(self, pos: jax.Array) -> jax.Array:
        """True if world XY coordinates lie outside the inflated obstacle zone."""
        return self.clearance(pos) >= self.spec.inflation_radius

    def contains(self, pos: jax.Array) -> jax.Array:
        """True if world XY coordinates lie inside the active rolling grid."""
        _, _, inside = self._lookup_indices(pos)
        return inside


def required_grid_span(cfg, *, margin: float | None = None) -> float:
    """Minimum square grid span [m] so MAX_SPEED rollouts stay inside the grid."""
    horizon_s = float(cfg.H) * float(cfg.DT)
    delay_s = max(float(getattr(cfg, 'STEERING_DELAY_S', 0.0)),
                  float(getattr(cfg, 'DELAY_COMPENSATION', 0.0)))
    if margin is None:
        margin = max(1.0, float(getattr(cfg, 'CORRIDOR_R_MAX', 0.0)) + 0.5)
    if not math.isfinite(margin) or margin < 0.0:
        raise ValueError('grid margin must be finite and nonnegative')
    reach = max(float(cfg.MAX_SPEED), 0.0) * (horizon_s + delay_s) + float(margin)
    return 2.0 * reach


def size_grid_for_horizon(settings: dict, cfg, *, margin: float | None = None) -> dict:
    """Expand grid width and height when smaller than the MAX_SPEED rollout reach."""
    min_span = required_grid_span(cfg, margin=margin)
    sized = dict(settings)
    for axis in ('width', 'height'):
        configured = sized.get(axis, min_span)
        if not math.isfinite(configured) or configured <= 0.0:
            raise ValueError(f'grid {axis} must be finite and positive')
        sized[axis] = max(float(configured), min_span)
    return sized
