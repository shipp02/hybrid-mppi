"""Local obstacle grid built from one LiDAR scan.

The grid lives in the frame of the pose the scan was taken at (+forward, +left) and
holds, per cell, the distance to the nearest scan hit. Nothing is accumulated over
time: an obstacle is in the grid from the first scan that sees it. (A log-odds grid
that fused scans needed several hits to turn a previously free cell into an
obstacle, and never got them while the car moved: close obstacles vanished.)
"""
from __future__ import annotations

import functools
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np

UNKNOWN, FREE, OCCUPIED = 1, 2, 3  # cell categories for visualization
MIN_RANGE = 0.05  # [m] shorter readings are no-return codes (the SICK TiM reports 0.002)


@dataclass(frozen=True)
class GridConfig:
    width: float = 3.0
    height: float = 10.0
    middle: tuple[float, float] = (1.5, 1.0)   # (left, forward) offset of the robot in the window
    resolution: float = 0.05
    inflation_radius: float = 0.30
    distance_cap: float = 1.0
    angle_min: float = -2.35
    angle_max: float = 2.35
    num_beams: int = 180
    lidar_pose: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if self.width <= 0.0 or self.height <= 0.0 or self.resolution <= 0.0:
            raise ValueError("width, height, and resolution must be positive")
        if self.inflation_radius < 0.0 or self.distance_cap <= 0.0:
            raise ValueError("inflation_radius must be >= 0 and distance_cap > 0")
        if self.angle_min >= self.angle_max or self.num_beams < 2:
            raise ValueError("need angle_min < angle_max and num_beams >= 2")

    @property
    def shape(self) -> tuple[int, int]:
        return (int(np.ceil(self.height / self.resolution)), int(np.ceil(self.width / self.resolution)))


@functools.lru_cache(maxsize=None)
def _distance_stencil(cfg: GridConfig):
    """Cell offsets within distance_cap and their distances."""
    r = int(np.ceil(cfg.distance_cap / cfg.resolution))
    i, j = np.mgrid[-r:r + 1, -r:r + 1]
    dists = np.hypot(i, j) * cfg.resolution
    mask = dists <= (cfg.distance_cap + 1e-5)
    return i[mask], j[mask], dists[mask]


@functools.lru_cache(maxsize=None)
def _polar(cfg: GridConfig):
    """Per cell: range from the sensor, index of the beam through it, inside the field of view."""
    rows_n, cols_n = cfg.shape
    forward = (np.arange(rows_n) + 0.5) * cfg.resolution - cfg.middle[1]
    left = (np.arange(cols_n) + 0.5) * cfg.resolution - cfg.middle[0]
    f, l = np.meshgrid(forward, left, indexing="ij")
    sensor_forward, sensor_left, sensor_yaw = cfg.lidar_pose
    df, dl = f - sensor_forward, l - sensor_left
    c, s = np.cos(sensor_yaw), np.sin(sensor_yaw)
    f, l = c * df + s * dl, -s * df + c * dl
    inc = (cfg.angle_max - cfg.angle_min) / (cfg.num_beams - 1)
    beam = np.rint((np.arctan2(l, f) - cfg.angle_min) / inc).astype(int)
    in_fov = (beam >= 0) & (beam < cfg.num_beams)
    return np.hypot(f, l), np.clip(beam, 0, cfg.num_beams - 1), in_fov


@functools.partial(jax.jit, static_argnums=0)
def scan_to_grid(cfg: GridConfig, ranges: jax.Array):
    """Cell categories and capped distance to the nearest hit, from one scan."""
    rows_n, cols_n = cfg.shape
    cell_range, beam, in_fov = (jnp.asarray(a) for a in _polar(cfg))
    ranges = jnp.asarray(ranges, dtype=jnp.result_type(float))
    valid = jnp.isfinite(ranges) & (ranges > MIN_RANGE)
    safe = jnp.where(valid, ranges, 0.0)
    seen = in_fov & valid[beam]
    hit = seen & (jnp.abs(cell_range - safe[beam]) < cfg.resolution)
    free = seen & (cell_range < safe[beam] - cfg.resolution / 2.0)
    cells = jnp.where(hit, jnp.uint8(OCCUPIED), jnp.where(free, jnp.uint8(FREE), jnp.uint8(UNKNOWN)))

    stencil_rows, stencil_cols, stencil_dists = (jnp.asarray(a) for a in _distance_stencil(cfg))
    rows, cols = jnp.indices((rows_n, cols_n))

    @jax.vmap
    def distance_to_hit(r, c):
        nbr_r = jnp.clip(r + stencil_rows, 0, rows_n - 1)
        nbr_c = jnp.clip(c + stencil_cols, 0, cols_n - 1)
        return jnp.min(jnp.where(hit[nbr_r, nbr_c], stencil_dists, cfg.distance_cap))

    free_distance = distance_to_hit(rows.ravel(), cols.ravel()).reshape(rows_n, cols_n)
    return cells, free_distance


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=("cells", "free_distance", "pose"),
    meta_fields=("spec",),
)
@dataclass(frozen=True, eq=False)
class OccupancyGrid:
    """Immutable grid; arrays use [forward, left] indexing in the frame of `pose`."""

    spec: GridConfig
    cells: jax.Array          # UNKNOWN / FREE / OCCUPIED
    free_distance: jax.Array  # distance to the nearest hit, capped at distance_cap [m]
    pose: jax.Array           # world pose [x, y, yaw] the scan was taken at

    @classmethod
    def create(cls, *, lidar_pose=(0.0, 0.0, 0.0), **settings):
        """Fixed sensor geometry and an empty grid."""
        spec = GridConfig(lidar_pose=tuple(lidar_pose), **settings)
        return cls(
            spec=spec,
            cells=jnp.full(spec.shape, UNKNOWN, dtype=jnp.uint8),
            free_distance=jnp.full(spec.shape, spec.distance_cap, dtype=jnp.float32),
            pose=jnp.zeros(3, dtype=jnp.float32),
        )

    @jax.jit
    def from_scan(self, ranges, pose):
        """The grid of this scan, taken at world pose [x, y, yaw]."""
        ranges = jnp.asarray(ranges, dtype=jnp.result_type(float))
        if ranges.shape != (self.spec.num_beams,):
            raise ValueError(f"expected ({self.spec.num_beams},) LiDAR ranges, received {ranges.shape}")
        cells, free_distance = scan_to_grid(self.spec, ranges)
        return replace(self, cells=cells, free_distance=free_distance,
                       pose=jnp.asarray(pose, dtype=self.pose.dtype))

    def _indices(self, pos):
        """Nearest in-grid cell of grid-frame positions (out-of-grid positions clip to the edge)."""
        row = jnp.floor((pos[:, 0] + self.spec.middle[1]) / self.spec.resolution).astype(int)
        col = jnp.floor((pos[:, 1] + self.spec.middle[0]) / self.spec.resolution).astype(int)
        rows_n, cols_n = self.spec.shape
        return jnp.clip(row, 0, rows_n - 1), jnp.clip(col, 0, cols_n - 1)

    def clearance(self, pos: jax.Array) -> jax.Array:
        """Distance to the nearest hit, capped at distance_cap."""
        row, col = self._indices(pos)
        return self.free_distance[row, col]

    def is_free(self, pos: jax.Array) -> jax.Array:
        """Outside every inflated obstacle."""
        return self.clearance(pos) >= self.spec.inflation_radius
