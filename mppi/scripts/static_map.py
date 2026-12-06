"""Static map Euclidean Distance Transform (EDT): host construction and GPU bilinear lookup.

Computes the EDT once on the host when /map arrives, keeps a CPU array for O(N_beams)
scan subtraction, and provides an immutable JAX pytree (`StaticMap`) for smooth
bilinear clearance queries on device.
"""
from __future__ import annotations

from dataclasses import dataclass
import functools

import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import distance_transform_edt


@dataclass(frozen=True)
class StaticMapSpec:
    """Static metadata for a StaticMap EDT grid."""

    resolution: float = 0.05
    inflation_radius: float = 0.30
    distance_cap: float = 2.0
    occupied_thresh: int = 50
    unknown_is_occupied: bool = False
    outside_value: float = 0.0

    def __post_init__(self) -> None:
        if self.resolution <= 0.0 or not np.isfinite(self.resolution):
            raise ValueError("resolution must be finite and positive")
        if self.inflation_radius < 0.0 or not np.isfinite(self.inflation_radius):
            raise ValueError("inflation_radius must be finite and nonnegative")
        if self.distance_cap <= 0.0 or not np.isfinite(self.distance_cap):
            raise ValueError("distance_cap must be finite and positive")
        if self.outside_value < 0.0 or not np.isfinite(self.outside_value):
            raise ValueError("outside_value must be finite and nonnegative")


def _occupied_mask(grid: np.ndarray, spec: StaticMapSpec) -> np.ndarray:
    """Boolean mask of wall/obstacle cells from a ROS-style occupancy grid."""
    occ = grid > spec.occupied_thresh
    if spec.unknown_is_occupied:
        occ = occ | (grid < 0)
    return occ


def compute_edt(
    occupancy: np.ndarray,
    resolution: float,
    *,
    distance_cap: float = 2.0,
    occupied_thresh: int = 50,
    unknown_is_occupied: bool = False,
) -> np.ndarray:
    """Compute capped Euclidean distance [m] to the nearest occupied cell."""
    grid = np.asarray(occupancy)
    if grid.ndim != 2 or grid.size == 0:
        raise ValueError(f"expected non-empty 2D occupancy grid, got shape {grid.shape}")
    spec = StaticMapSpec(
        resolution=resolution,
        distance_cap=distance_cap,
        occupied_thresh=occupied_thresh,
        unknown_is_occupied=unknown_is_occupied,
    )
    occ = _occupied_mask(grid, spec)
    if not np.any(occ):
        return np.full(grid.shape, distance_cap, dtype=np.float32)
    if np.all(occ):
        return np.zeros(grid.shape, dtype=np.float32)
    dist = distance_transform_edt(~occ) * float(resolution)
    return np.minimum(dist, distance_cap).astype(np.float32)


def _ros_origin_tuple(msg) -> tuple[float, float, float]:
    """Extract (ox, oy, oyaw) from a nav_msgs/OccupancyGrid message."""
    p = msg.info.origin.position
    q = msg.info.origin.orientation
    oyaw = float(np.arctan2(2.0 * (q.w * q.z + q.x * q.y),
                            1.0 - 2.0 * (q.y * q.y + q.z * q.z)))
    return (float(p.x), float(p.y), oyaw)


@dataclass(frozen=True)
class HostStaticMap:
    """CPU-side EDT distance grid for fast O(N_beams) scan subtraction."""

    spec: StaticMapSpec
    dist: np.ndarray               # (H_m, W_m) float32
    origin: tuple[float, float, float]

    def distances_at(self, xy_world: np.ndarray) -> np.ndarray:
        """Nearest-cell EDT distance [m] at world (..., 2) points; outside_value out of bounds."""
        pts = np.asarray(xy_world, dtype=np.float64)
        ox, oy, oyaw = self.origin
        dx = pts[..., 0] - ox
        dy = pts[..., 1] - oy
        c, s = np.cos(oyaw), np.sin(oyaw)
        inv_res = 1.0 / self.spec.resolution
        col = np.floor((c * dx + s * dy) * inv_res).astype(np.intp)
        row = np.floor((-s * dx + c * dy) * inv_res).astype(np.intp)
        h_m, w_m = self.dist.shape
        in_bounds = (col >= 0) & (col < w_m) & (row >= 0) & (row < h_m)
        out = np.full(in_bounds.shape, self.spec.outside_value, dtype=np.float32)
        if pts.ndim == 1:
            return out if not in_bounds else np.asarray(self.dist[row, col], dtype=np.float32)
        out[in_bounds] = self.dist[row[in_bounds], col[in_bounds]]
        return out

    def distance_at_point(self, x: float, y: float) -> float:
        """Fast scalar nearest-cell EDT distance [m] at a single world (x, y) point."""
        ox, oy, oyaw = self.origin
        dx = x - ox
        dy = y - oy
        c, s = np.cos(oyaw), np.sin(oyaw)
        inv_res = 1.0 / self.spec.resolution
        col = int(np.floor((c * dx + s * dy) * inv_res))
        row = int(np.floor((-s * dx + c * dy) * inv_res))
        h_m, w_m = self.dist.shape
        if 0 <= row < h_m and 0 <= col < w_m:
            return float(self.dist[row, col])
        return float(self.spec.outside_value)

    def to_device(self, device=None) -> "StaticMap":
        """Create an immutable JAX StaticMap pytree (optionally placed on `device`)."""
        smap = StaticMap(
            spec=self.spec,
            dist=jnp.asarray(self.dist, dtype=jnp.float32),
            origin=jnp.asarray(self.origin, dtype=jnp.float32),
        )
        return smap if device is None else jax.device_put(smap, device)

    @classmethod
    def from_occupancy_grid(
        cls,
        occupancy: np.ndarray,
        resolution: float,
        origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
        *,
        inflation_radius: float = 0.30,
        distance_cap: float = 2.0,
        occupied_thresh: int = 50,
        unknown_is_occupied: bool = False,
        outside_value: float = 0.0,
    ) -> "HostStaticMap":
        spec = StaticMapSpec(
            resolution=float(resolution),
            inflation_radius=float(inflation_radius),
            distance_cap=float(distance_cap),
            occupied_thresh=int(occupied_thresh),
            unknown_is_occupied=bool(unknown_is_occupied),
            outside_value=float(outside_value),
        )
        dist = compute_edt(
            occupancy,
            spec.resolution,
            distance_cap=spec.distance_cap,
            occupied_thresh=spec.occupied_thresh,
            unknown_is_occupied=spec.unknown_is_occupied,
        )
        return cls(spec=spec, dist=dist, origin=tuple(float(v) for v in origin))

    @classmethod
    def from_ros_occupancy_grid(
        cls,
        msg,
        *,
        inflation_radius: float = 0.30,
        distance_cap: float = 2.0,
        occupied_thresh: int = 50,
        unknown_is_occupied: bool = False,
        outside_value: float = 0.0,
    ) -> "HostStaticMap":
        width, height = int(msg.info.width), int(msg.info.height)
        grid = np.asarray(msg.data, dtype=np.int16).reshape((height, width))
        return cls.from_occupancy_grid(
            grid,
            float(msg.info.resolution),
            _ros_origin_tuple(msg),
            inflation_radius=inflation_radius,
            distance_cap=distance_cap,
            occupied_thresh=occupied_thresh,
            unknown_is_occupied=unknown_is_occupied,
            outside_value=outside_value,
        )

    @classmethod
    def empty(
        cls,
        *,
        resolution: float = 1.0,
        inflation_radius: float = 0.30,
        distance_cap: float = 2.0,
    ) -> "HostStaticMap":
        """Mapless fallback returning `distance_cap` clearance everywhere."""
        spec = StaticMapSpec(
            resolution=float(resolution),
            inflation_radius=float(inflation_radius),
            distance_cap=float(distance_cap),
            outside_value=float(distance_cap),
        )
        dist = np.full((2, 2), distance_cap, dtype=np.float32)
        return cls(spec=spec, dist=dist, origin=(0.0, 0.0, 0.0))

    @classmethod
    def from_obstacles(
        cls,
        obstacles_xy: np.ndarray,
        *,
        radius: float = 0.0,
        resolution: float = 0.05,
        padding: float = 5.0,
        inflation_radius: float = 0.30,
        distance_cap: float = 2.0,
        outside_value: float | None = None,
    ) -> "HostStaticMap":
        """Build a StaticMap from (M, 2) world points (or (M, 3) [x, y, radius] circles)."""
        pts = np.asarray(obstacles_xy, dtype=np.float64)
        if pts.size == 0:
            return cls.empty(
                resolution=resolution,
                inflation_radius=inflation_radius,
                distance_cap=distance_cap,
            )
        if pts.ndim != 2 or pts.shape[1] not in (2, 3):
            raise ValueError(f"expected (M, 2) or (M, 3) obstacles, got shape {pts.shape}")
        radii = pts[:, 2] if pts.shape[1] == 3 else np.full(len(pts), float(radius), dtype=np.float64)
        max_r = float(np.max(radii))
        pad = float(padding) + max_r + float(distance_cap)
        xmin, ymin = np.min(pts[:, :2], axis=0) - pad
        xmax, ymax = np.max(pts[:, :2], axis=0) + pad
        width = max(2, int(np.ceil((xmax - xmin) / resolution)))
        height = max(2, int(np.ceil((ymax - ymin) / resolution)))
        occ = np.zeros((height, width), dtype=bool)
        if np.all(radii <= 0.5 * resolution):
            cols = np.clip(np.floor((pts[:, 0] - xmin) / resolution).astype(np.intp), 0, width - 1)
            rows = np.clip(np.floor((pts[:, 1] - ymin) / resolution).astype(np.intp), 0, height - 1)
            occ[rows, cols] = True
            dist = distance_transform_edt(~occ) * float(resolution)
            if max_r > 0.0:
                dist = np.maximum(dist - max_r, 0.0)
        else:
            cx = xmin + (np.arange(width) + 0.5) * resolution
            cy = ymin + (np.arange(height) + 0.5) * resolution
            gx, gy = np.meshgrid(cx, cy)
            min_signed = np.full((height, width), np.inf, dtype=np.float64)
            for (ox, oy), r_obs in zip(pts[:, :2], radii):
                d = np.hypot(gx - ox, gy - oy) - r_obs
                min_signed = np.minimum(min_signed, d)
            dist = np.maximum(min_signed, 0.0)
        dist = np.minimum(dist, distance_cap).astype(np.float32)
        out_val = float(distance_cap) if outside_value is None else float(outside_value)
        spec = StaticMapSpec(
            resolution=float(resolution),
            inflation_radius=float(inflation_radius),
            distance_cap=float(distance_cap),
            outside_value=out_val,
        )
        return cls(spec=spec, dist=dist, origin=(float(xmin), float(ymin), 0.0))


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=("dist", "origin"),
    meta_fields=("spec",),
)
@dataclass(frozen=True, eq=False)
class StaticMap:
    """Immutable JAX pytree holding the precomputed /map EDT for smooth device queries."""

    spec: StaticMapSpec
    dist: jax.Array    # (H_m, W_m) float32 Euclidean distance to nearest wall [m]
    origin: jax.Array  # (3,) float32 [ox, oy, oyaw]

    def clearance(self, xy_world: jax.Array) -> jax.Array:
        """Bilinear EDT distance [m] at world (..., 2) points; outside_value outside the map."""
        xy = jnp.asarray(xy_world, dtype=jnp.float32)
        dx = xy[..., 0] - self.origin[0]
        dy = xy[..., 1] - self.origin[1]
        oyaw = self.origin[2]
        c, s = jnp.cos(oyaw), jnp.sin(oyaw)
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        h_m, w_m = self.dist.shape
        res = self.spec.resolution
        in_bounds = (lx >= 0.0) & (lx < w_m * res) & (ly >= 0.0) & (ly < h_m * res)
        gx = jnp.clip(lx / res - 0.5, 0.0, float(w_m - 1))
        gy = jnp.clip(ly / res - 0.5, 0.0, float(h_m - 1))
        c0 = jnp.clip(jnp.floor(gx).astype(jnp.int32), 0, w_m - 1)
        r0 = jnp.clip(jnp.floor(gy).astype(jnp.int32), 0, h_m - 1)
        c1 = jnp.minimum(c0 + 1, w_m - 1)
        r1 = jnp.minimum(r0 + 1, h_m - 1)
        fx = gx - c0
        fy = gy - r0
        v00 = self.dist[r0, c0]
        v01 = self.dist[r0, c1]
        v10 = self.dist[r1, c0]
        v11 = self.dist[r1, c1]
        interp = ((1.0 - fy) * ((1.0 - fx) * v00 + fx * v01)
                  + fy * ((1.0 - fx) * v10 + fx * v11))
        return jnp.where(in_bounds, interp, jnp.float32(self.spec.outside_value))

    def is_free(self, xy_world: jax.Array) -> jax.Array:
        """Outside every inflated static obstacle."""
        return self.clearance(xy_world) >= self.spec.inflation_radius

    def to_host(self) -> HostStaticMap:
        """Copy EDT array back to a CPU-only HostStaticMap view."""
        origin_np = np.asarray(jax.device_get(self.origin), dtype=np.float64)
        return HostStaticMap(
            spec=self.spec,
            dist=np.asarray(jax.device_get(self.dist), dtype=np.float32),
            origin=(float(origin_np[0]), float(origin_np[1]), float(origin_np[2])),
        )

    @classmethod
    def from_host(cls, host_map: HostStaticMap, device=None) -> "StaticMap":
        return host_map.to_device(device=device)

    @classmethod
    def from_occupancy_grid(
        cls,
        occupancy: np.ndarray,
        resolution: float,
        origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
        *,
        inflation_radius: float = 0.30,
        distance_cap: float = 2.0,
        occupied_thresh: int = 50,
        unknown_is_occupied: bool = False,
        outside_value: float = 0.0,
        device=None,
    ) -> "StaticMap":
        host_map = HostStaticMap.from_occupancy_grid(
            occupancy,
            resolution,
            origin,
            inflation_radius=inflation_radius,
            distance_cap=distance_cap,
            occupied_thresh=occupied_thresh,
            unknown_is_occupied=unknown_is_occupied,
            outside_value=outside_value,
        )
        return host_map.to_device(device=device)

    @classmethod
    def from_ros_occupancy_grid(
        cls,
        msg,
        *,
        inflation_radius: float = 0.30,
        distance_cap: float = 2.0,
        occupied_thresh: int = 50,
        unknown_is_occupied: bool = False,
        outside_value: float = 0.0,
        device=None,
    ) -> "StaticMap":
        host_map = HostStaticMap.from_ros_occupancy_grid(
            msg,
            inflation_radius=inflation_radius,
            distance_cap=distance_cap,
            occupied_thresh=occupied_thresh,
            unknown_is_occupied=unknown_is_occupied,
            outside_value=outside_value,
        )
        return host_map.to_device(device=device)

    @classmethod
    def empty(
        cls,
        *,
        resolution: float = 1.0,
        inflation_radius: float = 0.30,
        distance_cap: float = 2.0,
        device=None,
    ) -> "StaticMap":
        return HostStaticMap.empty(
            resolution=resolution,
            inflation_radius=inflation_radius,
            distance_cap=distance_cap,
        ).to_device(device=device)

    @classmethod
    def from_obstacles(
        cls,
        obstacles_xy: np.ndarray,
        *,
        radius: float = 0.0,
        resolution: float = 0.05,
        padding: float = 5.0,
        inflation_radius: float = 0.30,
        distance_cap: float = 2.0,
        outside_value: float | None = None,
        device=None,
    ) -> "StaticMap":
        return HostStaticMap.from_obstacles(
            obstacles_xy,
            radius=radius,
            resolution=resolution,
            padding=padding,
            inflation_radius=inflation_radius,
            distance_cap=distance_cap,
            outside_value=outside_value,
        ).to_device(device=device)
