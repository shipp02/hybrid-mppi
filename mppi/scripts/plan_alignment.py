"""Host-side alignment of an MPPI plan and its corridor to the solve time."""
import math

import numpy as np


def align_yaw(states, yaw0):
    """Continuous yaw, shifted by whole turns to sit next to the measured yaw."""
    states = states.copy()
    states[:, 2] = np.unwrap(states[:, 2])
    states[:, 2] += 2 * np.pi * np.round((yaw0 - states[0, 2]) / (2 * np.pi))
    return states


def clamp_corridor_tail(corridor):
    """Reject invalid start circles and hold the last positive circle at an invalid tail."""
    centers, radii = (np.array(value, dtype=float, copy=True) for value in corridor)
    if centers.ndim != 2 or centers.shape[1] != 2 or radii.shape != (len(centers),):
        raise ValueError('Invalid corridor horizon dimensions')
    if not (np.isfinite(centers).all() and np.isfinite(radii).all()):
        raise ValueError('Non-finite corridor')
    invalid = np.flatnonzero(radii <= 0.0)
    if invalid.size == 0:
        return (centers, radii), None
    first_invalid = int(invalid[0])
    if first_invalid == 0:
        raise ValueError('Invalid corridor: non-positive radius at horizon start')
    centers[first_invalid:] = centers[first_invalid - 1]
    radii[first_invalid:] = radii[first_invalid - 1]
    return (centers, radii), first_invalid


def _project_arc_length(polyline, point):
    """Project 2D point onto polyline and return (arc_lengths, projected_s)."""
    diffs = np.diff(polyline, axis=0)
    ds = np.hypot(diffs[:, 0], diffs[:, 1])
    s = np.r_[0.0, np.cumsum(ds)]
    l2 = np.sum(diffs ** 2, axis=1)
    valid = l2 > 1e-12
    t = np.zeros_like(l2)
    t[valid] = np.clip(np.sum((point - polyline[:-1][valid]) * diffs[valid], axis=1) / l2[valid], 0.0, 1.0)
    proj = polyline[:-1] + t[:, None] * diffs
    nearest = int(np.argmin(np.linalg.norm(proj - point, axis=1)))
    return s, float(s[nearest] + t[nearest] * ds[nearest])


def _interpolate_horizon(states, controls, centers, radii, t_start, cfg):
    """Continuously interpolate state, control, and corridor arrays from t_start."""
    t_grid = np.arange(cfg.H + 1, dtype=float) * cfg.DT
    t_query = np.minimum(t_start + t_grid, t_grid[-1])
    unwrapped = align_yaw(states, states[0, 2])
    interp_states = np.column_stack([np.interp(t_query, t_grid, unwrapped[:, col]) for col in range(4)])
    interp_centers = np.column_stack([np.interp(t_query, t_grid, centers[:, col]) for col in range(2)])
    interp_radii = np.interp(t_query, t_grid, radii)
    t_u = np.arange(cfg.H, dtype=float) * cfg.DT
    t_u_query = np.minimum(t_start + t_u, t_u[-1])
    interp_controls = np.column_stack([np.interp(t_u_query, t_u, controls[:, col]) for col in range(2)])
    return interp_states, interp_controls, interp_centers, interp_radii


def grid_clearance_host(points, free_distance, origin_cells, resolution, distance_cap):
    """Fast host-side NumPy clearance lookup matching OccupancyGrid.clearance."""
    rows, cols = free_distance.shape
    col = np.floor(points[:, 0] / resolution).astype(int) - int(origin_cells[0])
    row = np.floor(points[:, 1] / resolution).astype(int) - int(origin_cells[1])
    inside = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
    dist = np.where(
        inside,
        free_distance[np.clip(row, 0, rows - 1), np.clip(col, 0, cols - 1)],
        distance_cap,
    )
    return dist, inside


def reevaluate_corridor_radii(centers, radii, grid_snapshot, cfg, *, x0=None, anchor_stages=4):
    """Re-evaluate corridor radii against fresh grid, anchoring stage 0 to x0 when clear."""
    free_dist, origin_cells, resolution, inflation, distance_cap, has_origin = grid_snapshot
    if not has_origin:
        return centers, radii
    centers = np.array(centers, dtype=float, copy=True)
    if x0 is not None and anchor_stages > 0:
        x0_pt = np.asarray(x0[:2], dtype=float).reshape(1, 2)
        d0, in0 = grid_clearance_host(x0_pt, free_dist, origin_cells, resolution, distance_cap)
        if in0[0] and d0[0] > inflation:
            delta = x0_pt[0] - centers[0]
            count = min(anchor_stages, len(centers))
            weights = np.linspace(1.0, 0.0, count + 1)[:-1]
            centers[:count] += weights[:, None] * delta
    dist, inside = grid_clearance_host(centers, free_dist, origin_cells, resolution, distance_cap)
    room = dist - inflation
    tail = np.arange(len(centers)) > 0
    fresh_radii = np.where(
        inside & (room > 0.0),
        np.minimum(room, cfg.CORRIDOR_R_MAX),
        np.where(tail & ~inside, cfg.CORRIDOR_R_MAX, 0.0),
    )
    return centers, fresh_radii


def align_corridor_horizon(states, controls, corridor, elapsed_s, cfg, *,
                           x0=None, continuous=False, grid_snapshot=None):
    """Shift an MPPI plan by elapsed time (discrete or continuous arc-length) and clamp tail."""
    states = np.asarray(states, dtype=float)
    controls = np.asarray(controls, dtype=float)
    if states.shape != (cfg.H + 1, 4) or controls.shape != (cfg.H, 2):
        raise ValueError('Invalid tracker state/control horizon dimensions')
    if not (np.isfinite(states).all() and np.isfinite(controls).all()):
        raise ValueError('Non-finite tracker input')
    if not math.isfinite(elapsed_s) or elapsed_s < 0.0:
        raise ValueError('Plan elapsed time must be finite and nonnegative')
    centers, radii = (np.asarray(value, dtype=float) for value in corridor)
    if centers.shape != (cfg.H + 1, 2) or radii.shape != (cfg.H + 1,):
        raise ValueError('Invalid corridor horizon dimensions')
    max_shift_steps = min(cfg.H - 1, cfg.CORRIDOR_MAX_SHIFT_STEPS)
    if continuous:
        t_grid = np.arange(cfg.H + 1, dtype=float) * cfg.DT
        max_shift_s = max_shift_steps * cfg.DT
        t_start = min(elapsed_s, max_shift_s)
        if x0 is not None:
            s, s_proj = _project_arc_length(states[:, :2], np.asarray(x0[:2], dtype=float))
            if s[-1] > 1e-4:
                t_start = float(np.clip(np.interp(s_proj, s, t_grid), 0.0, max_shift_s))
        k0 = min(math.floor(t_start / cfg.DT), max_shift_steps)
        if t_start > 0.0:
            states, controls, centers, radii = _interpolate_horizon(
                states, controls, centers, radii, t_start, cfg)
    else:
        k0 = min(math.floor(elapsed_s / cfg.DT), max_shift_steps)
        if k0 > 0:
            states = np.vstack((states[k0:], np.repeat(states[-1:], k0, axis=0)))
            controls = np.vstack((controls[k0:], np.repeat(controls[-1:], k0, axis=0)))
            centers = np.vstack((centers[k0:], np.repeat(centers[-1:], k0, axis=0)))
            radii = np.concatenate((radii[k0:], np.repeat(radii[-1:], k0)))
    if grid_snapshot is not None:
        centers, radii = reevaluate_corridor_radii(centers, radii, grid_snapshot, cfg, x0=x0)
    clamped, first_invalid = clamp_corridor_tail((centers, radii))
    return states, controls, clamped, k0, first_invalid
