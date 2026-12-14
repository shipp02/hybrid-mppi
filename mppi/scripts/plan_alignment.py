"""Host-side alignment of an MPPI plan and its corridor to where the car is now."""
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


def nearest_plan_step(states, position, max_step):
    """Index of the planned point nearest the car, searched up to max_step."""
    distances = np.linalg.norm(states[:max_step + 1, :2] - position, axis=1)
    return int(np.argmin(distances))


def drop_passed_steps(values, count):
    """Start a horizon array `count` steps later, holding its last value to fill the end."""
    return np.concatenate((values[count:], np.repeat(values[-1:], count, axis=0)))


def align_corridor_horizon(states, controls, corridor, x0, cfg, *, grid_snapshot=None):
    """Start an MPPI plan at its point nearest the car and clamp the corridor tail."""
    states = np.asarray(states, dtype=float)
    controls = np.asarray(controls, dtype=float)
    position = np.asarray(x0[:2], dtype=float)
    if states.shape != (cfg.H + 1, 4) or controls.shape != (cfg.H, 2):
        raise ValueError('Invalid tracker state/control horizon dimensions')
    if not all(np.isfinite(value).all() for value in (states, controls, position)):
        raise ValueError('Non-finite tracker input')
    centers, radii = (np.asarray(value, dtype=float) for value in corridor)
    if centers.shape != (cfg.H + 1, 2) or radii.shape != (cfg.H + 1,):
        raise ValueError('Invalid corridor horizon dimensions')
    k0 = nearest_plan_step(states, position, min(cfg.H - 1, cfg.CORRIDOR_MAX_SHIFT_STEPS))
    states, controls, centers, radii = (
        drop_passed_steps(value, k0) for value in (states, controls, centers, radii))
    if grid_snapshot is not None:
        centers, radii = reevaluate_corridor_radii(centers, radii, grid_snapshot, cfg, x0=x0)
    clamped, first_invalid = clamp_corridor_tail((centers, radii))
    return states, controls, clamped, k0, first_invalid
