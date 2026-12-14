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


def nearest_plan_step(states, position, max_step):
    """Index of the planned point nearest the car, searched up to max_step."""
    distances = np.linalg.norm(states[:max_step + 1, :2] - position, axis=1)
    return int(np.argmin(distances))


def drop_passed_steps(values, count):
    """Start a horizon array `count` steps later, holding its last value to fill the end."""
    return np.concatenate((values[count:], np.repeat(values[-1:], count, axis=0)))


def align_corridor_horizon(states, controls, corridor, x0, cfg):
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
    clamped, first_invalid = clamp_corridor_tail((centers, radii))
    return states, controls, clamped, k0, first_invalid
