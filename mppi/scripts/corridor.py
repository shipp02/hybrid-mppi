"""Clearance-based corridor around MPPI and optional spline projection helpers.

Hybrid MPPI-MPC after MPPI-IPDDP (Kim et al., arXiv 2208.02439): MPPI gives a
coarse plan, and balls B_r(c) around it softly constrain the smoothing MPC.
Corridor mode preserves MPPI speed targets without tracking race-line XY/yaw.

The paper inflates each ball by sampling (eq. 27). Here each ball keeps its center
on the plan, c_t = p_t, and takes the largest collision-free radius directly from
the LiDAR grid's clearance:

    r_t = min(r_max, clearance(p_t) - car radius)

the paper's solution when nothing pulls the center sideways. It is deterministic,
so the corridor does not jitter from one tick to the next.
"""
from functools import partial

import jax
import jax.numpy as jnp

def to_car_frame(xy, pose):
    """World [x, y] -> car [forward, left] at pose [x, y, yaw]."""
    c, s = jnp.cos(pose[2]), jnp.sin(pose[2])
    d = xy - pose[:2]
    return jnp.stack((c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]), axis=-1)


def corridor_centers_are_usable(centers, grid):
    """Require free in-grid start; allow free/unobserved out-of-grid tail centers."""
    in_grid = grid.contains(centers)
    tail = jnp.arange(centers.shape[0]) > 0
    return (in_grid | (grid.has_origin & tail)) & grid.is_free(centers)


@partial(jax.jit, static_argnames=('cfg',))
def plan_corridor(nominal, scan_pose, grid, cfg):
    """Ball centers ((H+1, 2), world) and radii ((H+1,)) along the MPPI plan.

    scan_pose is retained in the signature for caller compatibility; grid
    queries use world XY coordinates directly on the world-aligned rolling
    grid. In-grid blocked/zero-clearance centers and uninitialized or
    out-of-grid horizon starts get radius zero (rejected/clamped by the
    tracker). Out-of-grid tail centers keep their nominal XY center with
    CORRIDOR_R_MAX so rollouts past the local grid are not clamped to a
    stationary ball at the grid boundary.
    """
    del scan_pose
    centers = nominal[:, :2]
    clearance = grid.clearance(centers)
    room = clearance - grid.spec.inflation_radius
    in_grid = grid.contains(centers)
    tail = jnp.arange(centers.shape[0]) > 0
    free_in_grid = in_grid & (room > 0.0)
    unobserved_tail = grid.has_origin & tail & ~in_grid
    radii = jnp.where(
        free_in_grid,
        jnp.minimum(room, cfg.CORRIDOR_R_MAX),
        jnp.where(unobserved_tail, cfg.CORRIDOR_R_MAX, 0.0),
    )
    return centers, radii


@jax.jit
def line_reference_along_plan(nominal, spline):
    """MPC target timed by the MPPI plan: [x, y, yaw] of the race-line point
    nearest each plan state, and the plan's own speed.

    A time-indexed spline reference runs ahead of (or behind) the plan, so its
    targets would sit outside the balls of the same stage and fight them.
    """
    import quintic_spline as qs
    s = jax.vmap(lambda p: qs.project_onto_spline(spline, p))(nominal[:, :2])
    position, yaw = qs.evaluate_pose(spline, s)
    return jnp.column_stack((position, yaw, nominal[:, 3]))
