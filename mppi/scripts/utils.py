# MIT License

# Copyright (c) Hongrui Zheng, Johannes Betz

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
Utility functions for the Kinematic MPPI waypoint tracker

Author: Hongrui Zheng, Johannes Betz, Ahmad Amine
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


@partial(jax.jit, static_argnames=('dt',))
def shift_sequence(seq, elapsed, fill, dt):
    """Device-resident equivalent of the NumPy warm-start interpolation."""
    grid = jnp.arange(seq.shape[0]) * dt
    return jax.vmap(
        lambda column, tail: jnp.interp(grid + elapsed, grid, column, right=tail),
        in_axes=(1, 0), out_axes=1,
    )(seq, fill)


def closed_arc_knots(cx, cy, xp):
    """Segment lengths (N,) and cumulative arc knots (N+1,) of the closed waypoint loop."""
    seg = xp.hypot(xp.roll(cx, -1) - cx, xp.roll(cy, -1) - cy)
    return seg, xp.concatenate((xp.zeros(1, seg.dtype), xp.cumsum(seg)))


def nearest_arc_length(point, cx, cy, seg, knots, xp):
    """Arc length of the point on the closed loop closest to point (x, y)."""
    starts = xp.column_stack((cx, cy))
    chords = xp.column_stack((xp.roll(cx, -1) - cx, xp.roll(cy, -1) - cy))
    t = xp.clip(xp.sum((point - starts) * chords, axis=1) / seg ** 2, 0.0, 1.0)
    distances = xp.linalg.norm(point - (starts + t[:, None] * chords), axis=1)
    nearest = xp.argmin(distances)
    return knots[nearest] + t[nearest] * seg[nearest]


def _arc_segment(s, seg, knots, xp):
    """Segment index and fraction along it for arc length s, wrapped onto the loop."""
    wrapped = xp.mod(s, knots[-1])
    index = xp.minimum(xp.searchsorted(knots, wrapped, side='right') - 1, seg.shape[0] - 1)
    return index, (wrapped - knots[index]) / seg[index]


def _arc_speed(s, cv, seg, knots, xp):
    """Waypoint speed interpolated at arc length s."""
    index, fraction = _arc_segment(s, seg, knots, xp)
    following = (index + 1) % seg.shape[0]
    return (1.0 - fraction) * cv[index] + fraction * cv[following]


def _arc_pose(s, cx, cy, cyaw, seg, knots, xp):
    """Position and heading interpolated at arc lengths s (x, y, yaw)."""
    index, fraction = _arc_segment(s, seg, knots, xp)
    following = (index + 1) % seg.shape[0]
    yaw_diff = xp.arctan2(xp.sin(cyaw[following] - cyaw[index]),
                          xp.cos(cyaw[following] - cyaw[index]))
    return ((1.0 - fraction) * cx[index] + fraction * cx[following],
            (1.0 - fraction) * cy[index] + fraction * cy[following],
            cyaw[index] + fraction * yaw_diff)


@partial(jax.jit, static_argnames=('dt', 'H'))
def calc_interpolated_ref_trajectory_gpu(x, y, cx, cy, cyaw, cv, dt, H,
                                        v0=None, max_accel=None):
    """JAX counterpart of calc_interpolated_ref_trajectory; same arc-length and ramp rules."""
    seg, knots = closed_arc_knots(cx, cy, jnp)
    arc0 = nearest_arc_length(jnp.array([x, y]), cx, cy, seg, knots, jnp)
    speed0 = _arc_speed(arc0, cv, seg, knots, jnp)
    ramped = v0 is not None and max_accel is not None
    if ramped:
        speed0 = jnp.minimum(speed0, v0)

    def advance(carry, i):
        arc, speed = carry
        arc = arc + speed * dt
        speed = _arc_speed(arc, cv, seg, knots, jnp)
        if ramped:
            speed = jnp.minimum(speed, v0 + max_accel * i * dt)
        return (arc, speed), (arc, speed)

    _, (arcs, speeds) = jax.lax.scan(advance, (arc0, speed0), jnp.arange(1, H + 1))
    arcs = jnp.concatenate((arc0[None], arcs))
    speeds = jnp.concatenate((speed0[None], speeds))
    x_ref, y_ref, yaw_ref = _arc_pose(arcs, cx, cy, cyaw, seg, knots, jnp)
    return jnp.column_stack((x_ref, y_ref, yaw_ref, speeds))


def calc_interpolated_ref_trajectory(x, y, cx, cy, cyaw, cv, dt, H, v0=None, max_accel=None):
    """
    Calculate the reference trajectory for the next H steps on a closed waypoint loop.

    Finds the closest point of the loop, then moves forward along it by arc length
    at the waypoints' speed for H steps of dt. Waypoint spacing may be uneven: each
    step covers v*dt of arc length, whatever the distance between waypoints.

    Args:
        x (float): Current x position
        y (float): Current y position
        cx (numpy.ndarray): x positions of waypoints
        cy (numpy.ndarray): y positions of waypoints
        cyaw (numpy.ndarray): yaw angles at waypoints
        cv (numpy.ndarray): velocities at waypoints
        dt (float): Time step
        H (int): Horizon (returns H+1 points)
        v0 (float, optional): current speed. With max_accel, the reference
            speed ramps up from v0 at max_accel instead of jumping to the
            waypoints' speed, so the reference stays where the car can reach
        max_accel (float, optional): acceleration of that ramp

    Returns:
        ref_traj (numpy.ndarray, (H+1, 4)): reference states [x, y, yaw, v],
            ref_traj[0] is the point nearest to the car
    """
    seg, knots = closed_arc_knots(cx, cy, np)
    arc = nearest_arc_length(np.array([x, y]), cx, cy, seg, knots, np)
    ramped = v0 is not None and max_accel is not None
    arcs = np.zeros(H + 1)
    speeds = np.zeros(H + 1)
    speed = _arc_speed(arc, cv, seg, knots, np)
    if ramped:
        speed = min(speed, v0)
    arcs[0], speeds[0] = arc, speed
    for i in range(1, H + 1):
        arcs[i] = arcs[i - 1] + speeds[i - 1] * dt
        speed = _arc_speed(arcs[i], cv, seg, knots, np)
        if ramped:
            speed = min(speed, v0 + max_accel * i * dt)
        speeds[i] = speed
    x_ref, y_ref, yaw_ref = _arc_pose(arcs, cx, cy, cyaw, seg, knots, np)
    return np.column_stack((x_ref, y_ref, yaw_ref, speeds))
