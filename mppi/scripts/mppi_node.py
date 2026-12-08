#!/usr/bin/env python3
from collections import deque
from dataclasses import dataclass, fields, replace
from controller_config import MPPIConfig
from functools import partial
from typing import NamedTuple
import signal
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker
from rclpy.executors import ExternalShutdownException
from std_msgs.msg import Float32
from std_srvs.srv import SetBool, Trigger
from rclpy.signals import SignalHandlerOptions
from lap_adapter import LapAdapter, LapAdapterConfig, MapDistanceField
from utils import calc_interpolated_ref_trajectory, calc_interpolated_ref_trajectory_gpu, shift_sequence
from quintic_spline import (
    QuinticSpline, fit_quintic_spline, sample_quintic_reference,
    sample_quintic_reference_host,
)
import occupancy_grid as og
from scan_cache import ScanCache
from corridor import plan_corridor
import dynamic_bicycle as db

import os
from nav_msgs.msg import Odometry
from selected_path_publisher import PathPublisherProcess, PUBLISH_PERIOD
from stage_profiler import StageProfiler
from sensor_msgs.msg import LaserScan
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener, TransformException
from ament_index_python.packages import get_package_prefix, get_package_share_directory


def measured_state(msg, cfg):
    """Decode Odometry; dynamic mode requires COM/body-frame twist (ROS contract)."""
    position = msg.pose.pose.position
    q = msg.pose.pose.orientation
    velocity = msg.twist.twist.linear
    yaw = np.arctan2(2.0 * (q.w * q.z + q.x * q.y),
                     1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    if cfg.DYNAMICS == 'dynamic':
        if not msg.child_frame_id:
            raise ValueError('dynamic odometry requires a body/COM child_frame_id')
        motion = [velocity.x, velocity.y, msg.twist.twist.angular.z]
    else:
        motion = [np.hypot(velocity.x, velocity.y)]
    return np.array([position.x, position.y, yaw, *motion], dtype=np.float64)


def dynamics(x, u, cfg):
    """
    Kinematic bicycle model f(x, u) of a single state (README Section II.a)
    Use jnp instead of np or math so JAX can trace it.
    :param x: state [p_x, p_y, yaw, v], shape (NX,)
    :param u: input [a, delta], shape (NU,)
    :param cfg: MPPIConfig, cfg.WB is the wheelbase
    :return: dx/dt, shape (NX,)
    """
    # TODO: fill in the kinematic model
    px, py, yaw, v = x
    a, delta = u

    return jnp.array([
        v * jnp.cos(yaw),
        v * jnp.sin(yaw),
        v * jnp.tan(delta + cfg.STEERING_OFFSET) * cfg.STEERING_CURVATURE_GAIN / cfg.WB,
        a
    ])


def step_euler(x, u, cfg):
    """
    Forward Euler step: x_{k+1} = x_k + f(x_k, u_k) * DT (README Section II.b.i)
    :return: next state, shape (NX,)
    """
    # TODO: fill in the Euler step
    return x + dynamics(x, u, cfg) * cfg.DT


def step_rk4(x, u, cfg):
    """
    Bonus: Runge-Kutta 4 step (README Section II.b.ii)
    :return: next state, shape (NX,)
    """
    # TODO: fill in the RK4 step
    dt = cfg.DT

    k1 = dynamics(x, u, cfg)
    k2 = dynamics(x + 0.5 * dt * k1, u, cfg)
    k3 = dynamics(x + 0.5 * dt * k2, u, cfg)
    k4 = dynamics(x + dt * k3, u, cfg)

    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def step(x, u, cfg):
    """
    Discretized dynamics F(x, u): the state after DT, holding u constant
    """
    if cfg.DYNAMICS == 'dynamic':
        return db.step(x, u, cfg)
    applied = limit_kinematic_acceleration(x, u, cfg)
    if cfg.INTEGRATOR == "rk4":
        return step_rk4(x, applied, cfg)
    return step_euler(x, applied, cfg)


def limit_kinematic_acceleration(x, u, cfg):
    """Bound acceleration before integration, including recovery from noisy speed.

    Saturating endpoint speed after RK4 overstates travel at speed limits. Match
    the tracker's bounded-acceleration model instead, with no endpoint clipping.
    """
    lower = jnp.minimum(cfg.MAX_ACCEL, (cfg.MIN_SPEED - x[3]) / cfg.DT)
    upper = jnp.maximum(cfg.MIN_ACCEL, (cfg.MAX_SPEED - x[3]) / cfg.DT)
    accel = jnp.clip(u[0], cfg.MIN_ACCEL, cfg.MAX_ACCEL)
    return u.at[0].set(jnp.clip(accel, lower, upper))


def apply_steering_delay(U, steering_prefix, steps):
    """Convert planned steering commands to the inputs applied by the vehicle."""
    if steps == 0:
        return U
    if steering_prefix is None or steering_prefix.shape != (steps,):
        raise ValueError('steering prefix must contain one command per delay step')
    applied = jnp.concatenate((steering_prefix, U[:-steps, 1]))
    return U.at[:, 1].set(applied)


def _pose_to_axle(x, offset):
    """Project measured pose [x, y, yaw, ...] backward along heading to rear axle."""
    return x.at[:2].add(-offset * jnp.array([jnp.cos(x[2]), jnp.sin(x[2])]))


def _axle_to_pose(states, offset):
    """Project rear-axle trajectory [..., (x, y, yaw, ...)] forward along heading."""
    return states.at[..., :2].add(
        offset * jnp.stack((jnp.cos(states[..., 2]), jnp.sin(states[..., 2])), axis=-1)
    )


def simulate(x0, U, cfg, steering_prefix=None):
    """
    Simulate one control sequence from x0
    :param x0: initial state, shape (NX,)
    :param U: control sequence u_0 ... u_{H-1}, shape (H, NU)
    :return: states x_0 ... x_H, shape (H+1, NX), starting with x0
    """
    def f(carry, u):
        next_state = step(carry, u, cfg)
        return next_state, next_state

    applied = apply_steering_delay(U, steering_prefix, cfg.steering_delay_steps)
    use_lever = cfg.POSE_FORWARD_OFFSET != 0.0 and cfg.DYNAMICS == 'kinematic'
    start = _pose_to_axle(x0, cfg.POSE_FORWARD_OFFSET) if use_lever else x0
    _, states = jax.lax.scan(f, start, applied)
    trajectory = jnp.concatenate((start[jnp.newaxis, :], states), axis=0)
    return _axle_to_pose(trajectory, cfg.POSE_FORWARD_OFFSET) if use_lever else trajectory


def rollout(x0, U, cfg, steering_prefix=None):
    """
    Simulate all T sampled control sequences from x0, in parallel
    :param x0: initial state, shape (NX,)
    :param U: sampled control sequences, shape (T, H, NU)
    :return: states, shape (T, H+1, NX)
    """
    # TODO: vectorize simulate() over the first axis of U with jax.vmap
    #       (its in_axes say which axis of each argument to map over, None for none)
    return jax.vmap(simulate, in_axes=(None, 0, None, None))(x0, U, cfg, steering_prefix)


def trajectory_to_car_frame(ref_traj, x, y, yaw):
    """Convert states from world coordinates to car coordinates."""
    ref_traj = jnp.asarray(ref_traj)
    dx = ref_traj[:, 0] - x
    dy = ref_traj[:, 1] - y
    c, s = jnp.cos(yaw), jnp.sin(yaw)

    local_yaw = jnp.arctan2(
        jnp.sin(ref_traj[:, 2] - yaw),
        jnp.cos(ref_traj[:, 2] - yaw),
    )
    return ref_traj.at[:, :3].set(
        jnp.stack(
            (c * dx + s * dy, -s * dx + c * dy, local_yaw),
            axis=1,
        )
    )


def trajectory_to_grid_frame(trajectory, fallback_pose, grid):
    """Query accumulated evidence at its measured pose, not a predicted plan origin."""
    pose = jnp.where(grid.has_pose, grid.pose, fallback_pose[:3])
    return trajectory_to_car_frame(trajectory, pose[0], pose[1], pose[2])


def rollout_speed(X, cfg):
    """Scalar forward speed magnitude along a trajectory."""
    if cfg.DYNAMICS == 'dynamic':
        return jnp.hypot(X[:, 3], X[:, 4])
    return jnp.abs(X[:, 3])


def lateral_acceleration(speed, steer, cfg):
    """Kinematic lateral acceleration v^2 * tan(delta + offset) * gain / WB."""
    return (speed ** 2) * jnp.tan(steer + cfg.STEERING_OFFSET) * cfg.STEERING_CURVATURE_GAIN / cfg.WB


def steering_exploration_scale(speeds, cfg):
    """Scale in (0, 1] capping steering exploration to EXPLORE_LAT_ACCEL at speed."""
    if cfg.EXPLORE_LAT_ACCEL <= 0.0:
        return jnp.ones_like(speeds)
    max_delta = (
        cfg.EXPLORE_LAT_ACCEL * cfg.WB
        / (jnp.maximum(jnp.abs(speeds), 0.5) ** 2 * cfg.STEERING_CURVATURE_GAIN)
    )
    return jnp.minimum(1.0, max_delta / jnp.maximum(cfg.U_STD[1], 1e-6))


def _scale_steer_for_cost(speed, steer, cfg):
    """Scale steering by (max(speed, ref_speed)/ref_speed)^2 when lat-accel cost is enabled."""
    eff_speed = jnp.maximum(jnp.abs(speed), cfg.LAT_ACCEL_COST_REF_SPEED)
    return (
        (eff_speed / cfg.LAT_ACCEL_COST_REF_SPEED) ** 2
        * jnp.tan(steer + cfg.STEERING_OFFSET)
        * cfg.STEERING_CURVATURE_GAIN
    )


def _steering_cost_terms(X, U, ref, cfg, previous_control=None):
    """Compute effective steering input, previous step, and optional grip-limit hinge."""
    speeds = rollout_speed(X, cfg)
    mid_speed = 0.5 * (speeds[:-1] + speeds[1:])
    if cfg.LAT_ACCEL_COST_REF_SPEED > 0.0:
        # Scale R/Rd by reference speed so MPPI cannot cheapen straight-line steering by slowing.
        cost_U = U.at[:, 1].set(_scale_steer_for_cost(ref[1:, 3], U[:, 1], cfg))
        prev_u = None if previous_control is None else previous_control.at[1].set(
            _scale_steer_for_cost(ref[0, 3], previous_control[1], cfg)
        )
    else:
        cost_U = U
        prev_u = previous_control
    hinge_cost = jnp.zeros(U.shape[0], dtype=U.dtype)
    if cfg.LAT_ACCEL_HINGE_WEIGHT > 0.0:
        a_lat = lateral_acceleration(mid_speed, U[:, 1], cfg)
        excess = jnp.maximum(jnp.abs(a_lat) - cfg.LAT_ACCEL_MAX, 0.0)
        hinge_cost = cfg.LAT_ACCEL_HINGE_WEIGHT * (excess ** 2)
    return cost_U, prev_u, hinge_cost


def cost_components(X, U, ref, cfg, grid, previous_control=None):
    """Per-timestep objective terms shared by optimization and diagnostics."""
    tracked = db.tracking_state(X, cfg) if cfg.DYNAMICS == 'dynamic' else X
    error = tracked[1:] - ref[1:]

    yaw_error = jnp.arctan2(
        jnp.sin(error[:, 2]),
        jnp.cos(error[:, 2])
    )

    error = error.at[:, 2].set(yaw_error)
    
    # Arc length from the car to each rollout point, including the first segment.
    path_dist = jnp.cumsum(jnp.linalg.norm(jnp.diff(X[:, :2], axis=0), axis=1))
    # Distance in meters: 10 at the car, 5 at 1 m, decreasing farther ahead.
    blocked_penalty = 1e1 / (1.0 + path_dist)
    # Grows with how deep the body is inside the inflated zone: once the car is
    # inside it, every sample collides on its first steps, and a flat penalty left
    # no preference for the samples that leave the zone.
    clearance = grid.clearance(X[1:])
    obs_free = clearance >= grid.spec.inflation_radius
    depth = jnp.maximum(grid.spec.inflation_radius - clearance, 0.0)
    # Keep timestep costs separate: mppi_update owns horizon/cost-to-go sums.
    obs_block_cost = 10 * jnp.where(~obs_free, blocked_penalty * (1.0 + 20.0 * depth), 0.0)
    # Soft push away from obstacles and walls closer than distance_cap: 0 beyond it,
    # CLEARANCE_WEIGHT at the inflated edge. Between an obstacle and a wall the
    # pushes from both sides balance in the middle of the gap.
    spec = grid.spec
    nearness = jnp.clip((spec.distance_cap - clearance)
                        / (spec.distance_cap - spec.inflation_radius), 0.0, 1.0)
    clearance_cost = cfg.CLEARANCE_WEIGHT * nearness ** 2
    # obs_block_cost = 0.0

    # position error in the frame of the reference: [lag, lateral]. From rest the
    # reference runs ahead of the car, and a plain x/y error is then all lag,
    # which only the acceleration can fix: weighting the lateral error on its
    # own keeps a clear signal for the steering
    cos_ref = jnp.cos(ref[1:, 2])
    sin_ref = jnp.sin(ref[1:, 2])
    lag = cos_ref * error[:, 0] + sin_ref * error[:, 1]
    lateral = -sin_ref * error[:, 0] + cos_ref * error[:, 1]
    error = error.at[:, 0].set(lag).at[:, 1].set(lateral)

    Q = jnp.array(cfg.Q)
    Qf = jnp.array(cfg.Qf)
    R = jnp.array(cfg.R)
    Rd = jnp.array(cfg.Rd)

    state_cost = jnp.sum(Q * error ** 2, axis=1)
    final_state_cost = jnp.sum(Qf * error[-1] ** 2)

    state_cost = state_cost.at[-1].set(final_state_cost)
    # Far reference points lie around the next corner; weighting them less keeps
    # them from pulling the plan across the inside of the corner.
    state_cost = state_cost * jnp.linspace(1.0, cfg.TRACKING_DECAY, state_cost.shape[0])

    cost_U, prev_u, hinge_cost = _steering_cost_terms(X, U, ref, cfg, previous_control)
    input_cost = jnp.sum(R * cost_U ** 2, axis=1) + hinge_cost

    first_prev = cost_U[:1] if prev_u is None else prev_u[None, :]
    previous_U = jnp.concatenate((first_prev, cost_U[:-1]), axis=0)
    input_difference = cost_U - previous_U
    input_difference_cost = jnp.sum(
        Rd * input_difference ** 2,
        axis=1
    )

    envelope_cost = 0.
    if cfg.DYNAMICS == 'dynamic':
        envelope_cost = cfg.ENVELOPE_WEIGHT * jnp.sum(db.envelope_excess(X[1:], cfg) ** 2, axis=1)
    return dict(tracking=state_cost, control=input_cost,
                control_change=input_difference_cost, obstacle=obs_block_cost,
                clearance=clearance_cost,
                envelope=jnp.broadcast_to(envelope_cost, state_cost.shape))


def total_cost(parts):
    return (parts['tracking'] + parts['control'] + parts['control_change'] + parts['obstacle']
            + parts['clearance'] + parts['envelope'])


class TopPaths(NamedTuple):
    xy: jax.Array
    totals: jax.Array
    components: dict
    best_steps: dict


def select_top_paths(X, C, parts):
    """Reuse evaluated costs; select bounded diagnostics entirely on device."""
    totals = jnp.sum(C, axis=1)
    scores = jnp.where(jnp.isfinite(totals), totals, jnp.inf)
    _, indices = jax.lax.top_k(-scores, min(50, X.shape[0]))
    return TopPaths(X[indices, :, :2], totals[indices],
                    {name: jnp.sum(values[indices], axis=1) for name, values in parts.items()},
                    {name: values[indices[0]] for name, values in parts.items()})


def sample_controls(key, U, U_std, cfg, steer_scale=None):
    """
    Sample T control sequences around U, inside the input bounds
    :param U: mean control sequence, shape (H, NU)
    :param U_std: std of each input at each step, shape (H, NU)
    :return: sampled control sequences, shape (T, H, NU)
    """
    if steer_scale is not None:
        U_std = U_std.at[:, 1].multiply(steer_scale)
    lower = jnp.array((cfg.MIN_ACCEL, cfg.MIN_STEER))
    upper = jnp.array((cfg.MAX_ACCEL, cfg.MAX_STEER))

    # standard normal noise, correlated over time: z_t = rho z_{t-1} + sqrt(1 - rho^2) e_t.
    # At rest the steering of the first step has no effect (yaw rate = v tan(delta) / L),
    # so with white noise its update is pure noise; correlated over time, it follows
    # the steering of the next steps, which does move the car
    eps = jax.random.normal(key, (cfg.H, cfg.T, cfg.NU))

    def ar1(z_prev, e):
        z = cfg.NOISE_RHO * z_prev + jnp.sqrt(1.0 - cfg.NOISE_RHO ** 2) * e
        return z, z

    _, z = jax.lax.scan(ar1, eps[0], eps[1:], unroll=4)
    z = jnp.concatenate((eps[:1], z), axis=0).transpose(1, 0, 2)  # (T, H, NU)

    if cfg.SAMPLING == "truncated":
        # Bonus: a Gaussian truncated to the bounds, so every sample is a valid
        # input without piling up on the bounds as clipping does. The inverse CDF
        # maps each N(0, 1) of z to N(0, 1) truncated to [lo, hi], and keeps
        # the correlation over time
        lo = jax.scipy.stats.norm.cdf((lower - U) / U_std)
        hi = jax.scipy.stats.norm.cdf((upper - U) / U_std)
        p = lo + jax.scipy.stats.norm.cdf(z) * (hi - lo)
        z = jax.scipy.special.ndtri(jnp.clip(p, 1e-6, 1.0 - 1e-6))
        return jnp.clip(U + z * U_std, lower, upper)
    if cfg.SAMPLING == "uniform":
        # Bonus: uniform on [U - sqrt(3) std, U + sqrt(3) std] (same std as the
        # Gaussian) truncated to the bounds; Phi(z) is uniform on [0, 1]
        lo = jnp.maximum(lower, U - jnp.sqrt(3.0) * U_std)
        hi = jnp.minimum(upper, U + jnp.sqrt(3.0) * U_std)
        return lo + jax.scipy.stats.norm.cdf(z) * (hi - lo)
    return jnp.clip(U + z * U_std, lower, upper)


def select_feasible_controls(U, samples, trajectories, costs, x0, cfg):
    """Recheck weighted mean: nonlinear feasibility is not preserved by averaging."""
    nominal = simulate(x0, U, cfg)
    mean_ok = db.trajectory_is_feasible(nominal, U, cfg)
    sample_ok = jax.vmap(db.trajectory_is_feasible, in_axes=(0, 0, None))(
        trajectories, samples, cfg)
    score = jnp.where(sample_ok, jnp.sum(costs, axis=1), jnp.inf)
    best = samples[jnp.argmin(score)]
    braking = jnp.tile(jnp.array([cfg.MIN_ACCEL, 0.]), (cfg.H, 1))
    alternative = jnp.where(jnp.any(sample_ok), best, braking)
    selected = jnp.where(mean_ok, U, alternative)
    return selected, ~mean_ok


def mppi_weights(S, cfg, mask=None):
    """Per-step softmax of cost-to-go, normalized to [0, 1] over the (masked) samples."""
    if mask is None:
        mask = jnp.ones(S.shape[0], dtype=bool)
    S_min = jnp.min(jnp.where(mask[:, None], S, jnp.inf), axis=0, keepdims=True)
    S_max = jnp.max(jnp.where(mask[:, None], S, -jnp.inf), axis=0, keepdims=True)
    scaled = -(S - S_min) / (S_max - S_min + 1e-6) / cfg.LAMBDA
    return jax.nn.softmax(jnp.where(mask[:, None], scaled, -jnp.inf), axis=0)


def plan_blocked_steps(U, x0, cfg, grid, steering_prefix=None):
    """How many rollout steps of U put the body inside an inflated obstacle zone."""
    nominal = simulate(x0, U, cfg, steering_prefix)
    return jnp.sum(~grid.is_free(nominal[1:]))


def plan_collides(U, x0, cfg, grid, steering_prefix=None):
    """Whether the rollout of U enters an inflated obstacle zone."""
    return plan_blocked_steps(U, x0, cfg, grid, steering_prefix) > 0


def brake_before_collision(U, x0, cfg, grid, steering_prefix=None):
    """Limit the speed when the plan runs into an obstacle ahead.

    Contact means the plan's path comes closer than half the car width (0.16 m) to
    an obstacle; the inflated margin alone never limits. Steps already in contact
    at the start of the plan are skipped, so driving along a close wall keeps its
    speed. The limit is the speed that can still stop STOP_MARGIN before contact,
    but never below a 0.3 m/s crawl: a limit of zero left the car stopped for good
    even while it was steering away.
    """
    nominal = simulate(x0, U, cfg, steering_prefix)
    touching = grid.clearance(nominal[1:]) < 0.16
    ahead = touching & (jnp.cumsum(~touching) > 0)     # after the first step out of contact
    path_dist = jnp.cumsum(jnp.linalg.norm(jnp.diff(nominal[:, :2], axis=0), axis=1))
    room = jnp.maximum(path_dist[jnp.argmax(ahead)] - cfg.STOP_MARGIN, 0.0)
    speed_limit = jnp.maximum(jnp.sqrt(2.0 * -cfg.MIN_ACCEL * room), 0.3)
    accel = jnp.clip((speed_limit - x0[3]) / cfg.DT, cfg.MIN_ACCEL, cfg.MAX_ACCEL)
    braked = U.at[:, 0].set(jnp.minimum(U[:, 0], accel))
    return jnp.where(jnp.any(ahead), braked, U)


def reference_side(X, ref):
    """+1 or -1: the side of the reference each rollout mostly runs on (left +)."""
    yaw = ref[None, 1:, 2]
    lateral = (-jnp.sin(yaw) * (X[:, 1:, 0] - ref[None, 1:, 0])
               + jnp.cos(yaw) * (X[:, 1:, 1] - ref[None, 1:, 1]))
    return jnp.sign(jnp.mean(lateral, axis=1))


def pass_on_one_side(U, weights, samples, X, S, costs, obstacle_costs, ref, x0, cfg, grid,
                     steering_prefix=None):
    """Keep the weighted mean unless it collides more than needed; then average one side.

    With an obstacle on the route, passing left and passing right are equally good,
    so their weighted average drives straight into it. The side of the cheapest
    least-colliding sample is chosen and only the least-colliding samples on that
    side are averaged, which keeps the command smooth (a single raw sample carries
    the sampling noise and made the steering dither). "Least colliding" is no
    collision at all when any sample has none; when the car is already inside an
    inflated zone (every sample collides on its first steps) it is the samples
    that leave it soonest. Returns (controls, weights, fallback_used).
    """
    blocked = jnp.sum(obstacle_costs > 0, axis=1)
    fewest = blocked == jnp.min(blocked)
    side = reference_side(X, ref)
    best = jnp.argmin(jnp.where(fewest, jnp.sum(costs, axis=1), jnp.inf))
    one_side = fewest & (side == side[best])
    side_weights = mppi_weights(S, cfg, one_side)
    side_mean = jnp.sum(side_weights[:, :, None] * samples, axis=0)
    side_mean = jnp.where(plan_blocked_steps(side_mean, x0, cfg, grid, steering_prefix) > blocked[best],
                          samples[best], side_mean)
    use_side = plan_blocked_steps(U, x0, cfg, grid, steering_prefix) > jnp.min(blocked)
    outputs = (jnp.where(use_side, side_mean, U), jnp.where(use_side, side_weights, weights))
    return (*outputs, use_side)


def sample_rollout_controls(key, U, U_std, x0, cfg, steer_scale=None):
    """Sample bounded commands and preserve the current nominal as a candidate."""
    return sample_controls(key, U, U_std, cfg, steer_scale=steer_scale).at[0].set(U)


class ProposalUpdate(NamedTuple):
    controls: jax.Array
    std: jax.Array
    trajectories: jax.Array
    weights: jax.Array
    costs: jax.Array
    parts: dict
    fallback_used: jax.Array


def build_mode_proposals(U, cfg, steer_scale=None):
    """Seed nominal, left and right; added steering returns to zero, not opposite."""
    time = (jnp.arange(cfg.H) + 0.5) * cfg.DT
    phase = time / max(cfg.BIAS_DURATION, cfg.DT)
    bias = cfg.STEER_BIAS if steer_scale is None else cfg.STEER_BIAS * steer_scale
    pulse = jnp.where(time < cfg.BIAS_DURATION,
                      bias * jnp.sin(jnp.pi * phase) ** 2, 0.0)
    steering = U[None, :, 1] + jnp.array([0., 1., -1.])[:, None] * pulse
    proposals = jnp.broadcast_to(U, (3, *U.shape))
    return proposals.at[:, :, 1].set(jnp.clip(steering, cfg.MIN_STEER, cfg.MAX_STEER))


def mppi_update_proposal(key, U, U_std, x0, ref, cfg, grid, *, steering_prefix=None,
                         steer_scale=None, previous_control=None):
    """One MPPI pass for one proposal, with existing fallback/braking behavior."""
    U_samples = sample_rollout_controls(key, U, U_std, x0, cfg, steer_scale=steer_scale)

    # 2. Simulate: roll out all T sequences from x0
    X_samples = rollout(x0, U_samples, cfg, steering_prefix)

    parts = jax.vmap(cost_components, in_axes=(0, 0, None, None, None, None))(
        X_samples, U_samples, ref, cfg, grid, previous_control)
    C = total_cost(parts)
    if cfg.DYNAMICS == 'dynamic':
        C = jnp.nan_to_num(C, nan=1e6, posinf=1e6, neginf=1e6)
    S = jnp.flip(jnp.cumsum(jnp.flip(C, axis=1), axis=1), axis=1)

    # 4. Weight: normalize S[:, t] to [0, 1] over the samples, then softmax
    weights = mppi_weights(S, cfg)

    # 5. Update: U_new[t] = sum_k w[k, t] * u_k[t]
    U_new = jnp.sum(weights[:, :, jnp.newaxis] * U_samples, axis=0)
    if cfg.DYNAMICS == 'dynamic':
        if cfg.DYNAMIC_FEASIBILITY_CHECK:
            U_new, fallback_used = select_feasible_controls(
                U_new, U_samples, X_samples, C, x0, cfg)
        else:
            fallback_used = jnp.bool_(False)
    else:
        U_new, weights, fallback_used = pass_on_one_side(
            U_new, weights, U_samples, X_samples, S, C, parts['obstacle'], ref, x0, cfg,
            grid, steering_prefix)
        U_new = brake_before_collision(U_new, x0, cfg, grid, steering_prefix)

    # Bonus: covariance update, Sigma_t = sum_k w[k, t] (u_k[t] - U_t)(u_k[t] - U_t)^T.
    # The truncated sampler draws each input independently, so it keeps the
    # diagonal of Sigma_t: the weighted variance of each input. The std is
    # blended with the previous one and floored so the search never collapses.
    diff = U_samples - U_new
    if steer_scale is not None:
        diff = diff.at[:, :, 1].divide(jnp.maximum(steer_scale, 1e-3))
    variance = jnp.sum(
        weights[:, :, jnp.newaxis] * diff ** 2,
        axis=0
    )
    U_std_new = (1.0 - cfg.COV_ALPHA) * U_std + cfg.COV_ALPHA * jnp.sqrt(variance)
    U_std_new = jnp.clip(U_std_new, jnp.array(cfg.U_STD_MIN), jnp.array(cfg.U_STD))

    return ProposalUpdate(U_new, U_std_new, X_samples, weights, C, parts, fallback_used)


def optimize_mppi_modes(key, proposals, U_std, x0, ref, cfg, grid, steering_prefix=None,
                        steer_scale=None, previous_control=None):
    """Static three-way split preserves total rollout count, including remainders."""
    keys = jax.random.split(key, 3)
    counts = tuple(cfg.T // 3 + (mode < cfg.T % 3) for mode in range(3))
    return tuple(
        mppi_update_proposal(keys[mode], proposals[mode], U_std, x0, ref,
                             replace(cfg, T=count), grid, steering_prefix=steering_prefix,
                             steer_scale=steer_scale, previous_control=previous_control)
        for mode, count in enumerate(counts))


def select_mode_plan(updates, x0, ref, cfg, grid, steering_prefix=None, previous_control=None):
    """Compare complete plans using common raw objective, never average modes."""
    controls = jnp.stack([update.controls for update in updates])
    trajectories = rollout(x0, controls, cfg, steering_prefix)
    parts = jax.vmap(cost_components, in_axes=(0, 0, None, None, None, None))(
        trajectories, controls, ref, cfg, grid, previous_control)
    scores = jnp.sum(total_cost(parts), axis=1)
    if cfg.DYNAMICS == 'kinematic':
        # Preserve existing preference for fewer blocked steps, including when
        # every proposal starts inside an inflated obstacle zone.
        blocked = jnp.sum(parts['obstacle'] > 0, axis=1)
        scores = jnp.where(blocked == jnp.min(blocked), scores, jnp.inf)
    return jnp.argmin(scores)


def combine_mode_outputs(updates, selected, export_top_paths):
    """Return selected statistics and resident [nominal, left, right, fallback] flags."""
    controls = jnp.stack([update.controls for update in updates])[selected]
    std = jnp.stack([update.std for update in updates])[selected]
    trajectories = jnp.concatenate([update.trajectories for update in updates])
    weights = jnp.concatenate([
        jnp.where(selected == mode, update.weights, 0.)
        for mode, update in enumerate(updates)])
    fallback_used = jnp.stack([update.fallback_used for update in updates])[selected]
    selection = jnp.concatenate((jnp.arange(3) == selected, fallback_used[None]))
    outputs = (controls, std, trajectories, weights, selection)
    if export_top_paths:
        costs = jnp.concatenate([update.costs for update in updates])
        parts = {name: jnp.concatenate([update.parts[name] for update in updates])
                 for name in updates[0].parts}
        outputs = (*outputs, select_top_paths(trajectories, costs, parts))
    return outputs


def mppi_update(key, U, U_std, x0, ref, cfg, grid, *, steering_prefix=None,
                export_top_paths=False, previous_control=None):
    """One parallel MPPI pass per mode, followed by whole-plan selection."""
    if cfg.T < 3:
        raise ValueError('three-mode MPPI requires num_samples >= 3')
    if cfg.EXPLORE_LAT_ACCEL > 0.0:
        nominal = simulate(x0, U, cfg, steering_prefix)
        steer_scale = steering_exploration_scale(rollout_speed(nominal[:-1], cfg), cfg)
    else:
        steer_scale = None
    proposals = build_mode_proposals(U, cfg, steer_scale=steer_scale)
    updates = optimize_mppi_modes(
        key, proposals, U_std, x0, ref, cfg, grid, steering_prefix,
        steer_scale=steer_scale, previous_control=previous_control)
    selected = select_mode_plan(updates, x0, ref, cfg, grid, steering_prefix, previous_control)
    return combine_mode_outputs(updates, selected, export_top_paths)


@partial(jax.jit, static_argnames=("cfg",))
def mppi_step(key, U, x0, ref, cfg, grid, *, steering_prefix=None):
    U_std = jnp.broadcast_to(jnp.array(cfg.U_STD), (cfg.H, cfg.NU))
    U_new, _, X_samples, weights, selection = mppi_update(
        key, U, U_std, x0, ref, cfg, grid, steering_prefix=steering_prefix)
    return U_new, X_samples, weights, selection


@partial(jax.jit, static_argnames=("cfg",))
def mppi_step_cov(key, U, U_std, x0, ref, cfg, grid, *, steering_prefix=None):
    return mppi_update(key, U, U_std, x0, ref, cfg, grid, steering_prefix=steering_prefix)


class ControllerState(NamedTuple):
    key: jax.Array
    U: jax.Array
    U_std: jax.Array


class ControlObservation(NamedTuple):
    x0: jax.Array
    ranges: jax.Array
    elapsed: jax.Array
    reset: jax.Array
    range_max: jax.Array | None = None
    steering_prefix: jax.Array | None = None
    range_min: jax.Array | None = None
    scan_id: jax.Array | None = None
    scan_pose: jax.Array | None = None
    previous_control: jax.Array | None = None


class OptimizationResult(NamedTuple):
    state: ControllerState
    samples: jax.Array
    weights: jax.Array
    top_paths: TopPaths | None = None
    selection_metrics: jax.Array | None = None


class ControlResult(NamedTuple):
    state: ControllerState
    grid: og.OccupancyGrid
    action: jax.Array
    path_xy: jax.Array | None
    feasible: jax.Array = True
    top_paths: TopPaths | None = None
    selection_metrics: jax.Array | None = None
    reference: jax.Array | None = None


class Course(NamedTuple):
    waypoints: jax.Array  # (N, 4) [x, y, yaw, v] for linear interpolation
    spline: QuinticSpline


def _segment_curvatures(points, closed):
    """Menger curvature [1/m] at each waypoint."""
    n = len(points)
    kappa = np.zeros(n, dtype=np.float64)
    indices = range(n) if closed else range(1, n - 1)
    for i in indices:
        p0, p1, p2 = points[(i - 1) % n], points[i], points[(i + 1) % n]
        d01 = p1 - p0
        d12 = p2 - p1
        d02 = p2 - p0
        denom = np.hypot(*d01) * np.hypot(*d12) * np.hypot(*d02)
        if denom > 1e-9:
            kappa[i] = 2.0 * abs(d01[0] * d12[1] - d01[1] * d12[0]) / denom
    return kappa


def cap_course_speeds(waypoints, lat_accel_max=2.5, max_accel=3.0, max_decel=3.0):
    """Apply curvature speed cap and forward/backward accel limits to waypoints."""
    waypoints = np.array(waypoints, dtype=np.float64, copy=True)
    if len(waypoints) < 3 or lat_accel_max <= 0.0:
        return waypoints.astype(np.float32)
    pts = waypoints[:, :2]
    ds_open = np.hypot(*np.diff(pts, axis=0).T)
    med_ds = float(np.median(ds_open)) if ds_open.size else 0.05
    closed = np.hypot(*(pts[-1] - pts[0])) < max(5.0 * med_ds, 0.5)
    has_dup_end = closed and np.hypot(*(pts[-1] - pts[0])) < 1e-5
    work = waypoints[:-1] if has_dup_end else waypoints
    n = len(work)
    pts_w = work[:, :2]
    next_pts = np.roll(pts_w, -1, axis=0) if closed else pts_w[1:]
    base_pts = pts_w if closed else pts_w[:-1]
    ds = np.hypot(*(next_pts - base_pts).T)
    kappa = _segment_curvatures(pts_w, closed)
    v = np.minimum(work[:, 3], np.sqrt(lat_accel_max / np.maximum(kappa, 1e-6)))
    n_seg = n if closed else n - 1
    passes = 2 if closed else 1
    for _ in range(passes):
        for i in range(n_seg - 1, -1, -1):
            nxt = (i + 1) % n
            v[i] = min(v[i], float(np.sqrt(max(v[nxt], 0.0) ** 2 + 2.0 * max_decel * ds[i])))
        for i in range(n_seg):
            nxt = (i + 1) % n
            v[nxt] = min(v[nxt], float(np.sqrt(max(v[i], 0.0) ** 2 + 2.0 * max_accel * ds[i])))
    work[:, 3] = v
    if has_dup_end:
        waypoints[-1, 3] = v[0]
    return waypoints.astype(np.float32)


def make_course(waypoints, *, lat_accel_max=None, max_accel=3.0, max_decel=3.0):
    """Host-side: pair the raw waypoints with their closed quintic spline."""
    waypoints = np.asarray(waypoints, dtype=np.float32)
    if lat_accel_max is not None and lat_accel_max > 0.0:
        waypoints = cap_course_speeds(waypoints, lat_accel_max, max_accel, max_decel)
    return Course(waypoints, fit_quintic_spline(waypoints))


def prepare_warm_start(state, observation, cfg):
    """Reset after a pose jump, then advance the previous horizon in time."""
    initial_std = jnp.broadcast_to(
        jnp.array(cfg.U_STD, dtype=state.U_std.dtype), state.U_std.shape)
    U = jnp.where(observation.reset, jnp.zeros_like(state.U), state.U)
    U = shift_sequence(U, observation.elapsed, U[-1], cfg.DT)
    if cfg.COV_UPDATE:
        U_std = jnp.where(observation.reset, initial_std, state.U_std)
        U_std = shift_sequence(U_std, observation.elapsed, initial_std[0], cfg.DT)
    else:
        U_std = initial_std
    return ControllerState(state.key, U, U_std)


def build_reference(x0, course, cfg):
    """Build a speed-ramped world-frame reference on host with fixed shape (H+1, 4)."""
    x0_arr = np.asarray(x0, dtype=np.float64)
    v0 = float(np.hypot(x0_arr[3], x0_arr[4]) if cfg.DYNAMICS == 'dynamic' else x0_arr[3])
    if isinstance(course, Course) and cfg.REFERENCE == 'quintic':
        return sample_quintic_reference_host(
            float(x0_arr[0]), float(x0_arr[1]), course.spline,
            cfg.DT, cfg.H, v0=v0, max_accel=cfg.MAX_ACCEL)
    waypoints = np.asarray(course.waypoints if isinstance(course, Course) else course,
                           dtype=np.float64)
    cx, cy, cyaw, cv = waypoints.T
    return calc_interpolated_ref_trajectory(
        float(x0_arr[0]), float(x0_arr[1]), cx, cy, cyaw, cv,
        cfg.DT, cfg.H, v0=v0, max_accel=cfg.MAX_ACCEL).astype(np.float32)


def optimize_controls(state, observation, reference, grid, cfg, export_top_paths=False):
    """Own sampling RNG advancement and fixed/adaptive covariance policy."""
    key, sample_key = jax.random.split(state.key)
    outputs = mppi_update(
        sample_key, state.U, state.U_std, observation.x0, reference, cfg, grid,
        steering_prefix=observation.steering_prefix, export_top_paths=export_top_paths,
        previous_control=observation.previous_control)
    U, updated_std, samples, weights, selection = outputs[:5]
    top_paths = outputs[5] if export_top_paths else None
    U_std = updated_std if cfg.COV_UPDATE else state.U_std
    return OptimizationResult(
        ControllerState(key, U, U_std), samples, weights, top_paths, selection)


def select_control_outputs(solution, observation, reference, grid, cfg, export_path):
    """Export only selected XY, reusing the nominal required by dynamic checks."""
    path_xy = None
    feasible = jnp.bool_(True)
    if export_path or cfg.DYNAMICS == 'dynamic':
        nominal = simulate(observation.x0, solution.state.U, cfg, observation.steering_prefix)
        if cfg.DYNAMICS == 'dynamic':
            if cfg.DYNAMIC_FEASIBILITY_CHECK:
                feasible = db.trajectory_is_feasible(nominal, solution.state.U, cfg)
            else:
                feasible = jnp.all(jnp.isfinite(nominal)) & jnp.all(jnp.isfinite(solution.state.U))
        if export_path:
            path_xy = nominal[:, :2]
    return ControlResult(
        solution.state, grid, solution.state.U[0], path_xy, feasible, solution.top_paths,
        solution.selection_metrics, reference)


def advance_obstacle_grid(grid, observation):
    """Supply scan acquisition pose and identity to the rolling obstacle grid."""
    return grid.from_scan(
        observation.ranges, jnp.inf if observation.range_max is None else observation.range_max,
        range_min=0. if observation.range_min is None else observation.range_min,
        pose=observation.x0[:3] if observation.scan_pose is None else observation.scan_pose,
        scan_id=observation.scan_id,
        reset=observation.reset)


@partial(jax.jit, static_argnames=("cfg", "export_path", "export_top_paths"))
def control_step(state, observation, reference, grid, cfg, *, export_path=False,
                 export_top_paths=False, scan_pose=None):
    """One compiled dispatch; fixed-shape reference avoids recompiling on raceline edits."""
    state = prepare_warm_start(state, observation, cfg)
    grid = advance_obstacle_grid(grid, observation)
    reference = jnp.asarray(reference, dtype=jnp.float32)
    solution = optimize_controls(state, observation, reference, grid, cfg, export_top_paths)
    return select_control_outputs(solution, observation, reference, grid, cfg, export_path)


@partial(jax.jit, static_argnames=("cfg", "export_top_paths"))
def tracking_control_step(state, observation, reference, grid, cfg, *, export_top_paths=False,
                          scan_pose=None):
    """Keep optimization on device; export only selected nominal, never sample batch."""
    result = control_step(
        state, observation, reference, grid, cfg, export_top_paths=export_top_paths,
        scan_pose=scan_pose)
    nominal = simulate(observation.x0, result.state.U, cfg)
    return result, nominal


@partial(jax.jit, static_argnames=("cfg", "export_top_paths"))
def corridor_control_step(state, observation, reference, grid, cfg, scan_pose, *,
                          export_top_paths=False):
    """Build MPPI plan and clearance corridor for control smoothing on the host.

    The nominal seeds the solver and supplies speed targets, not XY/yaw targets.

    scan_pose: measured pose the LiDAR grid was built at (the plan may start from
    a delay-compensated state).
    """
    result, nominal = tracking_control_step(
        state, observation, reference, grid, cfg, export_top_paths=export_top_paths,
        scan_pose=scan_pose)
    corridor = plan_corridor(nominal, scan_pose, result.grid, cfg)
    return result._replace(reference=nominal), nominal, corridor


def compensate_delay(x0, applied, cfg):
    """Kinematic state after DELAY_COMPENSATION seconds under the applied [accel, steer].

    Planning starts from where the car will be when the new command takes
    effect, not where it was measured. Dynamic mode is left unchanged.
    """
    if cfg.DELAY_COMPENSATION <= 0.0 or cfg.DYNAMICS == 'dynamic':
        return x0
    x = np.asarray(x0, dtype=float)
    a, delta = float(applied[0]), float(applied[1])
    dt = cfg.DELAY_COMPENSATION
    speed = float(np.clip(x[3] + a * dt, cfg.MIN_SPEED, cfg.MAX_SPEED))
    mean_speed = 0.5 * (x[3] + speed)
    yaw = (x[2] + mean_speed * np.tan(delta + cfg.STEERING_OFFSET)
           * cfg.STEERING_CURVATURE_GAIN / cfg.WB * dt)
    mean_yaw = 0.5 * (x[2] + yaw)
    return np.array([x[0] + mean_speed * np.cos(mean_yaw) * dt,
                     x[1] + mean_speed * np.sin(mean_yaw) * dt, yaw, speed])


def speed_setpoint(x0, action, cfg):
    """Published speed: current speed plus planned accel over the lead time.

    Dynamic rollouts model the command itself (x0[7]), so they keep one DT.
    """
    if cfg.DYNAMICS == 'dynamic':
        target = x0[7] + float(action[0]) * cfg.DT
    else:
        lead = cfg.SPEED_LEAD_TIME if action[0] > 0 else cfg.BRAKE_LEAD_TIME
        target = x0[3] + float(action[0]) * lead
    return float(np.clip(target, cfg.MIN_SPEED, cfg.MAX_SPEED))


def calc_waypoint_yaw(x, y):
    """Heading toward the next waypoint on a closed track, in radians."""
    points = np.column_stack((x, y))
    if len(points) < 2:
        raise ValueError('At least two waypoints are required to calculate yaw')
    # Some CSVs repeat the first point at the end of the lap.
    repeated_endpoint = np.array_equal(points[0], points[-1])
    track = points[:-1] if repeated_endpoint else points
    delta = np.roll(track, -1, axis=0) - track
    yaw = np.arctan2(delta[:, 1], delta[:, 0])
    return np.append(yaw, yaw[0]) if repeated_endpoint else yaw

def tunable_config_fields():
    """MPPIConfig fields settable from ROS; NX follows DYNAMICS and NU is fixed."""
    return [field for field in fields(MPPIConfig) if field.name not in ('NX', 'NU')]


def config_parameter_name(field_name):
    """ROS parameter name: the lower-case field name, except for single letters."""
    return {'H': 'horizon', 'T': 'num_samples'}.get(field_name, field_name.lower())


def ros_parameter_default(default):
    """ROS has no tuple type, so vector settings are declared as double arrays."""
    return [float(v) for v in default] if isinstance(default, tuple) else default


def config_value(name, default, value):
    """Cast a ROS parameter value to the type of its MPPIConfig default."""
    if isinstance(default, tuple):
        if len(value) != len(default):
            raise ValueError(f'{name} needs {len(default)} values, got {len(value)}')
        return tuple(float(v) for v in value)
    if isinstance(default, bool):  # checked before int: bool is an int subclass
        if not isinstance(value, bool):
            raise ValueError(f'{name} must be true or false, got {value!r}')
        return value
    return type(default)(value)


def kinematic_speed_setpoint(previous_setpoint, measured_speed, accel, cfg, dt=None):
    """Next speed setpoint: the planned acceleration integrated on the last setpoint.

    Integrating on the measured speed stalls at rest: accel * DT (at most 0.15 m/s) is
    too little for the motor to start the car, so the measured speed never rises. The
    lead limit keeps the setpoint near the real speed when the car is blocked or slips.
    """
    step = cfg.DT if dt is None else dt
    setpoint = min(previous_setpoint + accel * step, measured_speed + cfg.MAX_SPEED_LEAD)
    return float(np.clip(setpoint, cfg.MIN_SPEED, cfg.MAX_SPEED))


def route_speed_at(waypoints, x, y):
    """Target speed of the waypoint nearest to (x, y); waypoints are [x, y, yaw, v]."""
    nearest = np.argmin((waypoints[:, 0] - x) ** 2 + (waypoints[:, 1] - y) ** 2)
    return float(waypoints[nearest, 3])


def stamp_age_ms(now_ns, stamp):
    """Milliseconds from a message header stamp to now (same system clock)."""
    if stamp is None:
        return float('nan')
    return (now_ns - (stamp.sec * 1_000_000_000 + stamp.nanosec)) * 1e-6


class ControlMetricsPublisher:
    """Publish /mppi/metrics; mode/fallback counters accumulate once per control tick."""

    COUNTERS = ('selected_mode_nominal', 'selected_mode_left', 'selected_mode_right',
                'fallback_used')
    NAMES = ('route_speed', 'commanded_speed', 'measured_speed',
             'compute_ms', 'period_ms', 'odom_age_ms', 'scan_age_ms') + COUNTERS

    def __init__(self, node):
        self._publishers = {
            name: node.create_publisher(Float32, f'/mppi/metrics/{name}', 10)
            for name in self.NAMES}
        self._counts = dict.fromkeys(self.COUNTERS, 0)

    def publish(self, values, selection):
        increments = jax.device_get(selection)
        for name, increment in zip(self.COUNTERS, increments):
            self._counts[name] += int(increment)
        for name, value in {**values, **self._counts}.items():
            self._publishers[name].publish(Float32(data=float(value)))


class SentSteeringHistory:
    """Retain the delay window and the command already active at its start."""

    def __init__(self, steps, dt, delay_s=0.):
        self._steps = steps
        self._step_ns = round(dt * 1e9)
        self._window_ns = max(steps * self._step_ns, round(delay_s * 1e9))
        self._commands = []

    def record(self, stamp_ns, steering):
        commands = self._commands
        if commands and stamp_ns < commands[-1][0]:
            commands.clear()
        if commands and stamp_ns == commands[-1][0]:
            commands[-1] = (stamp_ns, steering)
        else:
            commands.append((stamp_ns, steering))
        cutoff = stamp_ns - self._window_ns
        while len(commands) > 1 and commands[1][0] <= cutoff:
            commands.pop(0)

    def predict_at_actuation(self, state, stamp_ns, cfg):
        """Advance measured pose through pending steering; speed held, projects lever if set."""
        start = stamp_ns - round(cfg.STEERING_DELAY_S * 1e9)
        pose = np.array(state, dtype=float, copy=True)
        lever = float(getattr(cfg, 'POSE_FORWARD_OFFSET', 0.0))
        if lever:
            pose[:2] -= lever * np.array([np.cos(pose[2]), np.sin(pose[2])])
        cursor, active = start, 0.
        for stamp, steer in self._commands:
            if stamp > stamp_ns:
                break
            if stamp > cursor:
                self._advance_pose(pose, active, (stamp - cursor) * 1e-9, cfg)
                cursor = stamp
            active = steer
        self._advance_pose(pose, active, (stamp_ns - cursor) * 1e-9, cfg)
        if lever:
            pose[:2] += lever * np.array([np.cos(pose[2]), np.sin(pose[2])])
        return pose.astype(np.float32)

    @staticmethod
    def _advance_pose(pose, steer, dt, cfg):
        distance = pose[3] * dt
        turn = distance * cfg.STEERING_CURVATURE_GAIN * np.tan(steer + cfg.STEERING_OFFSET) / cfg.WB
        chord = distance * np.sinc(turn / (2 * np.pi))
        mid = pose[2] + turn / 2
        pose[:3] += [chord * np.cos(mid), chord * np.sin(mid), turn]

    def prefix_at(self, stamp_ns):
        prefix = np.zeros(self._steps, dtype=np.float32)
        if not self._commands or stamp_ns < self._commands[-1][0]:
            return prefix
        stamps, angles = zip(*self._commands)
        queries = stamp_ns - self._step_ns * np.arange(self._steps, 0, -1)
        indices = np.searchsorted(stamps, queries, side='right') - 1
        known = indices >= 0
        prefix[known] = np.asarray(angles, dtype=np.float32)[indices[known]]
        return prefix


def export_occupancy_grid(path_publisher, grid, last_export, now_ns):
    """Export raw occupancy cells at debug rate without blocking control."""
    current = time.monotonic()
    if last_export is not None and current - last_export < PUBLISH_PERIOD:
        return last_export
    path_publisher.occupancy_grid.try_record(
        *jax.device_get((grid.occ, grid.origin_m)), now_ns)
    return current


def export_corridor(path_publisher, corridor, last_export, now_ns):
    """Export newest corridor balls at 2 Hz; retain last timestamp on contention."""
    if corridor is None:
        return last_export
    current = now_ns * 1e-9
    if last_export is not None and current - last_export < PUBLISH_PERIOD:
        return last_export
    if path_publisher.corridor.try_record(corridor, now_ns):
        return current
    return last_export


def export_top_paths(path_publisher, top_paths, last_export, now_ns):
    """Export top sampled paths at debug rate without blocking control."""
    if top_paths is None:
        return last_export
    current = time.monotonic()
    if last_export is not None and current - last_export < PUBLISH_PERIOD:
        return last_export
    path_publisher.top_paths.try_record(jax.device_get(top_paths), now_ns)
    return current


@dataclass(frozen=True)
class CorridorPlanSnapshot:
    """Latest complete MPPI plan snapshot copied to host memory."""
    states: np.ndarray
    controls: np.ndarray
    corridor: tuple
    plan_mono: float
    plan_stamp_ns: int
    sequence: int
    selection_metrics: object
    planning_ms: float
    grid_snapshot: tuple | None = None


class AsyncMetricRecorder:
    """Bounded per-window distributions (mean/p90/p95/max) and counters."""

    def __init__(self, capacity=256):
        self._series = {
            name: deque(maxlen=capacity)
            for name in ('plan_age_ms', 'odom_age_ms', 'plan_ms', 'mpc_ms', 'mpc_period_ms')
        }
        self._k0_shifts = deque(maxlen=capacity)
        self.tail_clamps = 0
        self.fallbacks = 0

    def record(self, name, value):
        if np.isfinite(value):
            self._series[name].append(float(value))

    def record_shift(self, k0, tail_clamped):
        self._k0_shifts.append(int(k0))
        if tail_clamped:
            self.tail_clamps += 1

    def format_summary(self):
        parts = []
        for name, values in self._series.items():
            if not values:
                continue
            arr = np.asarray(values, dtype=float)
            parts.append(
                f'{name}[n={arr.size}]={arr.mean():.2f}/'
                f'{np.percentile(arr, 90):.2f}/{np.percentile(arr, 95):.2f}/{arr.max():.2f}'
            )
            values.clear()
        if self._k0_shifts:
            shifts = np.asarray(self._k0_shifts, dtype=int)
            parts.append(f'k0_max={shifts.max()}')
            self._k0_shifts.clear()
        parts.append(f'tail_clamps={self.tail_clamps}')
        parts.append(f'fallbacks={self.fallbacks}')
        self.tail_clamps = 0
        self.fallbacks = 0
        return '; '.join(parts)


class AsyncCorridorPlanner:
    """Single background MPPI thread publishing latest-only copied plan snapshots."""

    def __init__(self, control_state, grid, course, cfg, *, plan_fn=None,
                 path_publisher=None, publish_selected=False, publish_grid=False,
                 publish_corridor=False, publish_top_paths=False):
        self.control_state = control_state
        self.grid = grid
        self.course = course
        self.cfg = cfg
        self._plan_fn = corridor_control_step if plan_fn is None else plan_fn
        self._path_publisher = path_publisher
        self._publish_selected = publish_selected
        self._publish_grid = publish_grid
        self._publish_corridor = publish_corridor
        self._publish_top_paths = publish_top_paths
        self._last_grid_export = None
        self._last_corridor_export = None
        self._last_top_export = None

        self._condition = threading.Condition()
        self._pending = None
        self._latest_plan = None
        self._error = None
        self._stop = False
        self._sequence = 0
        self._last_plan_mono = None
        self._thread = threading.Thread(
            target=self._run, name='mppi_async_planner', daemon=True)

    def start(self):
        if not self._thread.is_alive():
            self._thread.start()

    def set_course(self, course):
        """Swap the host raceline without triggering any JAX recompilation."""
        with self._condition:
            self.course = course

    def submit(self, observation, scan_pose, now_ns):
        """Queue latest observation without blocking; preserve unconsumed reset flags."""
        pose_copy = np.asarray(scan_pose, dtype=np.float32).copy()
        with self._condition:
            if self._pending is not None and bool(self._pending[0].reset) and not bool(observation.reset):
                observation = observation._replace(reset=np.bool_(True))
            self._pending = (observation, pose_copy, int(now_ns))
            self._condition.notify()

    def latest_plan(self):
        """Return newest completed plan snapshot, or raise if the planner failed."""
        with self._condition:
            if self._error is not None:
                raise self._error
            return self._latest_plan

    def stop(self, timeout=2.0):
        with self._condition:
            self._stop = True
            self._condition.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _run(self):
        while True:
            with self._condition:
                while not self._stop and self._pending is None:
                    self._condition.wait()
                if self._stop:
                    return
                item = self._pending
                self._pending = None
            try:
                snapshot = self._step_once(*item)
            except Exception as exc:  # propagate to main command authority on next read
                with self._condition:
                    self._error = exc
                    self._stop = True
                return
            with self._condition:
                self._latest_plan = snapshot

    def _step_once(self, observation, scan_pose, now_ns):
        plan_start = time.monotonic()
        elapsed = (
            float(observation.elapsed)
            if self._last_plan_mono is None
            else float(np.clip(plan_start - self._last_plan_mono, 0.0, self.cfg.DT))
        )
        planning = observation._replace(elapsed=np.float32(elapsed))
        with self._condition:
            course = self.course
        reference = build_reference(planning.x0, course, self.cfg)
        result, nominal, corridor = self._plan_fn(
            self.control_state, planning, reference, self.grid, self.cfg,
            scan_pose, export_top_paths=self._publish_top_paths)
        if self.cfg.CORRIDOR_REEVAL_RADII and hasattr(result.grid, 'spec'):
            states, controls, corridor_host, free_dist, origin_cells, has_origin = jax.device_get((
                nominal, result.state.U, corridor,
                result.grid.free_distance, result.grid.origin_cells, result.grid.has_origin,
            ))
            spec = result.grid.spec
            grid_snapshot = (
                np.asarray(free_dist, dtype=float),
                np.asarray(origin_cells, dtype=int),
                float(spec.resolution),
                float(spec.inflation_radius),
                float(spec.distance_cap),
                bool(has_origin),
            )
        else:
            states, controls, corridor_host = jax.device_get((nominal, result.state.U, corridor))
            grid_snapshot = None
        self.control_state, self.grid = result.state, result.grid
        self._last_plan_mono = plan_start
        self._record_visualizations(states, corridor_host, result.top_paths, now_ns)
        self._sequence += 1
        planning_ms = (time.monotonic() - plan_start) * 1e3
        return CorridorPlanSnapshot(
            np.asarray(states, dtype=float),
            np.asarray(controls, dtype=float),
            tuple(np.asarray(part, dtype=float) for part in corridor_host),
            plan_start,
            now_ns,
            self._sequence,
            result.selection_metrics,
            planning_ms,
            grid_snapshot=grid_snapshot,
        )

    def _record_visualizations(self, states, corridor, top_paths, now_ns):
        if self._path_publisher is None:
            return
        if self._publish_grid:
            self._last_grid_export = export_occupancy_grid(
                self._path_publisher, self.grid, self._last_grid_export, now_ns)
        if self._publish_corridor:
            self._last_corridor_export = export_corridor(
                self._path_publisher, corridor, self._last_corridor_export, now_ns)
        if self._publish_selected:
            self._path_publisher.history.try_record(states[:, :2], now_ns)
        if self._publish_top_paths:
            self._last_top_export = export_top_paths(
                self._path_publisher, top_paths, self._last_top_export, now_ns)


class MPPI(Node):
    """
    Implement Kinematic MPPI on the car
    This is just a template, you are free to implement your own node!
    """
    profiler = StageProfiler()  # disabled fallback for standalone test instances

    def __init__(self):
        super().__init__('mppi_node')
        self._configure_device()
        # launch/levine_launch.py sets track:=levine, launch/spielberg_launch.py track:=spielberg
        self.declare_parameter('track', 'levine')
        self.declare_parameter('odom_topic', '')
        track = self.get_parameter('track').value
        self.config = self._declare_controller_config()
        self.declare_parameter('tracker', 'none')
        self.declare_parameter('tracker_prebuilt_dir', '')
        self.declare_parameter('tracker_max_steer_rate', float(np.pi))
        self._steering_history = SentSteeringHistory(
            self.config.steering_delay_steps, self.config.DT, self.config.STEERING_DELAY_S)

        # MPC target: 'spline' tracks the sampled reference, 'nominal' the MPPI plan
        self.declare_parameter('tracker_reference', 'spline')
        self.tracker_reference = self.get_parameter('tracker_reference').value
        # corridor: smooth controls inside MPPI balls while preserving MPPI speed;
        # no race-line XY/yaw tracking. Smoothed controls seed the next MPPI step.
        if self.tracker_reference not in ('spline', 'nominal', 'corridor'):
            raise ValueError('tracker_reference must be spline, nominal or corridor')
        self.declare_parameter('profile_control_stages', False)
        self.profiler = StageProfiler(self.get_parameter('profile_control_stages').value)
        if (self.config.STEERING_DELAY_S and self.get_parameter('tracker').value != 'none'
                and not (self.config.CORRIDOR_ASYNC and self.tracker_reference == 'corridor')):
            raise ValueError('tracker steering_delay_s requires async corridor MPC')
        self.tracker = self._create_tracker()
        if self._is_async_corridor():
            self.get_logger().info(f'Async steering history forecast: {self.config.STEERING_DELAY_S:.3f} s')
            if self.config.DELAY_COMPENSATION:
                self.get_logger().warning('delay_compensation ignored for async corridor MPC; use steering_delay_s')
        if self.tracker is not None:
            self.tracker.profiler = self.profiler
        self._last_tracker_action = np.zeros(2)
        self._last_tracker_action_mono = None
        self._last_drive_command = np.zeros(2)  # [steering, speed setpoint]
        self._async_planner = None
        self._async_stats = AsyncMetricRecorder()
        self._last_mpc_solve_mono = None
        self._latest_odom_mono = None

        self.control_state = ControllerState(
            jax.random.PRNGKey(0),
            jnp.zeros((self.config.H, self.config.NU)),
            jnp.broadcast_to(
                jnp.array(self.config.U_STD), (self.config.H, self.config.NU)),
        )
        self.last_stamp = None
        self.last_x0 = None

        odom_topic = self.get_parameter('odom_topic').value
        assert odom_topic != ''
        self.odom_subscriber = self.create_subscription(
            Odometry, odom_topic, self.odom_callback, 1
        )
        self.drive_publisher = self.create_publisher(
            AckermannDriveStamped, '/drive', 10
        )
        self.scan_subscriber = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, 1,
        )
        self.control_timer = self.create_timer(
            self.config.DT, self.control_callback,
        )
        self._last_control_time = None
        self._latest_odom = None
        self._latest_odom_stamp = None
        self.metrics = ControlMetricsPublisher(self)
        self._odom_child_frame = ''
        self._latest_scan = None
        self._scan_cache = ScanCache()
        self._sensor_reset = False
        self._last_sensor_clock_ns = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self._control_latencies = []
        self._control_periods = []
        self._last_control_start = None
        self._stats_window_start = None

        # local grid reach ahead of the car; rollouts past it see the edge cells
        self.declare_parameter('grid_forward', 6.0)
        # Geometry is initialized after the fixed LiDAR pose becomes available.
        self.declare_parameter('obstacle_inflation', 0.22)
        self.declare_parameter('clearance_range', 0.25)
        self.declare_parameter('lidar_forward_offset', 0.0)
        self.declare_parameter('grid_max_scan_age_s', 0.20)
        self._max_scan_age_s = float(self.get_parameter('grid_max_scan_age_s').value)
        if not np.isfinite(self._max_scan_age_s) or self._max_scan_age_s <= 0:
            raise ValueError('grid_max_scan_age_s must be positive and finite')
        inflation = float(self.get_parameter('obstacle_inflation').value)
        self._grid_settings = dict(
            inflation_radius=inflation,
            distance_cap=inflation + max(
                float(self.get_parameter('clearance_range').value),
                self.config.CORRIDOR_R_MAX if self.tracker_reference == 'corridor' else 0.0),
        )
        for name in ('width', 'height', 'resolution', 'min_hit_range',
                     'decay', 'hit_inc', 'occ_threshold'):
            self.declare_parameter('grid_' + name, getattr(og.GridConfig(), name))
            self._grid_settings[name] = self.get_parameter('grid_' + name).value
        og.GridConfig(**self._grid_settings)  # fail startup on invalid tuning
        configured_width = float(self._grid_settings['width'])
        configured_height = float(self._grid_settings['height'])
        self._grid_settings = og.size_grid_for_horizon(self._grid_settings, self.config)
        if (self._grid_settings['width'] > configured_width
                or self._grid_settings['height'] > configured_height):
            self.get_logger().info(
                f"Auto-sized rolling grid for max_speed={self.config.MAX_SPEED:.2f} m/s: "
                f"{configured_width:.2f}x{configured_height:.2f} -> "
                f"{self._grid_settings['width']:.2f}x{self._grid_settings['height']:.2f} m")
        og.GridConfig(**self._grid_settings)
        self.grid = None
        self._grid_frames = None

        # TODO: load the waypoints of `track` from the package's installed waypoints/ folder:
        #       os.path.join(get_package_share_directory('hybrid_mppi'), 'waypoints', <your csv>)
        #       (ament_index_python.packages). A path like /home/you/... only exists on your laptop.
        waypoint_path = os.path.join(
            get_package_share_directory('hybrid_mppi'),
            'waypoints',
            track if track.endswith('.csv') else track + '.csv'
        )
        self.waypoints = np.loadtxt(
            waypoint_path, delimiter=',', skiprows=1
        )
        if self.waypoints.shape[1] not in (3, 4):
            raise ValueError('Waypoint CSV must contain x,y,vel or x,y,theta,vel')
        yaw = calc_waypoint_yaw(self.waypoints[:, 0], self.waypoints[:, 1])
        self.waypoints = np.column_stack((
            self.waypoints[:, :2], yaw, self.waypoints[:, -1],
        ))
        d = np.diff(self.waypoints[:, :2], axis=0)
        yaw = np.arctan2(d[:, 1], d[:, 0])
        yaw = np.append(yaw, yaw[-1])
        # reference must not outrun the car, or the x/y targets run ahead and cut corners
        self.waypoints[:, 3] = np.minimum(self.waypoints[:, 3], self.config.MAX_SPEED)
        # Fixed course geometry on host: changing raceline size never recompiles JAX.
        self.course = make_course(np.column_stack((
            self.waypoints[:, :2], yaw, self.waypoints[:, 3],
        )))
        self._lap_adapt_cfg = self._declare_lap_adapter_config()
        self._lap_map_generation = -1
        self.lap_adapter = self._create_lap_adapter()

        self.declare_parameter('publish_top_paths', False)
        self.publish_top_paths_enabled = self.get_parameter('publish_top_paths').value
        self.last_debug_export = None
        self.declare_parameter('publish_occupancy_grid', False)
        self.publish_occupancy_grid_enabled = self.get_parameter('publish_occupancy_grid').value
        self.last_grid_export = None
        self.map_obstacles = self._create_map_obstacle_debug()
        self.declare_parameter('publish_selected_paths', False)
        self.publish_selected_paths_enabled = self.get_parameter('publish_selected_paths').value
        self.declare_parameter('publish_corridor', False)
        self.publish_corridor_enabled = self.get_parameter('publish_corridor').value
        self.last_corridor_export = None
        self.declare_parameter('path_frame', 'map')
        self._publish_waypoints()
        self.path_publisher = (
            PathPublisherProcess(
                self.config.H + 1, self.get_parameter('path_frame').value,
                publish_history=self.publish_selected_paths_enabled,
                publish_top_paths=self.publish_top_paths_enabled,
                grid_settings=self._grid_settings if self.publish_occupancy_grid_enabled else None,
                publish_corridor=self.publish_corridor_enabled)
            if (self.publish_selected_paths_enabled or self.publish_top_paths_enabled
                or self.publish_occupancy_grid_enabled or self.publish_corridor_enabled) else None)

        self._sensor_wait_started_at = time.perf_counter()
        self.get_logger().info(f'MPPI initialized on {track}; waiting for odometry and LiDAR scan')

    def _declare_lap_adapter_config(self):
        values = {}
        for field in fields(LapAdapterConfig):
            name = 'lap_adapt_' + field.name
            self.declare_parameter(name, field.default)
            values[field.name] = config_value(name, field.default, self.get_parameter(name).value)
        return LapAdapterConfig(**values)

    def _create_lap_adapter(self):
        if not self._lap_adapt_cfg.enabled:
            return None
        adapter = LapAdapter(
            self.waypoints,
            self._lap_adapt_cfg,
            max_speed=self.config.MAX_SPEED,
            min_speed=self.config.MIN_SPEED,
            max_accel=self.config.MAX_ACCEL,
            min_accel=self.config.MIN_ACCEL,
        )
        self.waypoints = adapter.current_waypoints.copy()
        self.course = make_course(self.waypoints)
        self._lap_apply_srv = self.create_service(
            Trigger, '/mppi/lap_adapter/apply_update', self._srv_lap_apply)
        self._lap_rollback_srv = self.create_service(
            Trigger, '/mppi/lap_adapter/rollback', self._srv_lap_rollback)
        self._lap_reset_srv = self.create_service(
            Trigger, '/mppi/lap_adapter/reset', self._srv_lap_reset)
        self._lap_auto_srv = self.create_service(
            SetBool, '/mppi/lap_adapter/set_auto_update', self._srv_lap_auto)
        from lap_proposal_visualization import LapProposalVisualization
        self._lap_proposal_visualization = LapProposalVisualization(
            self, adapter, self.get_parameter('path_frame').value)
        self.get_logger().info(
            f'Lap adapter enabled (auto_update={self._lap_adapt_cfg.auto_update}, '
            f'initial_alat={self._lap_adapt_cfg.initial_alat:.2f} m/s^2)')
        return adapter

    def _apply_course_waypoints(self, new_waypoints):
        self.waypoints = np.asarray(new_waypoints, dtype=np.float32).copy()
        self.course = make_course(self.waypoints)
        if self._async_planner is not None:
            self._async_planner.set_course(self.course)
        if hasattr(self, 'waypoints_publisher'):
            self.waypoints_marker = self._waypoints_marker()
            self._republish_waypoints()

    def _srv_lap_apply(self, request, response):
        del request
        try:
            waypoints, _ = self.lap_adapter.apply_pending()
        except ValueError as exc:
            response.success = False
            response.message = str(exc)
            return response
        self._apply_course_waypoints(waypoints)
        response.success = True
        response.message = f'Applied lap {self.lap_adapter.lap_count} update'
        return response

    def _srv_lap_rollback(self, request, response):
        del request
        try:
            waypoints, _ = self.lap_adapter.rollback()
        except ValueError as exc:
            response.success = False
            response.message = str(exc)
            return response
        self._apply_course_waypoints(waypoints)
        response.success = True
        response.message = f'Rolled back course (history depth {len(self.lap_adapter.history)})'
        return response

    def _srv_lap_reset(self, request, response):
        del request
        self.lap_adapter.reset()
        self._apply_course_waypoints(self.lap_adapter.current_waypoints)
        response.success = True
        response.message = 'Reset lap adapter to initial course'
        return response

    def _srv_lap_auto(self, request, response):
        self.lap_adapter.cfg = replace(self.lap_adapter.cfg, auto_update=bool(request.data))
        response.success = True
        response.message = f'lap_adapt_auto_update={self.lap_adapter.cfg.auto_update}'
        return response

    def _record_lap_step(self, observation, steer_cmd, now, min_clearance=np.inf, emergency=False):
        if self.lap_adapter is None:
            return
        unmapped = None
        if self.map_obstacles is not None:
            if (self.map_obstacles.matcher is not None
                    and self.map_obstacles.generation != self._lap_map_generation):
                self.lap_adapter.set_map_field(
                    MapDistanceField.from_map_matcher(self.map_obstacles.matcher))
                self._lap_map_generation = self.map_obstacles.generation
            if self.map_obstacles.last_unmapped_stamp_ns is not None:
                age_s = (now.nanoseconds - self.map_obstacles.last_unmapped_stamp_ns) * 1e-9
                if age_s <= self._max_scan_age_s:
                    unmapped = self.map_obstacles.last_unmapped_points
        x0 = observation.x0
        speed = float(np.hypot(x0[3], x0[4]) if self.config.DYNAMICS == 'dynamic' else x0[3])
        proposal = self.lap_adapter.record_step(
            now.nanoseconds * 1e-9,
            x0[:2],
            speed,
            steer_cmd,
            max(abs(self.config.MIN_STEER), abs(self.config.MAX_STEER)),
            min_clearance=min_clearance,
            emergency=emergency,
            unmapped_points=unmapped,
        )
        if proposal is None:
            return
        s = proposal.summary
        self.get_logger().info(
            f'Lap {s.lap_index} complete in {s.lap_time_s:.2f}s '
            f'(clean={s.clean_bins}, struggle={s.struggling_bins}, unmapped={s.unmapped_bins}, '
            f'max_cte={s.max_lateral_error:.2f}m, min_clr={s.min_clearance:.2f}m, '
            f'rolled_back={proposal.rolled_back})')
        if proposal.rolled_back or self.lap_adapter.cfg.auto_update:
            self._apply_course_waypoints(self.lap_adapter.current_waypoints)

    def _publish_waypoints(self):
        """Publish the course now and once per second with a fresh stamp.

        Transient-local serves late subscribers; the periodic copy keeps the course
        visible after seeking in a recorded bag and when the viewer follows a TF frame.
        """
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.waypoints_publisher = self.create_publisher(Marker, '/mppi/waypoints', qos)
        self.waypoints_marker = self._waypoints_marker()
        self._republish_waypoints()
        self.waypoints_timer = self.create_timer(1.0, self._republish_waypoints)

    def _republish_waypoints(self):
        self.waypoints_marker.header.stamp = self.get_clock().now().to_msg()
        self.waypoints_publisher.publish(self.waypoints_marker)

    def _waypoints_marker(self):
        """Closed green line, lifted above the map so the map plane does not hide it."""
        marker = Marker()
        marker.header.frame_id = self.get_parameter('path_frame').value
        marker.ns = 'waypoints'
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.pose.position.z = 0.05
        marker.scale.x = 0.06  # line width [m]
        marker.color.g = 1.0
        marker.color.a = 1.0
        # Default zero lifetime keeps the marker visible without refreshing it.
        loop = np.vstack((self.waypoints[:, :2], self.waypoints[:1, :2]))
        marker.points = [Point(x=float(x), y=float(y), z=0.0) for x, y in loop]
        return marker

    def _create_tracker(self):
        """Optional host solver; default MPPI path needs no acados installation."""
        tracker = self.get_parameter('tracker').value
        if tracker == 'none':
            return None
        if tracker != 'acados':
            raise ValueError('tracker must be none or acados')
        if self.config.DYNAMICS == 'dynamic':
            raise ValueError('dynamic MPPI requires tracker:=none; acados assumes zero sideslip')
        from acados_tracker import AcadosTracker
        prebuilt_directory = self.get_parameter('tracker_prebuilt_dir').value
        if not prebuilt_directory:
            prebuilt_directory = os.path.join(
                get_package_prefix('hybrid_mppi'), 'lib', 'hybrid_mppi', 'acados_tracker')
        if not os.path.isfile(os.path.join(prebuilt_directory, 'acados_ocp.json')):
            raise RuntimeError(
                'Installed acados tracker missing; rebuild with '
                'colcon build --packages-select hybrid_mppi --cmake-args -DMPPI_BUILD_ACADOS=ON')
        return AcadosTracker(
            self.config,
            max_steer_rate=self.get_parameter('tracker_max_steer_rate').value,
            export_directory=prebuilt_directory,
            generate=False)

    def _declare_controller_config(self):
        """Expose every tunable MPPIConfig field as a ROS parameter (see car_config.yaml)."""
        any_type = ParameterDescriptor(dynamic_typing=True)
        values = {}
        for field in tunable_config_fields():
            name = config_parameter_name(field.name)
            self.declare_parameter(name, ros_parameter_default(field.default), any_type)
            values[field.name] = config_value(name, field.default, self.get_parameter(name).value)
        return replace(MPPIConfig(), **values)

    def _configure_device(self):
        """Select backend before allocating state; GPU requests never fall back."""
        self.declare_parameter('use_cpu', False)
        backend = 'cpu' if self.get_parameter('use_cpu').value else 'gpu'
        try:
            devices = jax.devices(backend)
        except RuntimeError as exc:
            raise RuntimeError(
                f'JAX {backend} backend unavailable. For CPU simulation, set '
                'ROS parameter use_cpu:=true.') from exc
        if not devices:
            raise RuntimeError(f'No JAX {backend} devices available')
        self.device = devices[0]
        # ROS callbacks run outside device contexts, so set the process default.
        jax.config.update('jax_default_device', self.device)
        self.get_logger().info(f'JAX controller device: {self.device}')

    def _warm_up(self):
        """Compile only after the actual sensor geometry is available."""
        start = time.perf_counter()
        async_corridor = self._is_async_corridor()
        observation = ControlObservation(
            np.zeros(self.config.NX, dtype=np.float32),
            np.zeros(self.grid.spec.num_beams, dtype=np.float32),
            np.float32(self.config.DT), np.bool_(False),
            steering_prefix=(np.zeros(self.config.steering_delay_steps, dtype=np.float32)
                             if self.config.steering_delay_steps and not async_corridor else None),
            previous_control=np.zeros(self.config.NU, dtype=np.float32) if async_corridor else None,
        )
        if self.tracker is None:
            reference = build_reference(observation.x0, self.course, self.config)
            result = control_step(
                self.control_state, observation, reference, self.grid,
                self.config, export_path=self.publish_selected_paths_enabled,
                export_top_paths=self.publish_top_paths_enabled)
        else:
            result = self._plan_for_tracker(observation, observation.x0)
        jax.block_until_ready(result)
        self.get_logger().info(
            f'MPPI ready: JAX warmup took {time.perf_counter() - start:.3f} s; {self.config}')

    def odom_callback(self, msg):
        """Cache measured motion; actuator command state is attached at each tick."""
        previous_odom = self._latest_odom
        try:
            self._latest_odom = measured_state(msg, self.config)
        except ValueError as exc:
            self._latest_odom = None
            self.get_logger().error(str(exc), throttle_duration_sec=1.0)
            self._publish_stop(self.get_clock().now())
            return
        source = (msg.header.frame_id, msg.child_frame_id)
        previous_source = getattr(self, '_pose_source', source)
        jumped = (previous_odom is not None and
                  (np.linalg.norm(self._latest_odom[:2] - previous_odom[:2]) > 1.0 or
                   abs(np.arctan2(np.sin(self._latest_odom[2] - previous_odom[2]),
                                  np.cos(self._latest_odom[2] - previous_odom[2]))) > 1.0))
        if source != previous_source or jumped:
            self._scan_cache.invalidate()
            self._latest_scan = None
            self._sensor_reset = True
        self._pose_source = source
        self._latest_odom_stamp = msg.header.stamp
        self._latest_odom_mono = time.monotonic()
        self._odom_child_frame = msg.child_frame_id if msg.child_frame_id else 'odom'
        if self._is_async_corridor() and self.grid is not None:
            min_period = 0.9 / self.config.CORRIDOR_MPC_RATE_HZ
            if (self._last_mpc_solve_mono is None
                    or (self._latest_odom_mono - self._last_mpc_solve_mono) >= min_period):
                self._async_mpc_tick(self.get_clock().now())

    def _create_map_obstacle_debug(self):
        """Keep optional CPU perception outside the collision/compute path."""
        if not (self.publish_occupancy_grid_enabled or self._lap_adapt_cfg.enabled):
            return None
        from map_obstacle_debug import MapObstacleDebug
        return MapObstacleDebug(self, publish_markers=self.publish_occupancy_grid_enabled)

    def scan_callback(self, msg):
        self._check_sensor_clock(self.get_clock().now())
        if self._latest_odom is None and self._latest_odom_stamp is None:
            self.get_logger().info(
                'Waiting for first odometry before caching LiDAR scans',
                throttle_duration_sec=5.0,
            )
            return
        try:
            accepted = self._scan_cache.accept(
                msg, self._latest_odom, self._latest_odom_stamp,
                self._max_scan_age_s)
        except ValueError as exc:
            self._scan_cache.invalidate()
            self._latest_scan = None
            self.get_logger().error(str(exc), throttle_duration_sec=1.0)
            self._publish_stop(self.get_clock().now())
            return
        if accepted:
            self._latest_scan = self._scan_cache.latest
            if self.map_obstacles is not None:
                self.map_obstacles.observe(msg)

    def _check_sensor_clock(self, now):
        current = now.nanoseconds
        monotonic = time.monotonic()
        previous_mono = getattr(self, '_last_sensor_monotonic', monotonic)
        jumped = (self._last_sensor_clock_ns is not None and
                  (current < self._last_sensor_clock_ns or
                   abs((current - self._last_sensor_clock_ns) * 1e-9 -
                       (monotonic - previous_mono)) > self._max_scan_age_s))
        if jumped:
            self._scan_cache.invalidate(clock_reset=True)
            self._latest_scan = None
            self._sensor_reset = True
            self._last_control_time = None
        self._last_sensor_clock_ns = current
        self._last_sensor_monotonic = monotonic

    def _lookup_lidar_pose(self, scan_frame, scan_stamp):
        """Return the LiDAR pose relative to the odometry pose [forward m, left m, yaw].

        The particle filter estimates the pose of the laser frame itself, so the
        default offset is 0. Set lidar_forward_offset for a pose source at another
        point (e.g. 0.2667 for a rear-axle pose: the LiDAR is 10.5 in ahead of it).
        """
        return (float(self.get_parameter('lidar_forward_offset').value), 0.0, 0.0)

    def _ensure_grid(self, scan):
        """Rebuild on sensor geometry or pose-source/frame changes."""
        scan_frame, scan_stamp = scan.frame, scan.stamp
        frames = (self._pose_source, scan_frame, scan.geometry)
        if self._grid_frames == frames:
            return True
        lidar_pose = self._lookup_lidar_pose(scan_frame, scan_stamp)
        if lidar_pose is None:
            return False
        if self._grid_frames is None:
            self.get_logger().info(
                f'Odometry and LiDAR scan ready after '
                f'{time.perf_counter() - self._sensor_wait_started_at:.3f} s')
        # Do not leave a previous drive command active during JAX compilation.
        self._publish_stop(self.get_clock().now())
        grid_start = time.perf_counter()
        settings = dict(self._grid_settings, angle_min=scan.angle_min,
                        angle_max=scan.angle_min + (len(scan.ranges) - 1) * scan.angle_increment,
                        num_beams=len(scan.ranges))
        self.grid = og.OccupancyGrid.create(lidar_pose=lidar_pose, **settings)
        self._sensor_reset = True
        jax.block_until_ready(self.grid)
        self.get_logger().info(
            f'Occupancy grid ready in {time.perf_counter() - grid_start:.3f} s; starting JAX warmup')
        self._warm_up()
        # Compilation pauses are not steady-state control-loop measurements.
        self._control_latencies.clear()
        self._control_periods.clear()
        self._last_control_start = None
        self._stats_window_start = None
        self._grid_frames = frames
        return True

    def _is_async_corridor(self):
        return (getattr(self, 'tracker', None) is not None
                and getattr(self, 'tracker_reference', None) == 'corridor'
                and self.config.CORRIDOR_ASYNC)

    def _ensure_async_planner(self):
        if self._async_planner is None:
            self._async_planner = AsyncCorridorPlanner(
                self.control_state,
                self.grid,
                self.course,
                replace(self.config, STEERING_DELAY_S=0.),  # history already applied on host
                path_publisher=getattr(self, 'path_publisher', None),
                publish_selected=self.publish_selected_paths_enabled,
                publish_grid=self.publish_occupancy_grid_enabled,
                publish_corridor=self.publish_corridor_enabled,
                publish_top_paths=self.publish_top_paths_enabled,
            )
            self._async_planner.start()
        return self._async_planner

    def control_callback(self):
        now = self.get_clock().now()
        if self._is_async_corridor():
            self._async_watchdog_tick(now)
            return
        observation = self._prepare_control_observation(now)
        if observation is None:
            return
        control_start = time.perf_counter()
        if self.tracker is None:
            reference = build_reference(observation.x0, self.course, self.config)
            with self.profiler.measure('gpu.direct_complete'):
                result = control_step(
                    self.control_state, observation, reference, self.grid,
                    self.config, export_path=self.publish_selected_paths_enabled,
                    export_top_paths=self.publish_top_paths_enabled)
                self.profiler.wait(result)
            with self.profiler.measure('host.direct_readback_and_publish'):
                self._publish_control_result(result, observation, now)
        else:
            result = self._track_and_publish(observation, now)
        with self.profiler.measure('host.metrics'):
            self._publish_metrics(observation, control_start, now, result.selection_metrics)
        self._log_control_stats(control_start)

    def _publish_metrics(self, observation, control_start, now, selection):
        """Speed tracking and latency of this tick; runs before stats advance the period."""
        x0 = observation.x0
        last_start = self._last_control_start
        self.metrics.publish({
            'route_speed': route_speed_at(self.waypoints, x0[0], x0[1]),
            'commanded_speed': self._last_drive_command[1],
            'measured_speed': np.hypot(x0[3], x0[4]) if self.config.DYNAMICS == 'dynamic' else x0[3],
            'compute_ms': (time.perf_counter() - control_start) * 1e3,
            'period_ms': (control_start - last_start) * 1e3 if last_start is not None else float('nan'),
            'odom_age_ms': stamp_age_ms(now.nanoseconds, self._latest_odom_stamp),
            'scan_age_ms': stamp_age_ms(now.nanoseconds, self._latest_scan.stamp),
        }, selection=selection)

    def _track_and_publish(self, observation, now):
        """Plan on GPU, track on CPU, then publish one command."""
        with self.profiler.measure('host.delay_prediction'):
            planning = observation._replace(x0=np.asarray(compensate_delay(
                observation.x0, self._last_tracker_action, self.config), dtype=np.float32))
        with self.profiler.measure('gpu.plan_complete'):
            result, nominal, corridor = self._plan_for_tracker(planning, observation.x0)
            self.profiler.wait((result, nominal, corridor))
        self.control_state, self.grid = result.state, result.grid
        with self.profiler.measure('host.grid_debug'):
            self._publish_occupancy_grid(observation, now)
        with self.profiler.measure('host.plan_readback'):
            states, controls, reference, corridor = jax.device_get(
                (nominal, result.state.U, result.reference, corridor))
        target = None if self.tracker_reference == 'nominal' else reference
        with self.profiler.measure('host.corridor_debug'):
            self._publish_corridor(corridor, now)
        try:
            with self.profiler.measure('mpc.total'):
                tracked = self.tracker.solve(
                    planning.x0, states, controls, self._last_tracker_action, target, corridor)
        except (RuntimeError, ValueError) as exc:
            self.get_logger().error(f'Tracker rejected command: {exc}', throttle_duration_sec=1.0)
            self._record_lap_step(observation, 0.0, now, emergency=True)
            with self.profiler.measure('host.stop_publish'):
                self._publish_stop(now)
            return result
        min_clr = float(corridor[1][0]) if corridor is not None else np.inf
        self._record_lap_step(observation, tracked[0][1], now, min_clearance=min_clr)
        with self.profiler.measure('host.feedback_upload'):
            self._last_tracker_action = tracked[0].copy()
            self._feed_back_smoothed(tracked, corridor)
            self.profiler.wait(self.control_state.U)
        with self.profiler.measure('host.drive_publish'):
            self._publish_drive(tracked[0], observation.x0, now)
        with self.profiler.measure('host.path_debug'):
            if self.publish_selected_paths_enabled:
                self.path_publisher.history.try_record(states[:, :2], now.nanoseconds)
            self._publish_top_paths(result.top_paths, now)
        return result

    def _plan_for_tracker(self, planning, scan_pose):
        """One compiled dispatch: MPPI, plus the corridor in corridor mode."""
        cfg = replace(self.config, STEERING_DELAY_S=0.) if self._is_async_corridor() else self.config
        reference = build_reference(planning.x0, self.course, cfg)
        if self.tracker_reference == 'corridor':
            return corridor_control_step(
                self.control_state, planning, reference, self.grid, cfg,
                np.asarray(scan_pose, dtype=np.float32),
                export_top_paths=self.publish_top_paths_enabled)
        result, nominal = tracking_control_step(
            self.control_state, planning, reference, self.grid, self.config,
            export_top_paths=self.publish_top_paths_enabled,
            scan_pose=np.asarray(scan_pose, dtype=np.float32))
        return result, nominal, None

    def _feed_back_smoothed(self, tracked, corridor):
        """Corridor mode (paper Alg. 1): the smoothed sequence is the next MPPI mean."""
        if corridor is None or self.config.CORRIDOR_ASYNC or not self.config.CORRIDOR_FEEDBACK:
            return
        self.control_state = self.control_state._replace(
            U=jnp.asarray(tracked, dtype=self.control_state.U.dtype))

    def _submit_async_observation(self, planner, observation, now):
        """Both optimizers start at command arrival; scans stay at acquisition pose."""
        x0 = observation.x0
        if self.config.STEERING_DELAY_S:
            x0 = self._steering_history.predict_at_actuation(x0, now.nanoseconds, self.config)
        scan_pose = observation.x0[:3] if observation.scan_pose is None else observation.scan_pose
        planning = observation._replace(
            x0=x0, steering_prefix=None, scan_pose=scan_pose,
            previous_control=self._last_tracker_action.astype(np.float32))
        planner.submit(planning, scan_pose, now.nanoseconds)
        return planning.x0

    def _async_watchdog_tick(self, now):
        """Handle startup warmup, missing/stalled sensors, and 1 Hz stats in async mode."""
        observation = self._prepare_control_observation(now)
        if observation is None:
            return
        odom_mono = getattr(self, '_latest_odom_mono', None)
        if odom_mono is not None and (time.monotonic() - odom_mono) > max(2.0 * self.config.DT, 0.2):
            self._publish_stop(now)
            return
        planner = self._ensure_async_planner()
        try:
            snapshot = planner.latest_plan()
        except Exception as exc:
            self.get_logger().error(f'Async MPPI planner failed: {exc}', throttle_duration_sec=1.0)
            self._publish_stop(now)
            return
        if snapshot is None:
            self._submit_async_observation(planner, observation, now)
            self._publish_stop(now)
        self._log_control_stats(time.perf_counter(), record_sample=False)

    def _async_mpc_tick(self, now):
        """Solve MPC at odometry rate using the latest time-shifted MPPI corridor."""
        observation = self._prepare_control_observation(now)
        if observation is None:
            return
        control_start = time.perf_counter()
        planner = self._ensure_async_planner()
        planning_x0 = self._submit_async_observation(planner, observation, now)
        try:
            snapshot = planner.latest_plan()
        except Exception as exc:
            self.get_logger().error(f'Async MPPI planner failed: {exc}', throttle_duration_sec=1.0)
            self._async_stats.fallbacks += 1
            self._publish_stop(now)
            return
        if snapshot is None:
            self._publish_stop(now)
            return

        from acados_tracker import align_corridor_horizon
        solve_mono = time.monotonic()
        dt_plan = max(0.0, solve_mono - snapshot.plan_mono)
        last_action_mono = getattr(self, '_last_tracker_action_mono', None)
        dt_cmd = (
            self.config.DT if last_action_mono is None
            else float(np.clip(solve_mono - last_action_mono, 1e-4, self.config.DT))
        )
        try:
            grid_snap = getattr(snapshot, 'grid_snapshot', None) if self.config.CORRIDOR_REEVAL_RADII else None
            states, controls, corridor, k0, first_invalid = align_corridor_horizon(
                snapshot.states, snapshot.controls, snapshot.corridor, dt_plan, self.config,
                x0=planning_x0 if self.config.CORRIDOR_CONTINUOUS_ALIGN or grid_snap is not None else None,
                continuous=self.config.CORRIDOR_CONTINUOUS_ALIGN,
                grid_snapshot=grid_snap,
            )
            with self.profiler.measure('mpc.total'):
                tracked = self.tracker.solve(
                    planning_x0, states, controls, self._last_tracker_action,
                    reference=states, corridor=corridor, dt_cmd=dt_cmd)
            self._last_tracked_plan = tracked.copy()
            self._last_tracked_mono = solve_mono
            self._consecutive_mpc_fallbacks = 0
        except (RuntimeError, ValueError) as exc:
            self.get_logger().error(f'Tracker rejected command: {exc}', throttle_duration_sec=1.0)
            self._async_stats.fallbacks += 1
            self._record_lap_step(observation, 0.0, now, emergency=True)
            with self.profiler.measure('host.stop_publish'):
                self._publish_stop(now)
            return

        min_clr = float(corridor[1][0]) if corridor is not None else np.inf
        self._record_lap_step(observation, tracked[0][1], now, min_clearance=min_clr)
        self._last_tracker_action = tracked[0].copy()
        self._last_tracker_action_mono = time.monotonic()
        if self._last_mpc_solve_mono is not None:
            self._async_stats.record('mpc_period_ms', (solve_mono - self._last_mpc_solve_mono) * 1e3)
        self._last_mpc_solve_mono = solve_mono
        with self.profiler.measure('host.drive_publish'):
            self._publish_drive(tracked[0], observation.x0, now, dt=dt_cmd)
        self._async_stats.record('plan_age_ms', dt_plan * 1e3)
        self._async_stats.record('odom_age_ms', stamp_age_ms(now.nanoseconds, self._latest_odom_stamp))
        self._async_stats.record('plan_ms', snapshot.planning_ms)
        self._async_stats.record('mpc_ms', (time.perf_counter() - control_start) * 1e3)
        self._async_stats.record_shift(k0, first_invalid is not None)
        with self.profiler.measure('host.metrics'):
            self._publish_metrics(observation, control_start, now, snapshot.selection_metrics)
        self._log_control_stats(control_start)

    def _fallback_async_action(self, solve_mono):
        """Shift previous collision-free tracked plan for up to CORRIDOR_FALLBACK_TICKS."""
        max_ticks = getattr(self.config, 'CORRIDOR_FALLBACK_TICKS', 0)
        plan = getattr(self, '_last_tracked_plan', None)
        plan_mono = getattr(self, '_last_tracked_mono', None)
        count = getattr(self, '_consecutive_mpc_fallbacks', 0)
        if max_ticks <= 0 or plan is None or plan_mono is None or count >= max_ticks:
            return None
        elapsed = max(0.0, solve_mono - plan_mono)
        shift = min(int(elapsed / self.config.DT), len(plan) - 1)
        self._consecutive_mpc_fallbacks = count + 1
        return np.vstack((plan[shift:], np.repeat(plan[-1:], shift, axis=0)))

    def _prepare_control_observation(self, now):
        """Validate sensors and compute host-side timing/reset policy."""
        self._check_sensor_clock(now)
        odom = self._latest_odom
        scan = self._latest_scan

        if odom is None:
            self._publish_stop(now)
            return

        now_sec = now.nanoseconds * 1e-9
        x0 = self._observed_vehicle_state(odom)
        if not np.isfinite(x0).all():
            self.get_logger().error('Non-finite odometry; stopping', throttle_duration_sec=1.0)
            self._publish_stop(now)
            return

        if scan is None:
            self.get_logger().warning(
                'No scan received yet; publishing stop command',
                throttle_duration_sec=1.0,
            )
            self._publish_stop(now)
            return

        age_s = stamp_age_ms(now.nanoseconds, scan.stamp) * 1e-3
        if not 0 <= age_s <= self._max_scan_age_s:
            self._publish_stop(now)
            return
        if not self._ensure_grid(scan):
            self._publish_stop(now)
            return
        # Warmup may have blocked long enough to invalidate this observation.
        age_s = stamp_age_ms(self.get_clock().now().nanoseconds, scan.stamp) * 1e-3
        if not 0 <= age_s <= self._max_scan_age_s:
            self._publish_stop(self.get_clock().now())
            return

        elapsed = (
            self.config.DT
            if self._last_control_time is None
            else now_sec - self._last_control_time
        )
        self._last_control_time = now_sec
        elapsed = float(np.clip(elapsed, 0.0, self.config.DT))

        reset = self._sensor_reset
        self._sensor_reset = False
        self.last_x0 = x0.copy()
        steering_prefix = (self._steering_history.prefix_at(now.nanoseconds)
                           if self.config.steering_delay_steps and not self._is_async_corridor() else None)
        return ControlObservation(
            x0.astype(np.float32), scan.ranges, np.float32(elapsed), np.bool_(reset),
            np.float32(scan.range_max), steering_prefix, np.float32(scan.range_min),
            np.int32(scan.sequence), scan.pose)

    def _observed_vehicle_state(self, odom):
        """Use latest published setpoints, not command state from an older odom tick."""
        if self.config.DYNAMICS == 'kinematic':
            return odom
        return np.concatenate((odom, self._last_drive_command))

    def _publish_control_result(self, result, observation, now):
        """Keep persistent arrays resident; read back only publication outputs."""
        self.control_state = result.state
        self.grid = result.grid
        self._publish_occupancy_grid(observation, now)
        action, feasible = jax.device_get((result.action, result.feasible))
        if not feasible:
            self.get_logger().warning(
                'No model-feasible MPPI trajectory; stopping', throttle_duration_sec=1.0)
            self._record_lap_step(observation, 0.0, now, emergency=True)
            self._publish_stop(now)
            return
        self._record_lap_step(observation, action[1], now)
        self._publish_drive(action, observation.x0, now)
        if self.publish_selected_paths_enabled:
            path_xy = jax.device_get(result.path_xy)
            self.path_publisher.history.try_record(path_xy, now.nanoseconds)
        self._publish_top_paths(result.top_paths, now)

    def _publish_occupancy_grid(self, observation, now):
        """Export only raw cells at debug rate; child builds the ROS message."""
        if not self.publish_occupancy_grid_enabled:
            return
        self.last_grid_export = export_occupancy_grid(
            self.path_publisher, self.grid, self.last_grid_export, now.nanoseconds)

    def _publish_corridor(self, corridor, now):
        """Throttle bounded host snapshots; sidecar owns circle construction/ROS."""
        if not self.publish_corridor_enabled or corridor is None:
            return
        self.last_corridor_export = export_corridor(
            self.path_publisher, corridor, self.last_corridor_export, now.nanoseconds)

    def _publish_top_paths(self, top_paths, now):
        """Read back bounded diagnostics; child owns all debug ROS work."""
        if top_paths is None:
            return
        self.last_debug_export = export_top_paths(
            self.path_publisher, top_paths, self.last_debug_export, now.nanoseconds)

    def _publish_drive(self, action, x0, now, dt=None):
        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp = now.to_msg()
        drive_msg.drive.steering_angle = float(action[1])
        step = self.config.DT if dt is None else dt

        if self.config.DYNAMICS == 'dynamic':
            # x0[7] is the previous setpoint, exactly as the dynamic rollout integrates it.
            target_speed = np.clip(x0[7] + float(action[0]) * step,
                                   self.config.MIN_SPEED, self.config.MAX_SPEED)
        else:
            target_speed = kinematic_speed_setpoint(
                self._last_drive_command[1], x0[3], float(action[0]), self.config, dt=step)

        drive_msg.drive.speed = float(target_speed)
        self._send_drive_command(drive_msg)

    def _send_drive_command(self, msg):
        publish_stamp = self.get_clock().now() if self.config.STEERING_DELAY_S else None
        self.drive_publisher.publish(msg)
        self._last_drive_command = np.array([msg.drive.steering_angle, msg.drive.speed])
        if publish_stamp is not None:
            self._steering_history.record(publish_stamp.nanoseconds, msg.drive.steering_angle)

    def _log_control_stats(self, start, record_sample=True):
        """Wall-clock hot-path timings, synchronized by the selected-action readback.

        Includes drive publication and optional selected-XY readback/copy. Excludes input
        checks, TF lookup, warmup, skipped ticks, and this summary's logging cost.
        """
        end = time.perf_counter()
        if record_sample:
            self._control_latencies.append(end - start)
            if self._last_control_start is not None:
                self._control_periods.append(start - self._last_control_start)
            self._last_control_start = start
        if self._stats_window_start is None:
            self._stats_window_start = start
        if end - self._stats_window_start < 1.0:
            return

        latency_ms = np.asarray(self._control_latencies) * 1e3
        period_ms = np.asarray(self._control_periods) * 1e3
        budget_ms = (1e3 / self.config.CORRIDOR_MPC_RATE_HZ
                     if self._is_async_corridor() else self.config.DT * 1e3)
        overruns = np.count_nonzero(latency_ms > budget_ms) if latency_ms.size else 0
        latency_stats = (
            f'{latency_ms.mean():.2f}/{np.percentile(latency_ms, 95):.2f}/{latency_ms.max():.2f}'
            if latency_ms.size else 'n/a'
        )
        period_stats = (
            f'{period_ms.mean():.2f}/{np.percentile(period_ms, 95):.2f}/{period_ms.max():.2f}'
            if period_ms.size else 'n/a'
        )
        self.get_logger().info(
            f'Control loop: n={latency_ms.size}, '
            f'latency ms mean/p95/max={latency_stats}, '
            f'period ms mean/p95/max={period_stats}, '
            f'latency > {budget_ms:.1f} ms: {overruns}/{latency_ms.size}, '
            f'publish_selected_paths={self.publish_selected_paths_enabled}, '
            f'publish_top_paths={self.publish_top_paths_enabled}'
        )
        if self._is_async_corridor():
            async_summary = self._async_stats.format_summary()
            if async_summary:
                self.get_logger().info(
                    f'Async corridor ms mean/p90/p95/max: {async_summary}')
        self.profiler.log_summary(self.get_logger())
        self._control_latencies.clear()
        self._control_periods.clear()
        self._stats_window_start = end

    def _publish_stop(self, stamp):
        self._last_tracker_action = np.zeros(2)
        self._last_tracker_action_mono = None
        msg = AckermannDriveStamped()
        msg.header.stamp = stamp.to_msg()
        msg.drive.speed = 0.0
        msg.drive.steering_angle = 0.0
        self._send_drive_command(msg)

    def stop_vehicle(self, repeats=5):
        """Leave the car stopped: the driver keeps applying the last /drive."""
        if not rclpy.ok():
            return
        for _ in range(repeats):
            self._publish_stop(self.get_clock().now())
            time.sleep(0.01)

    def destroy_node(self):
        """Stop async planner before closing the publisher process and ROS node."""
        if getattr(self, '_async_planner', None) is not None:
            self._async_planner.stop()
        if self.path_publisher is not None:
            self.path_publisher.close()
        return super().destroy_node()


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def main(args=None):
    # Own SIGINT/SIGTERM: rclpy's handler shuts the context down first, and the
    # stop command could no longer be published.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, _interrupt)
    signal.signal(signal.SIGTERM, _interrupt)
    print("MPPI Initialized")
    mppi_node = None
    try:
        mppi_node = MPPI()
        rclpy.spin(mppi_node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if mppi_node is not None:
            mppi_node.stop_vehicle()
            mppi_node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
