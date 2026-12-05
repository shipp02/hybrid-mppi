#!/usr/bin/env python3
"""Kinematic MPPI path tracking with LiDAR obstacle avoidance."""
from dataclasses import fields, replace
from functools import partial
from typing import NamedTuple
import os
import signal
import time

import jax
import jax.numpy as jnp
import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32, Float64MultiArray
from visualization_msgs.msg import Marker

from controller_config import MPPIConfig
from steering_observer_diagnostics import Reason, VERSION, TOPIC as STEERING_OBSERVER_TOPIC
import occupancy_grid as og
from quintic_spline import (QuinticSpline, evaluate_pose, fit_quintic_spline, project_onto_spline,
                            sample_quintic_reference)
from selected_path_publisher import PathPublisherProcess, PUBLISH_PERIOD
from utils import shift_sequence

UpdateRaceline = None
try:
    from raceline_msgs.srv import UpdateRaceline
except ImportError:
    pass


# ---------------------------------------------------------------- vehicle model

def measured_state(msg, cfg):
    """[x, y, yaw, v] from an Odometry message."""
    position = msg.pose.pose.position
    q = msg.pose.pose.orientation
    velocity = msg.twist.twist.linear
    yaw = np.arctan2(2.0 * (q.w * q.z + q.x * q.y),
                     1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    return np.array([position.x, position.y, yaw, np.hypot(velocity.x, velocity.y)],
                    dtype=np.float64)


def turning_length(v, cfg):
    """What the wheelbase is to the kinematic bicycle, at speed v: the car turns with
    yaw rate v tan(delta) / turning_length. It grows with speed (UNDERSTEER): the tyres
    slip sideways under load, the front ones more, so the same steering turns less."""
    return cfg.WB + cfg.UNDERSTEER * v ** 2


def dynamics(x, u, cfg, steering_bias=(0.0, 0.0)):
    """Bicycle with understeer and a grip limit: state [x, y, yaw, v], input [a, delta].

    Below the grip limit the yaw rate is v tan(delta) / turning_length(v). On the race
    floor the car turned 0.9 of the kinematic rate at 2 m/s, 0.72 at 3.2 and 0.56 at
    4.2 m/s, whatever the steering asked for (houston2, 2026-12-02). Planned with the
    kinematic rate, every pass of the bend after the main straight ran 1.0-1.5 m wide:
    the plan steered for 3.6 m/s^2 and the car turned with 2.65.
    Beyond MAX_LAT_ACCEL of lateral acceleration the front slides and the yaw rate stays
    at MAX_LAT_ACCEL / v: the car runs wide. cost_components lowers the speed target of
    steps that steer that hard, so slowing down is what pays.
    """
    _, _, yaw, v = x
    a, delta = u
    delta = delta + steering_bias[0] + steering_bias[1] * jnp.maximum(a, 0.0)
    grip = cfg.MAX_LAT_ACCEL / jnp.maximum(jnp.abs(v), 0.1)
    yaw_rate = jnp.clip(v * jnp.tan(delta) / turning_length(v, cfg), -grip, grip)
    return jnp.array([v * jnp.cos(yaw), v * jnp.sin(yaw), yaw_rate, a])


def step(x, u, cfg, steering_bias=(0.0, 0.0)):
    """RK4 step over DT, with the acceleration bounded so the speed stays in range."""
    lower = jnp.minimum(cfg.MAX_ACCEL, (cfg.MIN_SPEED - x[3]) / cfg.DT)
    upper = jnp.maximum(cfg.MIN_ACCEL, (cfg.MAX_SPEED - x[3]) / cfg.DT)
    u = u.at[0].set(jnp.clip(jnp.clip(u[0], cfg.MIN_ACCEL, cfg.MAX_ACCEL), lower, upper))
    dt = cfg.DT
    k1 = dynamics(x, u, cfg, steering_bias)
    k2 = dynamics(x + 0.5 * dt * k1, u, cfg, steering_bias)
    k3 = dynamics(x + 0.5 * dt * k2, u, cfg, steering_bias)
    k4 = dynamics(x + dt * k3, u, cfg, steering_bias)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def apply_steering_delay(U, steering_prefix, steps):
    """Steering the car applies at each step: the commands already sent, then U."""
    if steps == 0:
        return U
    if steering_prefix is None or steering_prefix.shape != (steps,):
        raise ValueError('steering prefix must contain one command per delay step')
    return U.at[:, 1].set(jnp.concatenate((steering_prefix, U[:-steps, 1])))


def simulate(x0, U, cfg, steering_prefix=None, steering_bias=(0.0, 0.0)):
    """States x_0 ... x_H of one control sequence, shape (H+1, NX)."""
    def f(x, u):
        x = step(x, u, cfg, steering_bias)
        return x, x

    applied = apply_steering_delay(U, steering_prefix, cfg.steering_delay_steps)
    _, states = jax.lax.scan(f, x0, applied)
    return jnp.concatenate((x0[jnp.newaxis, :], states), axis=0)


def rollout(x0, U, cfg, steering_prefix=None, steering_bias=(0.0, 0.0)):
    """simulate() for every sampled sequence, shape (T, H+1, NX)."""
    return jax.vmap(simulate, in_axes=(None, 0, None, None, None))(
        x0, U, cfg, steering_prefix, steering_bias)


# ---------------------------------------------------------------- frames

def trajectory_to_car_frame(ref_traj, x, y, yaw):
    """Convert states from world coordinates to car coordinates."""
    ref_traj = jnp.asarray(ref_traj)
    dx = ref_traj[:, 0] - x
    dy = ref_traj[:, 1] - y
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    local_yaw = jnp.arctan2(jnp.sin(ref_traj[:, 2] - yaw), jnp.cos(ref_traj[:, 2] - yaw))
    return ref_traj.at[:, :3].set(jnp.stack((c * dx + s * dy, -s * dx + c * dy, local_yaw), axis=1))


def pose_ahead(states, distance):
    """States with their position moved `distance` along the heading (negative: back)."""
    return (states.at[..., 0].add(distance * jnp.cos(states[..., 2]))
            .at[..., 1].add(distance * jnp.sin(states[..., 2])))


def trajectory_to_grid_frame(trajectory, grid, cfg):
    """Where rear-axle states are checked against obstacles, in the frame of the grid.

    The checked point is the pose point, REAR_AXLE_TO_POSE ahead of the rear axle
    (on the car the LiDAR, close to the front). The grid frame is the pose its scan
    was taken at.
    """
    return trajectory_to_car_frame(pose_ahead(trajectory, cfg.REAR_AXLE_TO_POSE),
                                   grid.pose[0], grid.pose[1], grid.pose[2])


# ---------------------------------------------------------------- cost

def speed_error_squared(speed, wanted, grip_speed):
    """Squared speed error of a rollout that should drive `wanted`, but no faster than
    `grip_speed`, the speed its own steering allows.

    Slower than both: the error to `wanted`. Faster than grip_speed: the speed given up
    by steering (wanted - grip_speed) and the excess over grip_speed, both squared, so
    the best speed for a given steering is grip_speed, and steering never lowers the cost.
    Measuring the error to min(wanted, grip_speed) instead rewarded steering: a rollout
    slower than `wanted` cut its error by steering more, sampled steering noise
    included. The sampling spread then stayed wide and the car held about 3 m/s on a
    straight with a 6 m/s target (houston2, 2026-11-30).
    """
    limit = jnp.minimum(wanted, grip_speed)
    return (wanted - jnp.minimum(speed, limit)) ** 2 + jnp.maximum(speed - limit, 0.0) ** 2


def steering_grip_speed(delta, cfg):
    """The speed at which steering delta uses GRIP_MARGIN of the grip:
    v^2 tan(delta) / turning_length(v) = GRIP_MARGIN x MAX_LAT_ACCEL, solved for v."""
    a_lat = cfg.GRIP_MARGIN * cfg.MAX_LAT_ACCEL
    lost_to_understeer = cfg.UNDERSTEER * a_lat if cfg.UNDERSTEER else 0.0   # no 0 x inf without a grip limit
    return jnp.sqrt(a_lat * cfg.WB / jnp.maximum(jnp.abs(jnp.tan(delta)) - lost_to_understeer, 1e-3))


def cost_components(X, U, ref, cfg, grid, route=None):
    """Per-step cost terms of one rollout X (H+1, NX) against the reference.

    route (race mode, see route_ahead): errors to the nearest route point instead of
    the time-indexed reference, and the speed target is as fast as the grip allows.
    """
    q_lateral, q_yaw, q_speed = cfg.Q
    grip_speed = steering_grip_speed(U[:, 1], cfg)
    if route is None:
        error = X[1:] - ref[1:]
        yaw_ref = ref[1:, 2]
        lateral = -jnp.sin(yaw_ref) * error[:, 0] + jnp.cos(yaw_ref) * error[:, 1]
        yaw_error = jnp.arctan2(jnp.sin(error[:, 2]), jnp.cos(error[:, 2]))
        speed_cost = q_speed * speed_error_squared(X[1:, 3], ref[1:, 3], grip_speed)
    else:
        distance = ((X[1:, None, 0] - route[None, :, 0]) ** 2
                    + (X[1:, None, 1] - route[None, :, 1]) ** 2)
        nearest = route[jnp.argmin(distance, axis=1)]
        lateral = (-jnp.sin(nearest[:, 2]) * (X[1:, 0] - nearest[:, 0])
                   + jnp.cos(nearest[:, 2]) * (X[1:, 1] - nearest[:, 1]))
        yaw_error = jnp.arctan2(jnp.sin(X[1:, 2] - nearest[:, 2]), jnp.cos(X[1:, 2] - nearest[:, 2]))
        speed_cost = (q_speed * speed_error_squared(X[1:, 3], jnp.minimum(cfg.MAX_SPEED, nearest[:, 3]), grip_speed)
                      - cfg.PROGRESS_WEIGHT * X[1:, 3] * jnp.cos(yaw_error))
    tracking = q_lateral * lateral ** 2 + q_yaw * yaw_error ** 2 + speed_cost

    # Obstacles: a penalty for each step inside an inflated zone, larger near the car
    # and deeper inside the zone (so samples that leave the zone sooner are preferred).
    grid_traj = trajectory_to_grid_frame(X[1:], grid, cfg)
    local_traj = trajectory_to_car_frame(X[1:], X[0, 0], X[0, 1], X[0, 2])
    local_xy = jnp.concatenate((jnp.zeros((1, 2)), local_traj[:, :2]), axis=0)
    path_dist = jnp.cumsum(jnp.linalg.norm(jnp.diff(local_xy, axis=0), axis=1))
    clearance = grid.clearance(grid_traj)
    depth = jnp.maximum(grid.spec.inflation_radius - clearance, 0.0)
    blocked = ~grid.is_free(grid_traj)
    obstacle = cfg.OBSTACLE_WEIGHT * jnp.where(blocked, 10.0 / (1.0 + path_dist) * (1.0 + 20.0 * depth), 0.0)
    # Soft push away from anything closer than distance_cap.
    spec = grid.spec
    nearness = jnp.clip((spec.distance_cap - clearance)
                        / (spec.distance_cap - spec.inflation_radius), 0.0, 1.0)
    return dict(tracking=tracking, obstacle=obstacle,
                clearance=cfg.CLEARANCE_WEIGHT * nearness ** 2, depth=depth)


def total_cost(parts):
    return parts['tracking'] + parts['obstacle'] + parts['clearance']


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


# ---------------------------------------------------------------- sampling and update

def explore_count(cfg):
    """How many of the T samples are escape candidates (see sample_controls)."""
    return int(cfg.T * cfg.EXPLORE_FRACTION)


def sample_controls(key, U, U_std, cfg):
    """T sequences around U (T, H, NU): uniform with the given std, inside the bounds.

    The noise is correlated over time (AR(1), NOISE_RHO), so a sample is a smooth
    deviation from U rather than independent jitter at every step.

    U_std is the adapted std, small while the car follows the route. The first
    explore_count samples are escape candidates, used only when the plan runs into
    an obstacle: they are drawn with the full cfg.U_STD, and the very first one is
    full braking, so a way to stop is always among them.
    """
    lower = jnp.array((cfg.MIN_ACCEL, cfg.MIN_STEER))
    upper = jnp.array((cfg.MAX_ACCEL, cfg.MAX_STEER))
    eps = jax.random.normal(key, (cfg.H, cfg.T, cfg.NU))

    def ar1(z_prev, e):
        z = cfg.NOISE_RHO * z_prev + jnp.sqrt(1.0 - cfg.NOISE_RHO ** 2) * e
        return z, z

    _, z = jax.lax.scan(ar1, eps[0], eps[1:], unroll=4)
    z = jnp.concatenate((eps[:1], z), axis=0).transpose(1, 0, 2)
    explore = jnp.arange(cfg.T)[:, None, None] < explore_count(cfg)
    std = jnp.where(explore, jnp.array(cfg.U_STD), U_std)
    lo = jnp.maximum(lower, U - jnp.sqrt(3.0) * std)
    hi = jnp.minimum(upper, U + jnp.sqrt(3.0) * std)
    samples = lo + jax.scipy.stats.norm.cdf(z) * (hi - lo)
    samples = samples.at[-1].set(U)  # keep the current plan as a candidate
    if explore_count(cfg):
        samples = samples.at[0].set(U.at[:, 0].set(cfg.MIN_ACCEL))
    return samples


def mppi_weights(S, cfg, mask=None):
    """Per-step softmax of cost-to-go, normalized to [0, 1] over the (masked) samples."""
    if mask is None:
        mask = jnp.ones(S.shape[0], dtype=bool)
    S_min = jnp.min(jnp.where(mask[:, None], S, jnp.inf), axis=0, keepdims=True)
    S_max = jnp.max(jnp.where(mask[:, None], S, -jnp.inf), axis=0, keepdims=True)
    scaled = -(S - S_min) / (S_max - S_min + 1e-6) / cfg.LAMBDA
    return jax.nn.softmax(jnp.where(mask[:, None], scaled, -jnp.inf), axis=0)
DEPTH_TOLERANCE = 0.02  # [m] depths this close count as equal (the grid has 5 cm cells)


def plan_depth(U, x0, cfg, grid, steering_prefix=None, steering_bias=(0.0, 0.0)):
    """How deep the rollout of U goes into an inflated obstacle zone [m]; 0 if it stays clear."""
    nominal = simulate(x0, U, cfg, steering_prefix, steering_bias)
    clearance = grid.clearance(trajectory_to_grid_frame(nominal[1:], grid, cfg))
    return jnp.max(jnp.maximum(grid.spec.inflation_radius - clearance, 0.0))


def plan_collides(U, x0, cfg, grid, steering_prefix=None, steering_bias=(0.0, 0.0)):
    """Whether the rollout of U enters an inflated obstacle zone."""
    return plan_depth(U, x0, cfg, grid, steering_prefix, steering_bias) > 0


def brake_before_collision(U, x0, cfg, grid, steering_prefix=None, steering_bias=(0.0, 0.0)):
    """Limit the speed when the plan runs into an obstacle ahead.

    Contact means the plan's path comes closer than half the car width (0.16 m) to
    an obstacle; the inflated margin alone never limits. Steps already in contact
    at the start of the plan are skipped, so driving along a close wall keeps its
    speed. The limit is the speed that can still stop STOP_MARGIN before contact,
    after the distance driven while the command takes effect (the same delay as the
    steering). A plan that steers away from the obstacle is not limited.
    """
    nominal = simulate(x0, U, cfg, steering_prefix, steering_bias)
    local = trajectory_to_car_frame(nominal[1:], x0[0], x0[1], x0[2])
    grid_traj = trajectory_to_grid_frame(nominal[1:], grid, cfg)
    touching = grid.clearance(grid_traj) < 0.16
    ahead = touching & (jnp.cumsum(~touching) > 0)     # after the first step out of contact
    xy = jnp.concatenate((jnp.zeros((1, 2)), local[:, :2]), axis=0)
    path_dist = jnp.cumsum(jnp.linalg.norm(jnp.diff(xy, axis=0), axis=1))
    reaction = x0[3] * cfg.STEERING_DELAY_S
    room = jnp.maximum(path_dist[jnp.argmax(ahead)] - cfg.STOP_MARGIN - reaction, 0.0)
    speed_limit = jnp.sqrt(2.0 * -cfg.MIN_ACCEL * room)
    accel = jnp.clip((speed_limit - x0[3]) / cfg.DT, cfg.MIN_ACCEL, cfg.MAX_ACCEL)
    braked = U.at[:, 0].set(jnp.minimum(U[:, 0], accel))
    return jnp.where(jnp.any(ahead), braked, U)


def reference_side(X, ref):
    """+1 or -1: the side of the reference each rollout mostly runs on (left +)."""
    yaw = ref[None, 1:, 2]
    lateral = (-jnp.sin(yaw) * (X[:, 1:, 0] - ref[None, 1:, 0])
               + jnp.cos(yaw) * (X[:, 1:, 1] - ref[None, 1:, 1]))
    return jnp.sign(jnp.mean(lateral, axis=1))


def pass_on_one_side(U, weights, samples, X, S, costs, depths, ref, x0, cfg, grid,
                     steering_prefix=None, steering_bias=(0.0, 0.0)):
    """Keep the weighted mean unless it goes deeper into an obstacle zone than needed.

    depths[k] is how deep sample k goes into an inflated zone (0: it stays clear).
    With an obstacle on the route, passing left and passing right are equally good,
    so their weighted average drives straight into it. Then the samples that stay
    as clear as the best one are kept, the side of the cheapest of them is chosen,
    and that side is averaged (a single raw sample carries the sampling noise and
    made the steering dither). When the car is already inside a zone, every sample
    starts at that depth: the ones that do not go deeper remain, so the car backs
    out of the margin or stops, and never pushes on toward the obstacle.
    Returns (controls, weights, whether the side average replaced the mean).
    """
    least = depths <= jnp.min(depths) + DEPTH_TOLERANCE
    side = reference_side(X, ref)
    best = jnp.argmin(jnp.where(least, jnp.sum(costs, axis=1), jnp.inf))
    one_side = least & (side == side[best])
    side_weights = mppi_weights(S, cfg, one_side)
    side_mean = jnp.sum(side_weights[:, :, None] * samples, axis=0)
    side_depth = plan_depth(side_mean, x0, cfg, grid, steering_prefix, steering_bias)
    side_mean = jnp.where(side_depth > depths[best] + DEPTH_TOLERANCE, samples[best], side_mean)
    use_side = plan_depth(U, x0, cfg, grid, steering_prefix, steering_bias) > jnp.min(depths) + DEPTH_TOLERANCE
    outputs = (jnp.where(use_side, side_mean, U), jnp.where(use_side, side_weights, weights))
    return (*outputs, use_side)


def applied_acceleration(U, x0, cfg, steering_prefix=None, steering_bias=(0.0, 0.0)):
    """U with the accelerations the car will really apply along its rollout.

    step() cuts the acceleration off where the speed would leave [MIN_SPEED, MAX_SPEED].
    A plan stored as sampled drifts past that cut: while the car stands, every braking
    sample costs the same, so the mean wanders below zero and the samples around it,
    all braking, cannot start the car again (it stood for seconds after a brief stop).
    """
    speed = simulate(x0, U, cfg, steering_prefix, steering_bias)[:, 3]
    return U.at[:, 0].set(jnp.diff(speed) / cfg.DT)


class MPPIUpdate(NamedTuple):
    controls: jax.Array        # new plan U (H, NU)
    std: jax.Array             # new sampling std (H, NU)
    trajectories: jax.Array    # sampled rollouts (T, H+1, NX)
    weights: jax.Array         # (T, H)
    one_side: jax.Array        # True when pass_on_one_side replaced the weighted mean
    top_paths: TopPaths | None = None


def mppi_update(key, U, U_std, x0, ref, cfg, grid, *, steering_prefix=None,
                export_top_paths=False, route=None, steering_bias=(0.0, 0.0)):
    """Sample around U, roll out, weight by cost-to-go, average.

    The average is over the samples around the current plan only. If it runs into an
    obstacle, pass_on_one_side picks among all samples, the escape candidates included.
    """
    samples = sample_controls(key, U, U_std, cfg)
    X = rollout(x0, samples, cfg, steering_prefix, steering_bias)
    parts = jax.vmap(cost_components, in_axes=(0, 0, None, None, None, None))(
        X, samples, ref, cfg, grid, route)
    C = total_cost(parts)
    S = jnp.flip(jnp.cumsum(jnp.flip(C, axis=1), axis=1), axis=1)  # cost-to-go
    weights = mppi_weights(S, cfg, jnp.arange(cfg.T) >= explore_count(cfg))
    U_new = jnp.sum(weights[:, :, None] * samples, axis=0)
    U_new, weights, one_side = pass_on_one_side(
        U_new, weights, samples, X, S, C, jnp.max(parts['depth'], axis=1), ref, x0, cfg, grid,
        steering_prefix, steering_bias)
    U_new = brake_before_collision(U_new, x0, cfg, grid, steering_prefix, steering_bias)

    std = U_std
    if cfg.COV_UPDATE:
        # Weighted std of each input at each step, blended with the old one and floored.
        variance = jnp.sum(weights[:, :, None] * (samples - U_new) ** 2, axis=0)
        std = (1.0 - cfg.COV_ALPHA) * U_std + cfg.COV_ALPHA * jnp.sqrt(variance)
        std = jnp.clip(std, jnp.array(cfg.U_STD_MIN), jnp.array(cfg.U_STD))
    top = select_top_paths(X, C, parts) if export_top_paths else None
    U_new = applied_acceleration(U_new, x0, cfg, steering_prefix, steering_bias)
    return MPPIUpdate(U_new, std, X, weights, one_side, top)


# ---------------------------------------------------------------- control step

class ControllerState(NamedTuple):
    key: jax.Array
    U: jax.Array
    U_std: jax.Array


class ControlObservation(NamedTuple):
    x0: jax.Array
    ranges: jax.Array
    elapsed: jax.Array
    reset: jax.Array
    steering_prefix: jax.Array | None = None
    scan_pose: jax.Array | None = None  # pose the scan was taken at; default x0
    steering_bias: jax.Array | None = None  # dynamic (b0, ba); None means zero


class ControlResult(NamedTuple):
    state: ControllerState
    grid: og.OccupancyGrid
    action: jax.Array
    path_xy: jax.Array | None
    one_side: jax.Array
    top_paths: TopPaths | None = None
    reference: jax.Array | None = None


class Course(NamedTuple):
    waypoints: jax.Array  # (N, 4) [x, y, yaw, v]
    spline: QuinticSpline


def make_course(waypoints):
    """Host-side: pair the raw waypoints with their closed quintic spline."""
    waypoints = np.asarray(waypoints, dtype=np.float32)
    return Course(waypoints, fit_quintic_spline(waypoints))


def route_curvature(xy, span=0.4):
    """Curvature [1/m] at each point of a closed line (N, 2): the circle through the
    points span metres before and after, averaged over the same distance."""
    step = np.hypot(*(np.roll(xy, -1, 0) - xy).T)
    k = max(int(round(span / np.median(step))), 1)
    a, b, c = np.roll(xy, k, 0), xy, np.roll(xy, -k, 0)
    cross = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    sides = np.hypot(*(b - a).T) * np.hypot(*(c - b).T) * np.hypot(*(a - c).T)
    kappa = 2.0 * np.abs(cross) / np.maximum(sides, 1e-9)
    return np.convolve(np.r_[kappa[-k:], kappa, kappa[:k]], np.ones(2 * k + 1) / (2 * k + 1), 'valid')


def feasible_speeds(xy, speeds, cfg):
    """Host-side: the route speeds lowered to what the car can drive. At each point of
    the closed route xy (N, 2), no faster than `speeds` and

      - in a bend, no faster than GRIP_MARGIN of the grip allows (v^2 x curvature);
      - slow enough to brake for what follows with -MIN_ACCEL, starting STEERING_DELAY_S
        early (the car acts on a command that much late);
      - no faster than MAX_ACCEL reaches from the point before,

    the last two with what the tyres have left while turning. Every limit is a measured
    one that the controller already uses.

    Speeds above these are not driven anyway, and they mislead the controller: with
    waypoint speeds x 1.2 the target stayed at 4.8 m/s up to a bend the grip allows at
    3.5 m/s; the car entered at 5.0 m/s, could not turn, and ran 2.7 m wide into the
    wall (houston2, 2026-12-02). The 1.5 s horizon saw that bend 7.5 m ahead, and the
    braking needs 3.8 m: the look-ahead was not the limit, the target was. Braking
    points come from the whole route here, so they do not depend on the horizon either.
    """
    xy, speeds = np.asarray(xy, dtype=float), np.asarray(speeds, dtype=float)
    closing = len(xy) > 2 and np.allclose(xy[0], xy[-1])     # some files repeat the first point
    pts, v = (xy[:-1], speeds[:-1].copy()) if closing else (xy, speeds.copy())
    n = len(pts)
    step = np.maximum(np.hypot(*(np.roll(pts, -1, 0) - pts).T), 1e-6)    # point i -> i + 1
    a_lat = cfg.GRIP_MARGIN * cfg.MAX_LAT_ACCEL
    if np.isfinite(a_lat):
        # no bend counts as tighter than the car can steer at the grip-limit speed
        # (curvature x turning_length = tan(steering), with v^2 x curvature = a_lat)
        tightest = (np.tan(min(cfg.MAX_STEER, -cfg.MIN_STEER)) - cfg.UNDERSTEER * a_lat) / cfg.WB
        kappa = np.minimum(route_curvature(pts), tightest)
        v = np.minimum(v, np.sqrt(a_lat / np.maximum(kappa, 1e-6)))
        used = lambda i: min(v[i] ** 2 * kappa[i] / a_lat, 1.0)
    else:
        used = lambda i: 0.0
    left_over = lambda i, limit: limit * np.sqrt(1.0 - used(i) ** 2)
    for i in range(2 * n - 1, -1, -1):                 # backward: brake in time for what follows
        j, nxt = i % n, (i + 1) % n
        v[j] = min(v[j], np.sqrt(v[nxt] ** 2 + 2.0 * left_over(nxt, -cfg.MIN_ACCEL) * step[j]))
    for i in range(2 * n):                             # forward: no faster than it can accelerate
        j, nxt = i % n, (i + 1) % n
        v[nxt] = min(v[nxt], np.sqrt(v[j] ** 2 + 2.0 * left_over(j, cfg.MAX_ACCEL) * step[j]))
    if cfg.STEERING_DELAY_S > 0.0:                     # brake early: the lowest speed within v x delay ahead
        ahead = np.cumsum(np.r_[0.0, np.r_[step, step][:-1]])
        doubled = np.r_[v, v]
        v = np.array([doubled[i:i + n][ahead[i:i + n] - ahead[i] <= doubled[i] * cfg.STEERING_DELAY_S].min()
                      for i in range(n)])
    return np.append(v, v[0]) if closing else v


def prepare_warm_start(state, observation, cfg):
    """Reset after a pose jump, then advance the previous plan by the elapsed time."""
    initial_std = jnp.broadcast_to(jnp.array(cfg.U_STD, dtype=state.U_std.dtype), state.U_std.shape)
    U = jnp.where(observation.reset, jnp.zeros_like(state.U), state.U)
    U = shift_sequence(U, observation.elapsed, U[-1], cfg.DT)
    U_std = jnp.where(observation.reset, initial_std, state.U_std)
    U_std = shift_sequence(U_std, observation.elapsed, initial_std[0], cfg.DT)
    return ControllerState(state.key, U, U_std)


ROUTE_POINTS = 128   # race mode: route points the rollouts are measured against


def route_ahead(x0, course, cfg):
    """Race mode: [x, y, yaw, corner speed] of ROUTE_POINTS route points from just behind
    the car to as far as MAX_SPEED reaches in the horizon (5-6 cm apart at 4 m/s).

    Corner speed: the speed at which the route's own curvature uses GRIP_MARGIN of the
    grip (curvature over +-0.25 m). Rollouts are asked to be no faster there, so they
    brake before a corner instead of in it.
    """
    s0 = project_onto_spline(course.spline, x0[:2])
    reach = cfg.MAX_SPEED * cfg.H * cfg.DT + 1.0
    s = s0 - 0.3 + jnp.linspace(0.0, reach + 0.3, ROUTE_POINTS)
    position, yaw = evaluate_pose(course.spline, s)
    spacing = (reach + 0.3) / (ROUTE_POINTS - 1)
    turn = jnp.diff(yaw)
    turn = jnp.arctan2(jnp.sin(turn), jnp.cos(turn))
    span = max(int(round(0.25 / spacing)), 1)
    kernel = jnp.ones(2 * span + 1) / (2 * span + 1)
    curvature = jnp.abs(jnp.concatenate((turn, turn[-1:]))) / spacing
    curvature = jnp.convolve(jnp.pad(curvature, span, mode='edge'), kernel, mode='valid')
    corner_speed = jnp.sqrt(cfg.GRIP_MARGIN * cfg.MAX_LAT_ACCEL / jnp.maximum(curvature, 1e-3))
    return jnp.column_stack((position, yaw, corner_speed))


def build_reference(x0, course, cfg):
    """Reference states along the spline from the nearest point, speed ramped from v0."""
    return sample_quintic_reference(
        x0[0], x0[1], course.spline, cfg.DT, cfg.H, v0=x0[3], max_accel=cfg.MAX_ACCEL)


@partial(jax.jit, static_argnames=("cfg", "export_path", "export_top_paths"))
def control_step(state, observation, course, grid, cfg, *, export_path=False,
                 export_top_paths=False):
    """One control tick: update the grid, build the reference, run MPPI.

    observation.x0 is the measured state, its position at the pose point. Planning
    and the route error use the rear axle, which is the point the bicycle model moves.
    """
    state = prepare_warm_start(state, observation, cfg)
    measured = jnp.asarray(observation.x0)
    scan_pose = measured[:3] if observation.scan_pose is None else observation.scan_pose
    grid = grid.from_scan(observation.ranges, scan_pose)
    x0 = pose_ahead(measured, -cfg.REAR_AXLE_TO_POSE)
    reference = build_reference(x0, course, cfg)
    key, sample_key = jax.random.split(state.key)
    route = route_ahead(x0, course, cfg) if cfg.RACE_MODE else None
    steering_bias = (jnp.zeros(2, dtype=x0.dtype) if observation.steering_bias is None
                     else observation.steering_bias)
    update = mppi_update(sample_key, state.U, state.U_std, x0, reference, cfg, grid,
                         steering_prefix=observation.steering_prefix,
                         export_top_paths=export_top_paths, route=route,
                         steering_bias=steering_bias)
    path_xy = None
    if export_path:
        path_xy = simulate(x0, update.controls, cfg, observation.steering_prefix,
                           steering_bias)[:, :2]
    return ControlResult(ControllerState(key, update.controls, update.std), grid,
                         update.controls[0], path_xy, update.one_side, update.top_paths, reference)


# ---------------------------------------------------------------- one transfer in, one out

def pack_observation(observation):
    """Host side: the observation as one float32 vector (see packed_control_step)."""
    scan_pose = observation.x0[:3] if observation.scan_pose is None else observation.scan_pose
    prefix = () if observation.steering_prefix is None else observation.steering_prefix
    bias = (0.0, 0.0) if observation.steering_bias is None else observation.steering_bias
    return np.concatenate((observation.x0, (observation.elapsed, observation.reset), prefix,
                           scan_pose, bias, observation.ranges)).astype(np.float32)


def unpack_observation(packed, cfg):
    """Device side: the ControlObservation of a packed vector."""
    flags, prefix = cfg.NX, cfg.NX + 2
    scan_pose = prefix + cfg.steering_delay_steps
    return ControlObservation(
        packed[:cfg.NX], packed[scan_pose + 5:], packed[flags], packed[flags + 1] > 0.5,
        packed[prefix:scan_pose] if cfg.steering_delay_steps else None,
        packed[scan_pose:scan_pose + 3], packed[scan_pose + 3:scan_pose + 5])


@partial(jax.jit, static_argnames=("cfg", "export_path", "export_top_paths"))
def packed_control_step(state, packed, course, grid, cfg, *, export_path=False,
                        export_top_paths=False):
    """control_step with one array in and one array to read back.

    On the car's GPU every host <-> device transfer takes about 2 ms, whatever its size
    (Jetson Orin Nano, 2026-11-30): six observation arrays in and action, flag and path
    out made a step 19 ms; packed it is 9 ms, of which the computation is about 5.
    Returns (result, [accel, steer, one_side, path x0, y0, x1, y1, ...]).
    """
    result = control_step(state, unpack_observation(packed, cfg), course, grid, cfg,
                          export_path=export_path, export_top_paths=export_top_paths)
    dtype = result.action.dtype
    path = result.path_xy.ravel() if export_path else jnp.zeros(0, dtype)
    return result, jnp.concatenate((result.action, result.one_side[None].astype(dtype), path))


def unpack_readback(readback):
    """Host side: (action [accel, steer], one_side, path_xy or None)."""
    readback = np.asarray(readback)
    path = readback[3:].reshape(-1, 2)
    return readback[:2], bool(readback[2] > 0.5), path if len(path) else None


# ---------------------------------------------------------------- host helpers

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


def decode_raceline_request(data, rows, cols, fmt=''):
    """Validate and reshape a row-major UpdateRaceline payload into (N, 3|4) waypoints."""
    fmt = str(fmt or '').strip().lower()
    if fmt not in ('', 'mppi'):
        raise ValueError(f"Unsupported raceline format {fmt!r}; expected 'mppi'")
    rows = int(rows)
    cols = int(cols)
    if rows < 2:
        raise ValueError(f'Raceline update requires at least 2 waypoints, got {rows}')
    if cols not in (3, 4):
        raise ValueError(f'Raceline update requires 3 or 4 columns, got {cols}')
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 1 or arr.size != rows * cols:
        raise ValueError(f'Expected {rows * cols} values for {rows}x{cols} raceline, got {arr.size}')
    return arr.reshape((rows, cols))


def load_raceline_csv(waypoint_path):
    """Load and validate an x,y,yaw,speed_ratio CSV file."""
    with open(waypoint_path, encoding='utf-8') as waypoint_file:
        header = waypoint_file.readline().strip().replace(' ', '').lower()
    if header != 'x,y,yaw,speed_ratio':
        raise ValueError(
            'Waypoint CSV header must be x,y,yaw,speed_ratio; convert legacy m/s CSVs first')
    raw_waypoints = np.loadtxt(waypoint_path, delimiter=',', skiprows=1, ndmin=2)
    if raw_waypoints.shape[1] != 4 or len(raw_waypoints) < 2:
        raise ValueError('Waypoint CSV must contain at least two x,y,yaw,speed_ratio rows')
    return raw_waypoints


def raceline_speeds(xy, ratios, cfg, speed_scale, v_min, v_max):
    """Map [0, 1] speed_ratio values through [v_min, v_max], scale/cap, and lower to feasible speeds."""
    if not np.isfinite(speed_scale) or not 0.0 < speed_scale <= 2.0:
        raise ValueError(f'speed_scale must lie in (0, 2], got {speed_scale}')
    if not np.isfinite(v_min) or not np.isfinite(v_max) or not 0.0 <= v_min < v_max:
        raise ValueError('raceline_v_min and raceline_v_max must be finite, with 0 <= min < max')
    if np.any((ratios < 0.0) | (ratios > 1.0)):
        raise ValueError(
            'Waypoint speed_ratio values must lie in [0, 1]; convert legacy m/s waypoints first')
    base_speeds = v_min + ratios * (v_max - v_min)
    wanted = np.minimum(base_speeds * speed_scale, cfg.MAX_SPEED)
    return feasible_speeds(xy, wanted, cfg)


def build_course_from_waypoints(raw_waypoints, cfg, speed_scale, v_min, v_max, device=None):
    """Validate speed-ratio waypoints, lower speeds to feasible limits, and build the Course."""
    arr = np.asarray(raw_waypoints, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] not in (3, 4):
        raise ValueError('Waypoint array must contain x,y,speed_ratio or x,y,yaw,speed_ratio')
    if len(arr) < 2 or not np.isfinite(arr).all():
        raise ValueError('Waypoints must contain at least 2 finite rows')
    speeds = raceline_speeds(arr[:, :2], arr[:, -1], cfg, speed_scale, v_min, v_max)
    yaw = calc_waypoint_yaw(arr[:, 0], arr[:, 1])
    waypoints = np.column_stack((arr[:, :2], yaw, speeds))
    course = make_course(waypoints)
    if device is not None:
        course = jax.device_put(course, device)
    return waypoints, course

def tunable_config_fields():
    """MPPIConfig fields settable from ROS; NX and NU are fixed."""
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


def kinematic_speed_setpoint(previous_setpoint, measured_speed, accel, cfg):
    """Next speed setpoint: the planned acceleration integrated on the last setpoint.

    Integrating on the measured speed stalls at rest: accel * DT (at most 0.15 m/s) is
    too little for the motor to start the car, so the measured speed never rises. The
    lead limit keeps the setpoint near the real speed when the car is blocked or slips.
    """
    setpoint = min(previous_setpoint + accel * cfg.control_period, measured_speed + cfg.MAX_SPEED_LEAD)
    return float(np.clip(setpoint, cfg.MIN_SPEED, cfg.MAX_SPEED))


def speed_command(previous_setpoint, measured_speed, accel, cfg):
    """(setpoint to remember, speed to publish) for the planned acceleration.

    Full braking publishes zero: the motor then brakes at about 3.3 m/s^2, harder
    than a setpoint ramped down at MIN_ACCEL. The remembered setpoint follows the
    measured speed meanwhile, so the next normal command continues from there.
    """
    setpoint = kinematic_speed_setpoint(previous_setpoint, measured_speed, accel, cfg)
    if accel <= cfg.MIN_ACCEL + 1e-3:
        return min(setpoint, float(measured_speed)), 0.0
    return setpoint, setpoint


def route_speed_at(waypoints, x, y):
    """Target speed of the waypoint nearest to (x, y); waypoints are [x, y, yaw, v]."""
    nearest = np.argmin((waypoints[:, 0] - x) ** 2 + (waypoints[:, 1] - y) ** 2)
    return float(waypoints[nearest, 3])


def stamp_age_ms(now_ns, stamp):
    """Milliseconds from a message header stamp to now (same system clock)."""
    if stamp is None:
        return float('nan')
    return (now_ns - (stamp.sec * 1_000_000_000 + stamp.nanosec)) * 1e-6


def check_stationary(odom, odom_stamp, now_ns, commanded_speed, speed_setpoint,
                     max_speed_tol, max_odom_age_ms):
    """Return (True, '') when odometry is fresh and the car is stationary."""
    if odom is None or not np.isfinite(odom).all():
        return False, 'Odometry unavailable or non-finite; cannot verify car is stationary'
    age_ms = stamp_age_ms(now_ns, odom_stamp)
    if not np.isfinite(age_ms) or age_ms > max_odom_age_ms or age_ms < -max_odom_age_ms:
        return False, f'Odometry is stale ({age_ms:.0f} ms; max {max_odom_age_ms:.0f} ms)'
    if abs(float(odom[3])) > max_speed_tol:
        return False, f'Car is moving (measured speed {odom[3]:.2f} > {max_speed_tol:.2f} m/s)'
    if abs(float(commanded_speed)) > max_speed_tol or abs(float(speed_setpoint)) > max_speed_tol:
        return False, (f'Controller is commanding motion (drive {commanded_speed:.2f}, '
                       f'setpoint {speed_setpoint:.2f} m/s)')
    return True, ''


class ControlMetricsPublisher:
    """Publish /mppi/metrics; mode/fallback counters accumulate once per control tick."""

    COUNTERS = ('one_side',)
    NAMES = ('route_speed', 'commanded_speed', 'measured_speed',
             'compute_ms', 'period_ms', 'odom_age_ms', 'scan_age_ms') + COUNTERS

    def __init__(self, node):
        self._publishers = {
            name: node.create_publisher(Float32, f'/mppi/metrics/{name}', 10)
            for name in self.NAMES}
        self._counts = dict.fromkeys(self.COUNTERS, 0)

    def publish(self, values, one_side):
        increments = (bool(jax.device_get(one_side)),)
        for name, increment in zip(self.COUNTERS, increments):
            self._counts[name] += int(increment)
        for name, value in {**values, **self._counts}.items():
            self._publishers[name].publish(Float32(data=float(value)))


class SentSteeringHistory:
    """Retain the delay window and the command already active at its start."""

    def __init__(self, steps, dt, retention_s=0.0):
        self._retention_ns = max(round(retention_s * 1e9), round(steps * dt * 1e9))
        self._steps = steps
        self._step_ns = round(dt * 1e9)
        self._commands = []

    def record(self, stamp_ns, steering):
        commands = self._commands
        if commands and stamp_ns < commands[-1][0]:
            commands.clear()
        if commands and stamp_ns == commands[-1][0]:
            commands[-1] = (stamp_ns, steering)
        else:
            commands.append((stamp_ns, steering))
        cutoff = stamp_ns - self._retention_ns
        while len(commands) > 1 and commands[1][0] <= cutoff:
            commands.pop(0)

    def command_at(self, stamp_ns):
        """Zero-order hold at measurement time; None when history cannot cover it."""
        for stamp, angle in reversed(self._commands):
            if stamp <= stamp_ns:
                return angle
        return None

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


class SteeringBiasObserver:
    """Host-only two-state KF for effective steering minus sent steering."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.clear()

    def clear(self):
        self.theta = np.zeros(2)
        self.P = np.diag([self.cfg.STEERING_BIAS_LIMIT ** 2,
                          self.cfg.STEERING_ACCEL_BIAS_LIMIT ** 2])
        self._speeds = []
        self._last_stamp = None
        self.reason = Reason.RESET
        self._measurement = (float('nan'),) * 6
        self._clamped = (False, False)

    def observe(self, stamp_ns, speed, yaw_rate, age_ms, reset, history):
        """Accept each odometry stamp once; invalid samples never diffuse covariance."""
        self._measurement = (float('nan'),) * 6
        self._clamped = (False, False)
        if reset or (self._last_stamp is not None and stamp_ns < self._last_stamp):
            self.clear()
            return self.theta.copy()
        if not self.cfg.STEERING_OBSERVER_ENABLED:
            self.reason = Reason.DISABLED
            return np.zeros(2)
        if stamp_ns == self._last_stamp:
            self.reason = Reason.DUPLICATE
            return self.theta.copy()
        self._last_stamp = stamp_ns
        if not np.isfinite((speed, yaw_rate, age_ms)).all() or not 0 <= age_ms < 150:
            self._speeds.clear()
            self.reason = (Reason.NONFINITE if not np.isfinite((speed, yaw_rate, age_ms)).all()
                           else Reason.STALE)
            return self.theta.copy()
        self.reason = self._assimilate_measurement(stamp_ns, speed, yaw_rate, history)
        return self.theta.copy()

    def _assimilate_measurement(self, stamp_ns, speed, yaw_rate, history):
        """Align measurements, gate the bicycle regime, and assimilate valid residuals."""
        acceleration = self._observe_acceleration(stamp_ns, speed)
        applied = history.command_at(stamp_ns - round(self.cfg.STEERING_ACTUATOR_DELAY_S * 1e9))
        self._measurement = (acceleration if acceleration is not None else float('nan'),
                             applied if applied is not None else float('nan'),
                             float('nan'), float('nan'), float('nan'), float('nan'))
        if acceleration is None:
            return Reason.ACCEL_WINDOW
        if not np.isfinite(acceleration):
            return Reason.NONFINITE
        if applied is None:
            return Reason.NO_STEERING_HISTORY
        if not np.isfinite(applied):
            return Reason.NONFINITE
        if speed <= 1.5:
            return Reason.LOW_SPEED
        if abs(speed * yaw_rate) >= 0.75 * self.cfg.MAX_LAT_ACCEL:
            return Reason.GRIP
        residual = np.arctan(yaw_rate * turning_length(speed, self.cfg) / speed) - applied
        if not np.isfinite(residual):
            return Reason.NONFINITE
        positive_acceleration = max(acceleration, 0.0)
        prediction = self.theta[0] + self.theta[1] * positive_acceleration
        innovation_variance = self._update(residual, positive_acceleration)
        self._measurement = (acceleration, applied, residual, prediction,
                             residual - prediction, innovation_variance)
        return Reason.ACCEPTED

    def diagnostic_data(self, tick_ns, stamp_ns, speed, yaw_rate, age_ms, reset):
        """Fixed versioned Float64MultiArray payload; no formatting or JAX transfers."""
        tick_sec, tick_nsec = divmod(int(tick_ns), 1_000_000_000)
        odom_sec, odom_nsec = divmod(int(stamp_ns), 1_000_000_000)
        return [float(value) for value in (
            VERSION, tick_sec, tick_nsec, odom_sec, odom_nsec,
            self.cfg.STEERING_OBSERVER_ENABLED, reset, self.reason, speed, yaw_rate, age_ms,
            *self._measurement, *self.theta, self.P[0, 0], self.P[0, 1], self.P[1, 1],
            *self._clamped)]

    def _observe_acceleration(self, stamp_ns, speed):
        """Least-squares speed slope over recent odometry (~0.12 s)."""
        self._speeds.append((stamp_ns, speed))
        cutoff = stamp_ns - round(self.cfg.STEERING_OBSERVER_WINDOW_S * 1e9)
        while len(self._speeds) > 1 and self._speeds[0][0] < cutoff:
            self._speeds.pop(0)
        if len(self._speeds) < 2:
            return None
        span = (stamp_ns - self._speeds[0][0]) * 1e-9
        if span < 0.5 * self.cfg.STEERING_OBSERVER_WINDOW_S:
            return None
        # Tiny windows: scalar sums avoid NumPy allocation/reduction overhead.
        count = len(self._speeds)
        mean_time = sum((stamp - stamp_ns) * 1e-9 for stamp, _ in self._speeds) / count
        mean_speed = sum(value for _, value in self._speeds) / count
        covariance = variance = 0.0
        for stamp, value in self._speeds:
            centered_time = (stamp - stamp_ns) * 1e-9 - mean_time
            covariance += centered_time * (value - mean_speed)
            variance += centered_time ** 2
        return covariance / variance

    def _update(self, residual, positive_acceleration):
        """Provided KF equations, Joseph covariance, then physical safety clamps."""
        phi = np.array([1.0, positive_acceleration])
        self.P += np.diag([self.cfg.STEERING_OBSERVER_Q0,
                           self.cfg.STEERING_OBSERVER_QA if positive_acceleration > 0.5 else 0.0])
        projected = self.P @ phi
        innovation_variance = phi @ projected + self.cfg.STEERING_OBSERVER_R
        gain = projected / innovation_variance
        self.theta += gain * (residual - phi @ self.theta)
        correction = np.eye(2) - np.outer(gain, phi)
        self.P = (correction @ self.P @ correction.T
                  + self.cfg.STEERING_OBSERVER_R * np.outer(gain, gain))
        limits = np.array([self.cfg.STEERING_BIAS_LIMIT, self.cfg.STEERING_ACCEL_BIAS_LIMIT])
        self._clamped = tuple(np.abs(self.theta) > limits)
        np.clip(self.theta, -limits, limits, out=self.theta)
        return float(innovation_variance)


class MPPI(Node):
    """Kinematic MPPI on the car: /fusion odometry + /scan in, /drive out."""

    def __init__(self):
        super().__init__('mppi_node')
        self._configure_device()
        # launch/levine_launch.py sets track:=levine, launch/spielberg_launch.py track:=spielberg
        self.declare_parameter('track', 'levine')
        self.declare_parameter('odom_topic', '')
        self.declare_parameter('speed_scale', 1.0)
        self.declare_parameter('raceline_v_min', 1.5)
        self.declare_parameter('raceline_v_max', 7.6)
        track = self.get_parameter('track').value
        self.config = self._declare_controller_config()
        delay_steps = self.config.steering_delay_steps
        self._steering_history = SentSteeringHistory(
            delay_steps, self.config.DT, self.config.STEERING_ACTUATOR_DELAY_S + 0.3)
        self._steering_observer = SteeringBiasObserver(self.config)
        self._steering_observer_publisher = (
            self.create_publisher(Float64MultiArray, STEERING_OBSERVER_TOPIC, 10)
            if self.config.STEERING_OBSERVER_LOGGING else None)
        self._latest_yaw_rate = float('nan')
        self.get_logger().info(
            f'Steering delay: {delay_steps * self.config.DT:.3f} s ({delay_steps} rollout steps)')

        self._last_drive_command = np.zeros(2)  # [steering, speed] as published
        self._speed_setpoint = 0.0

        self.control_state = self._initial_control_state()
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
            self.config.control_period, self.control_callback,
        )
        self._last_control_time = None
        self._latest_odom = None
        self._latest_odom_stamp = None
        self.metrics = ControlMetricsPublisher(self)
        self._odom_child_frame = ''
        self._latest_scan = None
        self._latest_scan_pose = None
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
        inflation = float(self.get_parameter('obstacle_inflation').value)
        self._grid_settings = dict(
            width=3.0,
            height=float(self.get_parameter('grid_forward').value) + 1.0,
            middle=(1.5, 1.0),
            resolution=0.05,
            inflation_radius=inflation,
            distance_cap=inflation + float(self.get_parameter('clearance_range').value),
        )
        self.grid = None
        self._grid_frames = None

        # TODO: load the waypoints of `track` from the package's installed waypoints/ folder:
        #       os.path.join(get_package_share_directory('hybrid_mppi'), 'waypoints', <your csv>)
        #       (ament_index_python.packages). A path like /home/you/... only exists on your laptop.
        self._load_initial_course(track)

        self.declare_parameter('publish_top_paths', False)
        self.publish_top_paths_enabled = self.get_parameter('publish_top_paths').value
        self.last_debug_export = None
        self.declare_parameter('publish_occupancy_grid', False)
        self.publish_occupancy_grid_enabled = self.get_parameter('publish_occupancy_grid').value
        self.last_grid_export = None
        self.declare_parameter('publish_selected_paths', False)
        self.publish_selected_paths_enabled = self.get_parameter('publish_selected_paths').value
        self.declare_parameter('path_frame', 'map')
        self._publish_waypoints()
        self._declare_live_raceline_service()
        self.path_publisher = (
            PathPublisherProcess(
                self.config.H + 1, self.get_parameter('path_frame').value,
                publish_history=self.publish_selected_paths_enabled,
                publish_top_paths=self.publish_top_paths_enabled,
                grid_settings=self._grid_settings if self.publish_occupancy_grid_enabled else None)
            if (self.publish_selected_paths_enabled or self.publish_top_paths_enabled
                or self.publish_occupancy_grid_enabled) else None)

        self._sensor_wait_started_at = time.perf_counter()
        self.get_logger().info(f'MPPI initialized on {track}; waiting for odometry and LiDAR scan')

    def _initial_control_state(self, key=None):
        """Return a zeroed plan with configured sampling standard deviation."""
        return ControllerState(
            jax.random.PRNGKey(0) if key is None else key,
            jnp.zeros((self.config.H, self.config.NU)),
            jnp.broadcast_to(
                jnp.array(self.config.U_STD), (self.config.H, self.config.NU)),
        )

    def _clear_control_stats(self):
        """Reset steady-state latency and period accumulators after compilation."""
        self._control_latencies.clear()
        self._control_periods.clear()
        self._last_control_start = None
        self._stats_window_start = None

    def _raceline_speed_bounds(self):
        """Return configured (v_min, v_max) speed bounds for speed_ratio mapping."""
        return (
            float(self.get_parameter('raceline_v_min').value),
            float(self.get_parameter('raceline_v_max').value),
        )

    def _load_initial_course(self, track):
        """Load the configured track CSV and upload its spline to the device."""
        waypoint_path = os.path.join(
            get_package_share_directory('hybrid_mppi'),
            'waypoints',
            track if track.endswith('.csv') else track + '.csv',
        )
        raw_waypoints = load_raceline_csv(waypoint_path)
        speed_scale = float(self.get_parameter('speed_scale').value)
        v_min, v_max = self._raceline_speed_bounds()
        # speed_scale multiplies the waypoint speeds, max_speed caps them, and feasible_speeds
        # lowers them to what the grip, the brakes and the motor allow. (The reference must not
        # outrun the car, or the x/y targets run ahead and cut corners.)
        self.waypoints, self.course = build_course_from_waypoints(
            raw_waypoints, self.config, speed_scale, v_min, v_max, self.device)
        self.get_logger().info(
            f'Waypoint speeds [{v_min:g}..{v_max:g}] x {speed_scale:g}, capped at '
            f'{self.config.MAX_SPEED:g}, drivable: '
            f'{self.waypoints[:, 3].min():.2f} .. {self.waypoints[:, 3].max():.2f} m/s')

    def _declare_live_raceline_service(self):
        """Declare live-update parameters and register the raceline service if enabled."""
        self.declare_parameter('update_raceline_service', '/mppi/update_raceline')
        self.declare_parameter('stationary_speed_threshold', 0.05)
        self.declare_parameter('stationary_odom_max_age_ms', 500.0)
        self.declare_parameter('live_waypoints_apply_speed_scale', True)
        service_name = str(self.get_parameter('update_raceline_service').value)
        self._stationary_speed_threshold = float(
            self.get_parameter('stationary_speed_threshold').value)
        self._stationary_odom_max_age_ms = float(
            self.get_parameter('stationary_odom_max_age_ms').value)
        self._live_apply_speed_scale = bool(
            self.get_parameter('live_waypoints_apply_speed_scale').value)
        if self._stationary_speed_threshold < 0.0:
            raise ValueError('stationary_speed_threshold must be non-negative')
        if self._stationary_odom_max_age_ms <= 0.0:
            raise ValueError('stationary_odom_max_age_ms must be positive')
        self.update_raceline_service = None
        if not service_name:
            return
        if UpdateRaceline is None:
            self.get_logger().warning(
                f'raceline_msgs not available; skipping {service_name} service')
            return
        self.update_raceline_service = self.create_service(
            UpdateRaceline, service_name, self.update_raceline_callback)
        self.get_logger().info(f'Live raceline update service ready at {service_name}')

    def _apply_course_update(self, new_waypoints, new_course, now):
        """Swap course while stopped, re-warming JAX if spline segment count changed."""
        self._publish_stop(now)
        rejit_needed = (new_course.spline.coeffs.shape[0]
                        != self.course.spline.coeffs.shape[0])
        self.waypoints = new_waypoints
        self.course = new_course
        self.control_state = self._initial_control_state(key=self.control_state.key)
        self.last_x0 = None
        recompiled = rejit_needed and self.grid is not None
        if recompiled:
            self._warm_up()
            self._clear_control_stats()
        self._refresh_waypoints_marker()
        return recompiled

    def update_raceline_callback(self, request, response):
        """Replace the active course when the car is stationary and waypoints validate."""
        now = self.get_clock().now()
        ok, reason = check_stationary(
            self._latest_odom, self._latest_odom_stamp, now.nanoseconds,
            self._last_drive_command[1], self._speed_setpoint,
            self._stationary_speed_threshold, self._stationary_odom_max_age_ms)
        if not ok:
            self.get_logger().warning(f'Rejected live raceline update: {reason}')
            response.success = False
            response.message = reason
            return response
        try:
            raw = decode_raceline_request(
                request.data, request.rows, request.cols, request.format)
            speed_scale = (float(self.get_parameter('speed_scale').value)
                           if self._live_apply_speed_scale else 1.0)
            v_min, v_max = self._raceline_speed_bounds()
            new_waypoints, new_course = build_course_from_waypoints(
                raw, self.config, speed_scale, v_min, v_max, self.device)
        except ValueError as exc:
            self.get_logger().warning(f'Invalid live raceline update: {exc}')
            response.success = False
            response.message = str(exc)
            return response

        recompiled = self._apply_course_update(new_waypoints, new_course, now)
        msg = (f'Updated {len(new_waypoints)} waypoints '
               f'({new_waypoints[:, 3].min():.2f}..{new_waypoints[:, 3].max():.2f} m/s'
               f'{", recompiled" if recompiled else ""})')
        self.get_logger().info(msg)
        response.success = True
        response.message = msg
        return response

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

    def _refresh_waypoints_marker(self):
        self.waypoints_marker = self._waypoints_marker()
        self._republish_waypoints()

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
        observation = ControlObservation(
            np.zeros(self.config.NX, dtype=np.float32),
            np.zeros(self.grid.spec.num_beams, dtype=np.float32),
            np.float32(self.config.DT), np.bool_(False),
            steering_prefix=(np.zeros(self.config.steering_delay_steps, dtype=np.float32)
                             if self.config.steering_delay_steps else None),
            scan_pose=np.zeros(3, dtype=np.float32),
        )
        result = packed_control_step(
            self.control_state, pack_observation(observation), self.course, self.grid,
            self.config, export_path=self.publish_selected_paths_enabled,
            export_top_paths=self.publish_top_paths_enabled)
        jax.block_until_ready(result)
        self.get_logger().info(
            f'MPPI ready: JAX warmup took {time.perf_counter() - start:.3f} s; {self.config}')

    def odom_callback(self, msg):
        """Cache measured motion; actuator command state is attached at each tick."""
        try:
            self._latest_odom = measured_state(msg, self.config)
        except ValueError as exc:
            self._latest_odom = None
            self.get_logger().error(str(exc), throttle_duration_sec=1.0)
            self._publish_stop(self.get_clock().now())
            return
        self._latest_yaw_rate = float(msg.twist.twist.angular.z)
        self._latest_odom_stamp = msg.header.stamp
        self._odom_child_frame = msg.child_frame_id if msg.child_frame_id else 'odom'

    def scan_callback(self, msg):
        if self._latest_odom is None:
            return
        # The grid is built at the pose the scan arrived at, not at the later control tick.
        self._latest_scan_pose = self._latest_odom[:3].astype(np.float32)
        ranges = np.asarray(msg.ranges, dtype=np.float32).copy()
        self._latest_scan = (
            ranges,
            float(msg.angle_min),
            float(msg.angle_increment),
            float(msg.range_min),
            float(msg.range_max),
            msg.header.frame_id,
            msg.header.stamp,
        )

    def _lookup_lidar_pose(self, scan_frame, scan_stamp):
        """Return the LiDAR pose relative to the odometry pose [forward m, left m, yaw].

        The particle filter estimates the pose of the laser frame itself, so the
        default offset is 0. Set lidar_forward_offset for a pose source at another
        point (e.g. 0.2667 for a rear-axle pose: the LiDAR is 10.5 in ahead of it).
        """
        return (float(self.get_parameter('lidar_forward_offset').value), 0.0, 0.0)

    @staticmethod
    def _scan_geometry(scan):
        """Beam count and angular span of a cached scan."""
        ranges, angle_min, angle_increment = scan[:3]
        return dict(num_beams=len(ranges), angle_min=angle_min,
                    angle_max=angle_min + angle_increment * (len(ranges) - 1))

    def _ensure_grid(self, scan):
        """Cache rigid sensor geometry; rebuild if a frame or the beam layout changes."""
        scan_frame, scan_stamp = scan[5], scan[6]
        geometry = self._scan_geometry(scan)
        frames = (self._odom_child_frame, scan_frame, tuple(geometry.values()))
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
        self.grid = og.OccupancyGrid.create(
            lidar_pose=lidar_pose, **self._grid_settings, **geometry)
        jax.block_until_ready(self.grid)
        self.get_logger().info(
            f'Occupancy grid ready in {time.perf_counter() - grid_start:.3f} s; starting JAX warmup')
        self._warm_up()
        # Compilation pauses are not steady-state control-loop measurements.
        self._clear_control_stats()
        self._grid_frames = frames
        return True

    def control_callback(self):
        now = self.get_clock().now()
        observation = self._prepare_control_observation(now)
        if observation is None:
            return
        control_start = time.perf_counter()
        result, readback = packed_control_step(
            self.control_state, pack_observation(observation), self.course, self.grid,
            self.config, export_path=self.publish_selected_paths_enabled,
            export_top_paths=self.publish_top_paths_enabled)
        action, one_side, path_xy = unpack_readback(readback)   # the one readback of the tick
        self._publish_control_result(result, action, path_xy, observation, now)
        self._publish_metrics(observation, control_start, now, one_side)
        self._log_control_stats(control_start)

    def _publish_metrics(self, observation, control_start, now, one_side):
        """Speed tracking and latency of this tick; runs before stats advance the period."""
        x0 = observation.x0
        last_start = self._last_control_start
        self.metrics.publish({
            'route_speed': route_speed_at(self.waypoints, x0[0], x0[1]),
            'commanded_speed': self._last_drive_command[1],
            'measured_speed': x0[3],
            'compute_ms': (time.perf_counter() - control_start) * 1e3,
            'period_ms': (control_start - last_start) * 1e3 if last_start is not None else float('nan'),
            'odom_age_ms': stamp_age_ms(now.nanoseconds, self._latest_odom_stamp),
            'scan_age_ms': stamp_age_ms(now.nanoseconds, self._latest_scan[6]),
        }, one_side=one_side)

    def _prepare_control_observation(self, now):
        """Validate sensors and compute host-side timing/reset policy."""
        odom = self._latest_odom
        scan = self._latest_scan

        if odom is None:
            return

        now_sec = now.nanoseconds * 1e-9
        x0 = odom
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

        ranges = scan[0]
        if not self._ensure_grid(scan):
            self._publish_stop(now)
            return

        elapsed = (
            self.config.DT
            if self._last_control_time is None
            else now_sec - self._last_control_time
        )
        self._last_control_time = now_sec
        elapsed = float(np.clip(elapsed, 0.0, self.config.DT))

        reset = (
            self.last_x0 is not None
            and np.hypot(*(x0[:2] - self.last_x0[:2])) > 1.0
        )
        self.last_x0 = x0.copy()
        steering_prefix = (self._steering_history.prefix_at(now.nanoseconds)
                           if self.config.steering_delay_steps else None)
        return ControlObservation(
            x0.astype(np.float32), ranges, np.float32(elapsed), np.bool_(reset),
            steering_prefix, self._latest_scan_pose,
            self._observe_steering_bias(now, reset))

    def _observe_steering_bias(self, now, reset):
        """Advance host observer using odometry time, not control publication time."""
        stamp = self._latest_odom_stamp
        stamp_ns = stamp.sec * 1_000_000_000 + stamp.nanosec
        age_ms = stamp_age_ms(now.nanoseconds, stamp)
        bias = self._steering_observer.observe(
            stamp_ns, self._latest_odom[3], self._latest_yaw_rate,
            age_ms, reset, self._steering_history)
        if self._steering_observer_publisher is not None:
            data = self._steering_observer.diagnostic_data(
                now.nanoseconds, stamp_ns, self._latest_odom[3], self._latest_yaw_rate,
                age_ms, reset)
            self._steering_observer_publisher.publish(Float64MultiArray(data=data))
        return bias

    def _publish_control_result(self, result, action, path_xy, observation, now):
        """Keep the state and grid on the device; publish what was read back."""
        self.control_state = result.state
        self.grid = result.grid
        self._publish_occupancy_grid(observation, now)
        self._publish_drive(action, observation.x0, now)
        if path_xy is not None:
            self.path_publisher.history.try_record(path_xy, now.nanoseconds)
        self._publish_top_paths(result.top_paths, now)

    def _publish_occupancy_grid(self, observation, now):
        """Export only raw cells at debug rate; child builds the ROS message."""
        if not self.publish_occupancy_grid_enabled:
            return
        current = time.monotonic()
        if self.last_grid_export is not None and current - self.last_grid_export < PUBLISH_PERIOD:
            return
        self.last_grid_export = current
        self.path_publisher.occupancy_grid.try_record(
            jax.device_get(self.grid.cells), observation.x0, now.nanoseconds)

    def _publish_top_paths(self, top_paths, now):
        """Read back bounded diagnostics; child owns all debug ROS work."""
        if top_paths is None:
            return
        current = time.monotonic()
        if self.last_debug_export is not None and current - self.last_debug_export < PUBLISH_PERIOD:
            return
        self.last_debug_export = current
        self.path_publisher.top_paths.try_record(jax.device_get(top_paths), now.nanoseconds)

    def _publish_drive(self, action, x0, now):
        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp = now.to_msg()
        drive_msg.drive.steering_angle = float(action[1])

        self._speed_setpoint, speed = speed_command(
            self._speed_setpoint, x0[3], float(action[0]), self.config)
        drive_msg.drive.speed = float(speed)
        self._send_drive_command(drive_msg)

    def _send_drive_command(self, msg):
        publish_stamp = (self.get_clock().now()
                         if self.config.steering_delay_steps or self.config.STEERING_OBSERVER_ENABLED
                         else None)
        self.drive_publisher.publish(msg)
        self._last_drive_command = np.array([msg.drive.steering_angle, msg.drive.speed])
        if publish_stamp is not None:
            self._steering_history.record(publish_stamp.nanoseconds, msg.drive.steering_angle)

    def _log_control_stats(self, start):
        """Wall-clock hot-path timings, synchronized by the selected-action readback.

        Includes drive publication and optional selected-XY readback/copy. Excludes input
        checks, TF lookup, warmup, skipped ticks, and this summary's logging cost.
        """
        end = time.perf_counter()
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
        overruns = np.count_nonzero(latency_ms > self.config.control_period * 1e3)
        period_stats = (
            f'{period_ms.mean():.2f}/{np.percentile(period_ms, 95):.2f}/{period_ms.max():.2f}'
            if period_ms.size else 'n/a'
        )
        self.get_logger().info(
            f'Control loop: n={latency_ms.size}, '
            f'latency ms mean/p95/max={latency_ms.mean():.2f}/'
            f'{np.percentile(latency_ms, 95):.2f}/{latency_ms.max():.2f}, '
            f'period ms mean/p95/max={period_stats}, '
            f'latency > {self.config.control_period * 1e3:.1f} ms: {overruns}/{latency_ms.size}, '
            f'publish_selected_paths={self.publish_selected_paths_enabled}, '
            f'publish_top_paths={self.publish_top_paths_enabled}'
        )
        self._control_latencies.clear()
        self._control_periods.clear()
        self._stats_window_start = end

    def _publish_stop(self, stamp):
        msg = AckermannDriveStamped()
        msg.header.stamp = stamp.to_msg()
        msg.drive.speed = 0.0
        msg.drive.steering_angle = 0.0
        self._speed_setpoint = 0.0
        self._send_drive_command(msg)

    def stop_vehicle(self, repeats=5):
        """Leave the car stopped: the driver keeps applying the last /drive."""
        if not rclpy.ok():
            return
        for _ in range(repeats):
            self._publish_stop(self.get_clock().now())
            time.sleep(0.01)

    def destroy_node(self):
        """Release the optional publisher process before shutting down ROS."""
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
