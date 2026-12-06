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
from std_msgs.msg import Float32
from visualization_msgs.msg import Marker

from controller_config import MPPIConfig
from dynamic_tracker import K_MAX
import occupancy_grid as og
from opponent_tracker import OpponentTracker
from quintic_spline import (QuinticSpline, evaluate_pose, fit_quintic_spline, project_onto_spline,
                            sample_quintic_reference)
from selected_path_publisher import PathPublisherProcess, PUBLISH_PERIOD
from static_map import StaticMap
from utils import shift_sequence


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


def dynamics(x, u, cfg):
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
    grip = cfg.MAX_LAT_ACCEL / jnp.maximum(jnp.abs(v), 0.1)
    yaw_rate = jnp.clip(v * jnp.tan(delta) / turning_length(v, cfg), -grip, grip)
    return jnp.array([v * jnp.cos(yaw), v * jnp.sin(yaw), yaw_rate, a])


def step(x, u, cfg):
    """RK4 step over DT, with the acceleration bounded so the speed stays in range."""
    lower = jnp.minimum(cfg.MAX_ACCEL, (cfg.MIN_SPEED - x[3]) / cfg.DT)
    upper = jnp.maximum(cfg.MIN_ACCEL, (cfg.MAX_SPEED - x[3]) / cfg.DT)
    u = u.at[0].set(jnp.clip(jnp.clip(u[0], cfg.MIN_ACCEL, cfg.MAX_ACCEL), lower, upper))
    dt = cfg.DT
    k1 = dynamics(x, u, cfg)
    k2 = dynamics(x + 0.5 * dt * k1, u, cfg)
    k3 = dynamics(x + 0.5 * dt * k2, u, cfg)
    k4 = dynamics(x + dt * k3, u, cfg)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def apply_steering_delay(U, steering_prefix, steps):
    """Steering the car applies at each step: the commands already sent, then U."""
    if steps == 0:
        return U
    if steering_prefix is None or steering_prefix.shape != (steps,):
        raise ValueError('steering prefix must contain one command per delay step')
    return U.at[:, 1].set(jnp.concatenate((steering_prefix, U[:-steps, 1])))


def simulate(x0, U, cfg, steering_prefix=None):
    """States x_0 ... x_H of one control sequence, shape (H+1, NX)."""
    def f(x, u):
        x = step(x, u, cfg)
        return x, x

    applied = apply_steering_delay(U, steering_prefix, cfg.steering_delay_steps)
    _, states = jax.lax.scan(f, x0, applied)
    return jnp.concatenate((x0[jnp.newaxis, :], states), axis=0)


def rollout(x0, U, cfg, steering_prefix=None):
    """simulate() for every sampled sequence, shape (T, H+1, NX)."""
    return jax.vmap(simulate, in_axes=(None, 0, None, None))(x0, U, cfg, steering_prefix)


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


# ---------------------------------------------------------------- obstacles

class Opponent(NamedTuple):
    """The other car over the horizon (see predict_opponent); poses are [x, y, yaw] of
    its rear axle at rollout steps 1..H."""
    poses: jax.Array            # (H, 3) if it keeps its speed
    speed: jax.Array            # along the route, now [m/s]
    braking_poses: jax.Array    # (H, 3) if it brakes as hard as this car can, from now
    braking_travel: jax.Array   # (H,) how far it has then driven [m]


FAR_AWAY = 1e6   # [m] where an opponent that is not tracked is placed


def predict_opponent(observed, course, cfg):
    """The opponent at each rollout step, from observed [x, y, speed, tracked] now.

    It is taken to stay at its offset from the route and to head along the route: the
    LiDAR sees only a small target, so there is no heading to measure. Along the
    route it either keeps its speed (what the rollouts plan around) or brakes as hard
    as this car can (what the car must always be able to stop behind). Not tracked:
    placed FAR_AWAY, where it never counts.
    """
    s0 = project_onto_spline(course.spline, observed[:2])
    on_route, yaw0 = evaluate_pose(course.spline, s0)
    offset = (-jnp.sin(yaw0) * (observed[0] - on_route[0])
              + jnp.cos(yaw0) * (observed[1] - on_route[1]))

    def poses_after(travel):
        position, yaw = evaluate_pose(course.spline, s0 + travel)
        position = position + offset * jnp.stack((-jnp.sin(yaw), jnp.cos(yaw)), axis=1)
        return jnp.where(observed[3] > 0.5, jnp.column_stack((position, yaw)), FAR_AWAY)

    speed = observed[2]
    time = cfg.DT * jnp.arange(1, cfg.H + 1)
    braking_time = jnp.minimum(time, speed / -cfg.MIN_ACCEL)
    braking_travel = speed * braking_time + 0.5 * cfg.MIN_ACCEL * braking_time ** 2
    return Opponent(poses_after(speed * time), speed, poses_after(braking_travel), braking_travel)


def distance_to_body(points, poses, cfg):
    """Distance from each point (H, 2) to the opponent's body at the same step; 0 inside."""
    dx, dy = points[:, 0] - poses[:, 0], points[:, 1] - poses[:, 1]
    c, s = jnp.cos(poses[:, 2]), jnp.sin(poses[:, 2])
    ahead, left = c * dx + s * dy, -s * dx + c * dy
    beyond_ends = jnp.maximum(jnp.maximum(ahead - cfg.OPPONENT_FRONT, -cfg.OPPONENT_REAR - ahead), 0.0)
    beside = jnp.maximum(jnp.abs(left) - cfg.OPPONENT_HALF_WIDTH, 0.0)
    return jnp.hypot(beyond_ends, beside)


class PredictedObstacles(NamedTuple):
    """Constant-velocity dynamic obstacle rollout predictions over steps 1..H."""
    pos: jax.Array     # (K_MAX, H, 2) predicted centers [m]
    vel: jax.Array     # (K_MAX, 2) velocities [vx, vy]
    r_eff: jax.Array   # (K_MAX, H) uncertainty-expanded radii [m]
    active: jax.Array  # (K_MAX,) boolean validity mask


def predict_dynamic_obstacles(obstacles, cfg) -> PredictedObstacles:
    """Propagate (K_MAX, 5) [x, y, vx, vy, radius] obstacles over rollout steps 1..H."""
    obs = jnp.asarray(obstacles, dtype=jnp.float32)
    pos0 = obs[:, :2]
    vel = obs[:, 2:4]
    radius = obs[:, 4]
    time_steps = cfg.DT * jnp.arange(1, cfg.H + 1, dtype=jnp.float32)
    pos = pos0[:, None, :] + vel[:, None, :] * time_steps[None, :, None]
    moving = (vel[:, 0] ** 2 + vel[:, 1] ** 2) > 1e-8
    growth = jnp.where(
        moving[:, None],
        jnp.minimum(cfg.TRACKER_VEL_UNCERTAINTY * time_steps[None, :], cfg.TRACKER_MAX_RADIUS_GROWTH),
        0.0,
    )
    r_eff = radius[:, None] + growth
    active = (radius > 0.0) & (jnp.abs(pos0[:, 0]) < 0.5 * FAR_AWAY) & (jnp.abs(pos0[:, 1]) < 0.5 * FAR_AWAY)
    return PredictedObstacles(pos, vel, r_eff, active)


def _as_predicted_obstacles(dynamic_obstacles, cfg):
    if dynamic_obstacles is None or isinstance(dynamic_obstacles, PredictedObstacles):
        return dynamic_obstacles
    return predict_dynamic_obstacles(dynamic_obstacles, cfg)


def _dynamic_distances(states, predicted, cfg):
    """Signed clearance (K_MAX, H) from rear axle and front pose point to predicted circles."""
    rear = states[:, :2]
    front = pose_ahead(states, cfg.REAR_AXLE_TO_POSE)[:, :2]
    dr = rear[None, :, :] - predicted.pos
    df = front[None, :, :] - predicted.pos
    d_rear = jnp.sqrt(dr[..., 0] ** 2 + dr[..., 1] ** 2 + 1e-12)
    d_front = jnp.sqrt(df[..., 0] ** 2 + df[..., 1] ** 2 + 1e-12)
    clr = jnp.minimum(d_rear, d_front) - predicted.r_eff
    return jnp.where(predicted.active[:, None], clr, jnp.inf)


def static_clearance_along(states, grid, cfg):
    """Clearance (H,) against either a world-frame StaticMap or a local OccupancyGrid."""
    if isinstance(grid, StaticMap):
        rear_clr = grid.clearance(states[:, :2])
        front_clr = grid.clearance(pose_ahead(states, cfg.REAR_AXLE_TO_POSE)[:, :2])
        return jnp.minimum(rear_clr, front_clr)
    return grid.clearance(trajectory_to_grid_frame(states, grid, cfg))


def distance_to_opponent(states, poses, cfg):
    """Distance from the car to the opponent's body at each step (H,).

    The car is checked at its pose point, like scan hits, and at its rear axle: with
    the pose point alone its tail could cut in on the opponent's nose after passing.
    """
    return jnp.minimum(
        distance_to_body(pose_ahead(states, cfg.REAR_AXLE_TO_POSE)[:, :2], poses, cfg),
        distance_to_body(states[:, :2], poses, cfg))


def clearance_along(states, grid, cfg, opponent_poses=None, dynamic_obstacles=None):
    """Distance to the nearest obstacle at each rollout state (H,), capped at the
    map's distance_cap: static map / scan grid, optional opponent, and dynamic obstacles."""
    clearance = static_clearance_along(states, grid, cfg)
    if opponent_poses is not None:
        clearance = jnp.minimum(clearance, distance_to_opponent(states, opponent_poses, cfg))
    predicted = _as_predicted_obstacles(dynamic_obstacles, cfg)
    if predicted is not None:
        clearance = jnp.minimum(clearance, jnp.min(_dynamic_distances(states, predicted, cfg), axis=0))
    return clearance


def expected_poses(opponent):
    """Where the rollouts take the opponent to be: it keeps its speed. None without one."""
    return None if opponent is None else opponent.poses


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


def evaluate_rollout(X, U, ref, cfg, grid, route=None, opponent=None, dynamic_obstacles=None):
    """Per-step cost terms, raw clearance, and signed lateral offset for one rollout."""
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
    local_traj = trajectory_to_car_frame(X[1:], X[0, 0], X[0, 1], X[0, 2])
    local_xy = jnp.concatenate((jnp.zeros((1, 2)), local_traj[:, :2]), axis=0)
    path_dist = jnp.cumsum(jnp.linalg.norm(jnp.diff(local_xy, axis=0), axis=1))
    clearance = clearance_along(X[1:], grid, cfg, expected_poses(opponent), dynamic_obstacles)
    depth = jnp.maximum(grid.spec.inflation_radius - clearance, 0.0)
    blocked = clearance < grid.spec.inflation_radius
    obstacle = cfg.OBSTACLE_WEIGHT * jnp.where(blocked, 10.0 / (1.0 + path_dist) * (1.0 + 20.0 * depth), 0.0)
    # Soft push away from anything closer than distance_cap.
    spec = grid.spec
    nearness = jnp.clip((spec.distance_cap - clearance)
                        / (spec.distance_cap - spec.inflation_radius), 0.0, 1.0)
    parts = dict(tracking=tracking, obstacle=obstacle,
                 clearance=cfg.CLEARANCE_WEIGHT * nearness ** 2, depth=depth)
    return parts, clearance, lateral


def cost_components(X, U, ref, cfg, grid, route=None, opponent=None, dynamic_obstacles=None):
    """Per-step cost terms of one rollout X (H+1, NX) against the reference.

    route (race mode, see route_ahead): errors to the nearest route point instead of
    the time-indexed reference, and the speed target is as fast as the grip allows.
    opponent (see predict_opponent): its body counts as an obstacle like a scan hit.
    """
    return evaluate_rollout(X, U, ref, cfg, grid, route, opponent, dynamic_obstacles)[0]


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

def sample_partition(cfg):
    """Fixed partition sizes (left, right, route, exploit) summing to cfg.T."""
    t_exploit = max(1, int(cfg.T * cfg.EXPLOIT_FRACTION))
    t_route = min(int(cfg.T * cfg.ROUTE_PRIOR_FRACTION), cfg.T - t_exploit)
    remaining = cfg.T - t_exploit - t_route
    t_left = remaining // 2
    t_right = remaining - t_left
    return t_left, t_right, t_route, t_exploit


def route_prior_controls(x0, ref, cfg):
    """Neutral route-tracking control seed (H, NU) toward `ref` from `x0`."""
    look_idx = min(cfg.H, max(1, int(round(0.4 / cfg.DT))))
    dx = ref[look_idx, 0] - x0[0]
    dy = ref[look_idx, 1] - x0[1]
    local_x = jnp.cos(x0[2]) * dx + jnp.sin(x0[2]) * dy
    local_y = -jnp.sin(x0[2]) * dx + jnp.cos(x0[2]) * dy
    ld2 = jnp.maximum(local_x ** 2 + local_y ** 2, 0.25)
    pp_steer = jnp.arctan(2.0 * cfg.WB * local_y / ld2)

    dyaw = jnp.arctan2(jnp.sin(ref[1:, 2] - ref[:-1, 2]), jnp.cos(ref[1:, 2] - ref[:-1, 2]))
    ds = jnp.maximum(jnp.hypot(ref[1:, 0] - ref[:-1, 0], ref[1:, 1] - ref[:-1, 1]), 1e-3)
    ff_steer = jnp.arctan(cfg.WB * dyaw / ds)
    blend = jnp.exp(-jnp.arange(cfg.H) * cfg.DT / 0.3)
    steer = jnp.clip(blend * pp_steer + (1.0 - blend) * ff_steer, cfg.MIN_STEER, cfg.MAX_STEER)
    accel = jnp.clip((ref[1:, 3] - ref[:-1, 3]) / cfg.DT, cfg.MIN_ACCEL, cfg.MAX_ACCEL)
    return jnp.column_stack((accel, steer))


def escape_seed(U_route, bias, cfg):
    """Route seed biased by `bias` rad over the initial actionable swerve window."""
    swerve_steps = min(max(cfg.H - cfg.steering_delay_steps, 1), max(1, int(round(0.5 / cfg.DT))))
    active = jnp.arange(cfg.H) < swerve_steps
    steer = jnp.clip(U_route[:, 1] + jnp.where(active, bias, 0.0), cfg.MIN_STEER, cfg.MAX_STEER)
    return U_route.at[:, 1].set(steer)


def correlated_uniform_samples(key, mean, std, cfg):
    """Draw AR(1)-correlated samples (T, H, NU) around `mean` with spread `std` inside bounds."""
    lower = jnp.array((cfg.MIN_ACCEL, cfg.MIN_STEER))
    upper = jnp.array((cfg.MAX_ACCEL, cfg.MAX_STEER))
    eps = jax.random.normal(key, (cfg.H, cfg.T, cfg.NU))

    def ar1(z_prev, e):
        z = cfg.NOISE_RHO * z_prev + jnp.sqrt(1.0 - cfg.NOISE_RHO ** 2) * e
        return z, z

    _, z = jax.lax.scan(ar1, eps[0], eps[1:], unroll=4)
    z = jnp.concatenate((eps[:1], z), axis=0).transpose(1, 0, 2)
    lo = jnp.maximum(lower, mean - jnp.sqrt(3.0) * std)
    hi = jnp.minimum(upper, mean + jnp.sqrt(3.0) * std)
    return lo + jax.scipy.stats.norm.cdf(z) * (hi - lo)


def sample_controls(key, U, U_std, cfg, U_route=None):
    """Multi-modal sequences (T, H, NU): left/right escape priors, route prior, and exploit.

    Left, right, and route-prior partitions use full cfg.U_STD around their seeds; exploit
    uses adapted U_std around U. Sample 0 is full emergency braking (MIN_ACCEL) when T >= 2
    and the last sample keeps U unchanged.
    """
    if U_route is None:
        U_route = jnp.zeros_like(U)
    t_left, t_right, t_route, _ = sample_partition(cfg)
    idx = jnp.arange(cfg.T)
    is_left = idx < t_left
    is_right = (idx >= t_left) & (idx < t_left + t_right)
    is_route = (idx >= t_left + t_right) & (idx < t_left + t_right + t_route)
    is_exploit = idx >= (t_left + t_right + t_route)

    u_left = escape_seed(U_route, cfg.SIDE_BIAS_STEER, cfg)
    u_right = escape_seed(U_route, -cfg.SIDE_BIAS_STEER, cfg)
    mean = jnp.where(
        is_exploit[:, None, None], U,
        jnp.where(is_route[:, None, None], U_route,
                  jnp.where(is_left[:, None, None], u_left, u_right)),
    )
    std = jnp.where(is_exploit[:, None, None], U_std, jnp.array(cfg.U_STD))
    samples = correlated_uniform_samples(key, mean, std, cfg)
    samples = samples.at[-1].set(U)
    if cfg.T >= 2:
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


def plan_depth(U, x0, cfg, grid, steering_prefix=None, opponent=None, dynamic_obstacles=None):
    """How deep the rollout of U goes into an inflated obstacle zone [m]; 0 if it stays clear."""
    nominal = simulate(x0, U, cfg, steering_prefix)
    clearance = clearance_along(nominal[1:], grid, cfg, expected_poses(opponent), dynamic_obstacles)
    return jnp.max(jnp.maximum(grid.spec.inflation_radius - clearance, 0.0))


def plan_collides(U, x0, cfg, grid, steering_prefix=None, opponent=None, dynamic_obstacles=None):
    """Whether the rollout of U enters an inflated obstacle zone."""
    return plan_depth(U, x0, cfg, grid, steering_prefix, opponent, dynamic_obstacles) > 0


CONTACT = 0.16   # [m] half the car width: an obstacle this close to the path is touched


def touched_obstacle_motion(nominal, step, grid, cfg, opponent, dynamic_obstacles=None):
    """(speed along the plan now, distance driven until `step`) of the obstacle the
    plan touches at `step`: opponent/dynamic obstacle if touched there, 0 for static wall/scan."""
    if opponent is None and dynamic_obstacles is None:
        return 0.0, 0.0
    state = nominal[1:][step][None]
    static_hit = static_clearance_along(state, grid, cfg)[0] < CONTACT
    obs_speed = jnp.float32(0.0)
    obs_travel = jnp.float32(0.0)
    if opponent is not None:
        along = opponent.speed * jnp.cos(opponent.braking_poses[step, 2] - state[0, 2])
        opp_hit = distance_to_opponent(state, opponent.braking_poses[step][None], cfg)[0] < CONTACT
        obs_speed = jnp.where(opp_hit, jnp.maximum(along, 0.0), obs_speed)
        obs_travel = jnp.where(opp_hit, opponent.braking_travel[step], obs_travel)
    if dynamic_obstacles is not None:
        dists = _dynamic_distances(nominal[1:], dynamic_obstacles, cfg)[:, step]
        nearest_k = jnp.argmin(dists)
        dyn_hit = dists[nearest_k] < CONTACT
        vel = dynamic_obstacles.vel[nearest_k]
        along_dyn = jnp.maximum(
            vel[0] * jnp.cos(state[0, 2]) + vel[1] * jnp.sin(state[0, 2]), 0.0)
        dyn_travel = along_dyn * (step + 1) * cfg.DT
        obs_speed = jnp.where(dyn_hit, along_dyn, obs_speed)
        obs_travel = jnp.where(dyn_hit, dyn_travel, obs_travel)
    return jnp.where(static_hit, 0.0, obs_speed), jnp.where(static_hit, 0.0, obs_travel)


def brake_before_collision(U, x0, cfg, grid, steering_prefix=None, opponent=None,
                           dynamic_obstacles=None):
    """Limit the speed when the plan runs into an obstacle ahead.

    Contact means the plan's path comes closer than half the car width (CONTACT) to
    an obstacle; the inflated margin alone never limits. Steps already in contact
    at the start of the plan are skipped, so driving along a close wall keeps its
    speed. The limit is the speed that can still stop STOP_MARGIN before contact,
    after the distance driven while the command takes effect (the same delay as the
    steering). A plan that steers away from the obstacle is not limited.

    The opponent is taken to brake as hard as this car can, from now: the car keeps
    the gap in which it can then still stop behind it. The gap is the path to the
    contact less what the opponent drives until then, and the limit allows for the
    speed the opponent has (a standing obstacle: the same rule with speed 0).
    """
    predicted = _as_predicted_obstacles(dynamic_obstacles, cfg)
    nominal = simulate(x0, U, cfg, steering_prefix)
    local = trajectory_to_car_frame(nominal[1:], x0[0], x0[1], x0[2])
    braking_poses = None if opponent is None else opponent.braking_poses
    touching = clearance_along(nominal[1:], grid, cfg, braking_poses, predicted) < CONTACT
    ahead = touching & (jnp.cumsum(~touching) > 0)     # after the first step out of contact
    xy = jnp.concatenate((jnp.zeros((1, 2)), local[:, :2]), axis=0)
    path_dist = jnp.cumsum(jnp.linalg.norm(jnp.diff(xy, axis=0), axis=1))
    contact = jnp.argmax(ahead)
    obstacle_speed, obstacle_travel = touched_obstacle_motion(
        nominal, contact, grid, cfg, opponent, predicted)
    reaction = x0[3] * cfg.STEERING_DELAY_S
    room = jnp.maximum(path_dist[contact] - obstacle_travel - cfg.STOP_MARGIN - reaction, 0.0)
    speed_limit = jnp.sqrt(obstacle_speed ** 2 + 2.0 * -cfg.MIN_ACCEL * room)
    accel = jnp.clip((speed_limit - x0[3]) / cfg.DT, cfg.MIN_ACCEL, cfg.MAX_ACCEL)
    braked = U.at[:, 0].set(jnp.minimum(U[:, 0], accel))
    return jnp.where(jnp.any(ahead), braked, U)


def obstacle_pass_side(clearances, laterals, distance_cap, fallback_proximity=None):
    """+1 (left) or -1 (right) at each rollout's obstacle encounter steps.

    Steps within `distance_cap` are weighted toward the tightest clearance; rollouts
    that remain outside `distance_cap` everywhere evaluate lateral offset at
    `fallback_proximity` (the encounter steps of the nominal/route plan).
    """
    near = clearances < distance_cap - 1e-4
    has_near = jnp.any(near, axis=1, keepdims=True)
    near_logits = jnp.where(has_near, jnp.where(near, -clearances / 0.05, -jnp.inf), 0.0)
    near_weights = jax.nn.softmax(near_logits, axis=1)
    if fallback_proximity is None:
        fallback_proximity = jnp.max(jnp.maximum(distance_cap - clearances, 0.0), axis=0)
    has_fallback = jnp.any(fallback_proximity > 1e-4)
    fallback_logits = jnp.where(
        has_fallback,
        jnp.where(fallback_proximity > 1e-4, fallback_proximity / 0.05, -jnp.inf),
        0.0,
    )
    fallback_weights = jax.nn.softmax(fallback_logits)[None, :]
    weights = jnp.where(has_near, near_weights, fallback_weights)
    encounter_lateral = jnp.sum(weights * laterals, axis=1)
    return jnp.where(encounter_lateral >= 0.0, 1.0, -1.0)


def rollout_scores(U_batch, x0, ref, cfg, grid, steering_prefix=None, route=None, opponent=None,
                   dynamic_obstacles=None):
    """Total cost, maximum obstacle depth, and per-step clearance for a batch (B, H, NU)."""
    X = rollout(x0, U_batch, cfg, steering_prefix)
    parts, clearances, _ = jax.vmap(
        evaluate_rollout, in_axes=(0, 0, None, None, None, None, None, None))(
        X, U_batch, ref, cfg, grid, route, opponent, dynamic_obstacles)
    return jnp.sum(total_cost(parts), axis=1), jnp.max(parts['depth'], axis=1), clearances


class ModeDiagnostics(NamedTuple):
    committed_side: jax.Array   # int32: -1 (right), 0 (none), +1 (left)
    mode_switch: jax.Array      # bool: +1 <-> -1 side reversal
    std_reset: jax.Array        # bool: U_std reset to U_STD
    mode_cost_gap: jax.Array    # float32: J_opposite - J_chosen when both valid, else NaN
    route_weight: jax.Array     # float32: mean MPPI weight in route-prior partition
    escape_weight: jax.Array    # float32: mean MPPI weight in left/right escape partitions
    min_clearance: jax.Array    # float32: min clearance [m] along selected mode rollout


def partition_weight_shares(weights, cfg):
    """Mean MPPI weight shares (route_weight, escape_weight) across the horizon."""
    t_left, t_right, t_route, _ = sample_partition(cfg)
    idx = jnp.arange(weights.shape[0])
    is_escape = idx < (t_left + t_right)
    is_route = (idx >= t_left + t_right) & (idx < t_left + t_right + t_route)
    route_w = jnp.mean(jnp.sum(jnp.where(is_route[:, None], weights, 0.0), axis=0))
    escape_w = jnp.mean(jnp.sum(jnp.where(is_escape[:, None], weights, 0.0), axis=0))
    return route_w, escape_w


def mode_mean(mask, least, samples, S, C, cfg):
    """MPPI-weighted mean control, weights, best sample index, and presence flag."""
    has_samples = jnp.any(mask)
    safe_mask = jnp.where(has_samples, mask, least)
    weights = mppi_weights(S, cfg, safe_mask)
    U_mean = jnp.sum(weights[:, :, None] * samples, axis=0)
    best = jnp.argmin(jnp.where(safe_mask, jnp.sum(C, axis=1), jnp.inf))
    return U_mean, weights, best, has_samples


def resolve_mode(U_mean, best, has_samples, J_mean, depth_mean, clr_mean,
                 samples, C, depths, min_depth):
    """Fallback to the mode's cheapest sample if averaging clips deeper into an obstacle."""
    use_best = depth_mean > depths[best] + DEPTH_TOLERANCE
    U_mode = jnp.where(use_best, samples[best], U_mean)
    J_mode = jnp.where(use_best, jnp.sum(C[best]), J_mean)
    depth_mode = jnp.where(use_best, depths[best], depth_mean)
    valid = has_samples & (depth_mode <= min_depth + DEPTH_TOLERANCE)
    return U_mode, jnp.where(valid, J_mode, jnp.inf), clr_mean, valid


def hysteresis_side(committed_side, J_left, valid_left, J_right, valid_right, margin):
    """Choose left (+1) or right (-1) with hysteresis relative to `committed_side`."""
    valid_left = jnp.asarray(valid_left, dtype=bool)
    valid_right = jnp.asarray(valid_right, dtype=bool)
    side_uncommitted = jnp.where(valid_left & (~valid_right | (J_left <= J_right)),
                                 jnp.int32(1), jnp.int32(-1))
    keep_left = valid_left & (~valid_right | (J_right + margin >= J_left))
    side_from_left = jnp.where(keep_left, jnp.int32(1), jnp.int32(-1))
    keep_right = valid_right & (~valid_left | (J_left + margin >= J_right))
    side_from_right = jnp.where(keep_right, jnp.int32(-1), jnp.int32(1))
    return jnp.where(
        committed_side > 0, side_from_left,
        jnp.where(committed_side < 0, side_from_right, side_uncommitted),
    )


def select_best_mode(samples, clearances, laterals, S, C, depths,
                     committed_side, x0, ref, cfg, grid, steering_prefix=None,
                     route=None, opponent=None, dynamic_obstacles=None):
    """Choose between unconstrained MPPI and mode-separated left/right plans with hysteresis.

    Evaluates `U_all` to locate obstacle encounters, then batches left and right mode
    rollouts into a single GPU call. Returns (controls, weights, new_committed_side,
    one_side, diagnostics).
    """
    min_depth = jnp.min(depths)
    least = depths <= min_depth + DEPTH_TOLERANCE
    w_all = mppi_weights(S, cfg, least)
    U_all = jnp.sum(w_all[:, :, None] * samples, axis=0)
    _, depths_all, clrs_all = rollout_scores(
        U_all[None], x0, ref, cfg, grid, steering_prefix, route, opponent, dynamic_obstacles)
    depth_all, clr_all = depths_all[0], clrs_all[0]

    cap = grid.spec.distance_cap - 1e-4
    colliding_mean = depth_all > min_depth + DEPTH_TOLERANCE
    no_obstacle = (jnp.min(clr_all) >= cap) & (~colliding_mean)
    fallback_prox = jnp.maximum(grid.spec.distance_cap - clr_all, 0.0)
    side = obstacle_pass_side(clearances, laterals, grid.spec.distance_cap, fallback_prox)

    U_l_mean, w_left, best_l, has_l = mode_mean(least & (side > 0), least, samples, S, C, cfg)
    U_r_mean, w_right, best_r, has_r = mode_mean(least & (side < 0), least, samples, S, C, cfg)
    J_modes, depths_modes, clrs_modes = rollout_scores(
        jnp.stack((U_l_mean, U_r_mean)),
        x0, ref, cfg, grid, steering_prefix, route, opponent, dynamic_obstacles)

    U_left, J_left, clr_left, valid_left = resolve_mode(
        U_l_mean, best_l, has_l, J_modes[0], depths_modes[0], clrs_modes[0],
        samples, C, depths, min_depth)
    U_right, J_right, clr_right, valid_right = resolve_mode(
        U_r_mean, best_r, has_r, J_modes[1], depths_modes[1], clrs_modes[1],
        samples, C, depths, min_depth)
    any_valid = valid_left | valid_right
    chosen = hysteresis_side(
        committed_side, J_left, valid_left, J_right, valid_right, cfg.MODE_SWITCH_MARGIN)
    use_mode = (~no_obstacle) & any_valid
    new_side = jnp.where(use_mode, chosen, jnp.int32(0))
    use_left = chosen > 0
    U_out = jnp.where(use_mode, jnp.where(use_left, U_left, U_right), U_all)
    w_out = jnp.where(use_mode, jnp.where(use_left, w_left, w_right), w_all)
    clr_out = jnp.where(use_mode, jnp.where(use_left, clr_left, clr_right), clr_all)

    one_side = use_mode & colliding_mean
    mode_switch = (committed_side != 0) & (new_side != 0) & (new_side != committed_side)
    std_reset = mode_switch | ((new_side != 0) & (new_side != committed_side) & colliding_mean)
    both_valid = use_mode & valid_left & valid_right
    cost_gap = jnp.where(both_valid, jnp.where(use_left, J_right - J_left, J_left - J_right), jnp.nan)
    route_w, escape_w = partition_weight_shares(w_out, cfg)
    diagnostics = ModeDiagnostics(
        new_side, mode_switch, std_reset, cost_gap, route_w, escape_w, jnp.min(clr_out))
    return U_out, w_out, new_side, one_side, diagnostics


def applied_acceleration(U, x0, cfg, steering_prefix=None):
    """U with the accelerations the car will really apply along its rollout.

    step() cuts the acceleration off where the speed would leave [MIN_SPEED, MAX_SPEED].
    A plan stored as sampled drifts past that cut: while the car stands, every braking
    sample costs the same, so the mean wanders below zero and the samples around it,
    all braking, cannot start the car again (it stood for seconds after a brief stop).
    """
    speed = simulate(x0, U, cfg, steering_prefix)[:, 3]
    return U.at[:, 0].set(jnp.diff(speed) / cfg.DT)


class MPPIUpdate(NamedTuple):
    controls: jax.Array        # new plan U (H, NU)
    std: jax.Array             # new sampling std (H, NU)
    trajectories: jax.Array    # sampled rollouts (T, H+1, NX)
    weights: jax.Array         # (T, H)
    one_side: jax.Array        # True when mode selection replaced a colliding unconstrained mean
    committed_side: jax.Array  # -1 (right), 0 (none), +1 (left)
    top_paths: TopPaths | None = None
    diagnostics: ModeDiagnostics | None = None


def mppi_update(key, U, U_std, x0, ref, cfg, grid, *, steering_prefix=None,
                export_top_paths=False, route=None, opponent=None, committed_side=0,
                dynamic_obstacles=None):
    """Multi-modal sample, roll out, weight by cost-to-go, select mode with hysteresis."""
    predicted = _as_predicted_obstacles(dynamic_obstacles, cfg)
    U_route = route_prior_controls(x0, ref, cfg)
    samples = sample_controls(key, U, U_std, cfg, U_route)
    X = rollout(x0, samples, cfg, steering_prefix)
    parts, clearances, laterals = jax.vmap(
        evaluate_rollout, in_axes=(0, 0, None, None, None, None, None, None))(
        X, samples, ref, cfg, grid, route, opponent, predicted)
    C = total_cost(parts)
    S = jnp.flip(jnp.cumsum(jnp.flip(C, axis=1), axis=1), axis=1)  # cost-to-go
    U_new, weights, new_side, one_side, diagnostics = select_best_mode(
        samples, clearances, laterals, S, C, jnp.max(parts['depth'], axis=1),
        jnp.asarray(committed_side, dtype=jnp.int32),
        x0, ref, cfg, grid, steering_prefix, route, opponent, predicted)
    U_new = brake_before_collision(
        U_new, x0, cfg, grid, steering_prefix, opponent, predicted)

    std = U_std
    if cfg.COV_UPDATE:
        # Weighted std of each input at each step, blended with the old one and floored.
        variance = jnp.sum(weights[:, :, None] * (samples - U_new) ** 2, axis=0)
        std = (1.0 - cfg.COV_ALPHA) * U_std + cfg.COV_ALPHA * jnp.sqrt(variance)
        std = jnp.clip(std, jnp.array(cfg.U_STD_MIN), jnp.array(cfg.U_STD))
    full_std = jnp.broadcast_to(jnp.array(cfg.U_STD, dtype=std.dtype), std.shape)
    std = jnp.where(diagnostics.std_reset, full_std, std)
    top = select_top_paths(X, C, parts) if export_top_paths else None
    U_new = applied_acceleration(U_new, x0, cfg, steering_prefix)
    return MPPIUpdate(U_new, std, X, weights, one_side, new_side, top, diagnostics)


# ---------------------------------------------------------------- control step

class ControllerState(NamedTuple):
    key: jax.Array
    U: jax.Array
    U_std: jax.Array
    committed_side: jax.Array


class ControlObservation(NamedTuple):
    x0: jax.Array
    ranges: jax.Array | None
    elapsed: jax.Array
    reset: jax.Array
    steering_prefix: jax.Array | None = None
    scan_pose: jax.Array | None = None  # pose the scan was taken at; default x0
    opponent: jax.Array | None = None   # [x, y, speed, tracked] of the other car's rear axle now
    dynamic_obstacles: jax.Array | None = None  # (K_MAX, 5) [x, y, vx, vy, radius] now


class ControlResult(NamedTuple):
    state: ControllerState
    grid: og.OccupancyGrid | StaticMap
    action: jax.Array
    path_xy: jax.Array | None
    one_side: jax.Array
    top_paths: TopPaths | None = None
    reference: jax.Array | None = None
    diagnostics: ModeDiagnostics | None = None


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
    committed_side = jnp.where(
        observation.reset, jnp.int32(0), jnp.asarray(state.committed_side, dtype=jnp.int32))
    return ControllerState(state.key, U, U_std, committed_side)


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
    if not isinstance(grid, StaticMap):
        scan_pose = measured[:3] if observation.scan_pose is None else observation.scan_pose
        grid = grid.from_scan(observation.ranges, scan_pose)
    x0 = pose_ahead(measured, -cfg.REAR_AXLE_TO_POSE)
    reference = build_reference(x0, course, cfg)
    key, sample_key = jax.random.split(state.key)
    route = route_ahead(x0, course, cfg) if cfg.RACE_MODE else None
    opponent = (None if observation.opponent is None
                else predict_opponent(observation.opponent, course, cfg))
    dynamic_obstacles = (None if observation.dynamic_obstacles is None
                         else predict_dynamic_obstacles(observation.dynamic_obstacles, cfg))
    update = mppi_update(sample_key, state.U, state.U_std, x0, reference, cfg, grid,
                         steering_prefix=observation.steering_prefix,
                         export_top_paths=export_top_paths, route=route, opponent=opponent,
                         committed_side=state.committed_side,
                         dynamic_obstacles=dynamic_obstacles)
    path_xy = None
    if export_path:
        path_xy = simulate(x0, update.controls, cfg, observation.steering_prefix)[:, :2]
    return ControlResult(ControllerState(key, update.controls, update.std, update.committed_side),
                         grid, update.controls[0], path_xy, update.one_side,
                         update.top_paths, reference, update.diagnostics)


# ---------------------------------------------------------------- one transfer in, one out

def pack_observation(observation):
    """Host side: the observation as one float32 vector (see packed_control_step)."""
    scan_pose = observation.x0[:3] if observation.scan_pose is None else observation.scan_pose
    prefix = () if observation.steering_prefix is None else observation.steering_prefix
    opponent = () if observation.opponent is None else observation.opponent
    dynamic = (() if observation.dynamic_obstacles is None
               else np.asarray(observation.dynamic_obstacles, dtype=np.float32).ravel())
    ranges = () if observation.ranges is None else observation.ranges
    return np.concatenate((observation.x0, (observation.elapsed, observation.reset), prefix,
                           scan_pose, opponent, dynamic, ranges)).astype(np.float32)


def unpack_observation(packed, cfg):
    """Device side: the ControlObservation of a packed vector."""
    flags, prefix = cfg.NX, cfg.NX + 2
    scan_pose = prefix + cfg.steering_delay_steps
    opponent = scan_pose + 3
    dynamic = opponent + (4 if cfg.OPPONENT_AVOIDANCE else 0)
    ranges = dynamic + (K_MAX * 5 if cfg.DYNAMIC_OBSTACLES else 0)
    return ControlObservation(
        packed[:cfg.NX], packed[ranges:], packed[flags], packed[flags + 1] > 0.5,
        packed[prefix:scan_pose] if cfg.steering_delay_steps else None, packed[scan_pose:opponent],
        packed[opponent:dynamic] if cfg.OPPONENT_AVOIDANCE else None,
        packed[dynamic:ranges].reshape(K_MAX, 5) if cfg.DYNAMIC_OBSTACLES else None)


@partial(jax.jit, static_argnames=("cfg", "export_path", "export_top_paths"))
def packed_control_step(state, packed, course, grid, cfg, *, export_path=False,
                        export_top_paths=False):
    """control_step with one array in and one array to read back.

    On the car's GPU every host <-> device transfer takes about 2 ms, whatever its size
    (Jetson Orin Nano, 2026-11-30): six observation arrays in and action, flag and path
    out made a step 19 ms; packed it is 9 ms, of which the computation is about 5.
    Returns (result, [accel, steer, one_side, *ModeDiagnostics._fields, path x0, y0, ...]).
    """
    result = control_step(state, unpack_observation(packed, cfg), course, grid, cfg,
                          export_path=export_path, export_top_paths=export_top_paths)
    dtype = result.action.dtype
    diag = jnp.stack([jnp.asarray(v, dtype) for v in result.diagnostics])
    path = result.path_xy.ravel() if export_path else jnp.zeros(0, dtype)
    return result, jnp.concatenate((result.action, result.one_side[None].astype(dtype), diag, path))


def unpack_readback(readback):
    """Host side: (action [accel, steer], one_side, path_xy or None, diagnostics dict)."""
    readback = np.asarray(readback)
    names = ModeDiagnostics._fields
    header = 3 + len(names)
    diag = {
        name: (bool(val > 0.5) if name in ('mode_switch', 'std_reset')
               else int(round(float(val))) if name == 'committed_side'
               else float(val))
        for name, val in zip(names, readback[3:header])
    }
    path = readback[header:].reshape(-1, 2)
    return readback[:2], bool(readback[2] > 0.5), path if len(path) else None, diag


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


def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def stamp_age_ms(now_ns, stamp):
    """Milliseconds from a message header stamp to now (same system clock)."""
    if stamp is None:
        return float('nan')
    return (now_ns - (stamp.sec * 1_000_000_000 + stamp.nanosec)) * 1e-6


class ControlMetricsPublisher:
    """Publish /mppi/metrics; mode/fallback counters accumulate once per control tick."""

    COUNTERS = ('one_side', 'mode_switch', 'std_reset')
    MODE_VALUES = ('committed_side', 'mode_cost_gap', 'route_weight', 'escape_weight', 'min_clearance')
    NAMES = ('route_speed', 'commanded_speed', 'measured_speed',
             'compute_ms', 'period_ms', 'odom_age_ms', 'scan_age_ms') + MODE_VALUES + COUNTERS

    def __init__(self, node):
        self._publishers = {
            name: node.create_publisher(Float32, f'/mppi/metrics/{name}', 10)
            for name in self.NAMES}
        self._counts = dict.fromkeys(self.COUNTERS, 0)

    def publish(self, values, one_side, mode_switch=False, std_reset=False):
        increments = (
            bool(jax.device_get(one_side)),
            bool(jax.device_get(mode_switch)),
            bool(jax.device_get(std_reset)),
        )
        for name, increment in zip(self.COUNTERS, increments):
            self._counts[name] += int(increment)
        for name, value in {**values, **self._counts}.items():
            if name in self._publishers:
                self._publishers[name].publish(Float32(data=float(value)))


class SentSteeringHistory:
    """Retain the delay window and the command already active at its start."""

    def __init__(self, steps, dt):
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
        cutoff = stamp_ns - self._steps * self._step_ns
        while len(commands) > 1 and commands[1][0] <= cutoff:
            commands.pop(0)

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
        self._steering_history = SentSteeringHistory(delay_steps, self.config.DT)
        self.get_logger().info(
            f'Steering delay: {delay_steps * self.config.DT:.3f} s ({delay_steps} rollout steps)')

        self._last_drive_command = np.zeros(2)  # [steering, speed] as published
        self._speed_setpoint = 0.0

        self.control_state = ControllerState(
            jax.random.PRNGKey(0),
            jnp.zeros((self.config.H, self.config.NU)),
            jnp.broadcast_to(
                jnp.array(self.config.U_STD), (self.config.H, self.config.NU)),
            jnp.int32(0),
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
        waypoint_path = os.path.join(
            get_package_share_directory('hybrid_mppi'),
            'waypoints',
            track if track.endswith('.csv') else track + '.csv'
        )
        with open(waypoint_path, encoding='utf-8') as waypoint_file:
            header = waypoint_file.readline().strip().replace(' ', '').lower()
        if header != 'x,y,yaw,speed_ratio':
            raise ValueError('Waypoint CSV header must be x,y,yaw,speed_ratio; convert legacy m/s CSVs first')
        self.waypoints = np.loadtxt(
            waypoint_path, delimiter=',', skiprows=1
        )
        self.waypoints = np.atleast_2d(self.waypoints)
        if self.waypoints.shape[1] != 4 or len(self.waypoints) < 2:
            raise ValueError('Waypoint CSV must contain at least two x,y,yaw,speed_ratio rows')
        ratios = self.waypoints[:, 3]
        if not np.isfinite(self.waypoints).all() or np.any((ratios < 0) | (ratios > 1)):
            raise ValueError('Waypoint values must be finite and speed ratios must be in [0, 1]; convert legacy m/s CSVs first')
        v_min = float(self.get_parameter('raceline_v_min').value)
        v_max = float(self.get_parameter('raceline_v_max').value)
        if not np.isfinite(v_min) or not np.isfinite(v_max) or not 0 <= v_min < v_max:
            raise ValueError('raceline_v_min and raceline_v_max must be finite, with 0 <= min < max')
        self.waypoints[:, 3] = v_min + ratios * (v_max - v_min)
        yaw = calc_waypoint_yaw(self.waypoints[:, 0], self.waypoints[:, 1])
        self.waypoints = np.column_stack((
            self.waypoints[:, :2], yaw, self.waypoints[:, -1],
        ))
        d = np.diff(self.waypoints[:, :2], axis=0)
        yaw = np.arctan2(d[:, 1], d[:, 0])
        yaw = np.append(yaw, yaw[-1])
        # speed_scale multiplies the waypoint speeds, max_speed caps them, and feasible_speeds
        # lowers them to what the grip, the brakes and the motor allow: a high scale or cap
        # makes the straights faster, never the bends. (The reference must not outrun the
        # car, or the x/y targets run ahead and cut corners.)
        speed_scale = float(self.get_parameter('speed_scale').value)
        if not 0.0 < speed_scale <= 2.0:
            raise ValueError(f'speed_scale must lie in (0, 2], got {speed_scale}')
        wanted = np.minimum(self.waypoints[:, 3] * speed_scale, self.config.MAX_SPEED)
        self.waypoints[:, 3] = feasible_speeds(self.waypoints[:, :2], wanted, self.config)
        lowered = wanted - self.waypoints[:, 3]
        self.get_logger().info(
            f'Waypoint speeds x {speed_scale:g}, capped at {self.config.MAX_SPEED:g}: '
            f'{wanted.min():.2f} .. {wanted.max():.2f} m/s; drivable (grip '
            f'{self.config.GRIP_MARGIN * self.config.MAX_LAT_ACCEL:.1f} m/s^2 in bends, braking '
            f'{-self.config.MIN_ACCEL:g}, acceleration {self.config.MAX_ACCEL:g} m/s^2): '
            f'{self.waypoints[:, 3].min():.2f} .. {self.waypoints[:, 3].max():.2f} m/s, lowered at '
            f'{np.mean(lowered > 0.05):.0%} of the points, by up to {lowered.max():.2f} m/s')
        # Fixed course geometry: fit the spline once, upload once.
        self.course = jax.device_put(make_course(np.column_stack((
            self.waypoints[:, :2], yaw, self.waypoints[:, 3],
        ))), self.device)

        # The other car, found in the scans and followed along the route (opponent_tracker.py).
        self._opponent_tracker = (OpponentTracker(self.waypoints[:, :2])
                                  if self.config.OPPONENT_AVOIDANCE else None)
        self._opponent_publisher = (self.create_publisher(Marker, '/mppi/opponent', 1)
                                    if self.config.OPPONENT_AVOIDANCE else None)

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
            opponent=(np.zeros(4, dtype=np.float32) if self.config.OPPONENT_AVOIDANCE else None),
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
        self._latest_odom_stamp = msg.header.stamp
        self._odom_child_frame = msg.child_frame_id if msg.child_frame_id else 'odom'

    def scan_callback(self, msg):
        if self._latest_odom is None:
            return
        # The grid is built at the pose the scan arrived at, not at the later control tick.
        self._latest_scan_pose = self._latest_odom[:3].astype(np.float32)
        ranges = self._without_opponent(np.asarray(msg.ranges, dtype=np.float32).copy(), msg)
        self._latest_scan = (
            ranges,
            float(msg.angle_min),
            float(msg.angle_increment),
            float(msg.range_min),
            float(msg.range_max),
            msg.header.frame_id,
            msg.header.stamp,
        )

    def _without_opponent(self, ranges, scan):
        """Follow the other car in this scan; its target is taken out of the ranges, so
        the obstacle grid does not hold a moving car where it was."""
        if self._opponent_tracker is None:
            return ranges
        x, y, yaw = (float(value) for value in self._latest_scan_pose)
        forward = float(self.get_parameter('lidar_forward_offset').value)
        lidar_pose = (x + forward * np.cos(yaw), y + forward * np.sin(yaw), yaw)
        return self._opponent_tracker.observe(
            stamp_seconds(scan.header.stamp), ranges, float(scan.angle_min),
            float(scan.angle_increment), lidar_pose, stamp_seconds(self._latest_odom_stamp))

    def _opponent_now(self):
        """[x, y, speed, tracked] of the other car at the time of the measured pose."""
        if self._opponent_tracker is None:
            return None
        return self._opponent_tracker.opponent_at(stamp_seconds(self._latest_odom_stamp))

    def _publish_opponent(self, opponent, now):
        """The opponent's body as the controller places it now, for the viewer and the recording."""
        if opponent is None:
            return
        cfg = self.config
        marker = Marker()
        marker.header.frame_id = self.get_parameter('path_frame').value
        marker.header.stamp = now.to_msg()
        marker.ns = 'opponent'
        marker.type = Marker.CUBE
        marker.action = Marker.ADD if opponent[3] > 0.5 else Marker.DELETE
        yaw = self._opponent_tracker.route.heading(opponent[:2])
        middle = 0.5 * (cfg.OPPONENT_FRONT - cfg.OPPONENT_REAR)
        marker.pose.position.x = float(opponent[0] + middle * np.cos(yaw))
        marker.pose.position.y = float(opponent[1] + middle * np.sin(yaw))
        marker.pose.position.z = 0.1
        marker.pose.orientation.z, marker.pose.orientation.w = float(np.sin(yaw / 2)), float(np.cos(yaw / 2))
        marker.scale.x = cfg.OPPONENT_FRONT + cfg.OPPONENT_REAR
        marker.scale.y = 2.0 * cfg.OPPONENT_HALF_WIDTH
        marker.scale.z = 0.2
        marker.color.r, marker.color.a = 1.0, 0.8
        marker.text = f'{opponent[2]:.2f} m/s'
        self._opponent_publisher.publish(marker)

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
        self._control_latencies.clear()
        self._control_periods.clear()
        self._last_control_start = None
        self._stats_window_start = None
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
        action, one_side, path_xy, diag = unpack_readback(readback)   # the one readback of the tick
        self._publish_control_result(result, action, path_xy, observation, now)
        self._publish_metrics(observation, control_start, now, one_side, diag)
        self._log_control_stats(control_start)

    def _publish_metrics(self, observation, control_start, now, one_side, diagnostics):
        """Speed tracking, latency, and multi-modal diagnostics of this tick."""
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
            'committed_side': diagnostics['committed_side'],
            'mode_cost_gap': diagnostics['mode_cost_gap'],
            'route_weight': diagnostics['route_weight'],
            'escape_weight': diagnostics['escape_weight'],
            'min_clearance': diagnostics['min_clearance'],
        }, one_side=one_side, mode_switch=diagnostics['mode_switch'], std_reset=diagnostics['std_reset'])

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
            steering_prefix, self._latest_scan_pose, self._opponent_now())

    def _publish_control_result(self, result, action, path_xy, observation, now):
        """Keep the state and grid on the device; publish what was read back."""
        self.control_state = result.state
        self.grid = result.grid
        self._publish_occupancy_grid(observation, now)
        self._publish_opponent(observation.opponent, now)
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
        publish_stamp = self.get_clock().now() if self.config.steering_delay_steps else None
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
