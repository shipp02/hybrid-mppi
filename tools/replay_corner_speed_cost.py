#!/usr/bin/env python3
"""A/B MPPI on recorded odometry and scan windows (no ROS, tracker, or closed loop)."""
import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
import numpy as np
import yaml

from avoidance_sim import ROOT, c


def replay_config(run):
    params = yaml.safe_load((run / 'car_config.yaml').read_text())['mppi_node']['ros__parameters']
    params.update(yaml.safe_load((run / 'launch_args.yaml').read_text()) or {})
    cfg = c.MPPIConfig(**{
        f.name: c.config_value(name, f.default, params[name])
        for f in c.tunable_config_fields() if (name := c.config_parameter_name(f.name)) in params
    })
    route = np.loadtxt(ROOT / 'mppi' / 'waypoints' / params['track'], delimiter=',', skiprows=1)
    route[:, 3] = np.minimum(route[:, 3], cfg.MAX_SPEED)
    course = c.make_course(route, lat_accel_max=cfg.COURSE_LAT_ACCEL_MAX,
                           max_accel=cfg.MAX_ACCEL, max_decel=-cfg.MIN_ACCEL)
    return c.replace(cfg, STEERING_DELAY_S=0.0), course, params


def pose_state(msg):
    p, q = msg.pose.pose.position, msg.pose.pose.orientation
    yaw = np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
    return np.array([p.x, p.y, yaw, msg.twist.twist.linear.x], dtype=np.float32)


def read_window(bag, odom_topic, start, end):
    poses, scans = [], []
    with bag.open('rb') as file:
        reader = make_reader(file, decoder_factories=[DecoderFactory()])
        t0 = reader.get_summary().statistics.message_start_time
        for _, channel, msg, obj in reader.iter_decoded_messages(
            topics=[odom_topic, '/scan'], starting_at=t0 + int((start - 0.3) * 1e9),
            ending_before=t0 + int((end + 0.1) * 1e9),
        ):
            t = (msg.log_time - t0) / 1e9
            if channel.topic == odom_topic:
                poses.append((t, pose_state(obj)))
            else:
                scans.append((t, obj))
    if not poses or not scans:
        raise ValueError(f'no odometry or scans in {start:g}–{end:g} s')
    return poses, scans


def observations(poses, scans, start, end, step):
    pose_times = np.array([row[0] for row in poses])
    scan_times = np.array([row[0] for row in scans])
    for t in np.arange(start, end + step * 0.01, step):
        i, j = (np.searchsorted(times, t, side='right') - 1 for times in (pose_times, scan_times))
        if min(i, j) < 0 or t - scan_times[j] > 0.2:
            continue
        scan_t, scan = scans[j]
        scan_pose = poses[np.argmin(np.abs(pose_times - scan_t))][1][:3]
        yield t, c.ControlObservation(
            poses[i][1], np.asarray(scan.ranges, dtype=np.float32), np.float32(step),
            np.bool_(False), np.float32(scan.range_max), range_min=np.float32(scan.range_min),
            scan_id=np.int32(j), scan_pose=scan_pose,
        )


def obstacle_grid(cfg, params, scan):
    settings = {key: params['grid_' + key] for key in
                ('width', 'height', 'resolution', 'min_hit_range', 'decay', 'hit_inc', 'occ_threshold')}
    settings = c.og.size_grid_for_horizon(settings, cfg)
    return c.og.OccupancyGrid.create(
        **settings, angle_min=scan.angle_min, angle_max=scan.angle_min + (len(scan.ranges)-1)*scan.angle_increment,
        num_beams=len(scan.ranges), inflation_radius=params['obstacle_inflation'],
        distance_cap=params['obstacle_inflation'] + max(params['clearance_range'], cfg.CORRIDOR_R_MAX),
    )


def closed_polyline_knots(points):
    """Cumulative arc length (N+1,) of the closed polyline through points (N, 2)."""
    chord = np.roll(points, -1, axis=0) - points
    return np.r_[0.0, np.cumsum(np.hypot(*chord.T))]


def route_progress(course, xy):
    """Arc length of the nearest closed-route segment projection for each xy point."""
    points = np.asarray(course.waypoints)[:, :2]
    knots = closed_polyline_knots(points)
    chord = np.roll(points, -1, axis=0) - points
    offset = np.asarray(xy)[:, None, :] - points
    fraction = np.clip(np.sum(offset * chord, axis=-1) / np.sum(chord**2, axis=-1), 0, 1)
    idx = np.sum((offset - fraction[:, :, None] * chord)**2, axis=-1).argmin(axis=-1)
    return knots[idx] + fraction[np.arange(len(idx)), idx] * np.diff(knots)[idx]


def apex_target(course, apex):
    """Position and segment heading of the closed route at arc length apex."""
    points = np.asarray(course.waypoints)[:, :2]
    knots = closed_polyline_knots(points)
    loop = np.vstack((points, points[:1]))
    s = apex % knots[-1]
    xy = np.array([np.interp(s, knots, loop[:, 0]), np.interp(s, knots, loop[:, 1])])
    idx = min(int(np.searchsorted(knots, s, side='right')) - 1, len(points) - 1)
    heading = np.arctan2(*(loop[idx + 1] - loop[idx])[::-1])
    return xy, float(heading)


def apex_metrics(course, states, apex, target):
    s = route_progress(course, states[:, :2])
    crossing = np.flatnonzero((s[:-1] < apex) & (s[1:] >= apex))
    if not len(crossing):
        return np.nan, np.nan, np.nan
    i = crossing[0]
    ratio = (apex - s[i]) / (s[i + 1] - s[i])
    xy, heading = target
    segment = states[i:i+2].copy()
    segment[:, 2] = np.unwrap(segment[:, 2])
    x, y, yaw, speed = segment[0] + ratio * (segment[1] - segment[0])
    yaw_error = np.rad2deg(np.angle(np.exp(1j * (yaw - heading))))
    lateral_error = np.dot([x - xy[0], y - xy[1]], [-np.sin(heading), np.cos(heading)])
    return speed, yaw_error, lateral_error


def peak_lateral_accel(nominal, controls, cfg):
    speed = np.abs(nominal[:, 3])
    mid_speed = 0.5 * (speed[:-1] + speed[1:])
    # Host equivalent of the rollout cost; do not count this in dispatch time.
    a_lat = mid_speed**2 * np.tan(controls[:, 1] + cfg.STEERING_OFFSET)
    return np.max(np.abs(a_lat)) * cfg.STEERING_CURVATURE_GAIN / cfg.WB


def replay(cfg, course, grid, inputs, apex, target, seed):
    state = c.ControllerState(
        jax.random.PRNGKey(seed), jnp.zeros((cfg.H, cfg.NU)),
        jnp.broadcast_to(jnp.array(cfg.U_STD), (cfg.H, cfg.NU)),
    )
    rows = []
    for t, observation in inputs:
        obs, ref = c.prepare_course_tracking(observation, course, cfg)
        start = time.perf_counter()
        result, nominal, _ = c.corridor_control_step(state, obs, ref, grid, cfg, obs.scan_pose)
        controls, nominal = jax.device_get((result.state.U, nominal))
        elapsed = (time.perf_counter() - start) * 1e3
        state, grid = result.state, result.grid
        s = route_progress(course, [observation.x0[:2]])[0]
        speed, yaw_error, lateral_error = apex_metrics(course, nominal, apex, target)
        rows.append((t, s, controls[0, 0], speed, yaw_error, lateral_error,
                     peak_lateral_accel(nominal, controls, cfg), elapsed))
    return np.asarray(rows)


def plot_window(axes, window, outcomes, apex, accel_limit=None):
    for label, rows in outcomes:
        t, _, accel, speed, yaw_error, _, peak, _ = rows.T
        for ax, signal in zip(axes, (speed, yaw_error, accel, peak)):
            ax.plot(t, signal, '.-', label=label)
    axes[0].set(title=f'{window[0]:g}–{window[1]:g} s', ylabel=f'Speed at s={apex:g} m (m/s)', ylim=(0, None))
    axes[1].set_ylabel('Heading error at apex (°)')
    axes[1].axhline(0, color='0.5', lw=0.75)
    axes[2].set_ylabel('First planned accel (m/s²)')
    axes[3].set(xlabel='Bag time (s)', ylabel='Peak predicted |a_lat| (m/s²)')
    if accel_limit is not None:
        axes[3].axhline(accel_limit, color='0.5', ls='--', lw=0.75)
    axes[0].legend()
    for ax in axes:
        ax.grid(alpha=0.25)


def summarize(label, rows, apex, accel_limit):
    _, s, _, speed, yaw, lateral, peak, elapsed = rows.T
    approach = (s >= apex - 4.0) & (s <= apex - 1.0)
    crossing = approach & np.isfinite(speed)
    stats = (f'apex speed {np.median(speed[crossing]):.2f} m/s, '
             f'heading error {np.median(yaw[crossing]):+.1f}° signed / '
             f'{np.median(np.abs(yaw[crossing])):.1f}° absolute, '
             f'cross-track error {np.median(lateral[crossing]):+.2f} m'
             if crossing.any() else 'apex not reached')
    print(f'{label}: {len(rows)} steps; approach medians: {stats} '
          f'({crossing.sum()}/{approach.sum()} approach plans reach apex); '
          f'peak |a_lat| median/max {np.median(peak):.2f}/{np.max(peak):.2f} m/s²; '
          f'{np.sum(peak > accel_limit)}/{len(peak)} plans exceed {accel_limit:g} m/s²; '
          f'median CPU dispatch after first step {np.median(elapsed[1:]):.1f} ms', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--window', type=float, nargs=2, action='append', required=True, metavar=('START', 'END'))
    parser.add_argument('--apex', type=float, default=31.)
    parser.add_argument('--step', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--lat-accel-weight', type=float,
                        help='Compare original speed cost with and without this lateral-accel hinge weight')
    parser.add_argument('--lat-accel-limit', type=float, default=2.2)
    parser.add_argument('--plot', type=Path, required=True)
    args = parser.parse_args()
    cfg, course, params = replay_config(args.run)
    standard = c.replace(cfg, ASYMMETRIC_SPEED_COST=False)
    if args.lat_accel_weight is None:
        variants = [('symmetric', standard), ('asymmetric', c.replace(standard, ASYMMETRIC_SPEED_COST=True))]
    else:
        standard = c.replace(standard, LAT_ACCEL_MAX=args.lat_accel_limit, LAT_ACCEL_HINGE_WEIGHT=0.0)
        variants = [('hinge off', standard), (f'hinge weight {args.lat_accel_weight:g}',
                    c.replace(standard, LAT_ACCEL_HINGE_WEIGHT=args.lat_accel_weight))]
    bag = args.run / 'bag' / 'bag_0.mcap'
    target = apex_target(course, args.apex)
    fig, axes = plt.subplots(4, len(args.window), figsize=(5.5 * len(args.window), 9),
                             squeeze=False, layout='constrained')
    for column, window in enumerate(args.window):
        print(f'Window {window[0]:g}–{window[1]:g} s', flush=True)
        poses, scans = read_window(bag, params['odom_topic'], *window)
        inputs = list(observations(poses, scans, *window, args.step))
        grid = obstacle_grid(cfg, params, scans[0][1])
        outcomes = []
        for label, variant in variants:
            rows = replay(variant, course, grid, inputs, args.apex, target, args.seed)
            summarize(label, rows, args.apex, args.lat_accel_limit)
            outcomes.append((label, rows))
        plot_window(axes[:, column], window, outcomes, args.apex,
                    args.lat_accel_limit if args.lat_accel_weight is not None else None)
    fig.savefig(args.plot, dpi=140)


if __name__ == '__main__':
    main()
