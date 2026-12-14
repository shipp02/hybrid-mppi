#!/usr/bin/env python3
"""Inspect recorded tracker corner behavior without ROS; artifacts stay outside repo."""
import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
import numpy as np
from scipy.spatial import KDTree
import yaml

from diagnose_kinematic_runs import map_layer

ROOT = Path(__file__).resolve().parents[1]
POSES = ['/fusion/pose/odom', '/pf/pose/odom']
COMMANDS = ['/drive', '/ackermann_cmd', '/teleop']
PATH = '/mppi/selected_paths'


def pose_row(msg):
    p, q = msg.pose.pose.position, msg.pose.pose.orientation
    return p.x, p.y, np.arctan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))


def decode_run(run):
    streams, paths, logs = {}, {}, []
    bag_files = sorted((run/'bag').glob('*.mcap'))
    if not bag_files:
        raise ValueError('No finalized MCAP file; temporary bag requires separate recovery')
    for bag in bag_files:
        with bag.open('rb') as f:
            reader = make_reader(f, decoder_factories=[DecoderFactory()])
            topics = [*POSES, *COMMANDS, '/odom', '/rosout', PATH]
            for _, ch, record, msg in reader.iter_decoded_messages(topics=topics):
                t, topic = record.log_time*1e-9, ch.topic
                if topic == '/rosout':
                    logs.append((t, msg.level, msg.name, msg.msg))
                    continue
                if topic == PATH:
                    for marker in msg.markers:
                        if marker.points:
                            stamp = marker.header.stamp
                            key = stamp.sec+stamp.nanosec*1e-9
                            paths[key] = np.array([(p.x, p.y) for p in marker.points])
                    continue
                if topic in POSES:
                    values = pose_row(msg)
                elif topic in COMMANDS:
                    values = msg.drive.speed, msg.drive.steering_angle
                else:
                    values = (msg.twist.twist.linear.x,)
                streams.setdefault(topic, []).append((t, *values))
    start = min(rows[0][0] for rows in streams.values())
    arrays = {k: np.array(sorted(v)) for k, v in streams.items()}
    for array in arrays.values():
        array[:, 0] -= start
    return arrays, sorted((t-start, xy) for t, xy in paths.items()), [
        (t-start, level, name, text) for t, level, name, text in logs]


def route_coordinates(pose, route):
    _, index = KDTree(route[:, :2]).query(pose[:, 1:3])
    station = np.r_[0., np.cumsum(np.linalg.norm(np.diff(route[:, :2], axis=0), axis=1))]
    delta = pose[:, 1:3]-route[index, :2]
    lateral = delta[:, 1]*np.cos(route[index, 2])-delta[:, 0]*np.sin(route[index, 2])
    return station[index], lateral


def corner_passes(pose, station, apex):
    selected = np.flatnonzero(np.abs(station-apex) < 1.)
    if not len(selected):
        return []
    groups = np.split(selected, np.flatnonzero(np.diff(pose[selected, 0]) > 2.)+1)
    return [float(pose[g[np.argmin(np.abs(station[g]-apex))], 0]) for g in groups]


def stop_events(data, logs):
    """Locate abrupt autonomous stops; retain evidence, not collision labels."""
    drive = data.get('/drive', np.empty((0, 3)))
    wheel = data.get('/odom', np.empty((0, 2)))
    if not len(wheel):
        return []
    drops = np.flatnonzero((drive[1:, 1] == 0.) & (drive[:-1, 1] > 1.)) + 1
    events = []
    for index in drops:
        t = drive[index, 0]
        v = float(np.interp(t, wheel[:, 0], wheel[:, 1]))
        if v <= 1.:
            continue
        after = wheel[(wheel[:, 0] >= t) & (wheel[:, 0] <= t+2.)]
        stopped = after[after[:, 1] < .1]
        end = float(stopped[0, 0]) if len(stopped) else t+2.
        interval = wheel[(wheel[:, 0] >= t) & (wheel[:, 0] <= end)]
        ack = data.get('/ackermann_cmd', np.empty((0, 3)))
        mux_after = ack[(ack[:, 0] >= t) & (ack[:, 0] <= t+.1)]
        events.append(dict(time_s=float(t), wheel_mps=v,
                           mux_first_within_100ms=mux_after[0].tolist() if len(mux_after) else None,
                           prior_speed_command_mps=float(drive[index-1, 1]),
                           prior_steer_rad=float(drive[index-1, 2]),
                           new_steer_rad=float(drive[index, 2]),
                           wheel_distance_until_stop_or_2s_m=float(np.trapezoid(interval[:, 1], interval[:, 0])),
                           nearby_warnings=[dict(time_s=float(lt), message=text)
                                            for lt, level, _, text in logs
                                            if level >= 30 and t-.2 <= lt <= t+.2]))
    return events


def plot_window(run, data, paths, logs, route, layer, window, output, label):
    pose = data[next(k for k in POSES if k in data)]
    station, lateral = route_coordinates(pose, route)
    mask = (pose[:, 0] >= window[0]) & (pose[:, 0] <= window[1])
    fig = plt.figure(figsize=(15, 9), layout='constrained')
    grid = fig.add_gridspec(4, 2)
    ax = fig.add_subplot(grid[:, 0])
    image, extent = layer
    ax.imshow(image, extent=extent, origin='upper', cmap='gray')
    ax.plot(*route[:, :2].T, '--', color='gray', lw=1, label='route')
    selected_paths = [(t, xy) for t, xy in paths if window[0] <= t <= window[1]]
    for i, (t, xy) in enumerate(selected_paths):
        ax.plot(*xy.T, color='tab:blue', alpha=.25, lw=1,
                label='MPPI published paths' if i == 0 else None)
    ax.plot(*pose[mask, 1:3].T, color='tab:orange', lw=2, label='actual odometry')
    if label != 'overview' and mask.any():
        xy = pose[mask, 1:3]
        ax.set_xlim(xy[:, 0].min()-2, xy[:, 0].max()+2)
        ax.set_ylim(xy[:, 1].min()-2, xy[:, 1].max()+2)
    ax.set_aspect('equal')
    ax.legend(fontsize=8)
    axes = [fig.add_subplot(grid[i, 1]) for i in range(4)]
    for topic in COMMANDS:
        if topic not in data:
            continue
        rows = data[topic]
        axes[0].plot(rows[:, 0], rows[:, 1], label=topic, lw=1)
        axes[1].plot(rows[:, 0], rows[:, 2], label=topic, lw=1)
    if '/odom' in data:
        axes[0].plot(*data['/odom'].T, label='wheel speed', lw=1)
    axes[2].plot(pose[:, 0], lateral)
    axes[3].plot(pose[:, 0], station)
    for ax, title in zip(axes, ['speed [m/s]', 'steering command [rad]', 'route lateral error [m]', 'route station [m]']):
        ax.set(xlim=window, ylabel=title)
        ax.grid(alpha=.2)
    for t, _, _, text in logs:
        if window[0] <= t <= window[1] and 'Tracker rejected command:' in text:
            for ax in axes:
                ax.axvline(t, color='purple', alpha=.4, lw=.8)
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    axes[3].set_xlabel('recorder seconds since first analyzed sample')
    fig.suptitle(f'{run.name}: {label}; no acados predicted trajectory recorded')
    fig.savefig(output/f'{run.name}-{label}.png', dpi=130)
    plt.close(fig)


def summarize(run, data, paths, logs, route, apex):
    pose = data[next(k for k in POSES if k in data)]
    station, lateral = route_coordinates(pose, route)
    params = yaml.safe_load((run/'car_config.yaml').read_text())['mppi_node']['ros__parameters']
    launch = yaml.safe_load((run/'launch_args.yaml').read_text())
    keys = ['odom_topic', 'max_speed', 'understeer', 'max_lat_accel', 'grip_margin',
            'steering_delay_s', 'tracker', 'tracker_reference', 'corridor_async',
            'corridor_steer_rate_weight', 'corridor_track_controls', 'corridor_feedback',
            'corridor_fallback_ticks']
    metadata = yaml.safe_load((run/'bag/metadata.yaml').read_text())['rosbag2_bagfile_information']
    recorded_topics = {row['topic_metadata']['name']: row['topic_metadata']['type']
                       for row in metadata['topics_with_message_count']}
    return dict(run=run.name, config={k: params.get(k) for k in keys}, launch=launch,
                duration_s=float(pose[-1, 0]), samples={k: len(v) for k, v in data.items()},
                published_paths=len(paths), recorded_topics=recorded_topics,
                abrupt_moving_stops=stop_events(data, logs),
                corner_pass_times_s=corner_passes(pose, station, apex),
                lateral_abs_p95_m=float(np.quantile(np.abs(lateral), .95)),
                warning_error_counts=dict(Counter(text for _, level, _, text in logs if level >= 30)))


def analyze_run(run, args, route, layer):
    data, paths, logs = decode_run(run)
    summary = summarize(run, data, paths, logs, route, args.apex)
    (args.output/f'{run.name}-logs.txt').write_text('\n'.join(
        f'{t:.3f} [{level}] {name}: {text}' for t, level, name, text in logs)+'\n')
    plot_window(run, data, paths, logs, route, layer, (0., summary['duration_s']), args.output, 'overview')
    for i, t in enumerate(summary['corner_pass_times_s']):
        plot_window(run, data, paths, logs, route, layer, (max(0., t-5), t+3), args.output, f'corner-{i+1}-{t:.1f}s')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--apex', type=float, default=31.)
    parser.add_argument('--waypoints', type=Path, default=ROOT/'mppi/waypoints/levine_real_smooth.csv')
    parser.add_argument('--map', type=Path, default=ROOT.parent/'mppi-lab/levineAmazing.yaml')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    route = np.loadtxt(args.waypoints, delimiter=',', skiprows=1)
    layer = map_layer(args.map)
    summaries = []
    for run in args.runs:
        try:
            summary = analyze_run(run, args, route, layer)
        except (ValueError, OSError) as exc:
            summary = dict(run=run.name, error=str(exc))
        summaries.append(summary)
        print(json.dumps(summary, indent=2), flush=True)
        (args.output/'summary.json').write_text(json.dumps(summaries, indent=2)+'\n')


if __name__ == '__main__':
    main()
