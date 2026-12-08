#!/usr/bin/env python3
"""Plot real-car async MPC bags; no ROS installation required. See --help."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mcap_ros2.reader import read_ros2_messages
import numpy as np
from scipy.spatial import KDTree
import yaml

ROOT = Path(__file__).resolve().parents[1]
PF = '/pf/pose/odom'
ACK = '/ackermann_cmd'
DRIVE = '/drive'
ODOM = '/odom'
ROUTE = '/mppi/metrics/route_speed'


def sample(topic, msg):
    if topic == PF:
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = np.arctan2(2*(q.w*q.z + q.x*q.y), 1-2*(q.y*q.y + q.z*q.z))
        return p.x, p.y, yaw
    if topic in (ACK, DRIVE):
        return msg.drive.speed, msg.drive.steering_angle
    if topic == ODOM:
        return (msg.twist.twist.linear.x,)
    if topic == ROUTE:
        return (msg.data,)
    if 'Tracker rejected command:' in msg.msg:
        return (int('non-positive radius' in msg.msg),)
    return None


def load_run(directory):
    widths = {PF: 4, ACK: 3, DRIVE: 3, ODOM: 2, ROUTE: 2, '/rosout': 2}
    rows = {k: [] for k in widths}
    for path in sorted((directory/'bag').glob('*.mcap')):
        for record in read_ros2_messages(path, topics=list(rows)):
            topic = record.channel.topic
            values = sample(topic, record.ros_msg)
            if values is not None:
                rows[topic].append((record.log_time_ns * 1e-9, *values))
    start = min(row[0] for stream in rows.values() for row in stream)
    data = {k: np.array(sorted(v)).reshape(-1, widths[k]) for k, v in rows.items()}
    for stream in data.values():
        stream[:, 0] -= start
    return data


def map_layer(path):
    cfg = yaml.safe_load(path.read_text())
    x, y, theta = cfg['origin']
    if theta != 0:
        raise ValueError('Map display requires axis-aligned map')
    image = plt.imread(path.parent/cfg['image'])
    h, w = np.array(image.shape[:2])*cfg['resolution']
    return image, [x, x+w, y, y+h]


def route_errors(pose, route):
    _, idx = KDTree(route[:, :2]).query(pose[:, 1:3])
    yaw = route[idx, 2]
    dx, dy = (pose[:, 1:3] - route[idx, :2]).T
    return dy*np.cos(yaw)-dx*np.sin(yaw), np.angle(np.exp(1j*(pose[:, 3]-yaw)))


def plot_map(ax, layer, route, pose):
    image, extent = layer
    ax.imshow(image, extent=extent, origin='upper', cmap='gray')
    ax.plot(*route[:, :2].T, '--', lw=1, label='waypoints')
    ax.scatter(*pose[:, 1:3].T, s=2, color='tab:orange', label='PF pose')
    ax.set(xlabel='map x [m]', ylabel='map y [m]', aspect='equal')
    ax.legend()


def plot_traces(axes, data, route, window):
    speed, steer, lateral, heading = axes
    for topic in [DRIVE, ACK, ODOM, ROUTE]:
        t, v = data[topic][:, :2].T
        speed.plot(t, v, label=topic, lw=1)
    for topic in [DRIVE, ACK]:
        t, _, delta = data[topic].T
        steer.step(t, delta, where='post', label=topic, lw=1)
    pose = data[PF]
    cte, angle = route_errors(pose, route)
    lateral.plot(pose[:, 0], cte, lw=1)
    heading.plot(pose[:, 0], np.rad2deg(angle), lw=1)
    for t, invalid_radius in data['/rosout']:
        steer.axvline(t, color='red' if invalid_radius else 'purple', alpha=0.3)
    for ax, label in zip(axes, ['speed [m/s]', 'steer cmd [rad]', 'cross-track [m]', 'heading error [°]']):
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
    speed.legend(ncol=2, fontsize=8)
    steer.legend(fontsize=8)
    heading.set_xlabel('recorder time since first analysis sample [s]')
    if window:
        heading.set_xlim(*window)


def save_figure(directory, data, route, layer, output, window=None):
    fig = plt.figure(figsize=(15, 8), layout='constrained')
    grid = fig.add_gridspec(4, 2, width_ratios=[1, 1.6])
    plot_map(fig.add_subplot(grid[:, 0]), layer, route, data[PF])
    axes = [fig.add_subplot(grid[0, 1])]
    axes.extend(fig.add_subplot(grid[i, 1], sharex=axes[0]) for i in range(1, 4))
    plot_traces(axes, data, route, window)
    fig.suptitle(directory.name + ' | red: invalid corridor, purple: other tracker rejection')
    suffix = '-zoom' if window else ''
    fig.savefig(output/f'{directory.name}{suffix}.png', dpi=130)
    plt.close(fig)


def finite_max(values):
    return float(np.max(values)) if len(values) else None


def analyze(directory, route, layer, output, window):
    data = load_run(directory)
    save_figure(directory, data, route, layer, output)
    if window:
        save_figure(directory, data, route, layer, output, window)
    errors = data['/rosout']
    return dict(run=directory.name, speed_cap=yaml.safe_load((directory/'launch_args.yaml').read_text())['max_speed'],
                peak_wheel_mps=finite_max(data[ODOM][:, 1]), peak_drive_mps=finite_max(data[DRIVE][:, 1]),
                peak_route_mps=finite_max(data[ROUTE][:, 1]), radius_warnings=int(sum(errors[:, 1])),
                other_rejections=int(len(errors)-sum(errors[:, 1])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--logs', type=Path, default=ROOT.parent/'run-logs')
    parser.add_argument('--pattern', default='*kinematic_async_mpc*')
    parser.add_argument('--map', type=Path, default=ROOT.parent/'mppi-lab/levineAmazing.yaml')
    parser.add_argument('--waypoints', type=Path, default=ROOT/'mppi/waypoints/levine_real_smooth.csv')
    parser.add_argument('--window', type=float, nargs=2, metavar=('START', 'END'), help='additional time zoom [s]')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    runs = sorted(args.logs.glob(args.pattern))
    if not runs:
        parser.error('no matching run directories')
    route = np.loadtxt(args.waypoints, delimiter=',', skiprows=1)
    layer = map_layer(args.map)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = [analyze(run, route, layer, args.output, args.window) for run in runs]
    with (args.output/'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
