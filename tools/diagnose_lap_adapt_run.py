#!/usr/bin/env python3
"""Inspect lap-adaptation stops from MCAP without ROS; save logs and plots."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mcap_ros2.reader import read_ros2_messages
import numpy as np
import yaml

METRICS = ('route_speed', 'commanded_speed', 'measured_speed', 'compute_ms',
           'period_ms', 'odom_age_ms', 'scan_age_ms', 'fallback_used')
COMMANDS = ('/drive', '/ackermann_cmd', '/teleop')
POSE = '/fusion/pose/odom'


def load_run(run):
    metadata = yaml.safe_load((run / 'bag/metadata.yaml').read_text())
    start = metadata['rosbag2_bagfile_information']['starting_time']['nanoseconds_since_epoch'] * 1e-9
    topics = [*(f'/mppi/metrics/{m}' for m in METRICS), *COMMANDS, POSE, '/scan', '/rosout', '/map']
    rows = {topic: [] for topic in topics}
    logs, grid = [], None
    for path in sorted((run / 'bag').glob('*.mcap')):
        for record in read_ros2_messages(path, topics=topics):
            topic, msg = record.channel.topic, record.ros_msg
            t = record.log_time_ns * 1e-9 - start
            if topic == '/rosout':
                logs.append(f'{t:.3f} [{msg.level}] {msg.name}: {msg.msg}')
                continue
            if topic == '/map':
                grid = msg
                continue
            if topic in COMMANDS:
                stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9 - start
                values = (msg.drive.speed, msg.drive.steering_angle, stamp)
            elif topic == '/scan':
                stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9 - start
                ranges = np.asarray(msg.ranges)
                values = (stamp, np.count_nonzero(np.isfinite(ranges)), len(ranges))
            elif topic == POSE:
                p = msg.pose.pose.position
                values = (p.x, p.y, msg.twist.twist.linear.x)
            else:
                values = (msg.data,)
            rows[topic].append((t, *values))
    return {k: np.asarray(v) for k, v in rows.items() if v}, logs, grid


def plot_run(data, grid, output, window):
    fig, axes = plt.subplots(4, 1, figsize=(15, 11), sharex=True, layout='constrained')
    for topic in COMMANDS:
        a = data[topic]
        axes[0].plot(a[:, 0], a[:, 1], label=topic, lw=0.8)
    for name in ('route_speed', 'measured_speed'):
        a = data[f'/mppi/metrics/{name}']
        axes[0].plot(a[:, 0], a[:, 1], label=name, lw=1)
    for topic in COMMANDS[:2]:
        a = data[topic]
        axes[1].plot(a[:, 0], a[:, 2], label=topic, lw=0.8)
    for name in ('compute_ms', 'period_ms', 'odom_age_ms', 'scan_age_ms'):
        a = data[f'/mppi/metrics/{name}']
        axes[2].plot(a[:, 0], a[:, 1], label=name, lw=0.8)
    a = data['/mppi/metrics/fallback_used']
    axes[3].plot(a[:, 0], a[:, 1], label='fallback_used')
    for ax, label in zip(axes, ('speed [m/s]', 'steering [rad]', 'latency/age [ms]', 'fallback')):
        ax.set_ylabel(label)
        ax.legend(loc='upper right', ncol=3)
        ax.grid(alpha=0.25)
    axes[2].set_ylim(0, 350)
    axes[3].set_ylabel('fallback count')
    axes[-1].set_xlabel('time since bag start [s]')
    if window:
        axes[-1].set_xlim(*window)
    fig.savefig(output / ('traces-zoom.png' if window else 'traces.png'), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 7), layout='constrained')
    if grid is not None:
        info = grid.info
        image = np.asarray(grid.data).reshape(info.height, info.width)
        x, y, r = info.origin.position.x, info.origin.position.y, info.resolution
        ax.imshow(image, origin='lower', extent=(x, x + info.width*r, y, y + info.height*r), cmap='gray_r', vmin=0, vmax=100)
    a = data[POSE]
    if window:
        a = a[(a[:, 0] >= window[0]) & (a[:, 0] <= window[1])]
    points = ax.scatter(a[:, 1], a[:, 2], c=a[:, 3], s=3, vmin=0, vmax=3, cmap='turbo')
    fig.colorbar(points, ax=ax, label='fusion body vx [m/s]')
    commands = data['/drive']
    zeros = (commands[:, 1] == 0) & (commands[:, 2] == 0)
    fast_before = np.r_[False, commands[:-1, 1] > 2.5]
    for t in commands[zeros & fast_before, 0]:
        if window and not window[0] <= t <= window[1]:
            continue
        p = data[POSE][np.argmin(abs(data[POSE][:, 0] - t))]
        ax.plot(p[1], p[2], 'kx', ms=7)
        ax.annotate(f'{t:.2f}s', (p[1], p[2]), xytext=(8, 8), textcoords='offset points', fontsize=8)
    ax.set(xlabel='map x [m]', ylabel='map y [m]', aspect='equal')
    fig.savefig(output / ('trajectory-zoom.png' if window else 'trajectory.png'), dpi=140)
    plt.close(fig)


def summarize(data):
    for name in METRICS:
        values = data[f'/mppi/metrics/{name}'][:, 1]
        values = values[np.isfinite(values)]
        print(f'{name}: min={np.min(values):.3f}, median={np.median(values):.3f}, p95={np.percentile(values, 95):.3f}, max={np.max(values):.3f}')
    for name in ('compute_ms', 'period_ms'):
        a = data[f'/mppi/metrics/{name}']
        values = a[(a[:, 0] > 60) & (a[:, 0] < 450), 1]
        print(f'{name} 60..450s: median={np.median(values):.3f}, '
              f'p95={np.percentile(values, 95):.3f}, over50ms={100*np.mean(values > 50):.1f}%')
    drive = data['/drive']
    slow = drive[:, 1] < 0.4
    edges = np.diff(np.r_[False, slow, False].astype(int))
    for first, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        last = end - 1
        if drive[last, 0] - drive[first, 0] < 0.5:
            continue
        t = drive[first, 0]
        samples = []
        for name in ('route_speed', 'measured_speed', 'fallback_used', 'scan_age_ms'):
            a = data[f'/mppi/metrics/{name}']
            i = np.argmin(abs(a[:, 0] - t))
            samples.append(f'{name}={a[i, 1]:.3f} (dt={a[i, 0]-t:+.2f}s)')
        print(f'low drive {t:.2f}..{drive[last, 0]:.2f}s: ' + ', '.join(samples))


def inspect_stops(data):
    """Compare explicit zero commands against scans and actual mux output."""
    drive = data['/drive']
    scans = data['/scan']
    metrics = data['/mppi/metrics/commanded_speed']
    zero = (drive[:, 1] == 0) & (drive[:, 2] == 0) & (drive[:, 0] > 60)
    print(f'Explicit zero-speed/zero-steer commands after 60s: {zero.sum()}')
    for lo, hi in ((70, 90), (95, 110), (330, 365), (425, 440), (450, 490)):
        print(f'Window {lo}..{hi}s')
        for t in drive[zero & (drive[:, 0] >= lo) & (drive[:, 0] <= hi), 0][::5]:
            i = np.searchsorted(scans[:, 0], t, side='right') - 1
            j = np.argmin(abs(metrics[:, 0] - t))
            pose = data[POSE]
            p = pose[np.argmin(abs(pose[:, 0] - t))]
            ack = data['/ackermann_cmd']
            a = ack[np.argmin(abs(ack[:, 0] - t))]
            print(f' zero t={t:.3f}, scan receive age={(t-scans[i, 0])*1000:.1f}ms, '
                  f'header age={(t-scans[i, 1])*1000:.1f}ms, '
                  f'nearest metric dt={metrics[j, 0]-t:+.3f}s value={metrics[j, 1]:.2f}, '
                  f'pose=({p[1]:.2f},{p[2]:.2f}), vx={p[3]:.2f}, ack={a[1]:.2f}')
    for lo, hi in ((76.9, 78.2), (82.8, 84.3), (99.8, 100.9), (431.8, 434.0)):
        print(f'Drive/metric details {lo}..{hi}s')
        for t, speed, steer, header in drive[(drive[:, 0] >= lo) & (drive[:, 0] <= hi)]:
            metric = metrics[np.argmin(abs(metrics[:, 0] - t))]
            ack = data['/ackermann_cmd']
            ack = ack[np.argmin(abs(ack[:, 0] - t))]
            scan_age = data['/mppi/metrics/scan_age_ms']
            previous = np.searchsorted(scan_age[:, 0], t, side='right') - 1
            previous_drive = np.argmin(abs(drive[:, 0] - metrics[previous, 0]))
            cached_age = scan_age[previous, 1] + (header - drive[previous_drive, 3])*1000
            print(f' t={t:.3f} drive={speed:.3f} steer={steer:.3f} metric={metric[1]:.3f}'
                  f' metric_dt={metric[0]-t:+.3f} ack={ack[1]:.3f}'
                  f' cached_scan_age_if_not_refreshed={cached_age:.1f}ms')
    for topic in ('/scan', POSE, '/drive'):
        a = data[topic]
        gaps = np.diff(a[:, 0])
        for i in np.argsort(gaps)[-5:][::-1]:
            print(f'{topic} receive gap {a[i, 0]:.3f}..{a[i+1, 0]:.3f}: {gaps[i]:.3f}s')


def analyze_stop_events(data, output):
    """Reconstruct scan age from last completed tick; actual cache is not recorded."""
    drive = data['/drive']
    metric = data['/mppi/metrics/scan_age_ms']
    scans = data['/scan']
    pose = data[POSE]
    rows = []
    for i in np.flatnonzero((drive[:, 1] == 0) & (drive[:, 2] == 0) & (drive[:, 0] > 60)):
        t, _, _, header = drive[i]
        m = np.searchsorted(metric[:, 0], t, side='right') - 1
        d = np.argmin(abs(drive[:, 0] - metric[m, 0]))
        s = np.searchsorted(scans[:, 0], t, side='right') - 1
        p = np.argmin(abs(pose[:, 0] - t))
        # The matched previous drive must belong to that successful control tick.
        if abs(drive[d, 0] - metric[m, 0]) > 0.1:
            continue
        rows.append(dict(time_s=t, x=pose[p, 1], y=pose[p, 2], vx=pose[p, 3],
                         last_metric_gap_s=t-metric[m, 0],
                         unrefreshed_cache_age_ms=metric[m, 1]+1000*(header-drive[d, 3]),
                         latest_recorded_scan_age_ms=1000*(t-scans[s, 1]),
                         previous_drive=drive[i-1, 1]))
    if not rows:
        print('No explicit stop events available for scan-age reconstruction.')
        return
    with (output / 'stop-events.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    recent = [r for r in rows if r['last_metric_gap_s'] < 0.5]
    stale = [r for r in recent if r['unrefreshed_cache_age_ms'] > 200]
    fresh = [r for r in stale if 0 <= r['latest_recorded_scan_age_ms'] < 200]
    print(f'Zeros within 0.5s of successful tick: {len(recent)}; '
          f'unrefreshed cache >200ms: {len(stale)}; '
          f'also fresh raw scan recorded: {len(fresh)}')
    fig, ax = plt.subplots(figsize=(13, 4), layout='constrained')
    ax.scatter([r['time_s'] for r in recent], [r['unrefreshed_cache_age_ms'] for r in recent],
               label='previous cache extrapolated (not direct cache telemetry)', marker='x')
    ax.scatter([r['time_s'] for r in recent], [r['latest_recorded_scan_age_ms'] for r in recent],
               label='latest raw scan recorded', s=12)
    ax.axhline(200, color='red', ls='--', label='configured freshness limit')
    ax.set(xlabel='time since bag start [s]', ylabel='scan age [ms]', ylim=(0, 550))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.savefig(output / 'stop-scan-ages.png', dpi=140)
    plt.close(fig)
    for r in rows:
        if r['previous_drive'] > 2.5:
            print('High-speed safety-stop candidate: ' + ', '.join(f'{k}={v:.3f}' for k, v in r.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--window', nargs=2, type=float)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data, logs, grid = load_run(args.run)
    (args.output / 'rosout.txt').write_text('\n'.join(logs) + '\n')
    np.savez_compressed(args.output / 'signals.npz', **data)
    summarize(data)
    inspect_stops(data)
    analyze_stop_events(data, args.output)
    plot_run(data, grid, args.output, None)
    if args.window:
        plot_run(data, grid, args.output, args.window)


if __name__ == '__main__':
    main()
