#!/usr/bin/env python3
"""Scan-once replay & diagnostic analysis for the world-aligned leaky occupancy grid."""
import argparse
import json
from pathlib import Path
import sys

import jax.numpy as jnp
import numpy as np
from rosbags.highlevel import AnyReader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'mppi/scripts'))
import occupancy_grid as og
from scan_cache import stamp_ns, validate_scan
from benchmark_obstacle_grid import grid_settings


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag', type=Path)
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1] / 'config/car_config.yaml')
    parser.add_argument('--events', nargs='+', type=float, default=[168.14, 176.27, 187.27])
    parser.add_argument('--before', type=float, default=1.)
    parser.add_argument('--after', type=float, default=1.)
    parser.add_argument('--pose-topic', default='/pf/pose/odom')
    parser.add_argument('--max-pose-gap', type=float, default=.20)
    parser.add_argument('--plots', type=Path, help='Optional diagnostic images; keep outside repository')
    args = parser.parse_args()
    if min(args.before, args.after, args.max_pose_gap) <= 0:
        parser.error('window lengths and max pose gap must be positive')
    return args


def read_recording(args):
    scans, poses = [], []
    with AnyReader([args.bag.resolve()]) as reader:
        origin = reader.start_time
        end = origin + int((max(args.events) + args.after) * 1e9)
        connections = [c for c in reader.connections if c.topic in ('/scan', args.pose_topic)]
        for connection, received, data in reader.messages(connections=connections, stop=end + int(args.max_pose_gap * 1e9)):
            message = reader.deserialize(data, connection.msgtype)
            if connection.topic == '/scan':
                if received <= end:
                    validate_scan(message)
                    scans.append((message, received))
            else:
                p, q = message.pose.pose.position, message.pose.pose.orientation
                yaw = np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                poses.append((stamp_ns(message.header.stamp), p.x, p.y, yaw))
    if not scans or len(poses) < 2:
        raise ValueError('recording needs /scan and timestamped pose messages')
    poses = np.asarray(sorted(poses), dtype=np.float64)
    if np.any(np.diff(poses[:, 0]) <= 0):
        raise ValueError('pose stamps must be unique and increasing')
    return scans, poses, origin


def associate_pose(scan, poses, max_gap):
    stamp = stamp_ns(scan.header.stamp)
    index = int(np.searchsorted(poses[:, 0], stamp))
    if index < len(poses) and poses[index, 0] == stamp:
        return poses[index, 1:].astype(np.float32), False
    if index == 0 or index == len(poses):
        return None, True
    previous, following = poses[index - 1], poses[index]
    if max(stamp - previous[0], following[0] - stamp) * 1e-9 > max_gap:
        return None, True
    delta = following[1:] - previous[1:]
    delta[2] = np.arctan2(np.sin(delta[2]), np.cos(delta[2]))
    if np.linalg.norm(delta[:2]) > 1. or abs(delta[2]) > 1.:
        return None, True
    fraction = (stamp - previous[0]) / (following[0] - previous[0])
    return (previous[1:] + fraction * delta).astype(np.float32), False


def scan_endpoints_world(scan, pose, spec):
    ranges = np.asarray(scan.ranges, dtype=np.float32)
    angles = spec.angle_min + np.arange(spec.num_beams, dtype=np.float32) * spec.angle_increment
    min_r = max(float(scan.range_min), spec.min_hit_range)
    valid = np.isfinite(ranges) & (ranges > 0.) & (ranges >= min_r) & (ranges <= scan.range_max)
    lp = spec.lidar_pose
    c, s = np.cos(pose[2]), np.sin(pose[2])
    sx = pose[0] + c * lp[0] - s * lp[1]
    sy = pose[1] + s * lp[0] + c * lp[1]
    theta = pose[2] + lp[2] + angles
    hx = sx + np.where(valid, ranges, 0.) * np.cos(theta)
    hy = sy + np.where(valid, ranges, 0.) * np.sin(theta)
    return valid, ranges, angles, hx, hy


def band_spans(active, origin_m, hx, hy, valid, pose, spec):
    """Radial span of active cells within +/-0.5 m of each valid scan endpoint."""
    rows, cols = np.nonzero(active)
    if rows.size == 0 or not valid.any():
        return []
    cx = origin_m[0] + (cols + .5) * spec.resolution
    cy = origin_m[1] + (rows + .5) * spec.resolution
    dx, dy = cx - pose[0], cy - pose[1]
    c_r = np.hypot(dx, dy)
    c_beam = np.rint((np.arctan2(dy, dx) - pose[2] - spec.angle_min) / spec.angle_increment).astype(np.int32)
    in_fov = (c_beam >= 0) & (c_beam < spec.num_beams)
    c_beam = c_beam[in_fov]
    c_r = c_r[in_fov]
    hits = valid[c_beam]
    c_beam, c_r = c_beam[hits], c_r[hits]
    r_hit = np.hypot(hx[c_beam] - pose[0], hy[c_beam] - pose[1])
    residual = c_r - r_hit
    keep = np.abs(residual) <= .5
    if not keep.any():
        return []
    low, high = np.full(spec.num_beams, np.inf), np.full(spec.num_beams, -np.inf)
    np.minimum.at(low, c_beam[keep], residual[keep])
    np.maximum.at(high, c_beam[keep], residual[keep])
    observed = np.isfinite(low)
    return (high[observed] - low[observed] + spec.resolution).tolist()


def frame_metrics(scan, pose, grid, time_s):
    spec = grid.spec
    valid, ranges, angles, hx, hy = scan_endpoints_world(scan, pose, spec)
    origin = np.asarray(grid.origin_m)
    active = np.asarray(grid.occupied)
    col = np.floor((hx - origin[0]) / spec.resolution).astype(np.int32)
    row = np.floor((hy - origin[1]) / spec.resolution).astype(np.int32)
    rows, cols = spec.shape
    inside = valid & (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
    hit_mask = np.zeros(spec.shape, dtype=bool)
    hit_mask[row[inside], col[inside]] = True

    c_r = np.where(valid, ranges, 0.)
    forward, left = c_r * np.cos(angles), c_r * np.sin(angles)
    corridor = valid & (forward >= .3) & (forward <= 3.) & (np.abs(left) < .4)
    return dict(
        time_s=time_s,
        occupied_cells=int(active.sum()),
        current_hit_cells=int(hit_mask.sum()),
        retained_without_current_hit=int((active & ~hit_mask).sum()),
        raw_corridor_beams=int(corridor.sum()),
        band_spans_m=band_spans(active, origin, hx, hy, valid, pose, spec),
        current_scan_band_spans_m=band_spans(hit_mask, origin, hx, hy, valid, pose, spec),
        hit_cells_missing=int((hit_mask & ~active).sum()),
    )


def summarize(rows):
    spans = [span for row in rows for span in row['band_spans_m']]
    current_spans = [v for row in rows for v in row['current_scan_band_spans_m']]
    def percentiles(values):
        return [float(v) for v in np.percentile(values, [50, 95, 100])] if values else []
    def first(key):
        return next((row['time_s'] for row in rows if row[key]), None)
    return dict(
        scans=len(rows),
        current_scan_band_median_p95_max_m=percentiles(current_spans),
        first_raw_corridor_s=first('raw_corridor_beams'),
        first_occupied_anywhere_s=first('occupied_cells'),
        occupied_min_max=[min(r['occupied_cells'] for r in rows), max(r['occupied_cells'] for r in rows)] if rows else [],
        retained_without_current_hit_mean=float(np.mean([r['retained_without_current_hit'] for r in rows])) if rows else None,
        band_span_median_p95_max_m=percentiles(spans),
        hit_cells_missing=sum(r['hit_cells_missing'] for r in rows),
    )


def save_snapshot(directory, event, scan, pose, grid, time_s):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    spec = grid.spec
    valid, _, _, hx, hy = scan_endpoints_world(scan, pose, spec)
    origin = np.asarray(grid.origin_m)
    fig, axis = plt.subplots(figsize=(7, 7))
    extent = [origin[0], origin[0] + spec.width, origin[1], origin[1] + spec.height]
    axis.imshow(np.asarray(grid.occ), origin='lower', extent=extent,
                cmap='Greys', vmin=0, vmax=1, alpha=.7)
    axis.scatter(hx[valid], hy[valid], s=4, c='lime', label='scan endpoints')
    axis.plot(pose[0], pose[1], 'ro', markersize=5, label='car pose')
    axis.set(xlim=(pose[0] - 4.0, pose[0] + 4.0), ylim=(pose[1] - 4.0, pose[1] + 4.0),
             xlabel='world x [m]', ylabel='world y [m]',
             title=f'{time_s:.3f} s from bag start; leaky rolling grid')
    axis.set_aspect('equal')
    axis.legend(loc='upper right')
    fig.tight_layout()
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f'event-{event:.2f}-rolling.png', dpi=150)
    plt.close(fig)


def replay(args, scans, poses, origin):
    grid, geometry, last_stamp, reset = None, None, None, False
    rows = {event: [] for event in args.events}
    snapshots = {}
    skipped_pose = duplicate = 0
    for sequence, (scan, _) in enumerate(scans):
        stamp = stamp_ns(scan.header.stamp)
        if last_stamp is not None and stamp <= last_stamp:
            duplicate += 1
            continue
        pose, invalid = associate_pose(scan, poses, args.max_pose_gap)
        if invalid:
            skipped_pose += 1; reset = True
            continue
        layout = (scan.header.frame_id, len(scan.ranges), scan.angle_min, scan.angle_increment)
        if layout != geometry:
            settings = grid_settings(args.config)
            settings.update(num_beams=len(scan.ranges), angle_min=float(scan.angle_min),
                            angle_max=float(scan.angle_min + (len(scan.ranges) - 1) * scan.angle_increment))
            grid = og.OccupancyGrid.create(**settings); geometry = layout; reset = True
        grid = grid.from_scan(np.asarray(scan.ranges, np.float32), np.float32(scan.range_max),
                              range_min=np.float32(scan.range_min), pose=pose,
                              scan_id=np.int32(sequence), reset=np.bool_(reset))
        reset = False; last_stamp = stamp
        time_s = (stamp - origin) * 1e-9
        selected = [event for event in args.events if event - args.before <= time_s <= event + args.after]
        if selected:
            metrics = frame_metrics(scan, pose, grid, time_s)
            for event in selected:
                rows[event].append(metrics)
                if event not in snapshots or abs(time_s - event) < abs(snapshots[event][0] - event):
                    snapshots[event] = (time_s, scan, pose, grid)
    if args.plots:
        for event, (time_s, scan, pose, grid) in snapshots.items():
            save_snapshot(args.plots, event, scan, pose, grid, time_s)
    return dict(skipped_unbracketed_or_jump_pose=skipped_pose,
                duplicate_or_older_scans=duplicate,
                intervals={str(event): summarize(values) for event, values in rows.items()})


def controlled_disappearance(settings):
    settings = dict(settings, num_beams=811, angle_min=-3*np.pi/4, angle_max=3*np.pi/4)
    grid = og.OccupancyGrid.create(**settings)
    rays = jnp.full(811, 1., jnp.float32)
    single = grid.from_scan(rays, 100., scan_id=1)
    cohort = np.asarray(single.occupied)
    single_cleared = single.from_scan(rays * 3, 100., scan_id=2)

    confirmed = single.from_scan(rays, 100., scan_id=2)
    counts = []
    for sequence in range(3, 8):
        confirmed = confirmed.from_scan(rays * 3, 100., scan_id=sequence)
        counts.append(int(np.asarray(confirmed.occupied)[cohort].sum()))
    return dict(cohort_cells=int(cohort.sum()),
                remaining_after_1_hit_then_miss=int(np.asarray(single_cleared.occupied)[cohort].sum()),
                remaining_after_2_hits_then_misses=counts)


def controlled_thin_hazards(settings):
    settings = dict(settings, num_beams=811, angle_min=-3*np.pi/4, angle_max=3*np.pi/4)
    grid = og.OccupancyGrid.create(**settings)
    spec = grid.spec
    angles = spec.angle_min + np.arange(spec.num_beams) * spec.angle_increment
    from itertools import product
    results = []
    cases = product([.02, .05, .10], [1., 2., 4.], [0., .5],
                    [0., spec.resolution / 2], [0., spec.resolution / 2])
    for diameter, distance, phase, shift, lateral in cases:
        center = np.hypot(distance + shift, lateral)
        angle = np.arctan2(lateral, distance + shift) + phase * spec.angle_increment
        delta = angles - angle
        discriminant = (diameter / 2)**2 - (center * np.sin(delta))**2
        pole = (discriminant >= 0) & (np.cos(delta) > 0)
        ranges = np.where(pole, center * np.cos(delta) - np.sqrt(np.maximum(discriminant, 0)), 10.).astype(np.float32)
        updated = grid.from_scan(ranges, 100., scan_id=1)
        origin = np.asarray(updated.origin_m)
        px = (ranges[pole] * np.cos(angles[pole]) - origin[0]) / spec.resolution
        py = (ranges[pole] * np.sin(angles[pole]) - origin[1]) / spec.resolution
        rows = np.floor(py).astype(int)
        cols = np.floor(px).astype(int)
        occupied_hits = int(np.asarray(updated.occupied)[rows, cols].sum()) if pole.any() else 0
        results.append(dict(diameter_m=diameter, pole_return_beams=int(pole.sum()),
                            occupied_pole_cells=occupied_hits))
    return dict(cases=len(results),
                misses=sum(r['pole_return_beams'] > 0 and r['occupied_pole_cells'] == 0 for r in results))


def main():
    args = arguments()
    scans, poses, origin = read_recording(args)
    results = replay(args, scans, poses, origin)
    report = dict(bag=str(args.bag.resolve()), config=str(args.config.resolve()),
                  grid_settings=grid_settings(args.config),
                  results=results,
                  disappearance=controlled_disappearance(grid_settings(args.config)),
                  thin_hazards=controlled_thin_hazards(grid_settings(args.config)))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
