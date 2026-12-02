#!/usr/bin/env python3
"""Scan-once analysis for the three obstacle-entry intervals in the handoff plan."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import jax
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
    jumped = np.linalg.norm(delta[:2]) > 1. or abs(delta[2]) > 1.
    if jumped:
        return None, True  # never interpolate through a localization jump
    fraction = (stamp - previous[0]) / (following[0] - previous[0])
    return (previous[1:] + fraction * delta).astype(np.float32), False


def scan_evidence(scan, spec):
    safe, valid = og.classify_ranges(jnp.asarray(scan.ranges, jnp.float32), scan.range_min, scan.range_max, spec)
    supported = og.supported_returns(safe, valid, spec)
    hit, free = og.project_scan(safe, valid, supported, spec)
    return tuple(np.asarray(a) for a in (safe, valid, supported, hit, free))


def narrow_return_candidates(safe, valid, spec):
    """1--3-beam coherent runs in forward scene; candidates, not labeled hazards."""
    angles = spec.angle_min + np.arange(spec.num_beams) * spec.angle_increment
    candidate = valid & (safe >= .3) & (safe <= 4.) & (np.abs(angles) < np.pi / 3)
    separation = np.sqrt(np.maximum(safe[:-1]**2 + safe[1:]**2 -
                                   2 * safe[:-1] * safe[1:] * np.cos(spec.angle_increment), 0))
    gap = np.minimum(spec.support_max_link,
                     spec.support_base_gap + spec.support_spacing_scale *
                     np.minimum(safe[:-1], safe[1:]) * spec.angle_increment)
    linked = candidate[:-1] & candidate[1:] & (separation <= gap)
    runs, current = [], []
    for index in range(spec.num_beams):
        if current and (not candidate[index] or not linked[index - 1]):
            if len(current) <= 3:
                runs.append(current)
            current = []
        if candidate[index]:
            current.append(index)
    if current and len(current) <= 3:
        runs.append(current)
    return runs


def band_spans(active, safe, supported, spec):
    """Radial span of occupied cells within +/-0.5 m of supported endpoints."""
    radius, beam, in_fov = og._polar(spec.shape, spec.resolution, spec.middle, spec.lidar_pose,
                                    spec.angle_min, spec.angle_increment, spec.num_beams)
    residual = radius - safe[beam]
    selected = active & in_fov & supported[beam] & (np.abs(residual) <= .5)
    low, high = np.full(spec.num_beams, np.inf), np.full(spec.num_beams, -np.inf)
    np.minimum.at(low, beam[selected], residual[selected])
    np.maximum.at(high, beam[selected], residual[selected])
    observed = np.isfinite(low)
    return (high[observed] - low[observed] + spec.resolution).tolist()


@jax.jit
def aligned_probe_history(previous, first_free, pose):
    hold, count = og._aligned_history(previous, pose)
    first, _ = og._aligned_history(replace(previous, remaining_hold_s=first_free), pose)
    return hold, count, first


def disappearance_metrics(previous, grid, first_free, hit, free, time_s, elapsed):
    hold, count, first = (np.asarray(value) for value in
                          aligned_probe_history(previous, jnp.asarray(first_free), grid.pose))
    active = np.asarray(grid.remaining_hold_s) > 0
    cleared = (hold > elapsed) & free & ~hit & (count + 1 >= grid.spec.clear_scans) & ~active
    expired = (hold > 0) & (hold <= elapsed) & ~active
    delay = (time_s - first)[cleared & (first > 0)].tolist()
    timeout_age = (grid.spec.obstacle_hold_s - hold + elapsed)[expired].tolist()
    new_count = np.asarray(grid.clear_count)
    next_first = np.where(new_count == 1, time_s, np.where(new_count > 1, first, 0)).astype(np.float32)
    return next_first, dict(cleared_cells=int(cleared.sum()), expired_cells=int(expired.sum()),
                           clearing_delays_s=delay, timeout_ages_s=timeout_age)


def frame_metrics(scan, grid, time_s):
    safe, valid, supported, hit, free = scan_evidence(scan, grid.spec)
    active = np.asarray(grid.remaining_hold_s) > 0
    candidates = narrow_return_candidates(safe, valid, grid.spec)
    angles = grid.spec.angle_min + np.arange(grid.spec.num_beams) * grid.spec.angle_increment
    forward, left = safe * np.cos(angles), safe * np.sin(angles)
    # This ROI is a reproducible diagnostic, not an object identity annotation.
    corridor = valid & (forward >= .3) & (forward <= 3.) & (np.abs(left) < .4)
    return dict(time_s=time_s, occupied_cells=int(active.sum()),
                current_hit_cells=int(hit.sum()), retained_without_current_hit=int((active & ~hit).sum()),
                raw_corridor_beams=int(corridor.sum()), supported_corridor_beams=int((corridor & supported).sum()),
                narrow_candidates=len(candidates),
                fully_rejected_candidates=sum(not supported[run].any() for run in candidates),
                candidate_ranges_m=[float(np.min(safe[run])) for run in candidates if not supported[run].any()],
                band_spans_m=band_spans(active, safe, supported, grid.spec),
                current_scan_band_spans_m=band_spans(hit, safe, supported, grid.spec),
                first_hit_missing_cells=int((hit & ~active).sum()))


def summarize(rows):
    spans = [span for row in rows for span in row['band_spans_m']]
    current_spans = [v for row in rows for v in row['current_scan_band_spans_m']]
    clearing = [v for row in rows for v in row.get('clearing_delays_s', [])]
    expiry = [v for row in rows for v in row.get('timeout_ages_s', [])]
    def percentiles(values):
        return [float(v) for v in np.percentile(values, [50, 95, 100])] if values else []
    def first(key):
        return next((row['time_s'] for row in rows if row[key]), None)
    return dict(scans=len(rows),
                positively_cleared_cell_observations=sum(r.get('cleared_cells', 0) for r in rows),
                expired_cell_observations=sum(r.get('expired_cells', 0) for r in rows),
                clearing_delay_from_first_free_median_p95_max_s=percentiles(clearing),
                expiry_age_since_last_hit_median_p95_max_s=percentiles(expiry),
                current_scan_band_median_p95_max_m=percentiles(current_spans), first_raw_corridor_s=first('raw_corridor_beams'),
                first_supported_corridor_s=first('supported_corridor_beams'),
                first_occupied_anywhere_s=first('occupied_cells'),
                occupied_min_max=[min(r['occupied_cells'] for r in rows), max(r['occupied_cells'] for r in rows)] if rows else [],
                retained_without_current_hit_mean=float(np.mean([r['retained_without_current_hit'] for r in rows])) if rows else None,
                narrow_candidate_observations=sum(r['narrow_candidates'] for r in rows),
                fully_rejected_candidate_observations=sum(r['fully_rejected_candidates'] for r in rows),
                rejected_candidate_ranges_m=[v for r in rows for v in r['candidate_ranges_m']],
                band_span_median_p95_max_m=[float(np.median(spans)), float(np.percentile(spans, 95)), float(max(spans))] if spans else [],
                supported_hit_cells_missing=sum(r['first_hit_missing_cells'] for r in rows))


def save_snapshot(directory, event, support, scan, grid, time_s):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    safe, valid, supported, _, _ = scan_evidence(scan, grid.spec)
    angles = grid.spec.angle_min + np.arange(grid.spec.num_beams) * grid.spec.angle_increment
    fig, axis = plt.subplots(figsize=(6, 9))
    extent = [-grid.spec.middle[0], grid.spec.width - grid.spec.middle[0],
              -grid.spec.middle[1], grid.spec.height - grid.spec.middle[1]]
    axis.imshow(np.asarray(grid.remaining_hold_s) > 0, origin='lower', extent=extent,
                cmap='Greys', vmin=0, vmax=1, alpha=.6)
    for mask, color, label in [(valid & supported, 'green', 'supported endpoint'),
                               (valid & ~supported, 'red', 'unsupported endpoint')]:
        axis.scatter((safe * np.sin(angles))[mask], (safe * np.cos(angles))[mask], s=5, c=color, label=label)
    axis.set(xlim=(-1.5, 1.5), ylim=(-1, 6), xlabel='left [m]', ylabel='forward [m]',
             title=f'{time_s:.3f} s from bag start; support={support}')
    axis.legend(loc='upper right'); fig.tight_layout()
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f'event-{event:.2f}-support-{support}.png', dpi=150)
    plt.close(fig)


def replay(args, scans, poses, origin, support):
    grid, geometry, last_stamp, reset = None, None, None, False
    rows = {event: [] for event in args.events}
    snapshots = {}
    skipped_pose = duplicate = 0
    first_free = None
    for sequence, (scan, received) in enumerate(scans):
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
                            angle_max=float(scan.angle_min + (len(scan.ranges) - 1) * scan.angle_increment),
                            spatial_support_enabled=support)
            grid = og.OccupancyGrid.create(**settings); geometry = layout; reset = True
        elapsed = 0. if last_stamp is None else (stamp - last_stamp) * 1e-9
        previous = grid
        if reset:
            first_free = None
        grid = grid.from_scan(np.asarray(scan.ranges, np.float32), np.float32(scan.range_max),
            range_min=np.float32(scan.range_min), pose=pose, scan_id=np.int32(sequence),
            age_s=np.float32(0.), elapsed_s=np.float32(elapsed), reset=np.bool_(reset))
        reset = False; last_stamp = stamp
        time_s = (stamp - origin) * 1e-9
        selected = [event for event in args.events if event - args.before <= time_s <= event + args.after]
        if selected:
            metrics = frame_metrics(scan, grid, time_s)
            if first_free is not None:
                _, _, _, hit, free = scan_evidence(scan, grid.spec)
                first_free, disappearance = disappearance_metrics(previous, grid, first_free, hit, free, time_s, elapsed)
                metrics.update(disappearance)
            else:
                first_free = np.where(np.asarray(grid.clear_count) == 1, time_s, 0).astype(np.float32)
            for event in selected:
                rows[event].append(metrics)
                if event not in snapshots or abs(time_s - event) < abs(snapshots[event][0] - event):
                    snapshots[event] = (time_s, scan, grid)
        else:
            first_free = None
    if args.plots:
        for event, (time_s, scan, grid) in snapshots.items():
            save_snapshot(args.plots, event, support, scan, grid, time_s)
    return dict(support=support, skipped_unbracketed_or_jump_pose=skipped_pose,
                duplicate_or_older_scans=duplicate,
                intervals={str(event): summarize(values) for event, values in rows.items()})


def controlled_disappearance(settings):
    """Measure policy with controlled rays; not disappearance ground truth from bag."""
    settings = dict(settings, num_beams=811, angle_min=-3*np.pi/4, angle_max=3*np.pi/4)
    grid = og.OccupancyGrid.create(**settings)
    rays = jnp.full(811, 1., jnp.float32)
    grid = grid.from_scan(rays, 100., scan_id=1)
    cohort = np.asarray(grid.remaining_hold_s) > 0
    free_times = [(index + 1) / 15 for index in range(grid.spec.clear_scans)]
    counts = []
    for sequence in range(2, grid.spec.clear_scans + 2):
        grid = grid.from_scan(rays * 3, 100., scan_id=sequence, elapsed_s=1/15)
        counts.append(int((np.asarray(grid.remaining_hold_s)[cohort] > 0).sum()))
    held = og.OccupancyGrid.create(**settings).from_scan(rays, 100., scan_id=1)
    lifetime = held.spec.obstacle_hold_s
    epsilon = min(.001, lifetime * .01)
    tick_times = [lifetime / 3, lifetime * 2 / 3, lifetime - epsilon, lifetime + epsilon]
    samples = []
    previous = 0.
    for tick in tick_times:
        held = held.from_scan(rays, 100., scan_id=1, elapsed_s=tick - previous)
        samples.append(int((np.asarray(held.remaining_hold_s)[cohort] > 0).sum()))
        previous = tick
    # Endpoints last observed as hits must expire to UNKNOWN, never measured FREE.
    categories = np.unique(np.asarray(held.cells)[cohort]).tolist()
    return dict(cohort_cells=int(cohort.sum()), remaining_after_each_distinct_free_scan=counts,
                free_scan_times_after_hit_s=free_times,
                required_positive_clearing_delay_from_first_free_s=free_times[-1] - free_times[0],
                duplicate_tick_cumulative_times_s=tick_times,
                remaining_after_duplicate_ticks=samples, expired_categories=categories,
                note='Synthetic 15 Hz positive-free sequence and cached-scan timeout; not physical bag labels.')


def controlled_thin_hazards(settings):
    """Ideal circular poles at beam/grid phases; exposes filtering and projection misses."""
    settings = dict(settings, num_beams=811, angle_min=-3*np.pi/4, angle_max=3*np.pi/4)
    base = og.OccupancyGrid.create(**settings)
    spec = base.spec
    angles = spec.angle_min + np.arange(spec.num_beams) * spec.angle_increment
    cell_range, beam, in_fov = og._polar(spec.shape, spec.resolution, spec.middle, spec.lidar_pose,
                                        spec.angle_min, spec.angle_increment, spec.num_beams)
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
        raw = in_fov & pole[beam] & (np.abs(cell_range - ranges[beam]) < spec.resolution)
        row = dict(diameter_m=diameter, center_distance_m=float(center), beam_phase=phase,
                   lateral_shift_m=lateral, forward_shift_m=shift,
                   pole_return_beams=int(pole.sum()), projected_pole_cells=int(raw.sum()))
        for support in [True, False]:
            grid = replace(base, spec=replace(spec, spatial_support_enabled=support))
            updated = grid.from_scan(ranges, 100., scan_id=1)
            row['occupied_pole_cells_support_' + str(support).lower()] = int((np.asarray(updated.remaining_hold_s)[raw] > 0).sum())
        results.append(row)
    return dict(model='ideal circular pole, background 10 m, no sensor noise; not bag annotations',
                cases=results,
                filtering_misses=sum(r['projected_pole_cells'] > 0 and r['occupied_pole_cells_support_true'] == 0 for r in results),
                projection_misses=sum(r['pole_return_beams'] > 0 and r['projected_pole_cells'] == 0 for r in results))


def main():
    args = arguments()
    scans, poses, origin = read_recording(args)
    offsets = [(received - stamp_ns(scan.header.stamp)) * 1e-6 for scan, received in scans]
    results = [replay(args, scans, poses, origin, support) for support in (True, False)]
    report = dict(bag=str(args.bag.resolve()), config=str(args.config.resolve()),
                  grid_settings=grid_settings(args.config), bag_start_ns=origin,
                  first_scan_header_offset_s=(stamp_ns(scans[0][0].header.stamp) - origin) * 1e-9,
                  receipt_minus_header_ms_median_p95=[float(np.median(offsets)), float(np.percentile(offsets, 95))],
                  interval_halfwidths_s=[args.before, args.after],
                  time_basis='scan acquisition header relative to bag start; all earlier scans integrated as warm history',
                  results=results, disappearance=controlled_disappearance(grid_settings(args.config)),
                  thin_hazards=controlled_thin_hazards(grid_settings(args.config)),
                  limitations=['Scan-once ideal acquisition-age=0 replay; not control/drive timing or physical actuation.',
                               'Bounded interpolated /pf/pose/odom; not latest-pose-at-arrival production approximation.',
                               'Narrow coherent returns are candidates, not annotated legs or thin-object ground truth.',
                               'Band metric is local radial span (+/-0.5 m), not physical wall thickness.',
                               'Unbracketed poses/localization jumps skip scan and reset next history.'])
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
