#!/usr/bin/env python3
"""Multi-lap closed-loop test of lap_adapter using sim_kinematic_corridor."""
import argparse
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(ROOT / 'mppi' / 'scripts'))

from acados_tracker import AcadosTracker  # noqa: E402
from lap_adapter import LapAdapter, LapAdapterConfig, MapDistanceField  # noqa: E402
from sim_kinematic_corridor import (  # noqa: E402
    PERIOD,
    CommandPredictor,
    LaserMap,
    Planner,
    Plant,
    RouteTracker,
    c,
    load_config,
    tracked_command,
)


def run_multi_lap(args):
    params = yaml.safe_load(args.config.read_text())['mppi_node']['ros__parameters']
    base, _, _ = load_config(args.config)
    cfg = replace(
        base,
        MAX_SPEED=args.max_speed,
        STEERING_CURVATURE_GAIN=params.get('steering_curvature_gain', 1.0),
    )
    raw_route = np.loadtxt(ROOT / 'mppi/waypoints/levine_real_smooth.csv', delimiter=',', skiprows=1)
    laser = LaserMap(args.map)
    map_field = MapDistanceField.from_occupied(laser.occupied, laser.res, (*laser.origin, 0.0))

    adapt_cfg = LapAdapterConfig(
        enabled=True,
        auto_update=True,
        adapt_geometry=not args.speed_only,
        adapt_speed=True,
        initial_alat=args.initial_alat,
        max_alat=args.max_alat,
        alat_step_up=args.alat_step_up,
        alat_step_down=args.alat_step_down,
        max_lateral_error=0.30,
        min_clearance=0.18,
        max_steer_fraction=0.90,
        geometry_step_max=args.geom_step_max,
        geometry_wall_margin=0.30,
    )
    target_max = cfg.MAX_SPEED - 0.5 if args.target_max_speed is None else args.target_max_speed
    adapter = LapAdapter(
        raw_route,
        adapt_cfg,
        max_speed=min(cfg.MAX_SPEED, target_max),
        min_speed=cfg.MIN_SPEED,
        max_accel=cfg.MAX_ACCEL,
        min_accel=cfg.MIN_ACCEL,
    )
    adapter.set_map_field(map_field)

    plant = Plant(cfg, args.delay)
    planner = Planner(cfg, params, adapter.current_waypoints, laser, args.seed)
    predictor = CommandPredictor(cfg, args.delay)
    tracker_cls = RouteTracker if args.route_cost else AcadosTracker
    tracker = tracker_cls(
        replace(cfg, CORRIDOR_STEER_RATE_WEIGHT=args.weight),
        max_steer_rate=params.get('tracker_max_steer_rate', float(np.pi)),
        export_directory=args.solver,
        generate=args.generate,
    )

    previous = np.zeros(2)
    dt_cmd = PERIOD - 0.014
    max_steer = max(abs(cfg.MIN_STEER), abs(cfg.MAX_STEER))
    max_ticks = int(args.max_seconds / PERIOD)

    lap_traces = {1: []}
    lap_courses = {1: adapter.current_waypoints.copy()}
    summaries = []
    min_wall_clearance = np.inf
    emergency_count = 0

    for tick in range(max_ticks):
        t = tick * PERIOD
        pose = plant.observe()
        wall_clr = float(map_field.clearance_at(pose[:2])[0])
        min_wall_clearance = min(min_wall_clearance, wall_clr)
        if wall_clr <= 0.05:
            print(f'COLLISION at t={t:.2f}s pose={pose[:2]} wall_clr={wall_clr:.3f}m', flush=True)
            break

        predicted = (
            predictor.forecast(pose, previous, t)
            if args.forecast
            else c.compensate_delay(pose, previous, cfg)
        )
        snapshot = planner.latest(tick, pose, predicted)
        emergency = False
        min_corridor_clr = np.inf
        if snapshot is not None:
            min_corridor_clr = float(snapshot[1][2][1][0])
            try:
                previous = tracked_command(
                    tracker, snapshot, tick, predicted, previous, dt_cmd, planner.course,
                )
            except (ValueError, RuntimeError) as exc:
                print(f'Tracker rejection at t={t:.2f}s: {exc}', flush=True)
                previous = np.array([-3.0, previous[1]])
                emergency = True
                emergency_count += 1

        lap_idx = adapter.lap_count + 1
        lap_traces.setdefault(lap_idx, []).append((t, pose[0], pose[1], pose[3], previous[1], wall_clr))

        proposal = adapter.record_step(
            t, pose[:2], pose[3], previous[1], max_steer,
            min_clearance=min(wall_clr, min_corridor_clr),
            emergency=emergency,
        )
        if proposal is not None:
            s = proposal.summary
            summaries.append(s)
            planner.course = c.make_course(adapter.current_waypoints)
            print(
                f'Lap {s.lap_index}: time={s.lap_time_s:.2f}s, clean={s.clean_bins}/{s.visited_bins}, '
                f'struggle={s.struggling_bins}, max_cte={s.max_lateral_error:.3f}m, '
                f'min_clr={s.min_clearance:.3f}m, next_v_mean={np.mean(adapter.current_waypoints[:, 3]):.2f}m/s, '
                f'next_v_max={np.max(adapter.current_waypoints[:, 3]):.2f}m/s, '
                f'alat_mean={np.mean(adapter.current_alat):.2f}',
                flush=True,
            )
            if s.lap_index >= args.laps:
                break
            lap_courses[s.lap_index + 1] = adapter.current_waypoints.copy()
            lap_traces[s.lap_index + 1] = []

        plant.advance(t, previous, dt_cmd)

    _save_plot(args.output, laser, raw_route, lap_courses, lap_traces, summaries)
    print(f'Finished {len(summaries)} laps; min_wall_clearance={min_wall_clearance:.3f}m, emergencies={emergency_count}')
    return summaries


def _save_plot(output, laser, raw_route, lap_courses, lap_traces, summaries):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout='constrained')
    ax_map, ax_spd, ax_lap = axes

    h, w = laser.occupied.shape
    extent = [
        laser.origin[0], laser.origin[0] + w * laser.res,
        laser.origin[1], laser.origin[1] + h * laser.res,
    ]
    ax_map.imshow(laser.occupied, origin='lower', extent=extent, cmap='gray_r', alpha=0.35)
    ax_map.plot(raw_route[:, 0], raw_route[:, 1], 'k--', lw=1.0, label='initial CSV')
    for lap_idx, wp in sorted(lap_courses.items()):
        ax_map.plot(wp[:, 0], wp[:, 1], lw=1.5, label=f'Lap {lap_idx} course')
        ax_spd.plot(wp[:, 3], lw=1.5, label=f'Lap {lap_idx} target v')
    ax_map.set_aspect('equal')
    ax_map.set_title('Adapted Raceline on Levine')
    ax_map.legend(fontsize=8)

    ax_spd.set_xlabel('Waypoint index')
    ax_spd.set_ylabel('Target speed [m/s]')
    ax_spd.set_title('Speed Profile Evolution')
    ax_spd.legend(fontsize=8)

    if summaries:
        laps = [s.lap_index for s in summaries]
        times = [s.lap_time_s for s in summaries]
        ax_lap.plot(laps, times, 'o-')
        ax_lap.set_xticks(laps)
    ax_lap.set_xlabel('Lap')
    ax_lap.set_ylabel('Lap time [s]')
    ax_lap.set_title('Lap Time Progression')

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path,
                        default=ROOT / 'config/car_config_kinematic_async_mpc.yaml')
    parser.add_argument('--map', type=Path,
                        default=ROOT.parent / 'mppi-lab/levineAmazing.yaml')
    parser.add_argument('--solver', type=Path, default=Path('/tmp/lap_adapt_solver'))
    parser.add_argument('--generate', action='store_true')
    parser.add_argument('--laps', type=int, default=4)
    parser.add_argument('--max-seconds', type=float, default=140.0)
    parser.add_argument('--max-speed', type=float, default=3.5)
    parser.add_argument('--target-max-speed', type=float, default=None)
    parser.add_argument('--initial-alat', type=float, default=2.0)
    parser.add_argument('--max-alat', type=float, default=5.5)
    parser.add_argument('--alat-step-up', type=float, default=0.6)
    parser.add_argument('--alat-step-down', type=float, default=0.8)
    parser.add_argument('--geom-step-max', type=float, default=0.08)
    parser.add_argument('--delay', type=float, default=0.08)
    parser.add_argument('--weight', type=float, default=10.0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--speed-only', action='store_true')
    parser.add_argument('--route-cost', action='store_true')
    parser.add_argument('--forecast', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('/tmp/lap_adapt_sim.png'))
    run_multi_lap(parser.parse_args())
