"""Closed-loop comparison of how the tracker aligns an aged MPPI plan with the car."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml

import sim_kinematic_corridor as sim

MODES = {'elapsed': 'shift by plan age (whole steps)',
         'nearest': 'move to car, interpolate (car config)',
         'snap': 'move to nearest planned point'}
TIME, CTE, HEADING, STEER, SPEED, X, Y = range(7)


def load_setup(args):
    params = yaml.safe_load(args.config.read_text())['mppi_node']['ros__parameters']
    base, _, _ = sim.load_config(args.config)
    cfg = replace(base, STEERING_DELAY_S=0.,
                  STEERING_CURVATURE_GAIN=params['steering_curvature_gain'])
    route = np.loadtxt(sim.ROOT/'mppi/waypoints/levine_real_smooth.csv', delimiter=',', skiprows=1)
    route[:, 3] = args.speed
    return cfg, params, route, sim.LaserMap(args.map)


def run_cases(args):
    """Every mode on every delay and seed; the first case builds the solver."""
    cfg, params, route, laser = load_setup(args)
    traces = {}
    generate = args.generate
    for delay in args.delays:
        for seed in args.seeds:
            for mode in MODES:
                options = argparse.Namespace(seed=seed, speed=args.speed, seconds=args.seconds,
                                             solver=args.solver, predict_delay=delay)
                trace, status = sim.experiment(cfg, params, route, laser, options, delay, 10, generate,
                                               history_delay=delay, align=mode)
                generate = False
                traces[delay, seed, mode] = trace, status
                print(f'delay {delay:.2f} seed {seed} {mode}: {status}', flush=True)
    return traces, route


def summarize(traces):
    """Errors are compared over the window all modes survived, so early stops are not rewarded."""
    rows = []
    for (delay, seed, mode), (trace, status) in traces.items():
        common = min(len(traces[delay, seed, other][0]) for other in MODES)
        window = trace[:common]
        rows.append({
            'delay_s': delay, 'seed': seed, 'mode': mode, 'status': status,
            'survived_s': round(float(trace[-1, TIME]), 2),
            'common_window_s': round(float(window[-1, TIME]), 2),
            'rms_cte_m': round(float(np.sqrt(np.mean(window[:, CTE]**2))), 3),
            'peak_cte_m': round(float(np.abs(window[:, CTE]).max()), 3),
            'peak_heading_deg': round(float(np.abs(window[:, HEADING]).max()), 1),
            'rms_steer_step_rad': round(float(np.sqrt(np.mean(np.diff(window[:, STEER])**2))), 4),
            'mean_speed_mps': round(float(window[:, SPEED].mean()), 2),
            'peak_speed_mps': round(float(trace[:, SPEED].max()), 2),
        })
    return rows


def plot_delay(traces, route, delay, seeds, path):
    """One column per seed: trajectory, cross-track error and steering command."""
    fig, axes = plt.subplots(3, len(seeds), figsize=(5*len(seeds), 11), layout='constrained', squeeze=False)
    for column, seed in enumerate(seeds):
        xy, cte, steer = axes[:, column]
        xy.plot(route[:, 0], route[:, 1], color='0.6', linestyle=':', label='route')
        driven = []
        for mode, label in MODES.items():
            trace = traces[delay, seed, mode][0]
            driven.append(trace[:, X:Y+1])
            xy.plot(trace[:, X], trace[:, Y], label=label)
            xy.plot(trace[-1, X], trace[-1, Y], 'kx')
            cte.plot(trace[:, TIME], trace[:, CTE])
            steer.plot(trace[:, TIME], trace[:, STEER])
        points = np.vstack(driven)
        xy.set_xlim(points[:, 0].min()-1, points[:, 0].max()+1)
        xy.set_ylim(points[:, 1].min()-1, points[:, 1].max()+1)
        xy.set_aspect('equal', adjustable='datalim')
        xy.set_title(f'seed {seed} (x marks end of run)')
        cte.set(xlabel='time [s]', ylabel='cross-track [m]')
        steer.set(xlabel='time [s]', ylabel='steer command [rad]')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f'Plant and assumed steering delay {delay:.2f} s')
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_results(traces, route, args):
    args.output.mkdir(parents=True, exist_ok=True)
    rows = summarize(traces)
    with open(args.output/'summary.csv', 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for delay in args.delays:
        plot_delay(traces, route, delay, args.seeds, args.output/f'delay_{int(delay*1000):03d}ms.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path,
                        default=sim.ROOT/'config/car_config_kinematic_async_mpc.yaml')
    parser.add_argument('--map', type=Path, default=sim.ROOT.parent/'mppi-lab/levineAmazing.yaml')
    parser.add_argument('--solver', type=Path, required=True, help='native solver build directory')
    parser.add_argument('--generate', action='store_true', help='build the solver first')
    parser.add_argument('--speed', type=float, default=3., help='route request [m/s]')
    parser.add_argument('--delays', type=float, nargs='+', default=[0., .15])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--seconds', type=float, default=8.)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    traces, route = run_cases(args)
    write_results(traces, route, args)


if __name__ == '__main__':
    main()
