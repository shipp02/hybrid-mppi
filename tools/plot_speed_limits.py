"""Compare gym speed runs on the approach to the first corner: braking, turning and path."""
import argparse
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import sim_kinematic_corridor as sim
from gym_speed_sweep import COL

WHEELBASE = 0.33


def turn_ratio(trace):
    """Measured yaw rate over what the applied steering would give without tire slip."""
    speed, steer = trace[:, COL['speed']], trace[:, COL['steer_applied']]
    expected = speed*np.tan(steer)/WHEELBASE
    turning = (np.abs(expected) > 0.5) & (speed > 1.)
    return np.where(turning, trace[:, COL['yaw_rate']]/np.where(turning, expected, 1.), np.nan)


def approach(trace, seconds):
    """The ticks before the first corner is behind the car or the run has ended."""
    return trace[trace[:, COL['t']] <= seconds]


def braking_stats(trace):
    """How far above the route speed the car got, and the hardest sustained braking."""
    speed, limit = trace[:, COL['speed']], trace[:, COL['route_speed']]
    decel = -(speed[8:]-speed[:-8]) / (8*sim.PERIOD)
    return float(np.max(speed-limit)), float(decel.max())


def plot(runs, route, path):
    fig, axes = plt.subplots(4, len(runs), figsize=(5*len(runs), 13), layout='constrained', squeeze=False)
    for column, (name, trace) in enumerate(runs.items()):
        xy, speed, steer, ratio = axes[:, column]
        t = trace[:, COL['t']]
        xy.plot(route[:, 0], route[:, 1], ':', color='0.5', label='route')
        xy.plot(trace[:, COL['x']], trace[:, COL['y']], label='driven')
        rejected = trace[trace[:, COL['rejected']] > 0]
        xy.plot(rejected[:, COL['x']], rejected[:, COL['y']], 'rx', label='solve rejected')
        xy.set(xlim=(7, 16), ylim=(17, 26), title=name)
        xy.set_aspect('equal', adjustable='box')
        speed.plot(t, trace[:, COL['route_speed']], ':', label='route speed at car')
        speed.plot(t, trace[:, COL['speed_setpoint']], label='speed setpoint')
        speed.plot(t, trace[:, COL['speed']], label='actual speed')
        speed.set(ylabel='m/s')
        steer.plot(t, trace[:, COL['steer_cmd']], label='steer command')
        steer.plot(t, trace[:, COL['steer_applied']], label='steer applied')
        steer.set(ylabel='rad')
        ratio.plot(t, turn_ratio(trace))
        ratio.set(ylim=(0, 1.3), ylabel='turn ratio', xlabel='time [s]')
    for ax in axes[:3, 0]:
        ax.legend(fontsize=8)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def draw_walls(ax, walls):
    rows, columns = np.nonzero(walls.occupied)
    ax.plot(walls.origin[0] + (columns+0.5)*walls.res, walls.origin[1] + (rows+0.5)*walls.res,
            '.', color='0.3', markersize=1)


def plot_paths(runs, route, walls, path):
    """Each run's whole path on the map, with where it ended if it did not survive."""
    fig, axes = plt.subplots(1, len(runs), figsize=(4.5*len(runs), 9), layout='constrained', squeeze=False)
    for ax, (name, trace) in zip(axes[0], runs.items()):
        draw_walls(ax, walls)
        ax.plot(route[:, 0], route[:, 1], ':', color='0.5', label='route')
        ax.plot(trace[:, COL['x']], trace[:, COL['y']], linewidth=0.8, label='driven')
        ax.plot(*trace[-1, [COL['x'], COL['y']]], 'ko', label='end')
        ax.set(xlim=(route[:, 0].min()-2, route[:, 0].max()+2), ylim=(route[:, 1].min()-2, route[:, 1].max()+2))
        ax.set_aspect('equal', adjustable='box')
        ax.set_title(f'{textwrap.fill(name, 40)}\nran {trace[-1, COL["t"]]:.1f} s', fontsize=9)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_endings(runs, route, walls, path, seconds=4.):
    """The last seconds of each run: path among the walls, speed and cross-track error."""
    fig, axes = plt.subplots(3, len(runs), figsize=(5*len(runs), 11), layout='constrained', squeeze=False)
    for column, (name, trace) in enumerate(runs.items()):
        xy, speed, error = axes[:, column]
        last = trace[trace[:, COL['t']] >= trace[-1, COL['t']]-seconds]
        end = last[-1, [COL['x'], COL['y']]]
        draw_walls(xy, walls)
        xy.plot(route[:, 0], route[:, 1], ':', color='0.5', label='route')
        xy.plot(last[:, COL['x']], last[:, COL['y']], label='driven')
        rejected = last[last[:, COL['rejected']] > 0]
        xy.plot(rejected[:, COL['x']], rejected[:, COL['y']], 'rx', label='solve rejected')
        xy.plot(*end, 'ko', label='end')
        xy.set(xlim=(end[0]-3, end[0]+3), ylim=(end[1]-3, end[1]+3))
        xy.set_title(textwrap.fill(name, 45), fontsize=9)
        xy.set_aspect('equal', adjustable='box')
        speed.plot(last[:, COL['t']], last[:, COL['speed']], label='speed')
        speed.plot(last[:, COL['t']], last[:, COL['route_speed']], ':', label='route speed')
        speed.set(ylabel='m/s')
        error.plot(last[:, COL['t']], last[:, COL['cte']])
        error.set(ylabel='cross-track [m]', xlabel='time [s]')
    for ax in axes[:2, 0]:
        ax.legend(fontsize=8)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+', help='.npz traces from gym_speed_sweep.py')
    parser.add_argument('--seconds', type=float, default=9., help='window covering the first corner')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--endings', action='store_true', help='plot how each run ended instead')
    parser.add_argument('--paths', action='store_true', help='plot each whole path on the map instead')
    parser.add_argument('--map', type=Path, default=sim.ROOT.parent/'mppi-lab/levineAmazing.yaml')
    args = parser.parse_args()
    route = np.loadtxt(sim.ROOT/'mppi/waypoints/levine_real_smooth.csv', delimiter=',', skiprows=1)
    traces = {path.stem.replace('_seed-0', ''): np.load(path)['trace'] for path in args.runs}
    if args.paths:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        plot_paths(traces, route, sim.LaserMap(args.map), args.output)
        return
    if args.endings:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        plot_endings(traces, route, sim.LaserMap(args.map), args.output)
        return
    runs = {name: approach(trace, args.seconds) for name, trace in traces.items()}
    for name, trace in runs.items():
        overspeed, decel = braking_stats(trace)
        print(f'{name}: max speed above route speed {overspeed:.2f} m/s, hardest braking {decel:.2f} m/s^2, '
              f'lowest turn ratio {np.nanmin(turn_ratio(trace)):.2f}, '
              f'peak |steer| {np.abs(trace[:, COL["steer_cmd"]]).max():.2f} rad')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plot(runs, route, args.output)


if __name__ == '__main__':
    main()
