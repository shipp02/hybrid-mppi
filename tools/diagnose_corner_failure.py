"""Record MPPI plans, corridor radii and commands in the corridor sim up to its first rejection."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt

import sim_corridor_suite as suite
import sim_kinematic_corridor as sim


class Recorder:
    """Wraps the sim's planner and tracker calls; observes without changing them."""

    def __init__(self):
        self.plans, self.ticks = [], []
        self._plan, self._command = sim.Planner.plan, sim.tracked_command
        sim.Planner.plan = lambda planner, pose, predicted: self.plan(planner, pose, predicted)
        sim.tracked_command = self.command

    def plan(self, planner, pose, predicted):
        reference = sim.c.build_reference(predicted, planner.course, planner.cfg)
        nominal, controls, (centers, radii) = self._plan(planner, pose, predicted)
        self.plans.append(dict(pose=pose.copy(), reference=reference, nominal=nominal,
                               radii=radii, centers=centers))
        return nominal, controls, (centers, radii)

    def command(self, tracker, snapshot, predicted, previous, course):
        entry = dict(tick=len(self.ticks), predicted=predicted.copy(), plan=snapshot[1])
        self.ticks.append(entry)
        entry['command'] = self._command(tracker, snapshot, predicted, previous, course)
        return entry['command']


def wall_clearance(laser, points):
    """Distance from world points to the nearest occupied map cell."""
    distance = distance_transform_edt(~laser.occupied) * laser.res
    cells = np.floor((points - np.asarray(laser.origin)) / laser.res).astype(int)
    return distance[cells[:, 1].clip(0, distance.shape[0]-1), cells[:, 0].clip(0, distance.shape[1]-1)]


def lateral_accel(states, dt):
    """Speed times yaw rate along a planned trajectory."""
    yaw_rate = np.diff(np.unwrap(states[:, 2])) / dt
    return np.abs(states[:-1, 3] * yaw_rate)


def plan_series(recorder, laser, cfg):
    """Per-plan quantities that show whether the plan could have made the corner."""
    plans = recorder.plans
    blocked = [np.flatnonzero(p['radii'] <= 0) for p in plans]
    return {
        'car speed [m/s]': [p['pose'][3] for p in plans],
        'lowest route speed in horizon [m/s]': [p['reference'][:, 3].min() for p in plans],
        'lowest planned speed in horizon [m/s]': [p['nominal'][:, 3].min() for p in plans],
        'peak planned lateral accel [m/s^2]': [lateral_accel(p['nominal'], cfg.DT).max() for p in plans],
        'first blocked horizon step': [b[0] if b.size else len(p['radii']) for b, p in zip(blocked, plans)],
        'car distance to wall [m]': wall_clearance(laser, np.array([p['pose'][:2] for p in plans])),
    }


def plot_series(series, path):
    fig, axes = plt.subplots(len(series), 1, sharex=True, figsize=(9, 12), layout='constrained')
    times = np.arange(len(next(iter(series.values())))) * 2 * sim.PERIOD
    for ax, (label, values) in zip(axes, series.items()):
        ax.plot(times, values)
        ax.set_title(label, fontsize=9)
    axes[-1].set_xlabel('time [s]')
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_corner(recorder, laser, route, path, count=4):
    """The last `count` plans before the run ended, every fourth one, on the map."""
    fig, axes = plt.subplots(1, count, figsize=(5*count, 6), layout='constrained')
    height, width = laser.occupied.shape
    extent = (laser.origin[0], laser.origin[0] + width*laser.res,
              laser.origin[1], laser.origin[1] + height*laser.res)
    driven = np.array([p['pose'][:2] for p in recorder.plans])
    for ax, index in zip(axes, range(len(recorder.plans)-1-4*(count-1), len(recorder.plans), 4)):
        plan = recorder.plans[index]
        ax.imshow(laser.occupied, origin='lower', extent=extent, cmap='Greys')
        ax.plot(route[:, 0], route[:, 1], ':', color='tab:green', label='route')
        ax.plot(*driven[:index+1].T, color='tab:blue', label='driven')
        ax.plot(*plan['nominal'][:, :2].T, color='tab:orange', label='MPPI plan')
        for center, radius in zip(plan['centers'][::3], plan['radii'][::3]):
            ax.add_patch(plt.Circle(center, max(radius, 0), fill=False, color='tab:orange', alpha=.3))
        blocked = plan['centers'][plan['radii'] <= 0]
        ax.plot(*blocked.T, 'rx', label='blocked')
        x, y = plan['pose'][:2]
        ax.set(xlim=(x-4, x+4), ylim=(y-4, y+4), title=f'plan at {index*2*sim.PERIOD:.2f} s')
    axes[0].legend(fontsize=8)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path,
                        default=sim.ROOT/'config/car_config_kinematic_async_mpc.yaml')
    parser.add_argument('--map', type=Path, default=sim.ROOT.parent/'mppi-lab/levineAmazing.yaml')
    parser.add_argument('--solver', type=Path, required=True)
    parser.add_argument('--generate', action='store_true')
    parser.add_argument('--speed', type=float, default=4.)
    parser.add_argument('--delay', type=float, default=.15)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--seconds', type=float, default=30.)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cfg, params, route, laser = suite.load_setup(args)
    recorder = Recorder()
    options = argparse.Namespace(seed=args.seed, speed=args.speed, seconds=args.seconds,
                                 solver=args.solver, predict_delay=args.delay)
    trace, status = sim.experiment(cfg, params, route, laser, options, args.delay, 10,
                                   args.generate, history_delay=args.delay)
    args.output.mkdir(parents=True, exist_ok=True)
    series = plan_series(recorder, laser, cfg)
    plot_series(series, args.output/'series.png')
    plot_corner(recorder, laser, route, args.output/'corner.png')
    print(f'{status}; peak speed {trace[:, 4].max():.2f} m/s, peak |CTE| {np.abs(trace[:, 1]).max():.3f} m')
    for label, values in series.items():
        print(f'{label}: last 8 plans {np.round(np.asarray(values[-8:], dtype=float), 2).tolist()}')


if __name__ == '__main__':
    main()
