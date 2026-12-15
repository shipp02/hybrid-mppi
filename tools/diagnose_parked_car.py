"""Log what the planner, tracker and car each do while approaching a parked car.

One run of a gym_parked_car.py scenario. For every control tick it records the MPPI plan and the
tracker solution and measures both against the true parked body, so a failed pass can be traced to
the stage that lost the side gap.
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import gym_parked_car as parked_car
import gym_speed_sweep as sweep
import sim_kinematic_corridor as sim


class Recorder:
    """Keeps each tick's plan, tracker solution and rejection, by wrapping the sim's two calls."""

    def __init__(self):
        self.ticks = []
        self.plan_grid = None

    def __enter__(self):
        self.plan, self.track = sim.Planner.plan, sim.tracked_command
        recorder = self

        def plan(planner, pose, predicted):
            result = recorder.plan(planner, pose, predicted)
            recorder.plan_grid = planner.grid
            return result

        def track(tracker, snapshot, predicted, previous, course):
            states, _, (_, radii) = snapshot[1]
            tick = {'predicted': predicted.copy(), 'plan': states, 'radii': radii,
                    'seen_clearance': np.asarray(recorder.plan_grid.clearance(states[:, :2])),
                    'start_clearance': float(recorder.plan_grid.clearance(predicted[None, :2])[0]),
                    'tracked': np.full_like(states, np.nan), 'accel': np.nan, 'error': ''}
            recorder.ticks.append(tick)
            try:
                command = recorder.track(tracker, snapshot, predicted, previous, course)
            except (ValueError, RuntimeError) as error:
                tick['error'] = str(error)
                raise
            tick['tracked'] = tracker.solver.get_flat('x').reshape(len(states), -1)[:, :4]
            tick['accel'] = float(command[0])
            return command

        sim.Planner.plan, sim.tracked_command = plan, track
        return self

    def __exit__(self, *_):
        sim.Planner.plan, sim.tracked_command = self.plan, self.track


def side_offset(route, xy, station):
    """Offset left of the route of a path where it passes a station; nan if it never gets there."""
    pose = route.pose(station)
    along = np.array([np.cos(pose[2]), np.sin(pose[2])])
    left = np.array([-along[1], along[0]])
    delta = xy-pose[:2]
    reach = delta @ along
    near = np.abs(delta @ left) < 1.5
    crossing = np.flatnonzero((reach[:-1] < 0) & (reach[1:] >= 0) & near[:-1])
    if not crossing.size:
        return np.nan
    i = crossing[0]
    share = -reach[i]/(reach[i+1]-reach[i])
    return float((delta[i]+share*(delta[i+1]-delta[i])) @ left)


def measure(ticks, route, parked, station):
    """Per tick: where the plan and the solution pass the car, and how close they come to it."""
    rows = []
    for tick in ticks:
        car = parked[0]
        rows.append([
            np.hypot(*(tick['predicted'][:2]-car[:2])),
            side_offset(route, tick['plan'][:, :2], station),
            side_offset(route, tick['tracked'][:, :2], station),
            parked_car.depth_outside(tick['plan'][:, :2], car).min(),
            parked_car.depth_outside(tick['tracked'][:, :2], car).min(),
            tick['seen_clearance'].min(),
            np.argmax(np.r_[tick['radii'] <= 0, True]),  # first closed step
            bool(tick['error']),
            tick['start_clearance'],
            tick['plan'][:, 3].max(),
            tick['tracked'][:, 3].max(),
            tick['accel'],
        ])
    return np.array(rows, dtype=float)


def plot(trace, ticks, table, route, parked, station, args):
    fig, (path, offset, gap) = plt.subplots(3, 1, figsize=(10, 11), layout='constrained')
    xy = trace[:, [sweep.COL['x'], sweep.COL['y']]]
    path.plot(route.points[:, 0], route.points[:, 1], ':', color='0.6', label='route')
    for pose in parked:
        path.fill(*parked_car.body_outline(pose[None], .01)[0][parked_car.hull_order(pose)].T,
                  color='tab:red')
    for index in range(max(len(ticks)-120, 0), len(ticks), 10):
        path.plot(*ticks[index]['plan'][:, :2].T, color='tab:orange', linewidth=.7)
        path.plot(*ticks[index]['tracked'][:, :2].T, color='tab:green', linewidth=.7)
    path.plot(*xy.T, color='tab:blue', linewidth=2, label='driven')
    path.plot([], [], color='tab:orange', label='MPPI plans')
    path.plot([], [], color='tab:green', label='tracker solutions')
    path.set(xlim=parked[0][0]+np.array([-2.5, 2.5]), ylim=parked[0][1]+np.array([-4, 1.5]),
             aspect='equal')
    path.legend(fontsize=8)
    time = trace[:, sweep.COL['t']]
    offset.plot(time, table[:, 1], color='tab:orange', label='plan offset at the car')
    offset.plot(time, table[:, 2], color='tab:green', label='tracker offset at the car')
    offset.axhline(0, color='0.7')
    offset.set(ylabel='left of route [m]')
    offset.legend(fontsize=8)
    gap.plot(time, table[:, 3], color='tab:orange', label='plan to true body')
    gap.plot(time, table[:, 4], color='tab:green', label='tracker to true body')
    gap.plot(time, table[:, 5], color='0.4', linestyle='--', label='plan clearance the grid sees')
    gap.axhline(args.inflation, color='tab:red', linewidth=.8, label='inflation')
    gap.set(ylim=(-.1, .8), ylabel='centre line clearance [m]', xlabel='time [s]')
    gap.legend(fontsize=8)
    fig.suptitle(f'{args.scenario}, {args.speed:g} m/s, seed {args.seed} {args.tag}')
    fig.savefig(args.output/f'{args.name}.png', dpi=100)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=sim.ROOT/'config/car_config.yaml')
    parser.add_argument('--map', type=Path, default=sim.ROOT.parent/'mppi-lab/levineAmazing.yaml')
    parser.add_argument('--solver', type=Path, required=True)
    parser.add_argument('--response', type=Path)
    parser.add_argument('--scenario', default='straight-center', choices=list(parked_car.SCENARIOS))
    parser.add_argument('--speed', type=float, default=2.)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--delay', type=float, default=.15)
    parser.add_argument('--seconds', type=float, default=10.)
    parser.add_argument('--every', type=int, default=4, help='print every Nth tick')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.command_dt, args.origin = sim.PERIOD, sim.START[:2].copy()
    args.yaw = args.response and sweep.YawResponse(**json.loads(args.response.read_text()))
    args.tag, args.name = '', f'{args.scenario}_speed-{args.speed:g}_seed-{args.seed}'
    return args


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with Recorder() as recorder:
        trace, outcome, route, parked, start, finish = parked_car.run_scenario(
            args.scenario, args.speed, args.seed, args)
    station = parked_car.SCENARIOS[args.scenario][0].station
    args.inflation = sim.load_config(args.config)[1]
    table = measure(recorder.ticks, route, parked, station)
    table = np.vstack((np.full((len(trace)-len(table), table.shape[1]), np.nan), table))
    np.savez_compressed(args.output/f'{args.name}.npz', table=table, trace=trace)
    print(f'{args.name}: {outcome}')
    print('t dist speed setpt | plan_off trk_off | plan_gap trk_gap seen | first_closed rej | start_clear plan_vmax trk_vmax accel')
    interesting = [i for i, row in enumerate(table) if row[0] < 4.]
    for i in interesting[::args.every]:
        row, t = table[i], trace[min(i, len(trace)-1)]
        print('%.2f %.2f %.2f %.2f | %+.2f %+.2f | %.2f %.2f %.2f | %d %d | %.3f %.2f %.2f %+.2f' % (
            t[sweep.COL['t']], row[0], t[sweep.COL['speed']], t[sweep.COL['speed_setpoint']], *row[1:]))
    plot(trace, recorder.ticks, table, route, parked, station, args)


if __name__ == '__main__':
    main()
