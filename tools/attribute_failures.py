"""Do parked-car failures come from the MPPI planner or the acados tracker?

Runs gym_parked_car.py cases either as shipped (--drive tracker) or with MPPI's own command sent to
the car and no tracker (--drive mppi, sim only). For each run it names the first thing that went
wrong near the parked car. Takes gym_parked_car.py options otherwise.
"""
import argparse
import csv
import sys

import numpy as np

import diagnose_parked_car as diagnose
import gym_parked_car as parked_car
import sim_kinematic_corridor as sim
from plan_alignment import nearest_plan_step

NEAR = 2.      # look for the first fault within this distance of a parked car [m]
BRAKE = -2.5   # commanded acceleration that counts as hard braking [m/s^2]
STOPPING = .5  # a plan never faster than this is a plan to stop [m/s]


def mppi_command(tracker, snapshot, predicted, previous, course):
    """The planner's own command at the plan point nearest the car, without the tracker."""
    states, controls, _ = snapshot[1]
    cfg = tracker.cfg
    step = nearest_plan_step(states, predicted[:2], min(cfg.H-1, cfg.CORRIDOR_MAX_SHIFT_STEPS))
    return np.clip(np.asarray(controls[step], dtype=float),
                   (cfg.MIN_ACCEL, cfg.MIN_STEER), (cfg.MAX_ACCEL, cfg.MAX_STEER))


def first_fault(ticks, parked, inflation, tracked):
    """(stage, detail) of the first fault near a parked car."""
    for tick in ticks:
        if min(np.hypot(*(tick['predicted'][:2]-car[:2])) for car in parked) > NEAR:
            continue
        closed = np.flatnonzero(tick['radii'] <= 0)
        braked = tracked and (tick['error'] or tick['accel'] <= BRAKE)
        if braked and closed.size:
            return 'plan in margin, tracker brakes', f'first closed step {closed[0]}'
        if braked:
            return 'tracker brakes on an open plan', tick['error'][:60]
        if tick['plan'][:, 3].max() < STOPPING:
            return 'planner plans to stop', f'clearance {tick["start_clearance"]:.3f}'
        if not tracked and tick['start_clearance'] < inflation:
            return 'car enters margin', f'clearance {tick["start_clearance"]:.3f}'
    return 'none seen', ''


def run_case(name, speed, seed, args, inflation):
    """One run, with its outcome and first fault."""
    with diagnose.Recorder() as recorder:
        trace, outcome, route, parked, start, finish = parked_car.run_scenario(name, speed, seed, args)
    walls = parked_car.WallField(sim.LaserMap(args.map))
    _, row = parked_car.evaluate(trace, outcome, route, parked, start, finish, walls)
    stage, detail = first_fault(recorder.ticks, parked, inflation, args.drive == 'tracker')
    return {'drive': args.drive, 'scenario': name, 'speed_request': speed, 'seed': seed,
            'result': row['result'], 'min_car_gap_m': row['min_car_gap_m'],
            'first_fault': stage, 'detail': detail}


def main():
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument('--drive', choices=('tracker', 'mppi'), default='tracker')
    own.add_argument('--cases', nargs='+', required=True, metavar='SCENARIO:SPEED')
    mine, rest = own.parse_known_args()
    sys.argv[1:] = rest
    args = parked_car.parse_args()
    args.drive = mine.drive
    args.output.mkdir(parents=True, exist_ok=True)
    if args.drive == 'mppi':
        sim.tracked_command = mppi_command
    inflation = sim.load_config(args.config)[1]
    rows = []
    for case in mine.cases:
        name, speed = case.split(':')
        for seed in args.seeds:
            rows.append(run_case(name, float(speed), seed, args, inflation))
            print(rows[-1], flush=True)
            with open(args.output/'attribution.csv', 'w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator='\n')
                writer.writeheader()
                writer.writerows(rows)


if __name__ == '__main__':
    main()
