"""Push the corridor controller faster in f1tenth_gym until it crashes.

The controller is the sim's MPPI corridor plan plus acados tracker. The plant is f1tenth_gym's
single-track model with the car's steering dead time. Gym tires are linear (no saturation) and
understeer far less than the car, so --response replaces the gym's steering response with one
fitted to car bags (fit_yaw_response.py), and --grips optionally limits the lateral acceleration.
A rejected solve stops the car until the next accepted one, as on the car.
"""
import argparse
import csv
import json
import sys
from collections import deque
from dataclasses import replace
from pathlib import Path

import numpy as np

import sim_corridor_suite as suite
import sim_kinematic_corridor as sim
from yaw_response import YawResponse

sys.path.insert(0, str(sim.ROOT.parents[1]/'f1tenth_gym/gym'))
from f110_gym.envs import F110Env  # noqa: E402
from f110_gym.envs.base_classes import Integrator  # noqa: E402

SUBSTEPS = 9
COG_TO_REAR = 0.17145  # gym's lr: its pose is the center of gravity, ours the PF point
GYM_UNDERSTEER = 0.0028  # stock single-track effective-wheelbase growth [m per (m/s)^2]
STUCK_SECONDS = 3.
TRACE = ('t', 'x', 'y', 'yaw', 'speed', 'yaw_rate', 'steer_cmd', 'steer_applied', 'speed_setpoint',
         'route_speed', 'cte', 'rejected', 'planned_speed', 'blocked_step', 'tracker_lat_accel')
COL = {name: index for index, name in enumerate(TRACE)}


class GymPlant:
    """f1tenth_gym driven through the car's steering delay and optional grip limit."""

    def __init__(self, cfg, map_path, lag, grip):
        self.cfg, self.lag, self.grip = cfg, lag, grip
        self.substep = sim.PERIOD/SUBSTEPS
        self.env = F110Env(map=str(map_path.with_suffix('')), map_ext='.pgm', num_agents=1,
                           timestep=self.substep, integrator=Integrator.RK4)
        start = sim.START[:3].copy()
        start[:2] -= (sim.LEVER-COG_TO_REAR)*self.heading(start[2])
        self.obs = self.env.reset(start[None])[0]
        self.queue, self.steer, self.setpoint, self.applied = deque(), 0., 0., 0.

    @staticmethod
    def heading(yaw):
        return np.array([np.cos(yaw), np.sin(yaw)])

    def observe(self):
        """[x, y, yaw, v] of the PF point, and the yaw rate."""
        yaw, speed = self.obs['poses_theta'][0], self.obs['linear_vels_x'][0]
        cog = np.array([self.obs['poses_x'][0], self.obs['poses_y'][0]])
        xy = cog + (sim.LEVER-COG_TO_REAR)*self.heading(yaw)
        return np.array([xy[0], xy[1], yaw, speed]), self.obs['ang_vels_z'][0]

    def wheel_command(self):
        """Steering angle given to the gym for the command that has arrived."""
        self.applied = self.steer
        if self.grip is not None:
            speed = max(abs(self.obs['linear_vels_x'][0]), 0.1)
            limit = np.arctan(self.grip*self.cfg.WB/speed**2)
            self.applied = float(np.clip(self.steer, -limit, limit))
        return self.applied

    def step(self, now, speed_setpoint):
        """One gym substep; returns True on collision."""
        while self.queue and self.queue[0][0] <= now+1e-9:
            self.steer = self.queue.popleft()[1]
        steer = self.wheel_command()
        self.obs = self.env.step(np.array([[steer, speed_setpoint]]))[0]
        return self.obs['collisions'][0] > 0

    def advance(self, time, command, dt_cmd, stop):
        """Apply one controller period; returns True on collision."""
        accel, steer = command
        speed = self.obs['linear_vels_x'][0]
        self.setpoint = 0. if stop else sim.c.kinematic_speed_setpoint(
            self.setpoint, speed, accel, self.cfg, dt=dt_cmd)
        self.queue.append((time+self.lag, steer))
        return any(self.step(time+substep*self.substep, self.setpoint) for substep in range(SUBSTEPS))


class FittedPlant(GymPlant):
    """Gym with the yaw rate set by a response fitted to the car, not by the gym's tires."""

    def __init__(self, cfg, map_path, response, grip):
        super().__init__(cfg, map_path, response.delay, grip)
        self.response = response if grip is None else replace(response, grip=grip)

    def wheel_command(self):
        """Lag the arrived command, then put the gym car on the fitted yaw rate without sideslip."""
        keep = np.exp(-self.substep/self.response.lag) if self.response.lag > 0 else 0.
        self.applied = keep*self.applied + (1.-keep)*self.steer
        speed = max(abs(self.obs['linear_vels_x'][0]), 0.1)
        rate = self.response.steady_yaw_rate(self.applied, speed)
        wheelbase = self.cfg.WB + (GYM_UNDERSTEER*speed**2 if speed >= 0.5 else 0.)
        # The gym holds this yaw rate in a steady turn, so its own tire response stays quiet.
        gym_steer = float(np.arctan(rate*wheelbase/speed))
        state = self.env.sim.agents[0].state
        state[2], state[5], state[6] = gym_steer, rate, 0.
        return gym_steer


def route_errors(route, pose):
    """Cross-track error from the nearest route segment point, and that point's index."""
    index = int(np.argmin(np.linalg.norm(route[:, :2]-pose[:2], axis=1)))
    x, y, tangent = route[index, :3]
    return (pose[1]-y)*np.cos(tangent)-(pose[0]-x)*np.sin(tangent), index


def drive(cfg, params, route, laser, args, plant):
    """Closed loop until crash, stall or time limit; returns (trace, outcome)."""
    history_cfg = replace(cfg, STEERING_DELAY_S=args.delay)  # what the controller assumes
    planner = sim.Planner(cfg, params, route, laser, args.seed, history_cfg)
    tracker = sim.AcadosTracker(cfg, max_steer_rate=params['tracker_max_steer_rate'],
                                export_directory=args.solver, generate=False)
    history = sim.c.SentSteeringHistory(args.delay)
    speed_at = np.asarray(planner.course.waypoints)
    previous, rows, moved = np.zeros(2), [], 0.
    for tick in range(int(args.seconds/sim.PERIOD)):
        time = tick*sim.PERIOD
        pose, yaw_rate = plant.observe()
        stamp_ns = round(time*1e9)
        predicted = history.predict_at_actuation(pose, stamp_ns, history_cfg)
        snapshot = planner.latest(tick, pose, predicted)
        rejected, planned_speed, blocked, tracker_lat_accel = False, np.nan, np.nan, np.nan
        if snapshot is not None:
            states, _, (_, radii) = snapshot[1]
            planned_speed = states[:, 3].min()
            zero = np.flatnonzero(radii <= 0)
            blocked = zero[0] if zero.size else len(radii)
            try:
                previous = sim.tracked_command(tracker, snapshot, predicted, previous, planner.course)
                tracker_lat_accel = np.abs(tracker.planned_lateral_accel()).max()
            except (ValueError, RuntimeError):
                rejected, previous = True, np.array([0., previous[1]])
        cte, _ = route_errors(route, pose)
        nearest = np.argmin(np.linalg.norm(speed_at[:, :2]-pose[:2], axis=1))
        history.record(stamp_ns, previous[1])
        crashed = plant.advance(time, previous, args.command_dt, rejected)
        rows.append((time, *pose, yaw_rate, previous[1], plant.applied, plant.setpoint,
                     speed_at[nearest, 3], cte, rejected, planned_speed, blocked,
                     tracker_lat_accel))
        moved = time if pose[3] > 0.2 else moved
        if crashed:
            return np.array(rows), 'crash'
        if time-moved > STUCK_SECONDS:
            return np.array(rows), 'stuck'
    return np.array(rows), 'survived'


def case_config(base, speed, corner_accel, curvature_gain):
    """Raise the top speed and corner-speed cap; lift the planner's grip limit only if needed."""
    needed = corner_accel/base.GRIP_MARGIN
    return replace(base, MAX_SPEED=speed, COURSE_LAT_ACCEL_MAX=corner_accel,
                   MAX_LAT_ACCEL=max(base.MAX_LAT_ACCEL, needed),
                   STEERING_CURVATURE_GAIN=curvature_gain)


def parse_overrides(settings):
    """['understeer=0.028', ...] as controller config fields."""
    return {name.upper(): float(value) for name, value in (item.split('=') for item in settings)}


def make_plant(cfg, map_path, response, delay, grip):
    """Stock gym, or gym following a fitted response; grip 'gym' adds no limit of its own."""
    limit = None if grip == 'gym' else float(grip)
    if response is None:
        return GymPlant(cfg, map_path, delay, limit)
    return FittedPlant(cfg, map_path, response, limit)


def summarize(trace, outcome, route):
    """What the run reached and how it ended."""
    speed, yaw_rate = trace[:, COL['speed']], trace[:, COL['yaw_rate']]
    nearest = [route_errors(route, row[[COL['x'], COL['y']]])[1] for row in trace]
    steps = np.diff(np.unwrap(np.asarray(nearest)*2*np.pi/len(route))) / (2*np.pi)
    return {
        'outcome': outcome,
        'seconds': round(float(trace[-1, COL['t']]), 2),
        'laps': round(float(steps.sum()), 2),
        'peak_speed_mps': round(float(speed.max()), 2),
        'mean_speed_mps': round(float(speed.mean()), 2),
        'peak_lat_accel': round(float(np.percentile(np.abs(speed*yaw_rate), 99)), 2),
        'peak_cte_m': round(float(np.abs(trace[:, COL['cte']]).max()), 3),
        'rejected_ticks': int(trace[:, COL['rejected']].sum()),
        'planned_lat_accel_p50_p99_max': np.round(np.nanpercentile(
            trace[:, COL['tracker_lat_accel']], [50, 99, 100]), 2).tolist(),
        'end_speed_mps': round(float(speed[-1]), 2),
        'end_x': round(float(trace[-1, COL['x']]), 2),
        'end_y': round(float(trace[-1, COL['y']]), 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path,
                        default=sim.ROOT/'config/car_config.yaml')
    parser.add_argument('--map', type=Path, default=sim.ROOT.parent/'mppi-lab/levineAmazing.yaml')
    parser.add_argument('--solver', type=Path, required=True, help='built native solver directory')
    parser.add_argument('--levels', nargs='+', default=['4:1.6', '5:3', '6:4', '7:5', '8:6.5'],
                        help='escalating SPEED:CORNER_ACCEL pairs [m/s : m/s^2]')
    parser.add_argument('--controller', nargs='+', default=[], metavar='NAME=VALUE',
                        help='controller config fields to change, e.g. understeer=0.028')
    parser.add_argument('--grips', nargs='+', default=['gym'], help="'gym' or a lateral limit [m/s^2]")
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--delay', type=float, default=.15,
                        help='steering dead time the controller assumes, and the stock gym plant has [s]')
    parser.add_argument('--response', type=Path,
                        help='fitted steering response JSON; the controller keeps its configured gain')
    parser.add_argument('--command-dt', type=float, default=sim.PERIOD,
                        help='interval the speed setpoint integrates acceleration over; the node uses '
                             'the control period (0.013 reproduces it before solve time was included) [s]')
    parser.add_argument('--seconds', type=float, default=45.)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    response = args.response and YawResponse(**json.loads(args.response.read_text()))
    plant_name = 'fitted' if response else 'gym'
    overrides = parse_overrides(args.controller)
    tag = ''.join(f'_{name.lower()}-{value:g}' for name, value in overrides.items())
    rows = []
    for grip in args.grips:
        for level in args.levels:
            speed, corner = map(float, level.split(':'))
            for seed in args.seeds:
                base, params, route, laser = suite.load_setup(argparse.Namespace(
                    config=args.config, map=args.map, speed=speed))
                cfg = case_config(base, speed, corner,
                                  base.STEERING_CURVATURE_GAIN if response else 1.)
                cfg = replace(cfg, **overrides)
                args.seed = seed
                plant = make_plant(cfg, args.map, response, args.delay, grip)
                trace, outcome = drive(cfg, params, route, laser, args, plant)
                name = f'plant-{plant_name}_grip-{grip}_corner-{corner:g}_speed-{speed:g}{tag}_seed-{seed}'
                np.savez_compressed(args.output/f'{name}.npz', trace=trace, columns=TRACE)
                rows.append({'plant': plant_name, 'grip': grip, 'corner_accel': corner, 'speed_request': speed,
                             'seed': seed, **summarize(trace, outcome, route)})
                with open(args.output/f'summary_{plant_name}_grip-{"-".join(args.grips)}{tag}.csv', 'w', newline='') as out:
                    writer = csv.DictWriter(out, fieldnames=rows[0])
                    writer.writeheader()
                    writer.writerows(rows)
                print(name, rows[-1]['outcome'], rows[-1], flush=True)



if __name__ == '__main__':
    main()
