#!/usr/bin/env python3
"""Matched closed-loop ablations of the Levine 182957 launch transient (no ROS)."""
import argparse
from collections import deque
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import yaml

from avoidance_sim import BEAM_ANGLES, ROOT, c, load_config
from acados_tracker import AcadosTracker
from plan_alignment import align_corridor_horizon

PERIOD = 0.027
START = np.array([9.69773, 0.33385, 1.32725, 0.])  # PF pose, 182957 at 47.4 s
LEVER = 0.27  # PF/laser ahead of rear axle


class LaserMap:
    def __init__(self, path):
        meta = yaml.safe_load(path.read_text())
        img = np.asarray(Image.open(path.parent/meta['image']))[::-1]
        self.occupied = img < 255*(1-meta['occupied_thresh'])
        self.origin = meta['origin'][:2]
        self.res = meta['resolution']
        self.dist = np.arange(0.05, 10.01, 0.05)

    def scan(self, pose):
        angles = BEAM_ANGLES + pose[2]
        x = pose[0] + np.cos(angles)[:, None]*self.dist
        y = pose[1] + np.sin(angles)[:, None]*self.dist
        i = np.floor((y-self.origin[1])/self.res).astype(int)
        j = np.floor((x-self.origin[0])/self.res).astype(int)
        h, w = self.occupied.shape
        inside = (i >= 0) & (i < h) & (j >= 0) & (j < w)
        hit = inside & self.occupied[i.clip(0,h-1), j.clip(0,w-1)]
        return np.where(hit.any(axis=1), self.dist[hit.argmax(axis=1)], np.inf).astype(np.float32)


class Plant:
    def __init__(self, cfg, lag):
        self.cfg, self.lag = cfg, lag
        self.state = START.copy()
        self.state[:2] -= self.lever()
        self.queue = deque()
        self.steer = self.target = self.setpoint = 0.

    def lever(self):
        return LEVER*np.array([np.cos(self.state[2]), np.sin(self.state[2])])

    def observe(self):
        pose = self.state.copy()
        pose[:2] += self.lever()
        return pose

    def advance(self, time, command, dt_cmd):
        accel, steer = command
        self.setpoint = c.kinematic_speed_setpoint(self.setpoint, self.state[3], accel, self.cfg, dt=dt_cmd)
        self.queue.append((time+self.lag, steer))
        for substep in range(9):
            self.integrate(time+substep*PERIOD/9, PERIOD/9)

    def integrate(self, time, dt):
        while self.queue and self.queue[0][0] <= time+1e-9:
            self.target = self.queue.popleft()[1]
        self.steer += np.clip(self.target-self.steer, -2.5*dt, 2.5*dt)
        x, y, yaw, v = self.state
        self.state += dt*np.array([v*np.cos(yaw), v*np.sin(yaw),
                                   v*np.tan(self.steer)*self.cfg.STEERING_CURVATURE_GAIN/self.cfg.WB,
                                   np.clip((self.setpoint-v)/0.1, -3.3, 3.3)])


class Planner:
    def __init__(self, cfg, params, route, laser, seed):
        self.cfg, self.course, self.laser = cfg, c.make_course(route), laser
        self.state = c.ControllerState(jax.random.PRNGKey(seed), jnp.zeros((cfg.H, 2)),
                                       jnp.broadcast_to(jnp.array(cfg.U_STD), (cfg.H, 2)))
        settings = c.og.size_grid_for_horizon(
            {k: params['grid_'+k] for k in ('width', 'height', 'resolution', 'min_hit_range',
                                            'decay', 'hit_inc', 'occ_threshold')},
            cfg,
        )
        self.grid = c.og.OccupancyGrid.create(**settings, angle_min=BEAM_ANGLES[0],
            angle_max=BEAM_ANGLES[-1], num_beams=len(BEAM_ANGLES), inflation_radius=params['obstacle_inflation'],
            distance_cap=params['obstacle_inflation']+cfg.CORRIDOR_R_MAX)
        self.pending = self.ready = None

    def latest(self, tick, pose, predicted):
        if tick % 2 == 0:
            self.ready = self.pending
            self.pending = (tick, self.plan(pose, predicted))
        return self.ready

    def plan(self, pose, predicted):
        obs = c.ControlObservation(predicted.astype(np.float32), self.laser.scan(pose),
            np.float32(self.cfg.DT), np.bool_(False), np.float32(100.), scan_pose=pose[:3].astype(np.float32))
        ref = c.build_reference(predicted, self.course, self.cfg)
        result, nominal, corridor = c.corridor_control_step(self.state, obs, ref, self.grid,
                                                             self.cfg, obs.scan_pose)
        self.state, self.grid = result.state, result.grid
        return jax.device_get((nominal, self.state.U, corridor))


class RouteTracker(AcadosTracker):
    """Sim-only variant: track route pose as a soft target inside the same MPPI balls."""
    def _load_corridor_weights(self, active):
        if self._corridor_weights_active == active:
            return
        super()._load_corridor_weights(active)
        if active:
            for stage in range(self.cfg.H+1):
                weights = self.solver.cost_get(stage, 'W')
                weights[:3, :3] = np.diag([13.5, 13.5, 13.0])
                self.solver.cost_set(stage, 'W', weights)


def align_plan(plan, age, car, cfg, align='elapsed'):
    """Start the plan at its age, at the car (interpolated), or at the planned point nearest it."""
    if align == 'snap':
        nearest = np.argmin(np.linalg.norm(plan[0][:, :2]-car[:2], axis=1))
        age = (nearest+.5)*cfg.DT  # mid-step, so flooring to whole steps returns this index
    states, controls, corridor, _, _ = align_corridor_horizon(
        *plan, age, cfg, x0=car, continuous=align == 'nearest')
    return states, controls, corridor


def tracked_command(tracker, snapshot, tick, predicted, previous, course, align='elapsed'):
    origin, plan = snapshot
    states, controls, corridor = align_plan(plan, (tick-origin)*PERIOD, predicted, tracker.cfg, align)
    reference = states
    if isinstance(tracker, RouteTracker):
        reference = c.build_reference(predicted, course, tracker.cfg).copy()
        reference[:, 3] = states[:, 3]  # preserve MPPI speed targets
    return tracker.solve(predicted, states, controls, previous, reference=reference,
                         corridor=corridor)[0]


def tracking_sample(pose, route, t, steer):
    i = np.argmin(np.linalg.norm(route[:, :2]-pose[:2], axis=1))
    x, y, tangent, _ = route[i]
    lateral = (pose[1]-y)*np.cos(tangent)-(pose[0]-x)*np.sin(tangent)
    heading = np.angle(np.exp(1j*(pose[2]-tangent)))
    return t, lateral, np.rad2deg(heading), steer, pose[3], pose[0], pose[1]


class CommandPredictor:
    """Experimental rear-axle forecast from PF pose and commands already in flight."""
    def __init__(self, cfg, lag):
        self.cfg, self.lag = cfg, lag
        self.history = []

    def forecast(self, measured, previous, time):
        rear = measured.copy()
        rear[:2] -= LEVER*np.array([np.cos(rear[2]), np.sin(rear[2])])
        self.history.append((time, previous[1]))  # previous was published one tick ago
        # Replay ordered commands that will take effect before the new one.
        cursor = time
        steer = 0.
        for stamp, angle in self.history:
            arrival = stamp-PERIOD+self.lag
            if arrival > cursor:
                rear = self.propagate(rear, steer, arrival-cursor)
                cursor = arrival
            steer = angle
        return self.propagate(rear, steer, time+self.lag-cursor)

    def propagate(self, state, steer, dt):
        speed = state[3]
        turn = dt*speed*self.cfg.STEERING_CURVATURE_GAIN*np.tan(steer)/self.cfg.WB
        mid = state[2]+turn/2
        return state + np.array([dt*speed*np.cos(mid), dt*speed*np.sin(mid), turn, 0])


def experiment(cfg, params, route, laser, args, lag, weight, generate, forecast=False, route_cost=False,
               history_delay=None, align='elapsed'):
    plant = Plant(cfg, lag)
    planner = Planner(cfg, params, route, laser, args.seed)
    tracker_type = RouteTracker if route_cost else AcadosTracker
    tracker = tracker_type(replace(cfg, CORRIDOR_STEER_RATE_WEIGHT=weight),
        max_steer_rate=params['tracker_max_steer_rate'], export_directory=args.solver, generate=generate)
    predictor = CommandPredictor(cfg, args.predict_delay)
    history_cfg = replace(cfg, STEERING_DELAY_S=history_delay or 0.)
    history = c.SentSteeringHistory(history_cfg.steering_delay_steps, cfg.DT, history_delay or 0.)
    previous, logs = np.zeros(2), []
    # On car dt_cmd measures solve-start minus previous publish, not start-to-start.
    dt_cmd = PERIOD-0.014
    for tick in range(int(args.seconds/PERIOD)):
        pose = plant.observe()
        stamp_ns = round(tick*PERIOD*1e9)
        if history_delay is not None:
            predicted = history.predict_at_actuation(pose, stamp_ns, history_cfg)
        elif forecast:
            predicted = predictor.forecast(pose, previous, tick*PERIOD)
        else:
            predicted = c.compensate_delay(pose, previous, cfg)  # recorded baseline
        snapshot = planner.latest(tick, pose, predicted)
        if snapshot is not None:
            try:
                previous = tracked_command(tracker, snapshot, tick, predicted, previous, planner.course, align)
            except (ValueError, RuntimeError) as exc:
                return np.asarray(logs), f'first rejection at {tick*PERIOD:.2f}s: {exc}'
        logs.append(tracking_sample(pose, route, tick*PERIOD, previous[1]))
        history.record(stamp_ns, previous[1])
        plant.advance(tick*PERIOD, previous, dt_cmd)
    return np.asarray(logs), 'completed'


def run_suite(args):
    params = yaml.safe_load(args.config.read_text())['mppi_node']['ros__parameters']
    base, _, _ = load_config(args.config)
    # Forecast-mode horizons start at actuation; no second rollout prefix.
    cfg = replace(base, MAX_SPEED=max(3.5, args.speed), STEERING_DELAY_S=0.,
                  STEERING_CURVATURE_GAIN=params['steering_curvature_gain'])
    route = np.loadtxt(ROOT/'mppi/waypoints/levine_real_smooth.csv', delimiter=',', skiprows=1)
    route[:, 3] = args.speed
    laser = LaserMap(args.map)
    fig, axes = plt.subplots(4, 1, sharex=True, layout='constrained', figsize=(9, 8))
    cases = [(args.delay, 10, False, False, delay) for delay in (None, 0., args.predict_delay)]
    if args.historical_ablation:
        cases = [(lag, weight, forecast, route_cost, None) for lag, weight, forecast, route_cost in
                 [(0, 10, False, False), (args.delay, 10, False, False), (args.delay, args.weight, False, False),
                  (args.delay, 10, True, False), (args.delay, 10, False, True), (args.delay, 10, True, True)]]
    for index, (lag, weight, forecast, route_cost, history_delay) in enumerate(cases):
        trace, status = experiment(cfg, params, route, laser, args, lag, weight,
                                   args.generate and index == 0, forecast, route_cost, history_delay)
        label = f'delay {lag:.2f} s, weight {weight:g}' + (' + axle forecast' if forecast else '')
        if not args.historical_ablation:
            label += (' + legacy prediction' if history_delay is None else f' + steering history {history_delay:g} s')
        if route_cost:
            label += ' + route cost'
        peaks = np.max(np.abs(trace[:, 1:]), axis=0)
        print(f'{label}: {status}; peak |CTE| {peaks[0]:.3f} m, |heading error| {peaks[1]:.1f} deg, '
              f'|steer| {peaks[2]:.3f} rad, speed {peaks[3]:.2f} m/s', flush=True)
        for ax, column, unit in zip(axes, trace[:, 1:].T, ('PF cross-track [m]', 'heading error [deg]',
                                                           'steer command [rad]', 'speed [m/s]')):
            ax.plot(trace[:, 0], column, label=label)
            ax.set_ylabel(unit)
    axes[0].legend()
    axes[-1].set_xlabel('simulation time [s]')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True, help='182957 run car_config.yaml')
    parser.add_argument('--map', type=Path, default=ROOT.parent/'mppi-lab/levineAmazing.yaml')
    parser.add_argument('--solver', type=Path, required=True, help='dedicated native build directory')
    parser.add_argument('--generate', action='store_true', help='build solver in --solver before first run')
    parser.add_argument('--speed', type=float, default=3., help='route request [m/s]')
    parser.add_argument('--delay', type=float, default=0.18, help='experimental plant steering dead time [s]')
    parser.add_argument('--historical-ablation', action='store_true', help='repeat earlier sim-only route-cost experiments')
    parser.add_argument('--weight', type=float, default=100.)
    parser.add_argument('--predict-delay', type=float, default=0.18, help='assumed command dead time for forecast')
    parser.add_argument('--seconds', type=float, default=6.)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    run_suite(parser.parse_args())
