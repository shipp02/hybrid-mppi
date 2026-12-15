"""Why does the planner stay stopped? Score its choices at the position where a run ended.

Runs one gym_parked_car.py scenario, keeps the planner's last inputs, and then asks three things of
that frozen moment: what the planner's own samples found, whether a clear way past exists at all
(exhaustive search over piecewise steering), and what standing still costs next to driving past.
Takes the same options as gym_parked_car.py, for one scenario, speed and seed.
"""
import itertools
import sys
from dataclasses import replace

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import gym_parked_car as parked_car
import sim_kinematic_corridor as sim

c = sim.c
STEERS = (-.4, -.3, -.2, -.1, 0., .1, .2, .3, .4)  # held for one segment each [rad]
SEGMENTS = 4
TARGET_SPEEDS = (.5, 1., 2.)
PAST = .65  # our pose this far beyond the parked car's centre has cleared it [m along route]
MODES = ('straight on', 'left nudge', 'right nudge')


def capture_last_plan(run):
    """run(), returning its result and the inputs and grid of the final planner call."""
    step, last = c.corridor_control_step, {}

    def recording(state, observation, reference, grid, cfg, scan_pose, **kwargs):
        output = step(state, observation, reference, grid, cfg, scan_pose, **kwargs)
        last.update(state=state, observation=observation, reference=jnp.asarray(reference),
                    grid=output[0].grid, cfg=cfg, plan=np.asarray(output[1]))
        return output

    c.corridor_control_step = recording
    try:
        return run(), last
    finally:
        c.corridor_control_step = step


class Scorer:
    """The planner's cost and collision count at the frozen moment."""

    def __init__(self, last, route, station, parked):
        self.cfg, self.grid, self.ref = last['cfg'], last['grid'], last['reference']
        self.x0 = jnp.asarray(last['observation'].x0)
        self.route, self.station, self.parked = route, station, parked

    def rollout(self, controls):
        return np.asarray(c.rollout(self.x0, controls, self.cfg))

    def score(self, controls):
        """Total cost, blocked steps, whether it gets past, and each cost term, per sequence."""
        X = c.rollout(self.x0, controls, self.cfg)
        parts = jax.vmap(c.cost_components, in_axes=(0, 0, None, None, None, None))(
            X, controls, self.ref, self.cfg, self.grid, None)
        end = np.asarray(X[:, -1, :2])
        beyond = self.route.progress_of(end)-self.station
        return {'total': np.asarray(c.total_cost(parts)).sum(axis=1),
                'blocked': np.asarray((parts['obstacle'] > 0).sum(axis=1)),
                'passes': beyond >= PAST,
                **{name: np.asarray(value).sum(axis=1) for name, value in parts.items()}}

    def body_touches(self, controls):
        """Whether the driven body, not just its centre point, would meet the parked car."""
        return parked_car.car_gap(self.rollout(controls[None])[0, :, :3], self.parked).min() <= 0


class Line:
    """Route distance of any point, for judging where a rollout ends."""

    def __init__(self, route):
        self.route = route

    def progress_of(self, xy):
        nearest = np.argmin(np.linalg.norm(xy[:, None]-self.route.points[None, :, :2], axis=2), axis=1)
        return self.route.stations[nearest]


def manoeuvres(cfg, speed_now):
    """Every piecewise-constant steering sequence, at each target speed."""
    steps = cfg.H
    segment = np.minimum(np.arange(steps)*SEGMENTS//steps, SEGMENTS-1)
    steering = np.array(list(itertools.product(STEERS, repeat=SEGMENTS)))[:, segment]
    sequences = []
    for target in TARGET_SPEEDS:
        ramp = np.clip((target-speed_now)/cfg.DT, cfg.MIN_ACCEL, cfg.MAX_ACCEL)
        accel, speed = np.zeros(steps), speed_now
        for k in range(steps):
            accel[k] = np.clip((target-speed)/cfg.DT, cfg.MIN_ACCEL, ramp if ramp > 0 else 0.)
            speed += accel[k]*cfg.DT
        sequences.append(np.stack((np.broadcast_to(accel, steering.shape), steering), axis=2))
    return jnp.asarray(np.concatenate(sequences), jnp.float32)


def planner_samples(last):
    """The three proposals' own samples and results, drawn with the run's next random key."""
    cfg, grid, state = last['cfg'], last['grid'], c.prepare_warm_start(
        last['state'], last['observation'], last['cfg'])
    x0, reference = jnp.asarray(last['observation'].x0), last['reference']
    _, key = jax.random.split(state.key)
    scale = None
    if cfg.EXPLORE_LAT_ACCEL > 0.0:
        nominal = c.simulate(x0, state.U, cfg)
        scale = c.steering_exploration_scale(jnp.abs(nominal[:-1, 3]), cfg)
    proposals = c.build_mode_proposals(state.U, cfg, steer_scale=scale)
    keys = jax.random.split(key, 3)
    counts = tuple(cfg.T//3+(mode < cfg.T % 3) for mode in range(3))
    samples = [c.sample_rollout_controls(keys[m], proposals[m], state.U_std, x0,
                                         replace(cfg, T=counts[m]), steer_scale=scale)
               for m in range(3)]
    updates = c.optimize_mppi_modes(key, proposals, state.U_std, x0, reference, cfg, grid,
                                    steer_scale=scale)
    selected = int(c.select_mode_plan(updates, x0, reference, cfg, grid))
    return samples, [update.controls for update in updates], selected


def describe(label, scores, index):
    terms = ', '.join(f'{name} {scores[name][index]:.0f}'
                      for name in ('tracking', 'control', 'control_change', 'obstacle', 'clearance'))
    print(f'  {label:34s} total {scores["total"][index]:7.0f}  blocked {scores["blocked"][index]:2d}'
          f'  passes {"yes" if scores["passes"][index] else "no ":3s}  ({terms})')


def cheapest(scores, mask):
    """Index of the lowest total among mask, or None."""
    return int(np.flatnonzero(mask)[np.argmin(scores['total'][mask])]) if mask.any() else None


def report_planner(scorer, last):
    samples, results, selected = planner_samples(last)
    print('\nPlanner\'s own samples')
    for mode, (drawn, result) in enumerate(zip(samples, results)):
        scores = scorer.score(drawn)
        clear = scores['blocked'] == 0
        print(f' {MODES[mode]}: {len(drawn)} samples, {clear.sum()} clear, '
              f'{(clear & scores["passes"]).sum()} clear and past the car')
        describe('its result' + (' <- selected' if mode == selected else ''),
                 scorer.score(result[None]), 0)


def report_sampling(scorer, last, best, ticks=30):
    """Hold the car still and keep planning: does the planner find the way, with other noise?"""
    cfg, state = last['cfg'], last['state']
    warm, std = np.asarray(state.U), np.asarray(state.U_std)
    print(f'\nSampling at the frozen moment: plan |steer| max {np.abs(warm[:, 1]).max():.3f} rad, '
          f'mean accel {warm[:, 0].mean():+.2f}; noise std accel {std[:, 0].mean():.2f}, '
          f'steer {std[:, 1].mean():.3f} rad')
    wide = jnp.broadcast_to(jnp.asarray(cfg.U_STD, jnp.float32), state.U_std.shape)
    for label, changes, fields in (
            ('as configured', {}, {}),
            ('noise reset to u_std', {}, {'U_std': wide}),
            ('steer noise floor 0.15', {'U_STD_MIN': (cfg.U_STD_MIN[0], .15)}, {}),
            ('steer noise 0.3, floor 0.3', {'U_STD': (cfg.U_STD[0], .3),
                                            'U_STD_MIN': (cfg.U_STD_MIN[0], .3)},
             {'U_std': wide.at[:, 1].set(.3)}),
            ('16x the samples', {'T': cfg.T*16}, {}),
            *([('warm start = the way past', {}, {'U': best})] if best is not None else [])):
        trial = dict(last, cfg=replace(cfg, **changes), state=state._replace(**fields))
        found = ticks_to_pass(scorer, trial, ticks)
        print(f'  {label:28s} ' + (f'plans a way past after {found} ticks' if found is not None
                                   else f'no way past in {ticks} ticks'))


def ticks_to_pass(scorer, trial, ticks):
    """Planner iterations, car held still, until its selected plan is clear and past."""
    optimize = jax.jit(c.optimize_controls, static_argnums=4)  # cfg
    for tick in range(ticks):
        output = optimize(trial['state'], trial['observation'], trial['reference'],
                                     trial['grid'], trial['cfg'])
        trial['state'] = output.state
        scores = scorer.score(output.state.U[None])
        if scores['blocked'][0] == 0 and scores['passes'][0]:
            return tick+1
    return None


def report_search(scorer, speed_now):
    sequences = manoeuvres(scorer.cfg, speed_now)
    scores = scorer.score(sequences)
    clear_past = (scores['blocked'] == 0) & scores['passes']
    order = np.flatnonzero(clear_past)[np.argsort(scores['total'][clear_past])]
    untouched = next((i for i in order if not scorer.body_touches(sequences[i])), None)
    stand = jnp.zeros((1, scorer.cfg.H, 2), jnp.float32)
    print(f'\nExhaustive search: {len(sequences)} sequences, {clear_past.sum()} clear and past the car')
    describe('stand still', scorer.score(stand), 0)
    best = None if untouched is None else sequences[untouched]
    if best is not None:
        describe('cheapest clear way past', scores, untouched)
    return best


def plot(scorer, last, best, path, title):
    fig, axis = plt.subplots(figsize=(6, 7), layout='constrained')
    occupied = np.asarray(scorer.grid.occupied)
    origin, res = np.asarray(scorer.grid.origin_m), scorer.grid.spec.resolution
    axis.imshow(occupied, origin='lower', cmap='Greys', interpolation='nearest',
                extent=[origin[0], origin[0]+occupied.shape[1]*res,
                        origin[1], origin[1]+occupied.shape[0]*res])
    axis.plot(scorer.route.route.points[:, 0], scorer.route.route.points[:, 1], ':', color='0.5',
              label='route')
    for pose in scorer.parked:
        axis.fill(*parked_car.body_outline(pose[None], .01)[0][parked_car.hull_order(pose)].T,
                  color='tab:red', alpha=.4)
    x0 = np.asarray(last['observation'].x0)
    outline = parked_car.body_outline(x0[None, :3], .01)[0][parked_car.hull_order(x0[:3])]
    axis.fill(*outline.T, fill=False, color='tab:blue', label='stopped car')
    axis.plot(*last['plan'][:, :2].T, color='tab:orange', linewidth=2, label='planner\'s plan')
    if best is not None:
        axis.plot(*scorer.rollout(best[None])[0, :, :2].T, color='tab:green', linewidth=2,
                  label='cheapest clear way past')
    axis.set(xlim=x0[0]+np.array([-1.5, 1.5]), ylim=x0[1]+np.array([-1., 3.]), aspect='equal',
             title=title)
    axis.legend(fontsize=8)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    args = parked_car.parse_args()
    name, speed, seed = args.scenarios[0], args.speeds[0], args.seeds[0]
    parked_car.use_tail_rule(args.tail)
    parked_car.use_planner_inflation(args.planner_inflation)
    (trace, outcome, route, parked, _, _), last = capture_last_plan(
        lambda: parked_car.run_scenario(name, speed, seed, args))
    station = parked_car.SCENARIOS[name][0].station
    scorer = Scorer(last, Line(route), station, parked)
    x0 = np.asarray(last['observation'].x0)
    gap = parked_car.car_gap(x0[None, :3], parked)[0]
    print(f'{name}, {speed:g} m/s, seed {seed}: run {outcome}; frozen at speed {x0[3]:.2f} m/s, '
          f'body gap {gap:.2f} m, clearance at pose {float(scorer.grid.clearance(x0[None, :2])[0]):.3f} m')
    report_planner(scorer, last)
    best = report_search(scorer, float(x0[3]))
    report_sampling(scorer, last, best)
    args.output.mkdir(parents=True, exist_ok=True)
    plot(scorer, last, best, args.output/f'{name}_stopped.png', f'{name}, {speed:g} m/s, seed {seed}')


if __name__ == '__main__':
    sys.exit(main())
