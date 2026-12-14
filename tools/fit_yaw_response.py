#!/usr/bin/env python3
"""Fit how the car's yaw rate answers a steering command: dead time, lag, understeer, grip.

Inputs are the muxed autonomous command, wheel speed and gyro of recorded bags. The bags have no
wheel angle, so the fit covers servo and tires together.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.optimize import least_squares
from scipy.signal import lfilter

from fit_steering_effectiveness import DT, decode
from yaw_response import WB, YawResponse

PARAMS = ('gain', 'understeer', 'trim', 'lag', 'grip')
LOWER = np.array([0.5, 0., -0.08, 0.001, 2.])
UPPER = np.array([1.8, 0.08, 0.08, 0.4, 12.])
# The grip limit has no gradient until it clips a sample, so it starts inside the recorded range.
INITIAL = np.array([1., 0.012, 0., 0.05, 3.5])
DELAYS = np.arange(0.02, 0.201, 0.01)
MIN_SPEED = 1.0
CONTROLLER = YawResponse(delay=0.15, gain=1.09245, understeer=0.012)


def resample(data):
    """One run on a uniform clock: time, speed, gyro yaw rate and where to score the fit."""
    odom, gyro, ack = data
    t = np.arange(max(odom[0, 0], gyro[0, 0], ack[0, 0]),
                  min(odom[-1, 0], gyro[-1, 0], ack[-1, 0]), DT)
    speed = gaussian_filter1d(np.interp(t, *odom.T), 2.)
    raw = np.interp(t, *gyro.T)
    stopped = np.abs(speed) < 0.03
    rate = gaussian_filter1d(raw - (np.median(raw[stopped]) if stopped.any() else 0.), 1.5)
    index = np.searchsorted(ack[:, 0], t, side='right') - 1
    steer, speed_command, autonomous = ack[index, 1:].T
    active = autonomous*(t - ack[index, 0] <= 0.10)*(speed_command > 0.25)
    # Score only where the last second was autonomous, so the response has no manual history.
    scored = (minimum_filter1d(active, int(1./DT), origin=int(0.5/DT)-1, mode='constant') > 0.5)
    return {'t': t, 'speed': speed, 'rate': rate, 'steer': steer, 'scored': scored & (speed >= MIN_SPEED)}


def predict(run, model):
    """Model yaw rate over a run for the commands that were sent."""
    delayed = np.interp(run['t'] - model.delay, run['t'], run['steer'])
    if model.lag > 0.:
        keep = np.exp(-DT/model.lag)
        delayed = lfilter([1. - keep], [1., -keep], delayed)
    return model.steady_yaw_rate(delayed, run['speed'])


def errors(runs, model, *, min_speed=MIN_SPEED):
    residual = []
    for run in runs:
        mask = run['scored'] & (run['speed'] >= min_speed)
        residual.append((predict(run, model) - run['rate'])[mask])
    return np.concatenate(residual)


def rmse(runs, model, **kwargs):
    residual = errors(runs, model, **kwargs)
    return float(np.sqrt(np.mean(residual**2))) if residual.size else float('nan')


def fit(runs):
    """Best dead time over a grid, with the remaining parameters solved at each."""
    best = None
    start = INITIAL
    for delay in DELAYS:
        solution = least_squares(
            lambda x: errors(runs, YawResponse(delay=delay, **dict(zip(PARAMS, x)))),
            start, bounds=(LOWER, UPPER), loss='soft_l1', f_scale=0.25)
        start = solution.x
        if best is None or solution.cost < best[0]:
            best = solution.cost, YawResponse(delay=float(delay), **dict(zip(PARAMS, map(float, solution.x))))
    return best[1]


def report(labels, runs, model):
    print(json.dumps({k: round(v, 4) for k, v in vars(model).items()}))
    print('scored seconds:', {l: round(float(r['scored'].sum()*DT), 1) for l, r in zip(labels, runs)})
    print('yaw-rate RMSE [rad/s]            all    >=2 m/s  >=2.8 m/s')
    for name, candidate in (('controller model (no lag, K 0.012)', CONTROLLER), ('fitted', model)):
        values = [rmse(runs, candidate, min_speed=s) for s in (MIN_SPEED, 2., 2.8)]
        print(f'  {name:36s}' + '  '.join(f'{v:.3f}' for v in values))


def cross_validate(labels, runs):
    """Fit without each run and score it on that run."""
    print('leave one run out: held-out RMSE, fitted vs controller, and the fit')
    for i, label in enumerate(labels):
        model = fit(runs[:i] + runs[i+1:])
        print(f'  {label}: {rmse([runs[i]], model):.3f} vs {rmse([runs[i]], CONTROLLER):.3f}  '
              + ' '.join(f'{k}={v:.3f}' for k, v in vars(model).items()), flush=True)


def plot(labels, runs, model, path, windows):
    """Measured and modelled yaw rate over chosen windows."""
    fig, axes = plt.subplots(len(windows), 1, figsize=(10, 3.2*len(windows)), layout='constrained',
                             squeeze=False)
    for ax, (label, start, stop) in zip(axes[:, 0], windows):
        run = runs[labels.index(label)]
        mask = (run['t'] >= start) & (run['t'] <= stop)
        t = run['t'][mask]
        ax.plot(t, run['rate'][mask], 'k', label='gyro')
        ax.plot(t, predict(run, CONTROLLER)[mask], label='controller model')
        ax.plot(t, predict(run, model)[mask], label='fitted response')
        ax.set(title=f'{label}, {start:g}-{stop:g} s, speed up to {run["speed"][mask].max():.1f} m/s',
               xlabel='time [s]', ylabel='yaw rate [rad/s]')
        ax.grid(alpha=.3)
        ax.legend()
    fig.savefig(path, dpi=130)


def fastest_turns(labels, runs, count=3, span=6.):
    """Windows around the scored samples with the highest lateral acceleration, one per run."""
    peaks = []
    for label, run in zip(labels, runs):
        lateral = np.where(run['scored'], np.abs(run['speed']*run['rate']), 0.)
        at = run['t'][int(np.argmax(lateral))]
        peaks.append((lateral.max(), label, at - span/2, at + span/2))
    return [p[1:] for p in sorted(peaks, reverse=True)[:count]]


def load(bags):
    """Decoded runs, skipping bags that lack commands, wheel speed or gyro."""
    labels, runs = [], []
    for bag in bags:
        data = decode(bag)
        if all(len(stream) for stream in data):
            labels.append(bag.parent.parent.name)
            runs.append(resample(data))
        else:
            print(f'skipped {bag}: odom/gyro/command samples {[len(s) for s in data]}')
    return labels, runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bags', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, help='write the fitted response as JSON')
    parser.add_argument('--plot', type=Path)
    parser.add_argument('--cross-validate', action='store_true')
    args = parser.parse_args()
    labels, runs = load(args.bags)
    model = fit(runs)
    report(labels, runs, model)
    if args.cross_validate:
        cross_validate(labels, runs)
    if args.output:
        args.output.write_text(json.dumps(vars(model), indent=2) + '\n')
    if args.plot:
        plot(labels, runs, model, args.plot, fastest_turns(labels, runs))


if __name__ == '__main__':
    main()
