#!/usr/bin/env python3
"""Compare post-mux bicycle yaw prediction with PF heading change within one driving bout."""
import argparse
from pathlib import Path

from diagnose_kinematic_runs import ACK, ODOM, PF, load_run, plt
import numpy as np
import yaml


def held_value(t, stream, column):
    if not len(stream):
        return np.full_like(t, np.nan)
    idx = stream[:, 0].searchsorted(t, side='right') - 1
    age = t - stream[idx, 0]
    return np.where((idx >= 0) & (age < 0.15), stream[idx, column], np.nan)


def yaw_comparison(data, params, window):
    # Centered 100 ms heading difference avoids a causal filter's phase delay.
    t = np.arange(*window, 0.02)
    pose = data[PF]
    if len(pose) < 2:
        raise ValueError('Need PF odometry to estimate yaw response')
    yaw = np.unwrap(pose[:, 3])
    a, b = t - 0.05, t + 0.05
    observed = (np.interp(b, pose[:, 0], yaw) - np.interp(a, pose[:, 0], yaw))/0.1
    pose_ok = (a >= pose[0, 0]) & (b <= pose[-1, 0])
    for gap in np.flatnonzero(np.diff(pose[:, 0]) > 0.1):
        pose_ok &= ~((a < pose[gap+1, 0]) & (b > pose[gap, 0]))
    speed = held_value(t, data[ODOM], 1)
    lags = np.arange(0, 0.401, 0.01)
    delta = held_value(t[None, :] - lags[:, None], data[ACK], 2)
    predicted = speed * params['steering_curvature_gain'] * np.tan(delta + params['steering_offset']) / params['wb']
    valid = pose_ok & (speed > 1) & np.isfinite(predicted).all(axis=0)
    if valid.sum() < 50:
        raise ValueError('Need at least 1 s of valid forward motion above 1 m/s')
    predicted[:, ~valid] = np.nan
    observed[~valid] = np.nan
    rmse = np.sqrt(np.nanmean((predicted - observed)**2, axis=1))
    return t, observed, predicted, lags, rmse


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--window', type=float, nargs=2, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    cfg = yaml.safe_load((args.run/'car_config.yaml').read_text())
    params = next(iter(cfg.values()))['ros__parameters']
    t, yaw, model, lags, rmse = yaw_comparison(load_run(args.run), params, args.window)
    best = rmse.argmin()
    fig, (trace, cost) = plt.subplots(2, 1, layout='constrained')
    trace.plot(t, yaw, label='PF heading derivative')
    trace.plot(t, model[0], label='instantaneous bicycle')
    trace.plot(t, model[best], label=f'{lags[best]:.2f} s shifted steer')
    trace.set(xlabel='recorder time [s]', ylabel='yaw rate [rad/s]')
    trace.legend()
    cost.plot(lags, rmse)
    cost.set(xlabel='command-to-PF effective lag [s]', ylabel='yaw-rate RMSE [rad/s]')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    print(f'lag={lags[best]:.2f} s, RMSE {rmse[0]:.3f} -> {rmse[best]:.3f} rad/s')


if __name__ == '__main__':
    main()
