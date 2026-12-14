#!/usr/bin/env python3
"""Fit a steady-turn steering gain to independent VESC gyro and muxed commands."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d, maximum_filter1d
from scipy.optimize import least_squares

WB = 0.33
ANCHOR = 2.0  # m/s; not the controller's speed reference
DT = 0.02


def stamp(msg):
    h = msg.header.stamp
    return h.sec * 10**9 + h.nanosec


def decode(bag):
    drive, ack, odom, gyro = set(), [], [], []
    with bag.open('rb') as file:
        reader = make_reader(file, decoder_factories=[DecoderFactory()])
        t0 = reader.get_summary().statistics.message_start_time
        for _, channel, msg, obj in reader.iter_decoded_messages(
            topics=['/drive', '/ackermann_cmd', '/odom', '/sensors/imu/raw'],
        ):
            t = (stamp(obj) - t0) / 1e9
            if channel.topic == '/odom':
                odom.append((t, obj.twist.twist.linear.x))
            elif channel.topic == '/sensors/imu/raw':
                gyro.append((t, np.deg2rad(obj.angular_velocity.z)))
            else:
                key = (stamp(obj), obj.drive.steering_angle, obj.drive.speed)
                if channel.topic == '/drive':
                    drive.add(key)
                else:
                    # The actuator sees the mux output, not the original planner timestamp.
                    ack.append(((msg.log_time-t0)/1e9, key))
    return np.array(sorted(odom)), np.array(sorted(gyro)), np.array([
        (t, key[1], key[2], key in drive) for t,key in ack])


def sample_run(data, delay, *, steady=True):
    odom, gyro, ack = data
    t = np.arange(max(odom[0, 0], gyro[0, 0], ack[0, 0]+delay),
                  min(odom[-1, 0], gyro[-1, 0], ack[-1, 0]+delay), DT)
    wheel = np.interp(t, *odom.T)
    gyro_z = np.interp(t, *gyro.T)
    stopped = np.abs(wheel) < 0.03
    gyro_bias = np.median(gyro_z[stopped]) if stopped.any() else 0.
    rate = gaussian_filter1d(gyro_z - gyro_bias, 1.5)
    v = gaussian_filter1d(wheel, 2.)
    index = np.searchsorted(ack[:, 0], t - delay, side='right') - 1
    angle, cmd_speed, auto = ack[index, 1:].T
    recent = (t - delay - ack[index, 0]) <= 0.10
    # Require a continuous autonomous command around the observation.
    active = minimum_filter1d(auto * recent * (cmd_speed > 0.25), 11, mode='constant') > 0.5
    mask = active & (v >= 1.5) & (np.abs(angle) >= 0.07)
    if steady:
        # At least ~0.20 s with little steering or speed variation and below strong slip.
        steer_span = maximum_filter1d(angle, 11) - minimum_filter1d(angle, 11)
        speed_span = maximum_filter1d(v, 11) - minimum_filter1d(v, 11)
        mask &= (steer_span <= 0.09) & (speed_span <= 0.30) & (np.abs(rate*v) <= 3.5)
    return np.column_stack((t, v, angle, rate))[mask]


def design(rows, order):
    _, v, angle, _ = rows.T
    base = v * np.tan(angle) / WB
    dv = v - ANCHOR
    # Include speed-scaled steering trim, independent of the sign of the turn.
    return np.column_stack([v / WB] + [base * dv**i for i in range(order+1)])


def fit(rows, order):
    a = design(rows, order)
    return least_squares(lambda x: a @ x - rows[:, -1], [0., 1.] + [0.]*order,
                         loss='soft_l1', f_scale=0.22).x


def rmse(rows, params):
    return np.sqrt(np.mean((design(rows, len(params)-2) @ params - rows[:, -1])**2))


def subsets(rows):
    t, v, angle, _ = rows.T
    for lo, hi in ((1.5, 2.2), (2.2, 2.8), (2.8, 3.4), (3.4, 4.0), (4.0, 5.0)):
        at_speed = (v >= lo) & (v < hi)
        # Count contiguous fragments as well as samples; neighboring samples are correlated.
        q = t[at_speed]
        sections = 1 + np.count_nonzero(np.diff(q) > 0.08) if len(q) else 0
        print(f'  {lo:g}–{hi:g}: {np.sum(at_speed & (angle>0)):4d} L '
              f'{np.sum(at_speed & (angle<0)):4d} R ({sections} fragments)')


def compare(by_run, *, prefix):
    rows = np.concatenate(by_run)
    print(f'{prefix} fit, yaw-rate RMSE in rad/s')
    _, v, steer, rate = rows.T
    rational_yaw = v * np.tan(steer) / (WB + 0.012 * v**2)
    print(f'  nominal {rmse(rows, np.array([0., 1.])):.3f}; '
          f'fixed simple-mppi K=0.012 {np.sqrt(np.mean((rational_yaw-rate)**2)):.3f}')
    fits = [fit(rows, i) for i in range(3)]
    for i, params in enumerate(fits):
        train = rmse(rows, params)
        hold_fits = [fit(np.concatenate(by_run[:j] + by_run[j+1:]), i) for j in range(len(by_run))]
        hold = [rmse(r, p) for r, p in zip(by_run, hold_fits)]
        fast = [rmse(r[r[:, 1] >= 2.2], p) for r, p in zip(by_run, hold_fits) if (r[:, 1] >= 2.2).any()]
        print(f'  order {i}: params {np.round(params,4)}, pooled {train:.3f}, '
              f'leave one run out {np.round(hold, 3)}, above 2.2 m/s only {np.round(fast, 3)}')
    return fits


def make_plot(by_run, labels, fits, path):
    fig, ax = plt.subplots(figsize=(8.5, 4.7), layout='constrained')
    for label, data in zip(labels, by_run):
        _, v, angle, rate = data.T
        # Subtract common trim before dividing by the nominal steering response.
        gain = (rate * WB / v - fits[0][0]) / np.tan(angle)
        ax.scatter(v, gain, s=7, alpha=0.3, label=label)
    v = np.linspace(min(r[:, 1].min() for r in by_run), max(r[:, 1].max() for r in by_run), 200)
    for order, params in enumerate(fits):
        ax.plot(v, np.polynomial.polynomial.polyval(v-ANCHOR, params[1:]), lw=2,
                label=['constant fit', 'linear fit', 'quadratic fit'][order])
    ax.set(xlabel='Wheel speed (m/s)', ylabel='Observed yaw gain vs. kinematic model', ylim=(0, 2))
    ax.grid(alpha=.25)
    ax.legend(ncol=2)
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bags', nargs='+', type=Path)
    parser.add_argument('--delay', type=float, default=0.12)
    parser.add_argument('--plot', type=Path)
    args = parser.parse_args()
    data = [decode(p) for p in args.bags]
    labels = [p.parent.parent.name.split('_')[1] for p in args.bags]
    by_run = [sample_run(d, args.delay) for d in data]
    for label, rows in zip(labels, by_run):
        print(f'{label}: {len(rows)} qualifying samples')
        subsets(rows)
    fits = compare(by_run, prefix=f'Settled-turn, {args.delay:g} s delay')
    for delay in (0.10, 0.15):
        compare([sample_run(d, delay) for d in data], prefix=f'Delay sensitivity, {delay:g} s')
    broad = [sample_run(d, args.delay, steady=False) for d in data]
    print('Transient samples (speed/steering qualified, not used for the settled fit):')
    subsets(np.concatenate([r + np.array([j*1000, 0, 0, 0]) for j,r in enumerate(broad)]))
    if args.plot:
        make_plot(by_run, labels, fits, args.plot)


if __name__ == '__main__':
    main()
