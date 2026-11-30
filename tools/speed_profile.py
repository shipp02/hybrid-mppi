#!/usr/bin/env python3
"""Give a waypoint CSV a speed profile from its curvature and the car's measured limits.

Each point gets the highest speed that
  - keeps the lateral acceleration v^2 * curvature under --a-lat,
  - can still brake for what follows (--brake) and was reachable from before (--accel),
    both reduced where the tyres are already used for turning (friction circle),
  - starts braking --delay seconds early: the car acts on a command that much late.

    tools/speed_profile.py mppi/waypoints/levine_20261129.csv --v-max 4.0
    -> mppi/waypoints/levine_20261129_v4.0.csv, run it with
       ros2 launch hybrid_mppi car_launch.py track:=levine_20261129_v4.0.csv max_speed:=4.0

Limits measured with car_lab (docs/car_parameters.md): grip 3.7 m/s^2 lateral (calib grip,
2026-11-30, testmap floor), acceleration and braking 3.3 m/s^2. The defaults keep a margin.
"""
import argparse
from pathlib import Path

import numpy as np


def curvature(xy, span=0.4):
    """Curvature [1/m] at each point of a closed line: circle through points +-span m apart."""
    step = np.hypot(*(np.roll(xy, -1, 0) - xy).T)
    k = max(int(round(span / np.median(step))), 1)
    a, b, c = np.roll(xy, k, 0), xy, np.roll(xy, -k, 0)
    cross = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    sides = np.hypot(*(b - a).T) * np.hypot(*(c - b).T) * np.hypot(*(a - c).T)
    kappa = 2.0 * np.abs(cross) / np.maximum(sides, 1e-9)
    return np.convolve(np.r_[kappa[-k:], kappa, kappa[:k]], np.ones(2 * k + 1) / (2 * k + 1), 'valid')


def speed_profile(xy, v_max, a_lat, accel, brake, delay=0.0, v_min=0.5):
    """Speed [m/s] at each point of the closed line xy (N, 2)."""
    n = len(xy)
    step = np.hypot(*(np.roll(xy, -1, 0) - xy).T)      # point i -> i + 1
    kappa = curvature(xy)
    v = np.clip(np.sqrt(a_lat / np.maximum(kappa, 1e-6)), v_min, v_max)

    def left_over(i, limit):
        """Longitudinal acceleration the tyres still have at point i while turning."""
        used = min(v[i] ** 2 * kappa[i] / a_lat, 1.0)
        return limit * np.sqrt(1.0 - used ** 2)

    for i in range(2 * n - 1, -1, -1):                 # backward: brake in time for what follows
        j, nxt = i % n, (i + 1) % n
        v[j] = min(v[j], np.sqrt(v[nxt] ** 2 + 2.0 * left_over(nxt, brake) * step[j]))
    for i in range(2 * n):                             # forward: no faster than it can accelerate
        j, nxt = i % n, (i + 1) % n
        v[nxt] = min(v[nxt], np.sqrt(v[j] ** 2 + 2.0 * left_over(j, accel) * step[j]))
    if delay > 0.0:                                    # brake early: the lowest speed within v * delay ahead
        ahead = np.cumsum(np.r_[0.0, np.r_[step, step][:-1]])
        doubled = np.r_[v, v]
        v = np.array([doubled[i:i + n][ahead[i:i + n] - ahead[i] <= doubled[i] * delay].min() for i in range(n)])
    return v, kappa


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', type=Path, help='waypoints: x,y,v or x,y,yaw,v with a header line')
    ap.add_argument('--v-max', type=float, required=True, help='top speed on the straights [m/s]')
    ap.add_argument('--a-lat', type=float, default=3.0, help='lateral acceleration in corners [m/s^2] (grip 3.7)')
    ap.add_argument('--accel', type=float, default=2.5, help='acceleration [m/s^2] (measured 3.3)')
    ap.add_argument('--brake', type=float, default=2.0, help='braking [m/s^2] (measured 3.3)')
    ap.add_argument('--delay', type=float, default=0.2, help='command to motion [s]: braking starts this early')
    ap.add_argument('--out', type=Path, help='default: <name>_v<v-max>.csv next to the input')
    a = ap.parse_args()

    header = a.csv.read_text().splitlines()[0]
    rows = np.loadtxt(a.csv, delimiter=',', skiprows=1)
    closing = np.allclose(rows[0, :2], rows[-1, :2])   # some files repeat the first point at the end
    points = rows[:-1] if closing else rows
    v, kappa = speed_profile(points[:, :2], a.v_max, a.a_lat, a.accel, a.brake, a.delay)
    points[:, -1] = v
    out = a.out or a.csv.with_name(f'{a.csv.stem}_v{a.v_max:g}.csv')
    np.savetxt(out, np.vstack((points, points[:1])) if closing else points, delimiter=',', header=header,
               comments='', fmt='%.10f')

    step = np.hypot(*(np.roll(points[:, :2], -1, 0) - points[:, :2]).T)
    lap = float(np.sum(step / (0.5 * (v + np.roll(v, -1)))))
    print(f'{out}: {step.sum():.1f} m, lap {lap:.1f} s, speed {v.min():.2f} .. {v.max():.2f} m/s '
          f'(mean {step.sum() / lap:.2f}), tightest radius {1 / kappa.max():.2f} m, '
          f'lateral up to {np.max(v ** 2 * kappa):.2f} m/s^2')


if __name__ == '__main__':
    main()
