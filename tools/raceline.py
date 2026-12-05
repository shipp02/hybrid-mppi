"""Offline racing line: the line of least curvature inside the free corridor around a reference route.

Each round moves the current line sideways by an offset a(s) (control points, periodic cubic
spline) that minimises the squared curvature, curvature = k(s) + a''(s) to first order, while the
line stays `margin` metres from every wall of the map. A few rounds, each around the last line.
Lap time: the controller's own drivable speed profile (feasible_speeds, limits of car_config.yaml).
"""
import argparse, sys
from dataclasses import replace
from pathlib import Path
import numpy as np, yaml
from PIL import Image
from scipy.interpolate import CubicSpline
from scipy.ndimage import distance_transform_edt, minimum_filter1d, maximum_filter1d
from scipy.optimize import lsq_linear
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'mppi' / 'test')); sys.path.insert(0, str(ROOT / 'tools'))
from test_control_step import controller as c
from avoidance_sim import load_config

ap = argparse.ArgumentParser()
ap.add_argument('--map', required=True); ap.add_argument('--route', required=True)
ap.add_argument('--margin', type=float, default=0.45, help='line to wall, at least [m]')
ap.add_argument('--v-max', type=float, default=6.0); ap.add_argument('--spacing', type=float, default=0.5, help='control points [m]')
ap.add_argument('--emphasis', type=float, default=1.0, help='weight of the tightest bends against the rest (1 = plain least squares)')
ap.add_argument('--rounds', type=int, default=12); ap.add_argument('--out', required=True)
a = ap.parse_args()
cfg, _, _ = load_config(ROOT / 'config' / 'car_config.yaml'); cfg = replace(cfg, MAX_SPEED=a.v_max)
DS = 0.1

meta = yaml.safe_load(open(a.map)); img = np.array(Image.open(Path(a.map).parent / meta['image']).convert('L'))[::-1].astype(float)
occ = img < (1.0 - meta.get('occupied_thresh', 0.65)) * 255.0; free = img > (1.0 - meta.get('free_thresh', 0.196)) * 255.0
res = float(meta['resolution']); ox, oy = meta['origin'][:2]
wall = distance_transform_edt(free) * res            # distance to the nearest cell that is not known free

def wall_at(p):
    g = (np.atleast_2d(p) - (ox, oy)) / res - 0.5
    i0 = np.clip(np.floor(g[:, 1]).astype(int), 0, wall.shape[0] - 2); j0 = np.clip(np.floor(g[:, 0]).astype(int), 0, wall.shape[1] - 2)
    fy, fx = np.clip(g[:, 1] - i0, 0, 1), np.clip(g[:, 0] - j0, 0, 1)
    return wall[i0, j0] * (1 - fy) * (1 - fx) + wall[i0, j0 + 1] * (1 - fy) * fx + wall[i0 + 1, j0] * fy * (1 - fx) + wall[i0 + 1, j0 + 1] * fy * fx

def resample(xy):
    """Closed line -> points every DS, arc length, total length, left normals, signed curvature."""
    xy = xy[:-1] if np.allclose(xy[0], xy[-1]) else xy
    s = np.r_[0, np.cumsum(np.hypot(*(np.roll(xy, -1, 0) - xy).T))]; L = s[-1]
    sp = CubicSpline(s, np.vstack((xy, xy[:1])), bc_type='periodic'); n = int(round(L / DS)); u = np.arange(n) * L / n
    p, d, dd = sp(u), sp(u, 1), sp(u, 2); speed = np.linalg.norm(d, axis=1); t = d / speed[:, None]
    kappa = (d[:, 0] * dd[:, 1] - d[:, 1] * dd[:, 0]) / speed ** 3
    w = max(int(round(0.3 / DS)), 1); kappa = np.convolve(np.r_[kappa[-w:], kappa, kappa[:w]], np.ones(2 * w + 1) / (2 * w + 1), 'valid')
    return p, u, L, np.column_stack((-t[:, 1], t[:, 0])), kappa

def lap(xy):
    v = c.feasible_speeds(xy, np.full(len(xy), a.v_max), cfg); step = np.hypot(*(np.roll(xy, -1, 0) - xy).T)
    return float(np.sum(step / (0.5 * (v + np.roll(v, -1))))), v

K_CAR = np.tan(min(cfg.MAX_STEER, -cfg.MIN_STEER)) / cfg.WB
MAX_MOVE = 0.25                                         # per round [m]: the first-order curvature holds for small moves
steps = np.arange(0.0, MAX_MOVE + 1e-9, 0.01)

def describe(name, p):
    k = np.abs(resample(p)[4]); t, v = lap(p)
    print(f'{name}: lap {t:.2f} s, length {np.sum(np.hypot(*(np.roll(p, -1, 0) - p).T)):.1f} m, tightest radius {1 / k.max():.2f} m '
          f'(the car steers {1 / K_CAR:.2f} m), closest wall {wall_at(p).min():.2f} m, speed {v.min():.2f} .. {v.max():.2f} m/s')
    return t, v

route = np.loadtxt(a.route, delimiter=',', skiprows=1)[:, :2]
line = resample(route)[0]; reference = line.copy()
t0, v0 = describe('reference line ', line)
for rnd in range(a.rounds):
    p, s, L, nrm, kappa = resample(line); N = len(p)
    # how far each point may move left (+) and right (-) this round and stay `margin` from the walls
    def reach(sign):
        out = np.zeros(N)
        for i in range(N):
            ok = wall_at(p[i] + sign * steps[:, None] * nrm[i]) >= a.margin
            out[i] = steps[-1] if ok.all() else (steps[max(np.argmin(ok) - 1, 0)] if ok[0] else 0.0)
        return out
    w = int(round(0.3 / DS)); hi = minimum_filter1d(reach(+1.0), 2 * w + 1, mode='wrap'); lo = -minimum_filter1d(reach(-1.0), 2 * w + 1, mode='wrap')
    # a point already inside the margin may only move away from the wall
    K = int(round(L / a.spacing)); ctrl = np.arange(K) * N // K
    basis = np.array([CubicSpline(np.r_[s[ctrl], L], np.r_[np.eye(K)[k], np.eye(K)[k][0]], bc_type='periodic')(s) for k in range(K)]).T   # (N, K)
    d2 = (np.roll(basis, -1, 0) - 2 * basis + np.roll(basis, 1, 0)) / DS ** 2
    # weight the tight places more (fourth power of the curvature instead of the square), most of all
    # where the line is tighter than the car steers
    wgt = np.clip(np.abs(kappa) / np.mean(np.abs(kappa)), 1.0, a.emphasis)
    sol = lsq_linear(np.vstack((d2 * wgt[:, None], 0.02 * basis)), np.r_[-kappa * wgt, np.zeros(N)], bounds=(lo[ctrl] - 1e-6, np.maximum(hi[ctrl], lo[ctrl]) + 1e-6))
    move = basis @ sol.x; line = p + move[:, None] * nrm
    if rnd % 3 == 2 or np.abs(move).max() < 0.01: print(f'  round {rnd + 1}: largest move {np.abs(move).max():.3f} m, lap {lap(resample(line)[0])[0]:.2f} s, tightest radius {1 / np.abs(resample(line)[4]).max():.2f} m, closest wall {wall_at(line).min():.2f} m', flush=True)
    if np.abs(move).max() < 0.01: break
print(f'{rnd + 1} rounds, last move {np.abs(move).max():.3f} m')
t1, v1 = describe('least curvature', line)

p = resample(line)[0]; t1, v1 = lap(p); d = np.roll(p, -1, 0) - p; yaw = np.arctan2(d[:, 1], d[:, 0])
rows = np.column_stack((p, yaw, v1)); rows = np.vstack((rows, rows[:1]))
np.savetxt(a.out + '.csv', rows, delimiter=',', header='x,y,yaw,v', comments='', fmt='%.6f')
np.savez(a.out + '.npz', ref=reference, v0=v0, p1=p, v1=v1, occ=occ, res=res, ox=ox, oy=oy, margin=a.margin)
print('wrote', a.out + '.csv')
