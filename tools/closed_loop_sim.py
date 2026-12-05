"""Closed-loop lap / obstacle check on a real map, without ROS or the car.

The real control_step drives a simulated car with the measured delays and limits
(car_lab, 2026-11-29/30): pose 0.02 s old, compute 0.012 s, servo and motor 0.10 s
late, steering rate 2.5 rad/s, acceleration and braking 3.3 m/s^2, lateral grip
3.7 m/s^2 (beyond it the car runs wide). The pose and the LiDAR are 0.27 m ahead of
the rear axle, as on the car. The LiDAR is ray-cast in the map (plus an optional
round obstacle of radius 0.15 m).

    python3 tools/closed_loop_sim.py --track testmap2_ring_v3.csv --max-speed 3 \\
        --map ../../map_waypoints/buffer/maps/testmap/testmap.yaml
    ... --box-s 5.5 --box-lat 0.1 --appear 1.5     # obstacle on the route at 5.5 m
    ... --set PROGRESS_WEIGHT=3 T=1024             # any MPPIConfig field
    # obstacles recorded on the car, as map points (three boxes in a row; the car stopped):
    python3 tools/closed_loop_sim.py --track houston2.csv --max-speed 5 --map .../houston2.yaml \\
        --obstacles tools/scenarios/houston2_three_boxes.npy --start-s 63.1 --start-speed 2.33 --until-s 7

Prints tracking error (rear axle, to the route), lap time, sliding, closest wall;
with an obstacle: passed / contact / stopped. Needs JAX, SciPy, Pillow, PyYAML.
"""
import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml
from PIL import Image
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'mppi' / 'test'))
sys.path.insert(0, str(ROOT / 'tools'))
from test_control_step import controller as c  # noqa: E402  (controller code without ROS)
from avoidance_sim import load_config  # noqa: E402

LEVER = 0.27                                      # rear axle -> LiDAR / pose point [m]
FRONT, REAR, HALF_WIDTH = 0.411, 0.084, 0.132     # body around the rear axle [m]
BEAMS = np.linspace(-2.3562, 2.3557, 811)         # SICK TiM5xx
STEPS = np.arange(0.05, 10.0, 0.025)
BOX_R = 0.15
H_SIM = 0.005                                     # plant time step [s]


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default=str(ROOT / 'config' / 'car_config.yaml'))
    ap.add_argument('--set', nargs='*', default=[], help='FIELD=value overrides of MPPIConfig')
    ap.add_argument('--track', default='testmap2_ring.csv', help='file in mppi/waypoints/ or a path')
    ap.add_argument('--map', required=True, help='map yaml (map_server format)')
    ap.add_argument('--max-speed', type=float, default=None, help='max_speed (default: config)')
    ap.add_argument('--speed-scale', type=float, default=1.0)
    ap.add_argument('--raw-speeds', action='store_true', help='use the route speeds as given (no feasible_speeds)')
    ap.add_argument('--laps', type=float, default=2.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--pose-age', type=float, default=0.02)
    ap.add_argument('--compute', type=float, default=0.012)
    ap.add_argument('--act-delay', type=float, default=0.10)
    ap.add_argument('--steer-rate', type=float, default=2.5)
    ap.add_argument('--grip', type=float, default=3.7, help='lateral acceleration limit [m/s^2], 0 = none')
    ap.add_argument('--understeer', type=float, default=0.012,
                    help="the simulated car's yaw rate is v tan(steering) / (WB + this x v^2); 0 = kinematic")
    ap.add_argument('--start-s', type=float, default=None, help='start this far along the route [m]')
    ap.add_argument('--start-speed', type=float, default=None)
    ap.add_argument('--box-s', type=float, default=None, help='obstacle at this arc length [m]')
    ap.add_argument('--box-lat', type=float, default=0.0, help='its offset from the route, + left [m]')
    ap.add_argument('--appear', type=float, default=None, help='it appears when the LiDAR is this close [m]')
    ap.add_argument('--obstacles', default='', help='.npy of (x, y) map points added to the map as obstacles')
    ap.add_argument('--until-s', type=float, default=None, help='with --obstacles: passed at this arc length [m]')
    ap.add_argument('--duration', type=float, default=14.0, help='with --obstacles: give up after this long [s]')
    ap.add_argument('--save', default='', help='write the per-tick log (.npy)')
    return ap.parse_args()


def main():
    a = parse()
    cfg, inflation, clearance_range = load_config(a.config)
    if a.max_speed is not None:
        cfg = replace(cfg, MAX_SPEED=a.max_speed)
    for kv in a.set:
        k, v = kv.split('=')
        cur = getattr(cfg, k)
        cfg = replace(cfg, **{k: (v == 'True') if isinstance(cur, bool)
                              else tuple(float(t) for t in v.split(',')) if isinstance(cur, tuple)
                              else type(cur)(v)})

    # route, as the node builds it
    path = Path(a.track) if Path(a.track).is_absolute() else ROOT / 'mppi' / 'waypoints' / a.track
    wp = np.loadtxt(path, delimiter=',', skiprows=1)
    d = np.diff(wp[:, :2], axis=0)
    yaw = np.append(np.arctan2(d[:, 1], d[:, 0]), np.arctan2(d[-1, 1], d[-1, 0]))
    v_route = np.minimum(wp[:, -1] * a.speed_scale, cfg.MAX_SPEED)
    if not a.raw_speeds:
        wanted, v_route = v_route, c.feasible_speeds(wp[:, :2], v_route, cfg)
        print(f'route speeds {wanted.min():.2f} .. {wanted.max():.2f} m/s, drivable {v_route.min():.2f} .. '
              f'{v_route.max():.2f} m/s (lowered at {np.mean(wanted - v_route > 0.05):.0%} of the points)')
    course = c.make_course(np.column_stack((wp[:, :2], yaw, v_route)))
    W = wp[np.r_[True, np.linalg.norm(np.diff(wp[:, :2], axis=0), axis=1) > 1e-6], :2]
    if np.linalg.norm(W[0] - W[-1]) < 1e-6:
        W = W[:-1]
    seg_vec = np.roll(W, -1, 0) - W
    seg = np.linalg.norm(seg_vec, axis=1)
    arc = np.r_[0.0, np.cumsum(seg)]
    lap = arc[-1]

    def project(px, py):
        """(arc length, signed lateral offset, + left) of a point on the route polyline."""
        q = np.array([px, py])
        t = np.clip(((q - W) * seg_vec).sum(1) / seg ** 2, 0.0, 1.0)
        foot = W + t[:, None] * seg_vec
        k = int(np.argmin(((q - foot) ** 2).sum(1)))
        normal = np.array([-seg_vec[k, 1], seg_vec[k, 0]]) / seg[k]
        return arc[k] + t[k] * seg[k], float((q - foot[k]) @ normal)

    def route_point(s, lateral=0.0):
        s %= lap
        k = max(int(np.searchsorted(arc, s)) - 1, 0)
        u = (s - arc[k]) / seg[k]
        h = np.arctan2(seg_vec[k, 1], seg_vec[k, 0])
        return W[k] + u * seg_vec[k] + lateral * np.array([-np.sin(h), np.cos(h)]), h

    # map
    meta = yaml.safe_load(open(a.map))
    img = np.array(Image.open(Path(a.map).parent / meta['image']).convert('L'))[::-1].astype(float)
    if meta.get('negate', 0):
        img = 255.0 - img
    occ = img < (1.0 - meta.get('occupied_thresh', 0.65)) * 255.0
    res = float(meta['resolution'])
    ox, oy = meta['origin'][:2]
    if a.obstacles:
        extra = np.load(a.obstacles)
        occ[((extra[:, 1] - oy) / res).astype(int), ((extra[:, 0] - ox) / res).astype(int)] = True
    wall_dist = distance_transform_edt(~occ) * res

    def cells(px, py):
        i = ((py - oy) / res).astype(int)
        j = ((px - ox) / res).astype(int)
        return np.clip(i, 0, occ.shape[0] - 1), np.clip(j, 0, occ.shape[1] - 1)

    bf = np.r_[np.linspace(-REAR, FRONT, 12), np.linspace(-REAR, FRONT, 12), np.full(6, FRONT), np.full(6, -REAR)]
    bl = np.r_[np.full(12, HALF_WIDTH), np.full(12, -HALF_WIDTH), np.linspace(-HALF_WIDTH, HALF_WIDTH, 6),
               np.linspace(-HALF_WIDTH, HALF_WIDTH, 6)]

    def wall_gap(x, y, th):
        bx = x + np.cos(th) * bf - np.sin(th) * bl
        by = y + np.sin(th) * bf + np.cos(th) * bl
        return float(wall_dist[cells(bx, by)].min())

    box = None if a.box_s is None else route_point(a.box_s, a.box_lat)[0]

    def box_gap(x, y, th):
        df = np.cos(th) * (box[0] - x) + np.sin(th) * (box[1] - y)
        dl = -np.sin(th) * (box[0] - x) + np.cos(th) * (box[1] - y)
        ex, ey = max(df - FRONT, -REAR - df, 0.0), max(abs(dl) - HALF_WIDTH, 0.0)
        return np.hypot(ex, ey) - BOX_R if (ex > 0 or ey > 0) else -BOX_R

    def lidar(lx, ly, th, with_box):
        ang = th + BEAMS
        px = lx + np.cos(ang)[:, None] * STEPS
        py = ly + np.sin(ang)[:, None] * STEPS
        i = ((py - oy) / res).astype(int)
        j = ((px - ox) / res).astype(int)
        inside = (i >= 0) & (i < occ.shape[0]) & (j >= 0) & (j < occ.shape[1])
        hit = np.zeros_like(inside)
        hit[inside] = occ[i[inside], j[inside]]
        rng = STEPS[np.where(hit.any(1), hit.argmax(1), len(STEPS) - 1)]
        if with_box:
            dx, dy = box[0] - lx, box[1] - ly
            b = dx * np.cos(ang) + dy * np.sin(ang)
            disc = b * b - (dx * dx + dy * dy - BOX_R ** 2)
            t = np.where((disc > 0) & (b > 0), b - np.sqrt(np.maximum(disc, 0.0)), np.inf)
            rng = np.minimum(rng, t)
        return rng.astype(np.float32)

    # controller
    grid = c.og.OccupancyGrid.create(width=3.0, height=7.0, middle=(1.5, 1.0), resolution=0.05, num_beams=811,
                                     inflation_radius=inflation, distance_cap=inflation + clearance_range)
    state = c.ControllerState(jax.random.PRNGKey(a.seed), jnp.zeros((cfg.H, cfg.NU)),
                              jnp.broadcast_to(jnp.array(cfg.U_STD), (cfg.H, cfg.NU)))
    nd = cfg.steering_delay_steps
    sent = c.SentSteeringHistory(nd, cfg.DT)
    period = cfg.control_period

    # plant: rear axle [x, y, yaw, v], steering angle
    s_start = a.start_s if a.start_s is not None else arc[3]
    p0, h0 = route_point(s_start)
    v0 = float(v_route[np.argmin(np.hypot(wp[:, 0] - p0[0], wp[:, 1] - p0[1]))])
    v0 = v0 if a.start_speed is None else a.start_speed
    x = np.array([p0[0], p0[1], h0, v0])
    delta, steer_target, speed_target, setpoint = 0.0, 0.0, v0, v0
    history, pending, log = [], [], []
    box_visible = a.appear is None
    t, next_tick, sliding, max_lat, replaced = 0.0, 0.0, 0, 0.0, 0
    progress, last_s = 0.0, project(*x[:2])[0]
    min_box, min_wall, min_speed, t_seen, verdict = np.inf, np.inf, np.inf, None, None
    route_time = lap / max(float(np.mean(v_route)), 0.3)
    t_end = a.laps * route_time * 1.6 + 2.0 if box is None else 14.0
    course_test = bool(a.obstacles) and a.until_s is not None
    if course_test:
        t_end, goal, t_pass = a.duration, (a.until_s - s_start) % lap, None
    wall0 = time.time()
    while t < t_end:
        if t >= next_tick - 1e-9:
            seen = x
            for ts, xs in reversed(history):
                if ts <= t - a.pose_age:
                    seen = xs
                    break
            pose = seen.copy()                                   # pose point = LiDAR
            pose[0] += LEVER * np.cos(seen[2])
            pose[1] += LEVER * np.sin(seen[2])
            ranges = lidar(pose[0], pose[1], pose[2], box is not None and box_visible)
            obs = c.ControlObservation(pose.astype(np.float32), ranges, np.float32(min(period, cfg.DT)),
                                       np.bool_(False), sent.prefix_at(int(round(t * 1e9))) if nd else None,
                                       pose[:3].astype(np.float32))
            result = c.control_step(state, obs, course, grid, cfg)
            state, grid = result.state, result.grid
            replaced += bool(result.one_side)
            accel, steer = (float(v) for v in result.action)
            setpoint, speed = c.speed_command(setpoint, pose[3], accel, cfg)
            if nd:
                sent.record(int(round((t + a.compute) * 1e9)), steer)
            pending.append((t + a.compute + a.act_delay, steer, speed))
            s_now, lateral = project(*x[:2])
            log.append((t, steer, speed, x[0], x[1], x[3], lateral, wall_gap(*x[:3])))
            next_tick += period
        while pending and pending[0][0] <= t:
            _, steer_target, speed_target = pending.pop(0)
        delta += np.clip(steer_target - delta, -a.steer_rate * H_SIM, a.steer_rate * H_SIM)
        dv = np.clip(speed_target - x[3], -3.3 * H_SIM, 3.3 * H_SIM)
        x[3] = max(x[3] + dv, 0.0)
        yaw_rate = x[3] * np.tan(delta) / (c.MPPIConfig().WB + a.understeer * x[3] ** 2)
        if a.grip > 0:   # friction ellipse: accelerating or braking leaves less for turning
            cap = a.grip * np.sqrt(max(1.0 - (dv / H_SIM / 4.4) ** 2, 0.0)) / max(x[3], 0.1)
            sliding += abs(yaw_rate) > cap
            yaw_rate = float(np.clip(yaw_rate, -cap, cap))
        max_lat = max(max_lat, abs(yaw_rate) * x[3])
        x[0] += x[3] * np.cos(x[2]) * H_SIM
        x[1] += x[3] * np.sin(x[2]) * H_SIM
        x[2] += yaw_rate * H_SIM
        history.append((t, x.copy()))
        history = history[-100:]
        s_now = project(*x[:2])[0]
        progress += (s_now - last_s + lap / 2) % lap - lap / 2
        last_s = s_now
        if course_test:
            min_wall = min(min_wall, wall_gap(*x[:3]))
            min_speed = min(min_speed, x[3])
            if progress >= goal:
                t_pass = t
                break
        elif box is None and progress >= a.laps * lap:
            break
        if box is not None:
            lx, ly = x[0] + LEVER * np.cos(x[2]), x[1] + LEVER * np.sin(x[2])
            if not box_visible and np.hypot(box[0] - lx, box[1] - ly) - BOX_R <= a.appear:
                box_visible = True
            if box_visible and t_seen is None:
                t_seen = t
            min_box = min(min_box, box_gap(*x[:3]))
            min_wall = min(min_wall, wall_gap(*x[:3]))
            if t_seen is not None:
                min_speed = min(min_speed, x[3])
            if verdict is None and (s_now - a.box_s + lap / 2) % lap - lap / 2 > 1.0:
                verdict = 'passed'
                t_end = min(t_end, t + 1.0)
        t += H_SIM

    L = np.array(log)
    run = L[:, 0] > 1.0
    e = np.abs(L[run, 6])
    print(f'{path.name} max_speed {cfg.MAX_SPEED:g} x{a.speed_scale:g} {" ".join(a.set)} | '
          f'lap {t / max(progress / lap, 1e-6):.2f} s ({progress / lap:.2f} laps in {t:.1f} s) | '
          f'speed mean {progress / t:.2f} max {L[:, 5].max():.2f} | '
          f'lateral mean {e.mean():.3f} p95 {np.percentile(e, 95):.3f} max {e.max():.3f} m | '
          f'sliding {100 * sliding * H_SIM / t:.1f} % | lateral accel max {max_lat:.2f} | '
          f'wall gap min {100 * L[run, 7].min():.0f} cm | mean replaced in {replaced}/{len(L)} ticks | '
          f'{time.time() - wall0:.0f} s')
    if box is not None:
        if min_box <= 0:
            verdict = 'CONTACT box'
        elif min_wall <= 0:
            verdict = 'CONTACT wall'
        elif verdict is None:
            verdict = 'stopped' if x[3] < 0.05 else 'not past'
        print(f'BOX s={a.box_s} lat={a.box_lat:+.2f} appear={a.appear} seed {a.seed}: {verdict:12s} '
              f'box gap {100 * min_box:5.1f} cm, wall gap {100 * min_wall:5.1f} cm, lowest speed {min_speed:.2f}')
    if course_test:
        verdict = ('CONTACT' if min_wall <= 0 else 'passed' if t_pass is not None
                   else 'stopped' if x[3] < 0.05 else 'not past')
        print(f'COURSE {Path(a.obstacles).stem} seed {a.seed}: {verdict:8s} '
              f'time {t if t_pass is None else t_pass:5.2f} s, lowest speed {min_speed:.2f}, '
              f'smallest gap {100 * min_wall:5.1f} cm, end at ({x[0]:.2f}, {x[1]:.2f}) heading {x[2]:+.2f}')
    if a.save:
        np.save(a.save, L)


if __name__ == '__main__':
    main()
