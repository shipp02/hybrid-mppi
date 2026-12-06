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
    # rolling obstacle crossing left -> right across the track as the car approaches
    # (starts rolling so it reaches --box-lat-end --box-lead-time seconds before the
    # car's front bumper would reach the endpoint at its current speed):
    ... --box-s 15.0 --box-lat 0.25 --box-lat-end -0.90 --box-lat-speed 1.2 --box-lead-time 0.35
    # mirror (right -> left):
    ... --box-s 15.0 --box-lat -0.25 --box-lat-end 0.90 --box-lat-speed 1.2 --box-lead-time 0.35
    ... --set PROGRESS_WEIGHT=3 T=1024             # any MPPIConfig field
    # obstacles recorded on the car, as map points (three boxes in a row; the car stopped):
    python3 tools/closed_loop_sim.py --track houston2.csv --max-speed 5 --map .../houston2.yaml \\
        --obstacles tools/scenarios/houston2_three_boxes.npy --start-s 63.1 --start-speed 2.33 --until-s 7
    # another car 4 m ahead at 60 % of the route speeds; the LiDAR sees only the 12 cm
    # target at its rear axle (scans at 15 Hz, as on the car):
    ... --opponent-gap 4 --opponent-speed 0.6 --scan-rate 15 --set OPPONENT_AVOIDANCE=True
    # houston1 + houston2_raceline clean 1-lap baseline and rolling-box checks:
    python3 tools/closed_loop_sim.py --track houston2_raceline.csv --map ../../houston1.yaml --laps 1 --max-speed 5.0
    python3 tools/closed_loop_sim.py --track houston2_raceline.csv --map ../../houston1.yaml --start-s 59.0 --box-s 6.0 --box-lat -0.4 --box-lat-end 0.4 --box-lat-speed 1.0 --max-speed 5.0 --scan-rate 15
    python3 tools/closed_loop_sim.py --track houston2_raceline.csv --map ../../houston1.yaml --start-s 59.0 --box-s 6.0 --box-lat 0.4 --box-lat-end -0.4 --box-lat-speed 1.0 --max-speed 5.0 --scan-rate 15
    python3 tools/closed_loop_sim.py --track houston2_raceline.csv --map ../../houston1.yaml --start-s 59.0 --box-s 6.0 --box-lat -0.3 --box-lat-end 0.8 --box-lat-speed 1.2 --max-speed 6.5 --scan-rate 15
    python3 tools/closed_loop_sim.py --track houston2_raceline.csv --map ../../houston1.yaml --start-s 18.0 --box-s 27.0 --box-lat -0.5 --box-lat-end 0.5 --box-lat-speed 0.8 --max-speed 5.0 --scan-rate 15
    # late-crossing / chase stress tests (needs 2D obstacle velocity prediction to switch cleanly):
    python3 tools/closed_loop_sim.py --track houston2_raceline.csv --map ../../houston1.yaml --start-s 59.0 --box-s 6.0 --box-lat -0.2 --box-lat-end 0.8 --box-lat-speed 1.0 --box-lead-time 0.15 --max-speed 5.0 --scan-rate 15
    python3 tools/closed_loop_sim.py --track houston2_raceline.csv --map ../../houston1.yaml --start-s 59.0 --box-s 6.0 --box-lat -0.5 --box-lat-end 0.5 --box-lat-speed 1.0 --box-lead-time 0.0 --max-speed 5.0 --scan-rate 15
    python3 tools/closed_loop_sim.py --track houston2_raceline.csv --map ../../houston1.yaml --start-s 59.0 --box-s 6.0 --box-lat 0.5 --box-lat-end -0.5 --box-lat-speed 1.0 --box-lead-time 0.0 --max-speed 5.0 --scan-rate 15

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
from opponent_tracker import OpponentTracker  # noqa: E402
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
    ap.add_argument('--box-lat-end', type=float, default=None,
                    help='target lateral offset [m] when rolling across the track (default: stay at --box-lat)')
    ap.add_argument('--box-lat-speed', type=float, default=0.0,
                    help='lateral rolling speed [m/s] toward --box-lat-end (0 = stationary)')
    ap.add_argument('--box-lead-time', type=float, default=0.35,
                    help='start rolling when TTC to the endpoint <= cross_time + this [s]')
    ap.add_argument('--box-lead-jitter', type=float, default=0.0,
                    help='optional uniform +-jitter [s] on --box-lead-time (uses --seed)')
    ap.add_argument('--box-roll-at', type=float, default=None,
                    help='start rolling when front bumper is this close [m] to the endpoint (overrides TTC)')
    ap.add_argument('--appear', type=float, default=None, help='it appears when the LiDAR is this close [m]')
    ap.add_argument('--obstacles', default='', help='.npy of (x, y) map points added to the map as obstacles')
    ap.add_argument('--until-s', type=float, default=None, help='with --obstacles: passed at this arc length [m]')
    ap.add_argument('--duration', type=float, default=14.0,
                    help='with --obstacles or --box-s: give up after this long [s]')
    ap.add_argument('--opponent-gap', type=float, default=None,
                    help='another car starts this far ahead on the route [m]')
    ap.add_argument('--opponent-speed', type=float, default=0.6, help='its speed, as a share of the route speeds')
    ap.add_argument('--opponent-lat', type=float, default=0.0, help='its offset from the route, + left [m]')
    ap.add_argument('--scan-rate', type=float, default=0.0, help='LiDAR scans per second; 0 = one per control tick')
    ap.add_argument('--duration-opponent', type=float, default=25.0, help='with an opponent: stop after this long [s]')
    ap.add_argument('--save', default='', help='write the per-tick log (.npy)')
    a = ap.parse_args()
    if a.box_lat_speed < 0:
        ap.error('--box-lat-speed must be nonnegative')
    if a.box_lead_jitter < 0:
        ap.error('--box-lead-jitter must be nonnegative')
    if a.box_roll_at is not None and a.box_roll_at < 0:
        ap.error('--box-roll-at must be nonnegative')
    return a


def effective_lead_time(lead_time, jitter, seed):
    """Return --box-lead-time with optional deterministic per-seed uniform jitter."""
    if jitter <= 0.0:
        return lead_time
    return lead_time + float(np.random.default_rng(seed).uniform(-jitter, jitter))


def should_start_rolling(x, s_now, lap, box_s, box_end, cross_time, lead_time, roll_at):
    """Check whether the obstacle should start rolling toward `box_end` on this step."""
    ahead_s = (box_s - s_now) % lap
    if not (0.0 < ahead_s < 0.5 * lap):
        return False, np.inf, np.inf
    front_x = x[0] + FRONT * np.cos(x[2])
    front_y = x[1] + FRONT * np.sin(x[2])
    dist_to_end = max(float(np.hypot(box_end[0] - front_x, box_end[1] - front_y)) - BOX_R, 0.0)
    ttc = dist_to_end / max(float(x[3]), 0.1)
    trigger = dist_to_end <= roll_at if roll_at is not None else ttc <= cross_time + lead_time
    return trigger, dist_to_end, ttc


def advance_box_lat(lat_now, lat_end, lat_speed, dt):
    """Move lateral offset toward `lat_end` at `lat_speed`, clamping at `lat_end`."""
    delta = lat_end - lat_now
    step = lat_speed * dt
    if abs(delta) <= step:
        return lat_end, True
    return lat_now + np.copysign(step, delta), False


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
    if open(path).readline().strip().replace(' ', '').lower().endswith('speed_ratio'):
        params = yaml.safe_load(open(a.config))['mppi_node']['ros__parameters']
        low, high = params.get('raceline_v_min', 1.5), params.get('raceline_v_max', 7.6)
        wp[:, -1] = low + wp[:, -1] * (high - low)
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

    box_lat_end = a.box_lat if a.box_lat_end is None else a.box_lat_end
    box_lat_now = a.box_lat
    box_crossing = a.box_s is not None and a.box_lat_speed > 0.0 and not np.isclose(box_lat_end, a.box_lat)
    box = None if a.box_s is None else route_point(a.box_s, box_lat_now)[0]
    box_end = None if a.box_s is None else route_point(a.box_s, box_lat_end)[0]
    box_cross_time = abs(box_lat_end - a.box_lat) / a.box_lat_speed if box_crossing else 0.0
    box_lead_time = effective_lead_time(a.box_lead_time, a.box_lead_jitter, a.seed)

    def box_gap(x, y, th):
        df = np.cos(th) * (box[0] - x) + np.sin(th) * (box[1] - y)
        dl = -np.sin(th) * (box[0] - x) + np.cos(th) * (box[1] - y)
        ex, ey = max(df - FRONT, -REAR - df, 0.0), max(abs(dl) - HALF_WIDTH, 0.0)
        return np.hypot(ex, ey) - BOX_R if (ex > 0 or ey > 0) else -BOX_R

    TARGET = 0.06                                   # half side of the opponent's LiDAR target [m]
    opponent_s = None if a.opponent_gap is None else 0.0   # set at the start, below
    outline = np.column_stack((bf, bl))             # points on a car body, rear-axle frame

    def opponent_pose(s):
        position, heading = route_point(s, a.opponent_lat)
        return position[0], position[1], heading

    def opponent_speed(s):
        position = route_point(s)[0]
        return a.opponent_speed * float(v_route[np.argmin(np.hypot(wp[:, 0] - position[0], wp[:, 1] - position[1]))])

    def to_frame(points, x, y, th):
        dx, dy = points[:, 0] - x, points[:, 1] - y
        return np.column_stack((np.cos(th) * dx + np.sin(th) * dy, -np.sin(th) * dx + np.cos(th) * dy))

    def to_map(points, x, y, th):
        return np.column_stack((x + np.cos(th) * points[:, 0] - np.sin(th) * points[:, 1],
                                y + np.sin(th) * points[:, 0] + np.cos(th) * points[:, 1]))

    def body_distance(points):
        """Distance of rear-axle-frame points to the car body around that axle."""
        along = np.maximum(np.maximum(points[:, 0] - FRONT, -REAR - points[:, 0]), 0.0)
        return np.hypot(along, np.maximum(np.abs(points[:, 1]) - HALF_WIDTH, 0.0))

    def opponent_gap(x, y, th, other):
        """Smallest distance between the two car bodies (outline points of each against the other)."""
        mine, theirs = to_map(outline, x, y, th), to_map(outline, *other)
        return float(min(body_distance(to_frame(theirs, x, y, th)).min(),
                         body_distance(to_frame(mine, *other)).min()))

    def target_ranges(lx, ly, ang, other):
        """Range of each beam to the opponent's target (a square at its rear axle), inf = missed."""
        origin = to_frame(np.array([[lx, ly]]), *other)[0]
        c, s_ = np.cos(ang - other[2]), np.sin(ang - other[2])
        with np.errstate(divide='ignore', invalid='ignore'):
            tx = np.stack(((-TARGET - origin[0]) / c, (TARGET - origin[0]) / c))
            ty = np.stack(((-TARGET - origin[1]) / s_, (TARGET - origin[1]) / s_))
        near = np.maximum(np.nanmin(tx, 0), np.nanmin(ty, 0))
        far = np.minimum(np.nanmax(tx, 0), np.nanmax(ty, 0))
        return np.where((far >= near) & (near > 0), near, np.inf)

    def lidar(lx, ly, th, with_box, box_pos=None):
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
            bx, by = box if box_pos is None else box_pos
            dx, dy = bx - lx, by - ly
            b = dx * np.cos(ang) + dy * np.sin(ang)
            disc = b * b - (dx * dx + dy * dy - BOX_R ** 2)
            t = np.where((disc > 0) & (b > 0), b - np.sqrt(np.maximum(disc, 0.0)), np.inf)
            rng = np.minimum(rng, t)
        if opponent_s is not None:
            rng = np.minimum(rng, target_ranges(lx, ly, ang, opponent_pose(opponent_s)))
        return rng.astype(np.float32)

    # controller
    grid = c.og.OccupancyGrid.create(width=3.0, height=7.0, middle=(1.5, 1.0), resolution=0.05, num_beams=811,
                                     inflation_radius=inflation, distance_cap=inflation + clearance_range)
    state = c.ControllerState(jax.random.PRNGKey(a.seed), jnp.zeros((cfg.H, cfg.NU)),
                              jnp.broadcast_to(jnp.array(cfg.U_STD), (cfg.H, cfg.NU)),
                              jnp.int32(0))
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
    history, box_history, pending, log, diag_log = [], [], [], [], []
    box_visible = a.appear is None
    box_rolling, box_settled = False, not box_crossing
    t_roll, roll_dist, roll_ttc, t_settled, t_at_box = None, None, None, None, None
    if opponent_s is not None:
        opponent_s = s_start + a.opponent_gap
    tracker = OpponentTracker(wp[:, :2]) if cfg.OPPONENT_AVOIDANCE else None
    scan, next_scan, min_opponent, t_ahead, opponent_log, closest = None, 0.0, np.inf, None, [], None
    t, next_tick, sliding, max_lat, replaced = 0.0, 0.0, 0, 0.0, 0
    progress, last_s = 0.0, project(*x[:2])[0]
    min_box, min_wall, min_speed, t_seen, verdict = np.inf, np.inf, np.inf, None, None
    route_time = lap / max(float(np.mean(v_route)), 0.3)
    t_end = a.laps * route_time * 1.6 + 2.0 if box is None else a.duration
    if opponent_s is not None:
        t_end = a.duration_opponent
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
            if scan is None or not a.scan_rate or t >= next_scan - 1e-9:
                box_seen = box
                for ts, bs in reversed(box_history):
                    if ts <= t - a.pose_age:
                        box_seen = bs
                        break
                ranges = lidar(pose[0], pose[1], pose[2], box is not None and box_visible, box_seen)
                if tracker is not None:
                    ranges = tracker.observe(t - a.pose_age, ranges, BEAMS[0], BEAMS[1] - BEAMS[0], pose[:3])
                scan = (ranges, pose[:3].astype(np.float32))
                next_scan += 1.0 / a.scan_rate if a.scan_rate else 0.0
            tracked = None if tracker is None else tracker.opponent_at(t - a.pose_age)
            obs = c.ControlObservation(pose.astype(np.float32), scan[0], np.float32(min(period, cfg.DT)),
                                       np.bool_(False), sent.prefix_at(int(round(t * 1e9))) if nd else None,
                                       scan[1], tracked)
            result = c.control_step(state, obs, course, grid, cfg)
            state, grid = result.state, result.grid
            replaced += bool(result.one_side)
            if result.diagnostics is not None:
                d = result.diagnostics
                diag_log.append((
                    int(d.committed_side), bool(d.mode_switch), bool(d.std_reset),
                    float(d.mode_cost_gap), float(d.route_weight), float(d.escape_weight),
                    float(d.min_clearance),
                ))
            accel, steer = (float(v) for v in result.action)
            setpoint, speed = c.speed_command(setpoint, pose[3], accel, cfg)
            if nd:
                sent.record(int(round((t + a.compute) * 1e9)), steer)
            pending.append((t + a.compute + a.act_delay, steer, speed))
            s_now, lateral = project(*x[:2])
            log.append((t, steer, speed, x[0], x[1], x[3], lateral, wall_gap(*x[:3])))
            if opponent_s is not None:
                seen_at = np.full(3, np.nan) if tracked is None or tracked[3] < 0.5 else tracked[:3]
                opponent_log.append((t, *opponent_pose(opponent_s)[:2], opponent_speed(opponent_s), *seen_at))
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
        if box is not None:
            box_history.append((t, box.copy()))
            box_history = box_history[-100:]
        s_now = project(*x[:2])[0]
        progress += (s_now - last_s + lap / 2) % lap - lap / 2
        last_s = s_now
        if course_test:
            min_wall = min(min_wall, wall_gap(*x[:3]))
            min_speed = min(min_speed, x[3])
            if progress >= goal:
                t_pass = t
                break
        elif box is None and opponent_s is None and progress >= a.laps * lap:
            break
        if opponent_s is not None:
            opponent_s += opponent_speed(opponent_s) * H_SIM
            gap_now = opponent_gap(*x[:3], opponent_pose(opponent_s))
            if gap_now < min_opponent:
                min_opponent, closest = gap_now, (
                    t, x[3], opponent_speed(opponent_s),
                    *to_frame(np.array([opponent_pose(opponent_s)[:2]]), *x[:3])[0])
            min_wall = min(min_wall, wall_gap(*x[:3]))
            lead = (s_now - opponent_s + lap / 2) % lap - lap / 2
            if t_ahead is None and lead > FRONT + REAR + 1.0:
                t_ahead = t
            if t_ahead is not None and t > t_ahead + 3.0:
                break
        if box is not None:
            lx, ly = x[0] + LEVER * np.cos(x[2]), x[1] + LEVER * np.sin(x[2])
            if not box_visible and np.hypot(box[0] - lx, box[1] - ly) - BOX_R <= a.appear:
                box_visible = True
            if box_visible and t_seen is None:
                t_seen = t
            if box_crossing and box_visible and not box_rolling:
                trigger, dist_now, ttc_now = should_start_rolling(
                    x, s_now, lap, a.box_s, box_end, box_cross_time, box_lead_time, a.box_roll_at)
                if trigger:
                    box_rolling, t_roll, roll_dist, roll_ttc = True, t, dist_now, ttc_now
            if box_rolling and not box_settled:
                box_lat_now, box_settled = advance_box_lat(box_lat_now, box_lat_end, a.box_lat_speed, H_SIM)
                box = route_point(a.box_s, box_lat_now)[0]
                if box_settled:
                    t_settled = t
            if t_at_box is None and box_rolling and (s_now + FRONT + BOX_R - a.box_s + lap / 2) % lap - lap / 2 >= 0.0:
                t_at_box = t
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
    if diag_log:
        D = np.array(diag_log, dtype=float)
        sides, switches, resets = D[:, 0], int(D[:, 1].sum()), int(D[:, 2].sum())
        obs = np.abs(sides) > 0.5
        gaps = D[np.isfinite(D[:, 3]), 3]
        mr, me = float(D[:, 4].mean()), float(D[:, 5].mean())
        obs_str = (
            f' | (obs): exploit={100*(1 - D[obs, 4].mean() - D[obs, 5].mean()):.1f}% '
            f'route={100*D[obs, 4].mean():.1f}% escape={100*D[obs, 5].mean():.1f}%'
            if obs.any() else ''
        )
        gap_str = (
            f'cost_gap p50={np.median(gaps):.1f} p95={np.percentile(gaps, 95):.1f} (n={len(gaps)})'
            if gaps.size else 'cost_gap n/a'
        )
        print(f'Multi-modal: committed={100*obs.mean():.1f}% (L {100*(sides > 0.5).mean():.1f}%, '
              f'R {100*(sides < -0.5).mean():.1f}%) | switches={switches} | std_resets={resets} | '
              f'weights (all): exploit={100*(1 - mr - me):.1f}% route={100*mr:.1f}% escape={100*me:.1f}%'
              f'{obs_str} | {gap_str} | min_clearance min={100*D[:, 6].min():.1f} cm '
              f'p5={100*np.percentile(D[:, 6], 5):.1f} cm')
    if box is not None:
        if min_box <= 0:
            verdict = 'CONTACT box'
        elif min_wall <= 0:
            verdict = 'CONTACT wall'
        elif verdict is None:
            verdict = 'stopped' if x[3] < 0.05 else 'not past'
        lat_desc = f'{a.box_lat:+.2f}->{box_lat_end:+.2f}@{a.box_lat_speed:.2f}' if box_crossing else f'{a.box_lat:+.2f}'
        roll_desc = ''
        if box_crossing:
            if t_roll is None:
                roll_desc = ' | never rolled'
            else:
                settled_str = f'{t_settled:.2f}s' if t_settled is not None else 'moving'
                arrive_str = f', bumper@box={t_at_box:.2f}s' if t_at_box is not None else ''
                roll_desc = f' | roll t={t_roll:.2f}s (dist={roll_dist:.2f}m, ttc={roll_ttc:.2f}s) -> end@{settled_str}{arrive_str}'
        print(f'BOX s={a.box_s} lat={lat_desc} appear={a.appear} seed {a.seed}: {verdict:12s} '
              f'box gap {100 * min_box:5.1f} cm, wall gap {100 * min_wall:5.1f} cm, lowest speed {min_speed:.2f}{roll_desc}')
    if opponent_s is not None:
        O = np.array(opponent_log)
        seen = np.isfinite(O[:, 4])
        error = np.hypot(O[seen, 1] - O[seen, 4], O[seen, 2] - O[seen, 5])
        verdict = ('CONTACT car' if min_opponent <= 0 else 'CONTACT wall' if min_wall <= 0
                   else 'passed' if t_ahead is not None else 'behind')
        print(f'OPPONENT gap {a.opponent_gap:g} m, speed x{a.opponent_speed:g}, lat {a.opponent_lat:+.2f}, '
              f'seed {a.seed}: {verdict:12s} '
              f'{"ahead after %5.2f s" % t_ahead if t_ahead is not None else "never ahead      "}, '
              f'car gap {100 * min_opponent:5.1f} cm, wall gap {100 * min_wall:5.1f} cm, '
              f'tracked {np.mean(seen):.0%} of the time, position error '
              f'{100 * np.median(error) if seen.any() else float("nan"):.0f} cm median, '
              f'our speed mean {L[:, 5].mean():.2f} | closest at {closest[0]:.2f} s: our speed {closest[1]:.2f}, '
              f'its speed {closest[2]:.2f}, its rear axle {closest[3]:+.2f} m ahead and {closest[4]:+.2f} m left of ours')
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
