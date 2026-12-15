"""Drive the corridor controller past parked cars in f1tenth_gym.

A parked F1TENTH car is drawn into a copy of the map, so the gym's collision check and the
planner's LiDAR both see it. The car starts from rest some metres before it on the route, with the
planner, tracker and plant of gym_speed_sweep.py. Body gaps are measured from the driven poses.
"""
import argparse
import csv
import json
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image
from scipy.ndimage import distance_transform_edt

import gym_speed_sweep as sweep
import sim_corridor_suite as suite
import sim_kinematic_corridor as sim
import acados_tracker
import plan_alignment
from yaw_response import YawResponse

# Body around the PF/LiDAR point [m], the same for the driven and the parked car
FRONT, REAR, HALF_WIDTH = 0.13, 0.37, 0.155
SOFT_RADIUS = .05    # circle kept on a closed step by --tail soft [m], one grid cell
CORNER_ACCEL = 1.6   # course_lat_accel_max of the car config
APPROACH = 7.        # start this far before the first parked car [m along route]
BEYOND = 2.5         # past the last parked car this far counts as passed [m along route]


@dataclass(frozen=True)
class ParkedCar:
    station: float          # route distance from the sim start pose [m]
    offset: float = 0.      # left of the route [m]
    angle: float = 0.       # heading against the route [deg]


SCENARIOS = {
    'straight-center': [ParkedCar(10.)],
    'straight-left': [ParkedCar(10., .3)],
    'straight-right': [ParkedCar(10., -.3)],
    'straight-far': [ParkedCar(40.)],
    'straight-angled': [ParkedCar(40., 0., 45.)],
    'corner-a-entry': [ParkedCar(20.)],
    'corner-a-apex': [ParkedCar(22.)],
    'corner-b-apex': [ParkedCar(29.9)],
    'corner-b-exit': [ParkedCar(31.5)],
    'corner-c-apex': [ParkedCar(52.9)],
    'slalom': [ParkedCar(10., .25), ParkedCar(13.5, -.25)],
    'blocked': [ParkedCar(10., -.5), ParkedCar(10.), ParkedCar(10., .5)],   # no way through
}


class Route:
    """The reference line addressed by distance from the sim start pose."""

    def __init__(self, points, origin):
        self.points = points
        steps = np.linalg.norm(np.diff(points[:, :2], axis=0, append=points[:1, :2]), axis=1)
        self.length = steps.sum()
        along = np.r_[0., np.cumsum(steps[:-1])]
        start = np.argmin(np.linalg.norm(points[:, :2]-origin, axis=1))
        self.stations = (along-along[start]) % self.length

    def pose(self, station, offset=0., angle=0.):
        """[x, y, yaw] beside the route."""
        gap = (self.stations-station+self.length/2) % self.length-self.length/2
        x, y, tangent = self.points[np.argmin(np.abs(gap)), :3]
        return np.array([x-offset*np.sin(tangent), y+offset*np.cos(tangent),
                         tangent+np.deg2rad(angle)])

    def progress(self, xy, start_station):
        """Distance travelled along the route from start_station, per pose."""
        nearest = np.argmin(np.linalg.norm(xy[:, None]-self.points[None, :, :2], axis=2), axis=1)
        turns = np.unwrap(self.stations[nearest]*2*np.pi/self.length)
        return (turns-turns[0])*self.length/(2*np.pi) + (
            (self.stations[nearest[0]]-start_station+self.length/2) % self.length-self.length/2)


def body_outline(poses, spacing=.02):
    """World points on the body edge for each [x, y, yaw]; shape (poses, points, 2)."""
    long = np.arange(-REAR, FRONT+1e-9, spacing)
    wide = np.arange(-HALF_WIDTH, HALF_WIDTH+1e-9, spacing)
    local = np.concatenate([
        np.column_stack((long, np.full(long.size, side))) for side in (-HALF_WIDTH, HALF_WIDTH)] + [
        np.column_stack((np.full(wide.size, end), wide)) for end in (-REAR, FRONT)])
    c, s = np.cos(poses[:, 2])[:, None], np.sin(poses[:, 2])[:, None]
    return np.stack((poses[:, 0:1]+c*local[:, 0]-s*local[:, 1],
                     poses[:, 1:2]+s*local[:, 0]+c*local[:, 1]), axis=2)


def depth_outside(points, car_pose):
    """Signed distance of world points from a body rectangle (< 0: inside it)."""
    c, s = np.cos(car_pose[2]), np.sin(car_pose[2])
    delta = points-car_pose[:2]
    forward = c*delta[..., 0]+s*delta[..., 1]
    left = -s*delta[..., 0]+c*delta[..., 1]
    ahead = np.maximum(forward-FRONT, -REAR-forward)
    aside = np.abs(left)-HALF_WIDTH
    outside = np.hypot(np.maximum(ahead, 0), np.maximum(aside, 0))
    return np.where((ahead < 0) & (aside < 0), np.maximum(ahead, aside), outside)


def car_gap(poses, parked):
    """Smallest distance between the driven body and any parked body, per pose."""
    mine = body_outline(poses)
    gaps = []
    for other in parked:
        theirs = body_outline(other[None])[0]
        forward = np.array([depth_outside(mine, other).min(axis=1),
                            [depth_outside(theirs, pose).min() for pose in poses]])
        gaps.append(forward.min(axis=0))
    return np.min(gaps, axis=0)


class WallField:
    """Distance to the walls of the map without any parked car."""

    def __init__(self, laser):
        self.origin, self.res = np.asarray(laser.origin), laser.res
        self.distance = distance_transform_edt(~laser.occupied)*laser.res

    def gap(self, poses):
        cells = np.floor((body_outline(poses)-self.origin)/self.res).astype(int)
        j = cells[..., 0].clip(0, self.distance.shape[1]-1)
        i = cells[..., 1].clip(0, self.distance.shape[0]-1)
        return self.distance[i, j].min(axis=1)


def write_map_with_cars(map_path, parked, output):
    """Copy of the map with every parked body filled in; returns its yaml path."""
    meta = yaml.safe_load(map_path.read_text())
    image = np.array(Image.open(map_path.parent/meta['image']))[::-1].copy()
    origin, res = np.asarray(meta['origin'][:2]), meta['resolution']
    rows, columns = np.indices(image.shape)
    centers = np.stack((columns, rows), axis=2)*res+origin+res/2
    for pose in parked:
        image[depth_outside(centers, pose) < res/2] = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image[::-1]).save(output.with_suffix('.pgm'))
    meta['image'] = output.with_suffix('.pgm').name
    output.with_suffix('.yaml').write_text(yaml.safe_dump(meta))
    return output.with_suffix('.yaml')


def build_tracker(cfg, params, args):
    sim.AcadosTracker(cfg, max_steer_rate=params['tracker_max_steer_rate'],
                      export_directory=args.solver, generate=True)


def run_scenario(name, speed, seed, args):
    """One approach to the parked cars; returns the trace and the scene it was driven in."""
    base, params, points, _ = suite.load_setup(argparse.Namespace(
        config=args.config, map=args.map, speed=speed))
    cfg = sweep.case_config(base, speed, CORNER_ACCEL, base.STEERING_CURVATURE_GAIN)
    route = Route(points, args.origin)
    cars = SCENARIOS[name]
    parked = [route.pose(car.station, car.offset, car.angle) for car in cars]
    map_path = write_map_with_cars(args.map, parked, args.output/'maps'/name)
    start_station = cars[0].station-APPROACH
    sim.START = np.append(route.pose(start_station), 0.)
    args.seed = seed
    plant = sweep.make_plant(cfg, map_path, args.yaw, args.delay, 'gym')
    trace, outcome = sweep.drive(cfg, params, points, sim.LaserMap(map_path), args, plant)
    finish = cars[-1].station-start_station+BEYOND
    return trace, outcome, route, parked, start_station, finish


def evaluate(trace, outcome, route, parked, start_station, finish, walls):
    """Trace cut where the car got past, and what happened up to there."""
    xy = trace[:, [sweep.COL['x'], sweep.COL['y']]]
    progress = route.progress(xy, start_station)
    done = np.flatnonzero(progress >= finish)
    trace = trace[:done[0]+1] if done.size else trace
    poses = trace[:, [sweep.COL[name] for name in ('x', 'y', 'yaw')]]
    gap, wall = car_gap(poses, parked), walls.gap(poses)
    speed = trace[:, sweep.COL['speed']]
    closest = int(np.argmin(gap))
    if gap.min() <= 0:
        result = 'hit-car'
    elif done.size:
        result = 'passed'
    elif outcome == 'crash':
        # the gym's check has a margin and does not say what it saw: name the nearer one
        result = 'hit-car' if gap.min() < wall.min() else 'hit-wall'
    else:
        result = 'stopped' if outcome == 'stuck' else 'timeout'
    return trace, {
        'result': result,
        'min_car_gap_m': round(float(gap.min()), 3),
        'min_wall_gap_m': round(float(wall.min()), 3),
        'speed_at_closest_mps': round(float(speed[closest]), 2),
        'min_speed_after_start_mps': round(float(speed[progress[:len(trace)] > 3].min(initial=speed.max())), 2),
        'peak_speed_mps': round(float(speed.max()), 2),
        'peak_cte_m': round(float(np.abs(trace[:, sweep.COL['cte']]).max()), 3),
        'rejected_ticks': int(trace[:, sweep.COL['rejected']].sum()),
        'seconds': round(float(trace[-1, sweep.COL['t']]), 2),
    }


def plot_scenario(name, runs, route, parked, args):
    """Map around the parked cars with every run's path, and each run's speed."""
    laser = sim.LaserMap(args.map)
    fig, axes = plt.subplots(1, len(args.speeds), figsize=(6*len(args.speeds), 5.5),
                             layout='constrained', squeeze=False)
    extent = [laser.origin[0], laser.origin[0]+laser.occupied.shape[1]*laser.res,
              laser.origin[1], laser.origin[1]+laser.occupied.shape[0]*laser.res]
    center = np.mean(parked, axis=0)
    for axis, speed in zip(axes[0], args.speeds):
        axis.imshow(laser.occupied, origin='lower', extent=extent, cmap='Greys', interpolation='nearest')
        axis.plot(route.points[:, 0], route.points[:, 1], ':', color='0.5', label='route')
        for pose in parked:
            axis.fill(*body_outline(pose[None], .01)[0][hull_order(pose)].T, color='tab:red')
        for seed in args.seeds:
            trace, row = runs[speed, seed]
            line, = axis.plot(trace[:, sweep.COL['x']], trace[:, sweep.COL['y']],
                              label=f"seed {seed}: {row['result']}, gap {row['min_car_gap_m']:.2f} m")
            poses = trace[:, [sweep.COL[key] for key in ('x', 'y', 'yaw')]]
            beside = poses[np.argmin(car_gap(poses, parked))]
            outline = body_outline(beside[None], .01)[0][hull_order(beside)]
            axis.fill(*outline.T, fill=False, color=line.get_color())
        axis.set(xlim=center[0]+np.array([-4, 4]), ylim=center[1]+np.array([-4, 4]),
                 aspect='equal', title=f'{name}, {speed:g} m/s', xlabel='x [m]', ylabel='y [m]')
        axis.legend(fontsize=8, loc='upper left')
    fig.savefig(args.output/f'{name}.png', dpi=100)
    plt.close(fig)


def hull_order(pose):
    """Order of body_outline points around the rectangle, for filling it."""
    points = body_outline(pose[None], .01)[0]-pose[:2]
    c, s = np.cos(pose[2]), np.sin(pose[2])
    local = points @ np.array([[c, -s], [s, c]])
    return np.argsort(np.arctan2(local[:, 1], local[:, 0]-(FRONT-REAR)/2))


def keep_later_circles(corridor):
    """Experiment: a closed step borrows the circle before it; later open steps keep their own.

    The shipped clamp_corridor_tail holds the circle before the first closed step for the
    whole rest of the horizon.
    """
    centers, radii = (np.array(value, dtype=float, copy=True) for value in corridor)
    if radii[0] <= 0:
        raise ValueError('Invalid corridor: non-positive radius at horizon start')
    closed = np.flatnonzero(radii <= 0)
    for step in closed:
        centers[step], radii[step] = centers[step-1], radii[step-1]
    return (centers, radii), int(closed[0]) if closed.size else None


def soft_circles(corridor):
    """Experiment: no refusal and no holding; a closed step keeps a small circle on its own point.

    The tracker's circle constraint is already a penalty, so this only asks it to stay close to
    the plan there.
    """
    centers, radii = (np.array(value, dtype=float, copy=True) for value in corridor)
    return (centers, np.maximum(radii, SOFT_RADIUS)), None


def use_tail_rule(rule):
    replacement = {'keep-later': keep_later_circles, 'soft': soft_circles}.get(rule)
    if replacement:
        plan_alignment.clamp_corridor_tail = acados_tracker.clamp_corridor_tail = replacement


def use_planner_inflation(radius):
    """Experiment: MPPI plans with this obstacle radius; corridor and rejection keep the config's.

    Call before the first control step: the planner is compiled with whatever is in place then.
    """
    if radius is None:
        return
    optimize = sim.c.optimize_controls

    def wider(state, observation, reference, grid, *args):
        spec = replace(grid.spec, inflation_radius=radius)
        return optimize(state, observation, reference, replace(grid, spec=spec), *args)

    sim.c.optimize_controls = wider


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=sim.ROOT/'config/car_config.yaml')
    parser.add_argument('--map', type=Path, default=sim.ROOT.parent/'mppi-lab/levineAmazing.yaml')
    parser.add_argument('--solver', type=Path, required=True, help='solver build directory')
    parser.add_argument('--generate', action='store_true', help='build the solver first')
    parser.add_argument('--response', type=Path,
                        help='fitted steering response JSON; omit for the stock gym car')
    parser.add_argument('--scenarios', nargs='+', default=list(SCENARIOS), choices=list(SCENARIOS))
    parser.add_argument('--speeds', type=float, nargs='+', default=[2., 4.], help='route request [m/s]')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--delay', type=float, default=.15)
    parser.add_argument('--seconds', type=float, default=16.)
    parser.add_argument('--tail', choices=('hold', 'keep-later', 'soft'), default='hold',
                        help='what the tracker does with closed circles; hold is shipped')
    parser.add_argument('--planner-inflation', type=float,
                        help='obstacle radius for MPPI only [m]; default: the config value, as shipped')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.command_dt = sim.PERIOD
    args.origin = sim.START[:2].copy()
    args.yaw = args.response and YawResponse(**json.loads(args.response.read_text()))
    return args


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    use_tail_rule(args.tail)
    use_planner_inflation(args.planner_inflation)
    walls = WallField(sim.LaserMap(args.map))
    if args.generate:
        base, params, _, _ = suite.load_setup(argparse.Namespace(
            config=args.config, map=args.map, speed=max(args.speeds)))
        build_tracker(sweep.case_config(base, max(args.speeds), CORNER_ACCEL,
                                        base.STEERING_CURVATURE_GAIN), params, args)
    rows = []
    for name in args.scenarios:
        runs = {}
        for speed in args.speeds:
            for seed in args.seeds:
                trace, outcome, route, parked, start, finish = run_scenario(name, speed, seed, args)
                trace, row = evaluate(trace, outcome, route, parked, start, finish, walls)
                runs[speed, seed] = trace, row
                rows.append({'scenario': name, 'speed_request': speed, 'seed': seed, **row})
                np.savez_compressed(args.output/f'{name}_speed-{speed:g}_seed-{seed}.npz',
                                    trace=trace, columns=sweep.TRACE, parked=parked)
                print(rows[-1], flush=True)
        plot_scenario(name, runs, route, parked, args)
        with open(args.output/'summary.csv', 'w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
