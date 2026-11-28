#!/usr/bin/env python3
"""Benchmark the fused MPPI + corridor planner on GPU, without ROS or acados."""
import argparse
import csv
from contextlib import contextmanager
import ctypes
from pathlib import Path
import sys
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
# Reuse the ROS-free loader used by the numerical tests; time the actual planner.
sys.path.insert(0, str(ROOT / 'mppi' / 'test'))
from test_control_step import controller


ANGLE_LIMIT = np.deg2rad(135)
RANGE_MAX = 10.0


def positive_int(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return count


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'config' / 'car_config.yaml')
    parser.add_argument('--beams', type=positive_int, default=1080,
                        help='synthetic beam count over 270 degrees (default: 1080)')
    parser.add_argument('--warmup', type=positive_int, default=30,
                        help='untimed ticks after the first call (default: 30)')
    parser.add_argument('--ticks', type=positive_int, default=500)
    parser.add_argument('--csv', type=Path, help='write per-tick timings after measurement')
    parser.add_argument('--nsys', action='store_true',
                        help='mark timed ticks for nsys profile --capture-range=cudaProfilerApi')
    args = parser.parse_args()
    if args.beams < 2:
        parser.error('--beams must be at least 2')
    return args


def load_config(path):
    with path.open() as stream:
        params = yaml.safe_load(stream)['mppi_node']['ros__parameters']
    values = {}
    for field in controller.tunable_config_fields():
        name = controller.config_parameter_name(field.name)
        values[field.name] = controller.config_value(name, field.default,
                                                     params.get(name, field.default))
    cfg = controller.MPPIConfig(**values)
    if cfg.DYNAMICS != 'kinematic':
        raise SystemExit('The corridor benchmark requires kinematic dynamics.')
    return params, cfg


def load_waypoints(track, max_speed):
    filename = track if track.endswith('.csv') else track + '.csv'
    data = np.loadtxt(ROOT / 'mppi' / 'waypoints' / filename, delimiter=',', skiprows=1)
    xy = data[:, :2]
    segment = np.diff(xy, axis=0)
    yaw = np.arctan2(segment[:, 1], segment[:, 0])
    return np.column_stack((xy, np.append(yaw, yaw[-1]), np.minimum(data[:, -1], max_speed)))


def synthetic_scan(beams, lidar_offset):
    """Ray-cast parallel walls and a round obstacle in the fixed vehicle frame."""
    angles = np.linspace(-ANGLE_LIMIT, ANGLE_LIMIT, beams)
    direction = np.sin(angles)
    side = np.abs(direction)
    # Walls at y = +/- 1.2 m. The circle is 2 m ahead, 0.35 m left of the car.
    walls = np.divide(1.2, side, out=np.full(beams, np.inf), where=side > 0)
    x, y, radius = 2.0 - lidar_offset, 0.35, 0.2
    projection = x * np.cos(angles) + y * direction
    discriminant = projection**2 - (x*x + y*y - radius**2)
    near = projection - np.sqrt(np.maximum(discriminant, 0))
    obstacle = np.where((discriminant >= 0) & (near > 0), near, np.inf)
    # A finite background return carves free space in the production grid.
    return np.minimum(np.minimum(walls, obstacle), RANGE_MAX).astype(np.float32)


def make_inputs(params, cfg, beams):
    waypoints = load_waypoints(params['track'], cfg.MAX_SPEED)
    course = controller.make_course(waypoints)
    offset = float(params.get('lidar_forward_offset', 0.0))
    inflation = float(params.get('obstacle_inflation', 0.22))
    grid = controller.og.OccupancyGrid.create(
        width=3.0, height=float(params.get('grid_forward', 6.0)) + 1.0,
        middle=(1.5, 1.0), resolution=0.05, inflation_radius=inflation,
        distance_cap=inflation + max(float(params.get('clearance_range', 0.25)),
                                     cfg.CORRIDOR_R_MAX),
        num_beams=beams, angle_min=-ANGLE_LIMIT, angle_max=ANGLE_LIMIT,
        lidar_pose=(offset, 0.0, 0.0),
    )
    shape = (cfg.H, cfg.NU)
    state = controller.ControllerState(jax.random.PRNGKey(0), jnp.zeros(shape, jnp.float32),
                                       jnp.broadcast_to(jnp.asarray(cfg.U_STD, jnp.float32), shape))
    observation = controller.ControlObservation(
        waypoints[0].astype(np.float32), synthetic_scan(beams, offset), np.float32(cfg.DT),
        np.bool_(False), np.float32(RANGE_MAX),
        np.zeros(cfg.steering_delay_steps, np.float32) if cfg.steering_delay_steps else None,
    )
    return jax.device_put((state, grid, course, observation))


def measure_ticks(plan, state, grid, count):
    latencies = []
    for _ in range(count):
        start = perf_counter()
        result, _, _ = jax.block_until_ready(plan(state, grid))
        latencies.append((perf_counter() - start) * 1e3)
        state, grid = result.state, result.grid
    return state, grid, latencies


@contextmanager
def cuda_capture(enabled):
    """Expose just the steady-state loop to Nsight; no extra per-tick waits."""
    if not enabled:
        yield
        return
    try:
        runtime = ctypes.CDLL('libcudart.so')
    except OSError as exc:
        raise SystemExit(f'--nsys requires libcudart.so on the library path: {exc}') from exc
    status = runtime.cudaProfilerStart()
    if status:
        raise RuntimeError(f'cudaProfilerStart failed (CUDA error {status})')
    try:
        yield
    finally:
        status = runtime.cudaProfilerStop()
        if status:
            raise RuntimeError(f'cudaProfilerStop failed (CUDA error {status})')


def report(latencies, budget_ms, csv_path):
    p50, p95, p99 = np.percentile(latencies, (50, 95, 99))
    misses = sum(value > budget_ms for value in latencies)
    print(f'Planner latency (ms), n={len(latencies)}: p50={p50:.3f}, p95={p95:.3f}, '
          f'p99={p99:.3f}, max={max(latencies):.3f}')
    print(f'Planner alone over {budget_ms:g} ms control budget: {misses}/{len(latencies)}')
    if csv_path is not None:
        with csv_path.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(('tick', 'planner_ms'))
            writer.writerows(enumerate(latencies, start=1))


def main():
    args = parse_args()
    try:
        device = jax.devices('gpu')[0]
    except (RuntimeError, IndexError) as exc:
        raise SystemExit(f'JAX GPU backend required (no CPU fallback): {exc}') from exc
    jax.config.update('jax_default_device', device)
    params, cfg = load_config(args.config)
    state, grid, course, observation = make_inputs(params, cfg, args.beams)
    export_top_paths = params.get('publish_top_paths', False)

    def plan(state, grid):
        return controller.corridor_control_step(
            state, observation, course, grid, cfg, observation.x0,
            export_top_paths=export_top_paths)

    print(f'{device.device_kind} | JAX {jax.__version__} | {args.config} | {params["track"]} | '
          f'H={cfg.H} T={cfg.T} beams={args.beams} grid={grid.spec.shape} '
          f'top_paths={export_top_paths} warmup={args.warmup}', flush=True)
    jax.block_until_ready((state, grid, course, observation))
    state, grid, first = measure_ticks(plan, state, grid, 1)
    print(f'First planner call (includes JIT/cache lookup): {first[0]:.3f} ms', flush=True)
    state, grid, _ = measure_ticks(plan, state, grid, args.warmup)
    with cuda_capture(args.nsys):
        _, _, latencies = measure_ticks(plan, state, grid, args.ticks)
    report(latencies, cfg.DT * 1e3, args.csv)


if __name__ == '__main__':
    main()
