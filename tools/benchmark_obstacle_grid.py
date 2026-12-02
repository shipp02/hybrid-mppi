#!/usr/bin/env python3
"""Synchronized production-grid microbenchmark; GPU required unless --backend cpu."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'mppi' / 'scripts'))


def benchmark_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('gpu', 'cpu'), default='gpu')
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1] / 'config/car_config.yaml')
    parser.add_argument('--iterations', type=int, default=1000)
    parser.add_argument('--warmup', type=int, default=30)
    parser.add_argument('--beams', type=int, default=811)
    args = parser.parse_args()
    if args.iterations < 1 or args.warmup < 1 or args.beams < 2:
        parser.error('iterations/warmup must be positive; beams must be >= 2')
    return args


def grid_settings(config):
    import yaml
    params = yaml.safe_load(config.read_text())['mppi_node']['ros__parameters']
    inflation = float(params.get('obstacle_inflation', .22))
    settings = dict(width=3., height=7., middle=(1.5, 1.), resolution=.05,
                    inflation_radius=inflation,
                    distance_cap=inflation + float(params.get('clearance_range', .25)),
                    lidar_pose=(float(params.get('lidar_forward_offset', 0.)), 0., 0.))
    settings.update({key[5:]: value for key, value in params.items() if key.startswith('grid_')})
    return settings


def benchmark_inputs(grid, device):
    import jax
    import numpy as np
    # Several coherent surfaces, not an empty-grid best case. Inputs already resident.
    angle = np.linspace(grid.spec.angle_min, grid.spec.angle_max, grid.spec.num_beams, dtype=np.float32)
    ranges = (2. + .4 * np.cos(3 * angle)).astype(np.float32)
    ranges[::29] = np.nan
    def resident(value):
        return jax.device_put(value, device)
    common = (resident(ranges), resident(np.zeros(3, np.float32)),
              resident(np.float32(0.)), resident(np.float32(100.)))
    return common


def advance(grid, ranges, pose, range_min, range_max, scan_id, elapsed_s, age_s):
    return grid.from_scan(ranges, range_max, range_min=range_min, pose=pose,
                          scan_id=scan_id, elapsed_s=elapsed_s, age_s=age_s)


def time_execution(executable, inputs, warmup, iterations):
    import jax
    import numpy as np
    for _ in range(warmup):
        jax.block_until_ready(executable(*inputs))
    samples = []
    for _ in range(iterations):
        start = time.perf_counter_ns()
        result = executable(*inputs)
        jax.block_until_ready(result)
        samples.append((time.perf_counter_ns() - start) * 1e-6)
    return dict(zip(('median_ms', 'p95_ms', 'p99_ms'), map(float, np.percentile(samples, [50, 95, 99]))))


def run_benchmark(args):
    import jax
    import jaxlib
    import numpy as np
    import occupancy_grid as og
    from dataclasses import replace
    devices = jax.devices(args.backend)  # GPU failure must never silently use CPU.
    if not devices:
        raise RuntimeError(f'No {args.backend} device available')
    device = devices[0]
    with jax.default_device(device):
        grid = og.OccupancyGrid.create(**grid_settings(args.config), num_beams=args.beams,
                                       angle_min=-float(3 * np.pi / 4), angle_max=float(3 * np.pi / 4))
        common = benchmark_inputs(grid, device)
        scalar = lambda value, dtype: jax.device_put(np.asarray(value, dtype), device)
        initial = (grid, *common, scalar(1, np.int32), scalar(0., np.float32), scalar(0., np.float32))
        start = time.perf_counter()
        executable = jax.jit(advance).lower(*initial).compile()
        compile_s = time.perf_counter() - start
        start = time.perf_counter()
        occupied = executable(*initial)
        jax.block_until_ready(occupied)
        first_execution_ms = (time.perf_counter() - start) * 1e3
        cases = {
            'new_scan': (occupied, *common, scalar(2, np.int32), scalar(.05, np.float32), scalar(.02, np.float32)),
            'duplicate_unchanged': (occupied, *common, scalar(1, np.int32), scalar(.001, np.float32), scalar(.02, np.float32)),
            'duplicate_expiry': (replace(occupied, remaining_hold_s=occupied.remaining_hold_s * .01),
                                 *common, scalar(1, np.int32), scalar(.05, np.float32), scalar(.02, np.float32)),
        }
        memory_before = device.memory_stats()
        timings = {name: time_execution(executable, inputs, args.warmup, args.iterations)
                   for name, inputs in cases.items()}
        memory_after = device.memory_stats()
    revision = subprocess.run(['git', '-C', str(Path(__file__).resolve().parents[1]), 'rev-parse', 'HEAD'],
                              capture_output=True, text=True, check=False).stdout.strip()
    return dict(backend=args.backend, device=str(device), device_kind=device.device_kind,
                platform=platform.platform(), python=platform.python_version(),
                jax=jax.__version__, jaxlib=jaxlib.__version__, git_revision=revision,
                config=str(args.config.resolve()), settings=grid.spec.__dict__,
                iterations=args.iterations, warmup=args.warmup,
                compile_s=compile_s, first_execution_ms=first_execution_ms, timings=timings,
                device_memory_before=memory_before, device_memory_after=memory_after,
                allocator_env={key: os.environ.get(key) for key in
                               ('XLA_PYTHON_CLIENT_PREALLOCATE', 'XLA_PYTHON_CLIENT_MEM_FRACTION', 'XLA_FLAGS')},
                notes=['Existing vmap exact capped-stencil backend only; no backend selection.',
                       'Resident synthetic inputs; each case repeats fixed input state, not a sensor replay.',
                       'Timers include dispatch and synchronization; exclude input transfer and ROS.',
                       'Device memory stats may be unavailable; allocator peak is not total system RAM.'])


def main():
    print(json.dumps(run_benchmark(benchmark_arguments()), indent=2))


if __name__ == '__main__':
    main()
