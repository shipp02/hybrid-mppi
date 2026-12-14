"""Rate-limited hand-off of planner debug data to the publisher process."""
import time

import jax

from selected_path_publisher import PUBLISH_PERIOD


def export_occupancy_grid(path_publisher, grid, last_export, now_ns):
    """Export raw occupancy cells at debug rate without blocking control."""
    current = time.monotonic()
    if last_export is not None and current - last_export < PUBLISH_PERIOD:
        return last_export
    path_publisher.occupancy_grid.try_record(
        *jax.device_get((grid.occ, grid.origin_m)), now_ns)
    return current


def export_corridor(path_publisher, corridor, last_export, now_ns):
    """Export newest corridor balls at 2 Hz; retain last timestamp on contention."""
    if corridor is None:
        return last_export
    current = now_ns * 1e-9
    if last_export is not None and current - last_export < PUBLISH_PERIOD:
        return last_export
    if path_publisher.corridor.try_record(corridor, now_ns):
        return current
    return last_export


def export_top_paths(path_publisher, top_paths, last_export, now_ns):
    """Export top sampled paths at debug rate without blocking control."""
    if top_paths is None:
        return last_export
    current = time.monotonic()
    if last_export is not None and current - last_export < PUBLISH_PERIOD:
        return last_export
    path_publisher.top_paths.try_record(jax.device_get(top_paths), now_ns)
    return current
