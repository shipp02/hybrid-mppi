"""Background MPPI planner: the only owner of the warm start and occupancy grid."""
from dataclasses import dataclass
import threading
import time

import jax
import numpy as np

from debug_exports import export_corridor, export_occupancy_grid, export_top_paths


@dataclass(frozen=True)
class CorridorPlanSnapshot:
    """Latest complete MPPI plan snapshot copied to host memory."""
    states: np.ndarray
    controls: np.ndarray
    corridor: tuple
    plan_mono: float
    plan_stamp_ns: int
    sequence: int
    selection_metrics: object
    planning_ms: float


class AsyncCorridorPlanner:
    """Single background MPPI thread publishing latest-only copied plan snapshots.

    plan_fn(state, observation, reference, grid, cfg, scan_pose, export_top_paths=)
    returns (result, nominal, corridor); reference_fn(x0, course, cfg) builds its reference.
    """

    def __init__(self, control_state, grid, course, cfg, *, plan_fn, reference_fn,
                 path_publisher=None, publish_selected=False, publish_grid=False,
                 publish_corridor=False, publish_top_paths=False):
        self.control_state = control_state
        self.grid = grid
        self.course = course
        self.cfg = cfg
        self._plan_fn = plan_fn
        self._reference_fn = reference_fn
        self._path_publisher = path_publisher
        self._publish_selected = publish_selected
        self._publish_grid = publish_grid
        self._publish_corridor = publish_corridor
        self._publish_top_paths = publish_top_paths
        self._last_grid_export = None
        self._last_corridor_export = None
        self._last_top_export = None

        self._condition = threading.Condition()
        self._pending = None
        self._latest_plan = None
        self._error = None
        self._stop = False
        self._sequence = 0
        self._last_plan_mono = None
        self._thread = threading.Thread(
            target=self._run, name='mppi_async_planner', daemon=True)

    def start(self):
        if not self._thread.is_alive():
            self._thread.start()

    def submit(self, observation, scan_pose, now_ns):
        """Queue latest observation without blocking; preserve unconsumed reset flags."""
        pose_copy = np.asarray(scan_pose, dtype=np.float32).copy()
        with self._condition:
            if self._pending is not None and bool(self._pending[0].reset) and not bool(observation.reset):
                observation = observation._replace(reset=np.bool_(True))
            self._pending = (observation, pose_copy, int(now_ns))
            self._condition.notify()

    def latest_plan(self):
        """Return newest completed plan snapshot, or raise if the planner failed."""
        with self._condition:
            if self._error is not None:
                raise self._error
            return self._latest_plan

    def stop(self, timeout=2.0):
        with self._condition:
            self._stop = True
            self._condition.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _run(self):
        while True:
            with self._condition:
                while not self._stop and self._pending is None:
                    self._condition.wait()
                if self._stop:
                    return
                item = self._pending
                self._pending = None
            try:
                snapshot = self._step_once(*item)
            except Exception as exc:  # propagate to main command authority on next read
                with self._condition:
                    self._error = exc
                    self._stop = True
                return
            with self._condition:
                self._latest_plan = snapshot

    def _step_once(self, observation, scan_pose, now_ns):
        plan_start = time.monotonic()
        elapsed = (
            float(observation.elapsed)
            if self._last_plan_mono is None
            else float(np.clip(plan_start - self._last_plan_mono, 0.0, self.cfg.DT))
        )
        planning = observation._replace(elapsed=np.float32(elapsed))
        reference = self._reference_fn(planning.x0, self.course, self.cfg)
        result, nominal, corridor = self._plan_fn(
            self.control_state, planning, reference, self.grid, self.cfg,
            scan_pose, export_top_paths=self._publish_top_paths)
        states, controls, corridor_host = jax.device_get((nominal, result.state.U, corridor))
        self.control_state, self.grid = result.state, result.grid
        self._last_plan_mono = plan_start
        self._record_visualizations(states, corridor_host, result.top_paths, now_ns)
        self._sequence += 1
        planning_ms = (time.monotonic() - plan_start) * 1e3
        return CorridorPlanSnapshot(
            np.asarray(states, dtype=float),
            np.asarray(controls, dtype=float),
            tuple(np.asarray(part, dtype=float) for part in corridor_host),
            plan_start,
            now_ns,
            self._sequence,
            result.selection_metrics,
            planning_ms,
        )

    def _record_visualizations(self, states, corridor, top_paths, now_ns):
        if self._path_publisher is None:
            return
        if self._publish_grid:
            self._last_grid_export = export_occupancy_grid(
                self._path_publisher, self.grid, self._last_grid_export, now_ns)
        if self._publish_corridor:
            self._last_corridor_export = export_corridor(
                self._path_publisher, corridor, self._last_corridor_export, now_ns)
        if self._publish_selected:
            self._path_publisher.history.try_record(states[:, :2], now_ns)
        if self._publish_top_paths:
            self._last_top_export = export_top_paths(
                self._path_publisher, top_paths, self._last_top_export, now_ns)
