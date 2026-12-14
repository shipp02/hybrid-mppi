# Plan: corridor-MPC control-reference decoupling and multi-rate execution

Status: proposed; documentation only. No controller behavior changed.

## Goal

Follow the MPPI-plus-smoothing structure inspired by Kim et al. (arXiv:2208.02439), with acados as the smoother: let MPPI select
a route and construct a clearance corridor, and let the `acados` MPC smooth
controls inside that corridor without tracking MPPI's acceleration or steering
references (`a_mppi`, `delta_mppi`).

Retain shared dynamics/limits, time-indexed clearance balls, MPPI warm start,
speed targets, hard actuator/slew limits, and configurable control smoothing.
Test objective decoupling first; only if needed, test a quadratic terminal XY
pull (rather than a linear progress reward) and an optional 50 Hz multi-rate
split where MPPI plans asynchronously on a background thread.

## Current formulation and coupling

Sources:

- `mppi/scripts/mppi_node.py`: MPPI cost, nominal rollout, corridor-mode targets,
  and `_feed_back_smoothed`.
- `mppi/scripts/acados_tracker.py`: `STAGE_WEIGHTS`, `TERMINAL_WEIGHTS`,
  `build_ocp`, `_load_corridor_weights`, `_load_tracking_targets`.
- `mppi/scripts/controller_config.py`: shared `MPPIConfig` defaults/validation.
- `mppi/scripts/corridor.py`: `plan_corridor` clearance disks around the MPPI
  rollout.

MPPI reads `Q`, `Qf`, `R`, and `Rd` from configuration. MPC ignores those
weights and starts from `STAGE_WEIGHTS` and `TERMINAL_WEIGHTS`, then
`_load_corridor_weights` zeros XY/yaw weights (`stage[:3]`, `terminal[:3]`)
when corridor mode is active. `_load_tracking_targets` still supplies MPPI
`controls` as input references and the MPPI nominal as state references.

Current corridor-mode stage objective (excluding soft-corridor slack) is:

\[
\ell_k = \tfrac12\left[
  5.5(v_k-\bar v_k)^2
  +0.01(a_k-\bar a_k)^2
  +1.0(\delta_k-\bar\delta_k)^2
  +0.01(a_k-a_{k-1})^2
  +w_{\Delta\delta}(\delta_k-\delta_{k-1})^2
  +q_c\|p_k-c_k\|^2
\right].
\]

Bars denote MPPI targets. Terminal objective retains speed tracking and optional
center regularization (`q_c = CORRIDOR_Q`, default `0`). `w_ddelta` defaults to
`CORRIDOR_STEER_RATE_WEIGHT = 10` (`200` in Levine/Spielberg launch configs).
Corridor slack penalties are L1 `100` and L2 `10000` on the squared-distance
residual.

## Proposed objective

### Phase 1: remove MPPI control-reference tracking

For corridor mode only, keep `build_ocp`, `NONLINEAR_LS` + `GAUSS_NEWTON`,
`cost_y_expr`, and `_load_tracking_targets` unchanged, and update only
`_load_corridor_weights` and `MPPIConfig`:

- Zero acceleration-reference weight (`stage[4] = 0`) and steering-reference
  weight (`stage[5] = 0`) in `_load_corridor_weights`.
- Keep acceleration-change (`w_da`) and steering-change (`w_ddelta`) penalties,
  including stage-0 comparison against `_last_tracker_action`.
- Keep MPPI speed tracking (`w_v`) and optional center regularization (`q_c`,
  default `0`), exposing `w_v`, `w_da`, `w_ddelta` as independent named fields in
  `MPPIConfig` (real-car overrides in `config/car_config.yaml`; generic defaults
  in code; do not reuse MPPI's `Q`/`Qf`/`R`/`Rd`).
- Keep MPPI controls as the RTI warm start, and preserve non-corridor
  `spline`/`nominal` mode unchanged.
- Ablate `_feed_back_smoothed` on vs. off once control-reference costs are
  removed.

Proposed baseline stage cost:

\[
\ell_k = \tfrac12\left[
 w_v(v_k-\bar v_k)^2
 +w_{\Delta a}(a_k-a_{k-1})^2
 +w_{\Delta\delta}(\delta_k-\delta_{k-1})^2
 +q_c\|p_k-c_k\|^2
\right] + \ell_{\rm slack,k}.
\]

No `acados` solver regeneration is required for Phase 1.

### Phase 2 (optional): quadratic terminal pull

Only run this phase if Phase 1 stalls or loses progress relative to baseline.
Instead of a linear forward-progress reward (`EXTERNAL` cost, tangent
approximation, or an explicit contouring state `s`), follow a
quadratic terminal goal cost using the existing `cost_y_expr_e` `[x, y, yaw, v]`
residuals:

- Set a small nonzero `terminal[0:2]` weight (`w_terminal_xy`, default `0`) in
  `_load_corridor_weights` toward MPPI's terminal point `states[-1, :2]`.
- Keep `NONLINEAR_LS` and `GAUSS_NEWTON` unchanged; no solver regeneration or
  progress-state dynamics needed.
- Sweep `w_terminal_xy` from `0` while retaining MPPI speed tracking; verify that
  terminal attraction does not increase corridor slack or cut corners.

## Constraints and safety boundaries

Retain unchanged:

- Discrete calibrated kinematic bicycle dynamics and fixed initial state `x0`.
- Acceleration, steering, and speed bounds (including out-of-range speed
  recovery in `_load_speed_bounds`).
- Hard steering slew limit (`con_h_expr` / `con_h_expr_0`) and `_read_controls`
  bounds/slew rejection.
- Soft clearance disks (`CORRIDOR_SLACK`) at stages `1..N`, including terminal
  stage.
- Existing `_publish_stop` fallback on solver failure or rejected controls.

Measure maximum nonlinear disk violation and slack alongside any weight sweep.
Reject tunings that buy progress with larger corridor violations, and keep disk
radius (`CORRIDOR_R_MAX`) and slack policy fixed during cost ablations.

## Multi-rate MPC experiment (Phase 3)

### Architecture: background MPPI thread, in-process 50 Hz MPC

Start with the simplest decoupling that avoids blocking 50 Hz solves behind
MPPI, keeping `/odom`, `AcadosTracker`, and `/drive` publication in the main
ROS node:

- Run MPPI (`_plan_for_tracker` + `device_get`) on a single dedicated background
  thread (or separate callback group) at its natural cadence. Both JAX
  (`block_until_ready`/`device_get`) and `acados` (`ctypes` solve calls) release
  the Python GIL during native compute.
- Publish only the latest complete copied plan snapshot `(nominal, controls,
  corridor, plan_stamp, scan_pose)` under a single short-held `threading.Lock`,
  with no queue of stale plans.
- Drive `AcadosTracker.solve()` on fresh odometry (nominally 50 Hz / 20 ms) in
  the main node, using the existing single command authority (`_publish_drive`,
  `_publish_stop`, `_last_tracker_action`).
- Keep an option to switch between synchronous mode and background-MPPI mode so
  the synchronous baseline remains directly testable.
- Keep `_feed_back_smoothed` disabled in initial async experiments (and matched
  sync baselines) until horizon-aligned feedback is verified, so async feedback
  never races `control_state.U`.

Only introduce a `multiprocessing` `spawn` worker (`mpc_worker.py`) and
shared-memory mailboxes if profiling under realistic load (especially
`use_cpu: true` in simulation launches) shows Python GIL contention or callback
jitter exceeding budget.

### Time-shifted corridor reuse and prediction grid

Keep the `cfg.DT = 0.05 s`, `H = 40` (`2.0 s`) prediction grid for both MPPI and
MPC so `build_ocp` and prebuilt solvers stay unchanged:

- **Stage-0 slew timing:** Update stage-0 steering slew dynamically at runtime
  via `solver.constraints_set(0, 'lh'/'uh', ...)` using `max_steer_rate *
  dt_cmd` (clamped to `(0, cfg.DT]`), where `dt_cmd` is the bounded elapsed time
  since `_last_tracker_action`. Stages `1..H-1` retain `cfg.DT`.
- **Elapsed-time plan indexing:** When an MPPI plan is `dt_plan = t_now -
  plan_stamp` old, shift `(states, controls, centers, radii)` forward by
  `k0 = min(floor(dt_plan / cfg.DT), max_shift)` steps (mirroring
  `prepare_warm_start`), repeating the final valid state and circle for the
  trailing `k0` stages (terminal hold). At 10–20 Hz MPPI, `k0` is typically 0–2
  steps out of 40.
- **Outside-corridor & `r == 0` handling:** Rely on existing soft corridor slack
  (`CORRIDOR_SLACK`) for small tracking offsets rather than adding a custom
  braking/resume state machine. Because `plan_corridor` emits `r = 0.0` for
  blocked or out-of-grid centers (and at high speed a 2 s horizon can exceed the
  `10 m x 10 m` grid), stop via `_publish_stop` if `r[0] <= 0` (or the shifted
  start is invalid), and clamp/hold the last valid positive-radius circle if
  `r == 0` occurs only at the horizon tail (while logging the truncation).

### Visualization

Keep `PathPublisherProcess` (`mppi/scripts/selected_path_publisher.py`)
unchanged as the off-process 2 Hz ROS marker/grid sidecar:

- **MPPI background thread (single writer):** Record `occupancy_grid`,
  `corridor`, `top_paths`, and `history` (MPPI `states[:, :2]`) right after
  `device_get` using nonblocking `try_record(...)` and the existing `0.5 s`
  rate limits, preserving single-writer ownership per shared-memory buffer and
  avoiding redundant exports on 50 Hz MPC ticks.
- **Main node:** Keep `/mppi/waypoints` (1 Hz timer) and `MapObstacleDebug`
  (`scan_callback`) in the main node, and do zero visualization work in the
  50 Hz MPC path by default. If inspecting MPC's smoothed trajectory or
  `k0`-shifted corridor is later needed, give it its own single-writer
  shared-memory buffer in `selected_path_publisher.py`.

### Statistics

Record mean, p90, p95, and max using existing `StageProfiler` / metrics for:

- Plan snapshot age (`now - plan_stamp` at solve start) and odometry age.
- MPPI planning duration/cadence vs. MPC solve duration (`mpc.total`,
  `mpc.native_time_*`) and achieved command period.
- Shift offset `k0`, tail `r == 0` clamp count, stop/fallback counts, and max
  nonlinear corridor violation.

Include timestamps and sequence IDs in logs as diagnostics only (not for
age-based plan rejection in this first experiment).

## Implementation steps

1. Add named MPC objective weights (`w_v`, `w_da`, `w_ddelta`, optional
   `w_terminal_xy`, default `0`) to `MPPIConfig` and `config/car_config.yaml`,
   with unit tests for independent MPPI vs. MPC weight updates.
2. Zero `stage[4:6]` in `_load_corridor_weights` for corridor mode; verify
   non-corridor mode and prebuilt solver compatibility remain unchanged.
3. Run synchronous objective ablations (baseline vs. control-reference-free,
   with `_feed_back_smoothed` on/off, and optional `w_terminal_xy` sweep if
   needed).
4. Add optional background-MPPI thread mode, `k0` time-shift + terminal-hold
   corridor alignment, `r <= 0` start rejection / tail hold, and runtime stage-0
   `dt_cmd` slew bounds; verify with matched sync vs. 50 Hz async ablations.

## Files and functions to modify

| File | Components | Planned change |
| --- | --- | --- |
| `mppi/scripts/controller_config.py` | `MPPIConfig`, `__post_init__` | Add independent MPC corridor weights (`w_v`, `w_da`, `w_ddelta`, optional `w_terminal_xy`) and validation. |
| `mppi/scripts/acados_tracker.py` | `_load_corridor_weights`, `_load_static_limits`, `solve` | Zero `stage[4:6]` in corridor mode; apply new weights; support optional `dt_cmd` stage-0 slew and `r <= 0` checks; keep `build_ocp` and non-corridor mode intact. |
| `mppi/scripts/mppi_node.py` | `_track_and_publish`, `_plan_for_tracker`, `_feed_back_smoothed`, `_publish_metrics` | Optional background MPPI thread with latest-snapshot lock; `k0` time-shift + terminal-hold alignment; separate MPPI/MPC rate and plan-age stats. |
| `config/car_config.yaml` | acados tracker section | Real-car tuning for decoupled MPC weights and optional async execution flag; keep generic defaults in code. |
| `mppi/launch/levine_launch.py`, `mppi/launch/spielberg_launch.py` | comments / optional sim flags | Fix stale race-line-tracking description; optional sim ablation settings. |
| `mppi/test/test_corridor.py`, `test_tracker_runtime_config.py`, `test_config_parameters.py`, `test_stage_profiler.py` | unit & solver tests | Cover weight independence, `a`/`delta` reference invariance, `dt_cmd` stage-0 slew, `k0` shifting / `r <= 0` handling, non-corridor regression, and async snapshot handoff. |

Tests should use real `acados` solvers where formulation/constraints are checked
and avoid broad mock solver infrastructure.

## Validation and ablations

Unit checks:

- Changing MPPI `Q/Qf/R/Rd` leaves MPC corridor weights unchanged, and vice
  versa.
- With `w_terminal_xy = 0`, changing MPPI `controls` (`a_mppi`, `delta_mppi`)
  leaves the corridor-mode MPC objective value unchanged for a fixed candidate
  trajectory.
- Stage-0 smoothing and `dt_cmd` slew reference `_last_tracker_action` and
  respect hard actuator/slew limits.
- Non-corridor `spline`/`nominal` weights and behavior remain unchanged.
- `k0` shift + terminal hold preserves horizon shapes, rejects `r[0] <= 0`, and
  never invents positive radii for out-of-grid tails.

Simulation ablations (same seeds, limits, `CORRIDOR_R_MAX`, and RTI budget):

| Variant | Control-ref costs | `_feed_back_smoothed` | `w_terminal_xy` | Execution |
| --- | --- | --- | --- | --- |
| A: baseline | On | On | 0 | Sync |
| B1: decoupled | Off | On | 0 | Sync |
| B2: decoupled, no feedback | Off | Off | 0 | Sync |
| C: terminal pull (if needed) | Off | Best of B1/B2 | Sweep from 0 | Sync |
| D: 50 Hz async | Off | Off (matched to B2) | Best safe | Background MPPI + 50 Hz MPC |

Report lap completion, collisions/stops, lap time, steering/acceleration
smoothness, speed error, max nonlinear corridor residual/slack, solver failures,
and MPPI/MPC timing distributions.

## Deferred work

- Dedicated `mpc_worker.py` `spawn` process + shared-memory mailboxes (adopt only
  if profiling shows Python GIL contention hurts 50 Hz MPC jitter).
- Spatial circle-cursor matching (`corridor_alignment.py`) and custom
  outside-corridor braking state machine (adopt only if `k0` time-shifting +
  soft slack proves insufficient).
- Linear forward-progress or contouring-MPC (`EXTERNAL` cost / progress state).
- Separate `0.02 s` MPC prediction grid (`H = 100`).
- Age-based plan expiration and planner-stall watchdogs.

## Commit boundaries

Keep this plan and ablation reports in docs-only commits. Keep implementation,
tests, and configuration in small code-only commits. Do not commit generated
benchmark artifacts unless explicitly requested.
