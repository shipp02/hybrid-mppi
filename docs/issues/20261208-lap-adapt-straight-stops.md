# Real-car lap adaptation: stopping on straights

## User report

> I ran it on the car and it did pretty terribly.
>
> The car started stopping in the middle of a straight.

Follow-up request: create an issue file per `AGENTS.md`.

## Status

Investigation in progress. Experiment 2 strongly supports repeated stale-cached-scan
safety stops during an overloaded synchronous controller, rather than lap adaptation
requesting zero speed on straights. A separate 27.85-second raw scan outage is
confirmed late in the run. Exact controller cache state/stop reasons were not
recorded, so callback starvation remains an inference supported by timing and
source inspection, not directly instrumented proof. Subsequent configuration and
preview changes are recorded below; no on-car fix validation performed.

## Data and recorded configuration

Run directory: `../run-logs/20261208_173010_lap_adapt/` (relative to repository root).

- `bag/bag_0.mcap`: ROS 2 Jazzy MCAP recording.
- `bag/metadata.yaml`: 560.662431196 seconds; 289,606 messages.
- `car_config.yaml`: actual recorded configuration.
- `launch_args.yaml`: empty; no recorded controller launch-argument overrides.
- `version.txt`: `061256a car adapt config`.

Recorded configuration enables lap adaptation, with manual update approval,
speed adaptation enabled, geometry adaptation disabled, initial lateral
acceleration 1.5 m/s², bounds 1.0–4.0 m/s², speed cap 3.0 m/s, and
rollback-on-worse-lap enabled. Controller uses direct kinematic MPPI with
`tracker: none` and `/fusion/pose/odom` localization.

Relevant recorded topics include `/drive`, `/ackermann_cmd`, `/teleop`, `/joy`,
`/fusion/pose/odom`, `/odom`, `/scan`, `/map`, `/tf`, `/tf_static`,
`/mppi/waypoints`, `/mppi/selected_paths`, `/mppi/occupancy_grid`,
`/mppi/map_obstacles`, `/rosout`, and speed/timing/sensor-age/fallback metrics.
No dedicated pending-proposal or per-sector lateral-acceleration topic exists
in this recording. `/mppi/corridor` has zero messages.

## Experiment 1 — extract commands, telemetry, logs, and trajectory

Tool: `tools/diagnose_lap_adapt_run.py`, runs without ROS using MCAP embedded
message schemas. Times below use recorder timestamps relative to bag start,
not message-header timestamps. Tool writes decoded logs and signal arrays to
output directory, plus trajectory and time-series plots.

Command (repository root):

```bash
../../venv/bin/python tools/diagnose_lap_adapt_run.py \
  ../run-logs/20261208_173010_lap_adapt \
  --output /tmp/lap-adapt-diagnosis
```

Selected output:

```text
route_speed: min=1.273, median=3.000, p95=3.000, max=3.000
commanded_speed: min=0.000, median=1.000, p95=3.000, max=3.000
measured_speed: min=0.000, median=0.000, p95=3.080, max=3.148
compute_ms: min=34.462, median=69.791, p95=99.482, max=23416.117
odom_age_ms: min=4.265, median=41.976, p95=144.601, max=284.671
scan_age_ms: min=1.258, median=70.828, p95=166.624, max=199.318
```

`period_ms` contains NaN, so initial plain NumPy summary returns NaN; Experiment 2
adds finite-only statistics. `fallback_used` is not a Boolean in this recording
(values reach 507); source inspection in Experiment 2 confirms it is a cumulative
counter, incremented once per successful control tick when fallback is used.
Startup compilation is included in maximum compute time and must be separated
from steady-state operation.

Examples of `/drive` commands below 0.4 m/s lasting at least 0.5 seconds:

| Bag time [s] | Nearest route target at interval start [m/s] |
| --- | ---: |
| 77.36–77.89 | 3.000 |
| 83.36–84.17 | 3.000 |
| 100.15–100.70 | 3.000 |
| 341.08–341.69 | 3.000 |
| 357.28–357.93 | 3.000 |
| 432.82–436.20 | 3.000 |
| 457.31–485.35 | 2.340 |

These are low-command intervals, not yet confirmed physical straight-line stops.
Intervals group adjacent recorded command samples and may span recording gaps.
Nearest metric samples are not causal proof. Compare actual actuator command,
localization, teleop, and scan availability around each event.

### Lap summaries from `/rosout`

```text
109.212 Lap 1 complete in 45.73s (clean=0, struggle=69, unmapped=620, max_cte=1.42m, min_clr=infm, rolled_back=False)
316.522 Lap 2 complete in 207.30s (clean=0, struggle=59, unmapped=620, max_cte=0.86m, min_clr=infm, rolled_back=True)
361.992 Lap 3 complete in 45.48s (clean=0, struggle=53, unmapped=620, max_cte=0.92m, min_clr=infm, rolled_back=False)
423.768 Lap 4 complete in 61.74s (clean=0, struggle=54, unmapped=620, max_cte=0.68m, min_clr=infm, rolled_back=True)
494.928 Lap 5 complete in 71.16s (clean=0, struggle=62, unmapped=619, max_cte=1.57m, min_clr=infm, rolled_back=False)
549.059 Lap 6 complete in 54.13s (clean=0, struggle=64, unmapped=620, max_cte=0.71m, min_clr=infm, rolled_back=False)
```

All summaries show zero clean bins and nearly all bins marked unmapped. These
conditions need investigation; `min_clr=infm` is not proof of infinite real-world
clearance. Manual update mode does not prevent the configured automatic rollback:
rollbacks are logged on laps 2 and 4.

### Direct stop evidence

From 477.846 through 483.945 seconds, `/rosout` repeatedly reports:

```text
mppi_node: No scan received yet; publishing stop command
```

This confirms a scan-unavailable safety stop during part of the long late-run
low-command interval. It does not explain the earlier repeated stops or establish
why scan data became unavailable.

### Plots

![Recorded commands, speeds, timing, and fallback metric](20261208-lap-adapt-straight-stops/traces.png)

![Fusion trajectory colored by body longitudinal speed](20261208-lap-adapt-straight-stops/trajectory.png)

Plots copied from `/tmp/lap-adapt-diagnosis/`; decoded logs and arrays remain there.
Trajectory includes teleop and stationary portions, not only autonomous driving.

## Experiment 2 — separate stale cache, raw sensor loss, and mux overrides

User follow-up: “Continue analysis”.

Extended the same tool to decode raw scan header times and drive header times,
identify explicit zero-speed/zero-steering commands, save `stop-events.csv`, and
compare them with successful-tick metrics. The command also generates a zoom and
scan-age comparison plot:

```bash
../../venv/bin/python tools/diagnose_lap_adapt_run.py \
  ../run-logs/20261208_173010_lap_adapt \
  --output /tmp/lap-adapt-diagnosis --window 70 90 \
  > /tmp/lap-adapt-diagnosis/summary.txt
```

### Repeated stops on straights: evidence

| Bag time [s] | Fusion x,y [m] | Previous drive [m/s] | Unrefreshed cache age [ms] | Latest recorded raw scan age [ms] |
| --- | --- | ---: | ---: | ---: |
| 77.364 | 11.87, 13.24 | 3.0 | 215.3 | 16.9 |
| 100.152 | 3.52, 16.00 | 3.0 | 202.4 | 7.4 |
| 308.814 | 3.60, 17.01 | 3.0 | 210.0 | 9.8 |
| 341.082 | 12.15, 15.38 | 3.0 | 211.3 | 12.5 |
| 357.284 | 2.03, 9.08 | 3.0 | 209.6 | 16.1 |
| 401.960 | 11.48, 11.11 | 3.0 | 215.0 | 26.1 |
| 413.138 | 3.59, 16.76 | 3.0 | 203.4 | 3.8 |
| 416.947 | 2.08, 9.62 | 3.0 | 212.7 | 14.6 |
| 525.189 | 12.25, 17.54 | 3.0 | 204.9 | 8.8 |

Cache-age reconstruction: take last successful tick's `scan_age_ms`, then add
elapsed ROS time between that tick's drive header and stop command's header.
This estimates age **if that cached scan was not refreshed**. It is not a direct
measurement of cache contents. Match successful metrics to nearest drive message;
recorder transport/scheduling adds uncertainty. Fresh raw scan reception by bag
recorder does not guarantee controller's scan callback ran before timer callback.

For the 77.364-second event, `/drive` and `/ackermann_cmd` both go from 3.0 to
0.0 m/s while route target stays 3.0 m/s. Subsequent `/drive` sequence:

```text
77.320  3.000 m/s
77.364  0.000 m/s, steering 0.000 rad; no matching successful-tick metric
77.475  0.068 m/s
77.570  0.127 m/s
77.684  0.187 m/s
77.795  0.260 m/s
77.892  0.353 m/s
78.105  0.564 m/s
```

The trajectory plot places this event in the long right-hand straight. This stop
occurs before the first completed-lap summary at 109.212 s, excluding a completed-
lap adaptation update as its trigger. Initial curvature-profile initialization
still affects corner targets, but does not explain this explicit zero command.

Across the recording after 60 seconds:

```text
Explicit zero-speed/zero-steer commands: 606
Zeros within 0.5s of successful tick: 64
Of those, unrefreshed cache age >200ms: 62
Of those 62, fresh raw scan also recorded (<200ms): 52
```

606 includes repeated safety commands during the long outage, not 606 distinct
stopping events. The 64 nearby successful-tick cases are command samples, not
necessarily independent physical stops.

### Source-path explanation

Inspected recorded-version controller source; `git diff 061256a --
mppi/scripts/mppi_node.py` shows no differences from the analyzed checkout.

- Subscriptions and timer use default callback group, with `rclpy.spin(node)`;
  long synchronous control computation prevents these callbacks from running
  concurrently in this execution setup.
- `_prepare_control_observation` rejects cached scans older than
  `grid_max_scan_age_s: 0.20`, calls `_publish_stop`, and returns before successful-
  tick metrics. This stale-scan branch emits no diagnostic warning.
- Raw scans continue arriving during the earlier stops. Inference: timer can
  inspect an old cache before pending scan callback processes fresh data.
- `_publish_stop` commands both speed and steering zero and resets
  `_last_drive_command`. Subsequent kinematic commands integrate acceleration
  starting from that zero setpoint, explaining prolonged slow recovery after
  even one rejected tick.
- These cases lack trajectory-feasibility/nonfinite-odometry error logs. Grid
  geometry is stable, and no “No scan received yet” warning accompanies these
  earlier isolated events. The stale-age rejection is the best-supported path.

**Do not disable freshness checks or blindly raise the timeout.** Stopping for
truly missing scan data is required; fix sensor servicing/compute budget and
instrument stop reasons before changing safety policy.

### Controller misses its 50 ms budget

Exclude startup and late raw-scan outage; use successful samples in 60–450 s:

```text
compute_ms: median=69.603, p95=99.089, over50ms=93.0%
period_ms: median=90.067, p95=132.337, over50ms=99.3%
```

Median period corresponds to roughly 11.1 Hz, not requested 20 Hz. This is also
important for a model tuned to 50 ms and steering-delay compensation.

Representative profile window at 76.528 s:

```text
gpu.direct_complete[n=12] mean/p95/max = 44.76/58.23/60.45 ms
host.direct_readback_and_publish[n=12] = 19.71/38.61/38.92 ms
host.metrics[n=12] = 4.92/8.10/10.12 ms
```

GPU planning alone nearly consumes budget; host work pushes total over budget.
The host publication stage also contains lap telemetry processing. These broad
stages do not isolate lap-adapter cost, and no same-condition non-adaptive baseline
has been measured. Do not attribute all overhead specifically to adaptation.

### Separate raw scan outage: confirmed

Largest raw `/scan` receive gap:

```text
457.069..484.916 s: 27.848 s
```

First explicit stop at 457.313 s sees latest recorded scan header age 248.3 ms,
above configured 200 ms limit. Odometry and commands continue to be recorded;
this is not a whole-bag recording gap. At this point a safety stop is expected.
The later “No scan received yet” warnings occur during the same outage, not its
start. Why raw scans disappear remains unresolved (driver/sensor/power/ROS path).
Do not infer a LiDAR hardware failure solely from the bag.

### Teleop/mux distinction

Some other stationary intervals are not autonomous stops: `/drive` continues
requesting motion while `/ackermann_cmd` stays zero. Example: approximately
84.5–88.5 s, `/drive` recovers to 1 m/s while actuator-side command remains zero.
Around 431–434 s, `/ackermann_cmd` includes ±2 m/s teleop commands differing from
`/drive`. These windows must not be treated as pure controller response. The
77.364 s and 100.152 s events, however, explicitly originate on `/drive` and also
reach `/ackermann_cmd`.

### Plots

![Early-run commands and timing, zoom 70–90 s](20261208-lap-adapt-straight-stops/traces-zoom.png)

![Early-run trajectory with high-speed safety-stop time marked](20261208-lap-adapt-straight-stops/trajectory-zoom.png)

![Scan ages at explicit stop commands near successful control ticks](20261208-lap-adapt-straight-stops/stop-scan-ages.png)

### Recommended next experiment/fix direction

1. Add explicit stop-reason counters and log cached scan age at rejected ticks;
   successful-tick metrics currently omit the failures of greatest interest.
2. Keep sensor ingestion responsive independently of long synchronous planning;
   carefully separate callback/state ownership rather than blindly switching to
   a multithreaded executor with shared mutable state.
3. Measure a lower-compute preset in replay/benchmarks first: fewer samples and
   disabled optional visualization/profiling. Retain real-car freshness checks.
4. Add finer host-stage timing around lap telemetry before claiming lap-adapter
   CPU work caused the overload.
5. Diagnose the 27.85 s `/scan` loss separately from stale-cache callback delay.
6. Validate safe stop/resume semantics: a one-tick safety stop should not create
   an unexplained multi-second setpoint recovery, but no change should restore
   old commands automatically without checking current sensor validity.

## Follow-up — GPU optimization and controller architecture

User asks which GPU sections merit optimization, and suggests MPPI should not
impact control much because MPC is the main controller.

**Architecture correction:** this recorded run uses `tracker: none` and
`corridor_async: false`. It directly executes `control_step` and publishes MPPI's
first action. No acados MPC is active. The lap preset was based on direct-MPPI
`car_config.yaml`, not `car_config_kinematic_async_mpc.yaml`. The user's intended
MPC architecture therefore differs from the supplied preset. An MPC-based lap
preset needs its own validated combination, not merely changing `tracker`.
Correction to earlier conversational advice: current acados supports calibrated
curvature gain as a runtime parameter, and async corridor mode supports optional
steering-delay prediction. These are not blanket acados incompatibilities.

Even with MPC enabled, synchronous MPPI remains on the control critical path.
Async corridor mode separates planning from MPC solves, but CPU/GPU contention,
plan age, corridor validity, and fallback policy still matter. Async is not a
hard-real-time isolation guarantee.

Source-inspection optimization candidates (not yet benchmarked individually):

1. **Occupancy distance field**: `occupancy_grid.capped_distance` sweeps shifted
   full-grid arrays in two `lax.fori_loop` passes. Runtime scales with cell count
   and clearance radius in cells. Benchmark grid-update cost separately; evaluate
   a better capped distance-transform implementation or validated grid sizing.
   Existing `from_scan` already skips integration for reused scan IDs; do not
   claim redundant per-tick grid updates without checking scan identity.
2. **Kinematic rollout integration**: samples run RK4 over 40 steps. Benchmark
   analytic/cheaper integration with tests for acceleration, clipping, steering
   delay, gain/offset, and obstacle-clearance parity. Euler is a configurable
   experiment, not a semantics-preserving production optimization.
3. **Three proposal branches**: `optimize_mppi_modes` emits three separately
   shaped proposal updates (342/341/341 samples at T=1024), including repeated
   fallback/braking rollouts. Benchmark common-shape batching and reuse of small
   nominal rollouts. Total sampled sequences are **1024**, not 3×1024.
4. **Sample budget**: benchmark 512 versus 1024 samples at unchanged 40-step
   horizon before reducing look-ahead. Sampling, rollout, costs, and reductions
   scale with sample count, but total latency will not necessarily halve.
5. **Costs/reductions**: inspect compiled kernels for clearance gathers, cost-to-go
   scans, softmax, covariance updates, and intermediate-array traffic. JAX/XLA may
   already fuse/hoist operations; source-level repetition does not prove runtime
   duplication. Avoid optimizing cosmetic expressions without device traces.

The recorded `gpu.direct_complete` stage contains occupancy-grid update plus
MPPI computation and synchronization; it is not a per-kernel GPU profile. Next
measurement should split grid, sampling/rollouts, costs/weights, and fallback/
selection using existing benchmark tools and Jetson device profiling. No claimed
speedup or ranking by measured kernel cost is available yet.

## Implementation follow-up — async MPC lap preset and 200 ms corridor limit

User requests: switch lap preset to MPC, allow corridors up to 200 ms old
(superseding earlier 100 ms request), and use existing radius re-evaluation.

Changes:

- `config/car_config_lap_adapt.yaml` now derives from async corridor MPC preset:
  `tracker: acados`, `tracker_reference: corridor`, `corridor_async: true`,
  MPC up to 50 Hz. Retains fusion CoM odometry, 0.10 m LiDAR offset, 3.0 m/s
  ceiling, manual lap approval, speed-only adaptation, and original lap budgets.
- Uses async preset's zero steering delay and calibrated curvature gain 1.09245.
  Fixed course lateral-acceleration cap disabled so lap adapter owns speed budget.
- New `corridor_max_plan_age_s: 0.20` rejects older plans before solving MPC.
  Age starts at planner computation start and includes compute latency. Exact
  200 ms boundary accepted. Generic default zero preserves existing configurations.
- `corridor_max_shift_steps: 4` at 50 ms sets alignment cap to 200 ms; unlike
  new age limit, shift cap alone does not reject expired plans.
- `corridor_reeval_radii: true` re-evaluates balls before MPC solve using planner's
  grid snapshot. No independent MPC-rate ingestion of newer scans implemented.
  Existing simulation-regression caveat remains explicitly documented in preset.
- Existing 200 ms scan freshness checks and stop-on-rejected-solve behavior retained.

Validation:

```bash
../../venv/bin/python -m pytest \
  mppi/test/test_corridor.py mppi/test/test_config_parameters.py \
  mppi/test/test_lap_adapter.py -q
# 49 passed, 3 subtests passed in 9.40s
```

Initial run exposed six test-fixture failures: mock nodes lacked `lap_adapter`.
Updated the two relevant fixtures with `lap_adapter = None`; no production behavior
changed for that fixture repair. Behavioral coverage checks age boundary/rejection,
expired-plan stop before solver invocation, and supplied-grid radius re-evaluation.
A standalone YAML-assertion test was removed at user's request; one-off preset
parsing and controller/adapter construction passed. `git diff --check` passed.
No native acados solve, ROS/car run, or avoidance-regression validation performed.
Preset requires acados-enabled package build and runtime libraries as noted in YAML.

## Follow-up — proposal visualization

User request: “Add some visualizations for proposals”.

Added `/mppi/lap_adapter/proposal` MarkerArray preview for manual approval:
active course, proposed geometry colored by target-speed change, up to 12
route-distributed current→proposed speed/`a_lat` labels, and pending-lap summary.
A separate 1 Hz host timer caches marker construction between proposal changes;
apply/reset/rollback cause explicit marker deletions at next refresh. Automatic
updates leave no pending proposal to preview. Added topic to new car recordings
and Foxglove map layout. See [preview usage](../lap-proposal-preview.md).

Validation command in preview guide: 53 tests and 3 subtests passed, including
preview geometry/colors/values, distributed label selection, clearing, caching,
and replacement. JSON layout parsing and `git diff --check` passed. ROS message
types substituted in unit tests; no live rendering or on-car overhead validation.
This adds visibility for future runs; existing bag contains no proposal topic.

## Remaining analysis

1. Instrument exact scan-cache age and stop reasons to validate callback-delay
   hypothesis directly; include rejected ticks in diagnostic telemetry.
2. Inspect occupancy grids/selected plans for remaining gradual speed reductions,
   separate from identified explicit safety stops and mux overrides.
3. Correlate increments of cumulative fallback counter with trajectory quality;
   total 507 alone does not identify stopping cause.
4. Diagnose scan publisher/driver lifecycle around 457–485 seconds using available
   logs and external car-side data; distinguish missing publication from transport.
5. Benchmark host lap telemetry versus baseline and finer compute stages.
6. Investigate pervasive unmapped flags, unavailable clearance telemetry, and
   large cross-track errors; inspect map/TF/localization alignment.

## Validation and limitations

Both extraction commands completed successfully using `../../venv`.
`../../venv/bin/python -m py_compile tools/diagnose_lap_adapt_run.py` and
`git diff --check` passed after tooling updates. Analysis itself made no controller
changes; subsequent implementation changes are documented above.
No new on-car experiments performed. Earlier repeated stale-cache stops are
strongly supported but need direct stop-reason instrumentation; late raw-scan
outage is confirmed, underlying sensor-loss cause unresolved. No validated fix.
