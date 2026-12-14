# Async MPC runtime latency from supplied console logs

## User report and evidence

User asks: “Why is MPC so slow now?” after observing mean MPC periods of
70.64, 102.69, and 55.66 ms, and a rejection:
`Corridor plan age 0.217s exceeds 0.200s limit`.

Evidence: three consecutive console-log windows supplied in conversation,
14 / 10 / 19 samples. No rosbag, raw timing series, previous-run baseline,
or hardware telemetry supplied. No trajectory or timing-distribution plots can
be reconstructed from these summaries; no new runtime experiment performed.

## Analysis

| Mean timing (ms) | Window 1 | Window 2 | Window 3 |
| --- | ---: | ---: | ---: |
| MPC interval | 70.64 | 102.69 | 55.66 |
| Tracker total | 18.95 | 35.55 | 16.50 |
| Three solver calls combined | 11.96 | 30.78 | 12.60 |
| Native QP sum | 8.82 | 24.56 | 9.19 |
| Broader MPC path before metrics | 40.63 | 58.00 | 29.96 |
| Metrics publication | 8.21 | 11.55 | 7.02 |
| Async plan computation | 93.80 | 89.04 | 79.94 |

Source inspection commands:

- `rg -n 'solve_total|solve_1|solve_2|solve_3' mppi`
  identifies `acados_tracker.py` solve instrumentation.
- `rg -n 'min_period' mppi/scripts/mppi_node.py`
  identifies odometry-triggered MPC rate gate.
- Read `AcadosTracker.solve`, `_solve_iterations`, `MPPI.odom_callback`,
  `_async_mpc_tick`, and `_publish_metrics`.

Findings:

1. Corridor tracking performs `CORRIDOR_SQP_ITERS` solver calls per tick;
   logs show three. Comments explain repeated linearization of ball constraints.
2. Slowest window has native QP time 24.56 ms versus approximately 9 ms in
   adjacent windows. Solver/native runtime really varies; ROS overhead alone
   cannot explain all of it. No QP iteration counts or CPU telemetry supplied,
   so numerical difficulty versus scheduling contention is unresolved.
3. Actual interval is not tracker duration. Async MPC runs from odometry
   callbacks, gated by `0.9 / CORRIDOR_MPC_RATE_HZ`. Callback work, odometry
   arrival and executor scheduling affect achieved rate. Generic control timer
   DT and logged 20 ms latency budget are not proof of async timer cadence.
4. Metrics cost another 7–12 ms on average. The broader path before metrics
   exceeds tracker time by roughly 13–22 ms, including unprofiled preparation,
   alignment, lap recording and publication work. Summaries do not isolate
   these costs. Profiler stages are nested and must not all be summed.
5. Concurrent planner takes 80–94 ms on average. CPU/GIL contention, power
   limits and thermal throttling are hypotheses, not established causes.
6. OpenMP-disabled warning does not establish a regression or its cause.
7. The stop is explicitly caused by the 200 ms plan-age guard, not directly
   by the 20 ms latency budget.

## Follow-up: independence and work before tracker

User asks: “Is MPC completely independant of the MPPI path? what parts before the MPC path looks slow?”

Read `AsyncCorridorPlanner`, `_async_mpc_tick`, `_submit_async_observation`,
`_prepare_control_observation`, and `_ensure_async_planner` in
`mppi/scripts/mppi_node.py`. MPPI runs on a background thread in the same
process. MPC queues an observation and reads the latest completed snapshot;
it does not wait for a new MPPI solve. Snapshot access uses a condition lock,
but GPU planning and device readback execute outside that lock. Both threads
share CPU resources and the Python GIL. MPC depends on MPPI states, controls,
corridor and plan age; it is not algorithmically independent.

Before tracker: sensor validation/observation construction (outside the current
`control_start` measurement), optional steering-delay prediction, observation
submission, snapshot retrieval, and corridor alignment. Existing timings do not
isolate their costs. The 13–22 ms difference between `mpc_ms` and `mpc.total`
is not purely pre-tracker work: it also contains post-tracker lap recording,
bookkeeping and drive publication. Metrics follow `mpc_ms`. No measured evidence
identifies one pre-tracker helper as slow. Instrument these boundaries rather
than assigning the whole residual to pre-MPC overhead. No experiment performed.

## Follow-up: metrics and remaining host work

User asks: “Why are metrics so slow? What would be the remaining host work?”

Inspected `ControlMetricsPublisher.publish`, `route_speed_at`, `_record_lap_step`,
`LapAdapter.record_step`, `LapTelemetry.mark_unmapped`, and
`_project_onto_spline_host` with `rg` and source reads.

Metrics performs a full-waypoint nearest search, `jax.device_get(selection)`,
and eleven separate Float32 ROS publications per successful tick. Async snapshots
retain `result.selection_metrics` without converting it alongside the other
host outputs. Therefore the MPC thread still performs a JAX readback for metrics;
its exact synchronization/copy cost is not measured. This is a concrete boundary
violation, not proof that GPU synchronization accounts for the entire 7–12 ms.
Repeated use of one snapshot may find the data already ready. Separate transfer,
message publication and route lookup timing is needed.

Remaining host work includes observation submission, snapshot lookup, continuous
corridor alignment, lap recording, and drive publication. Drive publication
already accounts for 1.05–2.14 ms mean. Lap recording projects onto the entire
spline and, when unmapped points exist, computes an N-waypoint by M-point distance
matrix every tick, including repeated use of the same scan. This O(N*M) allocation
and reduction is a concrete candidate for the unprofiled cost. Spline projection
also converts spline array data to NumPy; residency should be checked before
assuming this is transfer-free. Lap-wrap proposal generation is synchronous,
but cannot explain sustained per-tick cost unless additional evidence shows it.
No runtime attribution experiment performed.

Suggested remediation after measurement: materialize selection metrics in the
planner snapshot, keep metric publication off the critical command callback,
and process unmapped-point associations once per scan rather than per MPC tick.
Preserve intended telemetry/counter semantics when changing publication cadence.

## Follow-up: remove unused selection diagnostics

User requests removal of the unused readback/selection metrics. Removed four
selection/fallback diagnostic publishers and their counters, selection payload
from `CorridorPlanSnapshot`, and selection arguments from host metric calls.
Speed/latency metrics remain; their publisher no longer calls `jax.device_get`.
Compute-layer selection metrics remain unchanged; this change removes their
unused ROS diagnostic consumer, not planner output semantics.

Validation: `../../venv/bin/python -m pytest -q mppi/test/test_metrics.py mppi/test/test_corridor.py`
returned **41 passed in 9.88s**. Tests cover host publication without device
readback and updated async snapshots. No on-car timing measurement performed.

## Follow-up: separate ROS node

User requests lap recording/adaptation outside the control process, with
CSV-compatible waypoint output over ROS. Implemented `lap_adapter_node.py`,
versioned `WaypointCourse` and `LapTelemetry` messages, and a controller-side
transport link. Controller publishes telemetry after drive/stop publication;
adapter owns lap recording, proposal services/preview and map perception when
adaptation is enabled. Unmapped-point association runs once per classified scan.
The shared MPPI planner rejects old-course completed/in-flight snapshots after
course activation. Initial speed profile must be activated before driving.

Update requests use controller session, revision and update ID; services report
queued activation, and recording waits for controller acknowledgment. Original
route and active lateral budgets survive adapter restart through the active
message; partial telemetry/history do not. Gaps discard partial laps. Optional
`lap_adapt_output_csv` writes activated x,y,yaw,v rows, not unacknowledged requests.
See `docs/lap-adapter-node.md` for architecture and minimal ROS checks.

Local focused validation (ROS-free transport, adapter, corridor, metrics and
preview tests): 60 passed, ROS smoke test skipped because ROS/generated messages
are unavailable. Full `mppi/test` run timed out at 120 seconds after 18 progress
dots. Additional host checks returned 53 passed, 3 subtests passed and one known
failure: `test_node_setpoints.py::ScanGeometryTest::test_grid_follows_scan_layout`
references removed `MPPI._scan_geometry`; that method is also absent in HEAD.
No ROS build, node exchange, on-car latency, or trajectory experiment performed.
User requests no broad test expansion; ROS checklist is build + one smoke test +
stationary launch/reset check.

## ROS smoke-test follow-up: service handle property collision

User reports the car-side command
`python -m pytest -q -rs mppi/test/test_lap_adapter_ros.py` reaches adapter
construction but fails with:
`AttributeError: property 'services' of 'LapAdapterNode' object has no setter`.
Evidence is the supplied traceback; no rosbag or runtime data used.
`LapAdapterNode._create_services` assigned handles to `self.services`, colliding
with the read-only `rclpy.node.Node.services` property. Renamed storage to
`self._lap_services`. Added a ROS-free regression with a read-only base-class
`services` property and verified all four handles are retained without assigning
that property.

Validation command:
`../../venv/bin/python -m pytest -q -rs mppi/test/test_lap_adapter_transport.py mppi/test/test_lap_adapter_ros.py`
returned **9 passed, 1 skipped in 3.78s**. ROS smoke test remains skipped locally
because ROS/generated messages are unavailable. Car-side rerun required; this
fix does not establish successful ROS initialization or driving readiness.
No trajectory experiment performed; no trajectory data or plot available.

## Follow-up: timings after process split

User asks: “Are these timings better?” Evidence: supplied console summaries at
ROS timestamps 1796778584–1796778587; no rosbag, raw samples, trajectory, loaded
parameters or hardware telemetry supplied. First and last stage lines are
truncated. Compared supplied complete windows with earlier report above; no
new runtime experiment or analysis command run. These are unmatched windows,
not a controlled before/after benchmark.

| Mean (ms) | Earlier windows | New complete windows |
| --- | --- | --- |
| MPC period | 70.64, 102.69, 55.66 | 32.59, 30.17, 30.68 |
| Tracker total | 18.95, 35.55, 16.50 | 16.97, 15.41; preceding partial window 22.28 |
| Broader MPC path before metrics | 40.63, 58.00, 29.96 | 21.91, 21.27, 21.51 |
| Host metrics | 8.21, 11.55, 7.02 | 1.13, 1.05; preceding partial window 0.65 |
| Planner computation | 93.80, 89.04, 79.94 | 81.95, 83.58, 90.49 |

Summary plot of reported mean MPC intervals (ms); windows are not paired:

```mermaid
xychart-beta
    title "Reported mean MPC interval (ms): unmatched windows"
    x-axis [Old1, Old2, Old3, New1, New2, New3]
    y-axis "ms" 0 --> 110
    bar [70.64, 102.69, 55.66, 32.59, 30.17, 30.68]
```

Interpretation: command cadence and metric overhead improved substantially in
these samples; planner computation has not clearly improved. New mean MPC
intervals imply roughly 31–33 Hz, below requested 50 Hz. New control latency
means are 22.35–23.08 ms; 64/99 reported ticks exceed 20 ms. MPC period p95 is
42.05–55.30 ms, maxima 59.45–78.05 ms. Lap telemetry means are 0.39–0.88 ms
across supplied stage windows, with a 6.95 ms maximum: small on average, not
zero-cost.

Plan-age means remain 124.66–147.02 ms and supplied p95 values 167.90–188.86 ms.
The explicit rejection `Corridor plan age 0.208s exceeds 0.200s limit` shows
stale-plan stops remain. Successful-tick summaries do not include every rejected
plan age; their maxima below 200 ms do not contradict that rejection. Fallback
counts do not establish reused drive commands; configured fallback ticks are
zero. No evidence of driving readiness from these summaries.

Next: capture full logs/bag and compare a stationary repeat with selected-path
publication disabled (currently enabled), holding other settings fixed. Check
CPU/power/thermal telemetry and planner stage timing before attributing residual
jitter to GIL or solver load. Do not relax stale-plan safety limits to hide stops.
No trajectory plot possible without trajectory data; plot above visualizes only
provided timing summaries.

## Follow-up: first lap reaches maximum speed

User reports: “It's going to max_speed on the first lap itself”. No bag or
active-course/command samples supplied; cannot determine where along the route
this happens. Source inspection of `compute_speed_profile` in
`mppi/scripts/lap_adapter.py` shows initial speeds use
`min(max_speed, sqrt(initial_alat / abs(smoothed_curvature)))`, followed by
closed-loop acceleration/braking constraints. `initial_alat` limits lateral
acceleration, not straight-line speed or longitudinal acceleration. With preset
`initial_alat=1.5` and `max_speed=3.0`, curvature at or below approximately
0.167 1/m (radius at least 6 m) permits reaching the hard speed cap, subject to
braking/acceleration constraints. Manual proposal approval does not prevent
this: initial profile already allows it. Current design has no separate
lap-dependent straight-line speed ceiling. Lowering `initial_alat` mainly
reduces corner speeds; lowering `max_speed` limits every lap, not only lap one.
For conservative initial testing, lower YAML `max_speed` and restart. A distinct
initial lap speed cap with approved increments would require implementation.
No runtime experiment performed; no trajectory data available for a plot.

## Next controlled checks

Capture loaded ROS parameters, exact solver/build version, odometry arrival
rate, QP iteration counts, and Jetson CPU/power/thermal telemetry. Compare with
previous fast run under the same configuration. With vehicle stationary or
wheels lifted, compare stage profiling and optional debug publications enabled
versus disabled, one change at a time. Instrument remaining host work before
changing safety limits or reducing corridor solver iterations. No parameter or
controller implementation changes made during this analysis.
