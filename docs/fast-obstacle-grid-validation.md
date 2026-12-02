# Obstacle-grid replay results and Jetson benchmark

## Scope

Validation of the asymmetric grid described in
`fast-obstacle-grid-implementation.md`. No controller settings were changed by
this analysis. Existing vmap exact capped-stencil distance backend is retained.
No new test files were added. Generated JSON/images remain outside the repository.

These results are **not driving-safety acceptance**. Thin-hazard checks found
misses in both spatial support and cell-centric projection; see below.

## Reproduce the second-bag replay

From repository root, using the existing development environment:

```bash
../../venv/bin/python tools/replay_obstacle_grid.py \
  ../run-logs/20261130_214330_run/bag \
  --plots /tmp/obstacle-grid-intervals \
  > /tmp/obstacle-grid-replay.json
```

Dependencies: existing JAX, NumPy, PyYAML, rosbags; matplotlib only with `--plots`.
`--config` defaults to current `config/car_config.yaml`, not the historical run
configuration. Script compares support enabled/disabled without editing YAML.

Default windows are **167.14–169.14, 175.27–177.27, 186.27–188.27 seconds** from
bag start. All earlier distinct scans are integrated to warm retained history.
Pose association uses bounded, yaw-wrapped `/pf/pose/odom` interpolation, with
0.20 s maximum bracketing gap. Unbracketed poses or localization jumps skip the
scan and reset the next integration; no interpolation through jumps. This differs
from production's documented latest-pose-at-arrival approximation.

Time-origin verification:

- Bag start: `1796093012352232029` ns.
- First scan acquisition stamp: **0.147114 s after bag start**.
- Bag receipt minus acquisition stamp: median **0.591 ms**, p95 **2.663 ms**
  across the replay prefix.
- Each requested window contains **30 scans**. Fourteen scans in the prefix
  lacked acceptable pose association; no duplicate/older scans were integrated.
- Event labels are acquisition-header seconds relative to bag start, not seconds
  since the first scan and not the earlier approximate 158 s reference.

Replay advances lifetimes using acquisition intervals and gives each scan zero
acquisition age. It does **not** reproduce control callbacks, stale-stop timing,
compute completion, drive publication, or physical actuation.

## Results: support enabled

| Window center [s] | Occupied cells, min–max | Median clearing delay from first free scan | Median timeout age since last hit | Retained band span p95 |
|---|---:|---:|---:|---:|
| 168.14 | 174–284 | 133.82 ms | 333.25 ms | 0.149 m |
| 176.27 | 170–242 | 133.54 ms | 333.03 ms | 0.121 m |
| 187.27 | 175–273 | 133.13 ms | 333.27 ms | 0.121 m |

**Appearance:** zero supported projected hit cells were missing from occupancy in
all three windows. A supported hit appears in its first integration. This is a
per-cell contract, not an object-specific end-to-end detection-delay estimate.
The diagnostic forward corridor already contains returns at the start of each
window, so its first-hit timestamps cannot identify the entering object's onset.

**Clearing:** three distinct positive-free scans remove retained occupancy. In
these ~15 Hz sequences, first through third free scan span ~133 ms. Measured
maximum spans were 135.65, 135.21, and 135.42 ms. Counts of positively cleared
cell observations were 221, 134, and 196. Counts are sampled grid cells, not unique
objects or persistent world identities. Nearest-neighbor alignment follows the
same history sampling as production. Streaks beginning before a window are
excluded from delay estimates when their start is unknown.

**Timeout:** 129, 72, and 90 cell observations expired in the windows. Maximum
observed ages were 336.07, 335.62, and 334.13 ms. Configured lifetime is 300 ms;
scan-once replay only observes expiry at the next scan, adding scan quantization.
Production ages on control ticks, not just scans; these are not production upper
bounds.

**Band thickness:** metric is per-beam radial span of occupied cell centers within
+/-0.5 m of a currently supported endpoint, plus one 0.05 m cell width. It can
include separate surfaces and retained history; it is not physical wall thickness.
Current-scan-only p95 span was ~0.100 m in all windows; retained p95 was
0.121–0.149 m. Median span was 0.050 m for both. Maximum retained local span was
0.582 m versus current-scan maxima ~0.149–0.150 m. Thus retained history still
adds local extent; these windows do not establish zero thickening or absence of
unbounded growth under every motion sequence.

With support **disabled**, occupied ranges were 174–286, 171–242, and 175–275;
retained band p95 remained approximately 0.149, 0.121, and 0.121 m. No tuning or
backend decision was made from these small differences.

## Thin-hazard findings

### Recorded narrow returns

Script identifies coherent 1–3-beam runs at ranges 0.3–4 m in the forward
+/-60-degree sector, using the configured support-link thresholds. Across the
three windows it found **22, 27, and 32 candidate observations**. Support enabled
fully rejected all of these candidate observations; support disabled rejected
none. Repeated observations are counted repeatedly, not tracked as objects.

These are **not annotated legs or verified hazards**. Candidate boundaries also
depend on the analysis range/angle crop. Rejecting them cannot be called either
correct noise suppression or proven false negatives without annotation. Diagnostic
plots overlay supported endpoints (green), unsupported endpoints (red), and
retained occupancy (gray); they support inspection, not ground truth.

### Controlled thin poles

Replay script also evaluates 72 ideal circular-pole scenes: diameters 0.02,
0.05, 0.10 m; distances 1, 2, 4 m; beam phases zero/half-beam; forward and lateral
shifts zero/half-cell. Background is a finite 10 m return, with no noise.

- **3/72 filtering misses:** a 0.02 m pole produced one valid beam and two
  projected endpoint cells, but support rejected it. Disabling support occupied
  both cells. Cases occurred near 2.025 m and 4.000/4.025 m with a 0.025 m lateral
  shift.
- **11/72 projection misses:** pole produced valid returns, but no grid cell
  center mapped to its endpoint beams. Neither support setting occupied it.
  Example: centered 0.02 m pole at 1 m produced three valid beams but zero
  projected pole cells because the centerline falls between cell columns.
- Some other phases produced no beam return at all; those are distinct sampling
  misses, not counted as filtering/projection misses.

**Safety conclusion:** immediate supported-hit appearance does not guarantee
thin-hazard detection. Disabling support alone does not fix cell-centric
projection misses. No safety approval or automatic tuning change follows from
these results. Fixing projection is a separate measured design change, not part
of this validation task.

## Controlled clearing and timeout probe

Using 206 occupied endpoint cells from a coherent 1 m scan:

- After distinct farther scans at 66.7, 133.3, and 200.0 ms: **206, 206, 0**
  original cells remain occupied. Clearing delay from first free scan: 133.3 ms.
- Reusing the hit scan ID at cumulative 100, 200, 299, and 301 ms: **206, 206,
  206, 0** cells remain. Cached hits do not refresh lifetime.
- Expired endpoint cells publish **UNKNOWN**, not FREE. UNKNOWN remains
  nonblocking, so expiry removes collision protection. These compute-only probes
  deliberately bypass the production stale-stop policy to expose expiry.

## Jetson benchmark: run when hardware is available

Script: `tools/benchmark_obstacle_grid.py`. No ROS or bag required. Dependencies
are the Jetson's existing CUDA-enabled JAX/jaxlib, NumPy, and PyYAML. **Do not
replace Jetson JAX with a generic pip installation.** Use the same Python/JAX
runtime as the controller.

Run with the vehicle stationary and propulsion disabled. Do not run benchmark
alongside a live driving controller. GPU compilation/load may delay control.

From repository root:

```bash
# Set to the Python interpreter used by the controller on this Jetson.
PY=/path/to/controller/venv/bin/python
OUT=/tmp/obstacle-grid-benchmark
mkdir -p "$OUT"

# Save power mode, clock/thermal state, source state and installed packages.
sudo nvpmodel -q > "$OUT/power-mode.txt"
sudo jetson_clocks --show > "$OUT/clocks.txt"
git rev-parse HEAD > "$OUT/revision.txt"
git diff -- mppi/scripts/occupancy_grid.py config/car_config.yaml \
  tools/benchmark_obstacle_grid.py > "$OUT/source.diff"
"$PY" -m pip freeze > "$OUT/packages.txt"

# Device memory stats may be unavailable. tegrastats records system RAM,
# temperature, GPU utilization and frequency during the benchmark.
tegrastats --interval 100 --logfile "$OUT/tegrastats.log" &
TEGRA_PID=$!
trap 'kill "$TEGRA_PID" 2>/dev/null || true' EXIT

# Repeat fresh processes; do not select the best run.
for RUN in 1 2 3; do
  XLA_PYTHON_CLIENT_PREALLOCATE=false "$PY" tools/benchmark_obstacle_grid.py \
    --backend gpu --config config/car_config.yaml \
    --iterations 1000 --warmup 30 \
    > "$OUT/run-$RUN.json" || break
done
kill "$TEGRA_PID" 2>/dev/null || true
trap - EXIT
```

`nvpmodel -q` and `jetson_clocks --show` above only query state; they do not
change power modes/clocks. Keep a documented, deployment-representative power
mode and adequate cooling. Note thermal throttling or concurrent workloads.
The explicit no-preallocation setting is for consistent measurement; if deployment
uses another allocator setting, repeat with that setting and label it separately.

Default is **GPU-required**; unavailable CUDA fails rather than silently using
CPU. `--backend cpu --iterations 10 --warmup 2` is only a script smoke check.
Local CPU smoke check passed; GPU-required failure was verified on CPU-only host.
No Jetson numbers are claimed.

### Output and interpretation

JSON records device/JAX/jaxlib versions, configuration, allocator environment,
trace/lower/compile time, first synchronized execution, memory stats, and
synchronized **median/p95/p99** latency for:

1. **New scan:** coherent surfaces plus invalid rays, prior occupied history,
   50 ms elapsed, 20 ms acquisition age; full projection/warp/field update.
2. **Duplicate unchanged:** same ID, no expiry; reuse collision field.
3. **Duplicate expiry:** same ID, lifetimes expire; recompute collision field.

Inputs are transferred before timing. Every sample blocks on output completion.
Cases repeatedly use fixed resident input states to measure each branch reliably;
this is not a continuously advancing sensor sequence. ROS, input transfer,
publication, MPPI, actuator timing, and whole-controller latency are excluded.

`device_memory_before/after` may be null. When available, allocator peak counters
are process high-water marks, not isolated per-case memory or total Jetson RAM.
Read tegrastats for system pressure; its sampled RAM maximum is not exact
per-kernel peak storage. Dedicated device-memory profiling remains necessary if
allocator stats are unavailable or a backend decision depends on transient peak.

**Keep existing distance backend.** This script benchmarks it only; it does not
implement or choose a streaming alternative. A future alternative requires exact
Euclidean-reference agreement and comparable target-Jetson measurements before
selection. Keep benchmark JSON, telemetry and generated images outside Git.
