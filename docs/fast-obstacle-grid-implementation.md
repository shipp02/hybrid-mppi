# Fast appearance, filtered disappearance: implementation handoff

## Goal and scope

Replace accumulated log-odds occupancy with an asymmetric local obstacle grid:

- A valid, spatially supported hit blocks MPPI in its first processed scan.
- Removing an obstacle requires several distinct scans with positive free-space
  evidence, or a bounded unobserved-obstacle timeout.
- Invalid readings never mean free space.
- Reprocessing a cached scan never adds confirmation or refreshes obstacle life.
- Keep computation on the existing JAX device; keep ROS, clocks, publication,
  timing, and metadata validation in the host layer.

Implement perception and its directly necessary controller integration only.
Do not change MPPI sampling, cost weights, vehicle model, or tracking policy.
This is a design specification, not an implemented or validated safety system.

## Evidence motivating this design

Current files: `mppi/scripts/occupancy_grid.py`, `mppi/scripts/mppi_node.py`,
`mppi/scripts/selected_path_publisher.py`, and `config/car_config.yaml`.

Current cells saturate at -4 log-odds. A hit adds 0.85 and occupancy requires
>=0.5: six uninterrupted hits are needed to occupy a previously free cell.
At 15 Hz, first through sixth hit spans about 333 ms. Moving endpoints and
interpolation can make this longer. Scan-once replay of
`20261130_214330_run` found approximately 0.53–1.13 s delays; this is not an
exact replay of its control callbacks.

A separate 321-scan replay of `../../rosbags/lidar_grid_debug` found:

- At scan 177, our accumulated grid had 686 occupied cells versus 219 in
  `origin/shuyu/simple-mppi` (`b423178`), using a common grid size and inflation.
- Rejecting readings <=5 cm alone changed zero cell categories in this replay.
- Our accumulated grid had less UNKNOWN than the scan-only grid. UNKNOWN itself
  is not blocked under either implementation's current collision policy.

These observations motivate reducing historical occupancy buildup; they do not
establish that every extra occupied cell is false. The bag has no ground-truth
free-space annotation. Earlier notes in `docs/lidar-grid-debug-findings.md`
describe older semantics and must not be treated as current implementation facts.

## Required behavioral contract

1. Appearance does not depend on previous free-space evidence.
2. Spatial support uses only the current scan, never a previous scan.
3. Hit wins over free whenever endpoint and free masks overlap.
4. Supported hit refreshes occupancy. Unsupported hit cannot create occupancy,
   but still limits how far its ray may clear existing occupancy.
5. Missing/invalid/occluded observations do not clear an obstacle immediately.
6. Free confirmations count distinct scans, not control ticks.
7. No bilinear interpolation of occupied labels, lifetimes, or counters.
8. Grid remains anchored to its last integrated scan pose. Do not warp history
   into every control pose or assign an old scan the new control pose.
9. Geometry comes from LaserScan metadata, not hardcoded angle endpoints.
10. Timeout means forgotten/UNKNOWN, not measured FREE. With UNKNOWN currently
    nonblocking, timeout still removes collision protection: test this explicitly.
11. Stale or missing scans invoke a host stop policy. Do not let the grid expire
    to a drivable empty scene while the sensor is unavailable.

## Configuration and provisional values

Declare generic ROS defaults in code; put car-specific settings below in
`config/car_config.yaml`. Names below are proposed new parameters. Values are
starting points for replay, not approved driving settings.

| Parameter | Initial replay value | Meaning |
|---|---:|---|
| `grid_min_hit_range` | 0.05 m | Extra lower bound, in addition to `range_min` |
| `grid_spatial_support_enabled` | true | Same-scan confirmation |
| `grid_support_window` | 2 | Neighbor offsets on each side, excluding self |
| `grid_support_min_neighbors` | 1 | At least one consistent other valid endpoint |
| `grid_support_base_gap` | 0.05 m | Base endpoint-link tolerance |
| `grid_support_spacing_scale` | 2.0 | Range/angular-spacing allowance |
| `grid_support_max_link` | 0.20 m | Absolute endpoint-link cap |
| `grid_clear_scans` | 3 | Consecutive positively clearing distinct scans |
| `grid_obstacle_hold_s` | 0.30 s | Maximum time without supported hit |
| `grid_max_scan_age_s` | 0.20 s | Host stops on stale scan |

Keep existing grid extent, resolution, inflation, and clearance range initially.
Validate positive durations, `max_scan_age <= obstacle_hold`, positive geometry,
nonnegative support gaps, and `1 <= min_neighbors <= 2 * window` when enabled.
Counters must represent `clear_scans` without integer overflow.

**Range-min caveat:** this debug bag reports `range_min = 0`. Merely checking
`range >= range_min` does not reject its 0.002 m readings. The additional car
minimum is explicit policy; verify hardware semantics before deployment. Do not
silently call all short readings free-space/no-return measurements.

Spatial support can reject thin poles, single-beam objects, and distant legs.
Compare enabled/disabled settings and vary support window before driving.

## State and ownership

`OccupancyGrid` owns and returns its updated state. Keep immutable JAX PyTree
style. Suggested dynamic fields:

```python
remaining_hold_s   # [rows, cols] float32; 0 means no retained obstacle
clear_count        # [rows, cols] integer; consecutive clearing scans
visible_free       # [rows, cols] bool; free evidence in last integrated scan
free_distance      # [rows, cols] float32; capped distance to active obstacles
pose               # [3] grid's last integrated scan pose
has_pose           # scalar bool
last_scan_id       # scalar device-compatible sequence identifier
```

No persistent negative free-space evidence, log-odds array, or second immediate
obstacle layer is necessary. Immediate hits reset a bounded retained-obstacle
state directly. Published cells are derived, not a second source of truth.

Host scan cache owns validated metadata, arrival-associated pose, acquisition
stamp, and a monotonic sequence id. Host supplies elapsed monotonic time since
last grid advancement and acquisition age. Use relative float32 seconds for
compute, not absolute epoch seconds/nanoseconds cast to float32.

Only a genuinely newer acquisition stamp increments scan id. Duplicate or older
stamps do not create another observation. Handle clock resets by explicitly
resetting scan bookkeeping and grid, not by accepting backward time silently.

## Pseudocode: host acquisition and control integration

Functions below describe responsibilities, not required exact signatures. Keep
orchestrators as named domain steps; helpers own indexing and construction.

```python
def scan_callback(message):
    geometry = validate_scan_metadata(message)
    if not acquisition_is_new(message.header.stamp):
        return
    pose = associate_pose_with_scan(message.header.stamp)
    scan_cache.accept(message, geometry, pose)


def control_callback():
    observation = prepare_fresh_control_observation()
    if observation is None:
        publish_stop()
        return
    result = control_step(controller_state, observation, course, grid, config)
    publish_control_and_debug(result)


def control_step(state, observation, course, grid, config):
    grid = grid.advance(observation.grid_input)
    reference = build_reference(observation.vehicle_state, course, config)
    solution = optimize_controls(state, observation, reference, grid, config)
    return select_control_outputs(solution, observation, grid, config)
```

`prepare_fresh_control_observation` rejects malformed/stale scans, missing pose,
nonfinite state, and unsafe time jumps. Supply range_min, range_max, scan id,
scan pose, scan acquisition age, elapsed monotonic time, and reset flag.

Prefer timestamp-associated pose using bounded odometry interpolation, including
wrapped yaw and a maximum allowed pose gap. If initially using latest pose at
scan arrival, make that approximation explicit and test it. Do not interpolate
through localization jumps. Reset history after a pose-source/frame change,
unbracketed jump, geometry change, or existing large localization-jump condition.

## Pseudocode: validate rays

Validate metadata on host: finite `range_min >= 0`, finite `range_max > range_min`,
finite positive angle increment, consistent ranges length and angular geometry.
Rebuild fixed geometry only when sensor layout/grid geometry changes.

```python
def classify_ranges(ranges, range_min, range_max, config):
    effective_min = max(range_min, config.min_hit_range)
    valid_return = (
        isfinite(ranges)
        & (ranges > 0)
        & (ranges >= effective_min)
        & (ranges <= range_max)
    )
    safe_ranges = where(valid_return, ranges, 0)
    return ValidatedRays(safe_ranges, valid_return)
```

Accept finite `range_max` returns as endpoints initially; this is conservative.
If driver documentation says exact range_max or +inf means clear-to-max, implement
that as a separately tested no-return class later. Initially +inf, -inf, NaN,
zero, below-minimum, and above-maximum values provide no evidence. Never clamp
invalid readings to a synthetic endpoint.

## Pseudocode: same-scan spatial support

Use a small static beam window, no global clustering or tracking. Never wrap
beam 0 around to the last beam. Invalid neighbors cannot provide support.

Endpoint distance can be computed without precomputing endpoint XY/unit vectors:
for angular separation dtheta, squared separation is
`ri**2 + rj**2 - 2*ri*rj*cos(dtheta)`.

```python
def supported_returns(rays, geometry, config):
    if not config.spatial_support_enabled:
        return rays.valid_return

    count = zeros(num_beams, integer)
    for offset in static_nonzero_offsets(config.support_window):
        neighbor_range, neighbor_valid = shifted_beams_without_wrap(rays, offset)
        dtheta = abs(offset) * geometry.angle_increment
        separation_sq = maximum(
            rays.range**2 + neighbor_range**2
            - 2 * rays.range * neighbor_range * cos(dtheta),
            0,
        )
        spacing = minimum(rays.range, neighbor_range) * dtheta
        allowed_gap = minimum(
            config.support_max_link,
            config.support_base_gap + config.support_spacing_scale * spacing,
        )
        linked = (
            rays.valid_return & neighbor_valid
            & (separation_sq <= allowed_gap**2)
        )
        count += linked
    return rays.valid_return & (count >= config.support_min_neighbors)
```

Safe finite range substitution precedes arithmetic so NaNs cannot leak through
masked calculations. Spatial consistency is not proof an endpoint is real.
Window/support thresholds must preserve the hazards the car must detect.

## Pseudocode: project hit and free evidence

Retain cell-centric projection initially. It already supports free evidence and
is simpler to validate than introducing a new ray traversal or point splatter.
Use actual scan angles. `cell_range`, `beam_index`, and `in_fov` describe cell
centers relative to the LiDAR, including configured rigid sensor offset.

```python
def project_scan(rays, supported, geometry, resolution):
    observed = geometry.in_fov & rays.valid_return[geometry.beam_index]
    endpoint = rays.range[geometry.beam_index]
    raw_hit = observed & (abs(geometry.cell_range - endpoint) < resolution)
    hit = raw_hit & supported[geometry.beam_index]

    # Even an unsupported finite return can occlude the space behind it.
    # Never use a farther supported beam to clear through this return.
    free = observed & (geometry.cell_range < endpoint - resolution / 2)
    free &= ~raw_hit  # remove overlap; hit/endpoint region always wins
    return ScanEvidence(hit, free)
```

This uses the same radial endpoint band as existing code but explicitly removes
hit/free overlap. Test thin objects at cell/beam boundaries. A point-splat design
is a future alternative, not an additional parallel path in this change.

## Pseudocode: warp retained state without smearing

Warp only when a new scan is integrated, from old scan pose into new scan pose.
Use nearest-neighbor inverse sampling of retained state; never interpolate
lifetimes/counters bilinearly. Sample all fields with the same indices.

```python
def align_retained_state(state, new_scan_pose, geometry):
    relative_motion = relative_pose(state.pose, new_scan_pose)
    old_row, old_col, inside = nearest_source_indices(relative_motion, geometry)
    return RetainedState(
        remaining_hold_s=sample_or_zero(state.remaining_hold_s, old_row, old_col, inside),
        clear_count=sample_or_zero(state.clear_count, old_row, old_col, inside),
    )
```

Nearest sampling can lose a small obstacle under subcell motion; test translation
and rotation of one-cell obstacles. Do not hide failures with unconditional
history dilation, which can recreate occupancy thickening. If preservation is
insufficient, evaluate conservative forward splatting of active cells as a
separate measured change, with bounded extent and no repeated growth.

## Pseudocode: asymmetric update and expiry

Host elapsed time advances lifetime every control tick. Only distinct scans
supply observation evidence. Acquisition age prevents delayed scans refreshing
old obstacles as though their returns were current.

```python
def advance_grid(state, observation, geometry, config):
    state = reset_if_requested(state, observation.reset)
    aged = age_retained_obstacles(state, observation.elapsed_s)
    updated = conditional_new_scan_update(aged, observation, geometry, config)
    return refresh_collision_field_if_needed(updated, state, config)


def age_retained_obstacles(state, elapsed_s):
    hold = maximum(state.remaining_hold_s - elapsed_s, 0)
    count = where(hold > 0, state.clear_count, 0)
    return replace(state, remaining_hold_s=hold, clear_count=count)


def integrate_new_scan(state, scan, geometry, config):
    retained = align_or_reset_retained_state(state, scan.pose, geometry)
    rays = classify_ranges(scan.ranges, scan.range_min, scan.range_max, config)
    supported = supported_returns(rays, geometry, config)
    evidence = project_scan(rays, supported, geometry, config.resolution)
    retained = apply_obstacle_evidence(retained, evidence, scan.age_s, config)
    return assemble_scan_state(state, retained, evidence.free, scan)


def apply_obstacle_evidence(retained, evidence, scan_age_s, config):
    active = retained.remaining_hold_s > 0
    clear_count = where(
        active & evidence.free & ~evidence.hit,
        minimum(retained.clear_count + 1, config.clear_scans),
        0,  # no positive free evidence breaks consecutive confirmation
    )
    held = where(clear_count >= config.clear_scans, 0, retained.remaining_hold_s)
    hit_hold = maximum(config.obstacle_hold_s - scan_age_s, 0)
    held = where(evidence.hit, hit_hold, held)
    clear_count = where(evidence.hit | (held <= 0), 0, clear_count)
    return RetainedState(held, clear_count)
```

`conditional_new_scan_update` uses `jax.lax.cond` on dynamic scan id comparison;
duplicate scans do not run ray validation, support, projection, or warping.
`assemble_scan_state` advances pose, visible-free mask, scan id, and has-pose.
It owns state construction rather than exposing it to the controller orchestrator.

Recompute distance field on each new scan/geometry change, or when expiry changes
the active mask on a duplicate-scan tick. Otherwise reuse previous field. Counter
or lifetime changes alone do not require another distance transform. On a
new-scan warp, recompute even if an inexpensive mask-change shortcut is tempting.
No host device readback to decide whether to recompute: use device conditionals.

## Publication and collision queries

```python
def cells(state):
    active = state.remaining_hold_s > 0
    return where(active, OCCUPIED, where(state.visible_free, FREE, UNKNOWN))


def is_free(query_world_positions, state, config):
    local = world_to_scan_frame(query_world_positions, state.pose)
    return query_clearance(local, state.free_distance) >= config.inflation_radius
```

Do not accidentally change public frame conventions. Existing controller passes
vehicle-local rollout coordinates; either adapt those using the current vehicle
pose or move world-to-grid transformation into the existing trajectory helper.
Make the frame explicit at one boundary, not both. Preserve current out-of-grid
query policy initially and test it rather than silently changing it here.

`build_occupancy_grid` must place origin using **grid.pose**, not current control
pose. Publication stamp should identify state observation time consistently;
publishers must not disguise old sensor data as fresh. Keep data categories
UNKNOWN=1, FREE=2, OCCUPIED=3 and ROS values -1, 0, 100. Distance field is computed
from active obstacle cells only, not UNKNOWN. Reset visible-free mask after reset.

## Precomputation: what to keep, merge, or remove

Precomputation is not inherently expensive. Distinguish cached geometry, trace-time
constant construction, compiled intermediates, and per-tick runtime work. Existing
`lru_cache` helpers do not rebuild their NumPy arrays every control tick. Measure
compilation, device memory, and synchronized runtime separately.

### Keep one minimal geometry owner

Cache by the fields a calculation actually depends on, not the entire GridConfig.
Changing inflation must not invalidate beam projection or warp geometry.

| Data | Decision | Reason |
|---|---|---|
| Cell -> beam index | Keep | Avoid per-scan atan2; needed for free evidence |
| Cell range from LiDAR | Keep | Avoid per-scan sqrt; needed for projection |
| Cell in-FOV mask | Keep, or encode sentinel index | Small and prevents invalid indexing |
| Forward row centers / left column centers | Keep as 1-D arrays | Shared by projection and warp; avoid duplicate dense XY caches |
| Dense `_cell_centers` alongside `_polar` | Merge/remove duplicate cache | Broadcast 1-D centers inside warp |
| Per-beam XY endpoints and unit vectors | Do not add initially | Support can use range + angular-offset formula |
| Support offset cosines | Optional tiny cache | O(window), not O(beams * window) pair tables |
| Distance stencil offsets/distances | Keep if using stencil backend | Small, bounded, reusable |
| Full cell-by-stencil neighbor tables | Do not introduce | Millions of entries; avoidable memory cost |
| Multiple warp implementations/switch | Remove unused alternatives after tests | This design needs one discrete-state warp |
| Log-odds constants/fusion helpers | Remove | No Bayesian evidence accumulation remains |

At 140 x 60 cells, float32 ranges + int32 beam indices + bool FOV are about
76 KB (excluding framework overhead). Two float32 1-D coordinate arrays total
800 bytes. These are not the main performance problem. Specify dtypes deliberately;
do not store host float64/index-int64 geometry accidentally.

### Distance field: expensive work is neighborhood evaluation

Current car settings use 0.05 m cells and a 0.47 m distance cap. The circular
stencil has 277 offsets: **8,400 x 277 = 2,326,800 candidate checks** per update.
A materialized float32 candidate tensor alone is about 9.3 MB; indices and other
intermediates can add more. XLA may fuse this, so inspect/profile rather than
asserting that all tensors are allocated.

First optimization: avoid recomputing the field on duplicate unchanged scans.
Second: benchmark a streaming exact capped stencil against current vmap backend:

```python
def capped_distance(active, stencil, distance_cap):
    distance = full(grid_shape, distance_cap)
    for offset, metric_distance in device_loop(stencil):
        shifted_hits = gather_shifted_mask_with_false_outside(active, offset)
        distance = minimum(distance, where(shifted_hits, metric_distance, distance_cap))
    return distance
```

This retains O(cells * stencil) work but bounds explicit working storage to
O(cells), instead of proposing a precomputed neighbor tensor. Use a structured
JAX loop, not hundreds of Python-unrolled loop bodies that inflate compilation.
Outside-grid neighbors are false; do not clamp them into edge obstacles. Verify
against exact CPU Euclidean distance transform as an offline reference.

Do not assume streaming is faster on GPU: it may trade memory for serial kernel
work. Retain only the measured better backend. A true separable exact Euclidean
distance transform is a future option if profiling still identifies this as a
bottleneck. Avoid approximate jump flooding without an explicit conservative
error bound, since overestimated clearance is unsafe. Do not transfer grids to
CPU/SciPy in the control path.

### Do not confuse fewer caches with less work

Removing polar lookup only to recalculate atan2/hypot each scan is not a
simplification in runtime cost. Replacing it with endpoint splatting would still
need free-space ray traversal for filtered disappearance. Keep one projection
representation until benchmarks justify a different architecture.

## Implementation sequence and likely files

1. Add behavior tests and a deterministic synthetic scan fixture.
2. Implement pure range/support/projection helpers and asymmetric state in
   `mppi/scripts/occupancy_grid.py`.
3. Wire range bounds, real geometry, scan identity, scan pose, time, and stale-stop
   policy through `mppi/scripts/mppi_node.py` and observation fixtures.
4. Fix collision-frame and publication-pose integration, including
   `mppi/scripts/selected_path_publisher.py` as needed.
5. Add car tuning to `config/car_config.yaml`; no launch argument per setting.
6. Replay bags and benchmark before selecting distance-field optimization.
7. Update user documentation/results separately from implementation commits.

Read `AGENTS.md`. Use small focused commits. Code/tests/config may share a code
commit; documentation must be a separate docs-only commit. Do not include bag
files or generated benchmark artifacts in commits.

## Required tests

- Bounds: NaN, +/-inf, zero, below range_min, equal range_min, configured minimum,
  exact range_max, above range_max; invalid metadata rejected on host.
- `range_min=0` does not magically filter 0.002 m; configured minimum does.
- Support: isolated hit rejected when enabled, two coherent hits accepted on first
  scan, no wrapping at scan edges, invalid neighbors ignored, distant separation
  capped, disabled support passes all valid returns, beam-boundary thin hazards.
- A previously free cell becomes occupied on its first supported hit.
- Endpoint/free overlap never clears a supported or unsupported endpoint band.
- Unsupported endpoint cannot clear behind itself.
- Three distinct clearing scans remove occupancy; two do not. Duplicate scans
  do not increment clearing count. Invalid intervening scan breaks consecutive
  confirmation. Supported hit resets clearing count and lifetime.
- Timeout advances with elapsed time, including duplicate control ticks; no
  artificial extension from replaying a cached scan. Expiry publishes UNKNOWN
  unless last scan positively observed that cell free.
- Stale scan causes stop before forgotten obstacles become an empty driving scene.
- New scan delayed by acquisition age receives only remaining lifetime.
- Reset/localization jump/frame/geometry change clears retained state correctly.
- Motion: static wall, translating/rotating car, subcell one-cell obstacle; no
  unbounded band growth after repeated scans. Duplicate ticks do not warp.
- Collision query and published origin agree with scan frame while vehicle moves.
- Distance field: empty/full masks, single hit, edges/corners, cap, inflation
  boundary; compare backends to exact Euclidean reference.
- New dynamic scan ids/poses/times do not trigger JAX recompilation; fixed shapes.

## Replay and acceptance plan

Use `../../venv/bin/python`. Do not install another environment.

1. `../../rosbags/lidar_grid_debug`: all 321 scans. Compare old log-odds,
   `shuyu/simple-mppi`, and proposed grid with support enabled/disabled.
2. `../run-logs/20261130_214330_run/bag`: entry intervals near 168.14, 176.27,
   and 187.27 seconds relative to bag start. Verify time origin rather than
   assuming the user's approximate 158 s refers to the same clock.
3. Integrate every distinct scan once for evidence. To measure production latency,
   also replay actual control timing using drive stamps and age metrics when
   available. Never claim scan-once delay is a universal upper bound.

Report first raw endpoint, first supported endpoint, first occupied cell, first
inflated collision region, positive-clearing delay, timeout behavior, rejected
hazards, and occupied-band thickness. Separate measurement timestamps from
compute completion and physical actuation. Without ground truth, say occupancy
unsupported by current scan, not proven false positive.

Acceptance: supported hits appear in their first update; disappearance obeys
explicit confirmation/timeout rules; invalid rays never fabricate free space;
no repeated-scan confidence gain; no historical band growth in static-wall tests;
no missed annotated legs/thin hazards under chosen support settings. Benchmark
warm compile time, synchronized steady-state median/p95/p99 update latency,
duplicate-scan latency, and peak memory on target Jetson. Desktop timing is not a
Jetson performance claim. List unrun tests and limitations explicitly.
