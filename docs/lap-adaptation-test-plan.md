# Lap-by-Lap Raceline & Speed Adaptation Test Plan

This test plan covers validating online lap-by-lap waypoint and speed adaptation across three stages:

1. **Stage 1 — Headless unit & multi-lap simulation** (`mppi/test/test_lap_adapter.py`, `tools/sim_lap_adaptation.py`).
2. **Stage 2 — `f1tenth_gym` + ROS 2** (dynamic tire washout, `/map` EDT, `/mppi/waypoints` updates, and ROS services).
3. **Stage 3 — Real car** (manual approval -> auto speed adaptation -> speed + geometry adaptation).

---

## How the system behaves

Lap recording, proposals and services now run in a separate ROS process. See
[lap-adapter node](lap-adapter-node.md) for messages, activation acknowledgments,
CSV output and the minimal ROS build/smoke checks. `car_launch.py` starts both
nodes; controller waits for initial speed-profile activation before driving.

- **Speed initialization (`lap_adapt_initial_alat`)**: When `lap_adapt_enabled: true`, `LapAdapter` ignores the target speeds in the waypoint CSV and computes a closed-loop curvature- and acceleration-limited speed profile from `lap_adapt_initial_alat` (`2.0 m/s^2` default), `max_speed`, `min_speed`, `max_accel`, and `min_accel`.
- **Hard ceiling (`max_speed`)**: Both `mppi_node.py` and `acados_tracker.py` enforce `max_speed` as a hard limit. Set `max_speed` to the ultimate safety cap for the run (e.g., `3.5–5.0 m/s`) and let `alat` ramp speeds up toward it.
- **Map EDT & obstacle freeze**: Static wall bounds `[d_right, d_left]` come from the uncapped `/map` Euclidean distance transform in `MapMatcher` (`mppi/scripts/map_obstacles.py`), leaving `CORRIDOR_R_MAX` (`0.5 m`) unchanged for `acados`. By default (`lap_adapt_adapt_around_unmapped: false`), waypoints near `UNMAPPED` LiDAR points are frozen for that lap.
- **ROS services**:
  - `/mppi/lap_adapter/apply_update` (`std_srvs/Trigger`): apply the pending lap proposal (used when `lap_adapt_auto_update: false`).
  - `/mppi/lap_adapter/rollback` (`std_srvs/Trigger`): queue the previous course snapshot for controller activation.
  - `/mppi/lap_adapter/reset` (`std_srvs/Trigger`): reset back to initial `lap_adapt_initial_alat` and base CSV geometry.
  - `/mppi/lap_adapter/set_auto_update` (`std_srvs/SetBool`): toggle automatic lap-end application on/off live.
  - Course-changing services report queued requests; matching `active_course` acknowledgment confirms activation.

---

## Stage 1: Unit tests & headless Levine simulation

### 1A. Unit tests (no ROS required)

```bash
pytest mppi/test/test_lap_adapter.py mppi/test/test_control_step.py mppi/test/test_config_parameters.py -v
```

Pass criteria:
- All `test_lap_adapter.py` checks pass (curvature speed profile, forward/backward accel bounds, asymmetric EDT lateral tube, mid-track lap detection, `UNMAPPED` freeze, manual apply/rollback/reset, and pluggable geometry optimizer hook).
- `test_control_step.py` and `test_config_parameters.py` pass without regressions.

### 1B. Multi-lap Levine simulation (`tools/sim_lap_adaptation.py`)

Uses `Plant`, `LaserMap`, `Planner`, `RouteTracker`/`AcadosTracker`, and `CommandPredictor` from `tools/sim_kinematic_corridor.py` on `levineAmazing.yaml` and `mppi/waypoints/levine_real_smooth.csv`:

```bash
export ACADOS_SOURCE_DIR=/path/to/acados
export DYLD_LIBRARY_PATH="$ACADOS_SOURCE_DIR/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"  # or LD_LIBRARY_PATH on Linux
python3 tools/sim_lap_adaptation.py \
  --generate \
  --laps 4 \
  --max-speed 3.5 \
  --target-max-speed 3.3 \
  --initial-alat 1.8 \
  --delay 0.08 \
  --weight 10.0 \
  --route-cost \
  --forecast \
  --solver /tmp/lap_adapt_solver \
  --output /tmp/lap_adapt_sim.png
```

Pass criteria:
- Zero wall collisions (`min_wall_clearance > 0.30 m`).
- Lap times decrease across initial laps and `alat_mean` climbs while any corners hitting `max_lateral_error` or `min_clearance` hold or back off cleanly.
- Inspect `/tmp/lap_adapt_sim.png` to confirm smooth acceleration/braking ramps into corners (no single-knot speed spikes) and geometry staying inside Levine walls.

*(Observed baseline on this branch: Lap 1 `24.19 s` -> Lap 2 `22.68 s` -> Lap 3 `22.52 s` -> Lap 4 `21.98 s`, `min_wall_clearance=0.447 m`, 0 collisions.)*

---

## Stage 2: `f1tenth_gym` + ROS 2 validation

`sim_kinematic_corridor.py` uses a kinematic plant and does not model tire slip/understeer at high lateral acceleration. Validate full ROS plumbing and dynamic cornering washout in `f1tenth_gym` before running on the car.

### 2A. Build with `acados` and `std_srvs`

```bash
colcon build --packages-select hybrid_mppi --symlink-install \
  --cmake-args -DMPPI_BUILD_ACADOS=ON -DACADOS_ROOT="$ACADOS_SOURCE_DIR"
source install/setup.bash
```

### 2B. Launch in `f1tenth_gym` (manual approval first)

Start `f1tenth_gym_ros` on `levine` (providing `/scan`, `/map`, `/ego_racecar/odom`, and LiDAR TF), then launch `mppi_node.py` with conservative speed ceiling and manual approval:

```bash
ros2 run hybrid_mppi mppi_node.py --ros-args \
  -p track:=levine_real_smooth \
  -p odom_topic:=/ego_racecar/odom \
  -p lidar_forward_offset:=0.275 \
  -p use_cpu:=true \
  -p tracker:=acados \
  -p tracker_reference:=corridor \
  -p corridor_steer_rate_weight:=200.0 \
  -p delay_compensation:=0.03 \
  -p speed_lead_time:=0.2 \
  -p brake_lead_time:=0.05 \
  -p max_speed:=5.0 \
  -p publish_corridor:=true \
  -p publish_occupancy_grid:=true \
  -p lap_adapt_enabled:=true \
  -p lap_adapt_auto_update:=false \
  -p lap_adapt_initial_alat:=2.0
```

**Checklist during Stage 2:**
1. **Startup & `/map` EDT**: Confirm node logs `Lap adapter enabled` and does not crash when `/map` arrives; `/mppi/waypoints` displays the curvature-profiled Lap 1 line in RViz/Foxglove.
2. **Lap detection & manual update**: After Lap 1 completes, confirm log prints `Lap 1 complete in ... (clean=..., struggle=..., unmapped=...)`, then call:
   ```bash
   ros2 service call /mppi/lap_adapter/apply_update std_srvs/srv/Trigger
   ```
   Verify `/mppi/waypoints` visually updates and Lap 2 targets higher speed without JAX recompilation pauses (`latency` remains steady).
3. **Rollback & reset services**:
   ```bash
   ros2 service call /mppi/lap_adapter/rollback std_srvs/srv/Trigger
   ros2 service call /mppi/lap_adapter/set_auto_update std_srvs/srv/SetBool "{data: true}"
   ros2 service call /mppi/lap_adapter/reset std_srvs/srv/Trigger
   ```
   Verify each returns `success: True` and `/mppi/waypoints` reverts immediately.
4. **Dynamic slip & backoff**: Let `auto_update` run for 5–8 laps with `max_speed:=5.0`. As corner speed approaches `f1tenth_gym` tire limits, verify `struggling_bins` increases when lateral error exceeds `lap_adapt_max_lateral_error` (`0.25 m`) or steering exceeds `lap_adapt_max_steer_fraction` (`0.85`), holding/backing off corner `alat` instead of washing out into the outer wall.
5. **Unmapped obstacle freeze**: Place a static box in `f1tenth_gym` (unmapped in `/map`), verify `/mppi/map_obstacles` marks it red (`UNMAPPED`), and confirm `unmapped_bins > 0` in the lap summary leaves that sector's waypoints and `alat` unchanged.

---

## Stage 3: Real-car progression

Always keep a hardware deadman/teleop override ready and `/mppi/lap_adapter/rollback` ready in a terminal.

1. **Phase A — Speed-only, manual approval (2–3 laps)**:
   - Set `max_speed: 3.5` (safe hardware ceiling), `lap_adapt_enabled: true`, `lap_adapt_auto_update: false`, `lap_adapt_adapt_geometry: false`, `lap_adapt_initial_alat: 1.5`, `lap_adapt_max_alat: 4.0`.
   - Inspect each lap log before calling `/mppi/lap_adapter/apply_update`.
2. **Phase B — Speed-only, automatic (`lap_adapt_auto_update: true`)**:
   - Enable `lap_adapt_rollback_on_worse_lap: true` so any emergency stop/solver rejection or `> 5%` slower lap automatically rolls back to the previous snapshot.
3. **Phase C — Speed + geometry (`lap_adapt_adapt_geometry: true`)**:
   - Start with `lap_adapt_geometry_wall_margin: 0.35`, `lap_adapt_geometry_step_max: 0.05` so each lap only nudges waypoints up to `5 cm` inward while keeping `>= 35 cm` static map margin.
   - Verify `/mppi/waypoints` in Foxglove before each higher-speed lap and call `/mppi/lap_adapter/rollback` immediately if corner entry feels too tight.
