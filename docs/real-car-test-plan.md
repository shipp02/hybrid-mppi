# Real-car test plan: side-slip MPPI and multi-rate kinematic MPPI + acados MPC

This test plan covers the configurations that are implemented and runnable in the current codebase:

1. **Baseline kinematic MPPI** (`config/car_config.yaml`): sanity check on localization, `/scan`, `/drive`, and loop timing.
2. **MPPI + side-slip control** (`config/car_config_dynamic_sideslip.yaml`): `dynamics: dynamic`, `tracker: none`.
3. **MPPI (kinematic) + MPC on a separate thread** (`config/car_config_kinematic_async_mpc.yaml`): `dynamics: kinematic`, `tracker: acados`, `tracker_reference: corridor`, `corridor_async: true`.

> [!WARNING]
> **MPPI (side-slip) + acados MPC on a separate thread is NOT supported in the current codebase.**
> `mppi/scripts/mppi_node.py` explicitly rejects `dynamics: dynamic` with `tracker: acados` (`dynamic MPPI requires tracker:=none; acados assumes zero sideslip`). The prebuilt solver in `mppi/generated/acados_tracker/` uses a 6-state zero-sideslip kinematic bicycle, and `mppi/scripts/acados_dynamic_bicycle.py` is a standalone CasADi dynamics prototype not yet wired into `acados_tracker.py`, `generate_acados_tracker.py`, or `mppi_node.py`.

---

## 0. Pre-flight checks on the car (before moving)

1. **Verify `/pf/pose/odom` contract** (critical for dynamic/side-slip mode):
   - MPPI does **not** estimate lateral velocity (`vy`). In `dynamic` mode, `measured_state()` reads `twist.twist.linear.x`, `twist.twist.linear.y`, and `twist.twist.angular.z` directly from `odom_topic` and rejects messages with an empty `child_frame_id`.
   - With the car pushed or driven gently by teleop, inspect:
     ```bash
     ros2 topic echo /pf/pose/odom --once
     ```
     Confirm:
     - `child_frame_id` is non-empty.
     - `twist.twist.linear.x` is `+` forward, `twist.twist.linear.y` is `+` left in the **body/COM frame** (not world-frame velocity and not hardcoded `0`), and `twist.twist.angular.z` is `+` counterclockwise.
     - Odom rate is >= 50 Hz if testing `corridor_mpc_rate_hz: 50.0` (since `_async_mpc_tick` runs in `odom_callback`).
2. **Verify acados build and environment** (required for Phase 2):
   ```bash
   export ACADOS_SOURCE_DIR="$HOME/acados"  # adjust to car's acados 0.6.0 path
   export LD_LIBRARY_PATH="$ACADOS_SOURCE_DIR/lib:$ACADOS_SOURCE_DIR/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
   ```
   Confirm `install/hybrid_mppi/lib/hybrid_mppi/acados_tracker/acados_ocp.json` and `libacados_ocp_solver_mppi_bicycle_tracker.so` exist (built with `-DMPPI_BUILD_ACADOS=ON -DACADOS_ROOT="$ACADOS_SOURCE_DIR"`), and that `~/car_jax_setup/.venv-jax/bin/python` can import `acados_template` and `casadi`.
3. **Keep a hardware deadman / teleop override ready** for every run, especially Phase 1 (dynamic mode skips `brake_before_collision` and `pass_on_one_side`, and `car_config_dynamic_sideslip.yaml` sets `dynamic_feasibility_check: false` to use soft cost-based slip limiting instead of hard trajectory rejection).

---

## Phase 0: Baseline kinematic MPPI sanity check (1–2 laps)

Goal: confirm localization, LiDAR alignment, track waypoints (`levine_real_smooth.csv`), and baseline GPU loop latency before changing planner mode.

```bash
ros2 launch hybrid_mppi car_launch.py \
  max_speed:=2.0 \
  run_label:=baseline_kinematic_2p0
```

**Pass criteria before Phase 1:**
- `latency > 50.0 ms: 0/...` (steady-state `compute_ms` comfortably below `50 ms`).
- `odom_age_ms` and `scan_age_ms` stable and small; no corner scraping or pose jumps.

---

## Phase 1: MPPI + side-slip control (`dynamics: dynamic`)

Config: `config/car_config_dynamic_sideslip.yaml` (`max_sideslip: 0.20` rad ≈ 11.5 deg, `envelope_weight: 100.0`, `dynamic_feasibility_check: false`, `steering_delay_s: 0.0`, `steering_curvature_gain: 1.0`, `steering_offset: 0.0`, `tracker: none`).

### Step 1A — Low-speed check (`1.5 m/s`, 1–2 laps)
Start right at `blend_high_speed` (`1.5 m/s`) so you verify odometry, JAX warmup, and cost behavior without high lateral load:

```bash
ros2 launch hybrid_mppi car_launch.py \
  config_file:=/path/to/repo/config/car_config_dynamic_sideslip.yaml \
  max_speed:=1.5 \
  run_label:=dynamic_sideslip_1p5
```

**Check during & after run:**
- Node does **not** error with `dynamic odometry requires a body/COM child_frame_id`.
- `compute_ms` stays below `50 ms` (`dynamic_substeps: 10` adds GPU compute vs kinematic). If `latency > 50 ms` occurs, halve `num_samples` to `512` (or reduce `dynamic_substeps` only after checking rollouts don't go NaN).

### Step 1B — Tire-model cornering (`2.0 m/s` -> `2.5 m/s` -> `3.0 m/s`)
Once 1.5 m/s runs cleanly, test at `2.0 m/s` (config default) and step up by `0.5 m/s`:

```bash
ros2 launch hybrid_mppi car_launch.py \
  config_file:=/path/to/repo/config/car_config_dynamic_sideslip.yaml \
  max_speed:=2.0 \
  run_label:=dynamic_sideslip_2p0
```

**Tuning guide from recorded logs/bags (`tools/fetch_car_run.sh` + Foxglove):**
- **Car does not slow down enough when sliding past `max_sideslip`:**
  - Inspect measured `beta = atan2(vy, max(vx, 0.5))` and `yaw_rate` in `/pf/pose/odom`.
  - Raise `envelope_weight` (e.g. `100.0` -> `300.0` -> `500.0`) or lower `max_sideslip` (`0.20` -> `0.15` rad) so `total_cost` penalizes excess slip more strongly relative to speed tracking.
- **Car slows down prematurely or corners too conservatively:**
  - Verify `odom_topic` `vy` is not noisy/biased; raise `max_sideslip` slightly (e.g. `0.25`–`0.35` rad) or lower `envelope_weight`.
- **Car runs wide (understeers) on corner entry/exit:**
  - Tire estimates (`tire_mu: 0.8`, `front_stiffness: 20.0`, `rear_stiffness: 20.0`) may not match the floor/tires. Lower `tire_mu` if the real car slides earlier than planned; adjust `front_stiffness` / `rear_stiffness` based on observed understeer/oversteer.
  - Because `steering_delay_s` is `0.0` in dynamic mode, check for late turn-in / oscillation around corners; if severe, lower `max_speed` or increase `rd[1]` / `r[1]`.
- **Car brakes too weakly or sluggishly on speed changes:**
  - Tune `speed_response_time` (`0.25` s) to match actual measured speed step response.

---

## Phase 2: MPPI (kinematic) + acados MPC on a separate thread (`corridor_async: true`)

Config: `config/car_config_kinematic_async_mpc.yaml` (`dynamics: kinematic`, `tracker: acados`, `tracker_reference: corridor`, `corridor_async: true`, `corridor_mpc_rate_hz: 50.0`, `steering_delay_s: 0.0`).

### Step 2A — Stationary / low-speed dry run (`1.5 m/s`)
Before full speed, verify the solver loads (`AcadosTracker` matches `acados_ocp.json`), background MPPI starts, and 50 Hz MPC solves succeed without `fallbacks` or `tail_clamps`:

```bash
ros2 launch hybrid_mppi car_launch.py \
  config_file:=/path/to/repo/config/car_config_kinematic_async_mpc.yaml \
  max_speed:=1.5 \
  run_label:=kinematic_async_mpc_1p5
```

**Check 1 Hz logs immediately:**
- `Control loop: ... latency > 20.0 ms: 0/...` (MPC budget is `1000 / 50.0 = 20.0 ms`).
- `Async corridor ms mean/p90/p95/max`:
  - `plan_ms`: MPPI background thread time (typically 15–40 ms on Jetson).
  - `plan_age_ms`: age of the MPPI snapshot when MPC solves (should stay well under `corridor_max_shift_steps * dt = 0.50 s`, ideally < 60 ms).
  - `mpc_ms`: should be well below `20 ms`.
  - `mpc_period_ms`: close to `20 ms` (or `1000 / odom_hz` if odom < 50 Hz).
  - `k0_max`: typically `0`–`2`; if `k0_max` approaches `10`, MPPI is falling behind.
  - `tail_clamps` and `fallbacks`: should be `0` on clean laps.

### Step 2B — Nominal speed (`2.0 m/s` -> `2.5 m/s` -> `3.0 m/s`)
```bash
ros2 launch hybrid_mppi car_launch.py \
  config_file:=/path/to/repo/config/car_config_kinematic_async_mpc.yaml \
  max_speed:=2.0 \
  run_label:=kinematic_async_mpc_2p0
```

**Tuning guide for Phase 2:**
- **Steering oscillation / twitchiness:**
  - Increase `corridor_steer_rate_weight` from `10.0` -> `50.0` -> `100.0` -> `200.0` (200.0 is used in `levine_launch.py` / `spielberg_launch.py` at 6 m/s).
  - Async MPC ignores `delay_compensation`. To test a measured command-to-wheel dead time, set `steering_delay_s` in the loaded YAML; compare against zero in closed loop first. See [steering-history ablation](kinematic-closed-loop.md#follow-up-preserve-free-corridor-optimization-replay-only-steering).
- **Frequent `Tracker rejected command` / `fallbacks > 0`:**
  - Check whether `r[0] <= 0` (`Invalid corridor: non-positive radius at horizon start`) occurs when the car hugs a wall closer than `obstacle_inflation` (`0.22 m`).
  - Check `mpc_ms` vs `20 ms` budget and whether `odom_age_ms` spikes.
- **High `plan_ms` (> 50 ms) or `k0_max > 2`:**
  - Reduce `num_samples` from `1024` to `512` (note: changing `num_samples` triggers JAX recompilation at startup, not acados regeneration).
  - Or set `profile_control_stages: false` once latency is characterized.

---

## Post-run analysis

Fetch all recorded runs from the car to your laptop and inspect in Foxglove:

```bash
tools/fetch_car_run.sh
```

Compare `/mppi/metrics/route_speed`, `commanded_speed`, `measured_speed`, `compute_ms`, `period_ms`, `odom_age_ms`, `scan_age_ms`, and `fallback_used` across Phase 0, Phase 1, and Phase 2.
