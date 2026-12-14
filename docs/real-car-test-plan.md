# Real-car test plan: kinematic MPPI + acados MPC

One pipeline: kinematic MPPI plans on a background thread and acados tracks the plan on
each odometry message. Settings are in `config/car_config.yaml`.

---

## 0. Pre-flight checks on the car (before moving)

1. **Localization:** `ros2 topic echo /fusion/pose/odom --once` shows a map-frame pose, and
   the odom rate is at least 50 Hz (MPC solves run in `odom_callback`, capped by
   `corridor_mpc_rate_hz: 50.0`).
2. **LiDAR offset:** `lidar_forward_offset` is `0.0`, but the CoM pose on
   `/fusion/pose/odom` puts the LiDAR 0.10 m ahead. Check obstacle registration with the
   car stationary before driving.
3. **acados build and environment:**
   ```bash
   export ACADOS_SOURCE_DIR="$HOME/acados"  # adjust to car's acados 0.6.0 path
   export LD_LIBRARY_PATH="$ACADOS_SOURCE_DIR/lib:$ACADOS_SOURCE_DIR/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
   ```
   Confirm `install/hybrid_mppi/lib/hybrid_mppi/acados_tracker/acados_ocp.json` and
   `libacados_ocp_solver_mppi_bicycle_tracker.so` exist (built with
   `-DMPPI_BUILD_ACADOS=ON -DACADOS_ROOT="$ACADOS_SOURCE_DIR"`), and that
   `~/car_jax_setup/.venv-jax/bin/python` can import `acados_template` and `casadi`.
4. **Keep a hardware deadman / teleop override ready** for every run.

---

### Step 1 — Stationary / low-speed dry run (`1.5 m/s`)
Before full speed, verify the solver loads (`AcadosTracker` matches `acados_ocp.json`), background MPPI starts, and 50 Hz MPC solves succeed without `fallbacks` or `tail_clamps`:

```bash
ros2 launch hybrid_mppi car_launch.py \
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

### Step 2 — Nominal speed (`2.0 m/s` -> `2.5 m/s` -> `3.0 m/s`)
```bash
ros2 launch hybrid_mppi car_launch.py \
  max_speed:=2.0 \
  run_label:=kinematic_async_mpc_2p0
```

**Tuning guide:**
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

Compare `/mppi/metrics/route_speed`, `commanded_speed`, `measured_speed`, `compute_ms`, `period_ms`, `odom_age_ms`, `scan_age_ms`, and `fallback_used` across the two steps.
