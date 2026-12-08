# Async MPC car readiness at `61fbfe8`

## User report

> Is this branch ready to be tested on the car? The config/car_config_kinematic_async is update with configs for latest changes?

## Evidence

Reviewed `config/car_config_kinematic_async_mpc.yaml`, `config/car_config.yaml`, the ROS parameter and solver loading paths, the checked-in `mppi/generated/acados_tracker/acados_ocp.json`, and the simulation results in `docs/issues_async_mpc.md` §6. No car logs, bags, or new trajectory runs were used; no new plots to report.

- `git log -8 --oneline -- config/car_config_kinematic_async_mpc.yaml` shows `b61ccf5` as its latest change. Grid sizing from `992d772` is automatic. `06f0c93` and `61fbfe8` did not update the preset.
- Loaded the YAML through `tunable_config_fields`, `config_value`, and `MPPIConfig` (same conversions as the node, without ROS). Result: `H=40`, `dt=0.05`, `integrator=rk4`, `max_speed=2.0`, `corridor_async=True`, `steering_delay_s=0.0`. The checked-in solver's horizon and duration match (40 steps, 2.0 s); this was not a solver load test.
- The preset leaves `course_lat_accel_max`, `explore_lat_accel`, `lat_accel_cost_ref_speed`, corridor yaw/steering regularization, continuous alignment, radius re-evaluation, and shifted-plan fallback at disabled defaults. Simulation §6 uses different settings for route tracking and obstacle avoidance; do not enable radius re-evaluation across both based on those results.
- ROS loads a prebuilt solver (`generate=False`). Checked-in JSON has `nx=6`, `np=10`, and `idxsh_0=[]`: baseline ball solver without stage-zero slew slack, not the `solver_fix3a` used in combined simulations. Rebuilding unchanged generated sources does not add slack.
- `ControlObservation.previous_control` defaults to `None`. The runtime constructor leaves it unset and async submission does not fill it, so the stage-zero MPPI continuity fix in §6 is not active through the ROS node. This requires code, not YAML.
- Async preset still selects `/pf/pose/odom` and `lidar_forward_offset: 0.0`; default car preset selects `/fusion/pose/odom` and `lidar_forward_offset: 0.10`. Verify the intended publisher, frame, TF, and pose-to-rear-axle offset before changing values. The pose-to-LiDAR offset and pose-to-rear-axle offset are separate.

## Validation and decision

- `python3 -m pytest -q -rs mppi/test/test_config_parameters.py mppi/test/test_tracker_runtime_config.py mppi/test/test_corridor.py mppi/test/test_occupancy_grid.py`: 44 passed, 5 skipped (requires `acados_template` and `ACADOS_SOURCE_DIR`).
- `python3 -m pytest -q mppi/test`: timed out after 120 s, after printing 17 passing test dots; full suite not verified.
- ROS 2 CLI unavailable here; no on-car or installed solver validation.

Not cleared for a moving test of the latest MPC stack. First verify localization and scan registration, build and load the intended solver, and check startup, command mux, and emergency stop with wheels off the ground. Verify solver timing against the 20 ms budget and look for rejected commands and stale plans. Only then consider a controlled low-speed baseline run under `docs/real-car-test-plan.md` Phase 2, or test a separately validated preset for the new stack.

## Follow-up: runtime wiring, regenerated solver, and updated preset

- `b7ba708`: supply the last MPC action to async MPPI, including a matching input shape during JAX warmup.
- `cf077a4`: regenerate the prebuilt ball solver with stage-zero slew slack. Used `../../venv/bin/python` to run `tools/generate_acados_tracker.py --max-speed 6.0` with acados v0.6.0 and CasADi 3.7.2. The 6 m/s value preserves the generated default; the async YAML runtime cap remains 2 m/s.
- `1cbbf4c`: enable course curvature speed limits, speed-scaled exploration/cost, yaw and steering regularization, and continuous alignment. Keep radius re-evaluation and shifted-plan fallback off. Keep PF odometry and zero delay/lever-arm settings pending on-car geometry checks. The updated YAML resolved through the node's config conversions and its horizon matched the generated solver.

`../../venv/bin/python -m pytest -q mppi/test/test_config_parameters.py mppi/test/test_corridor.py mppi/test/test_occupancy_grid.py mppi/test/test_shutdown.py mppi/test/test_corridor_sim_predictor.py`: 49 passed. A separate run including `test_node_setpoints.py` reported 41 passed and one failure in `test_grid_follows_scan_layout` (references removed `MPPI._scan_geometry`). Standalone build via `cmake -S tools/acados_solver -B <build> -DGENERATED_DIR=<generated> -DACADOS_ROOT=<acados>` and `cmake --build <build>` passed; `tracker_example` reported `SUCCESS!`. `test_tracker_runtime_config.py` with the compiled solver: 5 passed (including the new slack regression test), 1 failed (`test_corridor_objective_is_invariant_to_mppi_control_references`, cost `0.0` vs. `0.0281`). No new trajectory runs or car validation. Rebuild with `MPPI_BUILD_ACADOS=ON` on the car before any bench checkout.
