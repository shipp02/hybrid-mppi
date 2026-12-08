# Async Kinematic Corridor MPC: Speed Sweeps (2–7 m/s), Obstacle Avoidance, and High-Speed Failure Diagnostics

## 1. Context and Prerequisite Fixes

In the Dec 3 real-car run `20261203_182957_kinematic_async_mpc_3p5_cq_0p5` (`../run-logs`), `2.0 s` rollouts (`H = 40`, `DT = 0.05 s`) at `3.0–3.5 m/s` exited the fixed `10 x 10 m` rolling occupancy grid (`tail_clamps`), `plan_corridor` assigned `r = 0.0` to out-of-grid centers, and `clamp_corridor_tail` froze trailing stages onto the last valid ball while `CORRIDOR_SPEED_WEIGHT = 5.5` maintained target speed (~`180–220 ms` command-to-PF lag amplified the resulting transient).

The following workspace fixes were applied prior to the sweeps below:

- `mppi/scripts/occupancy_grid.py`: Added `required_grid_span` and `size_grid_for_horizon` to scale the rolling grid span automatically from `MAX_SPEED` (accounting for horizon time, delay steps, and margin).
- `mppi/scripts/corridor.py`: Updated `corridor_centers_are_usable` and `plan_corridor` so out-of-grid tail centers (`k > 0`, `grid.has_origin`) keep nominal `(x, y)` with `cfg.CORRIDOR_R_MAX` while `k == 0`, uninitialized grids, and in-grid blocked centers remain `0.0`.
- `mppi/scripts/mppi_node.py`: Wired `og.size_grid_for_horizon` into `MPPI.__init__` before creating `PathPublisherProcess`.
- `tools/sim_kinematic_corridor.py` and `tools/avoidance_sim.py`: Wired `size_grid_for_horizon`, allowed `MAX_SPEED = max(3.5, speed)` above `3.5 m/s`, and updated `avoidance_sim.py` to call `build_reference` + `control_step`.

Unit checks (`../../venv/bin/python -m pytest mppi/test/test_occupancy_grid.py mppi/test/test_corridor.py mppi/test/test_corridor_publication.py mppi/test/test_config_parameters.py mppi/test/test_tracker_runtime_config.py -v`): **51 passed, 5 skipped** (the 5 skipped tests in `test_tracker_runtime_config.py` require `ACADOS_SOURCE_DIR`/`TRACKER_NATIVE_DIR`); `git diff --check` exited `0`.

---

## 2. Speed Sweeps up to 7.0 m/s (`tools/sim_kinematic_corridor.py`)

All sweeps ran with `dt_cmd = PERIOD - 0.014 = 0.013 s` (`PERIOD = 0.027 s`, `~37 Hz`), async `Planner` updating every 2 ticks (`54 ms`, returning `pending` with 1-plan staleness), comparing:

- **`cq_0.0`**: `config/car_config_kinematic_async_mpc.yaml` (`corridor_q: 0.0`, `corridor_steer_rate_weight: 10.0`, `tracker_max_steer_rate: pi`)
- **`cq_0.5`**: `../run-logs/20261203_182957_kinematic_async_mpc_3p5_cq_0p5/car_config.yaml` (`corridor_q: 0.5`, same `10.0` steer-rate weight and `pi` slew limit)
- Arms: `ideal_0ms` (0 ms actuator lag / 0 ms `SentSteeringHistory`) vs `lag180_hist180` (180 ms actuator lag + 180 ms `SentSteeringHistory`).

### A. `levineAmazing` (`../mppi-lab/levineAmazing.yaml`) + `levine_real_smooth.csv` forced to constant speed (`10 s`)

`mppi/waypoints/levine_real_smooth.csv` contains corners down to `kappa = 0.926–0.935 /m` (`R ≈ 1.07–1.08 m`); overriding `route[:, 3] = speed` forces unbraked corner entry at full speed.

| Config | Speed (m/s) | `ideal_0ms` | `lag180_hist180` |
|---|---:|---|---|
| `cq_0.0` | 2.0 | completed (`CTE=0.418m`, `hdg=11.7°`, `v_max=1.82`) | completed (`CTE=0.443m`, `hdg=11.7°`, `v_max=1.79`) |
| `cq_0.0` | 3.0 | completed (`CTE=0.384m`, `hdg=25.1°`, `v_max=3.01`) | completed (`CTE=0.361m`, `hdg=21.8°`, `v_max=3.02`) |
| `cq_0.0` | 3.5 | completed (`CTE=0.443m`, `hdg=24.6°`, `v_max=3.50`) | reject `@6.34s`: out-of-bounds controls (`CTE=0.289m`) |
| `cq_0.0` | 4.0 | reject `@7.07s`: horizon-start radius `<= 0` (`CTE=0.259m`) | reject `@5.62s`: stage-0 slew limit (`CTE=0.268m`) |
| `cq_0.0` | 5.0 | reject `@6.10s`: stage-0 slew limit (`CTE=0.197m`) | reject `@5.51s`: out-of-bounds controls (`CTE=0.218m`) |
| `cq_0.0` | 6.0 | reject `@5.18s`: steering slew limit (`CTE=0.193m`, `v_max=5.99`) | reject `@5.00s`: stage-0 slew limit (`CTE=0.210m`, `v_max=5.79`) |
| `cq_0.0` | 7.0 | reject `@4.78s`: stage-0 slew limit (`CTE=0.152m`, `v_max=6.24`) | reject `@4.72s`: stage-0 slew limit (`CTE=0.174m`, `v_max=6.06`) |
| `cq_0.5` | 2.0 | completed (`CTE=0.152m`, `hdg=11.7°`, `v_max=1.70`) | completed (`CTE=0.152m`, `hdg=11.7°`, `v_max=1.72`) |
| `cq_0.5` | 3.0 | completed (`CTE=0.247m`, `hdg=11.8°`, `v_max=3.04`) | completed (`CTE=0.236m`, `hdg=11.7°`, `v_max=3.06`) |
| `cq_0.5` | 3.5 | completed (`CTE=0.245m`, `hdg=11.8°`, `v_max=3.50`) | completed (`CTE=0.186m`, `hdg=13.5°`, `v_max=3.50`) |
| `cq_0.5` | 4.0 | completed (`CTE=0.323m`, `hdg=19.0°`, `v_max=4.00`) | completed (`CTE=0.291m`, `hdg=22.5°`, `v_max=4.00`) |
| `cq_0.5` | 5.0 | completed (`CTE=0.437m`, `hdg=23.0°`, `v_max=5.00`) | reject `@8.32s`: horizon-start radius `<= 0` (`CTE=0.351m`) |
| `cq_0.5` | 6.0 | reject `@7.83s`: horizon-start radius `<= 0` (`CTE=0.446m`, `v_max=5.99`) | reject `@6.16s`: horizon-start radius `<= 0` (`CTE=0.438m`, `v_max=5.99`) |
| `cq_0.5` | 7.0 | reject `@6.26s`: horizon-start radius `<= 0` (`CTE=0.687m`, `v_max=6.68`) | reject `@5.72s`: horizon-start radius `<= 0` (`CTE=0.401m`, `v_max=6.64`) |

### B. `levineAmazing` with curvature-capped corner speeds (`a_lat <= 2.5 m/s^2`, braking `a_dec = 3.0 m/s^2`, `10 s`)

| Config | Target Speed (m/s) | `ideal_0ms` | `lag180_hist180` |
|---|---:|---|---|
| `cq_0.0` | 3.5 | completed (`CTE=0.519m`, `hdg=30.8°`, `v_max=3.50`) | completed (`CTE=0.453m`, `hdg=31.5°`, `v_max=3.50`) |
| `cq_0.0` | 4.0 | reject `@6.97s`: stage-0 slew limit (`v_max=4.00`) | completed (`CTE=0.430m`, `hdg=28.9°`, `v_max=4.00`) |
| `cq_0.0` | 5.0 | completed (`CTE=0.457m`, `hdg=35.9°`, `v_max=5.00`) | reject `@6.13s`: out-of-bounds controls (`v_max=5.00`) |
| `cq_0.0` | 6.0 | reject `@6.13s`: stage-0 slew limit (`v_max=5.41`) | reject `@5.40s`: stage-0 slew limit (`v_max=5.75`) |
| `cq_0.0` | 7.0 | completed (`CTE=0.316m`, `hdg=26.1°`, `v_max=6.06`) | reject `@5.80s`: out-of-bounds controls (`v_max=5.87`) |
| `cq_0.5` | 3.5 | completed (`CTE=0.235m`, `hdg=14.8°`, `v_max=3.50`) | completed (`CTE=0.236m`, `hdg=11.7°`, `v_max=3.50`) |
| `cq_0.5` | 4.0 | completed (`CTE=0.323m`, `hdg=14.8°`, `v_max=4.00`) | completed (`CTE=0.291m`, `hdg=11.8°`, `v_max=4.00`) |
| `cq_0.5` | 5.0 | completed (`CTE=0.359m`, `hdg=21.6°`, `v_max=4.99`) | completed (`CTE=0.342m`, `hdg=19.4°`, `v_max=5.00`) |
| `cq_0.5` | 6.0 | completed (`CTE=0.326m`, `hdg=23.8°`, `v_max=5.86`) | completed (`CTE=0.352m`, `hdg=20.7°`, `v_max=5.40`) |
| `cq_0.5` | 7.0 | completed (`CTE=0.285m`, `hdg=22.5°`, `v_max=5.94`) | completed (`CTE=0.414m`, `hdg=28.0°`, `v_max=5.71`) |

With corner braking enabled, `cq_0.5` completes all target speeds up to `7.0 m/s` on `levineAmazing` in both `ideal_0ms` and `lag180_hist180`.

### C. Straight `±1.4 m` corridor (constant speed, `8 s`, `START = [0, 0, 0, 0]`)

To isolate sustained speed from sharp corners, the car ran down a straight `y = ±1.4 m` corridor using `avoidance_sim.lidar(..., box=(1000.0, 1000.0), wall=1.4)`:

| Config | Speed (m/s) | `ideal_0ms` | `lag180_hist180` |
|---|---:|---|---|
| `cq_0.0` | 2.0 | completed (`CTE=0.000m`, `v_end=1.88`, `v_max=1.90`) | completed (`CTE=0.000m`, `v_end=1.88`, `v_max=1.90`) |
| `cq_0.0` | 3.5 | completed (`CTE=0.021m`, `v_end=3.50`, `v_max=3.50`) | completed (`CTE=0.027m`, `v_end=3.50`, `v_max=3.50`) |
| `cq_0.0` | 5.0 | completed (`CTE=0.105m`, `v_end=5.00`, `v_max=5.00`) | reject `@6.02s`: stage-0 slew limit (`CTE=0.576m`) |
| `cq_0.0` | 6.0 | reject `@3.97s`: stage-0 slew limit (`CTE=0.376m`, `v_max=4.91`) | reject `@2.81s`: stage-0 slew limit (`CTE=0.160m`, `v_max=3.64`) |
| `cq_0.0` | 7.0 | reject `@4.10s`: horizon-start radius `<= 0` (`CTE=1.165m`, `v_max=4.56`) | reject `@3.00s`: stage-0 slew limit (`CTE=0.371m`, `v_max=3.81`) |
| `cq_0.5` | 2.0 | completed (`CTE=0.065m`, `v_end=1.81`, `v_max=1.83`) | completed (`CTE=0.064m`, `v_end=1.81`, `v_max=1.83`) |
| `cq_0.5` | 3.5 | completed (`CTE=0.271m`, `v_end=3.48`, `v_max=3.49`) | completed (`CTE=0.299m`, `v_end=3.48`, `v_max=3.49`) |
| `cq_0.5` | 5.0 | completed (`CTE=0.511m`, `v_end=4.99`, `v_max=4.99`) | completed (`CTE=0.760m`, `v_end=4.88`, `v_max=5.00`) |
| `cq_0.5` | 6.0 | reject `@7.61s`: horizon-start radius `<= 0` (`CTE=1.268m`, `v_max=6.00`) | reject `@7.83s`: horizon-start radius `<= 0` (`CTE=0.981m`, `v_max=6.00`) |
| `cq_0.5` | 7.0 | reject `@6.53s`: horizon-start radius `<= 0` (`CTE=1.239m`, `v_max=7.00`) | reject `@5.24s`: horizon-start radius `<= 0` (`CTE=1.032m`, `v_max=6.24`) |

---

## 3. Obstacle Avoidance Results (`2.0 → 7.0 m/s`, `±1.4 m` corridor)

### A. Direct MPPI (`tools/avoidance_sim.py`, 3 seeds per case)

- **`config/car_config.yaml`** (`steering_delay_s: 0.15`, box at `10.0 m`):
  - `2.0 m/s`: `3/3` passed at `+0.00 m` (`min body gap` `5.7–8.4 cm`), `3/3` passed at `+0.25 m` (`18.7–21.9 cm`)
  - `3.5 m/s`: `3/3` passed at `+0.00 m` (`3.8–17.7 cm`), `3/3` passed at `+0.25 m` (`18.7–24.6 cm`)
  - `5.0 m/s`: `3/3` passed at `+0.00 m` (`12.7–15.0 cm`), `3/3` passed at `+0.25 m` (`9.7–28.1 cm`)
  - `7.0 m/s`: **`2/3` passed** at `+0.00 m` (`seed 0`: `8.9 cm`, `seed 1`: **CONTACT** `-1.8 cm`, `seed 2`: `17.4 cm`), `3/3` passed at `+0.25 m` (`4.4–11.0 cm`)
- **`config/car_config_kinematic_async_mpc.yaml`** (`steering_delay_s: 0.00`, box at `5.0 m`):
  - `2.0 m/s`: `3/3` passed at `+0.00 m` (`9.9–12.9 cm`), `3/3` passed at `+0.25 m` (`17.3–23.1 cm`)
  - `3.5 m/s`: `3/3` passed at `+0.00 m` (`9.9–17.1 cm`), `3/3` passed at `+0.25 m` (`15.6–28.2 cm`)
  - `5.0 m/s`: `3/3` passed at `+0.00 m` (`10.9–23.0 cm`), `3/3` passed at `+0.25 m` (`10.7–17.7 cm`)
  - `7.0 m/s`: `3/3` passed at `+0.00 m` (`10.0–22.7 cm`), `3/3` passed at `+0.25 m` (`5.9–25.1 cm`)

*(Note: at `5.0–7.0 m/s`, single `DT = 0.05 s` steps span `0.25–0.35 m` and can jump over the `|x - box_x| < 0.1 m` telemetry capture window in `tools/avoidance_sim.py`, reporting `+0.00 m / nan m/s` at the box even when `min body gap` and pass status succeed; `tools/avoidance_sim.py` also stops as soon as `x > box_x + 1.5`, so `box = 5.0 m` at `7.0 m/s` terminates in `< 1 s` before multi-second weave develops.)*

### B. Async Corridor MPC (`AcadosTracker`, `car_config_kinematic_async_mpc.yaml`, box at `10.0 m`, `seed = 0`)

| Speed (m/s) | Box Offset | `ideal_0ms` | `lag180_hist180` |
|---:|---|---|---|
| 2.0 | `+0.00 m` | passed (`gap=8.3 cm`, `v@box=1.83`) | reject `@6.21s`: horizon-start radius `<= 0` (`gap=23.4 cm`) |
| 2.0 | `+0.25 m` | passed (`gap=12.1 cm`, `v@box=1.89`) | passed (`gap=12.0 cm`, `v@box=1.86`) |
| 3.5 | `+0.00 m` | reject `@4.29s`: stage-0 slew limit (`gap=11.6 cm`) | passed (`gap=18.2 cm`, `v@box=3.47`) |
| 3.5 | `+0.25 m` | passed (`gap=14.7 cm`, `v@box=3.46`) | passed (`gap=13.7 cm`, `v@box=3.50`) |
| 5.0 | `+0.00 m` | reject `@3.94s`: horizon-start radius `<= 0` (`gap=6.1 cm`) | passed (`gap=11.3 cm`, `v@box=4.99`) |
| 5.0 | `+0.25 m` | reject `@3.81s`: out-of-bounds controls (before box) | passed (`gap=52.3 cm`, `v@box=4.67`) |
| 7.0 | `+0.00 m` | reject `@2.92s`: out-of-bounds controls (before box) | passed (`gap=0.3 cm`, `v@box=5.19`) |
| 7.0 | `+0.25 m` | passed (`gap=7.6 cm`, `v@box=5.06`) | reject `@3.48s`: stage-0 slew limit (before box) |

---

## 4. Failure Diagnostics Above 5.0 m/s

### Mode 1 (`cq_0.0`): HPIPM QP `MAX_ITER` + hard steering slew rejection

1. **Zero steering sensitivity inside the corridor (`mppi/scripts/acados_tracker.py` `_load_corridor_weights`):**
   With `corridor_q = 0.0`, `corridor_track_controls = false`, and `corridor_terminal_xy_weight = 0.0`, the tracker zeroes all `(x, y, yaw)` stage weights, `(x, y, yaw)` terminal weights, control reference weights, and ball-center position weights. Inside the corridor balls, only `v` (`5.5`), `da` (`0.01`), and `ddelta` (`10.0`) remain active, and at SQP iteration 1 (`corridor_sqp_iters = 3`) the MPPI warm start places the iterate on ball centers where the quadratic ball gradient `2 * (x - c_k)` is zero (`mppi/scripts/controller_config.py`).
2. **QP iterate divergence + unslacked slew check (`_read_controls`):**
   Steering slew is a hard constraint (`idxsh = [1]` slacks only the ball constraint), and `dt_cmd = 0.013 s` yields a tight stage-0 slew limit of `pi * 0.013 = 0.04084 rad`. In `6.0 m/s` diagnostics:
   - **Straight corridor (`cq_0.0`, fails `@3.97 s`):** Once MPPI's horizon endpoint oscillated (`nyH = -0.864 -> +1.183 m`, shrinking `r_min` to `0.049 m`), the QP solution drifted `+4.78` to `+12.33 m` outside the corridor balls across the last 10 ticks and hit HPIPM's 50-iteration cap (`qp_stat = [0., 2.]`, `qp_iter = [0., 50.]`) while `SQP_RTI` still exited `status = 0`. At `3.97 s`, HPIPM returned `u_raw[0, 1] = +0.06745` from `prev = -0.0031` (`stage0_slew = 0.07060 > 0.04084`), which `_read_controls` rejected.
   - **`levineAmazing` (`cq_0.0`, fails `@5.18 s`):** Same signature—iterate drift up to `+30.01 m` outside the balls, `qp_stat = [0., 2.]`, `qp_iter = [0., 50.]` -> `acados steering slew limit violated`.

### Mode 2 (`cq_0.5`): High-speed lateral weave into walls -> `non-positive radius at horizon start`

Setting `corridor_q = 0.5` keeps the QP well-conditioned (`svb` stayed `<= 0.78 m` until wall contact), but above `5.0 m/s` the closed loop weaves laterally across the `±1.4 m` corridor (or runs wide on unbraked `R ≈ 1.08 m` turns) until the car's `22 cm` inflated footprint touches an occupied cell at horizon start `k0`, triggering `clamp_corridor_tail`: `Invalid corridor: non-positive radius at horizon start`.

Ablations on the `±1.4 m` straight corridor (`8 s` runs, `ideal_0ms`) isolated three compounding drivers:

1. **MPPI + plant high-speed lateral instability (`max|nom_y| = 2.9–4.8 m`):**
   Because lateral acceleration for fixed steering grows as `v^2 * tan(delta) / WB` (`9–12x` larger at `6–7 m/s` than `2 m/s`) while steering exploration stays fixed (`U_STD = (1.5, 0.15)`, `NOISE_RHO = 0.9`), MPPI rollouts swing meters laterally in `2.0 s`. Even **direct MPPI on the same `Plant`** (no acados, no balls, no async staleness) oscillated to `max|y| = 0.771 m` (`max|nom_y| = 2.905 m`) at `6.0 m/s` and **`max|y| = 2.514 m` (`max|nom_y| = 4.475 m`, outside the `±1.4 m` walls)** at `7.0 m/s`.

   Measured `7.0 m/s` direct-MPPI straight-corridor ablations on `Plant`:

   | Direct MPPI Variant (`7.0 m/s`) | `max|y|` (m) | `max|nom_y|` (m) |
   |---|---:|---:|
   | `u_std_steer=0.15, LEVER=0.27, 18.5 Hz` (default) | 2.514 | 4.475 |
   | `u_std_steer=0.05, LEVER=0.27, 18.5 Hz` | 1.005 | 4.954 |
   | `u_std_steer=0.15, LEVER=0.00, 18.5 Hz` | 1.159 | 4.714 |
   | `u_std_steer=0.15, LEVER=0.27, 37.0 Hz` (every tick) | 3.621 | 5.901 |
   | `u_std_steer=0.05, LEVER=0.00, 37.0 Hz` | 0.927 | 4.549 |

   Excessive fixed steering exploration (`0.15` vs `0.05`) and the unmodeled `0.27 m` PF lever arm ahead of the rear axle each more than doubled peak lateral excursion at `7.0 m/s`.

2. **Tracker slew / rate-weight lag and async plan staleness (`6.0 m/s` straight-corridor ablations):**

   | Async MPC Variant (`6.0 m/s`, `cq=0.5` unless noted) | Outcome | `max|y|` (m) |
   |---|---|---:|
   | `fresh_plan=True` (zero planner staleness) | completed (`8 s`) | 0.794 |
   | `fresh_plan=False`, `steer_w=10.0`, `dt_cmd=0.013` (diag vs ablation)* | reject `@7.61s` (`r<=0`) / completed | 1.405 / 1.164 |
   | `steer_w=1.0`, `dt_cmd=0.013` | completed (`8 s`) | 0.820 |
   | `cq=5.0`, `dt_cmd=0.013` | completed (`8 s`) | 1.075 |
   | `dt_cmd=0.027` (`cq=0.5`) | reject `@7.18s` (`r<=0`) | 1.147 |
   | `RouteTracker` (full `x, y, yaw` inside balls, stale plan) | reject `@5.94s` (`r<=0`) | 1.180 |
   | `corridor_feedback=True` (6.0 / 7.0 m/s) | reject `@5.40s` / `@4.86s` (`r<=0`) | 1.188 / 1.144 |
   | MPPI `Q=(4, 40, 2, 10)` (6.0 / 7.0 m/s) | completed (`6.0`) / reject `@6.21s` (`7.0`) | 1.058 / 1.244 |

   *\*`dt_cmd = 0.013 s` at `PERIOD = 0.027 s` limits stage-0 steering changes to `0.04084 rad/tick` (`1.51 rad/s`, slower than the plant servo's `2.5 rad/s`), which is directly visible before the `7.61 s` wall hit (`steer` saturating at `-0.041 rad/tick` as yaw hits `+75.1°`). Both `RouteTracker` (full `x, y, yaw` weights inside balls) and `corridor_feedback=True` still fail when stale MPPI corridor balls (`c0y -> +1.147 m`) drift into the wall.*

3. **Unbraked `levineAmazing` (`6.0 m/s`, `cq_0.5`):**
   Entering the `R ≈ 1.08 m` turn at `~5.9 m/s` without corner slowing caused wide understeer (`t = 7.67–7.80 s`), collapsing `r[0]` (`0.230 -> 0.049 -> 0.004 -> 0.0 m`) and triggering the horizon-start non-positive radius rejection at `7.83 s`. Curvature-limiting the route speeds (`§2B`) removed this failure through `7.0 m/s`.

---

## 5. Potential Fixes

### Would tuning costs alone solve Section 4?

- **What cost tuning helps with:** Raising `corridor_q` (`0.0 -> 0.5 -> 5.0`) eliminates Mode 1 QP ill-conditioning (`MAX_ITER = 50` divergence), raising MPPI tracking weights (`Q = (4, 40, 2, 10)`) completes `6.0 m/s` (`max|y| = 1.058 m`), and lowering `corridor_steer_rate_weight` (`10.0 -> 1.0`) reduces tracker phase lag (`max|y| = 0.820 m`).
- **Why static cost tuning is insufficient:**
  1. **Speed-invariant steering cost vs. $v^2$ dynamics:** `mppi/scripts/mppi_node.py` (`cost_components`) penalizes raw `R * delta^2` and `Rd * (Delta delta)^2`, not `v^2 * tan(delta) / WB` (`a_lat`). Tuning static `R[1]`/`Rd[1]` high enough for `6–7 m/s` makes steering sluggish in tight `2 m/s` corners, and does not change sampling spread `U_STD[1] = 0.15 rad`.
  2. **Non-cost drivers in `§4`:** Sampling spread (`U_STD[1] = 0.15 -> 0.05` cut `7.0 m/s` `max|y|` from `2.514` to `1.005 m`), the unmodeled `0.27 m` PF lever arm (`LEVER = 0.00` cut `max|y|` to `1.159 m`), async plan staleness (`RouteTracker` and `corridor_feedback=True` still failed on stale corridor balls), hard stage-0 slew at `dt_cmd = 0.013 s`, and unbraked `R ≈ 1.08 m` corner entry cannot be resolved by cost weights alone.

### Proposed Fixes

1. **Speed-normalized exploration & lateral-acceleration costs (`a_lat` / curvature $\kappa$ instead of raw $\delta$):**
   - Scale steering exploration in `sample_controls` and the `STEER_BIAS` pulse in `build_mode_proposals` inversely with $v^2$ (e.g., $\sigma_\delta(v) = \min(\sigma_{\delta,0},\; a_{\text{lat,explore}} \cdot \text{WB} / \max(v, v_0)^2)$), or sample in curvature/lateral-acceleration space and invert via $\delta = \arctan(\kappa \cdot \text{WB} / g_\kappa)$, preserving `0.15 rad` agility at `2 m/s` while suppressing `7 m/s` rollout divergence.
   - Replace or augment fixed `delta^2` / `(Delta delta)^2` in `cost_components` with $a_{\text{lat}}^2$, $(\Delta a_{\text{lat}})^2$, and a soft grip-limit hinge $\max(0, |a_{\text{lat}}| - a_{\text{lat,max}})^2$ so MPPI naturally slows before tight turns even when route speeds are uncapped.

2. **Closed-loop base policy + residual MPPI (eliminate `2.0 s` open-loop rollout drift):**
   - Embed a stabilizing lateral feedback controller (e.g., Stanley / pure-pursuit on `ref`) inside `simulate` and let MPPI sample small residual steering perturbations $\Delta\delta_k$ for obstacle avoidance and raceline shaping, preventing AR(1) noise (`NOISE_RHO = 0.9`) from integrating into `4.5–5.9 m` lateral swings over `14 m` (`2.0 s` at `7 m/s`).

3. **Fix Mode 1 (`cq_0.0`) conditioning without time-locked ball drag + slack stage-0 slew:**
   - Keep non-zero Hessian inside the corridor without fighting longitudinal speed/time-shifts: add small `yaw` (`stage[2]`) and `delta` (`stage[5]`) regularization in `AcadosTracker._load_corridor_weights`, or decompose `(x - c_k)` into along-path and lateral-normal error so only cross-track offset to the ball center is weighted.
   - Alternatively, replace quadratic ball constraints $\|p_k - c_k\|^2 \le r_k^2$ (whose gradient `2 * (x - c_k)` vanishes at `c_k` on SQP iteration 1) with linearized lateral half-space bounds $n_k^\top (p_k - c_k) \in [-r_k, r_k]$ along the nominal normal $n_k$, which give non-zero constraint gradients on iteration 1.
   - Add an L1/L2 slack (`idxsh_0`) to stage-0 steering slew in `build_ocp` (instead of clipping hard at `dt_cmd = 0.013 s` below the servo rate) and fall back in `_async_mpc_tick` to shifting the previous collision-free `tracked` plan (or MPPI `controls[0]`) rather than publishing an immediate stop on a single rejection.

4. **Fix MPPI stage-0 continuity, PF lever-arm mismatch, and servo lag:**
   - Pass `previous_control` into `cost_components` so `input_difference[0]` penalizes jumps from the last applied steering command instead of evaluating `U[0] - U[0] = 0`.
   - Account for `LEVER = 0.27 m` explicitly by projecting the measured PF/CoM pose to the rear axle before propagating kinematic `dynamics` (and forward-projecting for clearance/tracking evaluation).
   - Model first-order servo dynamics (`~2.5 rad/s` rate limit / lag) in the augmented steering state `x[5]` so the tracker anticipates actuator lag instead of relying on heavy `corridor_steer_rate_weight = 10.0`.

5. **Decouple async MPC safety from `54–108 ms` MPPI staleness & auto-cap corner speeds:**
   - Replace discrete `k0 = floor(elapsed_s / DT)` shifts in `align_corridor_horizon` with continuous arc-length projection onto the latest MPPI nominal polyline and smooth interpolation of `(centers, radii, controls)` (`0.35 m` per `0.05 s` step at `7 m/s`).
   - Re-evaluate corridor `radii` at `50 Hz` on the MPC thread against the latest local occupancy grid around the projected/previous tracker iterate so `r[0]` does not go stale during high-speed wall recovery.
   - Apply the forward/backward curvature-speed cap (`a_lat <= a_lat_max`, `a_dec`) directly in `make_course` / `build_reference` so uncapped waypoint CSVs automatically decelerate for sharp corners (`§2B`).

---

## 6. Fix Evaluation Results (Isolated & Combined)

Fixes 1, 3, 4, and 5 from `§5` were implemented behind configurable options in `mppi/scripts/controller_config.py`, `mppi/scripts/mppi_node.py`, and `mppi/scripts/acados_tracker.py`, and evaluated one by one and in combination using the same scenarios from `§2–§3` (`dt_cmd = 0.013 s`, async `Planner` every 2 ticks / `54 ms`, `ideal_0ms` vs `lag180_hist180`). Fix 2 (closed-loop base policy + residual MPPI) was intentionally skipped.

### Fix 1: Speed-normalized exploration & lateral-acceleration costs

- **Implementation:** `EXPLORE_LAT_ACCEL`, `LAT_ACCEL_COST_REF_SPEED`, `LAT_ACCEL_MAX`, `LAT_ACCEL_HINGE_WEIGHT` in `mppi/scripts/mppi_node.py` (`steering_exploration_scale`, `_steering_cost_terms`, `sample_controls`, `build_mode_proposals`).
- **Direct MPPI straight corridor (`±1.4 m`, `8 s`, `Plant`):**
  - `explore_lat=2.0, lat_ref_speed=2.0, lat_hinge=5.0, lat_max=3.0`: `6.0 m/s` -> `max|y|=0.393 m` (`max|nom_y|=1.207 m`, `v_max=5.27`); `7.0 m/s` -> `max|y|=0.383 m` (`max|nom_y|=1.111 m`, `v_max=4.96`).
  - `explore_lat=2.5, lat_ref_speed=3.0, lat_hinge=2.0, lat_max=4.0`: `6.0 m/s` -> `max|y|=0.276 m` (`max|nom_y|=1.135 m`, `v_max=5.25`); `7.0 m/s` -> `max|y|=1.007 m` (`max|nom_y|=2.906 m`, `v_max=5.25`).
  - `explore_lat=2.0, lat_ref_speed=2.0, lat_hinge=0.0`: `6.0 m/s` -> `max|y|=0.820 m` (`max|nom_y|=3.102 m`, `v_max=5.79`); `7.0 m/s` -> `max|y|=0.744 m` (`max|nom_y|=3.536 m`, `v_max=7.00`).
- **Async MPC (`explore_lat=2.0, lat_ref_speed=2.0, lat_hinge=5.0, lat_max=3.0`):**
  - **Straight (`±1.4 m`, `8 s`):** `cq=0.0` completed all `5.0–7.0 m/s` in both `ideal_0ms` (`CTE=0.114 / 0.622 / 0.542 m`, `v_max=4.85 / 5.29 / 5.24`) and `lag180_hist180` (`CTE=0.484 / 0.214 / 0.268 m`, `v_max=4.73 / 4.96 / 4.30`). `cq=0.5` completed `ideal_0ms` (`CTE=1.087 / 0.525 / 1.086 m`) but rejected `lag180_hist180` at `5.94 s / 4.32 s / 6.10 s` (`r<=0`, `CTE=1.018–1.096 m`).
  - **`levineAmazing` (unbraked, `10 s`):** `cq=0.0` still rejected `3.5–7.0 m/s` (`@5.37–7.88 s`, stage-0 slew / OOB / `r<=0`); `cq=0.5` completed `3.5 m/s` (`CTE=0.512 / 0.459 m`) and `5.0 lag180` (`CTE=2.494 m`) and rejected `5.0 ideal` (`@7.51 s`) and `6.0–7.0 m/s` (`@5.29–7.45 s`, `r<=0`).
  - **Obstacle avoidance (`cq=0.0`, `box@10 m`):** `2.0 m/s` passed `4/4` (`gap=7.6–13.9 cm`), `3.5 m/s` passed `3/4` (`+0.00 ideal` rejected `@4.43 s`, `r<=0`), `5.0` & `7.0 m/s` rejected `0/8` (`@3.38–3.97 s`, stage-0 slew / OOB / `r<=0`).
- **Takeaway:** Speed-normalizing exploration fixes the `7.0 m/s` MPPI weave (`2.514 -> 0.744 m` at `7.00 m/s` without hinge), while `lat_hinge` throttles straight-line speed (`v_max ~ 4.3–5.3 m/s`) because normal steering noise triggers `|a_lat| > 3.0 m/s^2`, and narrow `(v/2)^4` steering stiffness hurts agility around `levineAmazing` corners and dead-center obstacles when Mode 1 conditioning is unfixed.

### Fix 3: Mode 1 (`cq=0.0`) conditioning, ball vs. half-space bounds, stage-0 slew slack, and fallback

- **3a — Quadratic ball OCP + `CORRIDOR_YAW_WEIGHT=1.0`, `CORRIDOR_STEER_WEIGHT=1.0` + `idxsh_0` (`STAGE0_SLEW_SLACK=(1e1, 1e3)`):**
  - **Straight (`cq=0.0`, `8 s`):** `5.0 m/s` completed both (`CTE=0.229 / 0.526 m`); `6.0 ideal` completed (`CTE=0.932 m`, `v_max=5.86`), `6.0 lag180` rejected `@7.29 s` (stage-0 slew); `7.0` rejected `@6.59 s` (stage-0 slew) / `@5.18 s` (`r<=0`).
  - **`levineAmazing` (`cq=0.0`, unbraked, `10 s`):** Zero HPIPM divergence or slew rejections across all speeds: `3.5` completed (`0.152 / 0.162 m`), `5.0` `@6.48 s` (`r<=0`) / completed (`0.344 m`), `6.0` completed both (`0.351 / 0.324 m`, `v_max=5.87 / 5.99`), `7.0` `@6.16 s` (`r<=0`) / completed (`0.356 m`, `v_max=7.00`).
  - **Obstacle avoidance (`cq=0.0`, `box@10 m`):** **15/16 passed** (`2.0`: `8.7–26.4 cm`; `3.5`: `7.4–31.7 cm`; `5.0 +0.25`: `17.2–28.8 cm`; `5.0 +0.00 ideal`: `7.2 cm`; `7.0` `4/4`: `16.5–23.0 cm`). Only `5.0 +0.00 lag180` rejected (`@3.78 s` stage-0 slew; with shifted-plan fallback it continued to `@3.94 s` before `r<=0`).
- **3b — Cross-track-only lateral cost OCP (`CORRIDOR_LATERAL_Q=0.5`, `yaw=1.0`, `steer=1.0`, `idxsh_0`):**
  - **Straight (`cq=0.0`):** `5.0` completed (`0.212 / 0.742 m`), `6.0 ideal` completed (`1.051 m`), `6.0 lag180` (`@6.91 s`) and `7.0` (`@5.97 / @3.83 s`) rejected on stage-0 slew — slightly higher CTE than 3a.
- **3c — Linearized lateral half-space bounds (`n_k^T (p_k - c_k) in [-r_k, r_k]`, `yaw=1.0`, `steer=1.0`, `idxsh_0`):**
  - **Straight (`cq=0.0`):** `5.0` (`0.163 / 0.636 m`), `6.0` (`0.954 / 1.125 m`), and `7.0 ideal` (`1.134 m`) completed; `7.0 lag180` rejected `@4.81 s` (`r<=0`).
  - **`levineAmazing` (`cq=0.0`):** `3.5–6.0` completed (`CTE=0.152–0.409 m`) and `7.0 lag180` completed (`0.452 m`); `7.0 ideal` rejected `@7.29 s` (stage-0 slew).
  - **Obstacle avoidance (`cq=0.0`):** **Regressed (`9/16` passed):** `3.5 +0.00` (both) and `5.0` (`ideal`) rejected `@4.05–4.43 s` (`r<=0`), and `7.0 +0.00 lag180` **collided** (`gap = -9.4 cm`) because half-space bounds lack longitudinal ball containment around the obstacle.
- **Takeaway:** Fix 3a (`yaw=1.0, steer=1.0` + `idxsh_0` on quadratic balls) eliminates Mode 1 HPIPM divergence and achieves `15/16` avoidance without sacrificing longitudinal obstacle containment.

### Fix 4: Stage-0 `previous_control`, `LEVER = 0.27 m` rear-axle projection, and servo lag (`2.5 rad/s`)

- **4ab (`previous_control` + `POSE_FORWARD_OFFSET=0.27 m`):**
  - **Direct MPPI straight (`8 s`):** `6.0 m/s` -> `max|y|=1.322 m` (`max|nom_y|=2.776 m`, `v_max=5.69`); `7.0 m/s` -> `max|y|=1.115 m` (`max|nom_y|=5.840 m`, `v_max=6.90`, halving `7.0 m/s` excursion from `2.514 m`).
- **4abc (`+ servo_rate=2.5 rad/s` in `AcadosTracker` `x[6]` + `corridor_steer_rate_weight=1.0`):**
  - **Straight (`8 s`):** `cq=0.0` completed `5.0` (`0.210 / 0.310 m`) and rejected `6.0–7.0` (`@3.67–5.94 s`, stage-0 slew / OOB without Fix 3); `cq=0.5` completed `5.0` (`0.512 / 0.847 m`), `6.0` (`1.160 / 1.102 m`), and `7.0 lag180` (`1.133 m`, `v_max=7.00`), rejecting `7.0 ideal` `@5.99 s` (`r<=0`).
  - **`levineAmazing` (`cq=0.5`, unbraked, `10 s`):** `3.5–6.0 m/s` completed both arms (`CTE=0.414–0.645 m`); `7.0 m/s` rejected `@7.51 / @7.34 s` (`r<=0`).
  - **Obstacle avoidance (`cq=0.0`):** `7/16` passed (`2.0` `4/4`, `3.5` `3/4`, `5.0–7.0` `0/8` due to unconditioned Mode 1 stage-0 slew / `status 4`).
- **Takeaway:** Modeling the `0.27 m` lever arm cuts `7.0 m/s` MPPI excursion in half (`1.115 m`) and improves `cq=0.5` `6.0–7.0 m/s` tracking; however, putting `use_lever` and `2.5 rad/s` servo lag inside the RTI OCP with lowered `steer_rate_weight=1.0` can provoke aggressive stage-0 command steps (`> pi * DT`) and `ACADOS_MINSTEP` (`status 4`) when paired with `idxsh_0`.

### Fix 5: Continuous arc-length alignment, 50 Hz radii re-evaluation, and curvature speed cap

- **Implementation:** `align_corridor_horizon(..., continuous=True, grid_snapshot=...)`, `reevaluate_corridor_radii`, and `cap_course_speeds(..., lat_accel_max=2.5)`.
- **Straight (`8 s`):** `cq=0.0` completed `5.0` (`0.090 / 0.283 m`) and rejected `6.0–7.0` (`@3.56–4.16 s`, stage-0 slew / OOB); `cq=0.5` halved `5.0` CTE (`0.271 / 0.612 m`) and completed `6.0 ideal` (`0.878 m`), rejecting `6.0 lag180` (`@6.88 s`) and `7.0` (`@5.64 / @4.72 s`, `r<=0`).
- **`levineAmazing` (`10 s`, `course_lat_max=2.5`):** `cq=0.0` still failed most `ideal` cases (`r<=0` without Fix 3); `cq=0.5` completed **8/8** (`3.5`: `0.152 / 0.184 m`, `5.0`: `0.214 / 0.240 m`, `6.0`: `0.312 / 0.220 m`, `7.0`: `0.188 / 0.197 m`, halving `7.0 m/s` CTE vs `§2B`).
- **Obstacle avoidance (`cq=0.0`):** `6/16` passed (`2.0` `4/4`, `3.5 +0.25 ideal`, `5.0 +0.25 ideal`). At `3.5–5.0 m/s` with `lag180`, re-anchoring `centers[0]` onto `predicted` (`0.18 s` ahead of `pose` near the box before steering acted) falsely triggered `r[0] <= 0` (`gap = 53–73 cm`).

### Combined Stack (`1 + 3a + 4a + 5`)

- **Configuration tested:** `solver_fix3a` (quadratic balls, `idxsh_0` `(1e1, 1e3)`), `explore_lat=3.0`, `lat_ref_speed=3.0`, `corridor_yaw=1.0`, `corridor_steer=1.0`, `previous_control`, `continuous_align`, `course_lat_max=2.5`, and shifted-plan fallback (`steer_rate_weight=10.0`, no `use_lever`/`servo_rate` in the OCP).
- **Obstacle avoidance (`cq=0.0`, without `reeval_radii`):** **16/16 passed** (`2.0`: `8.2–26.4 cm`; `3.5`: `1.5–23.8 cm` with `fb=2` on `+0.00`; `5.0`: `0.8–17.4 cm`; `7.0`: `7.4–32.6 cm` with `fb=4–5` on `+0.25`), vs. `10/16` baseline.
- **`levineAmazing` (with `reeval_radii`):** **16/16 completed** — `cq=0.0` `8/8` (`0` fallbacks, `CTE=0.152–0.302 m`, `hdg <= 23.0°`, `v_max=6.18` at `7.0 m/s`) and `cq=0.5` `8/8` (`fb=1` at `6.0 m/s`, `CTE=0.152–0.404 m`, `hdg <= 22.8°`).
- **Straight (`±1.4 m`, with `reeval_radii`):** `5.0` & `6.0 m/s` completed **8/8** (`cq=0.0`: `0.094 / 0.501` and `0.665 / 1.020 m`; `cq=0.5`: `0.183 / 0.530` and `0.760 / 0.903 m`); `7.0 m/s` still rejected at `@4.48–5.43 s` under `explore_lat=3.0, lat_ref_speed=3.0` (whereas `explore_lat=2.0, lat_ref_speed=2.0` stabilized `7.0 m/s` straight MPPI at `0.744 m`).
- **Note on combined `use_lever + servo_rate`:** Combining `use_lever=True` + `servo_rate=2.5` + `idxsh_0` in the OCP caused `ACADOS_MINSTEP` (`status 4`) and stage-0 slew rejections (`u[1]` banging past `pi * DT`) at `6–7 m/s` straight and `3.5–5.0 m/s` avoidance.
