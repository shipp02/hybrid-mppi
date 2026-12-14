# Speed limits of the corridor controller in f1tenth_gym

## User report

Take inspiration from `../mppi-sv/tools/svmpc_gym_sim.py`, run the current controller faster until it crashes, and find the limitations. Suspected: understeer at higher speeds. Follow-up: a short ladder pushing speed, not a full grid.

## Setup

`tools/gym_speed_sweep.py`: the sim's MPPI corridor planner and acados tracker, with f1tenth_gym's single-track model as the plant and 0.15 s steering delay. A rejected solve stops the car until the next accepted one. Config `car_config_kinematic_async_mpc.yaml` (now `car_config.yaml`, same values), route `levine_real_smooth.csv`, map `levineAmazing`. Seed 0 only; 45 s per run. No rosbags.

Changes to the config: top speed and `course_lat_accel_max` set per level; `steering_curvature_gain` 1.0 to match the gym car; `max_lat_accel` raised where a level needs it (cap / `grip_margin`, 0.85), so above a 3.4 cap the planner also assumes more grip than the config's 4.0.

Gym tires are linear and never saturate, so stock gym understeers very little. "Grip 4/6" runs also limit steering to what a tire with that lateral acceleration (m/s²) could turn. These limits are assumptions, not measurements of the car.

```sh
# environment as in ../kinematic-closed-loop.md#reproduction
python tools/gym_speed_sweep.py --solver "$solver" --grips gym --output "$out"          # after; also --grips 6, 4
python tools/gym_speed_sweep.py --solver "$solver" --grips gym --command-dt 0.013 --output "$out"  # before the fix
python tools/plot_speed_limits.py <trace>.npz ... --output docs/issues/speed-limits/<name>.png
```

## Finding 1: braking is weaker than planned

With node timing, every run from 6 m/s (cap 4.0) upward failed at the first corner, on stock gym too.

| Top speed : cap | Stock gym | Grip 6 | Grip 4 |
|---|---|---|---|
| 4 : 1.6 | survived | survived | survived |
| 5 : 3.0 | survived | survived | survived |
| 6 : 4.0 | stuck | stuck | crash |
| 7 : 5.0 | stuck | stuck | stuck |
| 8 : 6.5 | stuck | stuck | crash |

![First corner](speed-limits/first-corner.png)

The route needed about 2.7 m/s² of braking; the speed setpoint fell at 1.4 m/s². The car arrived about 1.5 m/s too fast, steering flipped between its limits and solves were rejected.

**Cause.** `mppi_node.py` integrates acceleration into the setpoint over `dt_cmd`, measured from the end of the previous solve to the start of the next. That is the control period minus the solve time, not the period. The sim copies this as 13 ms of a 27 ms period, so it applies 48 % of the planned acceleration and braking.

**Test**, changing only that interval to 27 ms:

| Top speed : cap | Stock gym | Grip 4 |
|---|---|---|
| 6 : 4.0 | survived | survived |
| 7 : 5.0 | survived | crash |
| 8 : 6.5 | survived | crash |

![Braking before and after](speed-limits/braking-fix.png)

The real car's solve time, and so its braking fraction before the fix, was not measured.

**Fixed:** `dt_cmd` now runs from one solve start to the next (regression check in `test_corridor.py`). Both sims use the full period. After the fix: full test suite 139 passed, 2 skipped; gym 6 : 4.0 and 8 : 6.5 survive with default timing; the corridor sim at 4 m/s completes 6/6 with peak cross-track 0.19–0.30 m. Not yet run on the car. To reproduce the "node timing" table, pass `--command-dt 0.013`.

## Finding 2: limits with full braking

| Plant | Survived | Crashed |
|---|---|---|
| Stock gym | 8 : 6.5 (peak 7.8 m/s, 6.1 m/s² lateral) | 9 : 8, 10 : 10, 12 : 12 |
| Grip 4 | 8 : 3.0, 8 : 3.5, 8 : 4.0 | 7 : 5.0, 8 : 6.5 |

![Runs at the limit](speed-limits/limits.png)

- With a grip limit, top speed was not the problem: 8 m/s survived while the corner cap stayed at or below the grip limit. Caps above it crashed. In those runs the planner also assumed more grip than the plant had, so route speed and planner grip were not tested separately.
- The two crashes inspected (stock 9 : 8, grip-4 7 : 5) ran wide leaving a corner while accelerating, with the tracker easing the steering as cross-track grew. No solve rejection preceded the stock crash. Why the tracker eases off has not been investigated.

## Limits

One seed, one route, assumed grip limits, no real tire saturation model, perfect localization, ideal gym speed servo with up to 9.5 m/s² braking.

## Follow-up: model the car's understeer

User report: "Can the speed-limits.md testing be modified to better model understeer? We ran into some issues on the car where either it was turning too late or the turn was wider than the model planned it to be."

### Steering response fitted to the car

Inputs: `bag/bag_0.mcap` of the 8 runs in `../run-logs` dated 20261208 and 20261210 that have commands, wheel speed and gyro. Left out: `20261210_214235_run` (unfinalized MCAP) and `mppi_levine_benchmark_run` (no gyro). Model, in `tools/yaw_response.py`: dead time, then a first-order lag, then `r = v·g·tan(δ+b) / (0.33 + K·v²)`, clipped to `|v·r| ≤ a_max`. From `../run-logs`:

```bash
../../venv/bin/python ../mppi-lab-mira-rebase/tools/fit_yaw_response.py $(ls */bag/bag_0.mcap | grep -v 214235) \
  --cross-validate --output ../mppi-lab-mira-rebase/docs/issues/speed-limits/yaw_response.json \
  --plot ../mppi-lab-mira-rebase/docs/issues/speed-limits/yaw-response.png
```

| | Controller model | Fitted to the car | Stock gym |
|---|---|---|---|
| Dead time + lag [s] | 0.15 + 0 | 0.07 + 0.07 | 0.15 + tire lag |
| Low-speed gain `g` | 1.092 | 1.19 | 1.0 |
| Understeer `K` | 0.012 | 0.028 | 0.0028 |
| Lateral limit [m/s²] | 4.0 | 3.1 | none |
| Yaw-rate RMSE, all scored samples [rad/s] | 0.187 | 0.076 | not evaluated |

Leave-one-run-out held-out RMSE is 0.058–0.093 rad/s (controller model 0.113–0.231). Across folds: dead time 0.07 s, lag 0.069–0.071 s, `K` 0.024–0.032, limit 3.08–3.17.

![Fitted response](speed-limits/yaw-response.png)

At equal wheel command the car turns more than the controller assumes below about 1.5 m/s and less above it. The response also takes longer to finish than the controller's pure 0.15 s delay: 63 % at 0.14 s, 95 % at 0.28 s.

Caveats: no wheel angle, so servo and tires are not separated. The 3.1 m/s² limit is the weakest number: without it the RMSE is 0.089, the data rarely exceed 3.5 m/s², and at 2 m/s the measured yaw rate slightly exceeds the clipped value. Speed is wheel speed, so wheel slip would distort `K` and the limit. Collisions were not cut out of the data.

### Plant

`gym_speed_sweep.py --response` keeps the gym's position integration, walls and speed servo, but sets the yaw rate from the fitted response with zero sideslip. The controller keeps its car settings (0.15 s delay, gain 1.092, `K` 0.012). `tools/test_yaw_response.py` checks that the fit recovers a known response and that the gym car reaches the fitted yaw rate.

### Experiment: fitted car at a 3.6 m/s² corner cap

User request: "We know stock gym works. Run the fitted car version which is most likely to fail." Top speed 4 m/s, corner cap 3.6 m/s², all fitted terms including the 3.1 m/s² limit, seeds 0–2.

```sh
python tools/gym_speed_sweep.py --solver "$solver" --levels 4:3.6 --seeds 0 1 2 \
  --response docs/issues/speed-limits/yaw_response.json --output "$out"
python tools/plot_speed_limits.py "$out"/plant-gym_*corner-3.6*seed-0.npz "$out"/plant-fitted_*.npz \
  --output docs/issues/speed-limits/fitted-car.png
python tools/plot_speed_limits.py "$out"/plant-fitted_*.npz --endings \
  --output docs/issues/speed-limits/fitted-car-endings.png
```

| Seed | Outcome | Time [s] | Peak cross-track [m] | Rejected ticks |
|---|---|---|---|---|
| 0 | stuck | 23.0 | 0.49 | 112 |
| 1 | stuck | 20.3 | 0.58 | 8 |
| 2 | crash | 19.7 | 0.49 | 6 |

Stock gym at the same setting survived 45 s on seeds 0–2, as did caps 1.6, 2.2 and 2.8. The only other fitted run finished before the sweep was stopped on request, cap 1.6 seed 0, survived 45 s. These runs let the planner assume 4.24 m/s² of grip (cap / `grip_margin`); the Dec 10 car had `max_lat_accel: 4.0`, which limits the cap to 3.4. The exact car setting is run below.

![First corner, stock against fitted](speed-limits/fitted-car.png)

![How the fitted runs ended](speed-limits/fitted-car-endings.png)

All three fitted runs ran wide leaving a corner while accelerating, toward the outside wall, and solves were rejected there. Seeds 0 and 2 failed at the same corner, seed 1 at another. The first corner is already wider than with stock gym. Not established: which fitted term (lag, understeer or limit) causes the failure, the highest cap the fitted car survives, or whether these are the corners where the real car crashed.

### Experiment: controller set to the fitted values

User request: rerun the failing case with the controller using the fitted values. Added `--controller NAME=VALUE`. Fitted plant, 4 m/s, seeds 0–2, 45 s:

```sh
base="--solver $solver --seeds 0 1 2 --response docs/issues/speed-limits/yaw_response.json --output $out"
python tools/gym_speed_sweep.py $base --levels 4:3.6 --controller understeer=0.028 max_lat_accel=3.1 steering_curvature_gain=1.19
python tools/gym_speed_sweep.py $base --levels 4:3.6 --controller max_lat_accel=4.0   # Dec 10 car setting
python tools/gym_speed_sweep.py $base --levels 4:2.6                                  # old model, slower corners
# figure: plot_speed_limits.py <seed-0 trace of each> --endings --output docs/issues/speed-limits/fitted-controller-endings.png
```

| Controller | Survived | Time to failure [s] | Peak cross-track [m] |
|---|---|---|---|
| Dec 10 car setting (cap 3.4) | 0/3 | 13.6–21.3 | 0.46–0.54 |
| Fitted `K`, gain and grip (cap 2.6) | 0/3 | 15.3–22.1 | 0.56–0.58 |
| Old model, corner cap 2.6 | 0/3 | 18.0–21.1 | 0.48–0.50 |

![Seed 0 of each](speed-limits/fitted-controller-endings.png)

Using the fitted values did not help, and neither did slower corners alone. All nine runs again ran wide leaving a corner while accelerating.

**Not a full test of the fitted model.** Only the MPPI planner has an understeer term and grip limit. The acados tracker, which sends the steering, models `v·gain·tan(δ)/0.33` with neither (`acados_tracker.py::_bicycle_step`). Raising the gain to 1.19 therefore makes it expect more turning: at 3 m/s it expects 1.76 times the fitted car's yaw rate, against 1.62 with the old gain. Hypothesis, not tested: this tracker mismatch is why the planner change does not help. The controller also has no lag term.

### Experiment: understeer and a grip constraint in the acados tracker

Proposed and approved by the user before implementation ("Can't the limit be a constraint?"). `acados_tracker.py` now divides yaw rate by `WB + understeer·v²`, and bounds `|v·r| ≤ max_lat_accel` as a soft constraint from stage 0 on, with the corridor's penalty weights. The shipped solver is regenerated (`python tools/generate_acados_tracker.py --max-speed 6`); the car needs a `colcon` rebuild. Config values are unchanged.

Same sweep as above (4 m/s, corner cap 3.6, seeds 0–2, 45 s), with a freshly generated solver:

```sh
python tools/gym_speed_sweep.py $base --levels 4:3.6 --controller max_lat_accel=4.0      # current config
python tools/gym_speed_sweep.py $base --levels 4:3.6 --controller understeer=0.028 max_lat_accel=3.1 steering_curvature_gain=1.19
python tools/gym_speed_sweep.py --solver "$solver" --seeds 0 1 2 --output "$out" --levels 4:3.6 --controller max_lat_accel=4.0   # stock gym
python tools/plot_speed_limits.py <old and new seed-0 traces> --paths --output docs/issues/speed-limits/tracker-paths.png
```

| Car model | Controller values | Old tracker | New tracker | New: peak cross-track [m] | New: rejected ticks |
|---|---|---|---|---|---|
| Fitted | current config (`K` 0.012, grip 4.0) | 0/3, 13.6–21.3 s | 0/3, 20.5–38.5 s | 0.50–0.58 | 4–8 |
| Fitted | fitted (`K` 0.028, grip 3.1, gain 1.19) | 0/3, 15.3–22.1 s | 3/3 | 0.34–0.40 | 0 |
| Stock gym | current config | not run at grip 4.0 | 3/3 | 0.20–0.30 | 0 |

![Seed 0 paths, old and new tracker](speed-limits/tracker-paths.png)

Planned lateral acceleration stayed at or below the limit in the 99th percentile of every run; one run reached 4.72 against 4.0. In a unit scenario where the corridor cannot be held within the grip limit, the solver splits the violation between the two (2.28 against 2.0).

Limits: the "fitted values" row gives the controller the plant's own model apart from the lag, so it shows the failures came from the model mismatch in this sim, not that the car will now corner cleanly. Cross-track is still above stock gym's. Solve time with the extra constraint was not measured, in particular not on the Jetson.

Tests: with `TRACKER_NATIVE_DIR` set, `test_corridor_objective_is_invariant_to_mppi_control_references` fails both before and after this change (it is skipped by default). `tools/acados_tracking_demo.py` calls `solve` without its required `reference`, also from before.

### Config update

User request: "Update the car config values". `config/car_config.yaml` now has `understeer: 0.028`, `max_lat_accel: 3.1`, `steering_curvature_gain: 1.19`. Its `course_lat_accel_max` stays 1.6, below the grip limit, so planned route speeds do not change. Fitted plant with the config as written (`--levels 4:1.6 --seeds 0 1 2`): 3/3 survived 45 s, peak cross-track 0.21–0.23 m, no rejected ticks. Not run on the car.
