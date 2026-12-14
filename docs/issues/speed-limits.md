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
