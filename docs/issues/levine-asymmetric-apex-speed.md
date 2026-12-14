# Levine: asymmetric MPPI speed cost at the long-straight left

User report: late turn-in and outer-wall contact in the same corner; the 2 m/s run without steering delay compensation hit as well. Requested a trial replacing symmetric speed tracking with a position-dependent overspeed cost.

## Inputs and observations

- `../run-logs/20261208_170035_async_mpc_bench_v4p5/bag/bag_0.mcap`: clean pass around 75.7 s; wall approach around 111.8–112.3 s. Apex station approximately 31 m.
- `../run-logs/20261208_155049_async_mpc_bench/bag/bag_0.mcap` and `../run-logs/20261208_155604_async_mpc_bench_sd_0p15/bag/bag_0.mcap`: both track about 2.0 m/s at the apex. The run with delay compensation reaches +0.30 rad steering about 0.5 m earlier. This comparison motivates a separate steering investigation, not a speed-cost fix.
- The fast wall approach includes a brief zero `/teleop` override after the joystick disconnects, then autonomy resumes after the mux timeout. The new cost does not change that behavior.
- Trajectory, heading and measured speed overview: [recorded corner plot](../../../run-logs/async_mpc_corner_diagnostic.png).

## Experiment: open-loop replay on identical observed poses and scans

Enable `asymmetric_speed_cost` only in the experimental arm. Keep the existing cap/acceleration shaping, geometry reference, weights and sampler. Replace the speed tracking residual with `max(0, v_pred - v_cap(s_pred))`, where each rollout point projects onto a fixed-size local approximation of the course. The MPC tracker and command publishing are unchanged.

From `../run-logs`, using the workspace Python:

```bash
../../venv/bin/python ../mppi-lab-mira-rebase/tools/replay_corner_speed_cost.py \
  20261208_170035_async_mpc_bench_v4p5 \
  --window 73.3 75.9 --window 109.5 111.85 \
  --plot async_mpc_asymmetric_speed_replay.png
```

| Replay window | Symmetric median predicted apex speed | Asymmetric median predicted apex speed | Median CPU dispatch, symmetric → asymmetric |
| --- | ---: | ---: | ---: |
| Clean pass | 2.06 m/s (7 plans) | 1.75 m/s (7 plans) | 48.0 → 110.0 ms |
| Wall approach | 1.88 m/s (8 plans) | 1.70 m/s (8 plans) | 49.6 → 100.2 ms |

Apex summary uses plans made 1–4 m before apex that reach it within the horizon. [Replay plot](../../../run-logs/async_mpc_asymmetric_speed_replay.png) also shows earlier negative first-step acceleration in both windows. Late in the wall approach, both versions still predict above 2 m/s. These are predictions on fixed recorded inputs, not a prediction of crash avoidance: replay starts from a fresh planner/grid each window, samples inputs at 10 Hz, and does not reproduce actuation delay compensation, tracker, mux, or vehicle response. CPU times exclude initial compilation and are not Jetson timings. Straight-line cruising and closed-loop corner behavior remain unverified.

Leave the option off by default. Profile the lookup on target hardware and run a closed-loop test before enabling it on the car.

## Experiment: strong lateral-acceleration hinge

User requested weight `1000` to test whether a high hinge penalty can substitute for the spatial overspeed cost. Same windows, inputs, and seed as above. Both arms use the original symmetric speed tracking, with spatial lookup off. Only the hinge weight changes (`0` vs `1000`); the hinge threshold is `2.2 m/s²` in both arms. As before, this is open-loop planner replay, not tracker or vehicle simulation.

```bash
../../venv/bin/python ../mppi-lab-mira-rebase/tools/replay_corner_speed_cost.py \
  20261208_170035_async_mpc_bench_v4p5 \
  --window 73.3 75.9 --window 109.5 111.85 \
  --lat-accel-weight 1000 --lat-accel-limit 2.2 \
  --plot async_mpc_lat_accel_hinge_replay.png
```

| Window | Hinge weight | Predicted apex speed, median | Apex heading error, signed median | Apex lateral error, signed median | Median/max peak \|a_lat\| | Plans above 2.2 m/s² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean pass | 0 | 2.06 m/s | +5.7° | +0.00 m | 5.61/8.02 m/s² | 22/27 |
| Clean pass | 1000 | 0.78 m/s | −18.4° | −0.38 m | 2.19/3.18 m/s² | 13/27 |
| Wall approach | 0 | 1.88 m/s | +3.9° | −0.06 m | 3.77/8.43 m/s² | 22/24 |
| Wall approach | 1000 | 0.65 m/s | −31.4° | −0.63 m | 1.58/7.29 m/s² | 4/24 |

Apex metrics are from approach plans starting 1–4 m before the apex and reaching it in the horizon. Reach counts were 7/7 → 6/7 and 8/8 → 7/8. Other metrics cover all replay ticks. Negative heading is short of the turn, negative lateral error is toward the outside. Median warm CPU dispatch was 37.1 → 43.9 ms and 36.0 → 40.5 ms. [Replay plot](../../../run-logs/async_mpc_lat_accel_hinge_replay.png).

Weight 1000 reduced modeled lateral acceleration and caused stronger braking, but the forecasts turned later and ran wider. It did not enforce the threshold: cost-to-go is normalized across samples, the returned nominal uses weighted controls, and there is no hard lateral-acceleration feasibility check in this kinematic path. Do not enable this weight on the car based on these results.
