# Levine: can the existing bags identify a steering gain polynomial?

User asked whether the existing data could support a polynomial yaw-rate residual in place of the speed-dependent effective-wheelbase formula. No runtime controller changes.

## Inputs and method

Use all four `../run-logs/*async_mpc_bench*/bag/bag_0.mcap` bags. Align gyro yaw rate (`/sensors/imu/raw`, VESC degrees/s, bias estimated while stopped) and wheel speed (`/odom`) with held `/ackermann_cmd` steering, using only commands matched to `/drive`. The bags lack wheel angle, so this estimates command-to-yaw response, not specifically tire understeer. Use a nominal 120 ms delay and repeat at 100 and 150 ms. Restrict the main fit to relatively settled windows: speed ≥1.5 m/s, absolute steer ≥0.07 rad, limited steering/speed variation over approximately 0.2 s, and observed |v × yaw rate| ≤3.5 m/s². Resample at 50 Hz; adjacent points are not independent.

Fit yaw rate directly with soft-L1 loss: `(v/0.33) * (b + tan(steer) * g(v))`. Compare constant, linear, and quadratic `g(v)` in `v−2 m/s`. Use entire bags as leave-one-run-out folds instead of randomly separating correlated time points. From `../run-logs`:

```bash
../../venv/bin/python ../mppi-lab-mira-rebase/tools/fit_steering_effectiveness.py \
  *async*/bag/bag_0.mcap --plot async_mpc_steering_gain_fit.png
```

## Results

1,323 main-fit samples. 1,268 are below 2.2 m/s; only 55 are at or above that speed, with 52 from `v4p5`. All 19 above 3.4 m/s are right-steering. The unstabilized high-speed samples do not fix the directional imbalance. [Fit plot](../../../run-logs/async_mpc_steering_gain_fit.png).

Yaw-rate RMSE (rad/s), nominal 120 ms alignment:

| Model | Pooled | Held-out `v4p5` (all eligible) | Held-out `v4p5` ≥2.2 m/s (52 points) |
| --- | ---: | ---: | ---: |
| Constant gain | 0.167 | 0.287 | 0.467 |
| Linear gain | 0.139 | 0.220 | 0.364 |
| Quadratic gain | 0.131 | 0.157 | 0.203 |

Fixed geometric bicycle (`L=0.33`, unit gain) and fixed `simple-mppi` understeer (`K=0.012`) pooled RMSE: 0.357 and 0.189 rad/s respectively; these fixed models do not get learned trim. Quadratic is `g(v) ≈ 0.799 − 0.485(v−2) + 0.174(v−2)²`. It turns upward near 3.4 m/s; linear extrapolation instead drives gain toward zero near 4.6 m/s. Neither shape has convincing coverage there. The polynomial ordering on held-out `v4p5` survives the delay sweep, but delay selection still changes errors and neither model separates servo motion from tires. A fit is possible for offline replay; deployment/online adaptation needs varied, repeated moderate turns in both directions across the intended speed range, independent wheel angle if available, and held-out validation.
