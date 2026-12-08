# Levine async kinematic MPC: steering overshoot on Dec 3 runs

**Working diagnosis:** the instantaneous kinematic steering model turns sooner than the car's PF-observed heading. Corrections reverse while the car is still rotating the old way. In the clearest excursion this precedes corridor rejection and an automatic stop. The bags do not establish a 3.5 m/s instability threshold, an oscillation frequency, or a servo-only delay.

## Reproduce from repository root

```sh
out=../reports/kinematic-bag-analysis
../../venv/bin/python tools/diagnose_kinematic_runs.py --output "$out"
../../venv/bin/python tools/diagnose_kinematic_runs.py --pattern '*182957*' \
  --window 47 51 --output "$out/event"
../../venv/bin/python tools/plot_kinematic_yaw_response.py ../run-logs/*182957* \
  --window 48 50.18 --output "$out/yaw-182957.png"
```

First command writes one PNG per matching run and `summary.csv`, including empty/stationary runs. Plots use `levineAmazing.yaml`/PGM in map coordinates, `levine_real_smooth.csv` for local tangent and signed route error, PF pose, wheel speed, pre/post-mux commands, and throttled tracker-rejection logs. Time is MCAP receipt time relative to first analysis sample. `/ackermann_cmd` is a requested command, not measured road-wheel angle. Inspect its agreement with `/drive` before attributing motion to MPC. Use logged route-speed metric rather than assuming checkout CSV speed was deployed: run `version.txt` lists modified waypoints.

## Evidence

| Run (HHMMSS) | Launch cap | Peak route request | Peak wheel speed (m/s) | Invalid-radius log messages |
|---|---:|---:|---:|---:|
| 182752 | 3.5 | 2.0 | 1.73 | 0 |
| 182957 | 3.5 | 3.0 | 2.34 | 7 |
| 183313 | 3.5 | 3.5 | 2.45 | 35 |

`183313` also had a status-4 acados rejection. The two moving 2.5-cap runs reached 2.51 m/s and logged invalid radii too. Only `175500` in the 1.5-cap group had nonzero `/drive`; its corridor_q was 0 rather than 0.5. Do not pool whole bags as uniform autonomous laps. In `183313`, for example, PF heading is nearly opposite the CSV tangent during part of the 68–70 s bout.

**Event order matters.** In `182957` at about 48.3–50.2 s, `/drive` and `/ackermann_cmd` both swing from negative steer to positive then back below zero. Wheel speed reaches ~2.3 m/s. PF heading error goes from about −12° at 49.0 s to +38° at 50.0 s. The first “Invalid corridor: non-positive radius at horizon start” comes at ~50.2 s, after overshoot. Rejected solves publish stops (`_async_mpc_tick`, recorded commit `5cc0258`); later stop/start behavior is not evidence of free-running sinusoidal steering instability.

During the two one-second async timing summaries ending near 48.9 and 49.9 s, mean successful MPC periods were **26.94 and 27.15 ms** (~37 Hz, not 50 Hz), with p95 periods 34.88 and 40.99 ms. Mean plan ages were 65.30 and 69.47 ms. All 38 and 37 successful solves respectively reported a clamped corridor tail, but neither interval reported fallbacks. Limited valid horizon and irregular timing are plausible contributors. Plan age is partly handled by horizon alignment; do not add it directly to measured steering lag.

**Response check.** Compare yaw rate from a centered 100 ms PF heading difference to `v_wheel(t) * gain * tan(delta_ack(t - lag) + offset) / wb`. Use recorded model calibration, same samples for every lag, wheel speed >1 m/s, no fit of amplitude. Minimize yaw-rate RMSE over 0–400 ms in 10 ms steps. Illustrative contiguous moving windows (not independent trials or confidence intervals):

| Run | Window (s) | Best shift (ms) | RMSE instantaneous → shifted (rad/s) |
|---|---|---:|---:|
| 175500 | 119–136 | 220 | 0.213 → 0.145 |
| 182752 | 40–49 | 200 | 0.183 → 0.113 |
| 182957 | 48–50.18 | 180 | 0.793 → 0.410 |
| 183313 | 118.7–120.5 | 200 | 0.762 → 0.335 |
| 183547 | 95.5–101.5 | 220 | 0.762 → 0.406 |

This is **effective command-to-localized-heading lag** under feedback. It includes steering dynamics, tires, localization/filter and recording timing. It is present even on slower, better-tracked sections. A similar delay costs more distance at speed (0.18 s at 2.3 m/s ≈ 0.41 m); imperfect alignment with the route can amplify transients. The configured 30 ms state prediction is not a measured actuator model. Do not set it to 180 ms based on this fit.

## How to discriminate causes

1. Log hardware-timestamped gyro yaw rate, actual steering position if available, pre/post-smoother servo setpoints, PF acquisition and publication timestamps, mux source, shifted first-invalid stage and corridor radii. Compare command→servo, servo→gyro and gyro→PF separately. Wheel odometry yaw is not independent evidence if computed from servo command.
2. Reproduce the aligned `182957` start in closed loop, with recorded route speed (3.0), pose, async update periods and corridor planner. Compare ideal plant vs. delayed steering vs. delayed PF, separately; keep initial conditions and planner seed fixed. Compare heading overshoot, cross-track error and time to first invalid corridor, not just appearance. No closed-loop reproduction claimed here; the yaw comparison is an offline response check.
3. Test conservative steering slew/steer-rate cost changes one at a time in sim first. If invalid radii precede excursions in another bout, investigate map/scan registration and corridor construction separately. Keep stop-on-invalid intact. No car tuning changed by this analysis.
