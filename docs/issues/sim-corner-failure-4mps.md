# Sim fails at the first corner at 4 m/s

## User report

After the alignment change the sim was rerun with the car at 4 m/s; all runs failed at the first corner. "Can you make the sim use the make_course functions. I think they will cap the speed through cornering."

## Data

No rosbags. `config/car_config_kinematic_async_mpc.yaml`, `mppi/waypoints/levine_real_smooth.csv`, `../mppi-lab/levineAmazing.yaml`; poses and scans come from the simulated plant.

## Analysis

```sh
../../venv/bin/python tools/diagnose_corner_failure.py --solver "$solver" \
  --output docs/issues/corner-4mps/raw-route
```

(seed 0, 0.15 s delay, 4 m/s; recorded before the fix, environment as in [kinematic-closed-loop.md](../kinematic-closed-loop.md#reproduction)).

Output: `first rejection at 7.02s: acados solve failed: status 4; peak speed 4.00 m/s, peak |CTE| 0.231 m`.

![Plans at the corner](corner-4mps/raw-route/corner.png)

![Per-plan series](corner-4mps/raw-route/series.png)

- The route asked for 4 m/s everywhere, including the corner.
- From about 5.1 s the MPPI plan sat at its 4 m/s² lateral limit and swung wider than the route.
- Planned speed dropped only from about 6 s, and the last plans ran into the far wall (blocked corridor circles).

## Root cause

The sim called `make_course(route)` without a config, which skips `feasible_speeds`. The node passes its config, which caps corner speeds (`course_lat_accel_max: 1.6`) and allows for steering delay. The sim was asking for a corner speed the car is never asked for.

## Fix

`sim_kinematic_corridor.Planner` now builds its course with the config and the assumed steering delay. For a 4 m/s request the capped route speed is 1.41 m/s at its lowest, 4.0 m/s median.

## Verification

```sh
../../venv/bin/python tools/sim_corridor_suite.py --solver "$solver" \
  --speed 4 --seconds 30 --output docs/issues/corner-4mps/capped-4mps   # and --speed 3
```

| Request | Completed | Mean speed (m/s) | Peak speed | Peak cross-track (m) |
|---|---:|---:|---:|---:|
| 4 m/s | 6/6 | 2.86–3.01 | 4.0 | 0.186–0.247 |
| 3 m/s | 6/6 | 2.33–2.41 | 2.85–2.93 | 0.177–0.225 |

![4 m/s, capped, 0.15 s delay](corner-4mps/capped-4mps/delay_150ms.png)

![3 m/s, capped, 0.15 s delay](corner-4mps/capped-3mps/delay_150ms.png)

## Still open

- With uncapped speeds the planner did not slow early enough to make the corner. With `course_lat_accel_max` off or set high, the same may happen on the car; not tested.
- Earlier sim results, including [kinematic-closed-loop.md](../kinematic-closed-loop.md) and [plan-alignment-comparison.md](plan-alignment-comparison.md), used uncapped route speeds.
- One route, no tire slip, perfect localization.
