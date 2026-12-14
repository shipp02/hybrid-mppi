# Aligning an aged MPPI plan with the car

## User report

"I think it will be better to move the car within the plan rather than re-plan in the middle. Can we test this using the sim?"

Read here as: keep MPPI's plan points as they are and start from the one nearest the car, instead of shifting by plan age or interpolating new points.

## Methods

| Mode | Where the tracker's horizon starts |
|---|---|
| `elapsed` | Plan age, floored to whole 0.05 s steps (what the sim did before) |
| `nearest` | Point on the plan path nearest the car, interpolated (`corridor_continuous_align: true`, the async MPC config) |
| `snap` | Planned point nearest the car, not interpolated (sim only; no production change) |

`sim_kinematic_corridor.align_plan` implements `snap` by handing the existing whole-step shift the index of the nearest point.

## Setup

Data: `config/car_config_kinematic_async_mpc.yaml`, `mppi/waypoints/levine_real_smooth.csv`, `../mppi-lab/levineAmazing.yaml`. No rosbags; every pose and scan comes from the simulated plant.

Route request 3.0 m/s. Plant and assumed steering delay are equal: 0 s or 0.15 s. Seeds 0, 1, 2. MPC every 27 ms, new MPPI plan every 54 ms. See [the sim's limits](../kinematic-closed-loop.md).

## Command

With `ACADOS_SOURCE_DIR`, `DYLD_LIBRARY_PATH` and `PYTHONPATH` set as in [kinematic-closed-loop.md](../kinematic-closed-loop.md#reproduction) (plus `mppi/scripts` on `PYTHONPATH`, `JAX_PLATFORMS=cpu`):

```sh
../../venv/bin/python tools/compare_alignment.py --solver "$solver" --generate \
  --seconds 30 --output docs/issues/plan-alignment
```

## Results

### 8 s (not discriminating)

All 18 runs completed, but the car never left the first straight. Superseded by the 30 s run, which overwrote its outputs.

### 30 s

| Mode | Runs completed | Time of rejection |
|---|---:|---|
| `elapsed` | 0/6 | 12.8–21.6 s, non-positive radius at horizon start |
| `nearest` | 6/6 | none |
| `snap` | 6/6 | none |

Errors below cover only the window all three modes survived in each case ([summary.csv](plan-alignment/summary.csv)); ranges are over the 6 cases.

| Mode | RMS cross-track (m) | Peak cross-track (m) | RMS steering change per tick (rad) |
|---|---:|---:|---:|
| `elapsed` | 0.091–0.122 | 0.306–0.510 | 0.033–0.050 |
| `nearest` | 0.081–0.100 | 0.224–0.352 | 0.0063–0.0067 |
| `snap` | 0.076–0.091 | 0.236–0.367 | 0.0059–0.0076 |

![No steering delay](plan-alignment/delay_000ms.png)

![0.15 s steering delay](plan-alignment/delay_150ms.png)

## Reading

- Locating the car in the plan matters: shifting by age never finished. Its steering swings between the limits just before rejection. The cause of that has not been investigated.
- `snap` and `nearest` are close. `snap` had lower RMS cross-track in all 6 cases, by 0.001–0.009 m; peak error and steering change go either way. Three seeds do not establish that `snap` is better, only that interpolation bought nothing measurable here.

## Limits

One route and one speed (mean about 2.6 m/s), no tire slip, perfect localization, a fixed timing model, grid radius re-check off.

## Follow-up: nearest point made the only method

`plan_alignment.align_corridor_horizon` now always starts the plan at the planned point nearest the car. Shift-by-age, interpolation and `corridor_continuous_align` are removed. `tools/compare_alignment.py`, which produced the tables above, needed the removed modes and is replaced by `tools/sim_corridor_suite.py`. To regenerate those tables, check out the commit "Compare plan alignment methods in the sim".

Requested: repeat in the sim with the car at 3–4 m/s. The earlier runs requested 3.0 m/s and averaged about 2.5–2.65 m/s, including the start from rest.

```sh
../../venv/bin/python tools/sim_corridor_suite.py --solver "$solver" --generate \
  --speed 4 --seconds 30 --output docs/issues/plan-alignment-4mps
```

### 4 m/s request

All 6 runs (delays 0 and 0.15 s, seeds 0–2) reached 4.0 m/s on the first straight and failed at the first corner, between 6.86 and 7.21 s: 4 with a non-positive corridor radius at the horizon start, 2 with acados status 4. See [summary.csv](plan-alignment-4mps/summary.csv). No other alignment method was run to completion at this speed, so this does not show whether alignment affects the failure.

![4 m/s, no steering delay](plan-alignment-4mps/delay_000ms.png)

![4 m/s, 0.15 s steering delay](plan-alignment-4mps/delay_150ms.png)

### 3 m/s request, same code

All 6 runs completed 30 s. Mean speed 2.7 m/s, peak 2.9–3.0 m/s. RMS cross-track 0.081–0.088 m, peak 0.326–0.367 m, RMS steering change 0.0055–0.0062 rad per tick. See [summary.csv](plan-alignment-3mps/summary.csv). These are over the full 30 s, so they are not directly comparable with the common-window table above.

![3 m/s, no steering delay](plan-alignment-3mps/delay_000ms.png)

![3 m/s, 0.15 s steering delay](plan-alignment-3mps/delay_150ms.png)
