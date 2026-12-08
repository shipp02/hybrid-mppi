# Levine: closed-loop follow-up to the [bag diagnosis](kinematic-oscillation-bags.md)

**Result:** the recorded launch's heading excursion followed by corridor rejection reproduces qualitatively. Added steering dead time hastens it but is not necessary. A sim-only change stabilizes the six-second launch at the event's route request; it does **not** solve the full 3.5 m/s case.

## What runs in feedback

`tools/sim_kinematic_corridor.py` drives the simulated plant using this checkout's JAX `corridor_control_step`, `align_corridor_horizon`, native H=40 acados RTI tracker, and `kinematic_speed_setpoint`. It ray-casts `levineAmazing.pgm` via its YAML transform; each new pose and scan comes from the simulated plant, not a bag replay. Start at rest at the PF pose at 47.4 s in `182957`. Use that run's config, launch cap 3.5 and its **3.0 m/s** route request on the `levine_real_smooth.csv` geometry. Map-aligned course errors are measured at the PF point in every arm.

This is a deterministic async timing model, not a ROS executor or a lap benchmark: MPC every 27 ms, new snapshot every 54 ms, 54/81 ms old on consumption. Stage-zero command interval 13 ms models the observed period less 14 ms last solve/publish time. Plant has rear-axle bicycle dynamics, PF/laser 0.27 m ahead, perfect localization, dead time plus 2.5 rad/s steering rate limit, first-order speed response, no tire slip or physical contact detection. Zero dead time retains the rate limit and plan latency. Treating the whole command-to-PF lag as steering dead time is a stress hypothesis, not an identification result. End at first tracker rejection instead of comparing stopped vehicles to moving ones.

## Six-second launch, seeds 0/1/2

| Change from recorded controller | Plant dead time | Finished | First rejection time(s), seed order | Peak absolute heading error, range |
|---|---:|---:|---|---:|
| None | 0 | 0/3 | 4.05, 3.81, 2.54 | 24–43° |
| None | 180 ms | 0/3 | 2.43, 2.27, 2.16 | 32–46° |
| Steering-rate cost 10 → 100 only | 180 ms | 0/3 | 2.59, 2.86, 2.75 | 26–29° |
| Rear-axle command-history forecast only | 180 ms | 0/3 | 2.92, 2.65, 2.62 | 24–33° |
| Soft route-pose cost only | 180 ms | 0/3 | 4.27, 4.21, 4.16 | 53–54° |
| **Forecast + soft route-pose cost** | **180 ms** | **3/3** | none | **11.7°** |

Delayed baseline failed with non-positive starting radius on all three seeds (peak cross-track 0.435–0.472 m). It reached only 1.74–2.09 m/s before stopping, versus 2.34 m/s peak wheel speed in the bag. This reproduces a failure sequence, not its exact waveform or a sustained limit cycle. Raising the rate cost alone reduced heading peaks but allowed **more** lateral excursion. Do not deploy that weight as a fix.

**Candidate:** transform PF point to rear axle, then integrate already-issued steering commands in order up to the assumed actuation time, at measured speed. Use that state in both planners; leave scan registration at the measured laser pose. Add a soft route XY/yaw objective (weights 13.5/13.5/13) inside the existing MPC, retaining the MPPI warm start, nominal speed targets, corridor balls, slack penalties, and reject-on-invalid behavior. No new post-solve steering override. Combined case peaked at 0.155–0.156 m cross-track and 2.60–2.67 m/s over six seconds. Forecast and route cost each failed alone. Rear-axle frame correction and command-history prediction have not themselves been ablated separately.

**Limits:** seed 0, 12-second runs, assumed forecast 180 ms. At request 3.0 with actual delay 120 or 240 ms, combined case finished both (peak errors 0.153 / 0.170 m). At request **3.5**, actual delay 180 ms, it reached **3.50 m/s** but rejected the corridor at **8.59 s**, peak error **0.665 m**. No production config or live controller changed. Next: isolate that later corner, test curvature-dependent speed targets and inspect plan validity vs. tracking, then test obstructed routes (route attraction must not fight avoidance). Measure steering vs. gyro vs. PF lag before deciding where a real predictor belongs.

## Reproduction

Use `../../venv/bin/python`, with CasADi, `acados_template`, the local native acados library and `t_renderer` available (see [build notes](acados-colcon-workflow.md)). On this checkout those optional Python packages existed in adjacent `.venv-acados`; the tests used the requested interpreter, not its Python:

```sh
export ACADOS_SOURCE_DIR="$(cd ../acados && pwd)"
export DYLD_LIBRARY_PATH="$ACADOS_SOURCE_DIR/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
# If optional solver packages are absent from ../../venv, expose only the
# compatible Python 3.12 packages, not the other venv's NumPy or SciPy.
deps=$(mktemp -d)
for p in casadi deprecated wrapt Cython; do
  ln -s "$PWD/../.venv-acados/lib/python3.12/site-packages/$p" "$deps/$p"
done
export PYTHONPATH="$ACADOS_SOURCE_DIR/interfaces/acados_template:$deps${PYTHONPATH:+:$PYTHONPATH}"
solver=$(mktemp -d)
out=../reports/kinematic-bag-analysis
../../venv/bin/python tools/sim_kinematic_corridor.py --config ../run-logs/*182957*/car_config.yaml \
  --solver "$solver" --generate --historical-ablation --seed 0 --output "$out/closed-loop-0.png"
# Reuse same native binary: omit --generate, change --seed 1 / --seed 2.
# Stress variants: --seconds 12 --speed 3.5; or --seconds 12 --delay 0.12 / 0.24.
```

## Follow-up: preserve free corridor optimization, replay only steering

The current async path no longer calls `compensate_delay`. `steering_delay_s: 0` uses the measured state. Positive values replay timestamped **published** steering commands over the exact delay window, holding measured speed constant. Both MPPI and acados then plan from the forecast pose, without another delay prefix. No rear-axle transform or route-pose objective is added. Scans remain at their acquisition pose. This assumes steering follows the published command after dead time; it cannot observe mux overrides, servo position, tire slip, or PF latency. The example async car profile leaves the feature off pending validation.

Omit `--historical-ablation` from the command above to compare the recorded last-action predictor, zero prediction, and the production history predictor. `--delay` controls plant dead time; `--predict-delay` independently controls assumed dead time (both default 0.18 s). On the 3.0 m/s request, `corridor_q=0.5`, seeds 0/1/2:

| Prediction | Peak absolute heading error (degrees) | First rejection (s) |
|---|---|---|
| Recorded 30 ms, last action | 37.4 / 46.1 / 31.5 | 2.43 / 2.27 / 2.16 |
| None | 64.5 / 33.7 / 36.3 | 3.29 / 2.48 / 2.43 |
| Steering history 180 ms | 14.3 / 25.3 / 23.4 | 3.67 / 2.32 / 2.16 |

All nine runs ended on an invalid starting radius. Peaks cover unequal durations (traces end at first rejection). At 3.5 m/s **request**, seed 0 with history ended on solver status 4 at 1.78 s and 1.36 m/s peak wheel speed, not a successful high-speed run. Steering-history support is implemented, not a demonstrated fix for corridor feasibility. Next compare measured vs predicted clearance, aligned ball zero, and native QP status before the first failure; keep stop behavior intact.
