# Acados corner trajectory deviation

## User report and follow-up

“Can acados completely fuck up the trajectory provided by MPPI? I am observing some crashes similar to the corner crashes we saw.”

Follow-up: inspect `20261210_210224_run` and later runs in `../run-logs`.

## Inputs

Analyzed each run's `bag/bag_0.mcap`, `car_config.yaml`, `launch_args.yaml`, `version.txt`, and bag metadata:

- `../run-logs/20261210_210224_run` (approximately 200.4 s).
- `../run-logs/20261210_210621_run` (approximately 161.1 s).
- `../run-logs/20261210_210925_run` (approximately 124.4 s).

The last bag initially appeared with a temporary filename but was finalized externally before analysis opened it. No original bag was renamed, recovered, or modified by this investigation.

Pose source is `/fusion/pose/odom`, matching saved configuration, not `/pf/pose/odom`. Compared `/drive`, mux output `/ackermann_cmd`, `/teleop`, wheel speed `/odom`, `/rosout`, and `/mppi/selected_paths`. Plot backdrop is `../mppi-lab/levineAmazing.yaml`; reference geometry is `mppi/waypoints/levine_real_smooth.csv`. Saved configuration specifies the `levine_real_smooth_5p0.csv` speed variant. No reference-speed inference is made from the plotted geometry.

Saved configs agree on these relevant settings:

```yaml
max_speed: 4.0
odom_topic: /fusion/pose/odom
tracker: acados
tracker_reference: corridor
corridor_async: true
corridor_mpc_rate_hz: 50.0
corridor_fallback_ticks: 0
corridor_track_controls: false
corridor_feedback: false
steering_delay_s: 0.15
understeer: 0.012
max_lat_accel: 4.0
grip_margin: 0.85
```

`launch_args.yaml` parses as null, so it does not establish whether additional launch overrides were used. Saved version is `0fd6caf Use KF odom` with modified async YAML; this object is unavailable in this checkout (`fatal: invalid object name '0fd6caf'`). Source findings below describe current checkout; observed messages/commands independently establish runtime behavior.

## Investigation 1: source inspection

- Current synchronous `_track_and_publish` publishes acados's first control, not MPPI's. Synchronous nominal mode targets MPPI states; other modes can receive the course reference.
- **Correction for these runs:** current `_async_mpc_tick` explicitly passes `reference=states` after corridor alignment. The synchronous spline-target explanation is not evidence for these async incidents.
- `acados_tracker.py::_bicycle_step` uses calibrated ideal-bicycle yaw dynamics, without MPPI's understeer term or lateral-acceleration cap. This mismatch remains a risk, not a demonstrated crash cause.
- Corridor constraints allow slack. Solver success does not guarantee collision safety.
- `_read_controls` explicitly rejects stage-0 steering slew violations. OCP generation can soften stage-0 slew, so an optimizer result can be rejected by the output validator even without a nonzero solve status. Deployed solver artifact and rejected controls are not recorded, so the exact numerical violation is unknown.
- `_async_mpc_tick` calls `_publish_stop` on unrecoverable tracker rejection. `_publish_stop` sets **both speed and steering to zero**, resets previous tracker action to zero, and clears previous action time.

Inspection commands:

```bash
rg -n 'tracker_reference|acados|publish.*drive|def .*track' mppi/scripts/mppi_node.py
rg -n 'slack|constraint|status|obstacle|understeer|curvature|cost|spline|nominal' mppi/scripts/acados_tracker.py
rg -n -A19 'def _publish_stop' mppi/scripts/mppi_node.py
```

## Investigation 2: recorded corner approaches

Added reusable offline tool `tools/diagnose_tracker_corners.py`. It decodes finalized MCAPs without ROS, inventories recorded topics, extracts tracker warnings and abrupt moving stops, and plots MPPI path history, actual fused pose, speed, steering, lateral error and route station. Purple vertical lines mark logged tracker rejections. Uses recorder time since first analyzed command/pose/wheel sample; MPPI marker timestamps place path history on the same time axis. These low-rate debug paths are not a complete planner trace. Apex-neighborhood grouping includes manual reverse passes; do not treat every generated window as an autonomous lap.

```bash
../../venv/bin/python tools/diagnose_tracker_corners.py \
  ../run-logs/20261210_210224_run \
  ../run-logs/20261210_210621_run \
  ../run-logs/20261210_210925_run \
  --output ../run-logs/acados-corner-diagnostic \
  > ../run-logs/acados-corner-diagnostic/analysis-output.txt
```

Command completed for all three bags. [Structured output](../../../run-logs/acados-corner-diagnostic/summary.json) includes configs, topic inventory, event measurements and warning counts. Full timestamped ROS logs and plots are in the same output directory, outside the repository.

### Repeated steering removal while still moving

| Run | Stop command time | Wheel speed at stop command | Previous commanded steering → stop steering | Wheel travel after command until <0.1 m/s | Logged rejection |
| --- | ---: | ---: | ---: | ---: | --- |
| `210224` | 138.738 s | 3.06 m/s | +0.179 → 0 rad | 1.12 m | stage-0 steering slew |
| `210621` | 145.426 s | 2.29 m/s | +0.290 → 0 rad | 0.61 m | stage-0 steering slew |
| `210925` | 81.156 s | 3.40 m/s | +0.080 → 0 rad | 1.37 m | stage-0 steering slew |

Each logged rejection precedes the zero-speed/zero-steering `/drive` message by approximately 0.3–1.2 ms. First mux output within 100 ms confirms **both zero commands reached `/ackermann_cmd`**, within approximately 0.7–4.0 ms of `/drive`. Wheel travel is integrated wheel speed, not independently measured ground distance or a collision-free stopping-distance estimate. Steering column is last accepted command, not measured wheel angle. A brief accepted steering command can occur between repeated rejections; plots show complete recorded command sequence.

These windows show actual fused trajectory continuing toward the outside of the left corner while displayed MPPI paths bend left. Some later displayed plans also run into map walls; this analysis does not establish that all MPPI forecasts were safe or that map/grid registration was correct. No contact sensor or video supplied, so interpret them as wall approaches consistent with the reported crashes, not independently certified impact timestamps.

Plots:

- [210224: 138.9 s corner window](../../../run-logs/acados-corner-diagnostic/20261210_210224_run-corner-2-138.9s.png).
- [210621: 145.2 s corner window](../../../run-logs/acados-corner-diagnostic/20261210_210621_run-corner-4-145.2s.png).
- [210925: 81.5 s corner window](../../../run-logs/acados-corner-diagnostic/20261210_210925_run-corner-1-81.5s.png).

**Interpretation:** strongest direct evidence is tracker rejection followed by a stop policy that removes steering before the vehicle stops. This can interrupt an otherwise turning trajectory. It is more specific than saying acados freely reoptimized MPPI into the wall. Initial turn timing, speed, model mismatch and corridor alignment may still contribute before rejection. Do not infer that retaining the last steering indefinitely is safe; braking trajectory and obstacle geometry require validation.

### Other corner incident and repeated failures

At `210621` 118.044 s, zero-speed/zero-steering command occurs at 2.48 m/s after `Invalid corridor: non-positive radius at horizon start`. Last steering was +0.350 rad. Wheel speed integrates another 0.78 m before stopping. This approach was already deviating before the invalid-corridor rejection, so rejection may be a consequence as well as an aggravating event. [118 s window](../../../run-logs/acados-corner-diagnostic/20261210_210621_run-corner-2-117.4s.png).

Logged rejection messages across entire bags (throttled, **not total rejected control ticks**):

| Run | Stage-0 slew messages | Invalid-start-radius messages |
| --- | ---: | ---: |
| `210224` | 21 | 23 |
| `210621` | 13 | 32 |
| `210925` | 12 | 16 |

No nonzero-acados-solve-status error appears in the extracted warning/error summary. This is not evidence that every internal solve was numerically ideal.

### Timing concern

The nominal async MPC rate is 50 Hz, but runtime summaries around the `210925` approach show successful-command periods averaging approximately 43–63 ms in normal intervals, with plan ages averaging approximately 143–163 ms. At 78.392 s, a rejection interval reports a maximum successful-command gap of 404.60 ms and 13 fallbacks. These fallback counts include failed attempts/stops; with configured zero reuse ticks they do not mean stale controls were reused.

At 81.457 s, reported mean plan age is 154.95 ms, mean successful-command period 52.03 ms, and maximum period 161.91 ms. Timing adds risk; it does not by itself establish incorrect temporal alignment. Do not add plan age and the configured steering delay as if both were uncompensated—the code attempts compensation/alignment.

## Validation and limits

```bash
../../venv/bin/python -m pytest -q tools/test_diagnose_tracker_corners.py
```

Result: **2 passed**, one existing MCAP-reader deprecation warning from imported plotting helper. Synthetic tests cover moving-stop extraction, mux confirmation, warning association, wheel-distance integration, and filtering stationary/nonzero commands. Full analysis command rerun successfully after tests. No controller code modified, no vehicle experiment or acados replay performed.

Bags record MPPI selected paths/corridors but no acados predicted state trajectory or rejected control sequence. Thus they cannot prove how much the accepted acados solution geometrically deviated from its aligned MPPI target. Pose estimates, speed measurements, recorder timestamps and low-rate debug publication impose additional limits.

## Follow-up: why a corridor does not prevent wall contact

User asks: “Why is it going into the walls when we are in a corridor?”

The corridor constrains predicted optimizer states, not the physical car or every command-publication branch. Current OCP softens corridor constraints using `idxsh`/`idxsh_e`, so even accepted predictions can violate them at a cost. On tracker rejection, the stop command bypasses that optimized trajectory: it commands zero steering while measured speed remains positive. That braking motion is not validated against the corridor. Thus the recorded steering-removal sequence can leave the corridor without an accepted optimizer trajectory explicitly choosing to do so. Model mismatch, state-estimation error, sampled-time constraints and imperfect corridor geometry further limit physical guarantees. This explanation does not establish which additional factors caused each incident, nor prove every displayed MPPI path was safe.

## Recommended next work

1. Reproduce stage-0 slew rejection offline with deployed generated solver; log rejected first control, previous control, effective timestep and slack. Resolve soft-constraint/output-validator inconsistency without removing steering-rate safeguards.
2. Design and test a speed-aware braking fallback that does not blindly straighten the wheels while moving. Validate against corner geometry and vehicle response before deployment; do not switch to unchecked MPPI or stale-control fallback as a presumed safe fix.
3. Match acados and MPPI understeer/grip dynamics, rebuild solver and run model-parity tests.
4. Record aligned MPPI targets, accepted/rejected acados state/control predictions, corridor slack and solver residuals to separate optimizer deviation from actuator/localization error.
5. Recheck timing on target and reproduce these exact observation windows offline before further high-speed car trials.
