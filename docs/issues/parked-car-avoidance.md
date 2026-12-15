# Obstacle avoidance past parked cars in f1tenth_gym

## User report

"Can you run some tests of the obstacle avoidance using the GymPlant? You can use a parked car at various locations to make this happen."

## Setup

`tools/gym_parked_car.py` draws a parked F1TENTH car (0.50 × 0.31 m) into a copy of `levineAmazing`, so both the gym's collision check and the planner's LiDAR see it. The car starts from rest 7 m before it. Planner, tracker and plant are those of `gym_speed_sweep.py`.

- Config: `config/car_config.yaml` (inflation 0.22 m, clearance weight 10, `q` lateral 10), corner cap 1.6 m/s².
- Plant: gym with the fitted steering response (`speed-limits/yaw_response.json`), 0.15 s delay assumed by the controller.
- Route: `levine_real_smooth.csv`, at a uniform 2 or 4 m/s request. Seeds 0–2.
- **Passed** means 2.5 m beyond the last parked car without contact. **Stopped** means no motion above 0.2 m/s for 3 s.
- No rosbags. No localization noise: the planner sees the true pose.

```sh
# environment as in ../kinematic-closed-loop.md#reproduction; add --generate on the first run
python tools/gym_parked_car.py --solver "$solver" \
  --response docs/issues/speed-limits/yaw_response.json --output "$out"
```

The runs here were split across three output folders to run in parallel; `straight-center`, `straight-left`, `straight-far` and `slalom` were then rerun after a fix to the collision label (same gaps as the first pass). Every run is in [summary.csv](parked-car-avoidance/summary.csv).

## Results

| Parked car (station from the sim start) | 2 m/s passed | 4 m/s passed |
|---|---|---|
| Straight, offset 0.3 m right (10 m) | 3/3 | 3/3 |
| Straight, offset 0.3 m left (10 m) | 3/3 | 0/3, 2 contacts |
| Straight, on the line (10 m) | 0/3 | 0/3, 1 contact |
| Straight, on the line (40 m) | 0/3 | 1/3, 1 contact |
| Straight, angled 45° (40 m) | 0/3 | 0/3 |
| Corner A entry (20 m) | 1/3 | 0/3 |
| Corner A apex (22 m) | 1/3 | 3/3 |
| Corner B apex (29.9 m) | 1/3 | 1/3 |
| Corner B exit (31.5 m) | 3/3 | 2/3 |
| Corner C apex (52.9 m) | 3/3 | 0/3 |
| Two cars, ±0.25 m, 3.5 m apart (10 m) | 3/3 | 0/3, 2 contacts |
| **Total** | **18/33** | **10/33, 6 contacts** |

Passing runs kept a body gap of 0.04–0.27 m.

![On the line](parked-car-avoidance/straight-center.png)

![Offset right](parked-car-avoidance/straight-right.png)

![Corner entry](parked-car-avoidance/corner-a-entry.png)

![Angled](parked-car-avoidance/straight-angled.png)

## How the failing runs stop

- 24 of 32 stopped runs ended within 9 cm of the parked car.
- In all but two stopped runs, the first zero speed setpoint came from a rejected tracker solve. In `straight-center`, 2 m/s, seed 0, the message was `Invalid corridor: non-positive radius at horizon start`: the predicted pose was inside the 0.22 m inflation, so the car was told to stop. The message was not read for the other runs.
- Some of those runs then had every solve rejected; others had accepted solves again but never moved.
- The two exceptions (`straight-angled`, 2 m/s, seeds 1 and 2) slowed to rest with no rejection, 0.23 and 0.48 m short.

## Follow-up: why it stops

User request: "Yes, dig in", on why the car does not move far enough aside.

`tools/diagnose_parked_car.py` logs each tick's MPPI plan and tracker solution and measures them against the true parked body.

```sh
python tools/diagnose_parked_car.py --solver "$solver" \
  --response docs/issues/speed-limits/yaw_response.json \
  --scenario straight-center --speed 2 --seed 1 --seconds 7 --every 1 --output "$out"   # also --seed 0
```

![Plan, tracker and car](parked-car-avoidance/stages-straight-center.png)

The first pass of this document said the car does not move far enough aside and guessed at the lateral weight. **That was wrong.** The plans pass the car 0.41–0.47 m off the route, more than the 0.375 m needed. The earlier 0.3 m figure was where the car came to rest, short of the parked car.

Observed in `straight-center`, 2 m/s, seeds 0 and 1:

1. The plan passes the rear corner at the margin: 0.21–0.27 m from the true body against an inflation of 0.22.
2. As the car approaches, the clearance at its predicted pose falls to the inflation. The solve is rejected, or circles close near the start of the horizon, and the car brakes to a stop.
3. It then stays stopped. Seed 0: the MPPI plan itself has zero speed. Seed 1: the plan drives past at 2 m/s, but the corridor closes at step 3 of 41, `clamp_corridor_tail` holds that small circle at the car for the rest of the horizon, and the tracker commands about zero acceleration.

### Experiments: one change each

2 m/s, seeds 0–2, four placements (on the line at 10 m and 40 m, angled, corner A entry), 12 runs per change. Variant configs are copies of `car_config.yaml` with only the named value changed; `--tail keep-later` is a sim-only patch added to `gym_parked_car.py`.

```sh
python tools/gym_parked_car.py --solver "$solver" --response docs/issues/speed-limits/yaw_response.json \
  --scenarios straight-center straight-far straight-angled corner-a-entry --speeds 2 \
  --output "$out" [--config variant.yaml | --tail keep-later]
```

| Change | Passed | How runs stopped |
|---|---|---|
| None | 1/12 | 9 of 11 began with a rejected solve; 4–6 cm short, angled 23–65 cm |
| `clearance_weight` 10 → 30 (more margin) | 0/12 | none rejected; the planner stops 56–81 cm short |
| `q`, `qf` lateral 10 → 3 | 0/12 | 10 of 12 began with a rejected solve; 3–8 cm, angled up to 47 cm |
| Tail clamp: later open steps keep their own circles | 1/12 | as with no change; rejections at the start of the horizon continue |

**None of these fixes it.** A higher clearance weight does not buy margin while passing: the planner prefers to wait further back. Changing the tail clamp alone does not help, so it is not the only thing holding the car.

### Experiment: a wider margin for the planner only

User request: "Yes, try it", on planning with a larger margin than the one at which the tracker rejects. `--planner-inflation` (sim-only) gives MPPI a larger obstacle radius; the corridor and rejection stay at 0.22 m. Same 12 runs as above.

```sh
python tools/gym_parked_car.py --solver "$solver" --response docs/issues/speed-limits/yaw_response.json \
  --scenarios straight-center straight-far straight-angled corner-a-entry --speeds 2 \
  --output "$out" --planner-inflation 0.25   # also 0.28, 0.31
```

| Planner radius [m] | Passed | Rejected solves | Stopped runs: gap to the parked car |
|---|---|---|---|
| 0.22 (current) | 1/12 | in most runs | 4–6 cm, angled 23–65 cm |
| 0.25 | 3/12 | in 6 of 12 runs | 5–12 cm, angled 40–58 cm |
| 0.28 | 1/12 | none | 49–89 cm |
| 0.31 | 0/12 | none | 43–81 cm |

A wider margin removes the rejections but the planner then stops well short instead. 0.25 passing two more runs than the baseline is too small a difference, on three seeds, to rely on.

The room to pass is narrow. With the walls about 0.8 m from the route, the band of offsets that clears both a parked car on the line and the wall is `0.8 - 0.155 - 2 × radius`: 21 cm at 0.22, 15 cm at 0.25, 9 cm at 0.28 and 3 cm at 0.31. That this is why the larger radii stop is an inference, not traced.

### Side finding: `clearance_range` has no effect

`mppi_node.py` sets the grid's `distance_cap` to `obstacle_inflation + max(clearance_range, CORRIDOR_R_MAX)`, and the clearance penalty runs out to that cap. With `clearance_range: 0.25` and `CORRIDOR_R_MAX` 0.5, the penalty reaches 0.72 m, not the 0.47 m that the comment in `car_config.yaml` describes. The sim does the same. Its effect on these runs was not tested.

## Follow-up: why the planner stays stopped

User request: "Yes, trace it. Is there some passing logic within the MPPI code that would let it find a route?"

### What passing logic there is

All of it is local to the previous plan (`mppi_node.py`):

- `build_mode_proposals`: three proposals per tick, the last plan as it is and with a 0.15 rad steering nudge left or right for 0.3 s, about 341 samples each.
- `select_mode_plan`: fewest blocked steps first, then lowest cost.
- `pass_on_one_side`: averages one side only when the weighted mean would collide.
- `brake_before_collision`: limits speed when the plan would touch something.

Nothing moves the reference around an obstacle or searches for a route.

### Replaying a stopped position

`tools/replay_stopped_planner.py` takes the planner's last inputs from a run and asks what its samples found, whether an exhaustive search over piecewise steering (4 segments, 9 angles, 0.5, 1 and 2 m/s: 19,683 sequences) finds a clear way past, and whether other sampling would find it with the car held still for 30 ticks.

```sh
# gym_parked_car.py options, one scenario, speed and seed
python tools/replay_stopped_planner.py --solver "$solver" \
  --response docs/issues/speed-limits/yaw_response.json --scenarios straight-center --speeds 2 --seeds 0 \
  --output "$out" [--config variant.yaml | --planner-inflation 0.28]
```

![Stopped position, planner's plan and a clear way past](parked-car-avoidance/stopped-replay.png)

| Stopped position (seed 0, 2 m/s) | Gap | Clear ways past | Standing / cheapest way past (cost) | Sampler finds it |
|---|---|---|---|---|
| On the line, `clearance_weight` 30 | 0.81 m | 83 | 960 / 352 | no |
| Corner A entry, `clearance_weight` 30 | 0.70 m | 111 | 901 / 352 | no |
| On the line at 40 m, planner radius 0.28 | 0.56 m | 474 | 978 / 126 | no |
| Angled 45°, current config | 0.65 m | none found | 956 / — | no |
| On the line, current config, seeds 0 and 1 | 0.05 m | none found | 1381–1383 / — | not tried |

On the first three positions:

| Sampling change | Finds a way past within 30 ticks |
|---|---|
| As configured | no |
| Noise reset to `u_std` | no |
| Steering noise floor 0.15 rad | no |
| Steering noise and floor 0.3 rad | no |
| 16 times the samples | no |
| Warm start set to the way past | yes, after 1 tick |

**Where there is a way past from a standstill, the planner does not find it.** The cost prefers it by a wide margin and the planner keeps it when handed it, so neither the cost nor the collision check is rejecting it. More noise and more samples around a stopped plan do not reach it.

- The likely reason, not tested: the way past needs sustained acceleration together with a particular steering sequence, which independent noise around a plan that stands still very rarely produces.
- From 5 cm the search found no forward way past. The car cannot reverse (`min_speed: 0`), so the stop has to be avoided before that point.
- The first three positions come from changed settings. With the current config, only the angled car stopped with room, and no way past was found there.
- The LiDAR sees only the parked car's near face. The search checked the true parked body, but not the body against the walls.

## Experiment: the 0.22 m rule made soft

User request: "don't put this as a hard contraint and only re-run the test result that you reported". `--tail soft` (sim-only) never refuses a solve for a closed circle and never holds an earlier circle over the rest of the path: a closed step keeps a 5 cm circle on its own planned point, as a penalty. The car's code is unchanged.

```sh
python tools/gym_parked_car.py --solver "$solver" --response docs/issues/speed-limits/yaw_response.json \
  --scenarios straight-center --speeds 2 --tail soft --output "$out"
```

| Seed | Before | Soft rule | Smallest body gap | Lowest speed | Rejected solves |
|---|---|---|---|---|---|
| 0 | stopped | passed | 4.9 cm | 1.93 m/s | 0 |
| 1 | stopped | passed | 4.9 cm | 1.70 m/s | 0 |
| 2 | stopped | passed | 4.0 cm | 1.46 m/s | 0 |

![Parked car on the line with the soft rule](parked-car-avoidance/soft-rule-straight-center.png)

- The gap is small: 4–5 cm between the bodies, with no localization noise in the sim.
- With this rule the tracker never stops the car for an obstacle. `brake_before_collision` only limits speed, down to a 0.3 m/s crawl, so a plan that runs into something is no longer stopped.
- Only this case was re-run: not the other placements, 4 m/s, or anything where stopping is the right answer.

## Experiment: a lower hard limit in the car config

User requests: "recommend settings that will result in behavior that matches this and applying it to the car_config.yaml", then "I'm fine with penalty reaching to 0.5m don't reduce circle size".

Applied: `obstacle_inflation` 0.22 → 0.16 and `clearance_range` 0.25 → 0.5 (no change in behavior, since `corridor_r_max` is 0.5). The clearance penalty now runs from 0.16 to 0.66 m.

```sh
python tools/gym_parked_car.py --solver "$solver" --response docs/issues/speed-limits/yaw_response.json \
  --seeds 0 --output "$out"
python tools/gym_speed_sweep.py --solver "$solver" --response docs/issues/speed-limits/yaw_response.json \
  --levels 4:1.6 --seeds 0 1 2 --output "$out"   # also --config with the previous car_config.yaml
```

The 11 placements at 2 and 4 m/s, seed 0, against seed 0 of the first matrix:

| | 0.22 m (before) | 0.16 m |
|---|---|---|
| Passed | 11 | 8 |
| Stopped short | 7 | 8 |
| Touched the parked car | 4 | 6 |

- **Worse.** Stops moved closer, mostly 2–11 cm from the parked car, and more runs ended in contact.
- New `blocked` scenario (three cars across the corridor): stopped without contact at both speeds, 59–61 cm short.
- Laps with no parked car: 3/3 survived with both settings; peak cross-track 0.17 m, before 0.21–0.23 m.
- One seed per placement, so single placements may differ on another seed.
- Tests: 142 passed, 3 skipped.
- User request: "yes restore". `obstacle_inflation` is back to 0.22. `clearance_range` stays 0.5, which behaves as 0.25 did.

## Are the failures in MPPI or in the tracker?

User request: "Do we have any idea on whether failures are in MPPI or MPC only? Present data", then "Only run a few of the consistently failing cases".

Five cases that failed on all three seeds, seed 0, current config. `--drive mppi` (sim-only) sends MPPI's own command to the car with no acados tracker.

```sh
python tools/attribute_failures.py --solver "$solver" --response docs/issues/speed-limits/yaw_response.json \
  --seeds 0 --drive tracker --output "$out" \
  --cases straight-center:2 straight-angled:2 straight-left:4 corner-a-entry:4 corner-c-apex:4   # also --drive mppi
```

| Case | With tracker | First fault | MPPI alone | Gap, MPPI alone |
|---|---|---|---|---|
| On the line, 2 m/s | stopped | plan in margin, tracker brakes | passed | 3.7 cm |
| Angled, 2 m/s | stopped | plan in margin, tracker brakes | passed | 6.7 cm |
| Offset left, 4 m/s | contact | plan in margin, tracker brakes | contact | 2.5 cm |
| Corner A entry, 4 m/s | stopped | hard braking with every circle open | contact | 1.2 cm |
| Corner C apex, 4 m/s | stopped | plan in margin, tracker brakes | passed | 16.7 cm |

- **The stops come from the tracker stage:** none of the five stops without it.
- **The planner is not clean either:** driving alone it let the predicted pose inside 0.22 m in all five (0.18–0.21 m) and ended two in contact. "Contact" is the gym's collision check; the computed body gap there is 1–3 cm.
- The corner A braking may be ordinary slowing for the corner, so it does not show a tracker fault by itself.
- One seed, five cases picked because they fail. This says nothing about cases that already pass, which MPPI alone might make worse.

## Experiment: tracker circles measured from the body

User request: "Yes, test it". Sim-only `--corridor-radius 0.155`: tracker circle radius = clearance − 0.155 (shipped: − 0.22), planner unchanged at 0.22. Checked on a synthetic grid: at 0.25 m clearance the radius goes from 0.030 to 0.095 m.

```sh
python tools/attribute_failures.py --solver "$solver" --response docs/issues/speed-limits/yaw_response.json \
  --seeds 0 --corridor-radius 0.155 --output "$out" \
  --cases straight-center:2 straight-angled:2 straight-left:4 corner-a-entry:4 corner-c-apex:4
```

| Case | Shipped | Body-based circles | Body gap |
|---|---|---|---|
| On the line, 2 m/s | stopped | passed | 4.2 cm |
| Angled, 2 m/s | stopped | stopped; the planner itself plans to stop | 37.5 cm |
| Offset left, 4 m/s | contact | passed | 6.5 cm |
| Corner A entry, 4 m/s | stopped | contact | 3.0 cm (computed) |
| Corner C apex, 4 m/s | stopped | passed | 3.7 cm |

Passes 0 → 3 of 5, stops 4 → 1, contacts 1 → 1. One seed; cases picked because they fail, so cases that pass today are not covered.

## Applied to the car code and config

User requests: "Make the change to the code and ensure the car_config.yaml is ready to run on the car with the MPPI+MPC system", then "Just ensure config file is up to date with what you just ran in sim".

New setting `corridor_car_radius` (default 0: use `obstacle_inflation`), set to 0.155 in `config/car_config.yaml`. It replaces the sim-only `--corridor-radius` flag used above, so that command now runs without the flag. The five cases run from the config file gave the same results and gaps as the sim-only run. Tests: 143 passed, 3 skipped. Not run: the other parked-car cases, the blocked case, laps, the ROS node, the car.

## ROS check on the Jetson

User request: "Try running the controller in the f1tenth_gym_ros on the jetson so we can test if the whole thing works in ros".

Commit `6cbe452` as installed on the Jetson, gym_bridge plus `mppi_node.py` (async MPPI + acados MPC on the GPU) with the car config, `ROS_DOMAIN_ID=77`, localhost only. Overrides: `odom_topic:=/ego_racecar/odom`, `lidar_forward_offset:=0.275`, `max_speed`. No parked car.

```sh
# on the Jetson; harness is not in the repository
bash ~/f1tenth_ws/run_logs/gym_ros_sim/run.sh <max_speed> 90
python3 ~/f1tenth_ws/run_logs/gym_ros_sim/summarize.py <run folder>
```

| max_speed | Driven | Mean / peak speed | Returns to start | Collisions | Controller warnings |
|---|---|---|---|---|---|
| 2 m/s | 141.7 m in 104 s | 1.37 / 2.00 m/s | 2 | 0 | 0 |
| 4 m/s | 218.7 m in 106 s | 2.06 / 4.00 m/s | 3 | 0 | 1 scan/pose gap error, 1 "no scan" warning |

- The harness needed two workarounds, both in gym_bridge and not the controller: `f110_gym` loaded from `~/f1tenth_gym` without gym 0.26's wrappers, and the scan's `angle_increment` corrected to fov/(beams − 1), without which the node rejected every scan.
- Loop latency was mean 22 ms at 2 m/s (over the 20 ms period on most ticks) and 8 ms at 4 m/s; the difference is unexplained.

## Not established

- **Whether extra proposals that accelerate and swerve** would find the way past in closed loop. Not tried.
- The combined effect of changes, 4 m/s for any change, the stock gym plant, and the real car.
