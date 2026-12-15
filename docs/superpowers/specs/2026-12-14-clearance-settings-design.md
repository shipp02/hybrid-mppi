# Design: one hard limit and one preferred margin for obstacle clearance

Status: not implemented. Approach A was applied instead, as `corridor_car_radius`. Evidence: [parked-car-avoidance.md](../../issues/parked-car-avoidance.md).

## Why

One number, `obstacle_inflation` (0.22 m), is both the distance the planner would rather keep and the distance at which the tracker has no room left. A plan that brushes it while passing a parked car brakes the car to a stop. Other distances are then stacked on top of it, and one of them (`clearance_range`) has no effect.

## Goal

Each clearance setting means one thing, and the planner, tracker and speed limiter agree on where the car must not go.

**Not goals:** finding a new route from a standstill (the sampler problem in the issue document), checking the car's whole body (clearance is still measured from one point near the front), reversing.

**Must not happen:** the tracker accepting a path that puts that point within the hard limit.

## Settings

All distances are from the pose point to an obstacle cell.

| Setting | Proposed start | Meaning |
|---|---|---|
| `obstacle_hard_radius` | 0.16 m | The car must not come this close. Half width is 0.155 m |
| `obstacle_preferred_margin` | 0.10 m | Extra room the planner tries to keep beyond the hard limit |
| `clearance_weight` | 10 | How strongly the planner tries to keep it |

`stop_margin` (braking distance along the path) and `corridor_r_max` (largest tracker circle) stay, and no longer change any other distance. `obstacle_inflation`, `clearance_range` and the unused `OBSTACLE_WEIGHT` are removed.

The two starting distances are guesses to tune in sim, not results.

## Behavior

| Part | Now | Proposed |
|---|---|---|
| Planner, blocked | inside 0.22 | inside the hard radius |
| Planner, soft penalty | from 0.22 out to 0.72 | from the hard radius out to hard radius + preferred margin |
| Tracker circle radius | clearance − 0.22, up to 0.5 | clearance − hard radius, up to 0.5 |
| Tracker, closed circle | refuse at the start, hold the previous circle later | unchanged |
| Speed limiter contact | hard-coded 0.16 | the hard radius |

The grid still has to measure far enough for the largest circle: its cap becomes `hard radius + max(preferred margin, corridor_r_max)`. The penalty must stop at `hard radius + preferred margin` rather than at the cap, which is the cause of `clearance_range` having no effect today.

## Approaches considered

| Approach | Gets | Costs |
|---|---|---|
| A. Change only the circle radius to clearance − 0.155 | Smallest change; keeps a hard stop | Stacked settings and the dead `clearance_range` remain |
| **B. Hard radius and preferred margin (recommended)** | One meaning per setting; fixes A's problem too | Changes planner, tracker, config and tools; the car needs retuning |
| C. Soft circles (`--tail soft`) | Passed the on-line case 3/3 at 2 m/s in sim | No hard stop for obstacles; 4–5 cm gaps |

## Risks

- **Passing closer.** Between 0.16 and 0.22 m the planner now pays only the soft penalty. A body gap of a few millimetres would be allowed by the hard radius. The penalty weight and margin have to hold a real gap, and must be checked.
- **Corner walls.** The current penalty reaches 0.72 m, and the config notes that weight 10 was needed after the body scraped inner corner walls. A 0.26 m reach removes that distant push. Laps without obstacles must be checked.
- **Stopping short.** A much stronger penalty made the car wait far back (`clearance_weight` 30). Tuning upward has that limit.
- **Grid steps.** Clearance moves in steps of the 0.05 m grid, so 0.16 has about one cell of uncertainty.

## Change list

- `controller_config.py`, `car_config.yaml`: the new settings and their validation.
- `mppi_node.py`: grid sizing, `cost_components`, `brake_before_collision`.
- `occupancy_grid.py`, `corridor.py`: use the hard radius.
- `tools/` and `mppi/test/`: everything that reads `obstacle_inflation`.

Code and documentation go in separate commits.

## How we will know it works

1. Unit tests, written first: a point between 0.16 and 0.22 m gets an open circle; a start inside 0.16 m is refused; the penalty is zero beyond hard radius + margin.
2. Gym, one seed, all 11 parked-car placements at 2 and 4 m/s (22 runs). Today's three-seed result is 18/33 and 10/33.
3. A new fully blocked case, two cars side by side: the car must stop without contact.
4. Laps with no parked car: still survive, with cross-track no worse than 0.23 m.
5. Report the smallest body gap of every pass. Proposed floor: 4 cm.

Extra seeds only where a result is surprising. Nothing goes on the real car without your say-so.
