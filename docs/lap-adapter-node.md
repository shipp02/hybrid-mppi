# Separate lap-adapter node

`car_launch.py` starts `mppi_node.py` and `lap_adapter_node.py` as separate
processes. Lap adaptation remains opt-in through `lap_adapt_enabled` in the car
YAML. The launch file forwards lap/map tuning from the existing `mppi_node`
parameter section to the adapter; an explicit `lap_adapter` section overrides it.
The adapter uses CPU-only JAX configuration and does not share the controller's
Python GIL.

## Ownership and interface

Controller owns active course, MPPI, MPC and drive publication. After sending a
drive/stop command it publishes one compact, host-only telemetry message.
Adapter owns lap recording, map/scan classification when adaptation is enabled,
proposal generation, visualization, and the existing apply/reset/rollback/auto
services. Unmapped-point association runs once per classified scan, not per MPC
tick. When adaptation is disabled, existing controller map debug behavior stays.

| Topic | Message | Meaning |
| --- | --- | --- |
| `/mppi/lap_adapter/telemetry` | `hybrid_mppi/msg/LapTelemetry` | Best-effort bounded stream of observations/commands |
| `/mppi/lap_adapter/waypoints` | `hybrid_mppi/msg/WaypointCourse` | Reliable transient-local approved update request |
| `/mppi/lap_adapter/active_course` | `hybrid_mppi/msg/WaypointCourse` | Reliable transient-local controller activation acknowledgment |
| `/mppi/lap_adapter/proposal` | `visualization_msgs/msg/MarkerArray` | Pending proposal preview; existing topic |

`WaypointCourse.waypoints` is flat row-major **x,y,yaw,v**, identical column order
to `levine_real_smooth.csv`. Reshape to `(-1, 4)`. Header supplies route frame.
Session/revision/update IDs prevent stale requests from a previous controller
run from changing the route. Controller limits stay controller-owned. The active
message also retains original route and lateral-acceleration budgets for adapter
restart/reset. Waypoint updates are trusted local ROS commands, not an
authenticated security boundary.

Optional `lap_adapt_output_csv` writes the acknowledged active course atomically
with header `x,y,yaw,v`; empty string disables disk output. Set it in the car YAML,
for example `lap_adapt_output_csv: /home/nvidia/lap_courses/active.csv`.

## Activation and failure behavior

- With adaptation enabled, controller publishes stop until initial adapter speed
  profile is installed. Starting only `mppi_node.py` is no longer sufficient;
  use `car_launch.py` or start/configure both nodes explicitly.
- Services report **queued**, not synchronously activated. Verify matching update
  ID/revision on `active_course`. Adapter pauses recording until acknowledgment;
  unacknowledged updates retry once per second.
- Course changes invalidate completed/in-flight old-course MPPI snapshots.
  Commands stop while waiting for a new completed plan if no valid plan exists.
- Telemetry sequence gaps, nonmonotonic timestamps, or gaps exceeding
  `lap_adapt_max_sample_gap_s` discard the partial lap and restart collection.
  Missing data cannot silently count as a complete clean lap.
- Adapter failure after initial activation does not block control: controller
  continues using its last installed course and existing sensor/plan-age safety
  checks. This is not a watchdog for continued adaptation availability.
- Adapter restart restores active waypoints/budgets and original reset geometry
  from controller, but loses partial lap, pending proposals and rollback history.
- Heavy work is process-isolated, not hard-real-time isolated. CPU/memory
  contention and small ROS publication costs remain.

## Minimal ROS validation

Keep vehicle stationary with drive disabled or wheels lifted for all checks.

### 1. Build messages and executables

In the ROS workspace, with existing acados environment configured:

```bash
source /opt/ros/jazzy/setup.bash
cd ~/f1tenth_ws
colcon build --packages-select hybrid_mppi --symlink-install \
  --cmake-args -DMPPI_BUILD_ACADOS=ON -DACADOS_ROOT="$ACADOS_SOURCE_DIR"
source install/setup.bash
ros2 interface show hybrid_mppi/msg/WaypointCourse
ros2 interface show hybrid_mppi/msg/LapTelemetry
```

Messages are generated in `hybrid_mppi`; the old empty Python package is no
longer installed alongside them. Rebuild is required, not just restarting Python.

### 2. One ROS smoke test

From repository root, with the overlay sourced and the car Python environment:

```bash
~/car_jax_setup/.venv-jax/bin/python -m pytest -q \
  mppi/test/test_lap_adapter_ros.py
```

Expected: **1 passed**, not skipped. Test exchanges generated messages, installs
initial speed profile, requests reset and verifies both activation
acknowledgments. It uses a synthetic circle and does not launch the vehicle
controller or publish drive commands.

### 3. Stationary launch check

From repository root:

```bash
ros2 launch hybrid_mppi car_launch.py \
  config_file:="$PWD/config/car_config_lap_adapt.yaml" record:=false
```

In another sourced terminal:

```bash
ros2 node list
ros2 topic echo /mppi/lap_adapter/active_course --field revision \
  --once --qos-durability transient_local
ros2 service call /mppi/lap_adapter/reset std_srvs/srv/Trigger '{}'
ros2 topic echo /mppi/lap_adapter/active_course --field revision \
  --once --qos-durability transient_local
```

Expect `/mppi_node` and `/lap_adapter`, initial revision **1**, reset queued and
then revision **2** (allow callback processing before the final echo). Adapter
logs each activation. With sensors available, verify telemetry flows and timing
logs include `host.lap_telemetry`, with no lap projection/association in control
callback. Do not increase stale-plan limits to make this check pass.

Only after bench validation, conduct a controlled low-speed lap to check proposal
preview and manual apply. This refactor has no on-car timing or trajectory
validation yet.
