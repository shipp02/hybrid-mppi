# Lap proposal preview

When lap adaptation is enabled, pending proposals are published at 1 Hz on:

```text
/mppi/lap_adapter/proposal   visualization_msgs/msg/MarkerArray
```

The preview never applies a proposal or changes controller state. It is built by
a host-side timer, not inside the control tick. Geometry/text is rebuilt only when
the pending proposal or active course changes.

## View in Foxglove or RViz

- Foxglove: import `tools/foxglove/mppi_car_layout.json`; proposal topic is enabled
  in the map panel.
- RViz: add a **MarkerArray** display for `/mppi/lap_adapter/proposal`, fixed frame
  matching `path_frame` (normally `map`). Use reliable, transient-local QoS if
  available. Periodic publication also serves subscribers using volatile QoS.

Marker namespaces:

| Namespace | Meaning |
| --- | --- |
| `active` | Wide blue line: currently applied course. |
| `proposed` | Thin raised line: proposed geometry, colored by target-speed change at each waypoint. Green = faster, red = slower, gray = unchanged. Color saturates at ±0.5 m/s. |
| `values` | Up to 12 labels distributed around route, showing current → proposed speed [m/s] and lateral-acceleration budget [m/s²]. Largest change within each waypoint sector gets its label. |
| `summary` | Pending lap number, current/proposed speed ranges, min/max speed and lateral-acceleration changes, and approval reminder. |

For speed-only adaptation, both lines follow the same geometry; blue border and
colored overlay distinguish them. Hide individual namespaces if labels obscure
the track. Gray speed changes can still have nonzero lateral-acceleration changes
when the speed cap or longitudinal acceleration limits mask them; inspect labels
and summary.

## Approve or discard

```bash
ros2 service call /mppi/lap_adapter/apply_update std_srvs/srv/Trigger
ros2 service call /mppi/lap_adapter/rollback std_srvs/srv/Trigger
ros2 service call /mppi/lap_adapter/reset std_srvs/srv/Trigger
```

The preview clears on the next timer tick (within roughly one second, subject to
executor load) after apply, rollback, or reset. Automatic updates consume pending
proposals immediately, so this display is intended for manual approval mode:

```yaml
lap_adapt_auto_update: false
```

`car_launch.py` records this topic in new bags. Older bags cannot show proposals
that were never published. Rebuild/install the package once to install the new
visualization module, then restart controller and recorder.

## Validation

```bash
../../venv/bin/python -m pytest \
  mppi/test/test_lap_proposal_visualization.py \
  mppi/test/test_lap_adapter.py mppi/test/test_corridor.py \
  mppi/test/test_config_parameters.py -q
```

53 tests and 3 subtests passed. Tests cover closed geometry, speed-change colors,
current/proposed numeric labels, distributed label selection, clearing all marker
IDs, timer refresh/cache behavior, and proposal replacement. ROS message types
are substituted in visualization unit tests; live RViz/Foxglove rendering and
on-car overhead have not been validated.
