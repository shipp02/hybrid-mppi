"""Car config loading and LiDAR geometry shared by the simulation tools."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'mppi' / 'test'))
from test_control_step import controller as c  # noqa: E402  (controller code without ROS)

BEAM_ANGLES = np.linspace(-2.3562, 2.3557, 811)   # SICK TiM5xx on the car


def load_config(path):
    """MPPIConfig and obstacle inflation from a car_config.yaml."""
    params = yaml.safe_load(Path(path).read_text())['mppi_node']['ros__parameters']
    values = {}
    for field in c.tunable_config_fields():
        name = c.config_parameter_name(field.name)
        if name in params:
            values[field.name] = c.config_value(name, field.default, params[name])
    # The simulated car is the controller's own model, so the measured curvature gain
    # of the real steering does not apply; the steering delay is simulated.
    values.update(STEERING_CURVATURE_GAIN=1.0)
    cfg = replace(c.MPPIConfig(), **values)
    return cfg, float(params.get('obstacle_inflation', 0.22)), float(params.get('clearance_range', 0.25))
