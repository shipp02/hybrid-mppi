"""Version 1 wire schema for /mppi/steering_observer (Float64MultiArray).

Timestamps use separate seconds/nanoseconds: epoch nanoseconds do not fit exactly
in float64. Unavailable measurements use NaN. States/covariance are post-update;
prediction, innovation and S describe the prior, before assimilating this sample.
"""
from enum import IntEnum


class Reason(IntEnum):
    ACCEPTED = 0
    DISABLED = 1
    RESET = 2
    DUPLICATE = 3
    STALE = 4
    NONFINITE = 5
    ACCEL_WINDOW = 6
    NO_STEERING_HISTORY = 7
    LOW_SPEED = 8
    GRIP = 9


VERSION = 1
TOPIC = '/mppi/steering_observer'
FIELDS = (
    'version', 'tick_sec', 'tick_nanosec', 'odom_sec', 'odom_nanosec',
    'enabled', 'reset', 'reason', 'speed', 'yaw_rate', 'odom_age_ms',
    'ax_obs', 'delta_applied', 'y', 'prediction', 'innovation', 'S',
    'b0', 'ba', 'P00', 'P01', 'P11', 'clamped_b0', 'clamped_ba',
)


def decode_sample(data):
    """Reject unknown schemas rather than silently misinterpreting array indices."""
    if len(data) != len(FIELDS) or data[0] != VERSION:
        raise ValueError(f'Unsupported steering diagnostic schema: length={len(data)}')
    return dict(zip(FIELDS, data))
