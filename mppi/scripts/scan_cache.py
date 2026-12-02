"""Host-only LaserScan validation and acquisition bookkeeping."""
from dataclasses import dataclass

import numpy as np


def stamp_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


@dataclass(frozen=True)
class ScanObservation:
    ranges: np.ndarray
    angle_min: float
    angle_increment: float
    range_min: float
    range_max: float
    frame: str
    stamp: object
    pose: np.ndarray
    sequence: int

    @property
    def geometry(self):
        return (self.angle_min, self.angle_increment, len(self.ranges))


def validate_scan(message):
    """Reject malformed metadata before it can define static device geometry."""
    count = len(message.ranges)
    values = (message.angle_min, message.angle_max, message.angle_increment,
              message.range_min, message.range_max)
    if not np.isfinite(values).all() or count < 2 or not message.header.frame_id:
        raise ValueError('invalid LaserScan metadata')
    if message.range_min < 0 or message.range_max <= message.range_min or message.angle_increment <= 0:
        raise ValueError('invalid LaserScan bounds or angle increment')
    expected = message.angle_min + (count - 1) * message.angle_increment
    if not np.isclose(expected, message.angle_max, rtol=0, atol=max(1e-5, message.angle_increment * .01)):
        raise ValueError('LaserScan angular geometry does not match ranges length')


class ScanCache:
    """Latest-pose-at-arrival approximation, bounded by pose acquisition gap.

    No interpolation through localization jumps. Caller invalidates cache on pose
    source changes/jumps and resets acquisition bookkeeping on ROS clock reset.
    """
    def __init__(self):
        self.latest = None
        self.last_stamp_ns = None
        self.sequence = 0

    def invalidate(self, *, clock_reset=False):
        self.latest = None
        if clock_reset:
            self.last_stamp_ns = None

    def accept(self, message, pose, pose_stamp, max_pose_gap_s):
        validate_scan(message)
        acquisition = stamp_ns(message.header.stamp)
        if self.last_stamp_ns is not None and acquisition <= self.last_stamp_ns:
            return False
        if pose is None or pose_stamp is None or not np.isfinite(pose).all():
            raise ValueError('scan has no finite arrival-associated pose')
        if abs(acquisition - stamp_ns(pose_stamp)) * 1e-9 > max_pose_gap_s:
            raise ValueError('scan/arrival-pose acquisition gap too large')
        if self.sequence == np.iinfo(np.int32).max:
            raise ValueError('scan sequence exhausted; restart controller')
        self.sequence += 1
        self.latest = ScanObservation(
            np.asarray(message.ranges, np.float32).copy(), float(message.angle_min),
            float(message.angle_increment), float(message.range_min), float(message.range_max),
            message.header.frame_id, message.header.stamp, np.asarray(pose[:3], np.float32).copy(),
            self.sequence)
        self.last_stamp_ns = acquisition
        return True
