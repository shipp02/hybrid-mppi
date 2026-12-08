"""Checks for the sim-only command-history forecast; no native solver required."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from sim_kinematic_corridor import CommandPredictor, LEVER, PERIOD


def test_queue_replays_old_command_before_reversal():
    cfg = SimpleNamespace(WB=.33, STEERING_CURVATURE_GAIN=1.)
    predictor = CommandPredictor(cfg, 2*PERIOD)
    pose = np.array([LEVER, 0., 0., 2.])
    predictor.forecast(pose, [0., 0.], 0.)
    predictor.forecast(pose, [0., .2], PERIOD)
    result = predictor.forecast(pose, [0., -.2], 2*PERIOD)
    # Equal intervals at opposite steering cancel yaw, but not lateral motion.
    assert abs(result[2]) < 1e-12
    assert result[1] > 0
    assert 0 < result[0] <= 4*PERIOD


def test_zero_delay_transforms_pf_point_without_extrapolation():
    cfg = SimpleNamespace(WB=.33, STEERING_CURVATURE_GAIN=1.)
    pose = np.array([1., 2., np.pi/2, 2.])
    result = CommandPredictor(cfg, 0.).forecast(pose, [0., .3], 0.)
    np.testing.assert_allclose(result, [1., 2.-LEVER, np.pi/2, 2.])
