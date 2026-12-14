"""Checks for the sim-only command-history forecast; no native solver required."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from sim_kinematic_corridor import CommandPredictor, LEVER, PERIOD, align_plan, tracked_command
from controller_config import MPPIConfig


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


def test_tracked_command_tracks_the_planned_states():
    cfg = MPPIConfig(H=3)
    states = np.arange(16., dtype=float).reshape(4, 4)
    plan = (states, np.zeros((3, 2)), (np.zeros((4, 2)), np.ones(4)))
    tracker = Mock(cfg=cfg)
    tracker.solve.return_value = np.zeros((3, 2))
    tracked_command(tracker, (0, plan), 0, states[0], np.zeros(2), None)
    np.testing.assert_allclose(tracker.solve.call_args.kwargs['reference'], states)


def plan_along_x(cfg):
    states = np.zeros((cfg.H+1, 4))
    states[:, 0], states[:, 3] = np.arange(cfg.H+1)*.1, 2.
    controls = np.column_stack((np.arange(cfg.H), np.zeros(cfg.H)))
    return states, controls, (states[:, :2], np.ones(cfg.H+1))


@pytest.mark.parametrize('align, first_x', [
    ('elapsed', .1),   # one whole step of age, wherever the car is
    ('nearest', .27),  # interpolated to the car
    ('snap', .3),      # nearest planned point, unchanged
])
def test_alignment_modes_choose_where_the_plan_starts(align, first_x):
    cfg = MPPIConfig(H=6)
    car = np.array([.27, 0., 0., 2.])
    states, _, _ = align_plan(plan_along_x(cfg), 1.2*cfg.DT, car, cfg, align)
    np.testing.assert_allclose(states[0, 0], first_x)
