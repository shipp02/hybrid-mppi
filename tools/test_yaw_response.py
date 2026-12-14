"""The fitted yaw response: recovered by the fit, and reproduced by the gym plant."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from yaw_response import YawResponse

CAR = YawResponse(delay=0.07, gain=1.15, understeer=0.028, trim=0.002, lag=0.07, grip=3.2)


def test_fit_recovers_a_known_response():
    fit_tool = pytest.importorskip('fit_yaw_response')
    t = np.arange(0., 60., fit_tool.DT)
    speed = 2. + 1.5*np.sin(0.21*t)
    steer = 0.3*np.sin(1.7*t)*np.sign(np.sin(0.4*t))
    run = {'t': t, 'speed': speed, 'steer': steer, 'scored': speed >= fit_tool.MIN_SPEED}
    run['rate'] = fit_tool.predict(run, CAR)

    model = fit_tool.fit([run])

    for name, value in vars(CAR).items():
        assert getattr(model, name) == pytest.approx(value, abs=0.006 if name != 'grip' else 0.05), name


@pytest.mark.parametrize('speed, steer', [(1.5, 0.3), (3., 0.1), (4., -0.3)])
def test_gym_plant_settles_at_the_fitted_yaw_rate(speed, steer):
    sweep = pytest.importorskip('gym_speed_sweep')
    cfg = SimpleNamespace(WB=0.33, MAX_SPEED=8., MIN_SPEED=0.)
    plant = sweep.FittedPlant(cfg, sweep.sim.ROOT.parent/'mppi-lab/levineAmazing.yaml', CAR, grip=None)
    plant.env.sim.agents[0].state[3] = speed
    for substep in range(120):  # 0.36 s: four time constants after the dead time, short of the wall
        plant.queue.append((substep*plant.substep, steer))
        assert not plant.step(substep*plant.substep, speed)

    _, yaw_rate = plant.observe()

    assert yaw_rate == pytest.approx(CAR.steady_yaw_rate(steer, plant.observe()[0][3]), rel=0.03)


def test_grip_override_replaces_the_fitted_limit():
    assert replace(CAR, grip=2.).steady_yaw_rate(0.35, 4.) == pytest.approx(0.5)
