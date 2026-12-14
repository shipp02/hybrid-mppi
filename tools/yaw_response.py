"""Steering command to yaw rate: dead time, lag, understeer and a grip limit."""
from dataclasses import dataclass

import numpy as np

WB = 0.33


@dataclass(frozen=True)
class YawResponse:
    delay: float = 0.      # command to first response [s]
    gain: float = 1.       # low-speed yaw rate relative to v*tan(steer)/WB
    understeer: float = 0.  # effective wheelbase grows by understeer * v^2
    trim: float = 0.       # steering offset [rad]
    lag: float = 0.        # first-order time constant after the dead time [s]
    grip: float = np.inf   # largest lateral acceleration [m/s^2]

    def steady_yaw_rate(self, steer, speed):
        """Settled yaw rate for a wheel command at a speed; arrays or scalars."""
        rate = speed*self.gain*np.tan(steer + self.trim)/(WB + self.understeer*speed**2)
        limit = self.grip/np.maximum(np.abs(speed), 0.1)
        return np.clip(rate, -limit, limit)
