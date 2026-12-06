"""Controller settings; every field is also a ROS parameter (see car_config.yaml)."""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class MPPIConfig:
    NX: int = 4  # state [x, y, yaw, v]
    NU: int = 2  # input [accel, steering]
    T: int = 1024  # number of sampled control sequences
    H: int = 30  # horizon length
    DT: float = 0.050  # time step of the rollouts [s]
    PERIOD: float = 0.0  # time between control ticks [s]; 0 = DT. Shorter: fresher data per command

    # Sampling
    LAMBDA: float = 0.1  # temperature
    U_STD: tuple = (1.5, 0.15)  # std of the sampled inputs [a, delta]
    NOISE_RHO: float = 0.9  # correlation of the sampled noise from one step to the next
    COV_UPDATE: bool = True  # adapt the sampling std of each step
    U_STD_MIN: tuple = (0.3, 0.03)  # covariance update: floor of the std
    COV_ALPHA: float = 0.5  # covariance update: blend of the new std
    # Multi-modal sampling partition: exploit (warm-start), route-center prior, and
    # equal left/right escape priors with the remaining fraction (sample 0 = full braking).
    EXPLOIT_FRACTION: float = 0.50
    ROUTE_PRIOR_FRACTION: float = 0.20
    SIDE_BIAS_STEER: float = 0.25  # [rad] steering bias for left/right escape seeds
    MODE_SWITCH_MARGIN: float = 150.0  # cost margin required to switch committed passing side

    # Cost: squared error to the reference [lateral, yaw, speed]
    Q: tuple = (20.0, 20.0, 20.0)
    OBSTACLE_WEIGHT: float = 10.0  # scale of the blocked-cell penalty
    CLEARANCE_WEIGHT: float = 0.0  # cost of coming near obstacles/walls (inside distance_cap)
    STOP_MARGIN: float = 0.3  # brake to stop this far before an obstacle on the plan [m]

    # Vehicle
    WB: float = 0.333  # wheelbase [m]
    # Understeer [m per (m/s)^2]: the yaw rate is v tan(delta) / (WB + UNDERSTEER v^2).
    # 0 = kinematic bicycle. Measured from driving: the slope of
    # v tan(steering) / yaw rate over v^2, at steady steering.
    UNDERSTEER: float = 0.0
    # The measured pose is this far ahead of the rear axle [m] (the car's localization
    # reports the LiDAR). The model moves the rear axle; obstacles are checked at the pose.
    REAR_AXLE_TO_POSE: float = 0.0
    # Grip (car_lab grip test): the tyres hold MAX_LAT_ACCEL of lateral acceleration
    # [m/s^2]; steered harder, the front slides and the car runs wide. Rollouts turn no
    # tighter than that, and the speed a rollout is asked to hold is no higher than the
    # speed at which its own steering uses GRIP_MARGIN of the grip: a turn the car cannot
    # make at its speed is planned slower. inf = plain kinematic model.
    MAX_LAT_ACCEL: float = math.inf
    GRIP_MARGIN: float = 0.8
    # Race mode: drive as fast as the grip, the obstacles and MAX_SPEED allow, whatever
    # the waypoint speeds. The speed term pulls toward the lowest of MAX_SPEED, the speed
    # at which the rollout's own steering uses GRIP_MARGIN of the grip, and the same for
    # the route's curvature where the rollout is (so it brakes before corners), with the
    # same weight q_speed. Lateral and heading errors are taken to the nearest point of
    # the route, not to the reference point of the same time step, which a faster car
    # leaves behind.
    RACE_MODE: bool = False
    # Race mode only: each step also earns PROGRESS_WEIGHT x its speed along the route.
    # Alone (without the speed term) it stopped the car at small weights: random
    # steering costs more at speed, so the slow samples won the average.
    PROGRESS_WEIGHT: float = 0.0
    STEERING_DELAY_S: float = 0.0  # from pose stamp to the wheels turning [s]
    # Opponent car. The LiDAR sees of it only a small target at its rear axle
    # (opponent_tracker.py finds and follows it). The rollouts keep clear of its whole
    # body, placed where it will be at each step: it keeps its speed and its offset from
    # the route. The body around the target [m]:
    OPPONENT_AVOIDANCE: bool = False
    OPPONENT_FRONT: float = 0.45  # ahead of its rear axle
    OPPONENT_REAR: float = 0.12  # behind it
    OPPONENT_HALF_WIDTH: float = 0.15
    # Static /map EDT + 2D [x, y, vx, vy] dynamic obstacle tracker:
    DYNAMIC_OBSTACLES: bool = False
    TRACKER_VEL_UNCERTAINTY: float = 0.25  # [m/s per s] radius expansion for moving tracks
    TRACKER_MAX_RADIUS_GROWTH: float = 0.25  # [m] cap on uncertainty growth over horizon
    MIN_STEER: float = -0.35  # [rad]
    MAX_STEER: float = 0.35  # [rad]
    MIN_ACCEL: float = -2.5  # [m/s^2]
    MAX_ACCEL: float = 2.5  # [m/s^2]
    MIN_SPEED: float = 0.0  # [m/s]
    MAX_SPEED: float = 2.0  # [m/s]
    MAX_SPEED_LEAD: float = 1.0  # speed setpoint may exceed measured speed by this [m/s]

    @property
    def control_period(self):
        return self.PERIOD or self.DT

    @property
    def steering_delay_steps(self):
        return math.floor(self.STEERING_DELAY_S / self.DT + 0.5)

    def __post_init__(self):
        """Reject unusable settings before tracing any rollout."""
        if not 0.0 < self.EXPLOIT_FRACTION <= 1.0:
            raise ValueError('exploit_fraction must lie in (0, 1]')
        if not 0.0 <= self.ROUTE_PRIOR_FRACTION <= 1.0:
            raise ValueError('route_prior_fraction must lie in [0, 1]')
        if self.EXPLOIT_FRACTION + self.ROUTE_PRIOR_FRACTION > 1.0 + 1e-9:
            raise ValueError('exploit_fraction + route_prior_fraction must not exceed 1.0')
        if not math.isfinite(self.SIDE_BIAS_STEER) or self.SIDE_BIAS_STEER < 0.0:
            raise ValueError('side_bias_steer must be finite and nonnegative')
        if not math.isfinite(self.MODE_SWITCH_MARGIN) or self.MODE_SWITCH_MARGIN < 0.0:
            raise ValueError('mode_switch_margin must be finite and nonnegative')
        if not 0.0 <= self.PERIOD <= self.DT:
            raise ValueError('period must lie in [0, dt]: the plan is shifted by at most one step per tick')
        if self.H < 1 or self.T < 1:
            raise ValueError('horizon and num_samples must be positive')
        if not math.isfinite(self.MAX_SPEED_LEAD) or self.MAX_SPEED_LEAD <= 0:
            raise ValueError('max_speed_lead must be finite and positive')
        if not math.isfinite(self.CLEARANCE_WEIGHT) or self.CLEARANCE_WEIGHT < 0:
            raise ValueError('clearance_weight must be finite and nonnegative')
        if not math.isfinite(self.STOP_MARGIN) or self.STOP_MARGIN < 0:
            raise ValueError('stop_margin must be finite and nonnegative')
        if not math.isfinite(self.STEERING_DELAY_S) or self.STEERING_DELAY_S < 0:
            raise ValueError('steering_delay_s must be finite and nonnegative')
        for name in ('TRACKER_VEL_UNCERTAINTY', 'TRACKER_MAX_RADIUS_GROWTH'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f'{name.lower()} must be finite and nonnegative')
        for name in ('OPPONENT_FRONT', 'OPPONENT_REAR', 'OPPONENT_HALF_WIDTH'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name.lower()} must be finite and positive')
        if not math.isfinite(self.REAR_AXLE_TO_POSE) or self.REAR_AXLE_TO_POSE < 0:
            raise ValueError('rear_axle_to_pose must be finite and nonnegative')
        if not math.isfinite(self.PROGRESS_WEIGHT) or self.PROGRESS_WEIGHT < 0:
            raise ValueError('progress_weight must be finite and nonnegative')
        if not self.MAX_LAT_ACCEL > 0 or not 0 < self.GRIP_MARGIN <= 1:
            raise ValueError('need max_lat_accel > 0 and 0 < grip_margin <= 1')
        if not math.isfinite(self.UNDERSTEER) or self.UNDERSTEER < 0:
            raise ValueError('understeer must be finite and nonnegative')
        if math.isfinite(self.MAX_LAT_ACCEL) and (
                self.UNDERSTEER * self.GRIP_MARGIN * self.MAX_LAT_ACCEL
                >= math.tan(min(self.MAX_STEER, -self.MIN_STEER))):
            raise ValueError('understeer x grip leaves no steering: full lock would not reach grip_margin x max_lat_accel')
        if self.steering_delay_steps >= self.H:
            raise ValueError('steering delay must be shorter than the rollout horizon')
