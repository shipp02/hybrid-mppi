"""Shared controller defaults for ROS execution and offline solver generation."""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class MPPIConfig:
    NX: int = 4  # derived from DYNAMICS: 4 kinematic, 8 dynamic states
    DYNAMICS: str = "kinematic"  # opt-in "dynamic"; direct MPPI only
    NU: int = 2  # length of input vector: u = [a, delta]
    T: int = 1024  # number of sampled control sequences
    H: int = 40  # horizon length
    DT: float = 0.050  # time step [s]
    INTEGRATOR: str = "rk4"  # "euler" or "rk4" (bonus)
    SAMPLING: str = "uniform"  # "clip", or bonus: "truncated" (normal) or "uniform"
    COV_UPDATE: bool = True  # bonus: adapt the sampling std of each step
    STEER_BIAS: float = 0.15  # left/right proposal steering pulse [rad]
    BIAS_DURATION: float = 0.3  # pulse duration, then resume nominal steering [s]
    EXPLORE_LAT_ACCEL: float = 0.0  # >0: cap steering exploration & bias by a_lat / v^2 [m/s^2]
    LAT_ACCEL_COST_REF_SPEED: float = 0.0  # >0: scale steering R/Rd costs by (v/v_ref)^2 [m/s]
    LAT_ACCEL_MAX: float = 2.5  # soft lateral-accel grip hinge threshold [m/s^2]
    LAT_ACCEL_HINGE_WEIGHT: float = 0.0  # >0: penalty weight on max(0, |a_lat| - LAT_ACCEL_MAX)^2
    REFERENCE: str = "quintic"  # "quintic" spline or "linear" waypoint interpolation
    # speed setpoint = v + a * lead; a P speed loop needs lead ~ 1/gain to realize a
    SPEED_LEAD_TIME: float = 0.05  # when accelerating
    BRAKE_LEAD_TIME: float = 0.05  # when braking (speed loops often brake harder)

    # ---------------------------------------------------
    # TODO: you may need to tune the following parameters
    LAMBDA: float = 0.1  # temperature
    U_STD: tuple = (1.5, 0.15)  # std of the sampled inputs [a, delta]
    NOISE_RHO: float = 0.9  # correlation of the sampled noise from one step to the next
    U_STD_MIN: tuple = (0.3, 0.03)  # covariance update: floor of the std
    COV_ALPHA: float = 0.5  # covariance update: blend of the new std
    # cost() weights the position error along the reference (lag) and across it (lateral)
    Q: tuple = (1.0, 20.0, 2.0, 1.0)  # state error cost [lag, lateral, yaw, v]
    Qf: tuple = (2.0, 40.0, 4.0, 1.0)
    TRACKING_DECAY: float = 1.0  # tracking weight of the last step relative to the first (linear)
    R: tuple = (0.01, 1.0)  # input cost [a, delta]
    Rd: tuple = (0.01, 1.0)  # input difference cost [a, delta]
    OBSTACLE_WEIGHT: float = 10.0  # scale of the blocked-cell penalty

    # Hybrid MPPI-MPC (MPPI-IPDDP, arXiv 2208.02439), tracker_reference:=corridor:
    # MPC smooths controls inside balls around MPPI, retaining MPPI speed targets.
    CORRIDOR_R_MAX: float = 0.5  # largest ball radius [m] (paper r_max)
    CORRIDOR_Q: float = 0.0  # optional MPC position regularizer toward ball centers
    CORRIDOR_YAW_WEIGHT: float = 0.0  # optional MPC yaw regularizer inside corridor
    CORRIDOR_STEER_WEIGHT: float = 0.0  # optional MPC steering regularizer inside corridor
    CORRIDOR_LATERAL_Q: float = 0.0  # optional cross-track-only ball regularizer (no longitudinal drag)
    # solver iterations per tick: the ball constraint has zero gradient at its center,
    # where the MPPI warm start puts the first linearization
    CORRIDOR_SQP_ITERS: int = 3
    # Independent MPC weights in corridor mode (do not reuse MPPI Q/Qf/R/Rd).
    CORRIDOR_SPEED_WEIGHT: float = 5.5
    CORRIDOR_ACCEL_RATE_WEIGHT: float = 0.01
    # MPC weight on steering change with a corridor; higher is gentler and more robust
    # to command delay
    CORRIDOR_STEER_RATE_WEIGHT: float = 10.0
    # Optional quadratic terminal XY pull toward MPPI's endpoint (Phase 2).
    CORRIDOR_TERMINAL_XY_WEIGHT: float = 0.0
    # Keep MPPI control-reference costs off by default; True restores baseline ablation.
    CORRIDOR_TRACK_CONTROLS: bool = False
    # Feed smoothed MPC controls back into MPPI warm start in synchronous mode.
    CORRIDOR_FEEDBACK: bool = True
    # Run MPPI on a background thread and solve MPC on fresh odometry up to MPC rate.
    CORRIDOR_ASYNC: bool = False
    CORRIDOR_MPC_RATE_HZ: float = 50.0
    CORRIDOR_MAX_SHIFT_STEPS: int = 10
    CORRIDOR_CONTINUOUS_ALIGN: bool = False
    CORRIDOR_REEVAL_RADII: bool = False
    CORRIDOR_FALLBACK_TICKS: int = 0
    COURSE_LAT_ACCEL_MAX: float = 0.0  # >0: optional tighter limit on GRIP_MARGIN * MAX_LAT_ACCEL
    # predict the measured state this far ahead [s] with the applied command, so plans
    # start where the car is when the new command lands (compute delay)
    DELAY_COMPENSATION: float = 0.0
    # ---------------------------------------------------

    WB: float = 0.33  # Wheelbase [m]
    UNDERSTEER: float = 0.0  # effective turning length = WB + UNDERSTEER * v^2
    MAX_LAT_ACCEL: float = math.inf  # yaw-rate grip cap [m/s^2]; inf disables it
    GRIP_MARGIN: float = 0.8  # fraction of lateral grip used for course speed planning
    POSE_FORWARD_OFFSET: float = 0.0  # >0: measured pose is this far ahead of rear axle [m]
    STEERING_CURVATURE_GAIN: float = 1.0  # Applied to tan(steering + offset) / WB in MPPI/MPC
    STEERING_DELAY_S: float = 0.0  # Steering dead time for direct kinematic MPPI
    STOP_STEER_RELEASE_SPEED: float = 0.1  # center stop steering only below this measured |v| [m/s]
    STEERING_OFFSET: float = 0.0  # kinematic: wheels point this much left of the command [rad]
    MIN_STEER: float = -0.35  # minimum steering angle [rad]
    MAX_STEER: float = 0.35  # maximum steering angle [rad]
    MIN_ACCEL: float = -3.0  # minimum acceleration [m/ss]
    MAX_ACCEL: float = 3.0  # maximum acceleration [m/ss]
    MIN_SPEED: float = 0.0  # minimum speed [m/s]
    MAX_SPEED: float = 2.0  # maximum speed [m/s]
    MAX_SPEED_LEAD: float = 1.0  # kinematic: setpoint may exceed measured speed by this [m/s]

    # Obstacles (kinematic)
    STOP_MARGIN: float = 0.3  # kinematic: brake to stop this far before an obstacle on the plan [m]
    CLEARANCE_WEIGHT: float = 0.0  # cost of coming near obstacles/walls (inside distance_cap)

    # Dynamic bicycle starting estimates, NOT identified real-car parameters.
    MASS: float = 3.5  # kg
    YAW_INERTIA: float = 0.05  # kg m^2
    FRONT_LENGTH: float = 0.16  # COM to front axle [m]; rear length = WB - this
    TIRE_MU: float = 0.8
    FRONT_STIFFNESS: float = 20.0  # axle cornering stiffness [N/rad]
    REAR_STIFFNESS: float = 20.0
    FRONT_DRIVE_FRACTION: float = 0.5  # longitudinal force split, not torque control
    SPEED_RESPONSE_TIME: float = 0.25  # closed-loop speed-setpoint response [s]
    MAX_STEER_RATE: float = 3.14  # command slew [rad/s]
    DYNAMIC_SUBSTEPS: int = 10  # small steps for tire/lateral dynamics
    BLEND_LOW_SPEED: float = 0.5  # kinematic below this forward speed [m/s]
    BLEND_HIGH_SPEED: float = 1.5  # dynamic above this speed [m/s]
    LATERAL_RESPONSE_TIME: float = 0.1  # low-speed lateral/yaw relaxation [s]
    MAX_SIDESLIP: float = 0.6  # bounded slip allowed, not a slip reward [rad]
    MAX_YAW_RATE: float = 5.0  # rad/s
    ENVELOPE_WEIGHT: float = 100.0
    DYNAMIC_FEASIBILITY_CHECK: bool = True  # enforce hard slip/yaw-rate/slew rejection

    @property
    def steering_delay_steps(self):
        return math.floor(self.STEERING_DELAY_S / self.DT + 0.5)

    def __post_init__(self):
        """Reject unusable settings before tracing any rollout."""
        if self.CORRIDOR_R_MAX <= 0 or self.CORRIDOR_SQP_ITERS < 1 or self.DELAY_COMPENSATION < 0:
            raise ValueError('corridor r_max and solver iterations must be positive, delay >= 0')
        nonnegative = (
            'CORRIDOR_Q', 'CORRIDOR_YAW_WEIGHT', 'CORRIDOR_STEER_WEIGHT', 'CORRIDOR_LATERAL_Q',
            'CORRIDOR_SPEED_WEIGHT', 'CORRIDOR_ACCEL_RATE_WEIGHT',
            'CORRIDOR_STEER_RATE_WEIGHT', 'CORRIDOR_TERMINAL_XY_WEIGHT',
        )
        if any(not math.isfinite(getattr(self, name)) or getattr(self, name) < 0
               for name in nonnegative):
            raise ValueError('corridor MPC weights must be finite and nonnegative')
        if not math.isfinite(self.CORRIDOR_MPC_RATE_HZ) or self.CORRIDOR_MPC_RATE_HZ <= 0:
            raise ValueError('corridor_mpc_rate_hz must be finite and positive')
        if not isinstance(self.CORRIDOR_MAX_SHIFT_STEPS, int) or self.CORRIDOR_MAX_SHIFT_STEPS < 0:
            raise ValueError('corridor_max_shift_steps must be a nonnegative integer')
        if not isinstance(self.CORRIDOR_FALLBACK_TICKS, int) or self.CORRIDOR_FALLBACK_TICKS < 0:
            raise ValueError('corridor_fallback_ticks must be a nonnegative integer')
        if not math.isfinite(self.COURSE_LAT_ACCEL_MAX) or self.COURSE_LAT_ACCEL_MAX < 0:
            raise ValueError('course_lat_accel_max must be finite and nonnegative')
        if not math.isfinite(self.UNDERSTEER) or self.UNDERSTEER < 0:
            raise ValueError('understeer must be finite and nonnegative')
        if not self.MAX_LAT_ACCEL > 0 or not 0 < self.GRIP_MARGIN <= 1:
            raise ValueError('need max_lat_accel > 0 and 0 < grip_margin <= 1')
        if self.UNDERSTEER and not math.isfinite(self.MAX_LAT_ACCEL):
            raise ValueError('understeer requires a finite max_lat_accel')
        if self.UNDERSTEER and (
                min(math.tan(self.MAX_STEER + self.STEERING_OFFSET),
                    -math.tan(self.MIN_STEER + self.STEERING_OFFSET))
                * self.STEERING_CURVATURE_GAIN
                <= self.UNDERSTEER * self.GRIP_MARGIN * self.MAX_LAT_ACCEL):
            raise ValueError('understeer x grip leaves no steering at the planning grip limit')
        if self.DYNAMICS not in ('kinematic', 'dynamic'):
            raise ValueError('dynamics must be kinematic or dynamic')
        if self.H < 1 or self.T < 1:
            raise ValueError('horizon and num_samples must be positive')
        if not math.isfinite(self.STEER_BIAS) or self.STEER_BIAS < 0:
            raise ValueError('steer_bias must be finite and nonnegative')
        if not math.isfinite(self.BIAS_DURATION) or self.BIAS_DURATION < 0:
            raise ValueError('bias_duration must be finite and nonnegative')
        if not math.isfinite(self.EXPLORE_LAT_ACCEL) or self.EXPLORE_LAT_ACCEL < 0:
            raise ValueError('explore_lat_accel must be finite and nonnegative')
        if not math.isfinite(self.LAT_ACCEL_COST_REF_SPEED) or self.LAT_ACCEL_COST_REF_SPEED < 0:
            raise ValueError('lat_accel_cost_ref_speed must be finite and nonnegative')
        if not math.isfinite(self.LAT_ACCEL_MAX) or self.LAT_ACCEL_MAX <= 0:
            raise ValueError('lat_accel_max must be finite and positive')
        if not math.isfinite(self.LAT_ACCEL_HINGE_WEIGHT) or self.LAT_ACCEL_HINGE_WEIGHT < 0:
            raise ValueError('lat_accel_hinge_weight must be finite and nonnegative')
        if not math.isfinite(self.MAX_SPEED_LEAD) or self.MAX_SPEED_LEAD <= 0:
            raise ValueError('max_speed_lead must be finite and positive')
        if not math.isfinite(self.CLEARANCE_WEIGHT) or self.CLEARANCE_WEIGHT < 0:
            raise ValueError('clearance_weight must be finite and nonnegative')
        if not math.isfinite(self.TRACKING_DECAY) or not 0 <= self.TRACKING_DECAY <= 1:
            raise ValueError('tracking_decay must lie in [0, 1]')
        if not math.isfinite(self.STOP_MARGIN) or self.STOP_MARGIN < 0:
            raise ValueError('stop_margin must be finite and nonnegative')
        if not math.isfinite(self.POSE_FORWARD_OFFSET) or self.POSE_FORWARD_OFFSET < 0:
            raise ValueError('pose_forward_offset must be finite and nonnegative')
        if not math.isfinite(self.STEERING_CURVATURE_GAIN) or self.STEERING_CURVATURE_GAIN <= 0:
            raise ValueError('steering_curvature_gain must be finite and positive')
        if not math.isfinite(self.STEERING_OFFSET) or abs(self.STEERING_OFFSET) > 0.1:
            raise ValueError('steering_offset must be finite and within 0.1 rad')
        if self.STEERING_OFFSET and self.DYNAMICS != 'kinematic':
            raise ValueError('steering_offset requires kinematic MPPI')
        if self.STEERING_CURVATURE_GAIN != 1.0 and self.DYNAMICS != 'kinematic':
            raise ValueError('steering_curvature_gain requires kinematic MPPI')
        if not math.isfinite(self.STOP_STEER_RELEASE_SPEED) or self.STOP_STEER_RELEASE_SPEED < 0:
            raise ValueError('stop_steer_release_speed must be finite and nonnegative')
        if not math.isfinite(self.STEERING_DELAY_S) or self.STEERING_DELAY_S < 0:
            raise ValueError('steering_delay_s must be finite and nonnegative')
        if self.STEERING_DELAY_S:
            if self.DYNAMICS != 'kinematic':
                raise ValueError('steering_delay_s requires kinematic MPPI')
            if self.STEERING_DELAY_S >= self.H * self.DT or self.steering_delay_steps >= self.H:
                raise ValueError('steering delay must be shorter than the rollout horizon')
        if self.REFERENCE not in ('quintic', 'linear'):
            raise ValueError('reference must be quintic or linear')
        if not isinstance(self.DYNAMIC_FEASIBILITY_CHECK, bool):
            raise ValueError('dynamic_feasibility_check must be a boolean')
        object.__setattr__(self, 'NX', 8 if self.DYNAMICS == 'dynamic' else 4)
        if self.DYNAMICS == 'kinematic':
            return
        positive = ('MASS', 'YAW_INERTIA', 'WB', 'TIRE_MU', 'FRONT_STIFFNESS',
                    'REAR_STIFFNESS', 'SPEED_RESPONSE_TIME', 'MAX_STEER_RATE',
                    'BLEND_LOW_SPEED', 'LATERAL_RESPONSE_TIME', 'MAX_SIDESLIP',
                    'MAX_YAW_RATE', 'DT', 'MAX_SPEED')
        if any(not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0
               for name in positive):
            raise ValueError('dynamic model scales must be finite and positive')
        if not math.isfinite(self.ENVELOPE_WEIGHT) or self.ENVELOPE_WEIGHT < 0:
            raise ValueError('envelope_weight must be finite and nonnegative')
        if not 0 < self.FRONT_LENGTH < self.WB:
            raise ValueError('front_length must lie between zero and wheelbase')
        if not 0 <= self.FRONT_DRIVE_FRACTION <= 1:
            raise ValueError('front_drive_fraction must lie in [0, 1]')
        if not math.isfinite(self.BLEND_HIGH_SPEED) or self.BLEND_HIGH_SPEED <= self.BLEND_LOW_SPEED:
            raise ValueError('blend_high_speed must exceed blend_low_speed')
        if not isinstance(self.DYNAMIC_SUBSTEPS, int) or self.DYNAMIC_SUBSTEPS < 1:
            raise ValueError('dynamic_substeps must be a positive integer')
        if (self.MIN_SPEED != 0 or not math.isfinite(self.MIN_ACCEL)
                or not math.isfinite(self.MAX_ACCEL) or not self.MIN_ACCEL < 0 < self.MAX_ACCEL):
            raise ValueError('dynamic model requires forward-only speed and signed acceleration')
        if not -math.pi / 2 < self.MIN_STEER < 0 < self.MAX_STEER < math.pi / 2:
            raise ValueError('dynamic steering bounds must straddle zero inside (-pi/2, pi/2)')
        if self.H < 1 or self.T < 1:
            raise ValueError('dynamic horizon and sample count must be positive')
