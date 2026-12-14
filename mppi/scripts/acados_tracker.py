"""Host-side bicycle tracker. Optional dependencies load only when enabled."""
from pathlib import Path

import numpy as np
from plan_alignment import align_yaw, clamp_corridor_tail
from stage_profiler import StageProfiler


def _yaw_rate(ca, speed, steer, gain, offset, wheelbase, understeer):
    """MPPI's calibrated yaw rate; its grip clip is a constraint here instead."""
    return speed * ca.tan(steer + offset) * gain / (wheelbase + understeer * speed ** 2)


def _bicycle_step(ca, x, u, cfg, parameters=None):
    """Match MPPI's calibrated, bounded-acceleration kinematic integration.

    Acceleration is limited once at the step's initial speed, before Euler/RK4.
    The map is piecewise smooth at saturation; speed bounds remain OCP constraints.
    """
    if parameters is None:
        speed_min, speed_max = cfg.MIN_SPEED, cfg.MAX_SPEED
        curvature_gain, steering_offset = cfg.STEERING_CURVATURE_GAIN, cfg.STEERING_OFFSET
        accel_min, accel_max, wheelbase = cfg.MIN_ACCEL, cfg.MAX_ACCEL, cfg.WB
        understeer = cfg.UNDERSTEER
    else:
        speed_min, speed_max = parameters[0], parameters[1]
        curvature_gain, steering_offset = parameters[2], parameters[3]
        accel_min, accel_max, wheelbase = parameters[4], parameters[5], parameters[6]
        understeer = parameters[7]
    lower = ca.fmin(accel_max, (speed_min - x[3]) / cfg.DT)
    upper = ca.fmax(accel_min, (speed_max - x[3]) / cfg.DT)
    accel = ca.fmin(ca.fmax(u[0], accel_min), accel_max)
    accel = ca.fmin(ca.fmax(accel, lower), upper)

    def flow(state):
        return ca.vertcat(state[3] * ca.cos(state[2]),
                          state[3] * ca.sin(state[2]),
                          _yaw_rate(ca, state[3], u[1], curvature_gain, steering_offset,
                                    wheelbase, understeer), accel)

    k1 = flow(x)
    if cfg.INTEGRATOR == 'euler':
        return x + cfg.DT * k1
    k2 = flow(x + cfg.DT * k1 / 2)
    k3 = flow(x + cfg.DT * k2 / 2)
    k4 = flow(x + cfg.DT * k3)
    return x + cfg.DT * (k1 + 2 * k2 + 2 * k3 + k4) / 6


# NONLINEAR_LS weights. Stage y = [x, y, yaw, v | a, delta | da, ddelta | x-cx, y-cy];
# the corridor-center terms are weighted only in corridor mode (eq. 29's Q).
STAGE_WEIGHTS = (13.5, 13.5, 13.0, 5.5, 0.01, 1.0, 0.01, 10.0, 0.0, 0.0)
TERMINAL_WEIGHTS = (13.5, 13.5, 13.0, 5.5, 0.0, 0.0)
# Inactive corridor: a 10 m ball around the warm start keeps (x-cx)^2+(y-cy)^2-r^2
# near -100, inside a moderate lower bound (huge bounds wreck HPIPM's scaling)
INACTIVE_RADIUS = 10.0
CORRIDOR_LOWER = -150.0  # lower bound of (x-cx)^2 + (y-cy)^2 - r^2
CORRIDOR_SLACK = (1e2, 1e4)  # L1 and L2 penalty on corridor violation
GRIP_SLACK = (1e2, 1e4)  # L1 and L2 penalty on exceeding MAX_LAT_ACCEL [m/s^2]
GRIP_UNLIMITED = 200.0  # bound standing in for an infinite MAX_LAT_ACCEL [m/s^2]


def grip_limit(cfg):
    """Lateral acceleration bound; finite, because huge bounds wreck HPIPM's scaling."""
    return min(cfg.MAX_LAT_ACCEL, GRIP_UNLIMITED)


def dynamics_parameters(cfg):
    """Runtime model values in the generated solver's parameter order."""
    return np.array([cfg.MIN_SPEED, cfg.MAX_SPEED,
                     cfg.STEERING_CURVATURE_GAIN, cfg.STEERING_OFFSET,
                     cfg.MIN_ACCEL, cfg.MAX_ACCEL, cfg.WB, cfg.UNDERSTEER])


def build_ocp(cfg, max_steer_rate, export_directory):
    """Generate discrete nonlinear OCP; acados differentiates it online for RTI."""
    import casadi as ca
    from acados_template import AcadosModel, AcadosOcp

    model = AcadosModel()
    model.name = 'mppi_bicycle_tracker'
    model.x = ca.SX.sym('x', 6)  # [x, y, yaw, v, prev_a, prev_cmd]
    model.u = ca.SX.sym('u', 2)
    model.p = ca.SX.sym('p', 11)  # [cx, cy, radius, dynamics_parameters]
    model.disc_dyn_expr = ca.vertcat(
        _bicycle_step(ca, model.x[:4], model.u, cfg, model.p[3:11]), model.u)
    speed = model.x[3]
    lat_accel = speed * _yaw_rate(ca, speed, model.u[1], model.p[5], model.p[6],
                                  model.p[9], model.p[10])

    offset = model.x[:2] - model.p[:2]
    ball = ca.sumsqr(offset) - model.p[2] ** 2
    model.cost_y_expr = ca.vertcat(model.x[:4], model.u, model.u - model.x[4:6], offset)
    model.cost_y_expr_e = ca.vertcat(model.x[:4], offset)
    # Stage 0 bounds only grip: its command is the one sent, and may jump from the last one.
    model.con_h_expr_0 = lat_accel
    model.con_h_expr = ca.vertcat(model.u[1] - model.x[5], ball, lat_accel)
    model.con_h_expr_e = ball

    ocp = AcadosOcp()
    ocp.model = model
    ocp.solver_options.N_horizon = cfg.H
    ocp.solver_options.tf = cfg.H * cfg.DT
    ocp.solver_options.integrator_type = 'DISCRETE'
    ocp.solver_options.nlp_solver_type = 'SQP_RTI'
    ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
    ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
    ocp.solver_options.qp_solver_cond_N = min(cfg.H, 10)
    ocp.cost.cost_type = 'NONLINEAR_LS'
    ocp.cost.cost_type_e = 'NONLINEAR_LS'
    # State order everywhere: [x, y, yaw, v]. Position weights are world-frame.
    ocp.cost.W = np.diag(STAGE_WEIGHTS)
    ocp.cost.W_e = np.diag(TERMINAL_WEIGHTS)
    ocp.cost.yref = np.zeros(len(STAGE_WEIGHTS))
    ocp.cost.yref_e = np.zeros(len(TERMINAL_WEIGHTS))
    ocp.parameter_values = np.r_[0.0, 0.0, INACTIVE_RADIUS, dynamics_parameters(cfg)]
    ocp.constraints.x0 = np.zeros(6)
    ocp.constraints.idxbu = np.array([0, 1])
    ocp.constraints.lbu = np.array([cfg.MIN_ACCEL, cfg.MIN_STEER])
    ocp.constraints.ubu = np.array([cfg.MAX_ACCEL, cfg.MAX_STEER])
    ocp.constraints.idxbx = np.array([3])
    ocp.constraints.lbx = np.array([cfg.MIN_SPEED])
    ocp.constraints.ubx = np.array([cfg.MAX_SPEED])
    ocp.constraints.idxbx_e = np.array([3])
    ocp.constraints.lbx_e = np.array([cfg.MIN_SPEED])
    ocp.constraints.ubx_e = np.array([cfg.MAX_SPEED])
    slew = max_steer_rate * cfg.DT
    grip = grip_limit(cfg)
    ocp.constraints.lh_0 = np.array([-grip])
    ocp.constraints.uh_0 = np.array([grip])
    ocp.constraints.lh = np.array([-slew, CORRIDOR_LOWER, -grip])
    ocp.constraints.uh = np.array([slew, 0.0, grip])
    ocp.constraints.lh_e = np.array([CORRIDOR_LOWER])
    ocp.constraints.uh_e = np.array([0.0])
    # Soft corridor and grip: hard ones can make the real-time QP infeasible
    ocp.constraints.idxsh_0 = np.array([0])
    ocp.constraints.idxsh = np.array([1, 2])
    ocp.constraints.idxsh_e = np.array([0])
    for suffix, slacks in (('_0', (GRIP_SLACK,)), ('', (CORRIDOR_SLACK, GRIP_SLACK)),
                           ('_e', (CORRIDOR_SLACK,))):
        l1, l2 = np.array(slacks).T
        for name, value in (('zl', l1), ('zu', l1), ('Zl', l2), ('Zu', l2)):
            setattr(ocp.cost, name + suffix, value)
    ocp.code_export_directory = str(Path(export_directory).resolve())
    return ocp


def prepare_reference(x0, states, controls, previous_control, cfg, reference):
    """Validate MPPI payload; return iterate and tracking targets with aligned yaw.

    The MPPI nominal seeds the RTI iterate. Targets are the reference (MPPI nominal
    in corridor mode), with yaw aligned to the measured state.
    """
    x0 = np.asarray(x0, dtype=float)
    states = np.array(states, dtype=float, copy=True)
    controls = np.asarray(controls, dtype=float)
    previous_control = np.asarray(previous_control, dtype=float)
    targets = np.array(reference, dtype=float)
    if (x0.shape != (4,) or states.shape != (cfg.H + 1, 4)
            or targets.shape != (cfg.H + 1, 4)
            or controls.shape != (cfg.H, 2) or previous_control.shape != (2,)):
        raise ValueError('Invalid tracker state/control horizon dimensions')
    if not all(np.isfinite(value).all()
               for value in (x0, states, targets, controls, previous_control)):
        raise ValueError('Non-finite tracker input')
    states = align_yaw(states, x0[2])
    targets = align_yaw(targets, x0[2])
    augmented = np.column_stack((states, np.vstack((previous_control, controls))))
    initial = np.concatenate((x0, previous_control))
    augmented[0] = initial
    return initial, augmented, controls, targets


class AcadosTracker:
    """RTI iterations, relinearized at fresh MPPI nominal on each control tick."""

    profiler = StageProfiler()  # disabled unless the host attaches its profiler

    def __init__(self, cfg, *, max_steer_rate=np.pi, export_directory=None,
                 generate=True):
        try:
            from acados_template import AcadosOcpSolver
        except ImportError as exc:
            raise RuntimeError(
                'acados tracker requires built acados, acados_template and casadi; '
                'see docs/acados-tracker.md') from exc
        if cfg.H < 1 or cfg.DT <= 0 or max_steer_rate <= 0:
            raise ValueError('Tracker horizon, timestep and steering rate must be positive')
        self.cfg = cfg
        self.max_steer_rate = max_steer_rate
        default_directory = Path(__file__).resolve().parents[3] / 'acados_generated' / 'tracker'
        directory = Path(export_directory or default_directory).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        if generate:
            ocp = build_ocp(cfg, max_steer_rate, directory)
            self.solver = AcadosOcpSolver(ocp, json_file=str(directory / 'acados_ocp.json'))
        else:
            ocp = self._load_formulation(directory)
            self.solver = AcadosOcpSolver(
                ocp, generate=False, build=False, check_reuse_possible=False)
        self._load_static_limits()
        self._speed_bound_steps = np.arange(1, cfg.H + 1) * cfg.DT
        self._speed_bounds = None
        self._corridor_weights_active = None

    def _load_formulation(self, directory):
        """Check compiled structure/dynamics; numerical limits load at runtime."""
        import os
        from acados_template import AcadosOcp

        ocp = AcadosOcp.from_json(str(directory / 'acados_ocp.json'))
        expected = build_ocp(self.cfg, self.max_steer_rate, directory)
        if (ocp.solver_options.N_horizon != self.cfg.H
                or not np.isclose(ocp.solver_options.tf, self.cfg.H * self.cfg.DT)
                or ocp.model.x.numel() != 6 or ocp.model.u.numel() != 2
                or ocp.model.p.numel() != 11):
            raise ValueError('Prebuilt solver horizon, timestep or dimensions do not match')
        # Compare discrete dynamics at turns and speed saturation boundaries.
        import casadi as ca
        loaded_step = ca.Function('loaded_step', [ocp.model.x, ocp.model.u, ocp.model.p],
                                  [ocp.model.disc_dyn_expr])
        expected_step = ca.Function(
            'expected_step', [expected.model.x, expected.model.u, expected.model.p],
            [expected.model.disc_dyn_expr])
        probes = ((0., 0., 0., 0.4), (0.3, 2., 0.1, 0.4),
                  (-0.7, 4., -0.2, 0.4),
                  (0.2, self.cfg.MAX_SPEED, 0.1, self.cfg.MAX_ACCEL),
                  (-0.2, self.cfg.MIN_SPEED, -0.1, self.cfg.MIN_ACCEL))
        for yaw, speed, steer, accel in probes:
            state = [0., 0., yaw, speed, 0., 0.]
            control = [accel, steer]
            if not np.allclose(loaded_step(state, control, expected.parameter_values),
                               expected_step(state, control, expected.parameter_values),
                               rtol=1e-10, atol=1e-12):
                raise ValueError('Prebuilt bicycle dynamics do not match runtime configuration')
        acados_root = Path(os.environ['ACADOS_SOURCE_DIR']).resolve()
        ocp.code_gen_options.code_export_directory = str(directory)
        ocp.code_gen_options.acados_include_path = str(acados_root / 'include')
        ocp.code_gen_options.acados_lib_path = str(acados_root / 'lib')
        return ocp

    def _load_reference(self, initial, nominal, controls, targets):
        """Set RTI iterate, tracking targets and measured initial state."""
        self.solver.set_flat('x', nominal.ravel())
        self.solver.set_flat('u', controls.ravel())
        self._load_tracking_targets(controls, targets)
        self.solver.set(0, 'lbx', initial)
        self.solver.set(0, 'ubx', initial)
        self._load_speed_bounds(initial[3])

    def _load_tracking_targets(self, controls, targets):
        """Pack the stage and terminal nonlinear least-squares references."""
        stage_refs = np.column_stack((targets[:-1], controls, np.zeros((self.cfg.H, 4))))
        for stage, target in enumerate(stage_refs):
            self.solver.set(stage, 'yref', target)
        self.solver.set(self.cfg.H, 'yref', np.r_[targets[-1], 0., 0.])

    def _load_static_limits(self):
        """Override generated constraints that are fixed for this tracker instance."""
        lower_u = np.array([self.cfg.MIN_ACCEL, self.cfg.MIN_STEER])
        upper_u = np.array([self.cfg.MAX_ACCEL, self.cfg.MAX_STEER])
        slew = self.max_steer_rate * self.cfg.DT
        grip = grip_limit(self.cfg)
        lower_h = np.array([-slew, CORRIDOR_LOWER, -grip])
        upper_h = np.array([slew, 0., grip])
        self.solver.constraints_set(0, 'lh', lower_h[2:])
        self.solver.constraints_set(0, 'uh', upper_h[2:])
        for stage in range(self.cfg.H):
            self.solver.constraints_set(stage, 'lbu', lower_u)
            self.solver.constraints_set(stage, 'ubu', upper_u)
        for stage in range(1, self.cfg.H):
            self.solver.constraints_set(stage, 'lh', lower_h)
            self.solver.constraints_set(stage, 'uh', upper_h)
        self.solver.constraints_set(self.cfg.H, 'lh', lower_h[1:2])
        self.solver.constraints_set(self.cfg.H, 'uh', upper_h[1:2])

    def _load_speed_bounds(self, initial_speed):
        """Update changed bounds; allow bounded recovery from out-of-range odometry."""
        lower = np.minimum(self.cfg.MIN_SPEED,
                           initial_speed + self._speed_bound_steps * self.cfg.MAX_ACCEL)
        upper = np.maximum(self.cfg.MAX_SPEED,
                           initial_speed + self._speed_bound_steps * self.cfg.MIN_ACCEL)
        previous = self._speed_bounds
        self._speed_bounds = None
        for index, (field, bounds) in enumerate((('lbx', lower), ('ubx', upper))):
            changed = range(self.cfg.H) if previous is None else np.flatnonzero(
                bounds != previous[index])
            for i in changed:
                self.solver.set(int(i) + 1, field, bounds[i:i + 1])
        self._speed_bounds = lower, upper

    def _load_corridor(self, corridor, nominal):
        """Load the moving balls and update weights only when tracker mode changes."""
        self._load_ball_parameters(corridor, nominal)
        self._load_corridor_weights(corridor is not None)

    def _load_ball_parameters(self, corridor, nominal):
        if corridor is None:
            balls = np.column_stack((nominal[:, :2], np.full(self.cfg.H + 1, INACTIVE_RADIUS)))
        else:
            centers, radii = (np.asarray(value, dtype=float) for value in corridor)
            if centers.shape != (self.cfg.H + 1, 2) or radii.shape != (self.cfg.H + 1,):
                raise ValueError('Invalid corridor horizon dimensions')
            if not (np.isfinite(centers).all() and np.isfinite(radii).all()):
                raise ValueError('Non-finite corridor')
            if np.any(radii <= 0.0):
                raise ValueError('Invalid corridor: radii must be positive')
            balls = np.column_stack((centers, radii))
        parameters = np.empty((self.cfg.H + 1, 11))
        parameters[:, :3] = balls
        parameters[:, 3:] = dynamics_parameters(self.cfg)
        self.solver.set_flat('p', parameters.ravel())

    def _load_corridor_weights(self, active):
        if self._corridor_weights_active == active:
            return
        self._corridor_weights_active = None
        offset_weight = self.cfg.CORRIDOR_Q if active else 0.0
        stage = np.array(STAGE_WEIGHTS[:-2])
        terminal = np.array(TERMINAL_WEIGHTS[:-2])
        if active:
            # MPPI owns path selection; MPC smooths controls within its corridor.
            stage[:2] = 0.0
            stage[2] = self.cfg.CORRIDOR_YAW_WEIGHT
            stage[3] = self.cfg.CORRIDOR_SPEED_WEIGHT
            if not self.cfg.CORRIDOR_TRACK_CONTROLS:
                stage[4] = 0.0
                stage[5] = self.cfg.CORRIDOR_STEER_WEIGHT
            stage[6] = self.cfg.CORRIDOR_ACCEL_RATE_WEIGHT
            stage[7] = self.cfg.CORRIDOR_STEER_RATE_WEIGHT
            terminal[0:2] = self.cfg.CORRIDOR_TERMINAL_XY_WEIGHT
            terminal[2] = self.cfg.CORRIDOR_YAW_WEIGHT
            terminal[3] = self.cfg.CORRIDOR_SPEED_WEIGHT
        stage_w = np.diag(np.r_[stage, offset_weight, offset_weight])
        terminal_w = np.diag(np.r_[terminal, offset_weight, offset_weight])
        for stage_index in range(self.cfg.H):
            self.solver.cost_set(stage_index, 'W', stage_w)
        self.solver.cost_set(self.cfg.H, 'W', terminal_w)
        self._corridor_weights_active = active

    def planned_lateral_accel(self):
        """Lateral acceleration of the last solution at each controlled step [m/s^2]."""
        states = self.solver.get_flat('x').reshape(self.cfg.H + 1, -1)[:-1]
        steer = self.solver.get_flat('u').reshape(self.cfg.H, 2)[:, 1]
        speed = states[:, 3]
        return (speed ** 2 * np.tan(steer + self.cfg.STEERING_OFFSET)
                * self.cfg.STEERING_CURVATURE_GAIN / (self.cfg.WB + self.cfg.UNDERSTEER * speed ** 2))

    def _read_controls(self):
        """Reject unusable RTI output rather than retaining last drive command."""
        controls = self.solver.get_flat('u').reshape(self.cfg.H, 2)
        lower = np.array([self.cfg.MIN_ACCEL, self.cfg.MIN_STEER])
        upper = np.array([self.cfg.MAX_ACCEL, self.cfg.MAX_STEER])
        if (not np.isfinite(controls).all() or np.any(controls < lower - 1e-5)
                or np.any(controls > upper + 1e-5)):
            raise RuntimeError('acados returned invalid or out-of-bounds controls')
        self._validate_steering_slew(controls)
        return np.clip(controls, lower, upper)

    def _validate_steering_slew(self, controls):
        """Check slew between planned steps; the first step is unconstrained."""
        allowed = self.max_steer_rate * self.cfg.DT
        violations = np.flatnonzero(np.abs(np.diff(controls[:, 1])) > allowed + 1e-5)
        if len(violations):
            stage = int(violations[0]) + 1
            previous, steering = controls[stage - 1:stage + 1, 1]
            raise RuntimeError(
                f'acados steering slew limit violated: stage={stage}, '
                f'previous_steer={previous:.6f} rad, steer={steering:.6f} rad, '
                f'allowed_delta={allowed:.6f} rad')

    def solve(self, x0, states, controls, previous_control, reference, corridor=None):
        """RTI from the MPPI warm start. corridor = (centers (H+1, 2), radii (H+1,)) or None.

        With a corridor, CORRIDOR_SQP_ITERS iterations: the first linearizes the
        ball at its center (zero gradient), the next ones enforce it.
        """
        if corridor is not None:
            corridor, _ = clamp_corridor_tail(corridor)
        with self.profiler.measure('mpc.prepare_reference'):
            initial, nominal, controls, targets = prepare_reference(
                x0, states, controls, previous_control, self.cfg, reference)
        with self.profiler.measure('mpc.load_reference_and_limits'):
            self._load_reference(initial, nominal, controls, targets)
        with self.profiler.measure('mpc.load_corridor_parameters_weights'):
            self._load_corridor(corridor, nominal)
        with self.profiler.measure('mpc.solve_total'):
            self._solve_iterations(1 if corridor is None else self.cfg.CORRIDOR_SQP_ITERS)
        with self.profiler.measure('mpc.read_controls'):
            return self._read_controls()

    def _solve_iterations(self, count):
        """Time each RTI call; accumulate native stats across all calls this tick."""
        native = dict.fromkeys(('time_tot', 'time_qp', 'time_lin'), 0.0)
        try:
            for iteration in range(count):
                with self.profiler.measure(f'mpc.solve_{iteration + 1}'):
                    status = self.solver.solve()
                if self.profiler.enabled:
                    with self.profiler.measure('mpc.read_native_stats'):
                        self._accumulate_native_timings(native)
                if status != 0:
                    raise RuntimeError(f'acados solve failed: status {status}')
        finally:
            if self.profiler.enabled:
                for name, seconds in native.items():
                    if seconds is not None:
                        self.profiler.record(f'mpc.native_{name}_sum', seconds)

    def _accumulate_native_timings(self, totals):
        """Unavailable diagnostic fields must never reject a drive command."""
        for name, total in totals.items():
            if total is None:
                continue
            try:
                value = float(self.solver.get_stats(name))
                totals[name] = total + value if np.isfinite(value) and value >= 0. else None
            except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
                totals[name] = None
