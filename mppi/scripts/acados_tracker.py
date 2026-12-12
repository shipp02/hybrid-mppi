"""Host-side bicycle tracker. Optional dependencies load only when enabled."""
import math
from pathlib import Path

import numpy as np
from stage_profiler import StageProfiler


def _bicycle_step(ca, x, u, cfg, parameters=None, servo_rate=None):
    """Match MPPI's calibrated, bounded-acceleration kinematic integration.

    Acceleration is limited once at the step's initial speed, before Euler/RK4.
    The map is piecewise smooth at saturation; speed bounds remain OCP constraints.
    """
    if parameters is None:
        speed_min, speed_max = cfg.MIN_SPEED, cfg.MAX_SPEED
        curvature_gain, steering_offset = cfg.STEERING_CURVATURE_GAIN, cfg.STEERING_OFFSET
        accel_min, accel_max, wheelbase = cfg.MIN_ACCEL, cfg.MAX_ACCEL, cfg.WB
    else:
        speed_min, speed_max = parameters[0], parameters[1]
        curvature_gain, steering_offset = parameters[2], parameters[3]
        accel_min, accel_max, wheelbase = parameters[4], parameters[5], parameters[6]
    lower = ca.fmin(accel_max, (speed_min - x[3]) / cfg.DT)
    upper = ca.fmax(accel_min, (speed_max - x[3]) / cfg.DT)
    accel = ca.fmin(ca.fmax(u[0], accel_min), accel_max)
    accel = ca.fmin(ca.fmax(accel, lower), upper)

    def flow(state):
        steer = state[4] if servo_rate is not None else u[1]
        base = ca.vertcat(state[3] * ca.cos(state[2]),
                          state[3] * ca.sin(state[2]),
                          state[3] * ca.tan(steer + steering_offset)
                          * curvature_gain / wheelbase, accel)
        if servo_rate is None:
            return base
        # Smooth approximation to clip(u[1] - steer, -rate*dt, rate*dt)/dt for Gauss-Newton RTI.
        wheel_dot = servo_rate * ca.tanh((u[1] - state[4]) / 0.05)
        return ca.vertcat(base, wheel_dot)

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
STAGE0_SLEW_SLACK = (1e1, 1e3)  # L1 and L2 penalty on stage-0 steering slew violation


def dynamics_parameters(cfg):
    """Runtime model values in the generated solver's parameter order."""
    return np.array([cfg.MIN_SPEED, cfg.MAX_SPEED,
                     cfg.STEERING_CURVATURE_GAIN, cfg.STEERING_OFFSET,
                     cfg.MIN_ACCEL, cfg.MAX_ACCEL, cfg.WB])


def _path_normals(states):
    """Unit left normals [-sin(yaw), cos(yaw)] along a trajectory."""
    yaw = np.asarray(states[:, 2], dtype=float)
    return np.column_stack((-np.sin(yaw), np.cos(yaw)))


def build_ocp(cfg, max_steer_rate, export_directory, *,
              slack_stage0_slew=False, corridor_formulation='ball',
              use_lever=False, servo_rate=0.0):
    """Generate discrete nonlinear OCP; acados differentiates it online for RTI."""
    import casadi as ca
    from acados_template import AcadosModel, AcadosOcp

    if corridor_formulation not in ('ball', 'lateral_cost', 'halfspace'):
        raise ValueError(f'Unknown corridor_formulation: {corridor_formulation}')
    use_normals = corridor_formulation in ('lateral_cost', 'halfspace')
    use_servo = servo_rate > 0.0
    if use_normals and (use_lever or use_servo):
        raise ValueError('use_lever/servo_rate currently require corridor_formulation="ball"')

    model = AcadosModel()
    model.name = 'mppi_bicycle_tracker'
    # x = [x, y, yaw, v, prev_a, prev_cmd (, wheel_steer if use_servo)]
    nx = 7 if use_servo else 6
    np_extra = int(use_lever) + int(use_servo) + (2 if use_normals else 0)
    model.x = ca.SX.sym('x', nx)
    model.u = ca.SX.sym('u', 2)
    model.p = ca.SX.sym('p', 10 + np_extra)

    dyn_p = model.p[3:10]
    p_idx = 10
    lever_p = model.p[p_idx] if use_lever else 0.0
    if use_lever:
        p_idx += 1
    servo_p = model.p[p_idx] if use_servo else None
    if use_servo:
        p_idx += 1

    if use_servo:
        step_5 = _bicycle_step(
            ca, ca.vertcat(model.x[:4], model.x[6]), model.u, cfg, dyn_p, servo_rate=servo_p)
        model.disc_dyn_expr = ca.vertcat(step_5[:4], model.u, step_5[4])
    else:
        model.disc_dyn_expr = ca.vertcat(
            _bicycle_step(ca, model.x[:4], model.u, cfg, dyn_p), model.u)

    pose_xy = (
        model.x[:2] + lever_p * ca.vertcat(ca.cos(model.x[2]), ca.sin(model.x[2]))
        if use_lever else model.x[:2]
    )
    offset = pose_xy - model.p[:2]
    if use_normals:
        normal = model.p[p_idx:p_idx + 2]
        tangent = ca.vertcat(normal[1], -normal[0])
        # Track frame error [along_path, cross_track] so cross-track can be weighted alone.
        pos_error = ca.vertcat(ca.dot(tangent, offset), ca.dot(normal, offset))
    else:
        pos_error = offset
    ball = ca.sumsqr(offset) - model.p[2] ** 2
    corridor_con = pos_error[1] if corridor_formulation == 'halfspace' else ball
    model.cost_y_expr = ca.vertcat(
        pose_xy, model.x[2:4], model.u, model.u - model.x[4:6], pos_error)
    model.cost_y_expr_e = ca.vertcat(pose_xy, model.x[2:4], pos_error)
    model.con_h_expr = ca.vertcat(model.u[1] - model.x[5], corridor_con)
    model.con_h_expr_e = corridor_con
    # acados skips con_h_expr at stage 0, so slew from the last command needs its own
    model.con_h_expr_0 = model.u[1] - model.x[5]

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
    extra_p = []
    if use_lever:
        extra_p.append(float(cfg.POSE_FORWARD_OFFSET))
    if use_servo:
        extra_p.append(float(servo_rate))
    if use_normals:
        extra_p.extend([0.0, 1.0])
    ocp.parameter_values = np.r_[0.0, 0.0, INACTIVE_RADIUS, dynamics_parameters(cfg), extra_p]
    ocp.constraints.x0 = np.zeros(nx)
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
    if corridor_formulation == 'halfspace':
        c_lo, c_hi = -INACTIVE_RADIUS, INACTIVE_RADIUS
    else:
        c_lo, c_hi = CORRIDOR_LOWER, 0.0
    ocp.constraints.lh = np.array([-slew, c_lo])
    ocp.constraints.uh = np.array([slew, c_hi])
    ocp.constraints.lh_0 = np.array([-slew])
    ocp.constraints.uh_0 = np.array([slew])
    ocp.constraints.lh_e = np.array([c_lo])
    ocp.constraints.uh_e = np.array([c_hi])
    # Soft corridor: a hard ball can make the real-time QP infeasible
    l1, l2 = CORRIDOR_SLACK
    ocp.constraints.idxsh = np.array([1])
    ocp.constraints.idxsh_e = np.array([0])
    for suffix in ('', '_e'):
        for name, value in (('zl', l1), ('zu', l1), ('Zl', l2), ('Zu', l2)):
            setattr(ocp.cost, name + suffix, np.array([value]))
    if slack_stage0_slew:
        sl1, sl2 = STAGE0_SLEW_SLACK
        ocp.constraints.idxsh_0 = np.array([0])
        ocp.cost.zl_0 = np.array([sl1])
        ocp.cost.zu_0 = np.array([sl1])
        ocp.cost.Zl_0 = np.array([sl2])
        ocp.cost.Zu_0 = np.array([sl2])
    ocp.code_export_directory = str(Path(export_directory).resolve())
    return ocp


def _align_yaw(states, yaw0):
    """Continuous yaw, shifted by whole turns to sit next to the measured yaw."""
    states = states.copy()
    states[:, 2] = np.unwrap(states[:, 2])
    states[:, 2] += 2 * np.pi * np.round((yaw0 - states[0, 2]) / (2 * np.pi))
    return states


def _simulate_wheel_steer(initial_steer, commands, servo_rate, dt):
    """Roll out rate-limited wheel steering for warm-start initialization."""
    wheel = np.empty(len(commands) + 1, dtype=float)
    wheel[0] = float(initial_steer)
    for k, cmd in enumerate(commands):
        wheel[k + 1] = wheel[k] + np.clip(float(cmd) - wheel[k], -servo_rate * dt, servo_rate * dt)
    return wheel


def prepare_reference(x0, states, controls, previous_control, cfg, reference=None,
                      *, use_lever=False, servo_rate=0.0, wheel_steer=None):
    """Validate MPPI payload; return iterate and tracking targets with aligned yaw.

    The MPPI nominal seeds the RTI iterate. Targets are the sampled reference
    reference when given, otherwise the nominal itself.
    """
    x0 = np.asarray(x0, dtype=float)
    states = np.array(states, dtype=float, copy=True)
    controls = np.asarray(controls, dtype=float)
    previous_control = np.asarray(previous_control, dtype=float)
    targets = states.copy() if reference is None else np.array(reference, dtype=float)
    if (x0.shape != (4,) or states.shape != (cfg.H + 1, 4)
            or targets.shape != (cfg.H + 1, 4)
            or controls.shape != (cfg.H, 2) or previous_control.shape != (2,)):
        raise ValueError('Invalid tracker state/control horizon dimensions')
    if not all(np.isfinite(value).all()
               for value in (x0, states, targets, controls, previous_control)):
        raise ValueError('Non-finite tracker input')
    states = _align_yaw(states, x0[2])
    targets = _align_yaw(targets, x0[2])
    if use_lever and cfg.POSE_FORWARD_OFFSET != 0.0:
        lever = float(cfg.POSE_FORWARD_OFFSET)
        x0 = x0.copy()
        x0[:2] -= lever * np.array([np.cos(x0[2]), np.sin(x0[2])])
        states[:, 0] -= lever * np.cos(states[:, 2])
        states[:, 1] -= lever * np.sin(states[:, 2])
    u_seq = np.vstack((previous_control, controls))
    if servo_rate > 0.0:
        w0 = float(previous_control[1] if wheel_steer is None else wheel_steer)
        w_seq = _simulate_wheel_steer(w0, controls[:, 1], servo_rate, cfg.DT)
        augmented = np.column_stack((states, u_seq, w_seq))
        initial = np.r_[x0, previous_control, w0]
    else:
        augmented = np.column_stack((states, u_seq))
        initial = np.concatenate((x0, previous_control))
    augmented[0] = initial
    return initial, augmented, controls, targets


def clamp_corridor_tail(corridor):
    """Reject invalid start circles and hold the last positive circle at an invalid tail."""
    centers, radii = (np.array(value, dtype=float, copy=True) for value in corridor)
    if centers.ndim != 2 or centers.shape[1] != 2 or radii.shape != (len(centers),):
        raise ValueError('Invalid corridor horizon dimensions')
    if not (np.isfinite(centers).all() and np.isfinite(radii).all()):
        raise ValueError('Non-finite corridor')
    invalid = np.flatnonzero(radii <= 0.0)
    if invalid.size == 0:
        return (centers, radii), None
    first_invalid = int(invalid[0])
    if first_invalid == 0:
        raise ValueError('Invalid corridor: non-positive radius at horizon start')
    centers[first_invalid:] = centers[first_invalid - 1]
    radii[first_invalid:] = radii[first_invalid - 1]
    return (centers, radii), first_invalid


def _project_arc_length(polyline, point):
    """Project 2D point onto polyline and return (arc_lengths, projected_s)."""
    diffs = np.diff(polyline, axis=0)
    ds = np.hypot(diffs[:, 0], diffs[:, 1])
    s = np.r_[0.0, np.cumsum(ds)]
    l2 = np.sum(diffs ** 2, axis=1)
    valid = l2 > 1e-12
    t = np.zeros_like(l2)
    t[valid] = np.clip(np.sum((point - polyline[:-1][valid]) * diffs[valid], axis=1) / l2[valid], 0.0, 1.0)
    proj = polyline[:-1] + t[:, None] * diffs
    nearest = int(np.argmin(np.linalg.norm(proj - point, axis=1)))
    return s, float(s[nearest] + t[nearest] * ds[nearest])


def _interpolate_horizon(states, controls, centers, radii, t_start, cfg):
    """Continuously interpolate state, control, and corridor arrays from t_start."""
    t_grid = np.arange(cfg.H + 1, dtype=float) * cfg.DT
    t_query = np.minimum(t_start + t_grid, t_grid[-1])
    unwrapped = _align_yaw(states, states[0, 2])
    interp_states = np.column_stack([np.interp(t_query, t_grid, unwrapped[:, col]) for col in range(4)])
    interp_centers = np.column_stack([np.interp(t_query, t_grid, centers[:, col]) for col in range(2)])
    interp_radii = np.interp(t_query, t_grid, radii)
    t_u = np.arange(cfg.H, dtype=float) * cfg.DT
    t_u_query = np.minimum(t_start + t_u, t_u[-1])
    interp_controls = np.column_stack([np.interp(t_u_query, t_u, controls[:, col]) for col in range(2)])
    return interp_states, interp_controls, interp_centers, interp_radii


def grid_clearance_host(points, free_distance, origin_cells, resolution, distance_cap):
    """Fast host-side NumPy clearance lookup matching OccupancyGrid.clearance."""
    rows, cols = free_distance.shape
    col = np.floor(points[:, 0] / resolution).astype(int) - int(origin_cells[0])
    row = np.floor(points[:, 1] / resolution).astype(int) - int(origin_cells[1])
    inside = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
    dist = np.where(
        inside,
        free_distance[np.clip(row, 0, rows - 1), np.clip(col, 0, cols - 1)],
        distance_cap,
    )
    return dist, inside


def reevaluate_corridor_radii(centers, radii, grid_snapshot, cfg, *, x0=None, anchor_stages=4):
    """Re-evaluate corridor radii against fresh grid, anchoring stage 0 to x0 when clear."""
    free_dist, origin_cells, resolution, inflation, distance_cap, has_origin = grid_snapshot
    if not has_origin:
        return centers, radii
    centers = np.array(centers, dtype=float, copy=True)
    if x0 is not None and anchor_stages > 0:
        x0_pt = np.asarray(x0[:2], dtype=float).reshape(1, 2)
        d0, in0 = grid_clearance_host(x0_pt, free_dist, origin_cells, resolution, distance_cap)
        if in0[0] and d0[0] > inflation:
            delta = x0_pt[0] - centers[0]
            count = min(anchor_stages, len(centers))
            weights = np.linspace(1.0, 0.0, count + 1)[:-1]
            centers[:count] += weights[:, None] * delta
    dist, inside = grid_clearance_host(centers, free_dist, origin_cells, resolution, distance_cap)
    room = dist - inflation
    tail = np.arange(len(centers)) > 0
    fresh_radii = np.where(
        inside & (room > 0.0),
        np.minimum(room, cfg.CORRIDOR_R_MAX),
        np.where(tail & ~inside, cfg.CORRIDOR_R_MAX, 0.0),
    )
    return centers, fresh_radii


def align_corridor_horizon(states, controls, corridor, elapsed_s, cfg, *,
                           x0=None, continuous=False, grid_snapshot=None):
    """Shift an MPPI plan by elapsed time (discrete or continuous arc-length) and clamp tail."""
    states = np.asarray(states, dtype=float)
    controls = np.asarray(controls, dtype=float)
    if states.shape != (cfg.H + 1, 4) or controls.shape != (cfg.H, 2):
        raise ValueError('Invalid tracker state/control horizon dimensions')
    if not (np.isfinite(states).all() and np.isfinite(controls).all()):
        raise ValueError('Non-finite tracker input')
    if not math.isfinite(elapsed_s) or elapsed_s < 0.0:
        raise ValueError('Plan elapsed time must be finite and nonnegative')
    centers, radii = (np.asarray(value, dtype=float) for value in corridor)
    if centers.shape != (cfg.H + 1, 2) or radii.shape != (cfg.H + 1,):
        raise ValueError('Invalid corridor horizon dimensions')
    max_shift_steps = min(cfg.H - 1, cfg.CORRIDOR_MAX_SHIFT_STEPS)
    if continuous:
        t_grid = np.arange(cfg.H + 1, dtype=float) * cfg.DT
        max_shift_s = max_shift_steps * cfg.DT
        t_start = min(elapsed_s, max_shift_s)
        if x0 is not None:
            s, s_proj = _project_arc_length(states[:, :2], np.asarray(x0[:2], dtype=float))
            if s[-1] > 1e-4:
                t_start = float(np.clip(np.interp(s_proj, s, t_grid), 0.0, max_shift_s))
        k0 = min(math.floor(t_start / cfg.DT), max_shift_steps)
        if t_start > 0.0:
            states, controls, centers, radii = _interpolate_horizon(
                states, controls, centers, radii, t_start, cfg)
    else:
        k0 = min(math.floor(elapsed_s / cfg.DT), max_shift_steps)
        if k0 > 0:
            states = np.vstack((states[k0:], np.repeat(states[-1:], k0, axis=0)))
            controls = np.vstack((controls[k0:], np.repeat(controls[-1:], k0, axis=0)))
            centers = np.vstack((centers[k0:], np.repeat(centers[-1:], k0, axis=0)))
            radii = np.concatenate((radii[k0:], np.repeat(radii[-1:], k0)))
    if grid_snapshot is not None:
        centers, radii = reevaluate_corridor_radii(centers, radii, grid_snapshot, cfg, x0=x0)
    clamped, first_invalid = clamp_corridor_tail((centers, radii))
    return states, controls, clamped, k0, first_invalid


class AcadosTracker:
    """RTI iterations, relinearized at fresh MPPI nominal on each control tick."""

    profiler = StageProfiler()  # disabled unless the host attaches its profiler
    slew_warnings = ()  # host logs accepted soft-constraint violations

    def __init__(self, cfg, *, max_steer_rate=np.pi, export_directory=None,
                 generate=True, slack_stage0_slew=False, corridor_formulation='ball',
                 use_lever=False, servo_rate=0.0):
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
        self._slack_stage0_slew = slack_stage0_slew
        self._corridor_formulation = corridor_formulation
        self._use_lever = use_lever
        self._servo_rate = float(servo_rate)
        default_directory = Path(__file__).resolve().parents[3] / 'acados_generated' / 'tracker'
        directory = Path(export_directory or default_directory).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        if generate:
            ocp = build_ocp(
                cfg, max_steer_rate, directory,
                slack_stage0_slew=slack_stage0_slew,
                corridor_formulation=corridor_formulation,
                use_lever=use_lever,
                servo_rate=self._servo_rate,
            )
            self.solver = AcadosOcpSolver(ocp, json_file=str(directory / 'acados_ocp.json'))
        else:
            ocp = self._load_formulation(directory)
            self.solver = AcadosOcpSolver(
                ocp, generate=False, build=False, check_reuse_possible=False)
        self._load_static_limits()
        self._speed_bound_steps = np.arange(1, cfg.H + 1) * cfg.DT
        self._speed_bounds = None
        self._corridor_weights_active = None
        self._stage0_slew_dt = cfg.DT

    def _load_formulation(self, directory):
        """Check compiled structure/dynamics; numerical limits load at runtime."""
        import os
        from acados_template import AcadosOcp

        ocp = AcadosOcp.from_json(str(directory / 'acados_ocp.json'))
        self._slack_stage0_slew = len(ocp.constraints.idxsh_0) > 0
        nx = ocp.model.x.numel()
        np_count = ocp.model.p.numel()
        has_servo = nx == 7
        if not has_servo and nx != 6:
            raise ValueError('Prebuilt solver state dimension is unsupported')
        if not has_servo and np_count == 10:
            self._corridor_formulation, self._use_lever = 'ball', False
        elif not has_servo and np_count == 11:
            self._corridor_formulation, self._use_lever = 'ball', True
        elif not has_servo and np_count == 12:
            self._use_lever = False
            self._corridor_formulation = (
                'halfspace' if np.isclose(ocp.constraints.lh_e[0], -INACTIVE_RADIUS)
                else 'lateral_cost'
            )
        elif has_servo and np_count in (11, 12):
            self._corridor_formulation = 'ball'
            self._use_lever = np_count == 12
        else:
            raise ValueError('Prebuilt solver parameter dimension is unsupported')
        if has_servo and self._servo_rate <= 0.0:
            self._servo_rate = float(ocp.parameter_values[-1])
        expected = build_ocp(
            self.cfg, self.max_steer_rate, directory,
            slack_stage0_slew=self._slack_stage0_slew,
            corridor_formulation=self._corridor_formulation,
            use_lever=self._use_lever,
            servo_rate=self._servo_rate if has_servo else 0.0,
        )
        if (ocp.solver_options.N_horizon != self.cfg.H
                or not np.isclose(ocp.solver_options.tf, self.cfg.H * self.cfg.DT)
                or ocp.model.x.numel() != expected.model.x.numel() or ocp.model.u.numel() != 2
                or ocp.model.p.numel() != expected.model.p.numel()):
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
            state = [0., 0., yaw, speed, 0., 0., 0.] if has_servo else [0., 0., yaw, speed, 0., 0.]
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

    def _load_reference(self, initial, nominal, controls, targets, stage0_dt=None):
        """Set RTI iterate, tracking targets, measured initial state, and stage-0 slew."""
        self.solver.set_flat('x', nominal.ravel())
        self.solver.set_flat('u', controls.ravel())
        self._load_tracking_targets(controls, targets)
        self.solver.set(0, 'lbx', initial)
        self.solver.set(0, 'ubx', initial)
        self._load_speed_bounds(initial[3])
        if stage0_dt is not None:
            self._load_stage0_slew(stage0_dt)

    def _resolve_stage0_dt(self, dt_cmd):
        if dt_cmd is None:
            return self.cfg.DT
        dt_value = float(dt_cmd)
        if not np.isfinite(dt_value) or dt_value <= 0.0:
            raise ValueError('Tracker command interval dt_cmd must be finite and positive')
        return min(dt_value, self.cfg.DT)

    def _load_stage0_slew(self, stage0_dt):
        if getattr(self, '_stage0_slew_dt', None) is not None and np.isclose(
                stage0_dt, self._stage0_slew_dt, rtol=0.0, atol=1e-9):
            return
        slew = self.max_steer_rate * stage0_dt
        self.solver.constraints_set(0, 'lh', np.array([-slew]))
        self.solver.constraints_set(0, 'uh', np.array([slew]))
        self._stage0_slew_dt = stage0_dt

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
        c_lo = -INACTIVE_RADIUS if getattr(self, '_corridor_formulation', 'ball') == 'halfspace' else CORRIDOR_LOWER
        c_hi = INACTIVE_RADIUS if getattr(self, '_corridor_formulation', 'ball') == 'halfspace' else 0.
        lower_h, upper_h = np.array([-slew, c_lo]), np.array([slew, c_hi])
        for stage in range(self.cfg.H):
            self.solver.constraints_set(stage, 'lbu', lower_u)
            self.solver.constraints_set(stage, 'ubu', upper_u)
            self.solver.constraints_set(stage, 'lh', lower_h[:1] if stage == 0 else lower_h)
            self.solver.constraints_set(stage, 'uh', upper_h[:1] if stage == 0 else upper_h)
        self.solver.constraints_set(self.cfg.H, 'lh', lower_h[1:])
        self.solver.constraints_set(self.cfg.H, 'uh', upper_h[1:])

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
        formulation = getattr(self, '_corridor_formulation', 'ball')
        use_lever = getattr(self, '_use_lever', False)
        servo_rate = getattr(self, '_servo_rate', 0.0)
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
        use_normals = formulation in ('lateral_cost', 'halfspace')
        np_total = 10 + int(use_lever) + int(servo_rate > 0.0) + (2 if use_normals else 0)
        parameters = np.empty((self.cfg.H + 1, np_total))
        parameters[:, :3] = balls
        parameters[:, 3:10] = dynamics_parameters(self.cfg)
        col = 10
        if use_lever:
            parameters[:, col] = float(self.cfg.POSE_FORWARD_OFFSET)
            col += 1
        if servo_rate > 0.0:
            parameters[:, col] = float(servo_rate)
            col += 1
        if use_normals:
            parameters[:, col:col + 2] = _path_normals(nominal)
        self.solver.set_flat('p', parameters.ravel())
        if formulation == 'halfspace':
            slew = self.max_steer_rate * self.cfg.DT
            for stage in range(1, self.cfg.H):
                r = balls[stage, 2]
                self.solver.constraints_set(stage, 'lh', np.array([-slew, -r]))
                self.solver.constraints_set(stage, 'uh', np.array([slew, r]))
            r_e = balls[self.cfg.H, 2]
            self.solver.constraints_set(self.cfg.H, 'lh', np.array([-r_e]))
            self.solver.constraints_set(self.cfg.H, 'uh', np.array([r_e]))

    def _load_corridor_weights(self, active):
        if self._corridor_weights_active == active:
            return
        self._corridor_weights_active = None
        formulation = getattr(self, '_corridor_formulation', 'ball')
        lon_weight = self.cfg.CORRIDOR_Q if active else 0.0
        lat_weight = (max(self.cfg.CORRIDOR_Q, self.cfg.CORRIDOR_LATERAL_Q)
                      if active and formulation in ('lateral_cost', 'halfspace')
                      else lon_weight)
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
        stage_w = np.diag(np.r_[stage, lon_weight, lat_weight])
        terminal_w = np.diag(np.r_[terminal, lon_weight, lat_weight])
        for stage_index in range(self.cfg.H):
            self.solver.cost_set(stage_index, 'W', stage_w)
        self.solver.cost_set(self.cfg.H, 'W', terminal_w)
        self._corridor_weights_active = active

    def _read_controls(self, previous_control, stage0_dt=None):
        """Reject unusable RTI output rather than retaining last drive command."""
        controls = self.solver.get_flat('u').reshape(self.cfg.H, 2)
        lower = np.array([self.cfg.MIN_ACCEL, self.cfg.MIN_STEER])
        upper = np.array([self.cfg.MAX_ACCEL, self.cfg.MAX_STEER])
        if (not np.isfinite(controls).all() or np.any(controls < lower - 1e-5)
                or np.any(controls > upper + 1e-5)):
            raise RuntimeError('acados returned invalid or out-of-bounds controls')
        self._validate_steering_slew(controls, previous_control, stage0_dt)
        return np.clip(controls, lower, upper)

    def _validate_steering_slew(self, controls, previous_control, stage0_dt):
        """Honor the loaded OCP's soft stage-0 contract; later slew stays hard."""
        self.slew_warnings = ()
        dt = self.cfg.DT if stage0_dt is None else stage0_dt
        soft = getattr(self, '_slack_stage0_slew', False)
        if abs(controls[0, 1] - previous_control[1]) > self.max_steer_rate * dt + 1e-5:
            detail = self._steering_slew_detail(0, previous_control[1], controls[0, 1], dt, soft)
            if not soft:
                raise RuntimeError(f'acados stage-0 steering slew limit violated: {detail}')
            self.slew_warnings = (f'acados soft stage-0 steering slew exceeded: {detail}',)
        violations = np.flatnonzero(
            np.abs(np.diff(controls[:, 1])) > self.max_steer_rate * self.cfg.DT + 1e-5)
        if len(violations):
            stage = int(violations[0]) + 1
            detail = self._steering_slew_detail(
                stage, controls[stage-1, 1], controls[stage, 1], self.cfg.DT, False)
            raise RuntimeError(f'acados steering slew limit violated: {detail}')

    def _steering_slew_detail(self, stage, previous, steering, dt, soft):
        """Capture offending control and optional native slack without affecting safety checks."""
        slack = {}
        for field in ('sl', 'su'):
            try:
                values = np.asarray(self.solver.get(stage, field), dtype=float).ravel()
                slack[field] = values.tolist() if np.isfinite(values).all() else 'non-finite'
            except (AttributeError, KeyError, TypeError, ValueError, RuntimeError, NotImplementedError):
                slack[field] = 'unavailable'
        return (f'stage={stage}, previous_steer={previous:.6f} rad, '
                f'steer={steering:.6f} rad, delta={steering-previous:.6f} rad, '
                f'allowed_delta={self.max_steer_rate*dt:.6f} rad, dt={dt:.6f} s, '
                f'max_steer_rate={self.max_steer_rate:.6f} rad/s, soft={soft}, '
                f'sl={slack["sl"]}, su={slack["su"]}')

    def solve(self, x0, states, controls, previous_control, reference=None, corridor=None,
              dt_cmd=None, wheel_steer=None):
        """RTI from the MPPI warm start. corridor = (centers (H+1, 2), radii (H+1,)) or None.

        With a corridor, CORRIDOR_SQP_ITERS iterations: the first linearizes the
        ball at its center (zero gradient), the next ones enforce it.
        """
        self.slew_warnings = ()
        stage0_dt = self._resolve_stage0_dt(dt_cmd)
        if corridor is not None:
            corridor, _ = clamp_corridor_tail(corridor)
        with self.profiler.measure('mpc.prepare_reference'):
            initial, nominal, controls, targets = prepare_reference(
                x0, states, controls, previous_control, self.cfg, reference,
                use_lever=getattr(self, '_use_lever', False),
                servo_rate=getattr(self, '_servo_rate', 0.0),
                wheel_steer=wheel_steer,
            )
        with self.profiler.measure('mpc.load_reference_and_limits'):
            self._load_reference(initial, nominal, controls, targets, stage0_dt)
        with self.profiler.measure('mpc.load_corridor_parameters_weights'):
            self._load_corridor(corridor, nominal)
        with self.profiler.measure('mpc.solve_total'):
            self._solve_iterations(1 if corridor is None else self.cfg.CORRIDOR_SQP_ITERS)
        with self.profiler.measure('mpc.read_controls'):
            return self._read_controls(previous_control, stage0_dt)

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
