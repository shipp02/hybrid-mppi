"""Hybrid MPPI-MPC: corridor, race-line target, solver corridor and node path."""
import unittest
from unittest.mock import Mock, patch

import jax
import jax.numpy as jnp
import numpy as np

from test_control_step import controller as c
import corridor as cr
import quintic_spline as qs
from acados_tracker import AcadosTracker, INACTIVE_RADIUS, align_corridor_horizon, clamp_corridor_tail

BEAMS, ANGLE = 819, 2.356


def hallway_grid(half_width=1.0, cfg=c.MPPIConfig(), pose=(0., 0., 0.)):
    """LiDAR grid of a straight hallway, walls at +-half_width around pose."""
    angles = np.linspace(-ANGLE, ANGLE, BEAMS)
    sin = np.abs(np.sin(angles))
    ranges = np.minimum(np.where(sin > 1e-6, half_width / np.maximum(sin, 1e-6), 25.), 25.)
    grid = c.og.OccupancyGrid.create(
        lidar_pose=(0.275, 0., 0.), width=11., height=3., resolution=.05,
        inflation_radius=.15, distance_cap=cfg.CORRIDOR_R_MAX + .15,
        num_beams=BEAMS, angle_min=-ANGLE, angle_max=ANGLE)
    return grid.from_scan(jnp.asarray(ranges, jnp.float32), 25., pose=pose)


def straight_plan(lateral=0.0, length=5.0, points=41):
    x = np.linspace(0., length, points)
    return jnp.asarray(np.column_stack((x, x * 0 + lateral, x * 0, x * 0 + 2.)), jnp.float32)


class CorridorTest(unittest.TestCase):
    def setUp(self):
        self.cfg, self.grid, self.x0 = c.MPPIConfig(), hallway_grid(), jnp.array([0., 0., 0.])

    def test_balls_are_centered_on_the_plan(self):
        plan = straight_plan(lateral=0.3)
        centers, _ = cr.plan_corridor(plan, self.x0, self.grid, self.cfg)
        np.testing.assert_allclose(centers, plan[:, :2])

    def test_radius_is_clearance_minus_car_radius_capped(self):
        seen = slice(12, 22)  # past the blind spot under the car, inside the grid
        _, centered = cr.plan_corridor(straight_plan(), self.x0, self.grid, self.cfg)
        np.testing.assert_allclose(np.asarray(centered)[seen], self.cfg.CORRIDOR_R_MAX, atol=1e-6)
        _, near_wall = cr.plan_corridor(straight_plan(lateral=0.6), self.x0, self.grid, self.cfg)
        near_wall = np.asarray(near_wall)[seen]
        # 0.4 m to the wall, minus the 0.15 m car radius, within one 0.05 m cell
        np.testing.assert_allclose(near_wall, 0.25, atol=0.05)

    def test_nonpositive_room_invalidates_corridor(self):
        from dataclasses import replace
        grid = replace(self.grid, free_distance=jnp.zeros_like(self.grid.free_distance))
        _, radii = cr.plan_corridor(straight_plan(), self.x0, grid, self.cfg)
        np.testing.assert_array_equal(np.asarray(radii), 0.0)

    def test_occupied_centers_are_not_given_large_balls(self):
        from dataclasses import replace
        occ = jnp.ones_like(self.grid.occ)
        dist = c.og.capped_distance(occ >= self.grid.spec.occ_threshold, self.grid.spec)
        grid = replace(self.grid, occ=occ, free_distance=dist)
        _, radii = cr.plan_corridor(straight_plan(), self.x0, grid, self.cfg)
        np.testing.assert_array_equal(np.asarray(radii), 0.0)

    def test_nonzero_pose_uses_world_aligned_grid(self):
        angles = np.linspace(-ANGLE, ANGLE, BEAMS)
        sin = np.abs(np.sin(angles))
        ranges = np.minimum(np.where(sin > 1e-6, 1.0 / np.maximum(sin, 1e-6), 25.), 25.)
        pose = jnp.array([10.0, -5.0, np.pi / 2], dtype=jnp.float32)
        grid = c.og.OccupancyGrid.create(
            lidar_pose=(0.275, 0., 0.), width=11., height=11., resolution=.05,
            inflation_radius=.15, distance_cap=self.cfg.CORRIDOR_R_MAX + .15,
            num_beams=BEAMS, angle_min=-ANGLE, angle_max=ANGLE,
        ).from_scan(jnp.asarray(ranges, jnp.float32), 25., pose=pose)
        s = np.linspace(0., 3.0, 21, dtype=np.float32)
        plan = jnp.asarray(np.column_stack((
            np.full_like(s, 10.6), -5.0 + s, np.full_like(s, np.pi / 2), np.full_like(s, 2.0),
        )))
        centers, radii = cr.plan_corridor(plan, pose, grid, self.cfg)
        np.testing.assert_allclose(centers, plan[:, :2])
        np.testing.assert_allclose(np.asarray(radii)[8:], 0.25, atol=0.05)

    def test_out_of_grid_tail_is_not_clamped_and_invalid_start_is_rejected(self):
        plan = straight_plan(length=20.)
        centers, radii = cr.plan_corridor(plan, self.x0, self.grid, self.cfg)
        self.assertAlmostEqual(float(radii[-1]), self.cfg.CORRIDOR_R_MAX, places=6)
        (clamped_c, clamped_r), first_invalid = clamp_corridor_tail((centers, radii))
        self.assertIsNone(first_invalid)
        np.testing.assert_allclose(clamped_c, centers)
        np.testing.assert_allclose(clamped_r, radii)

        far_start = straight_plan(length=20.).at[:, 0].add(20.0)
        _, far_radii = cr.plan_corridor(far_start, self.x0, self.grid, self.cfg)
        self.assertEqual(float(far_radii[0]), 0.0)

        empty_grid = c.og.OccupancyGrid.create(
            width=11., height=3., resolution=.05, inflation_radius=.15,
            distance_cap=self.cfg.CORRIDOR_R_MAX + .15,
            num_beams=BEAMS, angle_min=-ANGLE, angle_max=ANGLE)
        _, empty_radii = cr.plan_corridor(plan, self.x0, empty_grid, self.cfg)
        np.testing.assert_array_equal(np.asarray(empty_radii), 0.0)

        # In-grid obstacle before out-of-grid tail still clamps at the obstacle.
        blocked_occ = self.grid.occ.at[:, 150:].set(1.0)
        from dataclasses import replace
        blocked_grid = replace(
            self.grid, occ=blocked_occ,
            free_distance=c.og.capped_distance(blocked_occ >= self.grid.spec.occ_threshold, self.grid.spec))
        blocked_c, blocked_r = cr.plan_corridor(plan, self.x0, blocked_grid, self.cfg)
        self.assertGreater(float(blocked_r[0]), 0.0)
        self.assertTrue(bool(jnp.any(blocked_r == 0.0)))
        _, first_blocked = clamp_corridor_tail((blocked_c, blocked_r))
        self.assertIsNotNone(first_blocked)

    def test_corridor_is_deterministic(self):
        first = cr.plan_corridor(straight_plan(), self.x0, self.grid, self.cfg)
        second = cr.plan_corridor(straight_plan(), self.x0, self.grid, self.cfg)
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)

    def test_line_reference_follows_plan_progress(self):
        theta = np.linspace(0, 2 * np.pi, 80, endpoint=False)
        spline = qs.fit_quintic_spline(np.column_stack(
            (5 * np.cos(theta), 5 * np.sin(theta), theta, np.full(80, 6.))))
        angles = np.linspace(0, 0.6, 9)
        plan = jnp.asarray(np.column_stack((5.3 * np.cos(angles), 5.3 * np.sin(angles),
                                            angles + np.pi / 2, np.linspace(1, 2, 9))), jnp.float32)
        line = np.asarray(cr.line_reference_along_plan(plan, spline))
        np.testing.assert_allclose(np.hypot(line[:, 0], line[:, 1]), 5.0, atol=1e-2)  # on the line
        np.testing.assert_allclose(np.arctan2(line[:, 1], line[:, 0]), angles, atol=2e-2)
        np.testing.assert_allclose(line[:, 3], np.linspace(1, 2, 9), atol=1e-6)  # plan's speed


class TrackerCorridorTest(unittest.TestCase):
    def tracker(self, **config):
        tracker = object.__new__(AcadosTracker)
        tracker.cfg = c.MPPIConfig(H=3, **config)
        tracker.solver = Mock()
        tracker._corridor_weights_active = None
        tracker._speed_bound_steps = np.arange(1, tracker.cfg.H + 1) * tracker.cfg.DT
        tracker._speed_bounds = None
        return tracker

    def test_corridor_sets_balls_weights_and_steer_rate(self):
        tracker = self.tracker(CORRIDOR_STEER_RATE_WEIGHT=200.)
        centers, radii = np.arange(8.).reshape(4, 2), np.full(4, .4)
        tracker._load_corridor((centers, radii), np.zeros((4, 4)))
        field, values = tracker.solver.set_flat.call_args.args
        self.assertEqual(field, 'p')
        params = values.reshape(4, 10)
        np.testing.assert_allclose(params[:, :3], np.column_stack((centers, radii)))
        np.testing.assert_allclose(params[:, 3:], np.tile([
            tracker.cfg.MIN_SPEED, tracker.cfg.MAX_SPEED,
            tracker.cfg.STEERING_CURVATURE_GAIN, tracker.cfg.STEERING_OFFSET,
            tracker.cfg.MIN_ACCEL, tracker.cfg.MAX_ACCEL, tracker.cfg.WB], (4, 1)))
        weights = tracker.solver.cost_set.call_args_list[0].args[2]
        self.assertEqual(weights[-1, -1], tracker.cfg.CORRIDOR_Q)
        self.assertEqual(weights[7, 7], 200.)  # steering change
        np.testing.assert_array_equal(np.diag(weights)[:3], 0.)
        self.assertEqual(weights[3, 3], 5.5)  # retain MPPI speed target
        self.assertGreater(weights[6, 6], 0.)  # acceleration change
        terminal = tracker.solver.cost_set.call_args_list[-1].args[2]
        np.testing.assert_array_equal(np.diag(terminal)[:3], 0.)
        self.assertEqual(terminal[3, 3], 5.5)
        self.assertEqual(weights[-1, -1], 0.)  # reference-free position by default

    def test_no_corridor_is_inactive_around_the_warm_start(self):
        tracker = self.tracker()
        nominal = np.column_stack((np.arange(4.), np.ones(4), np.zeros(4), np.ones(4)))
        tracker._load_corridor(None, nominal)
        params = tracker.solver.set_flat.call_args.args[1].reshape(4, 10)
        np.testing.assert_allclose(params[:, :2], nominal[:, :2])
        np.testing.assert_allclose(params[:, 2], INACTIVE_RADIUS)
        self.assertEqual(params.shape, (4, 10))
        weights = tracker.solver.cost_set.call_args_list[0].args[2]
        self.assertEqual((weights[-1, -1], weights[7, 7]), (0.0, 10.0))
        self.assertTrue(np.all(np.diag(weights)[:3] > 0.))

    def test_center_regularization_can_be_enabled_explicitly(self):
        tracker = self.tracker(CORRIDOR_Q=.02)
        tracker._load_corridor((np.zeros((4, 2)), np.full(4, .4)), np.zeros((4, 4)))
        weights = tracker.solver.cost_set.call_args_list[0].args[2]
        np.testing.assert_array_equal(np.diag(weights)[-2:], .02)

    def test_runtime_input_and_slew_limits_override_generated_values(self):
        tracker = self.tracker(MIN_ACCEL=-2., MAX_ACCEL=1., MIN_STEER=-.2, MAX_STEER=.25)
        tracker.max_steer_rate = .5
        tracker._load_static_limits()
        calls = {(call.args[0], call.args[1]): call.args[2]
                 for call in tracker.solver.constraints_set.call_args_list}
        for stage in range(tracker.cfg.H):
            np.testing.assert_array_equal(calls[stage, 'lbu'], [-2., -.2])
            np.testing.assert_array_equal(calls[stage, 'ubu'], [1., .25])
            self.assertEqual(calls[stage, 'lh'][0], -.025)
            self.assertEqual(calls[stage, 'uh'][0], .025)
        self.assertEqual(len(calls[0, 'lh']), 1)
        self.assertEqual(len(calls[1, 'lh']), 2)

    def test_speed_bounds_skip_redundant_writes_and_restore_after_recovery(self):
        tracker = self.tracker(MIN_SPEED=0., MAX_SPEED=2., MIN_ACCEL=-2.)
        tracker._load_speed_bounds(1.)
        self.assertEqual(tracker.solver.set.call_count, 2 * tracker.cfg.H)
        tracker.solver.reset_mock()
        tracker._load_speed_bounds(1.5)
        tracker.solver.set.assert_not_called()

        tracker._load_speed_bounds(2.25)
        calls = tracker.solver.set.call_args_list
        self.assertEqual([call.args[:2] for call in calls], [(1, 'ubx'), (2, 'ubx')])
        np.testing.assert_allclose([call.args[2][0] for call in calls], [2.15, 2.05])
        tracker.solver.reset_mock()
        tracker._load_speed_bounds(1.)
        calls = tracker.solver.set.call_args_list
        self.assertEqual([call.args[:2] for call in calls], [(1, 'ubx'), (2, 'ubx')])
        np.testing.assert_array_equal([call.args[2][0] for call in calls], 2.)

    def test_weights_update_only_on_mode_changes_but_balls_update_every_tick(self):
        tracker = self.tracker()
        nominal = np.zeros((4, 6))
        corridor = np.ones((4, 2)), np.full(4, .4)
        tracker._load_corridor(corridor, nominal)
        self.assertEqual(tracker.solver.cost_set.call_count, 4)
        tracker.solver.reset_mock()

        tracker._load_corridor((corridor[0] + 1., corridor[1]), nominal)
        tracker.solver.cost_set.assert_not_called()
        np.testing.assert_array_equal(tracker.solver.set_flat.call_args.args[1].reshape(4, 10)[:, :2], 2.)

        tracker._load_corridor(None, nominal)
        tracker._load_corridor(corridor, nominal)
        diagonals = [np.diag(tracker.solver.cost_set.call_args_list[i].args[2]) for i in (0, 4)]
        self.assertTrue(np.all(diagonals[0][:3] > 0.))
        np.testing.assert_array_equal(diagonals[1][:3], 0.)

    def test_corridor_shape_is_checked(self):
        with self.assertRaisesRegex(ValueError, 'corridor'):
            self.tracker()._load_corridor((np.zeros((2, 2)), np.zeros(2)), np.zeros((4, 4)))

    def test_invalid_corridor_is_rejected_before_setting_solver_balls(self):
        tracker = self.tracker()
        with self.assertRaisesRegex(ValueError, 'Non-finite corridor'):
            tracker._load_corridor((np.zeros((4, 2)), np.full(4, np.nan)), np.zeros((4, 4)))
        tracker.solver.set_flat.assert_not_called()

    def test_valid_disconnected_balls_remain_soft_constraints(self):
        tracker = self.tracker()
        centers = np.column_stack((np.arange(4.) * 2., np.zeros(4)))
        tracker._load_corridor((centers, np.full(4, .1)), np.zeros((4, 4)))
        tracker.solver.set_flat.assert_called_once()

    def test_corridor_decouples_control_references_and_keeps_mppi_weights_independent(self):
        tracker = self.tracker(
            Q=(9., 99., 9., 9.), Qf=(8., 88., 8., 8.), R=(2., 3.), Rd=(4., 5.),
            CORRIDOR_SPEED_WEIGHT=7.5, CORRIDOR_ACCEL_RATE_WEIGHT=0.25,
            CORRIDOR_STEER_RATE_WEIGHT=45., CORRIDOR_TERMINAL_XY_WEIGHT=1.2)
        tracker._load_corridor((np.zeros((4, 2)), np.full(4, .4)), np.zeros((4, 4)))
        stage_diag = np.diag(tracker.solver.cost_set.call_args_list[0].args[2])
        terminal_diag = np.diag(tracker.solver.cost_set.call_args_list[-1].args[2])
        np.testing.assert_array_equal(stage_diag[:3], 0.)
        self.assertEqual(stage_diag[3], 7.5)
        np.testing.assert_array_equal(stage_diag[4:6], 0.)
        np.testing.assert_array_equal(stage_diag[6:8], [0.25, 45.])
        np.testing.assert_array_equal(terminal_diag[:4], [1.2, 1.2, 0., 7.5])

        baseline = self.tracker(CORRIDOR_TRACK_CONTROLS=True)
        baseline._load_corridor((np.zeros((4, 2)), np.full(4, .4)), np.zeros((4, 4)))
        baseline_diag = np.diag(baseline.solver.cost_set.call_args_list[0].args[2])
        np.testing.assert_array_equal(baseline_diag[4:6], [0.01, 1.0])

    def test_zero_radius_corridor_is_rejected_by_loader_and_clamped_at_tail(self):
        tracker = self.tracker()
        with self.assertRaisesRegex(ValueError, 'radii must be positive'):
            tracker._load_corridor((np.zeros((4, 2)), np.array([.4, .4, 0., .4])), np.zeros((4, 4)))
        tracker.solver.set_flat.assert_not_called()

        with self.assertRaisesRegex(ValueError, 'horizon start'):
            clamp_corridor_tail((np.zeros((4, 2)), np.array([0., .4, .4, .4])))
        centers = np.column_stack((np.arange(4.), np.zeros(4)))
        (clamped_c, clamped_r), first_invalid = clamp_corridor_tail(
            (centers, np.array([.4, .3, 0., .5])))
        self.assertEqual(first_invalid, 2)
        np.testing.assert_allclose(clamped_c, [[0., 0.], [1., 0.], [1., 0.], [1., 0.]])
        np.testing.assert_allclose(clamped_r, [.4, .3, .3, .3])

    def test_align_corridor_horizon_shifts_and_holds_terminal_ball(self):
        cfg = c.MPPIConfig(H=3, DT=0.05, CORRIDOR_MAX_SHIFT_STEPS=2)
        states = np.column_stack((np.arange(4.), np.zeros(4), np.zeros(4), np.full(4, 2.)))
        controls = np.column_stack((np.arange(3.), np.arange(3.) * 0.1))
        centers = states[:, :2]
        radii = np.array([.5, .4, .3, .2])
        shifted_s, shifted_u, (shifted_c, shifted_r), k0, first_invalid = align_corridor_horizon(
            states, controls, (centers, radii), elapsed_s=0.11, cfg=cfg)
        self.assertEqual(k0, 2)
        self.assertIsNone(first_invalid)
        np.testing.assert_allclose(shifted_s[:, 0], [2., 3., 3., 3.])
        np.testing.assert_allclose(shifted_u[:, 0], [2., 2., 2.])
        np.testing.assert_allclose(shifted_c[:, 0], [2., 3., 3., 3.])
        np.testing.assert_allclose(shifted_r, [.3, .2, .2, .2])

    def test_corridor_age_limit_includes_boundary_and_rejects_older_plans(self):
        cfg = c.MPPIConfig(H=5, DT=.05, CORRIDOR_MAX_PLAN_AGE_S=.2,
                           CORRIDOR_MAX_SHIFT_STEPS=4)
        states = np.column_stack((np.arange(6.), np.zeros((6, 2)), np.ones(6)))
        controls = np.zeros((5, 2))
        corridor = states[:, :2], np.full(6, .4)
        for continuous in (False, True):
            for age in (0., .1, .199, .2):
                align_corridor_horizon(states, controls, corridor, age, cfg,
                                       continuous=continuous)
            with self.assertRaisesRegex(ValueError, 'Corridor plan age .* exceeds'):
                align_corridor_horizon(states, controls, corridor,
                                       np.nextafter(.2, np.inf), cfg, continuous=continuous)
        # Shift clamping alone deliberately retains its old, uncapped-age behavior.
        align_corridor_horizon(states, controls, corridor, 10.,
                               c.replace(cfg, CORRIDOR_MAX_PLAN_AGE_S=0.))

    def test_radius_reevaluation_uses_supplied_grid_snapshot(self):
        cfg = c.MPPIConfig(H=3, CORRIDOR_MAX_PLAN_AGE_S=.2)
        states = np.column_stack((np.arange(4.) * .05, np.zeros((4, 2)), np.ones(4)))
        controls = np.zeros((3, 2))
        corridor = states[:, :2], np.full(4, .5)
        grid = (np.full((10, 10), .4), np.array([-5, -5]), .1, .2, .7, True)
        _, _, (_, radii), _, _ = align_corridor_horizon(
            states, controls, corridor, .1, cfg, grid_snapshot=grid)
        np.testing.assert_allclose(radii, .2)

    def test_stage0_dt_cmd_updates_slew_bound_and_read_controls_check(self):
        tracker = self.tracker(MIN_ACCEL=-3., MAX_ACCEL=3., MIN_STEER=-.35, MAX_STEER=.35)
        tracker.max_steer_rate = 2.0
        tracker._stage0_slew_dt = tracker.cfg.DT
        tracker._load_speed_bounds = Mock()
        tracker._load_tracking_targets = Mock()
        tracker._load_reference(np.zeros(6), np.zeros((4, 6)), np.zeros((3, 2)), np.zeros((4, 4)),
                                stage0_dt=0.02)
        calls = tracker.solver.constraints_set.call_args_list
        self.assertEqual(calls[0].args[:2], (0, 'lh'))
        np.testing.assert_allclose(calls[0].args[2], [-0.04])
        np.testing.assert_allclose(calls[1].args[2], [0.04])

        tracker.solver.get_flat.return_value = np.array([0., 0.05, 0., 0.05, 0., 0.05])
        with self.assertRaisesRegex(RuntimeError, 'stage-0 steering slew'):
            tracker._read_controls(np.zeros(2), stage0_dt=0.02)
        np.testing.assert_allclose(tracker._read_controls(np.zeros(2), stage0_dt=0.05)[0], [0., 0.05])


class AsyncSteeringHistoryTest(unittest.TestCase):
    def test_substep_reversal_and_stop_are_replayed_at_actual_publish_times(self):
        cfg = c.MPPIConfig(DT=.05, STEERING_DELAY_S=.02)
        history = c.SentSteeringHistory(cfg.steering_delay_steps, cfg.DT, cfg.STEERING_DELAY_S)
        history.record(0, .2)  # active at left edge, even though published earlier
        history.record(90_000_000, -.2)
        history.record(95_000_000, 0.)  # stop command cancels steering when it arrives
        measured = np.array([0., 0., 0., 2.])
        predicted = history.predict_at_actuation(measured, 100_000_000, cfg)
        self.assertAlmostEqual(predicted[2], 2*.005*np.tan(.2)/cfg.WB)
        self.assertGreater(predicted[1], 0.)
        self.assertAlmostEqual(predicted[0], .04, places=4)
        np.testing.assert_array_equal(measured, [0., 0., 0., 2.])

    def test_no_history_is_neutral_and_zero_delay_does_not_advance_pose(self):
        cfg = c.MPPIConfig(STEERING_DELAY_S=.18)
        history = c.SentSteeringHistory(cfg.steering_delay_steps, cfg.DT, cfg.STEERING_DELAY_S)
        measured = np.array([1., 0., 0., 2.])
        np.testing.assert_allclose(history.predict_at_actuation(measured, 0, cfg), [1.36, 0., 0., 2.])
        np.testing.assert_array_equal(history.predict_at_actuation(measured, 0, c.MPPIConfig()), measured)


class DelayCompensationTest(unittest.TestCase):
    def test_zero_delay_leaves_state(self):
        x0 = np.array([1., 2., .3, 2.])
        np.testing.assert_array_equal(c.compensate_delay(x0, [1., .1], c.MPPIConfig()), x0)

    def test_predicts_motion_under_applied_command(self):
        cfg = c.MPPIConfig(MAX_SPEED=6., DELAY_COMPENSATION=0.1)
        np.testing.assert_allclose(c.compensate_delay(np.array([0., 0., 0., 2.]), [0., 0.], cfg),
                                   [0.2, 0., 0., 2.], atol=1e-9)
        turning = c.compensate_delay(np.array([0., 0., 0., 2.]), [1., 0.2], cfg)
        self.assertGreater(turning[2], 0.)
        self.assertAlmostEqual(turning[3], 2.1)


class NodeCorridorTest(unittest.TestCase):
    def make_node(self, reference='corridor'):
        node = object.__new__(c.MPPI)
        node.config, node.tracker_reference = c.MPPIConfig(H=2), reference
        node.lap_adapter = None
        node.tracker = Mock()
        node.tracker.solve.return_value = np.array([[0.5, 0.1], [0.4, 0.2]])
        node._last_tracker_action = np.zeros(2)
        node.control_state = c.ControllerState(jax.random.PRNGKey(0), jnp.zeros((2, 2)), jnp.ones((2, 2)))
        node.publish_top_paths_enabled = node.publish_selected_paths_enabled = False
        node.publish_corridor_enabled = False
        node.publish_occupancy_grid_enabled = False
        node._publish_drive, node._publish_stop, node.get_logger = Mock(), Mock(), Mock()
        corridor = (np.zeros((3, 2)), np.full(3, .5))
        result = Mock(state=node.control_state, grid=None, reference=np.ones((3, 4)), top_paths=None)
        node._plan_for_tracker = Mock(return_value=(result, np.zeros((3, 4)),
                                                    corridor if reference == 'corridor' else None))
        return node

    def observation(self):
        return c.ControlObservation(np.array([0., 0., 0., 1.], np.float32), None, 0.05, False)

    def test_corridor_payload_uses_mppi_nominal_without_spline_projection(self):
        node = self.make_node()
        nominal = jnp.array([[0., 0., .2, 1.], [.1, .1, .3, 1.1], [.2, .1, .3, 1.2]])
        result = c.ControlResult(node.control_state, None, jnp.zeros(2), None)
        balls = (nominal[:, :2], jnp.full(3, .5))
        with patch.object(c, 'tracking_control_step', return_value=(result, nominal)), \
                patch.object(c, 'plan_corridor', return_value=balls):
            output, seed, _ = c.corridor_control_step.__wrapped__(
                node.control_state, self.observation(), None, None, node.config, jnp.zeros(3))
        np.testing.assert_array_equal(output.reference, nominal)
        np.testing.assert_array_equal(seed, nominal)

    def test_corridor_mode_preserves_mppi_targets_and_feeds_back(self):
        node = self.make_node()
        node._track_and_publish(self.observation(), None)
        args = node.tracker.solve.call_args.args
        np.testing.assert_array_equal(args[4], np.ones((3, 4)))  # MPPI targets; XY/yaw unweighted
        np.testing.assert_array_equal(args[5][1], np.full(3, .5))  # corridor radii
        np.testing.assert_allclose(node.control_state.U, [[0.5, 0.1], [0.4, 0.2]])  # Alg. 1
        np.testing.assert_array_equal(node._publish_drive.call_args.args[0], [0.5, 0.1])

    def test_profiled_tracker_waits_for_plan_and_feedback(self):
        node = self.make_node()
        node.profiler = c.StageProfiler(True)
        with patch.object(node.profiler, 'wait') as wait:
            node._track_and_publish(self.observation(), None)
        self.assertEqual(wait.call_count, 2)
        stages = node.profiler.drain()
        for stage in ('gpu.plan_complete', 'host.plan_readback', 'mpc.total',
                      'host.feedback_upload', 'host.drive_publish', 'host.path_debug'):
            self.assertIn(stage, stages)

    def test_other_modes_leave_mppi_mean_alone(self):
        node = self.make_node('spline')
        node._track_and_publish(self.observation(), None)
        self.assertIsNone(node.tracker.solve.call_args.args[5])
        np.testing.assert_allclose(node.control_state.U, 0.)

    def test_failed_solve_stops(self):
        node = self.make_node()
        node.tracker.solve.side_effect = RuntimeError('solve failed')
        node._track_and_publish(self.observation(), None)
        node._publish_stop.assert_called_once()
        node._publish_drive.assert_not_called()

    def test_invalid_corridor_stops_without_feeding_back_controls(self):
        node = self.make_node()
        node.tracker.solve.side_effect = ValueError('Invalid corridor')
        node._track_and_publish(self.observation(), None)
        node._publish_stop.assert_called_once()
        node._publish_drive.assert_not_called()
        np.testing.assert_array_equal(node.control_state.U, 0.)

    def test_feedback_flag_and_async_mode_skip_warm_start_feedback(self):
        for override in (dict(CORRIDOR_FEEDBACK=False), dict(CORRIDOR_ASYNC=True)):
            node = self.make_node()
            node.config = c.MPPIConfig(H=2, **override)
            node._feed_back_smoothed(np.array([[0.5, 0.1], [0.4, 0.2]]),
                                     (np.zeros((3, 2)), np.full(3, .5)))
            np.testing.assert_array_equal(node.control_state.U, 0.)

    def test_kinematic_speed_setpoint_scales_with_command_interval(self):
        cfg = c.MPPIConfig(MAX_SPEED=6., DT=0.05)
        self.assertAlmostEqual(c.kinematic_speed_setpoint(1.0, 1.0, 2.0, cfg, dt=0.02), 1.04)


class AsyncCorridorTest(unittest.TestCase):
    def test_async_planner_coalesces_submissions_preserves_reset_and_records_viz(self):
        import threading
        import time
        import types

        cfg = c.MPPIConfig(H=2, DT=0.05, CORRIDOR_ASYNC=True)
        state = c.ControllerState(jax.random.PRNGKey(0), jnp.zeros((2, 2)), jnp.ones((2, 2)))
        grid = Mock(occ=np.zeros((2, 2), dtype=np.float32), origin_m=np.zeros(2))
        path_publisher = Mock()
        path_publisher.corridor.try_record.return_value = True
        started = threading.Event()
        release = threading.Event()
        observed_resets = []

        def fake_plan(ctrl_state, planning, course, current_grid, plan_cfg, scan_pose, *,
                      export_top_paths=False):
            observed_resets.append(bool(planning.reset))
            started.set()
            release.wait(timeout=2.0)
            nominal = np.zeros((plan_cfg.H + 1, 4), dtype=np.float32)
            nominal[:, 0] = np.arange(plan_cfg.H + 1, dtype=np.float32)
            nominal[:, 3] = 1.5
            corridor = (nominal[:, :2].copy(), np.full(plan_cfg.H + 1, 0.4, dtype=np.float32))
            result = c.ControlResult(ctrl_state, current_grid, jnp.zeros(2), None,
                                     selection_metrics=np.array([1, 0, 0, 0]))
            return result, nominal, corridor

        x = np.linspace(0., 5., 20, dtype=np.float32)
        course = np.column_stack((x, np.zeros_like(x), np.zeros_like(x), np.full_like(x, 1.5)))
        planner = c.AsyncCorridorPlanner(
            state, grid, course, cfg, plan_fn=fake_plan, path_publisher=path_publisher,
            publish_selected=True, publish_corridor=True)
        planner.start()
        try:
            obs1 = c.ControlObservation(np.array([0., 0., 0., 1.], np.float32), None, 0.02, False)
            obs2 = c.ControlObservation(np.array([0., 0., 0., 1.], np.float32), None, 0.02, True)
            obs3 = c.ControlObservation(np.array([0., 0., 0., 1.], np.float32), None, 0.02, False)
            planner.submit(obs1, obs1.x0, 100_000_000)
            self.assertTrue(started.wait(timeout=2.0))
            planner.submit(obs2, obs2.x0, 200_000_000)
            planner.submit(obs3, obs3.x0, 300_000_000)
            release.set()
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                snap = planner.latest_plan()
                if snap is not None and snap.sequence >= 2:
                    break
                time.sleep(0.01)
            snap = planner.latest_plan()
            self.assertIsNotNone(snap)
            self.assertEqual(snap.sequence, 2)
            self.assertEqual(observed_resets, [False, True])
            self.assertEqual(path_publisher.history.try_record.call_count, 2)
            path_publisher.corridor.try_record.assert_called_once()
        finally:
            release.set()
            planner.stop()

    def test_async_mpc_tick_aligns_horizon_publishes_drive_and_stops_on_invalid_start(self):
        import time
        import types

        node = object.__new__(c.MPPI)
        node.config = c.MPPIConfig(H=3, DT=0.05, CORRIDOR_ASYNC=True, CORRIDOR_MAX_SHIFT_STEPS=2,
                                   CORRIDOR_MAX_PLAN_AGE_S=.2,
                                   STEERING_DELAY_S=0.075, DELAY_COMPENSATION=0.5)
        node.lap_adapter = None
        node._steering_history = c.SentSteeringHistory(2, 0.05, 0.075)
        node._steering_history.record(1_000_000_000, 0.2)
        node.tracker_reference = 'corridor'
        node.tracker = Mock()
        node.tracker.solve.return_value = np.array([[1.0, 0.1], [0.5, 0.05], [0.0, 0.0]])
        node._last_tracker_action = np.zeros(2)
        node._last_tracker_action_mono = time.monotonic() - 0.02
        node._last_drive_command = np.array([0.0, 1.0])
        node._last_mpc_solve_mono = None
        node._latest_odom_stamp = None
        node._latest_scan = types.SimpleNamespace(stamp=None)
        node._control_latencies = []
        node._control_periods = []
        node._last_control_start = None
        node._stats_window_start = None
        node._async_stats = c.AsyncMetricRecorder()
        node.profiler = c.StageProfiler(False)
        node.waypoints = np.array([[0., 0., 0., 2.]])
        node.metrics = Mock()
        node._publish_drive = Mock()
        node._publish_stop = Mock()
        node.get_logger = Mock()
        obs = c.ControlObservation(np.array([0., 0., 0., 1.], np.float32), None, 0.02, False)
        node._prepare_control_observation = Mock(return_value=obs)

        states = np.column_stack((np.arange(4.), np.zeros(4), np.zeros(4), np.full(4, 2.)))
        controls = np.zeros((3, 2))
        snapshot = c.CorridorPlanSnapshot(
            states, controls, (states[:, :2].copy(), np.full(4, 0.4)),
            time.monotonic() - 0.06, 1_000_000_000, 1, np.array([1, 0, 0, 0]), 5.0)
        node._async_planner = Mock()
        node._async_planner.latest_plan.return_value = snapshot

        node._async_mpc_tick(types.SimpleNamespace(nanoseconds=1_060_000_000))
        solve_args = node.tracker.solve.call_args.args
        solve_kwargs = node.tracker.solve.call_args.kwargs
        submitted = node._async_planner.submit.call_args.args[0]
        np.testing.assert_array_equal(solve_args[0], submitted.x0)
        self.assertAlmostEqual(solve_args[0][2], 0.06 * np.tan(0.2) / node.config.WB)
        np.testing.assert_array_equal(submitted.scan_pose, obs.x0[:3])
        self.assertIsNone(submitted.steering_prefix)
        np.testing.assert_array_equal(submitted.previous_control, [0., 0.])
        np.testing.assert_allclose(solve_args[1][:, 0], [1., 2., 3., 3.])
        self.assertLessEqual(solve_kwargs['dt_cmd'], 0.05)
        self.assertGreater(solve_kwargs['dt_cmd'], 0.0)
        node._publish_drive.assert_called_once()
        self.assertAlmostEqual(node._publish_drive.call_args.kwargs['dt'], solve_kwargs['dt_cmd'])
        node._publish_stop.assert_not_called()

        bad_snapshot = c.CorridorPlanSnapshot(
            states, controls, (states[:, :2].copy(), np.array([0., 0.4, 0.4, 0.4])),
            time.monotonic(), 2_000_000_000, 2, np.array([1, 0, 0, 0]), 5.0)
        node._async_planner.latest_plan.return_value = bad_snapshot
        node._async_mpc_tick(types.SimpleNamespace(nanoseconds=2_000_000_000))
        previous = node._async_planner.submit.call_args.args[0].previous_control
        self.assertEqual(previous.dtype, np.float32)
        np.testing.assert_allclose(previous, [1., .1])
        node._publish_stop.assert_called_once()

        # A geometrically valid but expired plan must stop before invoking MPC.
        node.tracker.solve.reset_mock()
        node._publish_drive.reset_mock()
        node._publish_stop.reset_mock()
        node._async_planner.latest_plan.return_value = c.replace(snapshot, plan_mono=4.799)
        with patch.object(c.time, 'monotonic', return_value=5.):
            node._async_mpc_tick(types.SimpleNamespace(nanoseconds=3_000_000_000))
        node.tracker.solve.assert_not_called()
        node._publish_drive.assert_not_called()
        node._publish_stop.assert_called_once()
        self.assertIn('Corridor plan age', node.get_logger.return_value.error.call_args.args[0])


if __name__ == '__main__':
    unittest.main()
