"""Fused controller tests, runnable without ROS or CUDA.

Load unchanged controller definitions while excluding ROS imports. This keeps
numerical tests usable on simulation-only developer machines.
"""
import ast
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import jax
import jax.numpy as jnp
import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))


def load_controller():
    path = SCRIPTS / 'mppi_node.py'
    tree = ast.parse(path.read_text(), filename=str(path))
    allowed = {'collections', 'dataclasses', 'functools', 'typing', 'time', 'threading',
               'jax', 'jax.numpy', 'numpy', 'utils', 'occupancy_grid', 'controller_config',
               'dynamic_bicycle', 'selected_path_publisher', 'os', 'quintic_spline',
               'corridor', 'stage_profiler', 'lap_adapter'}
    tree.body = [node for node in tree.body
                 if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                 or isinstance(node, ast.ImportFrom) and node.module in allowed
                 or isinstance(node, ast.Import)
                 and all(alias.name in allowed for alias in node.names)]
    module = types.ModuleType('_test_mppi_node')
    module.Node = object
    sys.modules[module.__name__] = module
    exec(compile(tree, str(path), 'exec'), module.__dict__)
    return module


controller = load_controller()


class ControlStepTest(unittest.TestCase):
    def setUp(self):
        # legacy parity reconstructs the linear reference on an open line
        self.cfg = controller.MPPIConfig(H=5, T=8, REFERENCE='linear')
        self.grid = controller.og.OccupancyGrid.create(
            width=2.0, height=2.0, resolution=0.2,
            num_beams=21, distance_cap=0.2, inflation_radius=0.1)
        x = np.linspace(0, 5, 51, dtype=np.float32)
        self.course = controller.make_course(
            np.column_stack((x, x * 0, x * 0, x * 0 + 2)))
        self.reference = jax.device_put(
            controller.build_reference(jnp.array([0., 0., 0.1, 1.]), self.course, self.cfg))
        self.state = controller.ControllerState(
            jax.random.PRNGKey(7),
            jnp.full((self.cfg.H, self.cfg.NU), 0.05),
            jnp.broadcast_to(jnp.array(self.cfg.U_STD), (self.cfg.H, self.cfg.NU)))
        self.observation = controller.ControlObservation(
            jnp.array([0., 0., 0.1, 1.]), jnp.full((21,), 3.),
            jnp.float32(0.017), jnp.bool_(False))

    def legacy_step(self, state, obs, cfg):
        # Independent reconstruction of the former callback's compute path.
        U, std = state.U, state.U_std
        if bool(obs.reset):
            U = jnp.zeros_like(U)
            std = jnp.broadcast_to(jnp.array(cfg.U_STD), std.shape)
        U = controller.shift_sequence(U, obs.elapsed, U[-1], cfg.DT)
        if cfg.COV_UPDATE:
            std = controller.shift_sequence(std, obs.elapsed, jnp.array(cfg.U_STD), cfg.DT)
        grid = self.grid.from_scan(obs.ranges)
        ref = controller.calc_interpolated_ref_trajectory_gpu(
            obs.x0[0], obs.x0[1], *self.course.waypoints.T, cfg.DT, cfg.H,
            v0=obs.x0[3], max_accel=cfg.MAX_ACCEL)
        key, subkey = jax.random.split(state.key)
        if cfg.COV_UPDATE:
            U, std, samples, weights, _ = controller.mppi_step_cov(
                subkey, U, std, obs.x0, ref, cfg, grid)
        else:
            U, samples, weights, _ = controller.mppi_step(
                subkey, U, obs.x0, ref, cfg, grid)
        return controller.ControllerState(key, U, std), grid, ref, samples, weights

    def test_parity_and_visualization(self):
        for covariance in (False, True):
            cfg = controller.replace(self.cfg, COV_UPDATE=covariance)
            state = self.state
            for elapsed, reset in ((0., False), (0.017, False), (0.05, True)):
                obs = self.observation._replace(
                    elapsed=jnp.float32(elapsed), reset=jnp.bool_(reset))
                expected, grid, ref, samples, weights = self.legacy_step(state, obs, cfg)
                for export_path in (False, True):
                    with self.subTest(covariance=covariance, elapsed=elapsed,
                                      reset=reset, export_path=export_path):
                        host_ref = controller.build_reference(obs.x0, self.course, cfg)
                        result = controller.control_step(
                            state, obs, host_ref, self.grid, cfg, export_path=export_path)
                        for actual, wanted in zip(result.state, expected):
                            np.testing.assert_allclose(actual, wanted, rtol=2e-5, atol=2e-5)
                        np.testing.assert_allclose(result.action, expected.U[0], atol=2e-5)
                        np.testing.assert_array_equal(result.grid.occ, grid.occ)
                        np.testing.assert_allclose(result.grid.free_distance, grid.free_distance)
                        if export_path:
                            np.testing.assert_allclose(result.path_xy, controller.simulate(
                                obs.x0, result.state.U, cfg)[:, :2], atol=2e-5)
                        else:
                            self.assertIsNone(result.path_xy)
                state = expected

    def test_resident_dispatch_requires_no_host_transfers(self):
        for export_path in (False, True):
            args = (self.state, self.observation, self.reference, self.grid, self.cfg)
            jax.block_until_ready(controller.control_step(*args, export_path=export_path))
            with jax.transfer_guard('disallow'):
                result = controller.control_step(*args, export_path=export_path)
                jax.block_until_ready(result)
            self.assertEqual(result.action.devices(), self.state.U.devices())
            self.assertEqual(result.selection_metrics.devices(), self.state.U.devices())
            self.assertEqual(result.selection_metrics.shape, (4,))
            self.assertEqual(int(result.selection_metrics[:3].sum()), 1)

    def test_raceline_size_change_does_not_recompile_control_step(self):
        cfg = controller.replace(self.cfg, REFERENCE='quintic')
        controller.control_step.clear_cache()
        courses = []
        for count in (21, 51, 137):
            x = np.linspace(0, 10, count, dtype=np.float32)
            # Closed loop with distinct consecutive points for quintic spline fitting.
            theta = np.linspace(0, 2 * np.pi, count, endpoint=False, dtype=np.float32)
            courses.append(controller.make_course(np.column_stack((
                5 * np.cos(theta), 5 * np.sin(theta), theta + np.pi / 2, np.full_like(x, 2.0)))))
        for index, course in enumerate(courses):
            ref = controller.build_reference(self.observation.x0, course, cfg)
            jax.block_until_ready(controller.control_step(
                self.state, self.observation, ref, self.grid, cfg))
            self.assertEqual(controller.control_step._cache_size(), 1, msg=f'index={index}')


class DeviceSelectionTest(unittest.TestCase):
    def make_node(self, use_cpu):
        node = object.__new__(controller.MPPI)
        node.declare_parameter = Mock()
        node.get_parameter = Mock(return_value=types.SimpleNamespace(value=use_cpu))
        node.get_logger = Mock()
        return node

    def test_explicit_backend_selection(self):
        for use_cpu, backend in ((True, 'cpu'), (False, 'gpu')):
            with self.subTest(use_cpu=use_cpu):
                node = self.make_node(use_cpu)
                device = object()
                with patch.object(jax, 'devices', return_value=[device]) as devices, \
                        patch.object(jax.config, 'update') as update:
                    node._configure_device()
                node.declare_parameter.assert_called_once_with('use_cpu', False)
                devices.assert_called_once_with(backend)
                update.assert_called_once_with('jax_default_device', device)
                self.assertIs(node.device, device)

    def test_gpu_unavailable_does_not_fall_back(self):
        node = self.make_node(False)
        with patch.object(jax, 'devices', side_effect=RuntimeError('no GPU')) as devices:
            with self.assertRaisesRegex(RuntimeError, 'use_cpu:=true'):
                node._configure_device()
        devices.assert_called_once_with('gpu')

    def test_empty_backend_fails(self):
        node = self.make_node(False)
        with patch.object(jax, 'devices', return_value=[]):
            with self.assertRaisesRegex(RuntimeError, 'No JAX gpu devices'):
                node._configure_device()


class DynamicFeasibilityAndEnvelopeCostTest(unittest.TestCase):
    def setUp(self):
        self.cfg = controller.MPPIConfig(
            DYNAMICS='dynamic', H=5, T=6, MAX_SPEED=3.0, MAX_SIDESLIP=0.05,
            ENVELOPE_WEIGHT=100.0, REFERENCE='linear',
        )
        self.grid = controller.og.OccupancyGrid.create(
            width=2.0, height=2.0, resolution=0.2,
            num_beams=21, distance_cap=0.2, inflation_radius=0.1)
        x = np.linspace(0, 5, 51, dtype=np.float32)
        course = controller.make_course(np.column_stack((x, x * 0, x * 0, x * 0 + 2.0)))
        self.x0 = jnp.array([0., 0., 0., 2.0, 0.5, 0., 0., 2.0])  # beta ~ 0.245 > 0.05
        self.ref = controller.build_reference(self.x0, course, self.cfg)

    def test_total_cost_includes_envelope_penalty(self):
        U = jnp.zeros((self.cfg.H, self.cfg.NU))
        X = controller.simulate(self.x0, U, self.cfg)
        parts = controller.cost_components(X, U, self.ref, self.cfg, self.grid)
        self.assertGreater(float(jnp.sum(parts['envelope'])), 0.0)
        no_env_cfg = controller.replace(self.cfg, ENVELOPE_WEIGHT=0.0)
        parts_no_env = controller.cost_components(X, U, self.ref, no_env_cfg, self.grid)
        np.testing.assert_allclose(
            controller.total_cost(parts) - controller.total_cost(parts_no_env),
            parts['envelope'], rtol=1e-5, atol=1e-5)

    def test_disable_flag_skips_hard_feasibility_bounds(self):
        obs = controller.ControlObservation(
            self.x0, jnp.full((21,), 3.), jnp.float32(0.05), jnp.bool_(False))
        state = controller.ControllerState(
            jax.random.PRNGKey(0),
            jnp.zeros((self.cfg.H, self.cfg.NU)),
            jnp.broadcast_to(jnp.array(self.cfg.U_STD), (self.cfg.H, self.cfg.NU)))

        strict_res = controller.control_step(state, obs, self.ref, self.grid, self.cfg)
        self.assertFalse(bool(strict_res.feasible))

        soft_cfg = controller.replace(self.cfg, DYNAMIC_FEASIBILITY_CHECK=False)
        soft_res = controller.control_step(state, obs, self.ref, self.grid, soft_cfg)
        self.assertTrue(bool(soft_res.feasible))
        self.assertFalse(bool(soft_res.selection_metrics[3]))  # fallback_used

        bad_state = state._replace(U=jnp.full((self.cfg.H, self.cfg.NU), jnp.nan))
        bad_out = controller.select_control_outputs(
            controller.OptimizationResult(bad_state, None, None),
            obs, self.ref, self.grid, soft_cfg, export_path=False)
        self.assertFalse(bool(bad_out.feasible))


class ScanCallbackStartupTest(unittest.TestCase):
    def test_scan_callback_waits_for_first_odometry_without_error(self):
        node = object.__new__(controller.MPPI)
        logger = Mock()
        node.get_logger = Mock(return_value=logger)
        node.get_clock = Mock(return_value=types.SimpleNamespace(
            now=lambda: types.SimpleNamespace(nanoseconds=1_000_000_000)))
        node._max_scan_age_s = 0.2
        node._latest_odom = None
        node._latest_odom_stamp = None
        node._last_sensor_clock_ns = None
        node._scan_cache = Mock()
        node._publish_stop = Mock()

        node.scan_callback(object())

        node._scan_cache.accept.assert_not_called()
        logger.error.assert_not_called()
        logger.info.assert_called_once()


if __name__ == '__main__':
    unittest.main()
