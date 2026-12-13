#!/usr/bin/env python3
"""Stein Variational MPC (Lambert et al., CoRL 2020) for the kinematic car.

Vehicle model, bounded AR(1) sampling, route seed and cost are taken from the
final-race MPPI node (ese-6150-final-race-group-10, mppi_node.py). In place of one
MPPI mean, SVMPC keeps M particles, each a control sequence with its own
sampling std. Each tick:

  1. sample N perturbations around every particle and roll them out,
  2. likelihood gradient of each particle from its weighted samples (the MPPI step),
  3. SVGD: kernel-smoothed gradients plus a repulsive term keep particles apart,
  4. per-particle std update from its weighted sample variance,
  5. apply the first input of the lowest-cost particle.

With M = 1 and one SVGD step this reduces to MPPI with a covariance update.
Pure JAX, no ROS: svmpc_step() is the controller, run this file for a demo.
"""
from dataclasses import dataclass
from functools import partial
from typing import NamedTuple
import math
import time

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class SVMPCConfig:
    NX: int = 4  # state [x, y, yaw, v]
    NU: int = 2  # input [accel, steering]
    H: int = 60  # horizon length (3 s: sees a dead end in time to go around)
    DT: float = 0.05  # rollout step [s]

    # SVMPC
    M: int = 8  # particles (control sequences)
    N: int = 128  # samples per particle
    SVGD_ITERS: int = 1  # SVGD steps per tick
    STEP_SIZE: float = 1.0  # SVGD step; 1 = full MPPI step for an isolated particle
    REPULSION: float = 1.0  # scale of the repulsive kernel-gradient term
    PARTICLE_SPREAD: float = 0.25  # [rad] steering bias range of the seed particles
    SPREAD_TIME: float = 0.5  # [s] how long the seed particles hold their bias
    RESEED_WEIGHT: float = 1e-3  # particles with less posterior weight are re-seeded

    # Sampling (as in the MPPI node)
    LAMBDA: float = 0.1  # temperature on range-normalized cost
    U_STD: tuple = (1.5, 0.15)  # initial / max std [a, delta]
    U_STD_MIN: tuple = (0.3, 0.03)  # std floor
    NOISE_RHO: float = 0.9  # AR(1) noise correlation between steps
    COV_UPDATE: bool = True  # adapt each particle's std
    COV_ALPHA: float = 0.5  # blend of the new std

    # Route seed: pure pursuit toward the reference, blended into curvature feed-forward
    SEED_LOOKAHEAD: float = 0.4  # [s] along the reference
    SEED_MIN_LOOKAHEAD: float = 0.5  # [m] floor of the pure-pursuit distance
    SEED_BLEND_TIME: float = 0.3  # [s] time constant of the blend

    # Cost [lateral, yaw, speed]
    Q: tuple = (20.0, 20.0, 20.0)
    # Obstacles (LiDAR): clearance is from the body rectangle to the nearest scan point.
    OBSTACLE_WEIGHT: float = 50.0  # per step, at the full INFLATION depth (quadratic)
    INFLATION: float = 0.15  # [m] soft margin kept from obstacles
    CONTACT_MARGIN: float = 0.03  # [m] closer counts as contact (model and scan error)
    CONTACT_COST: float = 5000.0  # first contact at the start; less the later it comes
    SAFE_TIME: float = 1.0  # [s] the command's particle must be contact-free this long

    # Vehicle
    WB: float = 0.333
    LENGTH: float = 0.58  # body, for clearance [m]
    WIDTH: float = 0.31
    REAR_OVERHANG: float = 0.125  # body behind the rear axle [m]
    UNDERSTEER: float = 0.0  # turning length = WB + k v^2 [m/(m/s)^2]; 0 = kinematic
    MAX_LAT_ACCEL: float = math.inf
    STEERING_DELAY_S: float = 0.0
    MIN_STEER: float = -0.35
    MAX_STEER: float = 0.35
    MIN_ACCEL: float = -2.5
    MAX_ACCEL: float = 2.5
    MIN_SPEED: float = 0.0  # < 0 allows reversing out where no forward arc clears
    MAX_SPEED: float = 2.0

    @property
    def steering_delay_steps(self):
        return math.floor(self.STEERING_DELAY_S / self.DT + 0.5)

    def __post_init__(self):
        if self.M < 1 or self.N < 2 or self.H < 1:
            raise ValueError('need M >= 1, N >= 2, H >= 1')
        if self.SVGD_ITERS < 1 or self.STEP_SIZE <= 0:
            raise ValueError('need svgd_iters >= 1 and step_size > 0')
        if self.steering_delay_steps >= self.H:
            raise ValueError('steering delay must be shorter than the horizon')


# ---------------------------------------------------------------- vehicle model (from MPPI node)

def dynamics(x, u, cfg):
    """Bicycle with understeer and a grip limit: x [x, y, yaw, v], u [a, delta]."""
    _, _, yaw, v = x
    a, delta = u
    grip = cfg.MAX_LAT_ACCEL / jnp.maximum(jnp.abs(v), 0.1)
    yaw_rate = jnp.clip(v * jnp.tan(delta) / (cfg.WB + cfg.UNDERSTEER * v ** 2), -grip, grip)
    return jnp.array([v * jnp.cos(yaw), v * jnp.sin(yaw), yaw_rate, a])


def step(x, u, cfg):
    """RK4 over DT, accel bounded so the speed stays in range."""
    lower = jnp.minimum(cfg.MAX_ACCEL, (cfg.MIN_SPEED - x[3]) / cfg.DT)
    upper = jnp.maximum(cfg.MIN_ACCEL, (cfg.MAX_SPEED - x[3]) / cfg.DT)
    u = u.at[0].set(jnp.clip(jnp.clip(u[0], cfg.MIN_ACCEL, cfg.MAX_ACCEL), lower, upper))
    dt = cfg.DT
    k1 = dynamics(x, u, cfg)
    k2 = dynamics(x + 0.5 * dt * k1, u, cfg)
    k3 = dynamics(x + 0.5 * dt * k2, u, cfg)
    k4 = dynamics(x + dt * k3, u, cfg)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def apply_steering_delay(U, steering_prefix, steps):
    """Steering applied at each step: commands already sent, then U."""
    if steps == 0:
        return U
    if steering_prefix is None or steering_prefix.shape != (steps,):
        raise ValueError('steering prefix must contain one command per delay step')
    return U.at[:, 1].set(jnp.concatenate((steering_prefix, U[:-steps, 1])))


def simulate(x0, U, cfg, steering_prefix=None):
    """States x_0 ... x_H, shape (H+1, NX)."""
    def f(x, u):
        x = step(x, u, cfg)
        return x, x

    _, states = jax.lax.scan(f, x0, apply_steering_delay(U, steering_prefix, cfg.steering_delay_steps))
    return jnp.concatenate((x0[None], states), axis=0)


# ---------------------------------------------------------------- cost

def tracking_cost(X, ref, cfg):
    """Per-step lateral, heading and speed error to the time-indexed reference (H,)."""
    q_lat, q_yaw, q_speed = cfg.Q
    err = X[1:] - ref[1:]
    yaw_ref = ref[1:, 2]
    lateral = -jnp.sin(yaw_ref) * err[:, 0] + jnp.cos(yaw_ref) * err[:, 1]
    yaw_err = jnp.arctan2(jnp.sin(err[:, 2]), jnp.cos(err[:, 2]))
    return q_lat * lateral ** 2 + q_yaw * yaw_err ** 2 + q_speed * err[:, 3] ** 2


def clearance_along(X, points, cfg):
    """Distance from the car's body rectangle to the nearest scan point at each step (H,)."""
    c, s = jnp.cos(X[1:, 2])[:, None], jnp.sin(X[1:, 2])[:, None]
    dx = points[None, :, 0] - X[1:, None, 0]
    dy = points[None, :, 1] - X[1:, None, 1]
    ahead = c * dx + s * dy - (cfg.LENGTH / 2 - cfg.REAR_OVERHANG)  # from the body center
    left = -s * dx + c * dy
    outside = jnp.hypot(jnp.maximum(jnp.abs(ahead) - cfg.LENGTH / 2, 0.0),
                        jnp.maximum(jnp.abs(left) - cfg.WIDTH / 2, 0.0))
    return jnp.min(outside, axis=1)


def obstacle_cost(clearance, cfg):
    """Obstacle cost of one rollout: quadratic inside the INFLATION margin at every
    step, plus CONTACT_COST x the share of the horizon left at the first contact.
    Contact is charged once and less the later it comes: charged per step, a touch at
    the end of the 3 s horizon, which replanning avoids, cost more than standing still,
    and the car stopped among close obstacles."""
    depth = jnp.maximum(cfg.INFLATION - clearance, 0.0) / cfg.INFLATION
    contact = clearance < cfg.CONTACT_MARGIN
    first = jnp.where(jnp.any(contact), jnp.argmax(contact), cfg.H)
    return cfg.OBSTACLE_WEIGHT * jnp.sum(depth ** 2) + cfg.CONTACT_COST * (1.0 - first / cfg.H)


def rollout_score(X, ref, points, cfg):
    """(total cost, contact-free for SAFE_TIME) of one rollout X (H+1, NX).
    points: (K, 2) scan hits in the world frame."""
    clearance = clearance_along(X, points, cfg)
    safe_steps = max(1, min(cfg.H, int(round(cfg.SAFE_TIME / cfg.DT))))
    safe = jnp.all(clearance[:safe_steps] >= cfg.CONTACT_MARGIN)
    return jnp.sum(tracking_cost(X, ref, cfg)) + obstacle_cost(clearance, cfg), safe


# ---------------------------------------------------------------- sampling (from MPPI node)

def input_bounds(cfg):
    return jnp.array((cfg.MIN_ACCEL, cfg.MIN_STEER)), jnp.array((cfg.MAX_ACCEL, cfg.MAX_STEER))


def correlated_samples(key, mean, std, cfg):
    """N bounded AR(1) samples (N, H, NU) around one particle `mean` with spread `std`."""
    lower, upper = input_bounds(cfg)
    eps = jax.random.normal(key, (cfg.H, cfg.N, cfg.NU))

    def ar1(z_prev, e):
        z = cfg.NOISE_RHO * z_prev + jnp.sqrt(1.0 - cfg.NOISE_RHO ** 2) * e
        return z, z

    _, z = jax.lax.scan(ar1, eps[0], eps[1:])
    z = jnp.concatenate((eps[:1], z), axis=0).transpose(1, 0, 2)
    lo = jnp.maximum(lower, mean - jnp.sqrt(3.0) * std)
    hi = jnp.minimum(upper, mean + jnp.sqrt(3.0) * std)
    samples = lo + jax.scipy.stats.norm.cdf(z) * (hi - lo)
    samples = samples.at[0].set(mean.at[:, 0].set(cfg.MIN_ACCEL))  # full braking, as in the MPPI node
    return samples.at[-1].set(mean)  # keep the particle itself


def route_prior_controls(x0, ref, cfg):
    """Pure-pursuit + curvature feed-forward seed (H, NU) toward `ref`."""
    look = min(cfg.H, max(1, int(round(cfg.SEED_LOOKAHEAD / cfg.DT))))
    dx, dy = ref[look, 0] - x0[0], ref[look, 1] - x0[1]
    lx = jnp.cos(x0[2]) * dx + jnp.sin(x0[2]) * dy
    ly = -jnp.sin(x0[2]) * dx + jnp.cos(x0[2]) * dy
    pp = jnp.arctan(2.0 * cfg.WB * ly / jnp.maximum(lx ** 2 + ly ** 2, cfg.SEED_MIN_LOOKAHEAD ** 2))
    dyaw = jnp.arctan2(jnp.sin(ref[1:, 2] - ref[:-1, 2]), jnp.cos(ref[1:, 2] - ref[:-1, 2]))
    ds = jnp.maximum(jnp.hypot(ref[1:, 0] - ref[:-1, 0], ref[1:, 1] - ref[:-1, 1]), 1e-3)
    ff = jnp.arctan(cfg.WB * dyaw / ds)
    blend = jnp.exp(-jnp.arange(cfg.H) * cfg.DT / cfg.SEED_BLEND_TIME)
    steer = jnp.clip(blend * pp + (1.0 - blend) * ff, cfg.MIN_STEER, cfg.MAX_STEER)
    accel = jnp.clip((ref[1:, 3] - ref[:-1, 3]) / cfg.DT, cfg.MIN_ACCEL, cfg.MAX_ACCEL)
    return jnp.column_stack((accel, steer))


def seed_particles(U_route, cfg):
    """M particles: the route seed with steering biases spread over +-PARTICLE_SPREAD
    for the first SPREAD_TIME, so SVGD starts from distinct particles."""
    bias = jnp.linspace(-cfg.PARTICLE_SPREAD, cfg.PARTICLE_SPREAD, cfg.M) if cfg.M > 1 else jnp.zeros(1)
    swerve = jnp.arange(cfg.H) < max(1, int(round(cfg.SPREAD_TIME / cfg.DT)))
    steer = U_route[None, :, 1] + bias[:, None] * swerve[None, :]
    steer = jnp.clip(steer, cfg.MIN_STEER, cfg.MAX_STEER)
    return jnp.broadcast_to(U_route, (cfg.M, cfg.H, cfg.NU)).at[:, :, 1].set(steer)


# ---------------------------------------------------------------- SVGD

def rbf_kernel(Z):
    """RBF kernel (M, M) and its bandwidth on flattened, normalized particles Z (M, D).
    Median heuristic: h = med(d^2) / log(M + 1)."""
    d2 = jnp.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=-1)
    M = Z.shape[0]
    h = jnp.median(d2) / jnp.log(M + 1.0) if M > 1 else 1.0
    h = jnp.maximum(h, 1e-6)
    return jnp.exp(-d2 / h), h


def svgd_direction(Z, drive, cfg):
    """SVGD update in normalized space.

    phi_i = sum_k k_ki drive_k / sum_k k_ki            (smoothed likelihood gradient)
          + REPULSION * sum_k (2/h) k_ki (z_i - z_k) / sum_k k_ki   (keeps particles apart)

    Normalizing by sum_k k_ki (rather than M) makes an isolated particle take a
    full MPPI step instead of 1/M of one.
    """
    K, h = rbf_kernel(Z)
    norm = jnp.sum(K, axis=0)[:, None]
    attract = (K.T @ drive) / norm
    repulse = (2.0 / h) * (Z * jnp.sum(K, axis=0)[:, None] - K.T @ Z) / norm
    return attract + cfg.REPULSION * repulse


# ---------------------------------------------------------------- SVMPC update

class SVMPCState(NamedTuple):
    key: jax.Array
    particles: jax.Array  # (M, H, NU)
    stds: jax.Array  # (M, H, NU)


class SVMPCResult(NamedTuple):
    state: SVMPCState
    action: jax.Array  # first input of the chosen particle [a, delta]
    controls: jax.Array  # chosen sequence (H, NU)
    best: jax.Array  # index of the chosen particle
    braking: jax.Array  # no particle was contact-free: emergency braking
    particle_costs: jax.Array  # (M,) cost of each particle's own rollout
    posterior: jax.Array  # (M,) normalized particle weights
    trajectories: jax.Array  # (M, H+1, NX) particle rollouts


def evaluate_samples(key, particles, stds, x0, ref, points, cfg, steering_prefix):
    """Samples (M, N, H, NU) around every particle and their costs (M, N)."""
    keys = jax.random.split(key, cfg.M)
    samples = jax.vmap(correlated_samples, in_axes=(0, 0, 0, None))(keys, particles, stds, cfg)

    def score(U):
        return rollout_score(simulate(x0, U, cfg, steering_prefix), ref, points, cfg)

    costs, _ = jax.vmap(jax.vmap(score))(samples)
    return samples, costs


def sample_weights(costs, cfg):
    """Per-particle softmax weights (M, N) and log-likelihoods (M,).

    Costs are range-normalized over all M x N samples, so particles compare on
    one scale: log p_i = logmeanexp_j(-c_ij / lambda).
    """
    finite = jnp.where(jnp.isfinite(costs), costs, jnp.inf)
    c_min = jnp.min(finite)
    c_max = jnp.max(jnp.where(jnp.isfinite(finite), finite, c_min))
    logits = -(finite - c_min) / (c_max - c_min + 1e-6) / cfg.LAMBDA
    log_lik = jax.nn.logsumexp(logits, axis=1) - jnp.log(cfg.N)
    return jax.nn.softmax(logits, axis=1), log_lik


def safe_controls(particles, costs, safe, cfg):
    """(plan to apply, its particle, braking) from the particles' own rollouts.

    The cheapest particle that stays out of contact for SAFE_TIME. If none does, the
    cheapest one with full braking (as the MPPI node's emergency stop). Only the applied
    plan is checked: weighting samples by contact as well made every particle follow
    the braking sample and the car stopped for good (freezing)."""
    costs = jnp.where(jnp.isfinite(costs), costs, jnp.inf)
    any_safe = jnp.any(safe)
    best = jnp.where(any_safe, jnp.argmin(jnp.where(safe, costs, jnp.inf)), jnp.argmin(costs))
    plan = particles[best]
    braked = plan.at[:, 0].set(cfg.MIN_ACCEL)
    return jnp.where(any_safe, plan, braked), best, ~any_safe


def svgd_iteration(carry, key, x0, ref, points, cfg, steering_prefix):
    """One SVGD step on all particles; also updates their stds."""
    particles, stds = carry
    samples, costs = evaluate_samples(key, particles, stds, x0, ref, points, cfg, steering_prefix)
    w, log_lik = sample_weights(costs, cfg)

    # sigma_i^2-preconditioned likelihood gradient = the MPPI step of each particle.
    drive = jnp.einsum('mn,mnhu->mhu', w, samples - particles[:, None])

    scale = jnp.array(cfg.U_STD)
    Z = (particles / scale).reshape(cfg.M, -1)
    phi = svgd_direction(Z, (drive / scale).reshape(cfg.M, -1), cfg)
    lower, upper = input_bounds(cfg)
    particles = jnp.clip(particles + cfg.STEP_SIZE * phi.reshape(particles.shape) * scale, lower, upper)

    if cfg.COV_UPDATE:
        var = jnp.einsum('mn,mnhu->mhu', w, (samples - particles[:, None]) ** 2)
        stds = (1.0 - cfg.COV_ALPHA) * stds + cfg.COV_ALPHA * jnp.sqrt(var)
        stds = jnp.clip(stds, jnp.array(cfg.U_STD_MIN), scale)
    return (particles, stds), log_lik


def shift_plan(U, fill):
    """Advance a plan (..., H, NU) by one step, repeating `fill` at the end."""
    return jnp.concatenate((U[..., 1:, :], jnp.broadcast_to(fill, U[..., :1, :].shape)), axis=-2)


def init_state(key, x0, ref, cfg):
    """Fresh particles around the route seed."""
    particles = seed_particles(route_prior_controls(x0, ref, cfg), cfg)
    stds = jnp.broadcast_to(jnp.array(cfg.U_STD), particles.shape)
    return SVMPCState(key, particles, stds)


def reseed_dead(particles, stds, posterior, fresh, cfg):
    """Replace particles whose posterior weight collapsed with their fresh seed."""
    dead = (posterior < cfg.RESEED_WEIGHT)[:, None, None]
    full = jnp.broadcast_to(jnp.array(cfg.U_STD), stds.shape)
    return jnp.where(dead, fresh, particles), jnp.where(dead, full, stds)


@partial(jax.jit, static_argnames=('cfg',))
def svmpc_step(state, x0, ref, points, cfg, steering_prefix=None):
    """One control tick. ref: (H+1, NX) reference."""
    key, *iter_keys = jax.random.split(state.key, cfg.SVGD_ITERS + 1)
    fresh = seed_particles(route_prior_controls(x0, ref, cfg), cfg)

    carry = (state.particles, state.stds)
    for k in iter_keys:  # SVGD_ITERS is static and small
        carry, log_lik = svgd_iteration(carry, k, x0, ref, points, cfg, steering_prefix)
    particles, stds = carry

    X = jax.vmap(simulate, in_axes=(None, 0, None, None))(x0, particles, cfg, steering_prefix)
    J, safe = jax.vmap(rollout_score, in_axes=(0, None, None, None))(X, ref, points, cfg)
    controls, best, braking = safe_controls(particles, J, safe, cfg)
    posterior = jax.nn.softmax(log_lik)

    # Warm start for the next tick.
    particles, stds = reseed_dead(particles, stds, posterior, fresh, cfg)
    particles = shift_plan(particles, particles[:, -1:])
    stds = shift_plan(stds, jnp.array(cfg.U_STD))
    return SVMPCResult(SVMPCState(key, particles, stds), controls[0], controls, best,
                       braking, J, posterior, X)


# ---------------------------------------------------------------- demo

def circle_reference(x0, radius, speed, cfg):
    """Reference (H+1, NX) on a CCW circle around the origin, from the car's angle."""
    theta0 = jnp.arctan2(x0[1], x0[0])
    theta = theta0 + jnp.arange(cfg.H + 1) * speed * cfg.DT / radius
    return jnp.column_stack((radius * jnp.cos(theta), radius * jnp.sin(theta),
                             theta + jnp.pi / 2, jnp.full(cfg.H + 1, speed)))


def demo(steps=300):
    """Closed loop on a 5 m circle with two 0.25 m posts on the line."""
    cfg = SVMPCConfig()
    radius, speed = 5.0, 2.0
    posts = np.array([[0.0, 5.0], [-5.0, 0.0]])
    ring = 0.25 * np.column_stack((np.cos(np.linspace(0, 2 * np.pi, 16)), np.sin(np.linspace(0, 2 * np.pi, 16))))
    points = jnp.asarray((posts[:, None] + ring[None]).reshape(-1, 2), jnp.float32)
    x = jnp.array([radius, 0.0, jnp.pi / 2, 0.0])
    state = init_state(jax.random.PRNGKey(0), x, circle_reference(x, radius, speed, cfg), cfg)

    lateral, gaps, times, picks = [], [], [], []
    for i in range(steps):
        ref = circle_reference(x, radius, speed, cfg)
        t0 = time.perf_counter()
        result = svmpc_step(state, x, ref, points, cfg)
        result.action.block_until_ready()
        if i:  # skip compile
            times.append(time.perf_counter() - t0)
        state = result.state
        x = step(x, result.action, cfg)
        lateral.append(float(jnp.hypot(x[0], x[1]) - radius))
        gaps.append(float(jnp.min(jnp.hypot(*(points - x[:2]).T))))
        picks.append(int(result.best))

    lateral = np.abs(lateral)
    print(f'steps {steps}, final speed {float(x[3]):.2f} m/s')
    print(f'|lateral| mean {lateral.mean():.3f} m, max {lateral.max():.3f} m')
    print(f'min distance rear axle to a post surface {min(gaps):.3f} m')
    print(f'particles chosen: {np.bincount(picks, minlength=cfg.M).tolist()}')
    print(f'step time mean {1e3 * np.mean(times):.1f} ms, max {1e3 * np.max(times):.1f} ms')


if __name__ == '__main__':
    demo()
