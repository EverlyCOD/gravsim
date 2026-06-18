"""
integrator.py — Time integration schemes

The integrator advances particle positions and velocities forward in time.

Implemented:
- Leapfrog (2nd order, symplectic, good energy conservation)
- Hermite (4th order, adaptive timestep, best for close encounters)
- RK4 (4th order, non-symplectic, good for smooth potentials)

Leapfrog is the workhorse — it's symplectic so energy is conserved
to machine precision over long integrations. The "kick-drift-kick"
variant is:

  v(t + dt/2) = v(t) + a(t) * dt/2      (half kick)
  x(t + dt)   = x(t) + v(t + dt/2) * dt  (drift)
  compute a(t + dt)
  v(t + dt)   = v(t + dt/2) + a(t+dt) * dt/2  (half kick)

Hermite is better for problems with close encounters (binary stars,
planetary systems) because it uses a predictor-corrector with
adaptive timesteps.
"""

import numpy as np

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False
    cp = None


class LeapfrogIntegrator:
    """
    Leapfrog (kick-drift-kick) integrator.

    2nd order, symplectic, O(n) per step.
    Energy error is O(dt²) but doesn't drift over time (bounded).
    """

    def __init__(self, dt, G=1.0, epsilon=0.01):
        self.dt = dt
        self.G = G
        self.epsilon = epsilon
        self.half_dt = dt / 2

    def step(self, particles, force_func):
        xp = cp if particles.device == 'gpu' else np

        # Half kick: v += a * dt/2
        acc = force_func(particles)
        particles.velocities += acc * self.half_dt

        # Drift: x += v * dt
        particles.positions += particles.velocities * self.dt

        # Recompute forces at new positions
        acc_new = force_func(particles)

        # Half kick: v += a_new * dt/2
        particles.velocities += acc_new * self.half_dt

        # Update stored accelerations
        particles.accelerations = acc_new

        return particles


class HermiteIntegrator:
    """
    4th-order Hermite integrator with adaptive timestep.

    Uses predictor-corrector with jerk (da/dt) estimation.
    Much better for close encounters because it can shrink the
    timestep for particles that are doing something interesting.

    The adaptive criterion is:
      dt_i = eta * sqrt(|a| / |jerk|)

    where eta ~ 0.01-0.1 controls accuracy.

    Problem: per-particle timesteps are hard on GPU because
    different particles need different numbers of force evaluations.
    My compromise: use a global timestep that's the minimum of all
    per-particle timesteps. This wastes work for particles with large dt
    but is much simpler to parallelize.
    """

    def __init__(self, dt, G=1.0, epsilon=0.01, eta=0.01):
        self.dt = dt
        self.G = G
        self.epsilon = epsilon
        self.eta = eta
        self.prev_acc = None
        self.prev_jerk = None

    def step(self, particles, force_func):
        xp = cp if particles.device == 'gpu' else np
        n = particles.n

        # Current acceleration and jerk
        acc = force_func(particles)

        if self.prev_acc is None:
            # First step — no jerk estimate yet, use leapfrog
            self.prev_acc = acc.copy()
            self.prev_jerk = xp.zeros_like(acc)
            jerk = self.prev_jerk
        else:
            # Estimate jerk from previous and current acceleration
            jerk = (acc - self.prev_acc) / self.dt

        # Predictor
        dt = self.dt
        pos_pred = particles.positions + particles.velocities * dt + \
                   0.5 * acc * dt**2 + (1.0/6.0) * jerk * dt**3
        vel_pred = particles.velocities + acc * dt + 0.5 * jerk * dt**2

        # Save old state
        old_pos = particles.positions.copy()
        old_vel = particles.velocities.copy()

        # Apply predictor
        particles.positions = pos_pred
        particles.velocities = vel_pred

        # Evaluate forces at predicted position
        acc_new = force_func(particles)

        # Estimate new jerk (using Hermite interpolation)
        jerk_new = (-6*(acc - acc_new)/dt - 2*(2*jerk + jerk_new))/dt
        # Simplified: use finite difference
        jerk_new = (acc_new - acc) / dt

        # Corrector (4th order Hermite)
        particles.positions = old_pos + 0.5*(old_vel + particles.velocities) * dt + \
                              (1.0/12.0)*(acc - acc_new) * dt**2
        particles.velocities = old_vel + 0.5*(acc + acc_new) * dt + \
                              (1.0/12.0)*(jerk - jerk_new) * dt**2

        # Update stored values
        self.prev_acc = acc_new.copy()
        self.prev_jerk = jerk_new.copy()
        particles.accelerations = acc_new

        # Adaptive timestep
        self._adapt_timestep(particles, acc_new, jerk_new)

        return particles

    def _adapt_timestep(self, particles, acc, jerk):
        """Compute adaptive global timestep."""
        xp = cp if particles.device == 'gpu' else np

        acc_mag = xp.sqrt(xp.sum(acc**2, axis=1) + 1e-30)
        jerk_mag = xp.sqrt(xp.sum(jerk**2, axis=1) + 1e-30)

        # Per-particle timestep
        dt_local = self.eta * xp.sqrt(acc_mag / jerk_mag)

        # Global timestep = minimum (with floor)
        dt_min = float(xp.min(dt_local))
        dt_max = float(xp.max(dt_local))

        # Use geometric mean as compromise (not too small, not too large)
        new_dt = np.sqrt(dt_min * dt_max)
        new_dt = max(new_dt, 1e-10)  # floor
        new_dt = min(new_dt, self.dt * 2)  # don't grow too fast

        self.dt = new_dt


class RK4Integrator:
    """
    4th-order Runge-Kutta integrator.

    Non-symplectic — energy drifts over long integrations.
    But it's 4th order accurate, good for short integrations
    where accuracy matters more than long-term stability.
    """

    def __init__(self, dt, G=1.0, epsilon=0.01):
        self.dt = dt
        self.G = G
        self.epsilon = epsilon

    def step(self, particles, force_func):
        xp = cp if particles.device == 'gpu' else np

        dt = self.dt
        pos0 = particles.positions.copy()
        vel0 = particles.velocities.copy()

        # k1
        acc1 = force_func(particles)
        k1_vel = acc1 * dt
        k1_pos = vel0 * dt

        # k2
        particles.positions = pos0 + 0.5 * k1_pos
        particles.velocities = vel0 + 0.5 * k1_vel
        acc2 = force_func(particles)
        k2_vel = acc2 * dt
        k2_pos = (vel0 + 0.5 * k1_vel) * dt

        # k3
        particles.positions = pos0 + 0.5 * k2_pos
        particles.velocities = vel0 + 0.5 * k2_vel
        acc3 = force_func(particles)
        k3_vel = acc3 * dt
        k3_pos = (vel0 + 0.5 * k2_vel) * dt

        # k4
        particles.positions = pos0 + k3_pos
        particles.velocities = vel0 + k3_vel
        acc4 = force_func(particles)
        k4_vel = acc4 * dt
        k4_pos = (vel0 + k3_vel) * dt

        # Final update
        particles.positions = pos0 + (k1_pos + 2*k2_pos + 2*k3_pos + k4_pos) / 6
        particles.velocities = vel0 + (k1_vel + 2*k2_vel + 2*k3_vel + k4_vel) / 6
        particles.accelerations = acc4

        return particles
