"""
simulation.py — Main simulation engine

Orchestrates the time-stepping loop:
1. Build octree from particle positions
2. Compute forces (Barnes-Hut or direct)
3. Integrate equations of motion
4. (Optional) Check for mergers/collisions
5. (Optional) Save snapshot
6. Repeat
"""

import numpy as np
import time as time_mod

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False
    cp = None

from gravsim.particles import ParticleSet
from gravsim.tree import Octree
from gravsim.force import direct_forces, barnes_hut_forces
from gravsim.integrator import LeapfrogIntegrator, HermiteIntegrator


class Simulation:
    def __init__(self, particles, theta=0.5, dt=0.001, G=1.0,
                 epsilon=0.01, method='barnes_hut', device='cpu'):
        self.particles = particles
        self.theta = theta
        self.dt = dt
        self.G = G
        self.epsilon = epsilon
        self.method = method
        self.device = device
        self.time = 0.0
        self.step_count = 0

        # Integrator
        self.integrator = LeapfrogIntegrator(dt, G, epsilon)

        # Stats
        self.energy_history = []
        self.timing_history = []

    @property
    def n_alive(self):
        return int(np.sum(self.particles.alive.get() if self.device == 'gpu' else self.particles.alive))

    def step(self):
        """Advance simulation by one timestep."""
        t0 = time_mod.time()

        def force_func(p):
            if self.method == 'direct':
                return direct_forces(p, self.G, self.epsilon)
            else:
                tree = Octree(p, theta=self.theta, device=self.device)
                return barnes_hut_forces(p, tree, self.G, self.epsilon)

        self.particles = self.integrator.step(self.particles, force_func)
        self.time += self.dt
        self.step_count += 1

        t1 = time_mod.time()
        self.timing_history.append(t1 - t0)

        return self

    def run(self, n_steps, save_every=None, output_dir=None):
        """Run for n_steps, optionally saving snapshots."""
        import os
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        for step in range(n_steps):
            self.step()

            if save_every and step % save_every == 0:
                fname = f'{output_dir}/step_{step:06d}.h5'
                self.save_snapshot(fname)
                print(f"Step {step}: t={self.time:.4f} E={self.total_energy():.6f}")

        return self

    def total_energy(self):
        """Compute total energy (kinetic + potential)."""
        ke = self.particles.kinetic_energy()

        # Potential energy: U = -G * sum_{i<j} m_i * m_j / r_ij
        # This is O(n²) — only compute occasionally
        xp = cp if self.device == 'gpu' else np
        pos = self.particles.positions
        masses = self.particles.masses

        if self.particles.n < 5000:
            dr = pos[None, :, :] - pos[:, None, :]
            dist = xp.sqrt(xp.sum(dr**2, axis=2) + self.epsilon**2)
            mask = xp.triu(xp.ones((self.particles.n, self.particles.n), dtype=xp.bool_), k=1)
            pe = -self.G * xp.sum(masses[:, None] * masses[None, :] * mask / dist)
        else:
            pe = 0.0  # skip for large N (too expensive)

        energy = float(ke + pe)
        self.energy_history.append(energy)
        return energy

    def save_snapshot(self, filepath):
        """Save particle state to HDF5 file."""
        try:
            import h5py
        except ImportError:
            # Fallback: save as numpy
            cpu = self.particles.to_cpu()
            np.savez(filepath.replace('.h5', '.npz'),
                     positions=cpu.positions,
                     velocities=cpu.velocities,
                     masses=cpu.masses,
                     time=self.time)
            return

        cpu = self.particles.to_cpu()
        with h5py.File(filepath, 'w') as f:
            f.create_dataset('positions', data=cpu.positions)
            f.create_dataset('velocities', data=cpu.velocities)
            f.create_dataset('masses', data=cpu.masses)
            f.attrs['time'] = self.time
            f.attrs['n_particles'] = self.particles.n
            f.attrs['step'] = self.step_count
            f.attrs['G'] = self.G
            f.attrs['epsilon'] = self.epsilon

    def get_stats(self):
        """Return simulation statistics."""
        timings = np.array(self.timing_history[-100:]) if self.timing_history else np.array([0])
        return {
            'step': self.step_count,
            'time': self.time,
            'n_particles': self.particles.n,
            'avg_step_time': float(np.mean(timings)),
            'total_energy': self.energy_history[-1] if self.energy_history else 0,
            'integrator': type(self.integrator).__name__,
            'method': self.method,
        }

    @classmethod
    def merge(cls, galaxies, **kwargs):
        """Merge multiple galaxy models into one simulation."""
        all_pos = []
        all_vel = []
        all_mass = []

        for gal in galaxies:
            p = gal.to_particles()
            all_pos.append(p.positions)
            all_vel.append(p.velocities)
            all_mass.append(p.masses)

        xp = cp if kwargs.get('device') == 'gpu' else np
        particles = ParticleSet(sum(len(g) for g in galaxies), device=kwargs.get('device', 'cpu'))
        particles.set_positions(xp.concatenate(all_pos))
        particles.set_velocities(xp.concatenate(all_vel))
        particles.set_masses(xp.concatenate(all_mass))

        return cls(particles, **kwargs)
