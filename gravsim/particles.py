"""
particles.py — Particle data structure (Structure of Arrays)

Particles are stored in SoA layout for GPU coalesced access:
- positions: (n, 3) float32
- velocities: (n, 3) float32
- masses: (n,) float32
- accelerations: (n, 3) float32

SoA gives much better memory bandwidth than AoS on GPUs because
consecutive threads read consecutive x-values (coalesced),
rather than consecutive particles strided by 3 floats (not coalesced).

At 1M particles with 6 arrays of float32:
  1M * 6 * 4 bytes = 24 MB (fits easily in GPU memory)
At 10M particles:
  10M * 6 * 4 bytes = 240 MB (still fine)
At 100M particles:
  100M * 6 * 4 bytes = 2.4 GB (getting tight on 12GB card)
"""

import numpy as np

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False
    cp = None


class ParticleSet:
    def __init__(self, n, device='cpu'):
        self.n = n
        self.device = device
        xp = cp if device == 'gpu' else np

        # SoA layout
        self.positions = xp.zeros((n, 3), dtype=xp.float32)
        self.velocities = xp.zeros((n, 3), dtype=xp.float32)
        self.accelerations = xp.zeros((n, 3), dtype=xp.float32)
        self.masses = xp.ones(n, dtype=xp.float32)
        self.alive = xp.ones(n, dtype=xp.bool_)  # for merging/collision

    def set_positions(self, pos):
        """Set positions from numpy array (n, 3)."""
        if self.device == 'gpu':
            self.positions = cp.array(pos, dtype=cp.float32)
        else:
            self.positions = np.array(pos, dtype=np.float32)

    def set_velocities(self, vel):
        if self.device == 'gpu':
            self.velocities = cp.array(vel, dtype=cp.float32)
        else:
            self.velocities = np.array(vel, dtype=np.float32)

    def set_masses(self, masses):
        if self.device == 'gpu':
            self.masses = cp.array(masses, dtype=cp.float32)
        else:
            self.masses = np.array(masses, dtype=np.float32)

    def add_particle(self, position, velocity, mass):
        """Add a single particle (append to arrays)."""
        xp = cp if self.device == 'gpu' else np
        pos = xp.array([position], dtype=xp.float32).reshape(1, 3)
        vel = xp.array([velocity], dtype=xp.float32).reshape(1, 3)
        m = xp.array([mass], dtype=xp.float32)

        self.positions = xp.concatenate([self.positions, pos])
        self.velocities = xp.concatenate([self.velocities, vel])
        self.masses = xp.concatenate([self.masses, m])
        self.accelerations = xp.concatenate([
            self.accelerations,
            xp.zeros((1, 3), dtype=xp.float32)
        ])
        self.alive = xp.concatenate([self.alive, xp.ones(1, dtype=xp.bool_)])
        self.n += 1

    def kinetic_energy(self):
        """Compute total kinetic energy: KE = sum(0.5 * m * v^2)."""
        xp = cp if self.device == 'gpu' else np
        v2 = xp.sum(self.velocities**2, axis=1)
        return 0.5 * xp.sum(self.masses * v2)

    def center_of_mass(self):
        """Compute center of mass position and velocity."""
        xp = cp if self.device == 'gpu' else np
        total_mass = xp.sum(self.masses)
        com_pos = xp.sum(self.masses[:, None] * self.positions, axis=0) / total_mass
        com_vel = xp.sum(self.masses[:, None] * self.velocities, axis=0) / total_mass
        return com_pos, com_vel

    def to_cpu(self):
        """Return a CPU copy."""
        if self.device == 'cpu':
            return self
        ps = ParticleSet(self.n, device='cpu')
        ps.positions = self.positions.get()
        ps.velocities = self.velocities.get()
        ps.accelerations = self.accelerations.get()
        ps.masses = self.masses.get()
        ps.alive = self.alive.get()
        return ps

    def to_gpu(self):
        """Return a GPU copy."""
        if self.device == 'gpu':
            return self
        ps = ParticleSet(self.n, device='gpu')
        ps.positions = cp.array(self.positions)
        ps.velocities = cp.array(self.velocities)
        ps.accelerations = cp.array(self.accelerations)
        ps.masses = cp.array(self.masses)
        ps.alive = cp.array(self.alive)
        return ps

    def __len__(self):
        return self.n

    def __repr__(self):
        return f"ParticleSet({self.n} particles, device={self.device})"
