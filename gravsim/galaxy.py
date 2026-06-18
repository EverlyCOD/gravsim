"""
galaxy.py — Galaxy model generators

Generates initial conditions for disk galaxies with:
- Exponential disk (radial profile)
- Plummer sphere (bulge)
- NFW halo (dark matter)

The tricky part is getting the velocity distribution right.
For a disk galaxy in equilibrium, the circular velocity is:

  v_c(r) = sqrt(G * M(<r) / r)

where M(<r) is the mass enclosed within radius r. For an
exponential disk, this doesn't have a closed form — you need
to evaluate Bessel functions. I approximate it numerically.

For the bulge (Plummer sphere), the velocity dispersion is:

  sigma(r) = sqrt(G * M / (r^2 + a^2)^(3/2) * r^2 / 3)

where a is the Plummer radius.
"""

import numpy as np
from gravsim.particles import ParticleSet


class GalaxyModel:
    """
    Generates a disk galaxy with bulge and halo.

    Default parameters are roughly Milky Way-like (in code units):
    - Disk mass: 1.0, scale length: 3.0 kpc
    - Bulge mass: 0.3, Plummer radius: 0.5 kpc
    - Halo mass: 5.0, NFW scale radius: 20 kpc
    """

    def __init__(self, n_particles=100000, mass=1.0, scale_length=3.0,
                 bulge_fraction=0.2, halo_fraction=0.5, seed=None):
        self.n = n_particles
        self.total_mass = mass
        self.scale_length = scale_length
        self.bulge_fraction = bulge_fraction
        self.halo_fraction = halo_fraction
        self.seed = seed

        # Will be set by set_position/set_velocity
        self._offset_pos = np.zeros(3)
        self._offset_vel = np.zeros(3)

        # Generate components
        self._disk = self._generate_disk()
        self._bulge = self._generate_bulge()
        self._halo = self._generate_halo()

    def _generate_disk(self):
        """Generate exponential disk particles."""
        rng = np.random.RandomState(self.seed)
        n_disk = int(self.n * (1 - self.bulge_fraction - self.halo_fraction))
        r = self.scale_length * rng.exponential(1.0, n_disk)
        theta = rng.uniform(0, 2*np.pi, n_disk)
        z = rng.normal(0, 0.2 * self.scale_length, n_disk)  # thin disk

        pos = np.column_stack([
            r * np.cos(theta),
            r * np.sin(theta),
            z
        ])

        # Circular velocity: v_c = sqrt(M(<r) / r)
        # For exponential disk, M(<r) = M_total * (1 - (1+r/a)*exp(-r/a))
        m_enc = self.total_mass * (1 - self.bulge_fraction - self.halo_fraction) * \
                (1 - (1 + r/self.scale_length) * np.exp(-r/self.scale_length))
        v_circ = np.sqrt(np.maximum(m_enc / np.maximum(r, 0.01), 0))

        # Add velocity dispersion (10% of circular velocity)
        sigma = 0.1 * v_circ
        vr = rng.normal(0, sigma)
        vt = v_circ + rng.normal(0, sigma)

        vel = np.column_stack([
            -vt * np.sin(theta) + vr * np.cos(theta),
             vt * np.cos(theta) + vr * np.sin(theta),
             rng.normal(0, sigma * 0.5, n_disk)
        ])

        masses = np.ones(n_disk) * self.total_mass * (1 - self.bulge_fraction - self.halo_fraction) / n_disk

        return {'pos': pos, 'vel': vel, 'mass': masses}

    def _generate_bulge(self):
        """Generate Plummer sphere bulge."""
        rng = np.random.RandomState(self.seed + 1 if self.seed else None)
        n_bulge = int(self.n * self.bulge_fraction)
        a = 0.5 * self.scale_length  # Plummer radius

        # Plummer distribution: rho(r) = (3M/4pi*a^3) * (1 + r^2/a^2)^(-5/2)
        # Sampling: r = a / sqrt(u^(-2/3) - 1) where u ~ Uniform(0,1)
        u = rng.uniform(0.01, 1.0, n_bulge)
        r = a / np.sqrt(u**(-2.0/3.0) - 1)
        r = np.minimum(r, 10 * a)  # truncate

        # Random directions
        cos_theta = rng.uniform(-1, 1, n_bulge)
        phi = rng.uniform(0, 2*np.pi, n_bulge)
        sin_theta = np.sqrt(1 - cos_theta**2)

        pos = np.column_stack([
            r * sin_theta * np.cos(phi),
            r * sin_theta * np.sin(phi),
            r * cos_theta
        ])

        # Velocity dispersion (Jeans equations for Plummer sphere)
        m_bulge = self.total_mass * self.bulge_fraction
        sigma2 = m_bulge / (6 * np.sqrt(r**2 + a**2))
        sigma = np.sqrt(np.maximum(sigma2, 0))

        vel = np.column_stack([
            rng.normal(0, sigma),
            rng.normal(0, sigma),
            rng.normal(0, sigma)
        ])

        masses = np.ones(n_bulge) * m_bulge / n_bulge

        return {'pos': pos, 'vel': vel, 'mass': masses}

    def _generate_halo(self):
        """Generate NFW dark matter halo."""
        rng = np.random.RandomState(self.seed + 2 if self.seed else None)
        n_halo = int(self.n * self.halo_fraction)
        rs = 5 * self.scale_length  # NFW scale radius

        # NFW profile: rho(r) = rho0 / (r/rs * (1 + r/rs)^2)
        # Sampling: rejection method or inverse CDF
        r = rs * rng.exponential(1.0, n_halo)  # approximate
        r = np.minimum(r, 20 * rs)

        cos_theta = rng.uniform(-1, 1, n_halo)
        phi = rng.uniform(0, 2*np.pi, n_halo)
        sin_theta = np.sqrt(1 - cos_theta**2)

        pos = np.column_stack([
            r * sin_theta * np.cos(phi),
            r * sin_theta * np.sin(phi),
            r * cos_theta
        ])

        # Velocity dispersion from Jeans equation
        m_halo = self.total_mass * self.halo_fraction
        sigma = np.sqrt(m_halo / (r + rs))

        vel = np.column_stack([
            rng.normal(0, sigma),
            rng.normal(0, sigma),
            rng.normal(0, sigma)
        ])

        masses = np.ones(n_halo) * m_halo / n_halo

        return {'pos': pos, 'vel': vel, 'mass': masses}

    def set_position(self, pos):
        """Set galaxy center position."""
        self._offset_pos = np.array(pos)

    def set_velocity(self, vel):
        """Set galaxy center velocity."""
        self._offset_vel = np.array(vel)

    def to_particles(self):
        """Convert to ParticleSet."""
        pos = np.concatenate([self._disk['pos'], self._bulge['pos'], self._halo['pos']])
        vel = np.concatenate([self._disk['vel'], self._bulge['vel'], self._halo['vel']])
        mass = np.concatenate([self._disk['mass'], self._bulge['mass'], self._halo['mass']])

        # Apply offset
        pos += self._offset_pos
        vel += self._offset_vel

        ps = ParticleSet(len(pos))
        ps.set_positions(pos)
        ps.set_velocities(vel)
        ps.set_masses(mass)
        return ps

    def __len__(self):
        return self.n
