"""
examples/galaxy_collision.py — Milky Way + Andromeda collision

Simulates the collision between two disk galaxies.
This is one of the most visually spectacular N-body simulations.

The Milky Way and Andromeda (M31) are on a collision course —
they'll merge in about 4.5 billion years. This sim uses
simplified parameters to show the tidal tails and merger remnant.
"""

from gravsim import Simulation, ParticleSet
from gravsim.galaxy import GalaxyModel
import numpy as np

def main():
    print("Galaxy Collision Simulation")
    print("=" * 40)

    # Create two galaxies
    # Milky Way: larger, more massive
    milky_way = GalaxyModel(
        n_particles=200000,
        mass=1.0,
        scale_length=3.0,
        bulge_fraction=0.2,
        halo_fraction=0.3,
        seed=42
    )

    # Andromeda: slightly smaller, approaching from the side
    andromeda = GalaxyModel(
        n_particles=150000,
        mass=0.8,
        scale_length=2.5,
        bulge_fraction=0.25,
        halo_fraction=0.3,
        seed=123
    )

    # Set collision parameters
    # Andromeda approaches from 100 kpc away with slight offset
    milky_way.set_position([0, 0, 0])
    milky_way.set_velocity([0.1, 0, 0])  # slight drift

    andromeda.set_position([100, 30, -10])  # offset for interesting dynamics
    andromeda.set_velocity([-0.3, -0.1, 0.05])  # approaching

    # Merge into simulation
    print("Building initial conditions...")
    sim = Simulation.merge(
        [milky_way, andromeda],
        theta=0.5,
        dt=0.1,
        G=1.0,
        epsilon=0.5,
        method='barnes_hut',
        device='gpu'
    )

    print(f"Total particles: {sim.particles.n}")
    print(f"Simulation time: 0 to 200 (code units)")
    print()

    # Run simulation
    print("Running simulation...")
    sim.run(n_steps=2000, save_every=100, output_dir='galaxy_collision/')

    print()
    print("Simulation complete!")
    print(f"Final time: {sim.time:.1f}")
    print(f"Snapshots saved to galaxy_collision/")

    # Plot energy conservation
    if sim.energy_history:
        e0 = sim.energy_history[0]
        de = [(e - e0) / abs(e0) for e in sim.energy_history]
        print(f"Energy conservation: {max(abs(d) for d in de):.2e} (relative)")

if __name__ == '__main__':
    main()
