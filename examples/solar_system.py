"""
examples/solar_system.py — Inner solar system simulation

Simulates the 8 planets of the solar system (plus Pluto, because
it deserves to be included). Uses real orbital elements and masses
in solar mass / AU / year units.

This is a good test of the Hermite integrator because Mercury
has a highly eccentric orbit that needs small timesteps.
"""

from gravsim import Simulation, ParticleSet
from gravsim.integrator import HermiteIntegrator
import numpy as np

def main():
    print("Solar System Simulation")
    print("=" * 40)

    # Masses in solar masses
    masses = {
        'Sun':     1.0,
        'Mercury': 1.66e-7,
        'Venus':   2.45e-6,
        'Earth':   3.00e-6,
        'Mars':    3.23e-7,
        'Jupiter': 9.55e-4,
        'Saturn':  2.86e-4,
        'Uranus':   4.37e-5,
        'Neptune':  5.15e-5,
        'Pluto':    6.55e-9,  # sorry not sorry
    }

    # Semi-major axes in AU
    sma = {
        'Mercury': 0.387,
        'Venus':   0.723,
        'Earth':   1.000,
        'Mars':    1.524,
        'Jupiter': 5.203,
        'Saturn':  9.537,
        'Uranus':   19.19,
        'Neptune':  30.07,
        'Pluto':    39.48,
    }

    # Eccentricities
    ecc = {
        'Mercury': 0.206,
        'Venus':   0.007,
        'Earth':   0.017,
        'Mars':    0.093,
        'Jupiter': 0.048,
        'Saturn':  0.056,
        'Uranus':   0.047,
        'Neptune':  0.009,
        'Pluto':    0.249,
    }

    # Build particle set
    n = len(masses)
    particles = ParticleSet(n)

    pos = np.zeros((n, 3))
    vel = np.zeros((n, 3))
    mass_arr = np.zeros(n)

    # Sun at origin
    mass_arr[0] = masses['Sun']

    # Place planets at perihelion with circular velocity
    for i, name in enumerate(['Mercury', 'Venus', 'Earth', 'Mars',
                               'Jupiter', 'Saturn', 'Uranus', 'Neptune', 'Pluto']):
        a = sma[name]
        e = ecc[name]
        m = masses[name]

        # Perihelion distance
        r_peri = a * (1 - e)

        # Place at perihelion on x-axis
        pos[i+1] = [r_peri, 0, 0]

        # Circular velocity at perihelion
        # v = sqrt(GM(1+e)/(a(1-e))) for perihelion
        # In our units G=1, M_sun=1
        v_peri = np.sqrt((1 + e) / (a * (1 - e)))
        vel[i+1] = [0, v_peri, 0]  # velocity in y-direction

        mass_arr[i+1] = m

    particles.set_positions(pos)
    particles.set_velocities(vel)
    particles.set_masses(mass_arr)

    # Use Hermite integrator for Mercury's eccentric orbit
    sim = Simulation(
        particles,
        theta=0.3,       # accurate tree
        dt=0.0001,       # small timestep for Mercury
        G=1.0,
        epsilon=1e-6,    # tiny softening
        method='direct',  # only 10 bodies, direct is fine
        device='cpu'
    )
    sim.integrator = HermiteIntegrator(0.0001, G=1.0, epsilon=1e-6, eta=0.01)

    print(f"Bodies: {n}")
    print(f"Integrator: Hermite (adaptive)")
    print()

    # Run for 100 years
    n_steps = 1000000
    save_every = 10000

    print("Running simulation...")
    for step in range(n_steps):
        sim.step()

        if step % save_every == 0:
            # Print Mercury's position (check precession)
            merc_pos = particles.positions[1].get() if hasattr(particles.positions[1], 'get') else particles.positions[1]
            r = np.sqrt(np.sum(merc_pos**2))
            theta = np.arctan2(merc_pos[1], merc_pos[0])
            print(f"  t={sim.time:.2f} yr | Mercury: r={r:.4f} AU, theta={np.degrees(theta):.1f}°")

    print()
    print("Simulation complete!")
    print(f"Final time: {sim.time:.1f} years")

    # Check energy conservation
    if sim.energy_history:
        e0 = sim.energy_history[0]
        de = [(e - e0) / abs(e0) for e in sim.energy_history[::1000]]
        print(f"Energy drift: {max(abs(d) for d in de):.2e}")

if __name__ == '__main__':
    main()
