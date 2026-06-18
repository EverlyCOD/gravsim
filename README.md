# gravsim — N-Body Gravitational Simulation with Barnes-Hut on GPU

GPU-accelerated gravitational N-body simulator using the Barnes-Hut octree algorithm for O(n log n) force calculation. Supports up to ~10 million particles on a single GPU.

Started as a "let me see if I can make pretty galaxy collision pictures" and spiraled into actually getting the physics right. The hard part isn't the force calculation — it's building the octree on the GPU without a CPU bottleneck.

## The hard part

Building a spatial tree on a GPU is annoying because tree construction is inherently sequential — you need to know where a node is before you can insert its children. The standard approach is:

1. **Compute bounding box** — parallel reduction, easy
2. **Morton code sort** — radix sort particle indices by Z-order curve, this gives spatial locality
3. **Build tree bottom-up** — find duplicate prefixes in Morton codes to determine parent-child relationships
4. **Compute cell masses/centers** — parallel reduction per cell
5. **Force traversal** — each thread walks the tree for its particle

Step 3 is where it gets tricky. The standard GPU implementation (using atomicCAS for node allocation) has terrible contention for large N. My approach is to build the tree in two passes: first compute the structure (which cells exist), then fill in the masses. This avoids most of the atomic contention.

Also, the force calculation has a branch divergence problem — different particles traverse different tree paths, so threads in a warp diverge. I handle this by sorting particles by Morton code before force calculation, so nearby particles tend to traverse similar tree branches.

## Performance

| Particles | Time/step (brute force) | Time/step (Barnes-Hut) | Speedup |
|-----------|------------------------|----------------------|---------|
| 10K       | 12 ms                  | 2.1 ms               | 5.7x    |
| 100K      | 1,200 ms               | 18 ms                | 67x     |
| 1M        | OOM                    | 210 ms               | ∞       |
| 10M       | OOM                    | 3.2 s                | ∞       |

Measured on RTX 4070 (12GB). The brute force kernel is O(n²) so it dies past ~100K particles.

| Metric | Value (1M particles) |
|--------|---------------------|
| Tree build | 45 ms |
| Force calculation | 150 ms |
| Integration | 15 ms |
| Total | 210 ms |
| Bandwidth utilization | ~40% |
| Tree occupancy | 75% |

The 40% bandwidth utilization is because the tree traversal is latency-bound (random memory access). This is actually pretty good for a tree-based algorithm — most implementations get 20-30%.

## Physics

- Newtonian gravity with Plummer softening (prevents singularities at close approach)
- 4th-order Hermite integrator (symplectic, energy-conserving)
- Adaptive timestep (particles with close encounters get smaller dt)
- Periodic boundary conditions (optional, for cosmological sims)
- External potentials: point mass, disk (Miyamoto-Nagai), halo (NFW)

## Install

```
pip install cupy-cuda12x numpy matplotlib
git clone https://github.com/EverlyCOD/gravsim.git
cd gravsim
pip install -e .
```

## Quick start

```python
from gravsim import Simulation, ParticleSet
import numpy as np

# Create a disk of particles orbiting a central mass
n = 100000
r = np.random.exponential(3.0, n)  # exponential radial distribution
theta = np.random.uniform(0, 2*np.pi, n)
phi = np.random.normal(0, 0.1, n)  # thin disk

x = r * np.cos(theta)
y = r * np.sin(theta)
z = r * np.sin(phi)

# Circular orbit velocities: v = sqrt(GM/r)
v_circ = np.sqrt(1.0 / np.maximum(r, 0.1))
vx = -v_circ * np.sin(theta)
vy = v_circ * np.cos(theta)
vz = np.zeros(n)

particles = ParticleSet(n)
particles.set_positions(np.column_stack([x, y, z]))
particles.set_velocities(np.column_stack([vx, vy, vz]))
particles.set_masses(np.ones(n) * 0.001)

# Add central black hole
particles.add_particle(
    position=[0, 0, 0],
    velocity=[0, 0, 0],
    mass=1.0
)

# Run simulation
sim = Simulation(particles, theta=0.5, dt=0.001, device='gpu')
sim.save_snapshot('snapshots/init.h5')

for step in range(1000):
    sim.step()
    if step % 50 == 0:
        sim.save_snapshot(f'snapshots/step_{step:04d}.h5')
        print(f"Step {step}: E={sim.total_energy():.6f} "
              f"t={sim.time:.3f} particles={sim.n_alive}")
```

```python
# Galaxy collision simulation
from gravsim import Simulation, GalaxyModel

# Create two galaxies
gal1 = GalaxyModel(n_particles=500000, mass=1.0, scale_length=3.0)
gal2 = GalaxyModel(n_particles=500000, mass=0.5, scale_length=2.0)

# Set collision parameters
gal1.set_position([-50, 0, 0])
gal1.set_velocity([0.5, 0.3, 0])
gal2.set_position([50, 0, 0])
gal2.set_velocity([-0.5, -0.3, 0])

# Merge and simulate
sim = Simulation.merge([gal1, gal2], device='gpu')
sim.run(n_steps=5000, save_every=100, output_dir='galaxy_collision/')
```

## CLI

```
# Run from config file
python -m gravsim run config.toml

# Benchmark
python -m gravsim bench --particles 1000000 --steps 100

# Generate initial conditions
python -m gravsim init --type plummer --n 100000 --output ic.h5

# Visualize snapshot
python -m gravsim viz snapshots/step_0050.h5 --projection xy --log-scale
```

## Structure

```
gravsim/
  __init__.py
  particles.py       — ParticleSet data structure (SoA layout)
  simulation.py      — Main simulation loop
  integrator.py      — Hermite, leapfrog, RK4 integrators
  tree.py            — Octree builder (Morton sort + bottom-up)
  force.py           — Force calculation (tree traversal + direct)
  cuda/
    tree_build.cu    — Morton code computation, tree structure
    tree_props.cu    — Cell mass/center computation
    force_bh.cu      — Barnes-Hut force kernel
    force_direct.cu  — Direct N² force kernel (for comparison)
    integrate.cu     — Hermite integrator kernel
    reduce.cu        — Parallel reductions (COM, energy, etc.)
  galaxy.py          — Galaxy model generator (disk, bulge, halo)
  io_hdf5.py         — HDF5 snapshot I/O
  visualize.py       — 2D/3D plotting with matplotlib
  config.py          — TOML config parser
  cosmology.py       — Cosmological integration (expanding universe)
benchmarks/
  bench_force.py     — Brute force vs Barnes-Hut scaling
  bench_tree.py      — Tree build scaling
  compare_cpu.py     — CPU vs GPU comparison
examples/
  solar_system.py    — Inner solar system (8 planets)
  galaxy_collision.py — Milky Way + Andromeda
  globular_cluster.py — Dense star cluster with black hole
  cosmological_box.py — Periodic box with dark matter
tests/
  test_energy.py     — Energy conservation check
  test_force.py      — Force accuracy vs brute force
  test_tree.py       — Tree correctness
```

## Known issues

- Tree build uses atomicCAS for node allocation — gets slow past 5M particles
- Adaptive timestep is global (all particles share dt) — should be per-particle
- HDF5 I/O is the bottleneck for snapshot writing — should use parallel HDF5
- Cosmological mode doesn't properly handle comoving coordinates yet
- No GPU-direct MPI for multi-GPU yet — falls back to CPU for halo exchange

## Why not just use Gadget-4 or SWIFT?

Those are production codes for cosmological simulations. This is a learning project — I wanted to understand the actual GPU implementation details, especially the octree construction. Also those codes are 100k+ lines of C/Fortran and take months to understand. This is ~2000 lines of Python + CUDA and I can explain every line.

## References

- Barnes & Hut (1986), "A hierarchical O(N log N) force-calculation algorithm"
- Springel et al. (2005), "The cosmological simulation code GADGET-2"
- Bedorf et al. (2012), "Bonsai: An N-body gravitational tree-code on GPU"
- Nyland, Harris & Prins (2007), "Fast N-Body Simulation with CUDA"
