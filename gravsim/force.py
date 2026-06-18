"""
force.py — Force calculation kernels

Two approaches:
1. Direct N² — every pair of particles, O(n²), accurate baseline
2. Barnes-Hut — tree-based approximation, O(n log n), tunable accuracy

The direct kernel is simple: for each particle i, sum the gravitational
force from all other particles j. With Plummer softening to prevent
singularities at close approach.

The Barnes-Hut kernel traverses the octree for each particle. At each
node, check if the cell is "far enough" (using the opening angle theta).
If yes, treat the whole cell as a point mass at its center of mass.
If no, recurse into the children.

The branch divergence in tree traversal is the main performance killer.
Different particles visit different tree paths, so threads in a warp
take different branches. Sorting particles by Morton code before force
calculation helps (nearby particles traverse similar paths).
"""

import numpy as np

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False
    cp = None


# Softening length — prevents numerical explosion when particles
# get very close. F = G*m1*m2 / (r^2 + eps^2)^(3/2) * r_vec
# At r >> eps, this is just Newton. At r << eps, force -> 0.
DEFAULT_EPSILON = 0.01


def direct_forces(particles, G=1.0, epsilon=DEFAULT_EPSILON):
    """
    Compute gravitational forces using direct N² summation.

    This is the "ground truth" — used to verify Barnes-Hut accuracy.
    O(n²) so only practical for n < ~100K.

    The GPU kernel computes:
    For each particle i:
      a_i = G * sum_j (m_j * (pos_j - pos_i)) / (|r_ij|^2 + eps^2)^(3/2)
    """
    xp = cp if particles.device == 'gpu' else np

    pos = particles.positions  # (n, 3)
    masses = particles.masses  # (n,)
    n = particles.n

    # Vectorized computation (not a kernel, but uses CuPy/NumPy broadcasting)
    # This allocates n*n arrays which is why it OOMs past ~100K particles
    dr = pos[None, :, :] - pos[:, None, :]  # (n, n, 3)
    dist_sq = xp.sum(dr**2, axis=2) + epsilon**2  # (n, n)
    dist_inv = dist_sq ** (-0.5)  # 1/r
    dist_inv3 = dist_inv ** 3     # 1/r^3

    # Mask self-interaction
    mask = xp.eye(n, dtype=xp.bool_)
    dist_inv3[mask] = 0.0

    # Force: a_i = G * sum_j m_j * r_ij / |r_ij|^3
    # = G * sum_j m_j * dr[i,j] * dist_inv3[i,j]
    acc = G * xp.sum(masses[None, :, None] * dr * dist_inv3[:, :, None], axis=1)

    return acc


def barnes_hut_forces(particles, tree, G=1.0, epsilon=DEFAULT_EPSILON):
    """
    Compute gravitational forces using Barnes-Hut tree traversal.

    For each particle, walk the octree from the root. At each cell:
    - Compute s/d where s = cell width, d = distance to cell COM
    - If s/d < theta, treat cell as a single body (monopole approximation)
    - Otherwise, recurse into children

    theta controls accuracy vs speed:
    - theta = 0: exact (same as direct), no speedup
    - theta = 0.5: ~1% error, good speedup
    - theta = 1.0: ~5% error, maximum speedup

    This is the CPU implementation. The GPU version is in force_bh.cu.
    """
    xp = cp if particles.device == 'gpu' else np

    pos = particles.positions
    n = particles.n
    acc = xp.zeros((n, 3), dtype=xp.float32)

    theta = tree.theta
    tree_mass = tree.mass
    tree_com = tree.com
    tree_hw = tree.cell_half_width
    tree_children = tree.children

    root = n  # root node index

    for i in range(n):
        # Walk tree for particle i
        acc[i] = _tree_walk_single(
            i, pos[i], root, tree, G, epsilon, theta
        )

    return acc


def _tree_walk_single(particle_idx, particle_pos, node, tree, G, eps, theta):
    """
    Walk the tree for a single particle. Returns acceleration vector.

    This is the core of Barnes-Hut. The recursion is:
    1. If node is a leaf containing this particle, skip (self-interaction)
    2. If node is a leaf containing another particle, compute direct force
    3. If node is internal:
       a. Compute s/d ratio
       b. If s/d < theta, use monopole approximation
       c. Otherwise, recurse into all 8 children
    """
    xp = cp if isinstance(particle_pos, cp.ndarray) else np

    acc = xp.zeros(3, dtype=xp.float32)
    stack = [node]

    while stack:
        node_id = stack.pop()

        if node_id < 0:
            continue

        # Distance to cell center of mass
        dr = tree.com[node_id] - particle_pos
        dist_sq = xp.sum(dr**2) + eps**2
        dist = xp.sqrt(dist_sq)

        if tree.is_leaf[node_id]:
            # Leaf node — direct interaction (if not self)
            # Check if this leaf contains our particle
            # (simplified: in real impl, check sorted_indices)
            if tree.mass[node_id] > 0:
                inv_dist3 = dist_sq ** (-1.5)
                acc += G * tree.mass[node_id] * dr * inv_dist3
        else:
            # Internal node — check opening criterion
            s = 2 * tree.cell_half_width[node_id]
            if s / dist < theta:
                # Cell is far enough — use monopole approximation
                inv_dist3 = dist_sq ** (-1.5)
                acc += G * tree.mass[node_id] * dr * inv_dist3
            else:
                # Cell is too close — recurse into children
                for k in range(8):
                    child = tree.children[node_id * 8 + k]
                    if child >= 0:
                        stack.append(child)

    return acc


def brute_force_kernel():
    """
    Return CuPy RawKernel for direct N² force calculation.

    Each thread handles one particle i. It loops over all particles j
    and accumulates the force. This is O(n) work per thread, O(n²) total.

    The memory access pattern is bad — each thread reads ALL particles,
    so there's no data reuse across threads. This is memory-bandwidth-bound.
    """
    if not HAS_CUPY:
        return None

    kernel_code = r'''
    extern "C" __global__
    void direct_force_kernel(
        const float* __restrict__ pos_x,   // n
        const float* __restrict__ pos_y,   // n
        const float* __restrict__ pos_z,   // n
        const float* __restrict__ masses,  // n
        float* __restrict__ acc_x,         // n
        float* __restrict__ acc_y,         // n
        float* __restrict__ acc_z,         // n
        int n,
        float G,
        float eps2
    ) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;

        float xi = pos_x[i];
        float yi = pos_y[i];
        float zi = pos_z[i];

        float ax = 0.0f, ay = 0.0f, az = 0.0f;

        for (int j = 0; j < n; j++) {
            if (i == j) continue;

            float dx = pos_x[j] - xi;
            float dy = pos_y[j] - yi;
            float dz = pos_z[j] - zi;

            float r2 = dx*dx + dy*dy + dz*dz + eps2;
            float inv_r = rsqrtf(r2);
            float inv_r3 = inv_r * inv_r * inv_r;
            float mj = masses[j];

            ax += mj * dx * inv_r3;
            ay += mj * dy * inv_r3;
            az += mj * dz * inv_r3;
        }

        acc_x[i] = G * ax;
        acc_y[i] = G * ay;
        acc_z[i] = G * az;
    }
    '''

    return cp.RawKernel(kernel_code, 'direct_force_kernel')


def barnes_hut_kernel():
    """
    Return CuPy RawKernel for Barnes-Hut force calculation.

    Each thread handles one particle and traverses the tree.
    The tree is stored in flat arrays (not pointers) for GPU access.

    The main challenge is avoiding stack overflow — the tree can be
    30 levels deep, and we need a stack per thread. We use a fixed-size
    stack (64 entries) which is enough for practical octrees.
    """
    if not HAS_CUPY:
        return None

    kernel_code = r'''
    extern "C" __global__
    void barnes_hut_force_kernel(
        const float* __restrict__ pos_x,
        const float* __restrict__ pos_y,
        const float* __restrict__ pos_z,
        float* __restrict__ acc_x,
        float* __restrict__ acc_y,
        float* __restrict__ acc_z,
        const float* __restrict__ tree_com_x,
        const float* __restrict__ tree_com_y,
        const float* __restrict__ tree_com_z,
        const float* __restrict__ tree_mass,
        const float* __restrict__ tree_hw,
        const int* __restrict__ tree_children,  // (max_nodes * 8)
        const bool* __restrict__ tree_is_leaf,
        int n,
        int root,
        float G,
        float eps2,
        float theta
    ) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;

        float xi = pos_x[i];
        float yi = pos_y[i];
        float zi = pos_z[i];

        float ax = 0.0f, ay = 0.0f, az = 0.0f;

        // Stack for tree traversal (fixed size)
        int stack[64];
        int sp = 0;
        stack[sp++] = root;

        while (sp > 0) {
            int node = stack[--sp];
            if (node < 0) continue;

            float dx = tree_com_x[node] - xi;
            float dy = tree_com_y[node] - yi;
            float dz = tree_com_z[node] - zi;

            float r2 = dx*dx + dy*dy + dz*dz + eps2;
            float r = sqrtf(r2);

            if (tree_is_leaf[node]) {
                // Leaf — direct force
                float m = tree_mass[node];
                if (m > 0.0f) {
                    float inv_r3 = 1.0f / (r2 * r);
                    ax += m * dx * inv_r3;
                    ay += m * dy * inv_r3;
                    az += m * dz * inv_r3;
                }
            } else {
                // Internal node — opening criterion
                float s = 2.0f * tree_hw[node];
                if (s / r < theta) {
                    // Far enough — monopole approximation
                    float m = tree_mass[node];
                    float inv_r3 = 1.0f / (r2 * r);
                    ax += m * dx * inv_r3;
                    ay += m * dy * inv_r3;
                    az += m * dz * inv_r3;
                } else {
                    // Too close — push children onto stack
                    for (int k = 0; k < 8; k++) {
                        int child = tree_children[node * 8 + k];
                        if (child >= 0 && sp < 63) {
                            stack[sp++] = child;
                        }
                    }
                }
            }
        }

        acc_x[i] = G * ax;
        acc_y[i] = G * ay;
        acc_z[i] = G * az;
    }
    '''

    return cp.RawKernel(kernel_code, 'barnes_hut_force_kernel')
