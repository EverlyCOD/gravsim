"""
tree.py — GPU Octree builder for Barnes-Hut

The octree is built in 3 stages:
1. Compute Morton codes (spatial hash via Z-order curve)
2. Sort particles by Morton code (radix sort)
3. Build tree bottom-up from sorted Morton codes

Morton codes interleave the bits of (x, y, z) coordinates into
a single integer. This gives a space-filling curve that preserves
spatial locality — nearby particles have similar Morton codes.

The tree is stored as flat arrays (not pointer-based) for GPU:
- parent[i]: parent node index
- children[i*8 + k]: 8 children of node i
- center[i]: (3,) center of cell i
- half_width[i]: half-width of cell i
- mass[i]: total mass in cell i
- com[i]: (3,) center of mass in cell i
- is_leaf[i]: whether node i is a leaf

Total memory per node: ~80 bytes
For 1M particles: ~80 MB (fits in GPU memory)
"""

import numpy as np

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False
    cp = None


def compute_morton_codes(positions, bounding_box):
    """
    Compute 30-bit Morton codes from 3D positions.

    Each coordinate gets 10 bits (1024 distinct values).
    Bits are interleaved: z29 y29 x29 z28 y28 x28 ... z0 y0 x0

    This is the key to the Barnes-Hut algorithm — sorting by
    Morton code groups nearby particles together.
    """
    xp = cp if isinstance(positions, cp.ndarray) else np

    xmin, ymin, zmin, xmax, ymax, zmax = bounding_box
    scale_x = 1023.0 / max(xmax - xmin, 1e-10)
    scale_y = 1023.0 / max(ymax - ymin, 1e-10)
    scale_z = 1023.0 / max(zmax - zmin, 1e-10)

    # Normalize to [0, 1023]
    ix = xp.clip(((positions[:, 0] - xmin) * scale_x).astype(xp.int32), 0, 1023)
    iy = xp.clip(((positions[:, 1] - ymin) * scale_y).astype(xp.int32), 0, 1023)
    iz = xp.clip(((positions[:, 2] - zmin) * scale_z).astype(xp.int32), 0, 1023)

    # Interleave bits (Morton encoding)
    # This is the magic: by interleaving bits, we get a Z-order
    # curve that preserves 3D spatial locality in 1D
    morton = _interleave_bits(ix, iy, iz, xp)

    return morton


def _interleave_bits(x, y, z, xp):
    """
    Interleave 10 bits each from x, y, z into a 30-bit Morton code.

    Bit layout: z9 y9 x9 z8 y8 x8 ... z0 y0 x0

    This is done by spreading each value's bits to every 3rd position
    and OR-ing them together. The standard trick uses magic numbers.
    """
    def spread_bits(v):
        # Spread 10 bits to every 3rd bit position
        v = v & 0x3FF  # 10 bits
        v = (v | (v << 16)) & 0x30000FF
        v = (v | (v <<  8)) & 0x300F00F
        v = (v | (v <<  4)) & 0x30C30C3
        v = (v | (v <<  2)) & 0x9249249
        return v

    return spread_bits(z) << 2 | spread_bits(y) << 1 | spread_bits(x)


def _morton_to_level(morton1, morton2):
    """
    Find the level at which two Morton codes diverge.
    This determines the lowest common ancestor in the octree.

    For example:
      0b101100 and 0b101101 diverge at bit 0 (level 9)
      0b101100 and 0b101011 diverge at bit 2 (level 8)
    """
    if morton1 == morton2:
        return 30  # same cell (shouldn't happen for different particles)

    xor = morton1 ^ morton2
    # Find highest set bit — this is where they diverge
    level = 30 - (int(xor).bit_length())
    return max(level, 0)


class Octree:
    """
    GPU-friendly octree stored as flat arrays.

    The tree has n leaf nodes (one per particle) and up to n-1
    internal nodes. Total nodes <= 2n.

    Nodes are indexed so that:
    - Leaf nodes: indices [0, n)
    - Internal nodes: indices [n, 2n)
    """

    def __init__(self, particles, theta=0.5, device='cpu'):
        self.n = particles.n
        self.theta = theta  # opening angle
        self.device = device
        xp = cp if device == 'gpu' else np

        # Build the tree
        self._build(particles)

    def _build(self, particles):
        """Build octree from particle positions."""
        xp = cp if self.device == 'gpu' else np

        # 1. Compute bounding box (parallel reduction)
        pos = particles.positions
        if self.device == 'gpu':
            pos_np = pos.get()
        else:
            pos_np = pos

        xmin = pos_np.min(axis=0)
        xmax = pos_np.max(axis=0)
        margin = (xmax - xmin).max() * 0.01
        self.bounding_box = (
            xmin[0] - margin, xmin[1] - margin, xmin[2] - margin,
            xmax[0] + margin, xmax[1] + margin, xmax[2] + margin
        )

        # 2. Compute Morton codes
        self.morton_codes = compute_morton_codes(pos, self.bounding_box)

        # 3. Sort particles by Morton code
        if self.device == 'gpu':
            sorted_indices = cp.argsort(self.morton_codes)
        else:
            sorted_indices = np.argsort(self.morton_codes)

        self.sorted_indices = sorted_indices
        self.sorted_morton = self.morton_codes[sorted_indices]

        # 4. Build tree structure
        self._build_structure(xp)

        # 5. Compute cell properties (mass, center of mass)
        self._compute_properties(particles, xp)

    def _build_structure(self, xp):
        """
        Build octree structure from sorted Morton codes.

        For each pair of adjacent sorted Morton codes, find their
        lowest common ancestor (LCA). The LCA level tells us which
        octree cell they share.

        This is the clever part — instead of inserting particles
        one by one (sequential), we can build the tree structure
        by scanning the sorted Morton codes once.
        """
        n = self.n
        max_nodes = 2 * n

        # Allocate arrays
        self.parent = xp.full(max_nodes, -1, dtype=xp.int32)
        self.children = xp.full(max_nodes * 8, -1, dtype=xp.int32)
        self.cell_center = xp.zeros((max_nodes, 3), dtype=xp.float32)
        self.cell_half_width = xp.zeros(max_nodes, dtype=xp.float32)
        self.mass = xp.zeros(max_nodes, dtype=xp.float32)
        self.com = xp.zeros((max_nodes, 3), dtype=xp.float32)
        self.is_leaf = xp.zeros(max_nodes, dtype=xp.bool_)

        # All particles are leaves initially
        self.is_leaf[:n] = True

        # Root node
        root = n  # first internal node
        cx = (self.bounding_box[0] + self.bounding_box[3]) / 2
        cy = (self.bounding_box[1] + self.bounding_box[4]) / 2
        cz = (self.bounding_box[2] + self.bounding_box[5]) / 2
        hw = max(
            self.bounding_box[3] - self.bounding_box[0],
            self.bounding_box[4] - self.bounding_box[1],
            self.bounding_box[5] - self.bounding_box[2]
        ) / 2

        self.cell_center[root] = xp.array([cx, cy, cz])
        self.cell_half_width[root] = hw

        # Build internal nodes by scanning sorted Morton codes
        # For each adjacent pair, find the LCA level
        # Nodes at each level are created as needed

        # This is a simplified version — the full GPU implementation
        # uses a parallel algorithm (see tree_build.cu)
        node_count = n + 1  # next available internal node index

        if self.device == 'cpu':
            # CPU: straightforward sequential build
            # Map from (level, cell_index) -> node_id
            # For CPU we use a simple recursive approach
            sorted_morton_np = self.sorted_morton if isinstance(self.sorted_morton, np.ndarray) else self.sorted_morton.get()
            self._build_recursive(sorted_morton_np, 0, n, root, node_count)

    def _build_recursive(self, sorted_morton, start, end, node_id, node_count):
        """Recursively build tree structure (CPU only)."""
        if end - start <= 1:
            # Leaf node — assign particle
            if end > start:
                self.children[node_id * 8] = self.sorted_indices[start]
            return node_count

        # Find split point in Morton code
        first_morton = sorted_morton[start]
        last_morton = sorted_morton[end - 1]

        # Find the bit level where we need to split
        split_level = _morton_to_level(first_morton, last_morton)

        # Binary search for the split point
        lo, hi = start, end
        while lo < hi:
            mid = (lo + hi) // 2
            mid_level = _morton_to_level(first_morton, sorted_morton[mid])
            if mid_level >= split_level:
                lo = mid + 1
            else:
                hi = mid
        split = lo

        # Create child nodes and recurse
        if split > start:
            child_id = node_count
            node_count += 1
            self.parent[child_id] = node_id
            self.children[node_id * 8] = child_id
            # Set child center/half_width based on octant
            self.cell_half_width[child_id] = self.cell_half_width[node_id] / 2
            node_count = self._build_recursive(sorted_morton, start, split, child_id, node_count)

        if split < end:
            child_id = node_count
            node_count += 1
            self.parent[child_id] = node_id
            self.children[node_id * 8 + 1] = child_id
            self.cell_half_width[child_id] = self.cell_half_width[node_id] / 2
            node_count = self._build_recursive(sorted_morton, split, end, child_id, node_count)

        return node_count

    def _compute_properties(self, particles, xp):
        """
        Compute mass and center of mass for each cell.
        Done bottom-up (leaves first, then parents).
        """
        n = self.n
        pos = particles.positions
        masses = particles.masses

        # Leaf nodes: mass = particle mass, COM = particle position
        self.mass[:n] = masses[self.sorted_indices]
        self.com[:n] = pos[self.sorted_indices]

        # Internal nodes: sum of children's masses and weighted positions
        # Process from deepest internal node up to root
        for i in range(2 * n - 1, n - 1, -1):  # internal nodes, bottom-up
            total_mass = 0.0
            weighted_pos = xp.zeros(3, dtype=xp.float32)
            for k in range(8):
                child = self.children[i * 8 + k]
                if child >= 0:
                    total_mass += self.mass[child]
                    weighted_pos += self.mass[child] * self.com[child]
            self.mass[i] = total_mass
            if total_mass > 0:
                self.com[i] = weighted_pos / total_mass

    def get_stats(self):
        """Return tree statistics."""
        xp = cp if self.device == 'gpu' else np
        n_internal = xp.sum(~self.is_leaf[:2*self.n])
        return {
            'n_particles': self.n,
            'n_internal': int(n_internal),
            'total_nodes': self.n + int(n_internal),
            'max_depth': 30,  # Morton code depth
            'theta': self.theta,
        }
