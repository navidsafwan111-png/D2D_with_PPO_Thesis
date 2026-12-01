"""
mobility.py — Phase 1a: the mobility model.

CHANGED FOR MULTI-CELL
The single-cell version scattered users in a [0, 600]^2 square with the gNB at
the centre of it. The cluster version scatters them in a DISC of radius
`cluster_radius` centred on the ORIGIN, because that is the natural shape of a
hexagonal cluster and because reflecting off a circle is exact and cheap. All
coordinates are now origin-centred (users have negative coordinates); nothing
downstream should assume positions are positive.

With n_cells = 1 this is a disc of radius `cell_radius` with one gNB at the
origin — still a single cell, just round instead of square. That shifts the
absolute sum-rate numbers slightly versus the old square layout (different
area, different edge effects) but nothing qualitative.

LEARNING GOAL (NumPy)
Every position is an (N, 2) float array and every operation is vectorised. If
you catch yourself writing `for i in range(n_users)`, stop and ask whether it
can be an array op — that habit is what keeps a 200-pair, 7-cell simulation
finishing in seconds instead of minutes.

HOMOGENEOUS SPEED
Every user moves at exactly `speed`. See config.py: a per-user speed
distribution is a different experiment and cannot be plotted on the speed axis
of Figs. 7 and 11.
"""

import numpy as np

from topology import sample_in_disc, reflect_into_disc


class RandomWalkMobility:
    """Vectorised random walk inside a disc, with reflecting boundary."""

    def __init__(self, n_users, cluster_radius, speed, epoch_duration, rng):
        self.n_users = n_users
        self.radius = cluster_radius
        self.step_len = speed * epoch_duration   # metres moved per env step
        self.rng = rng
        self.positions = disc_points(n_users, cluster_radius, rng)

    def place_pairs(self, n_pairs, max_sep, rng=None):
        """
        Create D2D pairs: a Source uniformly placed in the cluster, and a
        Destination uniformly placed within a disc of radius `max_sep` of it.

        Returns (src_pos, dst_pos), each (n_pairs, 2).

        The sqrt on the radius is the uniform-area correction again — without
        it Destinations cluster unrealistically close to their Source and every
        D2D link looks better than it should.
        """
        rng = rng if rng is not None else self.rng
        # One row of four uniforms PER PAIR, drawn as a single (n, 4) block.
        # Row i depends only on the stream and i, so pair i sits in the same
        # place whether the network has 20 pairs or 160 (prefix-consistent).
        u = rng.random((n_pairs, 4))
        src = _from_unit(u[:, 0], u[:, 1], self.radius)
        # Uniform over the ANNULUS [d_min, max_sep]: equal-area, like the
        # sqrt below, but never closer than d_min.
        d_min = min(float(getattr(self, "min_pair_distance", 0.0)), float(max_sep))
        radius = np.sqrt(d_min ** 2 + u[:, 2] * (max_sep ** 2 - d_min ** 2))
        angle = 2.0 * np.pi * u[:, 3]
        offset = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)
        dst = reflect_into_disc(src + offset, self.radius)
        # Reflecting a Destination back inside the cell can pull it towards
        # its Source. Any pair left closer than d_min is moved to exactly d_min
        # from its Source, pointing towards the cell centre -- which stays
        # inside the cell for any Source, since d_min << radius.
        if d_min > 0.0:
            sep = np.linalg.norm(dst - src, axis=1)
            bad = sep < d_min
            if bad.any():
                inward = -src[bad]
                norm = np.linalg.norm(inward, axis=1, keepdims=True)
                inward = np.where(norm > 1e-9, inward / np.maximum(norm, 1e-9),
                                  np.array([[1.0, 0.0]]))
                dst[bad] = src[bad] + d_min * inward
        return src, dst

    def step(self, positions, rng=None):
        """
        Move every user one epoch. Takes (n, 2), returns a NEW (n, 2).

        Pure-function style (no in-place mutation) is what makes it trivial to
        replay an identical trajectory for the paired-seed comparison every
        figure depends on.
        """
        n = positions.shape[0]
        rng = rng if rng is not None else self.rng
        theta = rng.uniform(0.0, 2.0 * np.pi, size=n)
        delta = self.step_len * np.stack([np.cos(theta), np.sin(theta)], axis=1)
        return reflect_into_disc(positions + delta, self.radius)


def _from_unit(u_r, u_a, radius):
    """Map two uniforms per point to a uniform point in a disc (sqrt = equal area)."""
    r = radius * np.sqrt(u_r)
    a = 2.0 * np.pi * u_a
    return np.stack([r * np.cos(a), r * np.sin(a)], axis=1)


def disc_points(n, radius, rng):
    """
    n uniform points in a disc, PREFIX-CONSISTENT: point i is the same for
    any n, because each point uses its own row of a single (n, 2) draw.
    `sample_in_disc` draws all radii then all angles, so its i-th point
    changes whenever n changes -- which moved every user whenever K or M did.
    """
    u = rng.random((n, 2))
    return _from_unit(u[:, 0], u[:, 1], radius)


def pairwise_distance(a, b):
    """
    Euclidean distance between every point in `a` (n,2) and every point in
    `b` (m,2). Returns (n, m).

    Broadcasting: a[:, None, :] is (n,1,2), b[None, :, :] is (1,m,2); NumPy
    broadcasts to (n,m,2) and we reduce the last axis. One line, no loops.
    """
    diff = a[:, None, :] - b[None, :, :]
    return np.linalg.norm(diff, axis=-1)


def distance_to_point(a, point):
    """Distance from each row of `a` (n,2) to a single (2,) point -> (n,)."""
    return np.linalg.norm(a - np.asarray(point)[None, :], axis=1)
