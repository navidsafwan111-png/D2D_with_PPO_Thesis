"""
topology.py — the 7-cell hexagonal layout.

WHY A HEX CLUSTER AND NOT A GRID OF SQUARES
The 1-centre + 6-surrounding hexagonal cluster is the standard cellular
deployment geometry (3GPP, and every textbook). It is the smallest layout in
which one cell is FULLY surrounded by interferers on all sides — the centre
cell has six first-tier neighbours. That is exactly the situation your thesis
is about: a policy trained on the centre cell experiences realistic inter-cell
interference from every direction, not the lopsided interference an edge cell
sees. Use the centre cell for any "typical cell" claim you make.

GEOMETRY
Each cell has radius R (centre-to-vertex). Neighbouring gNBs sit at the
inter-site distance ISD = R * sqrt(3), at 0, 60, 120, 180, 240, 300 degrees
from the centre gNB. With R = 500 m that is ISD = 866 m and a cluster roughly
2.7 km across.

USER PLACEMENT — A DELIBERATE SIMPLIFICATION
Users are placed uniformly in a DISC of radius `cluster_radius`, not inside
the exact hexagonal union. Sampling uniformly inside a union of hexagons
requires rejection sampling, and the disc is a very close approximation that
makes the mobility boundary (reflect off a circle) trivial and exact. Cell
association is still done by true nearest-gNB, so the cell shapes that emerge
ARE the correct Voronoi/hexagonal ones — only the outer boundary of the whole
cluster is rounded rather than scalloped. State this in your report; it does
not affect any interference conclusion.

SINGLE-CELL MODE
With n_cells = 1 this module degenerates to one gNB at the origin and a disc
of radius `cluster_radius`. Keeping that path alive is what lets you validate
that the multi-cell code did not break the physics: set n_cells = 1 and the
paper's single-cell figures must still reproduce.
"""

import numpy as np

SQRT3 = np.sqrt(3.0)


def gnb_positions(n_cells, cell_radius):
    """
    Return (n_cells, 2) gNB coordinates, centred on the origin.

    n_cells = 1 -> just the centre.
    n_cells = 7 -> centre + first tier of six, at ISD = R*sqrt(3).

    Index 0 is ALWAYS the centre cell. Evaluate "a typical cell" on index 0;
    cells 1-6 are edge cells with neighbours on one side only, and mixing them
    into a per-cell average will understate inter-cell interference.
    """
    if n_cells == 1:
        return np.zeros((1, 2))
    if n_cells != 7:
        raise ValueError(
            f"n_cells must be 1 or 7 (got {n_cells}). A 7-cell cluster is the "
            "smallest layout with a fully-surrounded centre cell; other counts "
            "would need a different tiling and are not implemented."
        )
    isd = cell_radius * SQRT3
    angles = np.deg2rad(np.arange(0, 360, 60))
    ring = np.stack([isd * np.cos(angles), isd * np.sin(angles)], axis=1)
    return np.vstack([np.zeros((1, 2)), ring])


def cluster_radius(n_cells, cell_radius):
    """Radius of the disc that users are scattered in."""
    if n_cells == 1:
        return cell_radius
    return cell_radius * SQRT3 + cell_radius      # ISD + R


def sample_in_disc(n, radius, rng):
    """
    n points uniform over a disc of the given radius, centred on the origin.

    Note the sqrt: sampling r uniformly in [0, R] would pile points up near
    the centre. r = R*sqrt(U) gives uniform AREA density — the same trap as in
    mobility.place_pairs.
    """
    r = radius * np.sqrt(rng.uniform(0.0, 1.0, size=n))
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n)
    return np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)


def reflect_into_disc(pos, radius):
    """
    Keep users inside the circular cluster boundary by reflecting them back
    along their radius vector, rather than clipping.

    Clipping would pile users up exactly on the boundary ring and distort the
    interference statistics for every edge cell — the same reason the
    single-cell version reflects off the square walls instead of clipping.
    """
    r = np.linalg.norm(pos, axis=1)
    over = r > radius
    if np.any(over):
        # Reflect: a user at distance r > R comes back to 2R - r.
        scale = np.ones_like(r)
        scale[over] = (2.0 * radius - r[over]) / np.maximum(r[over], 1e-9)
        scale = np.maximum(scale, 0.0)        # a huge overshoot lands at centre
        pos = pos * scale[:, None]
    return pos


def associate(positions, gnbs):
    """
    Nearest-gNB cell association.

    Returns (cell_index, distance_to_serving_gnb), each length n.

    This is recomputed every epoch as users move, which is what creates the
    handover events that `handover.py` then applies hysteresis to. Without
    hysteresis a user sitting exactly on a cell boundary would flip serving
    cell every single epoch — the ping-pong effect your literature review
    already cites.
    """
    d = np.linalg.norm(positions[:, None, :] - gnbs[None, :, :], axis=-1)
    idx = np.argmin(d, axis=1)
    return idx, d[np.arange(len(positions)), idx]


def distances_to_all_gnbs(positions, gnbs):
    """(n_users, n_cells) distance matrix — needed for inter-cell interference."""
    return np.linalg.norm(positions[:, None, :] - gnbs[None, :, :], axis=-1)
