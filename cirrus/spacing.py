"""Centre spacing statistics. All coordinates and distances are in metres."""

from functools import lru_cache
from itertools import product
from math import acos, gamma, pi, sqrt

from scipy.integrate import quad
from scipy.special import beta, betainc

import numpy as np
from scipy.spatial import cKDTree

POISSON_FACTOR = gamma(4 / 3) * (3 / (4 * pi)) ** (1 / 3)


def poisson_mean(n_m3):
    """Mean distance to the closest other point of a homogeneous Poisson process."""
    return POISSON_FACTOR / n_m3 ** (1 / 3) if n_m3 > 0 else None


def torus_fraction(r):
    """Fraction within distance r on the periodic unit cube, for uniform points.

    Start with a sphere, remove six caps, then add intersections at 12 edges.
    Triple intersections start only at the corner, where the volume is one.
    """
    if r <= 0:
        return 0.0
    a = 0.5
    if r >= sqrt(3) * a:
        return 1.0
    v = 4 * pi * r**3 / 3
    if r <= a:
        return v
    v -= 2 * pi * (r - a) ** 2 * (2 * r + a)
    if r > sqrt(2) * a:

        def overlap(x):
            radius2 = r * r - x * x
            return radius2 * acos(min(1, a / sqrt(radius2))) - a * sqrt(max(0, radius2 - a * a))

        v += 12 * quad(overlap, a, sqrt(r * r - a * a), epsabs=2e-13)[0]
    return min(1.0, v)


@lru_cache(maxsize=256)
def uniform_mean(count, width):
    """Expected nearest distance conditional on the number in a periodic cube.

    There are count-1 independent neighbours. Integrate their joint survival
    function. The incomplete beta handles the full-sphere region analytically.
    """
    if count < 2:
        return None
    c = 4 * pi / 3
    inner = beta(1 / 3, count) * betainc(1 / 3, count, c / 8) / (3 * c ** (1 / 3))
    outer = 0.0
    if (1 - c / 8) ** (count - 1) > 1.0e-15:
        outer = quad(
            lambda r: (1 - torus_fraction(r)) ** (count - 1),
            0.5,
            sqrt(3) / 2,
            points=[sqrt(2) / 2],
            epsabs=1.0e-13,
        )[0]
    return float(width * (inner + outer))


def image(displacement, width):
    """Minimum-image displacement, including links through periodic faces."""
    return displacement - width * np.rint(displacement / width)


def nearest(x, width=None):
    """Distance and *array index* of the nearest distinct particle."""
    if len(x) < 2:
        return np.full(len(x), np.inf), np.full(len(x), -1, dtype=int)
    if width is not None:
        x = np.where((y := np.remainder(x, width)) >= width, 0, y)
    tree = cKDTree(x, boxsize=width)
    distances, index = tree.query(x, k=2)
    j = (index[:, 0] == np.arange(len(x))).astype(int)
    return distances[np.arange(len(x)), j], index[np.arange(len(x)), j]


@lru_cache(maxsize=12)
def patch_neighbors(case, seed, median_um=None, gamma_k=2.0):
    """True neighbours in the finite billion-particle box, including outside a probe.

    Search adjacent blocks only if their bounding box is within the current
    nearest distance. The cloud has an outer boundary, unlike a periodic parcel.
    """
    from .lidar import patch, target, EDGE

    box = target(case, median_um, gamma_k)
    tile, center, ids, crystals, x, _ = patch(case, seed, median_um, gamma_k)
    n = len(x)
    w = box.width / box.side
    local, _ = nearest(x)
    best = np.full(n, np.inf)
    other = np.full(n, -1, dtype=np.int64)
    dx = np.zeros((n, 3))
    diameter = np.zeros(n)

    def visit(i, rows):
        shapes, points, _ = box.tile(int(i))
        if not len(points):
            return
        d, j = cKDTree(points, balanced_tree=False, compact_nodes=False).query(x[rows], k=2)
        chosen = (box.start[i] + j[:, 0] == ids[rows]).astype(int)
        col = np.arange(len(rows))
        dist = d[col, chosen]
        take = dist < best[rows]
        which = rows[take]
        idx = j[col, chosen][take]
        best[which] = dist[take]
        other[which] = box.start[i] + idx
        dx[which] = points[idx] - x[which]
        diameter[which] = shapes.d[idx]

    if n:
        visit(tile, np.arange(n))
        # Standard blocks contain about 240,000 centres. Keep the search
        # exact even in the unlikely event that further blocks are needed.
        lo = np.maximum(0, np.floor((x.min(0) - best.max()) / w)).astype(int)
        hi = np.minimum(box.side - 1, np.floor((x.max(0) + best.max()) / w)).astype(int)
        for node in product(*(range(a, b + 1) for a, b in zip(lo, hi, strict=True))):
            i = np.ravel_multi_index(node, (box.side,) * 3)
            if i == tile:
                continue
            relative = x - np.asarray(node) * w
            gap = np.maximum(0, np.maximum(-relative, relative - w))
            nearby = np.flatnonzero(np.sum(gap**2, axis=1) < best**2)
            if len(nearby):
                visit(i, nearby)
    return dict(
        expected_count=box.pop.n * EDGE**3,
        realized_m3=n / EDGE**3,
        volume_spacing_mm=1e3 / box.pop.n ** (1 / 3),
        poisson_mean_mm=1e3 * poisson_mean(box.pop.n),
        mean_mm=float(best.mean() * 1e3) if n else None,
        id=other.tolist(),
        index=[int(i) for i in np.where(np.isin(other, ids), np.searchsorted(ids, other), -1)],
        diameter_um=(1e6 * diameter).tolist(),
        gap_lower_mm=((best - 0.5 * (diameter + crystals.d)) * 1e3).tolist(),
        distance_mm=(best * 1e3).tolist(),
        delta_mm=(dx * 1e3).tolist(),
        inside_only_mm=[float(v) * 1e3 if np.isfinite(v) else None for v in local],
    )
