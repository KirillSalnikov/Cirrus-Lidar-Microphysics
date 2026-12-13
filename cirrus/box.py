"""Reproducible, bounded-memory generation of a homogeneous volume of cirrus."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import repeat
from math import ceil, gamma, pi

import numpy as np
from scipy.spatial import cKDTree

from .geometry import properties
from .habits import NAMES
from .physics import fall_speed
from .sampling import Population


def positions(rng, d, width):
    """Uniform centres, with a radius guard at tile faces and hard-sphere rejection."""
    if len(d) == 0:
        return np.empty((0, 3)), 0
    if d.max() >= width:
        raise ValueError("Tile smaller than particle")

    def draw(size):
        return size[:, None] * 0.5 + (width - size[:, None]) * rng.random((len(size), 3))

    x = draw(d)
    retries = 0
    for _ in range(32):
        tree = cKDTree(x, balanced_tree=False, compact_nodes=False)
        pairs = tree.query_pairs(d.max(), output_type="ndarray")
        i, j = pairs.T
        sep = x[i] - x[j]
        overlap = np.sum(sep**2, axis=1) < (0.5 * (d[i] + d[j])) ** 2
        if not overlap.any():
            return x, retries
        redo = np.unique(j[overlap])
        x[redo] = draw(d[redo])
        retries += len(redo)
    raise RuntimeError("Position rejection failed")


@dataclass
class Box:
    count: int
    seed: int = 42
    case: str = "verify6"
    target: int = 262144
    calibrate: bool = True
    median_um: float | None = None
    gamma_k: float = 2.0

    def __post_init__(self):
        if self.count < 1 or self.target < 1 or self.seed < 0:
            raise ValueError("Expected positive count and target, nonnegative seed")
        self.pop = Population(self.case, self.calibrate, self.median_um, self.gamma_k)
        self.width = (self.count / self.pop.n) ** (1 / 3)
        self.side = ceil(np.cbrt(self.count / self.target))
        self.tiles = self.side**3
        self.counts = np.random.default_rng([self.seed, 0]).multinomial(
            self.count, np.full(self.tiles, 1 / self.tiles)
        )
        self.start = self.counts.cumsum() - self.counts

    def tile(self, i):
        if not 0 <= i < self.tiles:
            raise IndexError(i)
        rng = np.random.default_rng([self.seed, i + 1])
        shapes = self.pop.sample(rng, int(self.counts[i]))
        w = self.width / self.side
        xyz, redraw = positions(rng, shapes.d, w)
        xyz += w * np.asarray(np.unravel_index(i, (self.side,) * 3))
        return shapes, xyz, redraw

    def lookup(self, particle_id):
        if not 0 <= particle_id < self.count:
            raise IndexError(particle_id)
        i = int(np.searchsorted(self.start, particle_id, side="right") - 1)
        j = particle_id - self.start[i]
        shapes, xyz, _ = self.tile(i)
        return shapes.at(j), xyz[j]


def tile_stats(box, i):
    shapes, xyz, redraw = box.tile(i)
    counts = np.bincount(shapes.kind, minlength=len(NAMES))
    if not len(shapes):
        return counts, np.zeros(6), redraw
    m, area, _ = properties(shapes)
    speed = fall_speed(box.pop.air, shapes.d, m, area)
    if not (
        np.isfinite(speed).all()
        and (speed > 0).all()
        and (xyz >= 0).all()
        and (xyz <= box.width).all()
    ):
        raise RuntimeError(f"Invalid particle in tile {i}")
    # A subsample in the interior, away from all tile faces.
    w = box.width / box.side
    margin = 2 / np.cbrt(box.pop.n)
    inner = xyz[:512] % w
    inner = np.all((inner >= margin) & (inner <= w - margin), axis=1)
    nn = np.array([])
    if inner.any():
        tree = cKDTree(xyz, balanced_tree=False, compact_nodes=False)
        nn = tree.query(xyz[:512][inner], k=2)[0][:, 1]
        nn = nn[nn < margin]
    return (
        counts,
        np.array([m.sum(), area.sum(), speed.sum(), shapes.d.sum(), nn.sum(), len(nn)]),
        redraw,
    )


def audit(box, jobs=1):
    """Stream all physical particles, including spatial exclusion and settling."""
    counts = np.zeros(len(NAMES), dtype=np.int64)
    totals = np.zeros(6)
    redraw = 0
    if jobs < 1:
        raise ValueError("Expected at least one worker")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for c, s, r in pool.map(tile_stats, repeat(box), range(box.tiles), chunksize=4):
            counts += c
            totals += s
            redraw += r
    if counts.sum() != box.count:
        raise RuntimeError("Particle count mismatch")
    mass, area, speed, d, distance, sampled = totals
    n = box.pop.n
    return {
        "case": box.case,
        "seed": box.seed,
        "count": box.count,
        "target": box.target,
        "tiles": box.tiles,
        "calibrated": box.calibrate and box.pop.gamma is None,
        "gamma": vars(box.pop.gamma) if box.pop.gamma else None,
        "observed_IWC_mg_m3": box.pop.observed_iwc * 1e6,
        "scale": float(box.pop.scale),
        "air": {
            "T_K": box.pop.air.t,
            "p_Pa": box.pop.air.p,
            "z_m": box.pop.air.z,
            "w_m_s": box.pop.air.w,
            "rhi": box.pop.air.rhi,
            "rho_kg_m3": float(box.pop.air.density),
            "mu_Pa_s": box.pop.air.viscosity,
        },
        "classes": dict(zip(NAMES, counts.tolist())),
        "N_m3": n,
        "side_m": box.width,
        "mean_poisson_neighbor_m": gamma(4 / 3) * (3 / (4 * pi * n)) ** (1 / 3),
        "mean_sampled_neighbor_m": float(distance / sampled) if sampled else None,
        "sampled_neighbors": int(sampled),
        "redraws": redraw,
        "mass_kg": float(mass),
        "IWC_mg_m3": float(mass / box.width**3 * 1e6),
        "target_IWC_mg_m3": box.pop.iwc * 1e6,
        "geometric_extinction_km_1": float(2000 * area / box.width**3),
        "mean_D_um": float(d / box.count * 1e6),
        "mean_fall_speed_m_s": float(speed / box.count),
    }
