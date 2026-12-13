"""Partial horizontal alignment of single plates, in the local cloud frame (+z up)."""

import numpy as np

from .habits import PLATE
from .importance import frame, normalized

CLOUDS = ("isotropic", "horizontal", "dynamic")
MIN_UM, MAX_UM = 100.0, 3000.0


def eligible(kind, d_um):
    return (kind == PLATE) & (d_um >= MIN_UM) & (d_um <= MAX_UM)


def rotate_normal(slope, spin):
    """Body z is the upper basal normal. Spin in that plane is uniform."""
    z = normalized(np.column_stack((slope, np.ones(len(spin)))))
    rot = np.zeros((len(spin), 3, 3))
    rot[:, 0, 0] = rot[:, 1, 1] = np.cos(spin)
    rot[:, 1, 0] = np.sin(spin)
    rot[:, 0, 1] = -np.sin(spin)
    rot[:, 2, 2] = 1.0
    return frame(z) @ rot


def aligned_draw(shot, d_um, source, rng, importance):
    """Mixture on R² of slopes. No spherical Jacobian in a ratio on the same plane."""
    sigma = np.tan(np.deg2rad(shot.sigma))
    n = len(d_um)
    eps = rng.standard_normal((n, 2))
    spin = rng.uniform(0, 2 * np.pi, n)
    branch = np.full(n, 3, dtype=np.uint8)
    width = np.full(n, sigma)
    slopes = sigma * eps
    weights = np.ones(n)
    if importance:
        # Positive local z points toward the satellite. Sample the central diffraction
        # peak and its surroundings even when a physical draw would miss them.
        center = source[:, :2] / source[:, 2, None]
        core = 0.30 * shot.laser["nm"] * 1.0e-3 / d_um
        pick = rng.random(n)
        branch[pick < 0.30] = 4
        branch[(pick >= 0.30) & (pick < 0.50)] = 5
        width[branch == 4] = core[branch == 4]
        width[branch == 5] = core[branch == 5] * 6
        m = branch != 3
        slopes[m] = center[m] + width[m, None] * eps[m]

        def logpdf(x, s):
            return -0.5 * np.sum(x**2, axis=1) / s**2 - 2 * np.log(s)

        logp = logpdf(slopes, sigma)
        offset = slopes - center
        logq = np.logaddexp.reduce(
            [
                np.log(0.50) + logp,
                np.log(0.30) + logpdf(offset, core),
                np.log(0.20) + logpdf(offset, 6 * core),
            ]
        )
        weights = np.exp(logp - logq)
    return rotate_normal(slopes, spin), weights, branch, width


def physical(shot, kind, d_um, poses, stream):
    """Instrument-independent physical realization for a cube or a uniform beam."""
    chosen = np.zeros(len(kind), dtype=bool)
    if shot.cloud != "horizontal" or not shot.aligned:
        return poses, chosen
    rng = np.random.default_rng([shot.seed, stream])
    possible = eligible(kind, d_um)
    chosen = possible & (rng.random(len(kind)) < shot.aligned)
    result = poses.copy()
    # Sweeping the fraction keeps each already aligned normal fixed.
    rotations = aligned_draw(shot, d_um[possible], None, rng, False)[0]
    result[chosen] = rotations[chosen[possible]]
    return result, chosen


def weighted(shot, row, poses):
    """Sample the two disjoint latent populations with a known allocation."""
    n = len(poses)
    eligible_mask = eligible(row["kind"], row["d_um"])
    f = shot.aligned
    rng = np.random.default_rng([shot.seed, 8213])
    allocation = 0.5 if 0 < f < 1 else f
    chosen = eligible_mask & (rng.random(n) < allocation)
    mix = np.ones(n)
    if 0 < f < 1:
        mix[chosen] = f / allocation
        mix[eligible_mask & ~chosen] = (1 - f) / (1 - allocation)
    source = -np.column_stack([row[key][chosen] for key in ("kx", "ky", "kz")])
    rot, w, branch, width = aligned_draw(shot, row["d_um"][chosen], source, rng, True)
    poses[chosen] = rot
    row["orientation_weight"][chosen] = w
    row["proposal"][chosen] = branch
    row["proposal_width"][chosen] = width
    body = np.einsum("nji,nj->ni", rot, source)
    for i, axis in enumerate("xyz"):
        row["source_body_" + axis][chosen] = body[:, i]
    row["alignment_weight"] = mix
    row["aligned_plate"] = chosen
    row["weight"] *= mix


def tilt(poses):
    return np.rad2deg(np.arccos(np.clip(abs(poses[:, 2, 2]), 0, 1)))
