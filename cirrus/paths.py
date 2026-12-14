"""Small-angle transfer with a discrete mixture of forward scattering heights."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class Screens:
    """One-way optical-depth increments, locations down the beam and E|θ|²."""

    depth: np.ndarray
    location: np.ndarray
    width2: np.ndarray


@lru_cache(maxsize=1)
def _points():
    """Common scrambled Sobol prefix for all orders, settings and frames."""
    from scipy.stats import qmc

    # Three coordinates for conditional deflection plus up to 63 collisions.
    # This sequence is independent of particle orientations and detector noise.
    points = qmc.Sobol(d=66, scramble=True, seed=109).random_base2(12).T.copy()
    points.flags.writeable = False
    return points


def path_quadrature(screens, distance, tau, w, fov, count, samples, *, angular=None, cancel=None):
    """Integrate over the locations of j independent diffraction events.

    Each set of locations gives a joint circular Gaussian in transverse
    displacement X and deflection Y at reversal. Integrate the circular
    aperture analytically. With a nonconstant backscatter curve, draw X
    inside the aperture and Y conditional on X. The extra integration
    coordinates never enter the aperture fraction or the direct return.
    """
    if samples not in (256, 1024, 4096) or not 1 <= count <= 64:
        raise ValueError("Проверьте число путей и порядок рассеяния")
    points = _points()[:, :samples]
    cumulative = np.cumsum(screens.depth)
    accepted = np.empty((count, len(tau)))
    accepted[0] = -np.expm1(-2 * (fov / w) ** 2)
    result, tail = None, None
    if angular is not None:
        angles, iq, layers = angular
        edges = (angles[1:] + angles[:-1]) / 2
        result = np.empty((*accepted.shape, 2))
        result[0] = iq[layers, 0]
        tail = np.zeros_like(tau, dtype=float)
        radial = -np.log1p(-points[1])
        cos_phi = np.cos(2 * np.pi * points[2])

    # Work in blocks so even a long vertical profile has bounded memory use.
    block = min(128, 131072 // samples)
    for start in range(0, len(tau), block):
        sl = slice(start, start + block)
        depth = tau[sl, None]
        vx = np.broadcast_to(w[sl, None] ** 2 / 2, (len(depth), samples)).copy()
        radius2 = fov[sl, None] ** 2
        if angular is not None:
            vy = np.zeros_like(vx)
            cov = np.zeros_like(vx)
            probability = np.exp(-tau[sl])
        for j in range(1, count):
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Расчёт остановлен")
            # tau ends halfway through the slice containing the reversal.
            # Truncation of the full CDF automatically gives it half weight.
            hit = np.searchsorted(cumulative, depth * points[j + 2], side="right")
            np.minimum(hit, len(cumulative) - 1, out=hit)
            distance_left = np.maximum(0, distance[sl, None] - screens.location[hit])
            width = np.where(depth > 0, screens.width2[hit], 0.0)
            vx += width * distance_left**2
            fraction = -np.expm1(-radius2 / vx)
            accepted[j, sl] = fraction.mean(axis=1)
            if angular is None:
                continue
            vy += width
            cov += width * distance_left
            probability = probability * tau[sl] / j
            tail[sl] += probability * np.exp(-(angles[-1] ** 2) / np.maximum(vy, 1e-250)).mean(
                axis=1
            )

            # Isotropy allows X to be on the horizontal axis without loss.
            slope = cov / vx
            mu = slope * np.sqrt(-vx * np.log1p(-fraction * points[0]))
            residual = np.maximum(0, vy - cov * slope)
            b = np.sqrt(residual * radial)
            deflection = np.sqrt(np.maximum(0, mu**2 + b**2 + 2 * mu * b * cos_phi))
            rings = np.searchsorted(edges, deflection)
            values = iq[layers[sl, None], rings]
            result[j, sl] = (
                np.einsum("ij,ijk->ik", fraction, values) / fraction.sum(axis=1)[:, None]
            )

    return accepted, result, float(tail.max()) if tail is not None else None
