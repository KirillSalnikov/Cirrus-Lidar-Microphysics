"""Small-angle interparticle scattering with one MBS backscatter per path.

The Gaussian diffraction lobe is scalar. Directional dependence and the
polarization change in the narrow forward lobe are neglected. See ROTATION.md.
"""

from functools import lru_cache

import numpy as np
from scipy.special import gammainc
from scipy.stats import qmc

from .geometry import properties

ORDERS = 12  # Includes the single backscattering event.


@lru_cache(maxsize=12)
def disk_radii(pop):
    """CDF for another collision, tilted by projected area, not by number."""
    pilot, weight = pop.area_sample(np.random.default_rng(21638), 65536)
    _, area, _ = properties(pilot)
    perm = np.argsort(area)
    cdf = np.cumsum((weight * area)[perm])
    return np.sqrt(area[perm] / np.pi), cdf / cdf[-1]


@lru_cache(maxsize=24)
def deflections(pop, wavelength, orders=ORDERS, power=10):
    """Extra radial displacement per metre of penetration for each path order.

    Conditional on count, distances from the turning event on either leg are
    iid uniform. Convolution of isotropic Gaussians adds radial second moments.
    Azimuth of the resulting transverse displacement is integrated analytically.
    """
    radii, cdf = disk_radii(pop)
    draws = qmc.Sobol(d=2 * orders - 1, scramble=True, seed=61893).random_base2(power).T
    a = radii[np.searchsorted(cdf, draws[1::2])]
    variances = (draws[2::2] * wavelength / (np.pi * a)) ** 2
    return np.sqrt(-np.log1p(-draws[0]) * np.cumsum(variances, axis=0))


def acceptance(r, fov, length, shift):
    """Probability that disk of radius fov accepts an offset random ring."""
    delta = fov - r
    out = (delta >= 0).astype(float)
    boundary = np.flatnonzero(abs(delta) < length * shift.max())
    for start in range(0, len(boundary), 128):
        i = boundary[start : start + 128]
        x = r[i, None]
        y = length[i, None] * shift
        limit = fov[i, None]
        # |r + delta| <= fov. Avoid division at r=0 or zero displacement.
        den = 2 * x * y
        cos = np.where(x + y <= limit, 1.0, -1.0)
        np.divide(limit**2 - x**2 - y**2, den, out=cos, where=den > 0)
        out[i] = (1 - np.arccos(cos.clip(-1, 1)) / np.pi).mean(axis=1)
    return out


def weights(tau, length, radial, fov, shifts):
    """Column j includes one reversal and j additional forward collisions."""
    base = np.exp(-2 * tau)
    columns = [base * (radial <= fov)]
    for j, kernel in enumerate(shifts, 1):
        base = base * tau / j
        columns.append(base * acceptance(radial, fov, length, kernel))
    # No aperture loss can increase a term beyond its infinite-field value.
    tail_bound = np.exp(-tau) * gammainc(len(columns), tau)
    return np.column_stack(columns), tail_bound


def calculate(shot, beam, rows, path, free_channels, edges, *, power=10):
    """Use only the statistically representative beam, never an isolated crystal."""
    from .lidar import cloud_box

    kernels = deflections(cloud_box(shot).pop, beam["wavelength_m"], ORDERS, power)
    fov = beam["fov_radius_m"] * (1 + rows["s_m"] / beam["range_m"])
    tau = path * beam["spectrum"]["ext_m_1"]
    w, tail = weights(tau, path, rows["radial_m"], fov, kernels)
    channels = w.T @ free_channels
    direct = channels[0].sum()
    energy = shot.laser["energy_mJ_range"]

    def photons(x):
        if energy is None:
            return None
        return [
            float(e * 1e-3 * beam["wavelength_m"] / (6.62607015e-34 * 299792458) * x)
            for e in energy
        ]

    total = channels.sum()
    extra = channels[1:].sum()
    by_order = [
        {
            "order": j + 1,
            "co_fraction": float(co),
            "cross_fraction": float(cross),
            "received_fraction": float(co + cross),
            "photons_range": photons(co + cross),
            "share": float((co + cross) / total) if total else None,
        }
        for j, (co, cross) in enumerate(channels)
    ]
    many = free_channels * w[:, 1:].sum(axis=1)[:, None]
    profile = np.array(
        [np.histogram(rows["s_m"], edges, weights=channel)[0] for channel in many.T]
    ).T
    rows.update(co_multiple=many[:, 0], cross_multiple=many[:, 1])
    bound = float(tail @ free_channels.sum(axis=1))
    return {
        "model": "small_angle_gaussian",
        "backscatter": "MBS-fast 180 deg",
        "forward_mueller": "scalar_identity",
        "interparticle_scattering": True,
        "wide_angle": False,
        "max_order": ORDERS,
        "sobol_paths": 2**power,
        "orders": by_order,
        "received_fraction": float(total),
        "photons_range": photons(total),
        "extra_fraction": float(extra),
        "extra_photons_range": photons(extra),
        "multiple_share": float(extra / total) if total else None,
        "gain": float(total / direct) if direct else None,
        "tail_fraction_bound": bound,
        "tail_photons_bound": photons(bound),
        "extra_range_fractions": profile.tolist(),
    }
