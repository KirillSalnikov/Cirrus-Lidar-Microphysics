"""355-nm optics of the same moving particles that exchange water.

Two distinct experiments: a hypothetical narrow-beam scan at cube scale
and the contribution from this cube to one actual ATLID range gate.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from .air import G, RD
from .atlid import C, H, EARTH_M, INST, LASER, WAVE, Receiver, rayleigh_tau, response
from .column_optics import tabulated_sections
from .parcel_flow import wrap
from .spacing import image


def gaussian(delta, w, L):
    """One separable coordinate of the unit-integral periodic Gaussian.

    w is the 1/e² radius, 0 < w ≤ L/2. For each nearest image include two
    more on either side. The first excluded exponential is below exp(-50).
    """
    dx = image(delta, L)
    density = np.exp(-2 * (dx / w) ** 2)
    for k in (1, 2):
        density += np.exp(-2 * ((dx + k * L) / w) ** 2) + np.exp(-2 * ((dx - k * L) / w) ** 2)
    return np.sqrt(2 / np.pi) * density / w


def scan(x, beta, w, L, pixels=48):
    """Pixel averages of the unattenuated return over beam axes, indexed [y,x].

    Integrate each Gaussian analytically, including beams narrower than a pixel.
    Averaging all pixels recovers the actual volume mean for any radius.
    """
    edges = np.linspace(-L / 2, L / 2, pixels + 1)

    def density(position):
        delta = edges - position[:, None]
        # At |delta|=L the third additional image can still contribute.
        cdf = np.zeros_like(delta)
        for k in range(-3, 4):
            cdf += ndtr(2 * (delta + k * L) / w)
        return np.diff(cdf, axis=1) * (pixels / L)

    gx = density(x[:, 0])
    gy = density(x[:, 1])
    return gy.T @ ((beta / L)[:, None] * gx)


def attenuation(heights, depth):
    """Two-way transmission averaged over the optical depth of each sheet.

    Particles at identical heights are one homogeneous infinitesimal sheet.
    The self term gives the exact slab limit for uniform lidar ratio.
    """
    if not len(depth):
        return np.empty(0)
    _, idx = np.unique(-heights, return_inverse=True)
    thickness = np.bincount(idx, weights=depth)
    start = np.cumsum(thickness) - thickness
    factor = np.divide(
        -np.expm1(-2 * thickness), 2 * thickness, out=np.ones_like(thickness), where=thickness > 0
    )
    return (np.exp(-2 * start) * factor)[idx]


def local_beam(x, L, w, center, ext, co, cross):
    """Length-averaged return for a vertical periodic beam and an ideal receiver."""
    weight = gaussian(x[:, 0] - center[0], w, L) * gaussian(x[:, 1] - center[1], w, L)
    depth = weight * ext
    back = weight / L
    trans = attenuation(x[:, 2], depth)
    return weight, depth, back * co * trans, back * cross * trans


def atlid_cube(frame, x, ext, co, cross, receiver=None):
    """Accepted photons per shot *from ice in this cube only*, at the aperture.

    Center an ATLID gate on the initial cube. The cube follows the mean wind,
    while the instrument and laser axis stay fixed for these diagnostics.
    Use the measured overburden and a plane-parallel average for attenuation
    within the small cube. There is no extension of the ice return laterally.
    """
    r = Receiver() if receiver is None else receiver
    air = frame.air
    tilt = np.deg2rad(INST["tilt_deg"])
    rs = EARTH_M + INST["orbit_km"] * 1e3
    rc = EARTH_M + air.z
    sin = rs / rc * np.sin(tilt)
    cos = np.sqrt(1 - sin**2)
    center = rs * np.cos(tilt) - rc * cos
    dz = air.w * frame.time
    z = x[:, 2] + dz
    along = x[:, 0] * sin - z * cos
    radius2 = (x[:, 0] * cos + z * sin) ** 2 + x[:, 1] ** 2
    ranges = center + along
    fov = ranges * np.tan(r.fov_urad * 0.5e-6)
    spread = np.tan(r.divergence_urad * 0.5e-6) * np.sqrt(-2 / np.log1p(-LASER["ee"]))
    w = ranges * spread
    weight = 2 / (np.pi * w * w) * np.exp(-2 * radius2 / (w * w)) * (radius2 <= fov * fov)
    gate = response(np.array([center]), r.gate_m / cos, ranges, r.pulse_ns)[0]

    obs = frame.profile.obs
    top = frame.cfg.offset_m + dz + frame.L / 2

    def at(k):
        return np.interp(top, obs["level_m"], obs[k])

    p = at("pressure" if frame.cfg.source == "xmet" else "faam_pressure")
    above = at("tau_particles_above") if r.above_tau is None else r.above_tau
    alpha = at("other_m_inv")
    if r.molecular:
        above += rayleigh_tau(p)
        alpha += rayleigh_tau(1) * G * air.p / (RD * air.t)
    inside = attenuation(x[:, 2], ext / (frame.L**2 * cos))
    trans = inside * np.exp(-2 * (above + r.extra_tau + alpha * (frame.L / 2 - x[:, 2])) / cos)
    telescope = np.pi * (INST["aperture_m"] / 2) ** 2
    photons = r.energy_mj * 1e-3 * WAVE / (H * C)
    exposure = photons * telescope / ranges**2 * weight * trans * gate
    return (
        exposure * co,
        exposure * cross,
        dict(
            atlid_radius_m=float(center * spread),
            atlid_range_m=float(center),
            atlid_tau_above=float((above + r.extra_tau) / cos),
            atlid_gate_m=r.gate_m,
            atlid_energy_mj=r.energy_mj,
        ),
    )


@dataclass
class LocalOptics:
    ext: np.ndarray
    co: np.ndarray
    cross: np.ndarray
    weight: np.ndarray
    probe_co: np.ndarray
    probe_cross: np.ndarray
    atlid_co: np.ndarray
    atlid_cross: np.ndarray
    clipped: np.ndarray
    raster: np.ndarray
    summary: dict


def probe_values(cfg, x, ext, co, cross, pixels):
    """Beam-specific quantities. Can be evaluated from an exported trajectory."""
    L = cfg.width_m
    w = cfg.probe_mm * 0.001
    axis = [cfg.probe_x_mm * 0.001, cfg.probe_y_mm * 0.001]
    weight, depth, a, b = local_beam(x, L, w, axis, ext, co, cross)
    raster = scan(x, co + cross, w, L, pixels)
    strength = a + b
    total = strength.sum()
    effective = 0.0
    if total > 0:
        effective = 1 / np.sum((strength / total) ** 2)
    summary = dict(
        probe_tau=float(depth.sum()),
        probe_thin_m_inv_sr_inv=float(weight @ (co + cross) / L),
        probe_return_m_inv_sr_inv=float(total),
        probe_co_m_inv_sr_inv=float(a.sum()),
        probe_cross_m_inv_sr_inv=float(b.sum()),
        probe_effective_count=float(effective),
        scan_cv=float(raster.std() / raster.mean()) if raster.mean() > 0 else None,
        probe_peak_tau=float(depth.max(initial=0)),
    )
    return weight, a, b, raster, summary


def diagnose(frame, pixels=48):
    cfg = frame.cfg
    p = frame.p
    L = frame.L
    x = wrap(p.x, L) - L / 2
    ext = 2 * p.area
    co, cross, clipped = tabulated_sections(p.s, p.area)
    weight, a, b, raster, probe = probe_values(cfg, x, ext, co, cross, pixels)
    u, v, detector = atlid_cube(frame, x, ext, co, cross)
    flat = attenuation(x[:, 2], ext / L**2)
    summary = dict(
        alpha_m_inv=float(ext.sum() / frame.volume),
        beta_m_inv_sr_inv=float((co + cross).sum() / frame.volume),
        flat_return_m_inv_sr_inv=float((flat @ (co + cross)) / frame.volume),
        **probe,
        atlid_cube_photons=float((u + v).sum()),
        atlid_co_photons=float(u.sum()),
        atlid_cross_photons=float(v.sum()),
        outside_table=int(clipped.sum()),
        **detector,
    )
    return LocalOptics(ext, co, cross, weight, a, b, u, v, clipped, raster, summary)
