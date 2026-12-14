"""From a column of ice to three ATLID channels, at 355 nm.

The single-scattering solution integrates the whole Gaussian beam analytically.
For multiple scattering we propagate Stokes vectors in a small-angle model
with one reversal and a Poisson series of forward diffraction events. The
additional displacement uses path moments or a mixture over scatterer heights. This is
not a wide-angle radiative transfer solver. All internal distances are in m.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import chndtr, gammainc, ndtr

from .air import G, RD
from .column_air import columns
from .lidar import DEVICES, EARTH_M
from .paths import Screens, path_quadrature

C = 299792458.0
H = 6.62607015e-34
INST = DEVICES["atlid"]
LASER = INST["channels"][0]
WAVE = LASER["nm"] * 1e-9
# ECSIM, Donovan et al. (2023), doi:10.5194/amt-16-5327-2023, Table 3.
THROUGHPUT = np.array([0.45, 0.43, 0.43]) * np.array([0.79, 0.75, 0.79])
CHANNELS = ("mie_co", "rayleigh_co", "cross")


@dataclass(frozen=True)
class Receiver:
    pulse_ns: float = float(LASER["pulse_ns"])
    gate_m: float = float(INST["gate_m"])
    fov_urad: float = float(INST["fov_urad"])
    divergence_urad: float = float(LASER["urad"])
    energy_mj: float = 35.0
    shots: int = 2
    orders: int = 16
    path_samples: int = 1024
    cone_mode: str = "auto"
    above_tau: float | None = None
    extra_tau: float = 0.0
    halo_um: float | None = None
    # Extra symmetric co/cross exchange per forward collision, for sensitivity tests.
    forward_flip: float = 0.0
    molecular: bool = True
    cabannes: bool = True
    ray_delta: float = 0.003945
    mie_to_ray: float = 0.16
    ray_to_mie: float = 0.25
    # Photoelectrons per channel per 100 m and per shot, then rms per two-shot read.
    background: float = 0.0
    dark: float = 0.0
    read_rms: float = 0.0
    noise_seed: int = 7001

    def __post_init__(self):
        if self.cone_mode not in ("auto", "flat", "coarse", "half_phi"):
            raise ValueError("Неизвестный режим угловой сетки")
        if not (
            0 <= self.pulse_ns <= 200
            and 5 <= self.gate_m <= 500
            and 1 <= self.fov_urad <= 500
            and 5 <= self.divergence_urad <= 200
            and 0 < self.energy_mj <= 250
            and type(self.shots) is int
            and 1 <= self.shots <= 100000
        ):
            raise ValueError("Проверьте импульс, поле зрения, интервал и число импульсов")
        if not (
            type(self.orders) is int
            and 1 <= self.orders <= 64
            and type(self.path_samples) is int
            and self.path_samples in (0, 256, 1024, 4096)
            and 0 <= self.extra_tau <= 30
            and (self.halo_um is None or 1 <= self.halo_um <= 2000)
            and (self.above_tau is None or 0 <= self.above_tau <= 30)
            and 0 <= self.forward_flip <= 0.5
            and type(self.cabannes) is bool
            and 0 <= self.ray_delta <= 1
        ):
            raise ValueError("Параметры переноса вне диапазона")
        if not (
            0 <= self.mie_to_ray <= 1
            and 0 <= self.ray_to_mie <= 1
            and self.mie_to_ray + self.ray_to_mie < 1
            and type(self.noise_seed) is int
            and 0 <= self.noise_seed < 2**31
            and all(0 <= v <= 1e6 for v in (self.background, self.dark, self.read_rms))
        ):
            raise ValueError("Проверьте шумы и спектральное разделение каналов")


def rayleigh_tau(p):
    """Hansen–Travis optical depth above pressure p, hydrostatic dry atmosphere."""
    x = (WAVE * 1e6) ** -2
    return 0.008569 * x * x * (1 + 0.0113 * x + 0.00013 * x * x) * p / 101325


def molecular_lidar_ratio(cabannes=True):
    """Total Rayleigh extinction divided by the accepted backscatter at 355 nm.

    Rolf (2013), Appendix A, Eqs. A.8–A.10. The central line excludes
    rotational Raman returns while the full extinction still attenuates
    both legs. The ideal dipole option is a separate sensitivity control.
    """
    epsilon = 0.238 if cabannes else 0.0
    return (8 * np.pi / 3) * (1 + 2 * epsilon / 9) / (1 + 7 * epsilon / 180)


def overlap(radius, w, spread2=0.0):
    """Accepted energy of the Gaussian pulse, with optional mean radial square spread."""
    return -np.expm1(-(radius**2) / (0.5 * w**2 + spread2))


def response(centers, gate, ranges, pulse_ns, *, slice_m=0.0):
    """Fractions of a Gaussian pulse falling in each slant gate.

    A point reflector is the limit slice_m=0. For a finite integration
    slice assume constant backscatter over its width and integrate the
    response over the entire slice, including partial overlaps at edges.
    """
    delta = centers[:, None] - ranges[None, :]
    sigma = C * pulse_ns * 1e-9 / (4 * np.sqrt(2 * np.log(2)))
    if slice_m == 0:
        if sigma == 0:
            return ((delta > -gate / 2) & (delta <= gate / 2)).astype(float)
        return ndtr((delta + gate / 2) / sigma) - ndtr((delta - gate / 2) / sigma)

    def cdf(x):
        if sigma <= np.finfo(float).eps * slice_m:
            return np.clip(0.5 + x / slice_m, 0, 1)

        # Primitive of Phi(t/sigma). Reflect the positive tail before
        # differencing, so two almost equal large distances never subtract.
        def primitive(t):
            u = t / sigma
            return t * ndtr(u) + sigma * np.exp(-0.5 * u**2) / np.sqrt(2 * np.pi)

        left = -np.abs(x)
        y = (primitive(left + slice_m / 2) - primitive(left - slice_m / 2)) / slice_m
        return np.where(x < 0, y, 1 - y)

    return np.clip(cdf(gate / 2 - abs(delta)) - cdf(-gate / 2 - abs(delta)), 0, 1)


def _mirror(co, cross):
    diag = np.stack((co + cross, co - cross, cross - co, -co + 3 * cross), axis=1)
    return diag[:, :, None] * np.eye(4)


def cone_weights(angles, angular2, covariance, displacement2, w, fov):
    """Conditional angular quadrature given acceptance by a circular receiver.

    X is the transverse offset on the return path, Y the deflection at
    reversal. For a joint circular Gaussian, X|Y has mean Cov(X,Y) Y / E|Y|²
    and the square of its radius has a scaled noncentral chi² distribution.
    The angle bins use exact Gaussian annular masses. Normalize because the
    total accepted energy is already integrated analytically by overlap().
    The last MBS value is held constant outside the tabulated cone.
    """
    a = np.asarray(angles)
    vy = np.asarray(angular2)
    vx = w**2 / 2 + displacement2
    slope = np.divide(covariance, vy, out=np.zeros_like(vy, dtype=float), where=vy > 0)
    residual = np.maximum(w**2 / 2, vx - slope * covariance)
    edges = np.r_[0.0, (a[1:] + a[:-1]) / 2, np.inf]
    survival = np.exp(-(edges[None, :] ** 2) / np.maximum(vy[:, None], 1e-250))
    mass = -np.diff(survival, axis=1)
    visibility = chndtr(
        (2 * fov**2 / residual)[:, None],
        2,
        (2 * slope**2 / residual)[:, None] * a[None, :] ** 2,
    )
    mass *= np.clip(visibility, 0, 1)
    total = mass.sum(axis=1, keepdims=True)
    if not (np.isfinite(total).all() and (total > 0).all()):
        raise ArithmeticError("Не удалось нормировать распределение углов в поле зрения")
    return mass / total


def _angular_table(optics, r):
    if r.cone_mode == "flat" or optics.cone_iq is None:
        return None, {"cone_mode": "flat"}
    step = 2 if r.cone_mode == "coarse" else 1
    angles = optics.cone_rad[::step]
    curves = optics.cone_iq[:, ::step]
    iq = curves[:, :, 0] if r.cone_mode == "half_phi" else curves.mean(axis=2)
    if not (np.isfinite(iq).all() and angles[0] == 0 and np.all(np.diff(angles) > 0)):
        raise ValueError("Проверьте таблицу сечений для углового расчёта")
    return (angles, iq), {
        "cone_mode": r.cone_mode,
        "cone_intervals": len(angles) - 1,
        "cone_span_deg": float(np.rad2deg(angles[-1])),
    }


def _angular_kernel(table, r, idx, ti, angular2, covariance, spread, w, fov):
    angles, iq = table

    def kernel(j):
        prob = cone_weights(angles, j * angular2, j * covariance, j * spread, w, fov)
        return np.einsum("ij,ijk->ik", prob, iq[idx])

    # Probability in the retained orders before FOV filtering. This measures
    # use of extrapolated angles, not the fraction of detected photons.
    poisson = np.exp(-ti)
    tail = np.zeros_like(ti)
    for j in range(1, r.orders):
        poisson = poisson * ti / j
        tail += poisson * np.exp(-(angles[-1] ** 2) / np.maximum(j * angular2, 1e-250))
    return kernel, float(tail.max())


def orders(
    back,
    forward,
    tau_ice,
    tau_total,
    w,
    fov,
    displacement2,
    count,
    *,
    angular=None,
    acceptance=None,
):
    """Return contributions [order, range, source, analyser] in m⁻¹ sr⁻¹.

    Half the geometric extinction feeds the forward lobe on each leg. For j
    extra encounters the number on either leg is binomial with p=1/2. The
    left/right matrix recursion exactly averages this partition for the
    path-averaged forward matrix. The reverse leg obeys reciprocity.
    """
    reflection = np.array([1.0, 1.0, -1.0, 1.0])
    rev = forward.transpose(0, 2, 1) * reflection[None, None, :] * reflection[None, :, None]
    transfer = back
    scale = np.exp(-2 * tau_total)
    result = []
    for j in range(count):
        accepted = (
            acceptance[j] if j and acceptance is not None else overlap(fov, w, j * displacement2)
        )
        stokes = transfer[..., 0] + transfer[..., 1]  # incident (1,1,0,0)
        i, q = stokes[..., 0], stokes[..., 1]
        if angular is not None and j:
            # Only for a roll-averaged isotropic ensemble. Both forward
            # matrices are diagonal, so the two legs contribute L^j to Q.
            value = angular(j)
            i[:, 0] = value[:, 0]
            q[:, 0] = value[:, 1] * forward[:, 1, 1] ** j
        pair = 0.5 * np.stack((i + q, i - q), axis=-1)
        if np.any(pair < -3e-5 * np.maximum(abs(i), 1e-30)[..., None]):
            raise ValueError("Нефизическая матрица поляризационного переноса")
        result.append((scale * accepted)[:, None, None] * np.maximum(0, pair))
        if j + 1 < count:
            transfer = 0.5 * (rev[:, None] @ transfer + transfer @ forward[:, None])
            scale = scale * tau_ice / (j + 1)
    return np.stack(result)


def upper_radii(column, levels, radius_um):
    """Equivalent-area radii above the column on the optical-depth intervals.

    Under a fixed shape and a self-similar size distribution, mean mass
    divided by mean area scales linearly with size. Anchor that scaling at
    the flight-level area inferred from bulk extinction and OAP counts.
    No lidar ratio or attenuated signal enters the calculation.
    """
    if radius_um is not None:
        return np.full_like(levels, radius_um * 1e-6, dtype=float)
    ref = columns()[column.config.case][column.config.selection]
    center = ref["level_m"].index(0)
    alpha0 = ref["alpha_m_inv"][center]
    mass0 = ref["ice_kg_m3"][center]
    radius0 = np.sqrt(alpha0 / (2 * np.pi * ref["n_m3"]))
    obs = column.air.obs
    m = np.asarray(obs["ice_kg_m3"])
    a = np.asarray(obs["alpha_m_inv"])
    ok = (m > 0) & (a > 0)
    if not ok.any():
        return np.full_like(levels, radius0, dtype=float)
    mid = 0.5 * (levels + np.r_[levels[1:], levels[-1]])
    scale = (m[ok] / a[ok]) / (mass0 / alpha0)
    return radius0 * np.interp(mid, np.asarray(obs["level_m"])[ok], scale)


def upper_intervals(obs, ztop):
    """Upper ice profile shared by the solver and the interactive settings."""
    # A monotone partition of the optical depth above the simulated layers.
    # The last remaining overburden is assigned to the highest available level.
    levels = np.array(obs["level_m"])
    levels = np.r_[ztop, levels[levels > ztop]]
    tau = np.interp(levels, obs["level_m"], obs["tau_ice_above"])
    halo = np.maximum(0, -np.diff(tau, append=0))
    if halo.sum() == 0:
        halo[0] = 1
    return levels, halo


def equivalent_radius(radii, weights):
    """Single radius giving the same mean squared diffraction angle, in µm."""
    return float(1e6 * np.sqrt(weights.sum() / np.sum(weights / radii**2)))


def _atmosphere(column, snapshot, optics, receiver, idx, distance, ds, cosine):
    """One-way optical depths and the radial spread per forward event."""
    a = column.air
    ztop = len(a.z) * a.dz / 2
    obs = a.obs

    def top(name):
        return np.interp(ztop, obs["level_m"], obs[name])

    ice_top = top("tau_ice_above")
    other_top = max(0.0, top("tau_particles_above") - ice_top)
    if receiver.above_tau is not None:
        ice_top, other_top = receiver.above_tau, 0.0
    levels, halo = upper_intervals(obs, ztop)
    halo *= ice_top / halo.sum() / cosine
    locations = (ztop - 0.5 * (levels + np.r_[levels[1:], levels[-1]])) / cosine
    ice_top /= cosine
    other_top /= cosine
    pkey = "pressure" if column.config.source == "xmet" else "faam_pressure"
    mol_top = rayleigh_tau(top(pkey)) / cosine if receiver.molecular else 0.0
    alpha_r = (
        rayleigh_tau(1) * G * snapshot.p / (RD * snapshot.t)
        if receiver.molecular
        else np.zeros(len(a.z))
    )
    extra = a.reference["other_m_inv"]

    def integral(values):
        x = values[idx] * ds
        return np.cumsum(x, axis=0) - x / 2

    ti = ice_top + integral(optics.alpha)
    tr = mol_top + integral(alpha_r)
    total = ti + tr + other_top + integral(extra) + receiver.extra_tau / cosine
    # For Gaussian diffraction theta² = lambda²/(pi*A). A is averaged
    # by number because collision probabilities are proportional to area.
    width2 = np.divide(
        WAVE**2,
        np.pi * optics.mean_area,
        out=np.zeros_like(optics.mean_area),
        where=optics.mean_area > 0,
    )
    radii = upper_radii(column, levels, receiver.halo_um)
    # Each interval has its own forward width. Keep its correlation with
    # the distance from the point of reversal in all three moments.
    angular_depth = halo * (WAVE / (np.pi * radii)) ** 2
    upper = (
        angular_depth.sum() * distance**2
        - 2 * distance * (angular_depth @ locations)
        + angular_depth @ (locations**2)
    )
    radius_eq = equivalent_radius(radii, halo) if ice_top else None
    inc = (optics.alpha * width2)[idx] * ds
    lower = sum(
        coef * distance ** (2 - k) * np.cumsum(inc * distance**k)
        for k, coef in enumerate((1, -2, 1))
    )
    spread = np.divide(np.maximum(0, upper + lower), ti, out=np.zeros_like(ti), where=ti > 0)

    def moment(v):
        return np.divide(v, ti, out=np.zeros_like(ti), where=ti > 0)

    # Moments of a single forward collision. The midpoint slice contributes
    # half its optical depth and zero displacement about the reversal.
    angular2 = moment(angular_depth.sum() + np.cumsum(inc) - inc / 2)
    covariance = moment(
        distance * angular_depth.sum()
        - angular_depth @ locations
        + distance * np.cumsum(inc)
        - np.cumsum(inc * distance)
    )
    # Integral of the actual forward Mueller matrix over the encountered ice.
    f = np.tile(np.eye(4), (len(a.z), 1, 1)) if optics.forward is None else optics.forward
    xf = f[idx] * (ds * optics.alpha[idx])[:, None, None]
    numerator = ice_top * np.eye(4) + xf.cumsum(axis=0) - xf / 2
    fm = np.divide(
        numerator,
        ti[:, None, None],
        out=np.tile(np.eye(4), (len(idx), 1, 1)),
        where=ti[:, None, None] > 0,
    )
    flip = 1 - 2 * receiver.forward_flip
    fm[:, 1:] *= flip
    screens = Screens(
        np.r_[halo, ds * optics.alpha[idx]],
        np.r_[locations, distance],
        np.r_[(WAVE / (np.pi * radii)) ** 2, width2[idx]],
    )
    top = ice_top, other_top, mol_top, radius_eq
    return ti, total, spread, fm, alpha_r, top, angular2, covariance, screens


def detect(photons, receiver, frame_id):
    """Convert accepted [Mie co, Rayleigh co, total cross] photons to electrons."""
    r = receiver
    matrix = np.array(
        [[1 - r.mie_to_ray, r.ray_to_mie, 0], [r.mie_to_ray, 1 - r.ray_to_mie, 0], [0, 0, 1.0]]
    )
    signal = r.shots * (photons @ matrix.T) * THROUGHPUT
    background = r.shots * (r.background + r.dark) * r.gate_m / 100
    mean = signal + background
    read_variance = ((r.shots + 1) // 2) * r.read_rms**2
    variance = mean + read_variance
    sd = np.sqrt(variance)
    rng = np.random.default_rng([r.noise_seed, frame_id])
    draw = rng.poisson(mean).astype(float)
    if read_variance:
        draw += np.sqrt(read_variance) * rng.normal(size=mean.shape)
    # Counts in the three detectors have independent shot and read noise.
    # Undoing spectral leakage couples the two parallel channels. Propagate
    # the complete covariance, in photons per shot on the entrance aperture.
    inverse = np.linalg.inv(matrix.T) / (r.shots * THROUGHPUT[:, None])
    corrected = (draw - background) @ inverse
    covariance = np.einsum("...k,ki,kj->...ij", variance, inverse, inverse)
    return {
        "signal_e": signal,
        "mean_e": mean,
        "sd_e": sd,
        "draw_e": draw,
        "snr": np.divide(signal, sd, out=np.zeros_like(signal), where=sd > 0),
        "corrected_photons": corrected,
        "corrected_sd_photons": np.sqrt(np.diagonal(covariance, axis1=-2, axis2=-1)),
        "corrected_covariance": covariance,
        "background_e": background,
        "cross_talk": matrix,
        "efficiency": THROUGHPUT,
    }


def simulate(column, snapshot, optics, settings, receiver, *, spacing_m=1.0, cancel=None):
    """Predict an ATLID range profile, for one instantaneous cloud state."""
    r = receiver
    a = column.air
    angle = np.deg2rad(settings.tilt_deg)
    rs = EARTH_M + INST["orbit_km"] * 1e3
    rc = EARTH_M + a.obs["altitude_m"]
    beta = np.arcsin(rs / rc * np.sin(angle))
    cosine = np.cos(beta)
    center = rs * np.cos(angle) - rc * cosine
    # Use midpoint quadrature vertically and the slant path along the line of sight.
    height = len(a.z) * a.dz
    sub = max(4, int(np.ceil(a.dz / spacing_m)))
    idx = np.repeat(np.arange(len(a.z))[::-1], sub)
    ds = a.dz / (cosine * sub)
    distance = (np.arange(len(idx)) + 0.5) * ds
    ranges = center - height / (2 * cosine) + distance
    fov = ranges * np.tan(r.fov_urad * 0.5e-6)
    w = ranges * np.tan(r.divergence_urad * 0.5e-6) * np.sqrt(-2 / np.log1p(-LASER["ee"]))
    ti, total, spread, fm, alpha_r, top, angular2, covariance, screens = _atmosphere(
        column, snapshot, optics, r, idx, distance, ds, cosine
    )
    ice = optics.reversal
    if ice is None:
        ice = _mirror(optics.beta_co, optics.beta_cross)
    b = alpha_r / molecular_lidar_ratio(r.cabannes) / (1 + r.ray_delta)
    ray = _mirror(b, b * r.ray_delta)
    back = np.stack([ice[idx], ray[idx]], axis=1)
    table, diagnostics = _angular_table(optics, r)
    kernel = acceptance = tail = None
    if r.path_samples and r.orders > 1:
        acceptance, curves, tail = path_quadrature(
            screens,
            distance,
            ti,
            w,
            fov,
            r.orders,
            r.path_samples,
            angular=(*table, idx) if table is not None else None,
            cancel=cancel,
        )
        if curves is not None:
            kernel = curves.__getitem__
    elif table is not None:
        kernel, tail = _angular_kernel(table, r, idx, ti, angular2, covariance, spread, w, fov)
    if tail is not None:
        diagnostics["max_cone_tail_probability"] = tail
    paths = orders(
        back, fm, ti, total, w, fov, spread, r.orders, angular=kernel, acceptance=acceptance
    )
    # The detector has two co-polar spectral channels and one broadband cross.
    channels = np.stack(
        (paths[:, :, 0, 0], paths[:, :, 1, 0], paths[:, :, :, 1].sum(axis=2)), axis=-1
    )
    gate_count = max(1, int(np.floor(height / r.gate_m + 1e-10)))
    offsets = (np.arange(gate_count) - (gate_count - 1) / 2) * r.gate_m
    centers = center - offsets / cosine
    g = response(
        -offsets / cosine,
        r.gate_m / cosine,
        distance - height / (2 * cosine),
        r.pulse_ns,
        slice_m=ds,
    )
    emitted = r.energy_mj * 1e-3 * WAVE / (H * C)
    telescope = np.pi * (INST["aperture_m"] / 2) ** 2
    factor = ds * emitted * telescope / ranges**2
    by_order = np.einsum("gr,orc,r->ogc", g, channels, factor, optimize=True)
    photons = by_order.sum(axis=0)
    profile = (g @ channels.sum(axis=0)) * ds / (r.gate_m / cosine)
    apparent = (g @ paths.sum(axis=0).sum(axis=-1)) * ds / (r.gate_m / cosine)
    outside = np.maximum(0, 1 - g.sum(axis=0))
    lost = (channels.sum(axis=0) * (factor * outside)[:, None]).sum(axis=0)
    total_photons = photons.sum()
    return {
        "channels": CHANNELS,
        "path_samples": r.path_samples if r.orders > 1 else 0,
        **diagnostics,
        "levels_m": a.obs["altitude_m"] + offsets,
        "range_m": centers,
        "fraction_in_fov": float(overlap(fov[0], w[0])),
        "illumination_core": LASER["ee"],
        "gate_coverage": g.sum(axis=1) * cosine * ds / r.gate_m,
        "photons": photons,
        "single_photons": by_order[0],
        "outside_gates_photons": lost,
        "by_order_photons": by_order.sum(axis=1),
        "multiple_share": (float(by_order[1:].sum() / total_photons) if total_photons else 0.0),
        "apparent_channels_m_inv_sr_inv": profile,
        "apparent_total_m_inv_sr_inv": apparent,
        "max_order_tail_probability": float(gammainc(r.orders, ti.max())),
        "tau_top_ice": float(top[0]),
        "tau_top_other": float(top[1]),
        "tau_top_air": float(top[2]),
        "molecular_lidar_ratio_sr": float(molecular_lidar_ratio(r.cabannes))
        if r.molecular
        else None,
        "upper_equivalent_radius_um": top[3],
        "tau_bottom": float(total[-1]),
        "transmission": np.mean(np.exp(-2 * total).reshape(len(a.z), sub), axis=1)[::-1],
        "observed_mie_ray_m_inv_sr_inv": np.column_stack(
            [
                np.interp(offsets, a.obs["level_m"], a.obs[k])
                for k in ("mie_m_inv_sr_inv", "ray_m_inv_sr_inv")
            ]
        ),
        **detect(photons, r, int(round(snapshot.time_s * 1e6))),
    }


def uniform_receiver(shot, b, row, back):
    """Analytic transverse integral for homogeneous ice and isotropic poses.

    The legacy estimators of the specified core are left intact. Marginalize
    over radius, including the Gaussian outside the laser's quoted contour.
    This estimate is not applicable to a clipped patch or an individual glint.
    """
    from .transport import polar

    volume = b["volume_m3"]
    weight = row["weight"] / row.get("radial_weight", 1.0)
    beta_channels = 1e-12 * (weight @ polar(back)) / volume
    distance, length = b["range_m"], b["length_m"]
    aperture = np.pi * (shot.instrument["aperture_m"] / 2) ** 2
    geometric = aperture * length / (distance**2 - (length / 2) ** 2)
    full = b["detector_fraction"]
    core = min(b["energy_fraction"], full)
    channels = beta_channels * full * geometric
    energies = shot.laser["energy_mJ_range"]

    def photons(fraction):
        if energies is None:
            return None
        return [
            float(e * 1.0e-3 * fraction * b["wavelength_m"] / (6.62607015e-34 * 299792458))
            for e in energies
        ]

    nodes, weights = np.polynomial.legendre.leggauss(8)
    d = (nodes + 1) * length / 2
    attenuated = (
        aperture
        * length
        / 2
        * np.dot(
            weights, np.exp(-2 * b["spectrum"]["ext_m_1"] * d) / (distance - length / 2 + d) ** 2
        )
    )
    return {
        "energy_in_fov": full,
        "energy_in_core_and_fov": core,
        "ratio_to_core": full / core,
        "received_fraction": float(channels.sum()),
        "co_fraction": float(channels[0]),
        "cross_fraction": float(channels[1]),
        "photons_range": photons(channels.sum()),
        "core_photons_range": photons(beta_channels.sum() * core * geometric),
        "segment_photons_range": photons(beta_channels.sum() * full * attenuated),
    }
