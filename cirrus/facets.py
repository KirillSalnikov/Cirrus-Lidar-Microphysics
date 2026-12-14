"""Facet kinetics on an ice Ih prism coupled to 3-D gas diffusion and heat loss."""

from dataclasses import dataclass

import numpy as np

from .air import LS, RHO_ICE, RV, saturation_ice
from .bem import FOUR_PI, operator


def default_critical(temperature):
    # Approximate reading of the overlapping Harrington curves, Lamb et al.
    # (2023), Fig. 3. This is an extrapolation, not a local measurement.
    return np.interp(temperature, [220, 230, 235.15], [0.20, 0.14, 0.11])


@dataclass(frozen=True)
class Kinetics:
    """Nelson–Baker exponents and optional critical supersaturations as fractions."""

    basal: int = 1
    prism: int = 1
    critical_basal: float | None = None
    critical_prism: float | None = None

    def critical(self, temperature):
        if self.basal not in (1, 3, 15) or self.prism not in (1, 3, 15):
            raise ValueError("Choose 1, 3 or 15 for each attachment exponent")
        values = (self.critical_basal, self.critical_prism)
        if None in values and not 220 <= temperature <= 235.15:
            raise ValueError("Outside 220–235.15 K, supply both critical supersaturations")
        default = default_critical(temperature)
        result = np.array([default if v is None else v for v in values])
        if not (np.isfinite(result).all() and (result > 0).all()):
            raise ValueError("Critical supersaturations must be positive and finite")
        return result


DEFAULT_KINETICS = Kinetics()


def attachment(s, critical, exponent):
    """Dimensionless flux alpha*s and derivative vs local supersaturation (s>=0)."""
    x = (s / critical) ** exponent
    # For 1/x >= 20 the difference between tanh(1/x) and one is negligible.
    inv = np.minimum(20.0, 1 / np.maximum(x, 0.05))
    t = np.tanh(inv)
    alpha = x * t
    slope = alpha + exponent * (alpha - (1 - t * t))
    return s * alpha, slope


def _solve(matrix, coupling, sigma, critical, exponent):
    """Solve s + lambda M f(s) = sigma, one row per (radius, ambient sigma)."""
    s = np.broadcast_to(sigma[:, None], (len(sigma), len(matrix))).copy()
    eye = np.eye(len(matrix))
    if (sigma <= 0).all():
        # Perfect accommodation for sublimation, independent of the growth law.
        s = np.linalg.solve(eye + coupling * matrix, s[..., None])[..., 0]
        return s, s
    if (sigma <= 0).any():
        raise ValueError("Solve sublimation and deposition in separate batches")
    for _ in range(60):
        f, df = attachment(s, critical, exponent)
        residual = s + coupling[:, :, 0] * (f @ matrix.T) - sigma[:, None]
        err = np.max(abs(residual), axis=1)
        if np.all(err <= 2e-10 * sigma):
            return s, f
        jac = eye + coupling * matrix * df[:, None, :]
        step = np.linalg.solve(jac, residual[..., None])[..., 0]
        trial = s - step
        # A steep nucleation law can overshoot. Dampen only unconverged rows.
        for _ in range(30):
            f_new, _ = attachment(np.maximum(trial, 0.0), critical, exponent)
            defect = trial + coupling[:, :, 0] * (f_new @ matrix.T) - sigma[:, None]
            bad = (np.min(trial, axis=1) < 0) | (
                np.max(abs(defect), axis=1) > np.maximum(err, 2e-10 * sigma)
            )
            if not bad.any():
                break
            trial[bad] = (s[bad] + trial[bad]) * 0.5
        s = trial
    raise ArithmeticError("Surface supersaturation solve did not converge")


@dataclass(frozen=True)
class Surface:
    """One or more sizes with the same aspect. Velocities are outward normals in m/s."""

    supersaturation: np.ndarray
    velocity: np.ndarray
    heating_K: np.ndarray
    mdot_kg_s: np.ndarray
    mean_basal: np.ndarray
    mean_prism: np.ndarray


def surface(air, a, aspect, sigma=None, kinetics=DEFAULT_KINETICS, panels=4):
    """Solve the exterior problem at a fixed c/a. Scalars or 1-D arrays for a and sigma."""
    if sigma is None:
        sigma = air.rhi - 1
    a, sigma = np.broadcast_arrays(
        np.atleast_1d(a).astype(float), np.atleast_1d(sigma).astype(float)
    )
    if a.ndim != 1 or not np.isfinite([a, sigma]).all() or (a <= 0).any() or (abs(sigma) > 1).any():
        raise ValueError("Invalid semiaxis or supersaturation")
    t = air.t
    sat = saturation_ice(t) / (RV * t)
    molecular = np.sqrt(RV * t / (2 * np.pi))
    # Derivative d ln(rho_sat)/dT, from the same Murphy–Koop law as saturation_ice.
    gamma = 5723.265 / t**2 + 2.53068 / t - 0.00728332
    thermal = gamma * LS * sat * air.diffusivity / air.conductivity
    op = operator(float(aspect), panels)
    matrix = op.resistance + thermal * op.weights[None, :]
    coupling = (a * molecular / air.diffusivity)[:, None, None]
    critical = np.repeat(kinetics.critical(t), panels**2)
    exponent = np.repeat([kinetics.basal, kinetics.prism], panels**2)
    local, f = _solve(matrix, coupling, sigma, critical, exponent)
    velocity = molecular * sat / RHO_ICE * f
    mdot = RHO_ICE * a * a * (velocity @ op.area)
    heating = LS * mdot / (FOUR_PI * air.conductivity * a * op.capacitance)
    means = velocity.reshape(len(a), 2, -1).mean(axis=-1)
    return Surface(local, velocity, heating, mdot, means[:, 0], means[:, 1])


def axes(d, aspect):
    """Circumradius and half-height of a solid hexagonal prism, in metres."""
    a = 0.5 * d / np.hypot(1.0, aspect)
    return a, a * aspect


def axis_rates(solved):
    # The prism face moves along its normal, which changes the apothem.
    return solved.mean_prism / np.sqrt(0.75), solved.mean_basal


class RateTable:
    """Lazy log-interpolation of the two axis rates for a fixed air state and law."""

    def __init__(self, air, kinetics=DEFAULT_KINETICS, panels=4, resolution=8):
        if not isinstance(resolution, int) or resolution < 1:
            raise ValueError("Invalid log-grid resolution")
        self.air = air
        self.kinetics = kinetics
        self.panels = panels
        self.resolution = resolution
        self.cache = {}

    def _row(self, j, k, sign, first, last):
        # Each row has a common aspect, hence one boundary operator for many sizes.
        key = (sign, j, k)
        old = self.cache.get(key)
        if old is None or old[0] > first or old[1] < last:
            lo, hi = first - 1, last + 1
            if old is not None:
                lo, hi = min(lo, old[0]), max(hi, old[1])
            a = 1e-6 * np.exp(np.arange(lo, hi + 1) / self.resolution)
            aspect = np.exp(j / self.resolution)
            sigma = sign * np.exp(k / self.resolution)
            solved = surface(self.air, a, aspect, sigma, self.kinetics, self.panels)
            speed = sign * np.array(axis_rates(solved)).T
            if not np.all(np.isfinite(speed) & (speed > 0)):
                raise ArithmeticError("Unresolved facet velocity. Check aspect and kinetics")
            self.cache[key] = (lo, hi, np.log(speed))
        lo, _, row = self.cache[key]
        return row[first - lo : last - lo + 1]

    def rates(self, a, c, sigma):
        """Return da/dt, dc/dt for positive 1-D arrays, with shared ambient sigma."""
        if abs(sigma) < 1e-13 or len(a) == 0:
            return np.zeros_like(a), np.zeros_like(c)
        if not (np.isfinite(sigma) and abs(sigma) <= 1 and (a > 0).all() and (c > 0).all()):
            raise ValueError("Expected supersaturation in [-1,1] and positive prism axes")
        sign = np.sign(sigma)
        x, y, z = (
            self.resolution * np.log(a * 1e6),
            self.resolution * np.log(c / a),
            self.resolution * np.log(abs(sigma)),
        )
        i, j, k = np.floor(x).astype(int), np.floor(y).astype(int), min(-1, int(np.floor(z)))
        dx, dy, dz = (x - i)[:, None], (y - j)[:, None], z - k
        first, last = i.min(), i.max() + 1
        low, high = j.min(), j.max() + 1

        def slab(plane):
            return np.stack([self._row(b, plane, sign, first, last) for b in range(low, high + 1)])

        grid = (1 - dz) * slab(k) + dz * slab(k + 1)
        ii, jj = i - first, j - low
        log_speed = (1 - dy) * ((1 - dx) * grid[jj, ii] + dx * grid[jj, ii + 1]) + dy * (
            (1 - dx) * grid[jj + 1, ii] + dx * grid[jj + 1, ii + 1]
        )
        return tuple((sign * np.exp(log_speed)).T)


def fields(air, a, aspect, points, kinetics=DEFAULT_KINETICS, panels=4):
    """Return local ice supersaturation and gas temperature excess at exterior points in m."""
    from .bem import exterior

    solved = surface(air, a, aspect, kinetics=kinetics, panels=panels)
    op = operator(aspect, panels)
    sat = saturation_ice(air.t) / (RV * air.t)
    vapor_flux = a * RHO_ICE * solved.velocity[0] / (air.diffusivity * sat)
    heat_flux = np.linalg.solve(op.resistance, np.full(len(op.area), solved.heating_K[0]))
    deficit, heating = exterior(
        np.asarray(points) / a, aspect, panels, np.column_stack([vapor_flux, heat_flux])
    ).T
    gamma = 5723.265 / air.t**2 + 2.53068 / air.t - 0.00728332
    return (air.rhi - 1) - deficit - gamma * heating, heating
