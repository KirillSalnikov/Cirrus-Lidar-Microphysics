"""Particle/grid exchange of water and latent heat in a small periodic cube.

The grid carries the entire water and heat inventory. An optional short-range
correction modifies only the ambient driving supersaturation that is passed
to a crystal. No additional sources are put in the inventory.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import erfc, erfcx

from .air import LS, RV, growth_coefficient, saturation_ice
from .column_air import CP, humidity
from .column_growth import propose
from .geometry import Shapes
from .parcel_flow import gather, scatter, stencil, wrap
from .spacing import image


def plume_fraction(r, projection, speed, diffusivity, age):
    """Integral of a 3-D drifting heat kernel relative to 1/(4π D r).

    projection is (u_air - v_source) dot (x_target - x_source).
    A point source of constant strength, moving with constant relative
    velocity, was switched on 'age' seconds ago. erfcx avoids overflow at
    large Peclet numbers. At rest the result reduces to erfc(r/√(4Dt)).
    """
    if age <= 0:
        return np.zeros_like(r)
    q = np.sqrt(4 * diffusivity * age)
    a = (r - speed * age) / q
    b = (r + speed * age) / q
    f = np.exp(np.minimum(projection - r * speed, 0) / (2 * diffusivity))
    return f * 0.5 * (erfc(a) + np.exp(-a * a) * erfcx(b))


def interactions(x, diameter, relative, L, h, age, air, rho):
    """Directed near-neighbour corrections in supersaturation per kg/s.

    Use the point solution inside one cell and return smoothly to the
    grid at 1.5 cells. The filtered contribution is removed with the same
    weight in Exchange.evaluate. Exclude self and use the minimum image.
    """
    pairs = cKDTree(wrap(x, L), boxsize=L).query_pairs(1.5 * h, output_type="ndarray")
    i, j = pairs.T
    i, j = np.r_[i, j], np.r_[j, i]
    dr = image(x[i] - x[j], L)
    r = np.maximum(np.linalg.norm(dr, axis=1), 0.5 * (diameter[i] + diameter[j]))
    speed = np.linalg.norm(relative[j], axis=1)
    projection = np.sum(relative[j] * dr, axis=1)
    dv = air.diffusivity
    dt = air.conductivity / (rho * CP)
    vapor = RV * air.t / (4 * np.pi * dv * saturation_ice(air.t))
    thermal = 1 / growth_coefficient(air.t, air.p) - vapor
    transition = np.clip(3 - 2 * r / h, 0, 1)
    taper = transition**2 * (3 - 2 * transition)
    weight = (
        taper
        / r
        * (
            vapor * plume_fraction(r, projection, speed, dv, age)
            + thermal * plume_fraction(r, projection, speed, dt, age)
        )
    )
    return i, j, weight, taper


@dataclass
class Fluxes:
    mass: np.ndarray
    aspect: np.ndarray
    ambient: np.ndarray
    effective: np.ndarray
    pairs: int = 0
    iterations: int = 0
    max_limited_area: float = 0.0
    fraction: float = 1.0
    sampled: np.ndarray | None = None


def _proposal(s, m, cap, t, p, sigma, dt, cfg, cancel):
    if not len(m):
        return m.copy(), s.r.copy(), 0.0
    # Treat individual crystals as rows, each with its own T and supersaturation.
    shape = Shapes(*(a[:, None] for a in (s.kind, s.d, s.r, s.q)))
    if cfg.growth == "mesh":
        from .surface_growth import propose as surfaces

        target, r, limited = surfaces(
            shape, m[:, None], (m > 0)[:, None], t, p, sigma, dt, cfg, False, 0, cancel
        )
    else:
        target, r = propose(shape, m[:, None], cap[:, None], t, p, sigma, dt, cfg)
        limited = 0.0
    # Prevent a zero physical flux from accumulating floating point geometry drift.
    at_rest = np.abs(sigma) <= 1e-13
    target[at_rest, 0] = m[at_rest]
    r[at_rest, 0] = s.r[at_rest]
    return target[:, 0], r[:, 0], limited


def coupled_flux(s, m, cap, t, p, sigma, dt, cfg, kernel=None, cancel=None):
    """Iterate the actual growth law, including nonlinear attachment."""
    target, r, limited = _proposal(s, m, cap, t, p, sigma, dt, cfg, cancel)
    out = Fluxes(target, r, sigma, sigma.copy(), max_limited_area=limited)
    if kernel is None or not len(kernel[0]) or cfg.growth == "off":
        return out
    i, j, w = kernel
    out.pairs = len(i) // 2
    active = np.unique(i[w > 0])
    if not len(active):
        return out
    sub = Shapes(*(a[active] for a in (s.kind, s.d, s.r, s.q)))
    # A sparse iteration. In the dilute limit one or two corrections suffice.
    previous = np.inf
    damping = 1.0
    for k in range(32):
        change = np.bincount(i, w * ((target[j] - m[j]) / dt), minlength=len(m))
        next_sigma = np.maximum(-1.0, sigma[active] - change[active])
        residual = next_sigma - out.effective[active]
        err = np.max(abs(residual))
        if err <= 1e-10 + 1e-8 * np.max(abs(sigma[active])):
            return out
        if err > previous * 0.95:
            damping = max(0.125, damping / 2)
        previous = err
        out.effective[active] += damping * residual
        target[active], r[active], limited = _proposal(
            sub,
            m[active],
            cap[active],
            t[active],
            p[active],
            out.effective[active],
            dt,
            cfg,
            cancel,
        )
        out.iterations = k + 1
        out.max_limited_area = max(out.max_limited_area, limited)
    raise ArithmeticError(
        "Не сошёлся обмен паром между соседями. Проверьте концентрацию и размер ячеек."
    )


@dataclass
class Exchange:
    """SI mass per volume of dry air, vapour mass per volume, and temperature."""

    cfg: object
    air: object
    rho: float
    vapor: float

    @property
    def h(self):
        return self.cfg.width_m / self.cfg.grid

    def scalars(self, y):
        t = self.air.t + y[..., 1]
        vapor = self.vapor + y[..., 0]
        return t, vapor, humidity(t, self.air.p, vapor / self.rho)

    def _undisturbed(self, t, vapor, filtered):
        dv, heat = filtered.T
        if self.cfg.rhi_rms_pct == 0:
            # Even in a sheared wake, a subset of one-sign point sources
            # cannot account for more than the total field disturbance.
            deficit = self.vapor - vapor
            warming = t - self.air.t
            dv = np.clip(dv, np.minimum(0.0, deficit), np.maximum(0.0, deficit))
            heat = np.clip(heat, np.minimum(0.0, warming), np.maximum(0.0, warming))
        return t - heat, np.maximum(0.0, vapor + dv)

    def evaluate(self, s, m, cap, x, relative, y, age, dt, cancel=None, own=None, wake=None):
        cfg = self.cfg
        scheme = stencil(x, cfg.grid, cfg.width_m)
        t = self.air.t + gather(y[..., 1], scheme)
        vapor = self.vapor + gather(y[..., 0], scheme)
        p = np.full_like(t, self.air.p)
        sampled = humidity(t, p, vapor / self.rho) - 1
        sigma = sampled
        if own is not None:
            t, vapor = self._undisturbed(t, vapor, own)
            sigma = humidity(t, p, vapor / self.rho) - 1
        ambient = sigma
        kernel = None
        if cfg.coupling == "local" and len(m) > 1 and cfg.growth != "off":
            recent = age if wake is None else wake.recent_age(age)
            i, j, weight, taper = interactions(
                x, s.d, relative, cfg.width_m, self.h, recent, self.air, self.rho
            )
            kernel = (i, j, weight)
            if wake is not None and len(i):
                diff = np.array([self.air.diffusivity, self.air.conductivity / (self.rho * CP)])
                grid, past = wake.neighbors(x, i, j, taper, self.h, cfg.width_m, diff, self.rho)
                t, vapor = self._undisturbed(t, vapor, grid)
                t += past[:, 1]
                vapor = np.maximum(0.0, vapor - past[:, 0])
                sigma = humidity(t, p, vapor / self.rho) - 1
        flux = coupled_flux(s, m, cap, t, p, sigma, dt, cfg, kernel, cancel)
        flux.sampled = sampled
        flux.ambient = ambient
        return flux, scheme

    def apply(self, y, s, m, flux, scheme):
        """Conservative source step. Exchange ice, vapour and heat exactly once."""
        dm = flux.mass - m
        if not np.any(dm):
            return y
        cfg = self.cfg
        if cfg.coupling == "mixed":
            sink = dm.sum() / cfg.width_m**3
        else:
            sink = scatter(dm, scheme, cfg.grid) / self.h**3
        heat = LS / (self.rho * CP)
        # Bound total sink by locally available gas, even in a dense cell.
        # With one mixed reservoir, also forbid overshooting saturation.
        fraction = 1.0
        vapor = self.vapor + y[..., 0]
        if np.any(sink > vapor):
            fraction = np.min(
                vapor[sink > vapor] / np.broadcast_to(sink, vapor.shape)[sink > vapor]
            )
            fraction = max(0.0, fraction * (1 - 1e-12))
        if cfg.coupling == "mixed" and sink != 0:
            t = self.air.t + y[0, 0, 0, 1]
            v = vapor[0, 0, 0]

            def saturation(u):
                return humidity(t + heat * sink * u, self.air.p, (v - sink * u) / self.rho) - 1

            if saturation(fraction) * np.sign(sink) < 0:
                lo, hi = 0.0, fraction
                for _ in range(48):
                    mid = (lo + hi) / 2
                    if saturation(mid) * np.sign(sink) > 0:
                        lo = mid
                    else:
                        hi = mid
                fraction = lo
        if fraction < 1:
            flux.mass = m + fraction * dm
            flux.aspect = s.r + fraction * (flux.aspect - s.r)
            flux.fraction = float(fraction)
            # Recompute after rounding discrete ice masses.
            sink = (
                (flux.mass - m).sum() / cfg.width_m**3
                if cfg.coupling == "mixed"
                else scatter(flux.mass - m, scheme, cfg.grid) / self.h**3
            )
        updated = y.copy()
        updated[..., 0] -= sink
        updated[..., 1] += heat * sink
        return updated
