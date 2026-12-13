"""One shared water budget for evolving prisms and self-similar particles."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .air import RHO_ICE, RV, saturation_ice
from .facets import DEFAULT_KINETICS, RateTable, axes
from .geometry import HEX, Shapes, properties
from .habits import COLUMN, PLATE
from .physics import fall_speed


@dataclass
class Evolution:
    shapes: Shapes
    dz: np.ndarray
    history: list[dict]
    resolved: np.ndarray


def evolve_facets(shapes, air, volume, seconds, dt=1.0, kinetics=DEFAULT_KINETICS, panels=4):
    """Advance the shared parcel using explicit midpoint steps.

    Face motion changes both dimensions of solid hexagons. Other particles
    retain the old scale-squared growth equation. Zero-sized ice stays gone.
    """
    if not (np.isfinite([volume, seconds, dt]).all() and volume > 0 and seconds >= 0 and dt > 0):
        raise ValueError("Invalid volume or time")
    if len(shapes) == 0 or not (np.isfinite(shapes.d) & (shapes.d > 0)).all():
        raise ValueError("Expected live particles")
    resolved = np.isin(shapes.kind, [PLATE, COLUMN])
    other = ~resolved
    kinetics.critical(air.t)
    rates = RateTable(air, kinetics, panels)
    a, c = axes(shapes.d[resolved], shapes.r[resolved])
    m0, area0, cap0 = properties(shapes)
    mass, area, d = m0[other], area0[other], shapes.d[other]
    scale2 = np.ones_like(mass)
    coeff = (2 / 3) * air.growth_coefficient * cap0[other] / mass
    sat = volume * saturation_ice(air.t) / (RV * air.t)
    total = air.rhi * sat + m0.sum()
    dz = np.zeros_like(shapes.d)
    history = []
    time = 0.0

    def budget(a, c, x, record=False):
        prism_mass = 2 * RHO_ICE * HEX * a * a * c
        ice = float(prism_mass.sum() + np.sum(mass * x * np.sqrt(x)))
        sigma = (total - ice) / sat - 1
        if abs(sigma) < 1e-13:
            sigma = 0.0
        if record:
            live = (a > 0) & (c > 0)
            history.append(
                {
                    "t_s": time,
                    "ice_kg": ice,
                    "vapor_kg": float(total - ice),
                    "rhi": float(1 + sigma),
                    "active": int(live.sum() + np.count_nonzero(x)),
                    "mean_dz_m": float(dz.mean()),
                    "prism_ice_kg": float(prism_mass.sum()),
                    "prism_active": int(live.sum()),
                    "mean_c_over_a": float(np.mean(c[live] / a[live])) if live.any() else None,
                }
            )
        return sigma

    def derivative(a, c, sigma):
        alive = (a > 0) & (c > 0)
        da, dc = np.zeros_like(a), np.zeros_like(c)
        da[alive], dc[alive] = rates.rates(a[alive], c[alive], sigma)
        return da, dc

    def advance(step, da, dc, s):
        return (
            np.maximum(0, a + step * da),
            np.maximum(0, c + step * dc),
            np.where(scale2 > 0, np.maximum(0, scale2 + step * s * coeff), 0.0),
        )

    def residual(f, step, da, dc, s):
        return budget(*advance(f * step, da, dc, s))

    sigma = budget(a, c, scale2, True)
    for iteration in range(1, int(np.ceil(seconds / dt)) + 1):
        end = min(seconds, iteration * dt)
        h = end - time
        da, dc = derivative(a, c, sigma)
        # Re-evaluate the vapor depletion and facet geometry at the midpoint.
        mid = advance(0.5 * h, da, dc, sigma)
        s_mid = budget(*mid)
        if sigma * s_mid <= 0:
            s_mid = sigma
        else:
            va, vc = derivative(mid[0], mid[1], s_mid)
            live_mid = (mid[0] > 0) & (mid[1] > 0)
            da[live_mid], dc[live_mid] = va[live_mid], vc[live_mid]
        state = advance(h, da, dc, s_mid)
        if sigma * budget(*state) < 0:
            # Stop the mass update at saturation, including for large input dt.
            root = brentq(residual, 0.0, 1.0, args=(h, da, dc, s_mid))
            state = advance(root * h, da, dc, s_mid)
        a1, c1, x1 = state
        # Midpoint settling. A particle that disappears only moves until it is gone.
        live = (a > 0) & (c > 0)
        am, cm = (a[live] + a1[live]) / 2, (c[live] + c1[live]) / 2
        pm = 2 * RHO_ICE * HEX * am * am * cm
        pa = 0.5 * HEX * am * am + 3 * am * cm
        pv = fall_speed(air, 2 * np.hypot(am, cm), pm, pa)
        elapsed = np.full_like(am, h)
        for size, v in ((a[live], da[live]), (c[live], dc[live])):
            shrink = v < 0
            elapsed[shrink] = np.minimum(elapsed[shrink], -size[shrink] / v[shrink])
        step_z = np.zeros_like(a)
        step_z[live] = (air.w - pv) * elapsed
        dz[resolved] += step_z
        live = scale2 > 0
        scale = np.sqrt((scale2[live] + x1[live]) / 2)
        speed = fall_speed(air, d[live] * scale, mass[live] * scale**3, area[live] * scale**2)
        elapsed = np.full_like(scale, h)
        if s_mid < 0:
            elapsed = np.minimum(elapsed, -scale2[live] / (s_mid * coeff[live]))
        step_z = np.zeros_like(scale2)
        step_z[live] = (air.w - speed) * elapsed
        dz[other] += step_z
        a, c, scale2 = state
        time = end
        sigma = budget(a, c, scale2, True)

    final = Shapes(shapes.kind.copy(), shapes.d.copy(), shapes.r.copy(), shapes.q.copy())
    final.d[other] *= np.sqrt(scale2)
    alive = (a > 0) & (c > 0)
    final.d[resolved] = np.where(alive, 2 * np.hypot(a, c), 0.0)
    final.r[resolved] = np.divide(c, a, out=final.r[resolved], where=alive)
    # The integer class records the initial PHIPS family. Dimensions encode the
    # actual final shape even when c/a passes through one.
    return Evolution(final, dz, history, resolved)
