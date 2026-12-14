"""Two surface families per prism, with local T, p and vapour in each cell.

A reduced resistance is computed from the existing exterior BEM. Uniform
surface supersaturation within each family is an approximation. For complex
habits we use the prism's kinetic efficiency and aspect tendency as a closure,
not an exact exterior solution on an aggregate.
"""

from functools import lru_cache

import numpy as np

from . import habits as h
from .air import LS, RHO_ICE, RV, conductivity, diffusivity, growth_coefficient, saturation_ice
from .bem import FOUR_PI, operator
from .facets import attachment, default_critical
from .geometry import HEX, TAN22, radius

ROOT3_2 = np.sqrt(0.75)


@lru_cache(maxsize=256)
def reduced(j, panels=3):
    """Dirichlet-to-Neumann map, averaged separately on ends and sides."""
    op = operator(float(np.exp(j / 8)), panels)
    groups = np.repeat(np.eye(2), panels**2, axis=0)
    mean_flux = groups.T @ np.linalg.solve(op.resistance, groups) / panels**2
    return np.r_[np.linalg.inv(mean_flux).ravel(), op.weights @ groups, op.capacitance]


def resistance(aspect):
    x = 8 * np.log(aspect)
    lo, hi = int(np.floor(x.min())), int(np.floor(x.max())) + 1
    grid = np.stack([reduced(j) for j in range(lo, hi + 1)])
    j = np.floor(x).astype(int)
    return grid[j - lo] + (x - j)[..., None] * (grid[j + 1 - lo] - grid[j - lo])


def solve2(a, b, c, d, x, y):
    det = a * d - b * c
    return (d * x - b * y) / det, (a * y - c * x) / det


def speeds(a, aspect, t, p, sigma, basal, prism):
    """Mean outward velocities, and fraction of diffusion-limited mass flux."""
    mat = resistance(aspect)
    dv, kt = diffusivity(t, p), conductivity(t)
    molecular = np.sqrt(RV * t / (2 * np.pi))
    sat = saturation_ice(t) / (RV * t)
    thermal = (5723.265 / t**2 + 2.53068 / t - 0.00728332) * LS * sat * dv / kt
    coupling = a * molecular / dv
    ab, ap = thermal * mat[..., 4], thermal * mat[..., 5]
    aa = (mat[..., 0] + ab) * coupling
    bb = (mat[..., 1] + ap) * coupling
    cc = (mat[..., 2] + ab) * coupling
    dd = (mat[..., 3] + ap) * coupling
    # Sublimation has unit accommodation. For deposition start Newton at
    # ambient saturation and damp corrections so the surface remains physical.
    s = np.broadcast_to(sigma, a.shape)
    f, g = solve2(1 + aa, bb, cc, 1 + dd, s, s)
    pos = s > 1e-13
    if pos.any():
        critical = default_critical(t)
        ca = np.broadcast_to(critical, a.shape)[pos]
        A, B, C, D = (v[pos] for v in (aa, bb, cc, dd))
        target = s[pos]
        x, y = target.copy(), target.copy()
        for _ in range(50):
            fx, dx = attachment(x, ca, basal)
            gy, dy = attachment(y, ca, prism)
            rx = x + A * fx + B * gy - target
            ry = y + C * fx + D * gy - target
            error = np.maximum(abs(rx), abs(ry))
            if np.all(error <= 1e-9 * target):
                break
            u, v = solve2(1 + A * dx, B * dy, C * dx, 1 + D * dy, rx, ry)
            if max(basal, prism) == 1:
                x = np.minimum(target, np.maximum(x / 4, x - u))
                y = np.minimum(target, np.maximum(y / 4, y - v))
                continue
            # At large exponents a step can jump across the steep transition
            # of the attachment coefficient and bounce between both bounds.
            # Backtrack only the particles whose residual did not decrease.
            tx, ty = x - u, y - v
            for _ in range(32):
                fx1 = attachment(np.clip(tx, 0, target), ca, basal)[0]
                gy1 = attachment(np.clip(ty, 0, target), ca, prism)[0]
                defect = np.maximum(
                    abs(tx + A * fx1 + B * gy1 - target), abs(ty + C * fx1 + D * gy1 - target)
                )
                bad = (
                    (np.minimum(tx, ty) < 0)
                    | (np.maximum(tx, ty) > target)
                    | (defect > np.maximum(error, 1e-9 * target))
                )
                if not bad.any():
                    break
                tx[bad] = (tx[bad] + x[bad]) / 2
                ty[bad] = (ty[bad] + y[bad]) / 2
            x, y = tx, ty
        else:
            raise ArithmeticError(
                "Не сошлась кинетика граней. Уменьшите шаг и проверьте влажность."
            )
        f[pos], g[pos] = fx, gy
    velocity = molecular * sat / RHO_ICE
    # Capacitance limit for the same reduced prism and thermal resistance.
    flux = coupling * (2 * HEX * f + 12 * aspect * g) * (1 + thermal)
    ratio = np.divide(flux, FOUR_PI * mat[..., 6] * s, out=np.zeros_like(f), where=abs(s) > 1e-13)
    return velocity * f, velocity * g, np.clip(ratio, 0, 1)


def propose(shapes, mass, cap, t, p, sigma, seconds, config):
    """Trial per-crystal mass and aspect before the cell saturation limiter."""
    if config.growth == "off":
        return mass.copy(), shapes.r.copy()
    t, p, s = t[:, None], p[:, None], sigma[:, None]
    coeff = growth_coefficient(t, p)
    aspect = shapes.r.copy()
    ratio = 1.0
    if config.growth == "facets":
        if np.any((t < 220) | (t > 235.15)):
            raise ValueError("Кинетика граней требует температуру от 220 до 235,15 К.")
        rosette = shapes.kind == h.ROSETTE
        unit = np.empty_like(shapes.d)
        for k in np.unique(shapes.kind):
            m = shapes.kind == k
            unit[m] = radius(k, shapes.d[m], aspect[m], shapes.q[m])
        a = np.where(rosette, unit * aspect, unit)
        c = np.where(rosette, unit, unit * aspect)
        db, dp, ratio = speeds(a, c / a, t, p, s, config.basal, config.prism)
        an, cn = np.maximum(0, a + seconds * dp / ROOT3_2), np.maximum(0, c + seconds * db)
        rn = np.divide(cn, an, out=(c / a), where=(an * cn > 0))
        aspect = np.where(rosette, 1 / rn, rn)
        # Keep each closure within the domain of its shape parameterization.
        # Mass is preserved by computing D from the updated mass and aspect.
        aspect = np.clip(aspect, 0.01, 50)
        plates = np.isin(shapes.kind, (h.CROSS, h.PAIR))
        aspect[plates] = np.minimum(aspect[plates], 0.50)
        aspect[rosette] = np.minimum(aspect[rosette], TAN22)
    scale2 = 1 + (2 / 3) * seconds * coeff * cap * ratio * s / mass
    target = mass * np.maximum(0, scale2) ** 1.5
    if config.growth == "facets":
        solid = np.isin(shapes.kind, (h.PLATE, h.COLUMN))
        target[solid] = (2 * HEX * RHO_ICE * an**2 * cn)[solid]
    return target, aspect
