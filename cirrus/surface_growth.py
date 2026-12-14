"""Panel-resolved vapour diffusion on the same crystal mesh as the optics.

At each step solve the exterior Laplace problem and a nonlinear attachment
law on every triangle. Retain the integrated mass flux and two moments of
normal velocity. The next mesh belongs to the same parametric shape family.
Thus this is a moving-shape approximation, not unconstrained vertex motion.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import habits as h
from .air import LS, RHO_ICE, RV, conductivity, diffusivity, saturation_ice
from .bem import FOUR_PI, mesh_operator
from .facets import attachment, default_critical
from .geometry import TAN22, radius
from .morphology import solid


def subdivide(triangles):
    """Four coplanar daughters per triangle with the same outward normals."""
    a, b, c = triangles.transpose(1, 0, 2)
    u, v, w = (a + b) / 2, (b + c) / 2, (c + a) / 2
    return np.concatenate(
        [np.stack(vertices, axis=1) for vertices in ((a, u, w), (u, b, v), (w, v, c), (u, v, w))]
    )


@lru_cache(maxsize=64)
def boundary(kind, aspect, q, seed, index, varied, roughness_deg, refine=False):
    """Use unit nominal diameter. Rescaling the solid changes only the coupling."""
    obj = solid(
        (kind, 1.0, aspect, q),
        seed,
        index,
        varied=varied,
        roughness_deg=roughness_deg,
        kinetic=True,
    )
    faces, b = obj.faces, obj.basal_fraction
    if refine:
        faces, b = subdivide(faces), np.tile(b, 4)
    b.setflags(write=False)
    return mesh_operator(faces), b


@dataclass(frozen=True)
class Flux:
    mdot: float
    capacitance: float
    heating: float
    basal: float
    prism: float
    velocity: np.ndarray
    surface_sigma: np.ndarray
    limited_area: float


def _local(matrix, sigma, weights, critical, basal, prism):
    """Newton iteration with a line search for all surface supersaturations.

    Use magnitudes along the ambient flux direction. At deep contacts, a
    low-order collocation can predict a small reversed flux. The one-sided
    law goes continuously to zero there and is used *inside* the solve.
    """
    target = abs(sigma)
    n = len(weights)
    x = np.full(n, target, dtype=float)
    if target <= 1e-13:
        return np.zeros(n), np.zeros(n)

    def kinetics(z):
        u = np.maximum(z, 0.0)
        if sigma < 0:
            return u, (z > 0).astype(float)
        f, df = attachment(u, critical, basal)
        if basal == prism:
            return f, df
        g, dg = attachment(u, critical, prism)
        return weights * f + (1 - weights) * g, weights * df + (1 - weights) * dg

    for _ in range(70):
        f, df = kinetics(x)
        residual = x + matrix @ f - target
        err = np.max(abs(residual))
        if err <= target * 1e-9:
            return np.sign(sigma) * x, np.sign(sigma) * f
        jac = matrix * df[None, :]
        jac.flat[:: n + 1] += 1
        dx = np.linalg.solve(jac, residual)
        for _ in range(36):
            trial = x - dx
            y = kinetics(trial)[0]
            if np.max(abs(trial + matrix @ y - target)) < err:
                x = trial
                break
            dx *= 0.5
        else:
            break
    raise ArithmeticError("Не сошлось уравнение потока пара на поверхности кристалла")


def surface(
    shape,
    t,
    p,
    sigma,
    *,
    seed=42,
    index=0,
    varied=False,
    roughness_deg=0.0,
    basal=1,
    prism=1,
    refine=False,
):
    """Steady local solve. Input diameter in m, outward speeds in m/s."""
    k, d, r, q = shape
    if not (220 <= t <= 235.15 and p > 0 and d > 0 and np.isfinite([p, d, sigma]).all()):
        raise ValueError(
            "Для расчёта на сетке нужны положительный диаметр и давление и температура 220–235,15 К."
        )
    # Seed/index affect the operator only for deformed meshes.
    if not (varied or roughness_deg):
        seed, index = 0, 0
    op, w = boundary(
        int(k), float(r), float(q), int(seed), int(index), varied, roughness_deg, refine
    )
    sat = saturation_ice(t) / (RV * t)
    molecular = np.sqrt(RV * t / (2 * np.pi))
    diff = diffusivity(t, p)
    gamma = 5723.265 / t**2 + 2.53068 / t - 0.00728332
    thermal = gamma * LS * sat * diff / conductivity(t)
    matrix = d * molecular / diff * (op.resistance + thermal * op.weights[None, :])
    s, f = _local(matrix, sigma, w, default_critical(t), basal, prism)
    velocity = molecular * sat / RHO_ICE * f
    area = op.area
    rate = RHO_ICE * d**2 * (area @ velocity)

    def mean(weight):
        a = area * weight
        return (
            float(a @ velocity / a.sum())
            if a.sum() > 1e-14 * area.sum()
            else float(area @ velocity / area.sum())
        )

    capacitance = d * op.capacitance
    return Flux(
        float(rate),
        capacitance,
        float(LS * rate / (FOUR_PI * conductivity(t) * capacitance)),
        mean(w),
        mean(1 - w),
        velocity,
        s,
        float(area[s * sigma < 0].sum() / area.sum()),
    )


def propose(
    shapes, mass, active, t, p, sigma, dt, cfg, varied, roughness_deg, cancel=None, progress=None
):
    """Advance mass by the integrated panel flux and project the two axis rates."""
    target = mass.copy()
    new_r = shapes.r.copy()
    limited = 0.0
    layers, ids = np.nonzero(active & (np.abs(sigma[:, None]) > 1e-13))
    # Particle-major order reuses identical initial geometries across heights.
    for step, j in enumerate(np.argsort(ids, kind="stable")):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Расчёт остановлен")
        z, i = layers[j], ids[j]
        if progress and step % 16 == 0:
            progress(step, len(ids))
        k, d, r, q = shape = shapes.at((z, i))
        sol = surface(
            shape,
            t[z],
            p[z],
            sigma[z],
            seed=cfg.seed,
            index=i,
            varied=varied,
            roughness_deg=roughness_deg,
            basal=cfg.basal,
            prism=cfg.prism,
        )
        limited = max(limited, sol.limited_area)
        # A step in m^(2/3) recovers the exact constant-capacitance/size
        # ratio limit and removes a fully evaporated particle.
        factor = 1.0 + (2.0 / 3.0) * dt * sol.mdot / mass[z, i]
        target[z, i] = mass[z, i] * max(0.0, factor) ** 1.5
        u = radius(k, d, r, q)
        a, c = (u * r, u) if k == h.ROSETTE else (u, u * r)
        a += dt * sol.prism / np.sqrt(0.75)
        c += dt * sol.basal
        if min(a, c) > 0:
            r = c / a if k != h.ROSETTE else a / c
            ceiling = TAN22 if k == h.ROSETTE else 0.5 if k in (h.PAIR, h.CROSS) else 50.0
            new_r[z, i] = np.clip(r, 0.01, ceiling)
    return target, new_r, limited
