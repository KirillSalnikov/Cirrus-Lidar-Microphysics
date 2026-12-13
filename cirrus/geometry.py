"""Symmetric ice solids. D is the actual longest 3-D chord, in metres."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import habits as h
from .air import RHO_ICE

HEX = 1.5 * np.sqrt(3.0)
TAN22 = np.tan(np.deg2rad(22.0))
OPENING = 0.8
CAP_RADIUS = 0.55
SHOULDER = 0.5
AREA_FILE = Path(__file__).resolve().parents[1] / "data" / "area.npz"


@dataclass
class Shapes:
    kind: np.ndarray
    d: np.ndarray
    r: np.ndarray
    q: np.ndarray

    def __len__(self):
        return len(self.d)

    def at(self, i):
        return int(self.kind[i]), self.d[i], self.r[i], self.q[i]


def plate_ratio(width_um):
    a = width_um / 2
    return 1 / np.where(a <= 2, 1, np.where(a < 5, 0.2914 * a + 0.4172, 0.8038 * a**0.526))


def parameters(kind, nominal_um, u, v, irregular_ar):
    """Two independent shape variates. Relative dimensions, before IWC calibration."""
    r, q = np.empty_like(u), np.empty_like(v)
    for k in range(len(h.NAMES)):
        m = kind == k
        if not m.any():
            continue
        d = nominal_um[m]
        scatter = 0.8 + 0.4 * u[m]
        if k == h.COMPACT:
            r[m], q[m] = 0.86 + 0.2 * u[m], 0.95 + 0.05 * v[m]
        elif k == h.IRREGULAR:
            r[m], q[m] = irregular_ar[m], 0.55 + 0.45 * v[m]
        elif k in (h.COLUMN, h.HOLLOW):
            width_length = np.where(d < 100, 0.7, 6.96 / np.sqrt(d))
            r[m] = 1 / (width_length * scatter)
            q[m] = 0.35 + 0.5 * v[m] if k == h.HOLLOW else 0
        elif k == h.ROSETTE:
            # Fridlind et al. (2016), A1,A3. Orthogonal pairs impose L^2+a^2=(D/2)^2.
            sine = np.minimum((0.139 + 40.6 / d) * scatter, np.sin(np.deg2rad(22.0)))
            r[m] = sine / np.sqrt(1 - sine * sine)
            q[m] = 0.65 + 0.35 * v[m]
        else:
            width = d
            if k == h.PAIR:
                q[m] = 0.55 + 0.35 * v[m]
                width = d / (1 + q[m])
            elif k == h.CROSS:
                q[m] = 0.55 + 0.22 * v[m]
            else:
                q[m] = 0
            r[m] = np.minimum(0.50, plate_ratio(width) * scatter)
    return r, q


def radius(k, d, r, q):
    """Hexagon circumradius, or maximum branch axial length for rosettes."""
    if k in (h.COMPACT, h.IRREGULAR):
        f = np.maximum(1 + (SHOULDER * r) ** 2, CAP_RADIUS**2 + r * r)
    elif k == h.PAIR:
        f = (1 + q) ** 2 + (2 * r) ** 2
    elif k == h.CROSS:
        f = np.maximum(1 + r * r, (q / 2) ** 2 + (r + np.sqrt(0.75) * q) ** 2 + (q * r) ** 2)
    else:
        f = 1 + r * r
    return d / (2 * np.sqrt(f))


def arm_scales(q):
    return 1.0, q, 1.4 - 0.65 * q


def volume(k, a, r, q):
    """Physical volume. Components of polycrystals only touch at their boundaries."""
    if k in (h.COMPACT, h.IRREGULAR):
        bevel = SHOULDER + (1 - SHOULDER) * (1 + CAP_RADIUS + CAP_RADIUS**2) / 3
        return np.sqrt(3) * q * (2 - q / 2) * 2 * r * a**3 * bevel
    if k == h.ROSETTE:
        # a is axial length, r*a the branch width/2, cap length r*a/tan(22°).
        return 2 * HEX * r * r * a**3 * (1 - 2 * r / (3 * TAN22)) * sum(s**3 for s in arm_scales(q))
    factor = 1.0
    if k == h.HOLLOW:
        factor = 1 - OPENING**2 * q / 3
    elif k == h.PAIR:
        factor = 2.0
    elif k == h.CROSS:
        factor = 1 + q**3
    return HEX * 2 * r * a**3 * factor


def masses(shapes):
    out = np.empty_like(shapes.d)
    for k in np.unique(shapes.kind):
        m = shapes.kind == k
        r, q = shapes.r[m], shapes.q[m]
        out[m] = RHO_ICE * volume(k, radius(k, shapes.d[m], r, q), r, q)
    return out


@lru_cache(maxsize=1)
def _area_table():
    with np.load(AREA_FILE) as f:
        return dict(f)


def compound_area(k, d, r, q):
    """Bilinear interpolation of orientation-averaged projected areas."""
    table = _area_table()
    label = h.NAMES[k]
    r0, r1, q0, q1 = table[label + "_limits"]
    grid = table[label]
    thin = r < r0
    if thin.any() and k in (h.PAIR, h.CROSS):
        out = np.empty_like(d)
        out[thin] = interpolate(
            table[label + "_thin"], (0.01, r0, q0, q1), d[thin], r[thin], q[thin]
        )
        out[~thin] = interpolate(grid, (r0, r1, q0, q1), d[~thin], r[~thin], q[~thin])
        return out
    return interpolate(grid, (r0, r1, q0, q1), d, r, q)


def interpolate(grid, limits, d, r, q):
    r0, r1, q0, q1 = limits
    x = np.clip((r - r0) / (r1 - r0), 0, 1) * (grid.shape[0] - 1)
    y = np.clip((q - q0) / (q1 - q0), 0, 1) * (grid.shape[1] - 1)
    i = np.minimum(x.astype(int), grid.shape[0] - 2)
    j = np.minimum(y.astype(int), grid.shape[1] - 2)
    u, v = x - i, y - j
    return (
        d
        * d
        * (
            (1 - u) * ((1 - v) * grid[i, j] + v * grid[i, j + 1])
            + u * ((1 - v) * grid[i + 1, j] + v * grid[i + 1, j + 1])
        )
    )


def properties(shapes):
    """Mass, isotropic mean silhouette area, approximate diffusive capacitance in SI."""
    mass, area, cap = (np.empty_like(shapes.d) for _ in range(3))
    for k in np.unique(shapes.kind):
        m = shapes.kind == k
        d, r, q = shapes.d[m], shapes.r[m], shapes.q[m]
        a = radius(k, d, r, q)
        vol = volume(k, a, r, q)
        mass[m] = vol * RHO_ICE
        cap[m] = np.cbrt(vol * 3 / (4 * np.pi))
        if k in (h.COMPACT, h.IRREGULAR):
            # Cauchy formula for the convex body with two truncated ends.
            base = np.sqrt(3) * q * (2 - q / 2)
            s = CAP_RADIUS
            hh = r * (1 - SHOULDER)
            inset = np.sqrt(0.75) * (1 - s)
            slope = 4 * q * np.hypot(hh, inset) + (4 - 2 * q) * np.hypot(hh, inset * q)
            area[m] = (
                a * a / 4 * (2 * base * s * s + (4 + 2 * q) * 2 * r * SHOULDER + (1 + s) * slope)
            )
        elif k in (h.PLATE, h.COLUMN, h.HOLLOW):
            area[m] = a * a * (2 * HEX + 12 * r) / 4
            cap[m] = 0.58 * a * (1 + 0.95 * r**0.75)
        else:
            area[m] = compound_area(k, d, r, q)
    return mass, area, cap
