"""Exterior Laplace problem on a regular hexagonal prism, scaled by circumradius.

The basal triangle and the half-height, half-width side rectangle form a
fundamental domain. Their 24 symmetry images cover the whole boundary.
The boundary element method uses constant elements and centroid collocation.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .mesh import hexagon

FOUR_PI = 4 * np.pi


def _patches(r, n):
    """Triangles grouped into triangular basal panels and rectangular side panels."""
    top = np.array([0.0, 0.0, r])
    u = np.r_[hexagon()[0], 0.0]
    v = np.r_[hexagon()[:2].mean(axis=0), 0.0]
    basal, sides = [], []
    for i in range(n):
        for j in range(n - i):
            x = top + (i * u + j * v) / n
            basal.append([x, x + u / n, x + v / n])
            if i + j < n - 1:
                basal.append([x + (u + v) / n, x + v / n, x + u / n])
        for j in range(n):
            x = v + i * (u - v) / n + j * top / n
            sides.append([x, x + (u - v) / n, x + (u - v + top) / n, x + top / n])
    b, p = np.array(basal), np.array(sides)
    triangles = np.concatenate((b, p[:, [0, 1, 2]], p[:, [0, 2, 3]]))
    centers = np.concatenate((b.mean(axis=1), p.mean(axis=1)))
    area = np.repeat([np.sqrt(3) / 8, r / 2], n * n) / (n * n)
    return triangles, centers, area


def _images(triangles):
    """Symmetries of D6h. Orientation is immaterial for the convex kernels below."""
    matrices = []
    for angle in np.arange(6) * np.pi / 3:
        s, c = np.sin(angle), np.cos(angle)
        for mirror in (1, -1):
            for flip in (1, -1):
                matrices.append([[c, s, 0], [-mirror * s, mirror * c, 0], [0, 0, flip]])
    return (triangles[None, :, :, :] @ np.asarray(matrices)[:, None, :, :]).reshape(-1, 3, 3)


def _kernels(points, triangles, *, oriented=False):
    """Exact flat triangle integrals of 1/R and of its outward source derivative.

    For symmetry images of the convex prism, normals are corrected from
    the centre. On an oriented, possibly concave mesh, use the actual
    triangle winding. The self-panel principal value is zero.
    """
    sides = np.roll(triangles, -1, axis=1) - triangles
    length = np.linalg.norm(sides, axis=-1)
    normal = np.cross(sides[:, 0], sides[:, 1])
    twice_area = np.linalg.norm(normal, axis=-1)
    normal /= twice_area[:, None]
    outward = np.cross(sides, normal[:, None, :]) / length[..., None]
    delta = triangles[None, :, :, :] - points[:, None, None, :]
    radii = np.linalg.norm(delta, axis=-1)
    signed = np.einsum("ijk,jk->ij", delta[:, :, 0], normal)
    # Choose the outward source normal even for reflected images.
    if not oriented:
        signed *= np.sign(np.einsum("ij,ij->i", triangles[:, 0], normal))
    h = np.abs(signed)
    h[h < 1.0e-13] = 0.0
    # Solid angle, including adjacent triangles nearly tangent to the target.
    dot = np.einsum("ijkl,ijkl->ijk", delta, np.roll(delta, -1, axis=2))
    denom = radii.prod(axis=2) + np.sum(dot * np.roll(radii, 1, axis=2), axis=2)
    omega = 2 * np.arctan2(h * twice_area, denom)
    omega[h == 0] = 0.0
    edge_distance = np.einsum("ijkl,jkl->ijk", delta, outward)
    # The centroid of a rectangular panel is on its internal diagonal.
    # This edge has zero limiting contribution (distance times log distance).
    ratio = length / (radii + np.roll(radii, -1, axis=2))
    ratio[np.abs(edge_distance) < 1e-13] = 0
    integral = 2 * np.arctanh(ratio)
    single = (edge_distance * integral).sum(axis=2) - h * omega
    return single / FOUR_PI, -np.sign(signed) * omega / FOUR_PI


@dataclass(frozen=True)
class Operator:
    """Surface u = resistance @ q where q = -du/dn, outward from solid to gas."""

    resistance: np.ndarray
    area: np.ndarray
    centers: np.ndarray
    capacitance: float

    @property
    def weights(self):
        return self.area / (FOUR_PI * self.capacitance)


def mesh_operator(triangles):
    """Exterior Neumann-to-Dirichlet map of an outward-wound closed mesh.

    All coordinates must be scaled to a characteristic size near one.
    No symmetry images or convexity assumptions are used. A row sum of
    -1/2 for the double layer checks the local solid angle of every panel.
    """
    triangles = np.asarray(triangles, dtype=float)
    a, b, c = triangles.transpose(1, 0, 2)
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if not len(area) or not np.isfinite(area).all() or np.any(area <= 0):
        raise ValueError("Нужны невырожденные треугольники поверхности")
    centers = triangles.mean(axis=1)
    n = len(area)
    v, k = (np.empty((n, n)) for _ in range(2))
    for j in range(0, n, 64):
        sl = slice(j, j + 64)
        v[sl], k[sl] = _kernels(centers[sl], triangles, oriented=True)
    if not np.allclose(k.sum(axis=1), -0.5, atol=2e-8, rtol=0.0):
        raise ArithmeticError("Нарушена замкнутость или ориентация сетки при расчёте диффузии")
    resistance = np.linalg.solve(0.5 * np.eye(n) - k, v)
    flux = np.linalg.solve(resistance, np.ones(n))
    cap = float(area @ flux / FOUR_PI)
    if not np.isfinite(cap) or cap <= 0:
        raise ArithmeticError("Нефизическая диффузионная ёмкость сетки")
    for x in (resistance, area, centers):
        x.setflags(write=False)
    return Operator(resistance, area, centers, cap)


@lru_cache(maxsize=96)
def operator(aspect, panels=4):
    """Return the resistance for a=1, c=aspect. There are 2*panels**2 unknowns."""
    if not (np.isfinite(aspect) and aspect > 0 and isinstance(panels, int) and panels >= 1):
        raise ValueError("Invalid prism aspect or panel count")
    source, centers, area = _patches(aspect, panels)
    images = _images(source)
    n = panels**2
    v, k = (np.empty((2 * n, 2 * n)) for _ in range(2))
    for start in range(0, 2 * n, 16):
        rows = slice(start, start + 16)
        single, double = _kernels(centers[rows], images)
        for matrix, values in ((v, single), (k, double)):
            grouped = values.reshape(len(values), 24, 3, n).sum(axis=1)
            matrix[rows, :n] = grouped[:, 0]
            matrix[rows, n:] = grouped[:, 1] + grouped[:, 2]
    if not np.allclose(k.sum(axis=1), -0.5, atol=2e-10, rtol=0.0):
        raise ArithmeticError("The prism panels do not close")
    resistance = np.linalg.solve(0.5 * np.eye(2 * n) - k, v)
    area *= 24
    flux = np.linalg.solve(resistance, np.ones(len(area)))
    capacitance = float(area @ flux / FOUR_PI)
    for array in (resistance, area, centers):
        array.setflags(write=False)
    return Operator(resistance, area, centers, capacitance)


def exterior(points, aspect, panels, flux):
    """Green representation outside the normalized prism for one or more flux columns.

    points are in circumradius units. Strictly exterior targets only.
    """
    points = np.asarray(points, float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite 3-D coordinates")
    xy = abs(points[:, :2])
    if np.any(
        (xy[:, 1] <= np.sqrt(0.75))
        & (xy[:, 0] + xy[:, 1] / np.sqrt(3) <= 1)
        & (abs(points[:, 2]) <= aspect)
    ):
        raise ValueError("A field point lies inside or on ice")
    op = operator(aspect, panels)
    source, _, _ = _patches(aspect, panels)
    images = _images(source)
    n = panels**2
    index = np.tile(np.r_[0 : 2 * n, n : 2 * n], 24)
    u = (op.resistance @ flux)[index]
    q = flux[index]
    out = np.empty((len(points),) + q.shape[1:])
    for start in range(0, len(points), 32):
        rows = slice(start, start + 32)
        v, k = _kernels(points[rows], images)
        out[rows] = v @ q + k @ u
    return out
