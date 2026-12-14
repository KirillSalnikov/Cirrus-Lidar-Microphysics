"""Reproducible, volume-preserving shape scenarios for fixed-attitude MBS.

The bulk microphysical size is the diameter of the reference habit. A deformed
particle has the same mass and a separately measured longest chord.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation
import shapely

from . import habits as h
from .geometry import radius, volume
from .mesh import components


def measure(faces):
    """Signed volume and volume centroid of an oriented triangle mesh."""
    a, b, c = faces.transpose(1, 0, 2)
    v6 = np.einsum("ij,ij->i", a, np.cross(b, c))
    return v6.sum() / 6, v6 @ (a + b + c) / (4 * v6.sum())


def _irregular(faces, rng):
    v = np.unique(faces.reshape(-1, 3), axis=0)
    # Radial truncation of individual vertices and a weak shear break symmetry.
    v *= rng.uniform(0.75, 1.08, (len(v), 1))
    v[:, :2] += v[:, 2, None] * rng.uniform(-0.15, 0.15, 2)
    hull = ConvexHull(v)
    # Assign relief to the same ordered triangle throughout an aspect sweep.
    # Qhull may emit the very same simplices in a different order.
    ids = np.sort(hull.simplices, axis=1)
    ids = ids[np.lexsort(ids[:, ::-1].T)]
    faces = v[ids].copy()
    a, b, c = faces.transpose(1, 0, 2)
    flip = np.einsum("ij,ij->i", np.cross(b - a, c - a), a - v.mean(axis=0)) < 0
    faces[flip] = faces[flip, ::-1]
    return [faces]


def _aggregate(r, q, rng):
    # Convex plates touch at support vertices. Each new component is entirely
    # above the preceding support plane, so it cannot intersect earlier plates.
    parts = []
    anchor = np.zeros(3)
    for i in range(int(rng.integers(2, 5))):
        size = 1 if not i else rng.uniform(0.55, 1.15) * q
        azimuth, spin = rng.uniform(0, 360, 2)
        tilt = rng.uniform(12, 75)
        rot = Rotation.from_euler("ZYZ", [azimuth, tilt, spin], degrees=True)
        plate = components(h.PLATE, size, r * rng.uniform(0.8, 1.2), 0)[0] @ rot.as_matrix().T
        vertices = plate.reshape(-1, 3)
        plate += anchor - vertices[vertices[:, 2].argmin()]
        anchor = vertices[vertices[:, 2].argmax()].copy()
        parts.append(plate)
    return parts


def _varied(shape, parts, rng):
    kind, d, r, q = shape
    if kind == h.IRREGULAR:
        return _irregular(parts[0], rng)
    if kind == h.PAIR:
        return _aggregate(r, q, rng)
    if kind == h.ROSETTE:
        # Tilt bounded by 15 degrees leaves at least 60 degrees between
        # branch axes. Every branch is inside a cone of half-angle 22 degrees.
        for i, part in enumerate(parts):
            pole = np.eye(3)[(i // 2 + 2) % 3]
            v = np.roll(pole, 1)
            phi, roll = rng.uniform(0, 2 * np.pi, 2)
            v = np.cos(phi) * v + np.sin(phi) * np.cross(pole, v)
            turn = Rotation.from_rotvec(v * rng.uniform(0, np.pi / 12))
            spin = Rotation.from_rotvec(pole * roll)
            parts[i] = rng.uniform(0.68, 1.2) * part @ (turn * spin).as_matrix().T
    if kind == h.CROSS:
        # Independent shears vanish at the two shared rectangular contacts.
        for wing in parts[1:]:
            z = wing[:, :, 2]
            dz = z - z.ravel()[np.argmin(abs(z))]
            wing[:, :, :2] += dz[..., None] * rng.uniform(-0.6, 0.6, 2)
            wing[:, :, 2] += dz * rng.uniform(-0.35, 0.45)
    return parts


def _corrugate(faces, degrees, rng, thickness, budget):
    """Split each triangle about its inward displaced incentre.

    Keeping every original edge fixes the seams, even at component junctions.
    The local facet slope is bounded by the chosen angle and by thickness.
    """
    # Native solvers can have a fixed-size facet array. If necessary
    # resolve the largest triangles first, retaining all other triangles.
    count = min(len(faces), (budget - len(faces)) // 2)
    if count < 0:
        raise ValueError("Исходная сетка превышает лимит граней MBS-fast")
    a, b, c = faces.transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    order = np.argsort(-np.round(area / area.max(), 12), kind="stable")
    selected = np.sort(order[:count])
    slopes = rng.uniform(0.1, 1, len(faces))[selected]
    keep = faces[np.sort(order[count:])]
    faces = faces[selected]
    sides = np.roll(faces, -1, axis=1) - faces
    lengths = np.linalg.norm(sides, axis=-1)
    perimeter = lengths.sum(axis=1)
    normal = np.cross(sides[:, 0], -sides[:, 2])
    area2 = np.linalg.norm(normal, axis=1)
    if np.any(area2 <= 0):
        raise ValueError("Вырожденная грань")
    centre = np.einsum("ij,ijk->ik", np.roll(lengths, -1, axis=1), faces) / perimeter[:, None]
    slope = np.tan(np.deg2rad(degrees) * slopes)
    offset = np.minimum(slope * area2 / perimeter, 0.05 * thickness)
    centre -= normal * (offset / area2)[:, None]
    return np.concatenate(
        [keep] + [np.stack((faces[:, i], faces[:, (i + 1) % 3], centre), axis=1) for i in range(3)]
    )


@dataclass
class Solid:
    faces: np.ndarray
    hulls: list
    chord: float
    convex: bool
    basal_fraction: np.ndarray | None = None

    def area(self, source_body):
        """Union of convex silhouettes. Inward relief preserves boundary edges."""
        z = np.asarray(source_body)
        x = np.cross(np.eye(3)[np.argmin(abs(z))], z)
        x /= np.linalg.norm(x)
        basis = np.column_stack((x, np.cross(z, x)))
        hulls = [shapely.convex_hull(shapely.multipoints(v @ basis)) for v in self.hulls]
        return float((hulls[0] if len(hulls) == 1 else shapely.union_all(hulls)).area)


def _axis(part, kind, i):
    """Local reference axis before roughening a branch, wing or plate."""
    if kind == h.ROSETTE:
        # Six triangles form the point, then the fan of the flat end.
        a, b, c = part[6]
    elif kind == h.PAIR:
        a, b, c = part[-1]
    elif kind == h.CROSS and i:
        # The first side connects the broad edge of a wing to its tip.
        a, b, c = part[0]
    else:
        return np.array([0.0, 0.0, 1.0])
    n = np.cross(b - a, c - a)
    return n / np.linalg.norm(n)


def solid(shape, seed, index, *, varied=True, roughness_deg=0, kinetic=False):
    """Use length units of shape[1]. Scale linearly, preserving the input volume."""
    if not 0 <= roughness_deg <= 5:
        raise ValueError("Максимальный наклон микрограней задаётся в пределах 0–5°")
    k, d, r, q = shape
    if not (np.isfinite(shape).all() and d > 0 and r > 0):
        raise ValueError("Ожидалась живая частица")
    # Construct at unit scale for numerical conditioning of the convex hull.
    rng = np.random.default_rng([seed, 509, index, int(k)])
    unit = (k, 1.0, r, q)
    parts = components(*unit)
    if varied:
        parts = _varied(unit, parts, rng)
    if kinetic:
        axes = [_axis(part, k, i) for i, part in enumerate(parts)]
    hulls = [np.unique(v.reshape(-1, 3), axis=0) for v in parts]
    target = volume(k, radius(k, 1, r, q), r, q)
    if roughness_deg:
        parts = [
            _corrugate(
                f, roughness_deg, rng, min(np.ptp(v, axis=0).min(), r, 1 / r), 240 // len(parts)
            )
            for f, v in zip(parts, hulls, strict=True)
        ]
    faces = np.concatenate(parts)
    fraction = None
    if kinetic:
        a, b, c = faces.transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        directions = np.repeat(axes, [len(part) for part in parts], axis=0)
        fraction = np.clip(np.einsum("ij,ij->i", normal, directions) ** 2, 0, 1)
    v, centre = measure(faces)
    if not (v > 0 and np.isfinite(centre).all()):
        raise ArithmeticError("Нарушена ориентация граней")
    scale = d * np.cbrt(target / v)
    faces = (faces - centre) * scale
    hulls = [(u - centre) * scale for u in hulls]
    return Solid(
        faces,
        hulls,
        float(pdist(np.concatenate(hulls)).max()),
        bool(k < h.HOLLOW and not roughness_deg),
        fraction,
    )
