"""Defensive importance sampling on SO(3) for fixed-orientation lidar returns.

The incident direction in body coordinates has a mixture density on S². The
rotation about the ray is always uniform. Densities below are *relative to*
the normalized spherical measure, so the isotropic component has density 1.
"""

import numpy as np

from . import habits as h
from .geometry import CAP_RADIUS, SHOULDER, TAN22

SAMPLERS = ("uniform", "orientation", "guided")
# Mixture probabilities (edge belt, facet cap); remainder is uniform in solid angle.
MIX = np.array(
    [
        [0.34, 0.12],  # compact
        [0.38, 0.10],  # irregular
        [0.58, 0.22],  # plate
        [0.65, 0.12],  # column
        [0.50, 0.14],  # hollow
        [0.25, 0.10],  # rosette
        [0.49, 0.14],  # cross
        [0.53, 0.16],  # pair
    ]
)
AXIAL = np.array([0.0, 0.0, 1.0])
EDGES = np.array([[1.0, 0.0, 0.0], [0.5, np.sqrt(0.75), 0.0], [0.5, -np.sqrt(0.75), 0.0]])
SIDES = np.array([[0.0, 1.0, 0.0], [np.sqrt(0.75), 0.5, 0.0], [-np.sqrt(0.75), 0.5, 0.0]])


def normalized(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def axes(kind, r, q):
    """Undirected proposal axes. Extra face directions need not exhaust the surface."""
    n = len(r)
    edges = EDGES
    faces = np.vstack((AXIAL, SIDES))
    if kind == h.CROSS:
        # The secondary wings in mesh.components lie in the xz plane.
        edges = np.vstack((edges, [0.0, 1.0, 0.0]))
        faces = np.vstack((faces, [np.sqrt(0.75), 0, 0.5], [-np.sqrt(0.75), 0, 0.5]))
    elif kind == h.ROSETTE:
        edges = np.vstack([np.roll(EDGES, j, axis=1) for j in range(3)])
        inclined = np.vstack(
            [normalized(SIDES + sign * TAN22 * np.sqrt(0.75) * AXIAL) for sign in (-1, 1)]
        )
        faces = np.vstack(
            [np.roll(np.vstack((AXIAL, SIDES, inclined)), j, axis=1) for j in range(3)]
        )
    edges = np.broadcast_to(edges, (n, *edges.shape))
    faces = np.broadcast_to(faces, (n, *faces.shape))
    if kind in (h.COMPACT, h.IRREGULAR):
        # Inclination obtained from the support distances of the distorted hexagon.
        support = np.column_stack((q, np.ones((n, 2)))) * np.sqrt(0.75)
        slope = (1 - CAP_RADIUS) * support / ((1 - SHOULDER) * r[:, None])
        faces = np.concatenate(
            [faces, *[normalized(SIDES + sign * slope[:, :, None] * AXIAL) for sign in (-1, 1)]],
            axis=1,
        )
    return edges, faces


def frame(axis):
    """Right-handed frame, last column equal to axis."""
    ref = np.zeros_like(axis)
    ref[np.arange(len(axis)), np.argmin(np.abs(axis), axis=1)] = 1
    x = normalized(np.cross(ref, axis))
    return np.stack((x, np.cross(axis, x), axis), axis=-1)


def relative_density(direction, edges, faces, width, mix):
    # For a uniform ray, its signed dot product with any unit vector is U[-1,1].
    u = np.einsum("ni,nji->nj", direction, edges)
    w = width[:, None]
    belts = 1 / (np.arctan(1 / w) * w * (1 + (u / w) ** 2))
    # For an unoriented normal, 1 - |dot| is U[0,1].
    delta = np.maximum(0.0, 1 - abs(np.einsum("ni,nji->nj", direction, faces)))
    scale = 0.5 * w**2
    caps = scale * (1 + scale) / (scale + delta) ** 2
    a, b = mix
    return (1 - a - b) + a * belts.mean(axis=1) + b * caps.mean(axis=1)


def sample_family(rng, kind, r, q, width):
    """Draw from the mixture; evaluate every overlapping component at the draw."""
    n = len(width)
    edges, faces = axes(kind, r, q)
    a, b = MIX[kind]
    branch, u, angle, sign = rng.random((4, n))
    belt = branch < a
    cap = (branch >= a) & (branch < a + b)
    grid = np.arange(n)
    e = edges[grid, rng.integers(edges.shape[1], size=n)]
    f = faces[grid, rng.integers(faces.shape[1], size=n)]
    pole = np.where(belt[:, None], e, f)
    cosine = 2 * u - 1
    cosine[belt] = width[belt] * np.tan(cosine[belt] * np.arctan(1 / width[belt]))
    scale = 0.5 * width[cap] ** 2
    delta = scale * u[cap] / (1 + scale - u[cap])
    cosine[cap] = np.where(sign[cap] < 0.5, -1.0, 1.0) * (1 - delta)
    sine = np.sqrt(np.maximum(0, 1 - cosine**2))
    local = np.stack(
        [sine * np.cos(2 * np.pi * angle), sine * np.sin(2 * np.pi * angle), cosine], axis=-1
    )
    direction = normalized(np.einsum("nij,nj->ni", frame(pole), local))
    ratio = relative_density(direction, edges, faces, width, (a, b))
    return direction, ratio, belt.astype(np.uint8) + 2 * cap.astype(np.uint8)


def draw(shot, row):
    """Return body-to-cloud rotations and diagnostics, independent of prefix length."""
    n = len(row["kind"])
    body = np.empty((n, 3))
    density = np.empty(n)
    branches = np.empty(n, dtype=np.uint8)
    width = 0.85 * shot.laser["nm"] * 1e-3 / row["d_um"]
    for k in range(len(h.NAMES)):
        mask = row["kind"] == k
        if not mask.any():
            continue
        rng = np.random.default_rng([shot.seed, 8195, k])
        body[mask], density[mask], branches[mask] = sample_family(
            rng, k, row["r"][mask], row["q"][mask], width[mask]
        )
    incident = -np.column_stack([row[key] for key in ("kx", "ky", "kz")])
    roll = np.random.default_rng([shot.seed, 8196]).uniform(0, 2 * np.pi, n)
    rot = np.zeros((n, 3, 3))
    rot[:, 0, 0] = rot[:, 1, 1] = np.cos(roll)
    rot[:, 1, 0] = np.sin(roll)
    rot[:, 0, 1] = -rot[:, 1, 0]
    rot[:, 2, 2] = 1.0
    poses = frame(incident) @ rot @ frame(body).transpose(0, 2, 1)
    row.update(
        proposal=branches,
        orientation_weight=1 / density,
        proposal_width=width,
        source_body_x=body[:, 0],
        source_body_y=body[:, 1],
        source_body_z=body[:, 2],
    )
    return poses
