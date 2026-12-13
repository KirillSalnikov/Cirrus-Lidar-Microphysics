"""Triangulations for inspection and projected-area quadrature. Outward winding."""

from pathlib import Path

import numpy as np

from . import habits as h
from .geometry import CAP_RADIUS, OPENING, SHOULDER, TAN22, arm_scales, radius


def hexagon(q=1.0):
    y = np.sqrt(0.75) * q
    x = 1 - q / 2
    return np.array([[1.0, 0.0], [x, y], [-x, y], [-1.0, 0.0], [-x, -y], [x, -y]])


def ring(xy, z):
    return np.column_stack((xy, np.full(len(xy), z)))


def wall(bottom, top):
    """Connect same-winding rings. Allow an apex on either end."""
    out = []
    m, n = len(bottom), len(top)
    for i in range(max(m, n)):
        a, b = bottom[i % m], bottom[(i + 1) % m]
        c, d = top[(i + 1) % n], top[i % n]
        if m > 1:
            out.append([a, b, c])
        if n > 1:
            out.append([a, c, d])
    return np.array(out)


def fan(loop):
    return np.array([[loop[0], loop[i], loop[i + 1]] for i in range(1, len(loop) - 1)])


def opposite(triangles):
    return -triangles[:, ::-1]


def components(k, d, r, q):
    """A list of arrays of triangles. Polygons at solid interfaces are removed."""
    a = radius(k, d, r, q)
    xy = hexagon()
    if k == h.ROSETTE:
        parts = []
        start = np.zeros((1, 3))
        cap = min(r / TAN22, 1.0)
        shoulder = ring(xy * r, cap)
        end = ring(xy * r, 1.0)
        faces = [wall(start, shoulder), fan(end)]
        if cap < 1 - 1e-12:
            faces.append(wall(shoulder, end))
        for axis, s in enumerate(arm_scales(q)):
            branch = a * s * np.roll(np.concatenate(faces), axis, axis=2)
            parts.extend([branch, opposite(branch)])
        return parts
    if k == h.PAIR:
        # Split the two inner edges at their intersections. Their overlap is
        # a diamond on z=0. Only its perimeter is on the outside of the solid.
        offset = xy + [q, 0]
        y = np.sqrt(3) * (1 - q)
        outline = np.vstack((offset[:3], [0, y], offset[3], [0, -y], offset[4:]))
        high, low = ring(outline, 2 * r), ring(outline, 0.0)
        exposed = low.copy()
        exposed[4, 0] = 1 - q
        upper = a * np.concatenate([wall(low, high), fan(high), fan(exposed)[:, ::-1]])
        return [upper, opposite(upper)]
    if k == h.CROSS:
        import shapely

        # Two half plates perpendicular to the main plate.
        b = q * r
        hole = np.array([[-q, -b], [q, -b], [q, b], [-q, b]])
        poly = shapely.Polygon(xy, holes=[hole])
        triangles = shapely.constrained_delaunay_triangles(poly)
        top = np.array(
            [
                ring(np.asarray(t.exterior.coords)[:3], r)
                for t in shapely.orient_polygons(triangles).geoms
            ]
        )
        main = np.concatenate([wall(ring(xy, -r), ring(xy, r)), top, opposite(top)])
        foot = ring(hole, r)
        tip = ring(hole * [0.5, 1.0], r + np.sqrt(0.75) * q)
        wing = np.concatenate([wall(foot, tip), fan(tip)])
        return [a * main, a * wing, a * opposite(wing)]
    if k in (h.COMPACT, h.IRREGULAR):
        xy = hexagon(q)
        ring_z = r * SHOULDER
        shoulder, end = ring(xy, ring_z), ring(xy * CAP_RADIUS, r)
        top = np.concatenate([wall(shoulder, end), fan(end)])
    else:
        ring_z = r
        end = ring(xy, r)
        if k == h.HOLLOW:
            lip = ring(OPENING * xy, r)
            top = np.concatenate([wall(end, lip), wall(lip, np.array([[0, 0, r * (1 - q)]]))])
        else:
            top = fan(end)
    sides = wall(ring(xy, -ring_z), ring(xy, ring_z))
    return [a * np.concatenate([sides, top, opposite(top)])]


def triangles(shape):
    return np.concatenate(components(*shape))


def write_obj(path, shape):
    """Use micrometres for OBJ interoperability. Keep rosette point contacts distinct."""
    lines = ["# units: micrometres"]
    offset = 1
    parts = components(*shape)
    if shape[0] != h.ROSETTE:
        parts = [np.concatenate(parts)]
    for i, part in enumerate(parts):
        vertices, ids = np.unique((part * 1e6).reshape(-1, 3), axis=0, return_inverse=True)
        lines.append(f"o {h.NAMES[shape[0]]}_{i}")
        lines.extend(f"v {x:.12g} {y:.12g} {z:.12g}" for x, y, z in vertices)
        lines.extend(f"f {x} {y} {z}" for x, y, z in ids.reshape(-1, 3) + offset)
        offset += len(vertices)
    Path(path).write_text("\n".join(lines) + "\n")
