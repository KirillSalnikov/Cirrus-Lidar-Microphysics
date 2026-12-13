"""Orientation average of the union of projected convex components."""

import numpy as np
import shapely

from cirrus import habits as h
from cirrus.geometry import AREA_FILE, TAN22
from cirrus.mesh import components


def bases(n):
    z = (np.arange(n) + 0.5) / n
    phi = np.arange(n) * np.pi * (3 - np.sqrt(5))
    u, v = np.cos(phi), np.sin(phi)
    return np.stack(
        [
            np.column_stack((-v, u, np.zeros_like(u))),
            np.column_stack((-z * u, -z * v, np.sqrt(1 - z * z))),
        ],
        axis=-1,
    )


def projected(shape, frames):
    parts = []
    for faces in components(*shape):
        vertices = np.unique(faces.reshape(-1, 3), axis=0)
        points = vertices @ frames
        parts.append(shapely.convex_hull(shapely.multipoints(points)))
    return shapely.area(shapely.union_all(np.stack(parts), axis=0)).mean()


def main():
    table = {}
    frames = bases(128)
    for k, limits in [
        (h.ROSETTE, (0.1, TAN22, 0.65, 1.0)),
        (h.CROSS, (0.04, 0.5, 0.55, 0.77)),
        (h.PAIR, (0.04, 0.5, 0.55, 0.9)),
    ]:
        rs = np.linspace(*limits[:2], 13)
        qs = np.linspace(*limits[2:], 9)
        if k in (h.PAIR, h.CROSS):
            # Thin plates in the large-size gamma tail. Share the r=0.04 boundary.
            thin = np.linspace(0.01, limits[0], 9)
            table[h.NAMES[k] + "_thin"] = np.array(
                [[projected((k, 1.0, r, q), frames) for q in qs] for r in thin]
            )
        table[h.NAMES[k] + "_limits"] = limits
        grid = np.array([[projected((k, 1.0, r, q), frames) for q in qs] for r in rs])
        assert np.all((grid > 0) & (grid <= np.pi / 4))
        table[h.NAMES[k]] = grid
        print(h.NAMES[k], grid.min(), grid.max())
    np.savez(AREA_FILE, **table)


if __name__ == "__main__":
    main()
