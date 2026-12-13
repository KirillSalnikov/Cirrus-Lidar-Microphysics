"""Orthographic scientific plate made from the actual particle meshes."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import maximum_filter
from scipy.spatial.transform import Rotation

from cirrus.box import Box
from cirrus.geometry import properties
from cirrus.habits import LABELS, NAMES
from cirrus.mesh import triangles, write_obj
from cirrus.physics import fall_speed

OUT = Path("results")
BG = "#0b1c2d"


def render(shape, angles, n=680, scale_m=None):
    # Rasterize triangles with a depth buffer, preserving narrow cavities.
    rotation = Rotation.from_euler("xyz", angles, degrees=True)
    t = triangles(shape) / (scale_m or shape[1]) @ rotation.as_matrix().T
    t = t * (n * 0.86) + n * 0.5
    depth = np.full((n, n), -np.inf)
    normals = np.zeros((n, n, 3))
    for a, b, c in t:
        normal = np.cross(b - a, c - a)
        if normal[2] <= 1e-10:
            continue
        normal /= np.linalg.norm(normal)
        x0, y0 = np.floor(np.minimum(np.minimum(a, b), c)[:2]).astype(int)
        x1, y1 = np.ceil(np.maximum(np.maximum(a, b), c)[:2]).astype(int) + 1
        roi = np.s_[y0:y1, x0:x1]
        y, x = np.ogrid[y0:y1, x0:x1]
        u, v = b - a, c - a
        det = u[0] * v[1] - u[1] * v[0]
        s = ((x - a[0]) * v[1] - (y - a[1]) * v[0]) / det
        w = (u[0] * (y - a[1]) - u[1] * (x - a[0])) / det
        z = a[2] + s * u[2] + w * v[2]
        mask = (s >= -1e-8) & (w >= -1e-8) & (s + w <= 1 + 1e-8) & (z > depth[roi])
        depth[roi][mask] = z[mask]
        normals[roi][mask] = normal
    nx, ny, nz = normals.transpose(2, 0, 1)
    lit = 0.52 + 0.22 * ny - 0.15 * nx + 0.19 * nz + 0.10 * np.maximum(0, 0.82 * nx - 0.5 * ny) ** 2
    lit += 0.16 * (np.where(np.isfinite(depth), depth / n, 0) - 0.5)
    color = np.stack((0.09 + 0.88 * lit**1.65, 0.29 + 0.69 * lit, 0.46 + 0.54 * lit), axis=-1)
    edge = np.zeros((n, n), dtype=bool)
    for axis in (0, 1):
        edge |= np.linalg.norm(normals - np.roll(normals, 1, axis), axis=-1) > 0.05
    color[maximum_filter(edge, 2)] = [0.83, 0.97, 1.0]
    return np.dstack((np.clip(color, 0, 1), np.isfinite(depth)))


def main():
    box = Box(10**9)
    shapes, xyz, _ = box.tile(0)
    m, a, _ = properties(shapes)
    speed = fall_speed(box.pop.air, shapes.d, m, a)
    folder = OUT / "crystals"
    folder.mkdir(exist_ok=True, parents=True)
    fig = plt.figure(figsize=(16, 9.3), facecolor=BG)

    def label(x, y, s, size=13, c="#e6f4ff", **kw):
        fig.text(x, y, s, fontsize=size, color=c, **kw)

    label(0.04, 0.925, "Кристаллы перистого облака", 27, weight="bold")
    label(0.96, 0.93, "VERIFY6     /     14.01.2025", 14, "#70d6d5", ha="right")
    label(
        0.04,
        0.875,
        "Восемь моделей геометрии   ·   Каждый кристалл показан в своём масштабе",
        15,
        "#a9c5d5",
    )
    angles = [
        (40, -15, 25),
        (53, 30, -15),
        (59, 12, -14),
        (68, 24, 51),
        (45, 22, 55),
        (55, 20, -28),
        (60, 4, 50),
        (23, 31, 20),
    ]
    records = []
    for pos, k in enumerate([0, 1, 2, 3, 4, 6, 7, 5]):
        idx = np.flatnonzero(shapes.kind == k)
        if k == 1:
            idx = idx[shapes.q[idx] < 0.66]
        if k == 4:
            idx = idx[shapes.q[idx] > 0.7]
        target = [28, 73, 118, 160, 139, 220, 126, 150][k]
        i = idx[np.argmin(abs(shapes.d[idx] * 1e6 - target))]
        shape = shapes.at(i)
        write_obj(folder / (NAMES[k] + ".obj"), shape)
        records.append(
            {
                "habit": NAMES[k],
                "particle_id": int(i),
                "xyz_m": xyz[i].tolist(),
                "D_um": shape[1] * 1e6,
                "r": shape[2],
                "q": shape[3],
                "mass_kg": m[i],
                "mean_area_m2": a[i],
                "fall_m_s": speed[i],
            }
        )
        x, y = 0.155 + 0.23 * (pos % 4), 0.563 - 0.388 * (pos // 4)
        ax = fig.add_axes([x - 0.09, y + 0.01, 0.18, 0.31], facecolor=BG)
        ax.imshow(render(shape, angles[pos]), origin="lower")
        ax.axis("off")
        label(x, y, LABELS[k], 14, ha="center", weight="medium")
        info = f"{shape[1] * 1e6:.1f} мкм    ·    {100 * speed[i]:.1f} см/с"
        label(x, y - 0.035, info.replace(".", ","), 12, "#8ddcd8", ha="center")
    label(
        0.04,
        0.045,
        "Подписи показывают максимальный размер и скорость оседания относительно воздуха.",
        12,
        "#a9c5d5",
    )
    label(0.96, 0.045, "−47,0 °C     /     289,5 гПа", 12, "#a9c5d5", ha="right")
    fig.savefig(OUT / "crystals.png", dpi=128)
    plt.close(fig)
    (folder / "index.json").write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
