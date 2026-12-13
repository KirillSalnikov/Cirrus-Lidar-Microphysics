"""Angular check of the two-crystal path on a narrow cone, M11 only."""

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from cirrus.habits import PLATE
from cirrus.lidar import beam, cloud_box
from cirrus.mbs import binary, command, identity, sample
from cirrus.multiple import disk_radii
from cirrus.scatter import EPSILONS, EXAMPLE_SHOT, FLOW_DIR, reference
from scripts.compare_sampling import write_csv

SPAN = 2.0
NTH = 500
NPHI = 36


def trace_cone(geometry, args, nth=NTH, nphi=NPHI):
    with TemporaryDirectory(dir="/dev/shm" if os.access("/dev/shm", os.W_OK) else None) as tmp:
        folder = Path(tmp)
        (folder / "ice.dat").write_text(geometry)
        (folder / "beam_log.dat").symlink_to(os.devnull)
        subprocess.run(
            args,
            cwd=tmp,
            capture_output=True,
            check=True,
            timeout=90,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
        )
        with (folder / "out/out.dat").open() as f:
            if f.readline().split() != [str(nth), str(nphi)]:
                raise ValueError("Invalid MBS cone grid")
            angles = np.loadtxt(f, usecols=(0, 1, 3)).reshape(nth + 1, nphi, 3)
    if not (
        np.allclose(
            angles[:, :, 0], np.linspace(180 - SPAN, 180, nth + 1)[:, None], rtol=0, atol=0.00051
        )
        and np.allclose(angles[:, :, 1], np.arange(nphi) * 360 / nphi, rtol=0, atol=0.00051)
        and np.isfinite(angles).all()
        and (angles[:, :, 2] >= 0).all()
    ):
        raise ValueError("Invalid angular coordinates or M11")
    values = angles[::-1, :, 2]
    # Keep two independent azimuth subgrids for a convergence check.
    return values.reshape(nth + 1, nphi // 2, 2).mean(axis=1)


def load_cone(s, y, folder, workers):
    ids = np.flatnonzero(s.rows["kind"] == PLATE)
    args = command(binary(), s.shot.laser["nm"], 12, 1, "fast")
    a = args.index("--grid")
    args[a + 1 : a + 5] = [str(180 - SPAN), "180", str(NPHI), str(NTH)]
    settings = {"population": s.geometry_hash(), "solver": identity(binary()), "args": args[1:]}
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / f"cone-{s.shot.epsilon:g}.npz"
    if file.exists():
        with np.load(file) as data:
            if json.loads(str(data["settings"])) != settings or not np.array_equal(
                data["ids"], ids
            ):
                raise ValueError("Incompatible cone file")
            values = data["matrix"]
    else:

        def trace(i):
            return trace_cone(s.geometry(i), args)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            values = np.array(list(pool.map(trace, ids)))
        np.savez_compressed(file, settings=json.dumps(settings), ids=ids, matrix=values)
    if not np.allclose(values[:, 0, :], y[ids, -1, 0, 0, None], rtol=3e-5, atol=1e-12):
        raise ValueError("Exact backscatter does not match the two-angle grid")
    return ids, values


def cone_probability(pop, wavelength, nth=NTH):
    """Gaussian forward lobe integrated in half-cells, area-weighted PSD."""
    radii, cdf = disk_radii(pop)
    probability = np.diff(np.r_[0.0, cdf])
    x = np.deg2rad(np.linspace(0, SPAN, nth + 1))
    edges = np.r_[0, (x[:-1] + x[1:]) / 2, x[-1]]
    # Integrate the complete area pilot, in chunks to bound working memory.
    tail = np.concatenate(
        [
            np.exp(-np.square(e[:, None] * (np.pi * radii / wavelength))) @ probability
            for e in np.array_split(edges, 18)
        ]
    )
    return -np.diff(tail)


def check_cone(shot, folder, workers):
    s = sample(shot, "beam", mode="fast", sampling="guided")
    ref = reference(s, 12)
    if ref is None:
        raise ValueError("Generate the turbulence series first")
    meta, y = ref
    b = beam(shot)
    ids, v = load_cone(s, y, folder, workers)
    row = s.rows
    axial = b["range_m"] + row["s_m"][ids]
    r = row["radial_m"][ids]
    path = (shot.length / 2 + row["s_m"][ids]) * np.hypot(1, r / axial)
    # The complete cone fits in the receiver at any position on either leg.
    if not np.all(r + path * np.tan(np.deg2rad(SPAN)) < b["fov_radius_m"] * axial / b["range_m"]):
        raise ValueError("Receiver clipping would require angular acceptance integration")
    optical = path * b["spectrum"]["ext_m_1"]
    omega = np.pi * (shot.instrument["aperture_m"] / 2) ** 2 / (axial**2 + r**2)
    photons = (
        shot.laser["energy_mJ_range"][0] * 1.0e-3 * b["wavelength_m"] / (6.62607015e-34 * 299792458)
    )
    f = (
        row["weight"][ids]
        * row["relative_fluence"][ids]
        * omega
        * 2e-12
        / (np.pi * b["gaussian_w_m"] ** 2)
        * photons
        * np.exp(-2 * optical)
    )
    w = cone_probability(cloud_box(shot).pop, b["wavelength_m"])
    w2 = cone_probability(cloud_box(shot).pop, b["wavelength_m"], NTH // 2)
    # One forward event on the RETURN leg only. Incoming-leg paths are not
    # inferred from a second evaluation of the same matrix.
    integrated = np.einsum("i,ijk->jk", 0.5 * f * optical, v)
    curve = integrated.mean(axis=1)
    flat = float(curve[0] * w.sum())
    angular = float(curve @ w)
    coarse = float(curve[::2] @ w2)
    split = w @ integrated
    return {
        "shot": asdict(shot),
        "geometry_sha256": s.geometry_hash(),
        "executable_sha256": meta["executable_sha256"],
        "bin_probability": w.tolist(),
        "epsilon": shot.epsilon,
        "flow_seed": shot.flow_seed,
        "count": len(ids),
        "cone_probability": float(w.sum()),
        "single_m11": float(f @ v[:, 0, :].mean(axis=1)),
        "flat": flat,
        "angular": angular,
        "ratio": angular / flat,
        "coarse": coarse,
        "half_phi": float(split[0]),
        "profile": curve.tolist(),
    }


def series(raw, workers):
    out = []
    probability = None
    for eps in (0.0, *EPSILONS):
        result = check_cone(
            replace(EXAMPLE_SHOT, cloud="dynamic", tilt=0, epsilon=eps), raw, workers
        )
        weights = result.pop("bin_probability")
        if probability is not None and not np.allclose(weights, probability, atol=1e-14, rtol=0):
            raise ValueError("Forward size spectrum changed")
        probability = weights
        print(eps, result["flat"], result["angular"], flush=True)
        out.append(result)
    (FLOW_DIR / "cone.json").write_text(
        json.dumps(
            {
                "angle_deg": np.linspace(0, SPAN, NTH + 1).tolist(),
                "nphi": NPHI,
                "bin_probability": probability,
                "cases": out,
            },
            allow_nan=False,
        )
    )
    write_csv(
        FLOW_DIR / "cone.csv",
        [
            {
                k: v
                for k, v in row.items()
                if k not in ("profile", "shot", "geometry_sha256", "executable_sha256")
            }
            for row in out
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path(".cirrus-cache/flow"))
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    series(args.raw, args.workers)
