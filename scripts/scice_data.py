"""Reproduce the ScIce-2025 kernels and colocated aircraft/EarthCARE targets."""

import json
import tarfile

import h5py
import numpy as np
from scipy.io import netcdf_file

from cirrus.sampling import observations
from scripts.fetch import DATA, RAW, checked


def kernels():
    (info,) = [
        t
        for t in json.loads((DATA / "sources.json").read_text())
        if t.get("file") == "scice-2025.tar"
    ]
    source = RAW / info["file"]
    if not checked(source, info["md5"]):
        raise ValueError("Check ScIce-2025 with python -m scripts.fetch")
    result = {}
    with tarfile.open(source) as tar:
        for entry in tar:
            if "_complete_lmd" not in entry.name or not entry.isfile():
                continue
            habit, rest = entry.name.split("/")[-1].split("_complete_lmd")
            wave = round(1000 * float(rest.split("_")[0]))
            x = np.genfromtxt(tar.extractfile(entry), delimiter=",", names=True)
            data = np.column_stack(
                [x[k] for k in ("Dmax", "V", "Cext", "M11", "M22", "LR", "DR", "S4")]
            )
            data = data[data[:, 0] >= 10]
            d, v, c, i, q, lr, dr, area = data.T
            if (
                not np.isfinite(data).all()
                or np.min(data[:, :4]) <= 0
                or np.any(abs(q) > i)
                or not np.allclose(lr, c / i, rtol=1e-7)
                or not np.allclose(dr, (i - q) / (i + q), rtol=1e-7)
            ):
                raise ValueError(entry.name)
            # Some source rows overlap near transitions between shape laws.
            diameters, idx, counts = np.unique(d, return_inverse=True, return_counts=True)
            table = np.column_stack(
                [diameters, *[np.bincount(idx, weights=a) / counts for a in (v, c, i, q, area)]]
            )
            if diameters[0] > 15 or diameters[-1] < 10000:
                raise ValueError("Incomplete ScIce range")
            key = f"{habit}_{wave}"
            if key in result:
                raise ValueError(key)
            result[key] = table
    if len(result) != 24:
        raise ValueError("Missing ScIce table")
    return result


def collocate(case):
    flight = observations()[case]
    path = RAW / "colocated_data" / flight["file"]
    with netcdf_file(path, mmap=False) as g:

        def read(k):
            return g.variables[k][:].astype(float)

        lat, z = read("ec_latitude"), read("ac_altitude")
        n = read("ac_oap_size_distribution")
        width = np.round(read("bin_width") * 1e6, 3)
        d = np.round(read("particle_size") * 1e6, 3)
        a = read("ec_acmcap_extinction") * 1e3
        iwc = read("ec_acmcap_ice_water_content") * 1e6
        aircraft = read("ac_oap_extinction") * 1e3
        water = read("ac_nevzorov_total_water_content") * 1e6
        aebd = read("ec_aebd_extinction") * 1e3
    # All rows in the two fixed colocated files pass the selection in observe.verify.
    if (
        len(n) != flight["statistics"]["N_m3"]["n"]
        or (n < 0).any()
        or np.min(a) <= 0
        or np.min(iwc) <= 0
    ):
        raise ValueError("Verify the flight selection")
    frame = path.stem.split("_")[-1]
    (file,) = RAW.glob(f"ECA_EXDB_ACM_CAP*_{frame}.h5")
    with h5py.File(file) as h:
        x = h["ScienceData"]
        dy = np.abs(x["latitude"][:][:, None] - lat)
        p = dy.argmin(axis=0)
        if dy.min(axis=0).max() > 0.01:
            raise ValueError("Latitude mismatch")
        heights = x["height"][:][p]

        def at_level(key):
            values = x[key][:][p]
            return np.array(
                [
                    np.interp(level, col[::-1], prof[::-1], left=np.nan, right=np.nan)
                    for level, col, prof in zip(z, heights, values, strict=True)
                ]
            )

        ber = at_level("ice_lidar_bscat_extinction_ratio")
        strength = at_level("ice_lidar_bscat_extinction_ratio_kernel_sum")
        if not (np.isfinite(strength).all() and (ber > 0).all() and (ber < 1).all()):
            raise ValueError("Invalid BER")
    bins = d - width / 2 >= 15
    groups = np.array_split(np.unique(p), 5)

    def summarize(mask):
        psd = n[mask][:, bins].mean(axis=0)
        use = psd > 0
        lo = (d - width / 2)[bins][use]
        hi = (d + width / 2)[bins][use]
        cdf = np.r_[0, np.cumsum(psd[use] / psd.sum())]

        def quantile(q):
            i = np.searchsorted(cdf, q) - 1
            return float(lo[i] + (hi[i] - lo[i]) * (q - cdf[i]) / (cdf[i + 1] - cdf[i]))

        return {
            "records": int(mask.sum()),
            "profiles": len(np.unique(p[mask])),
            "n": float(psd.sum()),
            "target": {
                "geo": float(a[mask].mean()),
                "iwc": float(iwc[mask].mean()),
                "geolr": float(a[mask].sum() / np.dot(a[mask], ber[mask])),
            },
            "check": {
                "oap_alpha": float(aircraft[mask].mean()),
                "aebd": float(aebd[mask].mean()),
                "twc": float(water[mask].mean()),
                "d10": quantile(0.1),
                "d50": quantile(0.5),
                "d90": quantile(0.9),
                "kernel": float(strength[mask].mean()),
            },
        }

    return {
        **summarize(np.ones(len(n), bool)),
        "folds": [
            {"test": summarize(np.isin(p, g)), "train": summarize(~np.isin(p, g))} for g in groups
        ],
    }


if __name__ == "__main__":
    np.savez_compressed(DATA / "scice-2025.npz", **kernels())
    targets = {case: collocate(case) for case in ("verify2", "verify6")}
    for case, t in targets.items():
        print(case, {k: v for k, v in t.items() if k != "folds"})
    (DATA / "scice-flights.json").write_text(json.dumps(targets, indent=2, allow_nan=False))
