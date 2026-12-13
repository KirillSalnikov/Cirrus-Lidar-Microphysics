"""Reproduce the compact observation tables from the source archives."""

import json
from itertools import pairwise
from pathlib import Path

import h5py
import numpy as np
from scipy.io import netcdf_file

from cirrus import habits as h
from cirrus.air import RD, RV, saturation_ice

DATA = Path(__file__).resolve().parents[1] / "data"
RAW = DATA / "raw"


def stats(x):
    x = np.asarray(x, dtype=float)
    if not x.size or not np.isfinite(x).all():
        raise ValueError("Missing data passed to statistics")
    return dict(
        n=x.size,
        mean=float(x.mean()),
        sd=float(x.std()),
        **dict(
            zip(
                ["q10", "q25", "median", "q75", "q90"],
                np.percentile(x, [10, 25, 50, 75, 90]).tolist(),
            )
        ),
    )


def summarize(table):
    return {k: stats(v) for k, v in table.items()}


def flight_met(path, latitude, altitude):
    """Match X-MET on the descending EarthCARE segment at the aircraft level."""
    frame = path.stem.split("_")[-1]
    (product,) = RAW.glob(f"ECA_EXDB_ACM_CAP*_{frame}.h5")
    with h5py.File(product) as f:
        x = f["ScienceData"]
        lat = x["latitude"][:]
        if not (np.diff(lat) < 0).all():
            raise ValueError("Expected a monotone EarthCARE segment")
        idx = np.abs(lat[:, None] - latitude).argmin(axis=0)
        if np.max(abs(lat[idx] - latitude)) > 0.01:
            raise ValueError("Latitude mismatch")
        z = x["height"][:]

        def interpolate(name):
            v = x[name][:]
            return np.array(
                [
                    np.interp(y, z[i, ::-1], v[i, ::-1], left=np.nan, right=np.nan)
                    for i, y in zip(idx, altitude, strict=True)
                ]
            )

        t, p, q = map(interpolate, ("temperature", "pressure", "specific_humidity"))
        eps = RD / RV
        rh = p * q / (eps + (1 - eps) * q) / saturation_ice(t)
        return {"XMET_T_C": t - 273.15, "XMET_p_hPa": p / 100, "XMET_RHi_percent": rh * 100}


def verify(path):
    with netcdf_file(path, mmap=False) as nc:

        def read(name):
            return nc.variables[name][:].astype(float)

        # OAP entries are integrated concentrations per bin. The nominal first
        # bin has centre 7.5 um, below the stated 15 um CIP-15 resolution.
        d = np.round(read("particle_size") * 1e6, 3)
        w = np.round(read("bin_width") * 1e6, 3)
        n = read("ac_oap_size_distribution")
        iwc = read("ec_acmcap_ice_water_content") * 1e6
        temp = read("ac_temperature")
        p = read("ac_pressure") / 100
        z = read("ac_altitude")
        ok = (
            (temp <= -38)
            & (temp > -90)
            & (p > 50)
            & (p < 500)
            & (z > 6000)
            & (iwc > 0)
            & (iwc < 1e4)
            & (n >= 0).all(axis=1)
        )
        if not ok.any():
            return None
        keep = (d - w / 2 >= 15) & (n[ok].sum(axis=0) > 0)
        ni = n[ok][:, keep]
        table = {
            **flight_met(path, read("ec_latitude")[ok], z[ok]),
            "T_C": temp[ok],
            "z_m": z[ok],
            "p_hPa": p[ok],
            "IWC_mg_m3": iwc[ok],
            "extinction_km_1": read("ec_acmcap_extinction")[ok] * 1000,
            "w_m_s": read("ac_vertical_air_velocity")[ok],
            "latitude": read("ec_latitude")[ok],
            "IWC_OAP_mg_m3": read("ac_oap_ice_water_content")[ok] * 1e6,
            "N_m3": ni.sum(axis=1),
            "N_all_bins_m3": n[ok].sum(axis=1),
        }
        return {
            "file": path.name,
            "statistics": summarize(table),
            "psd": {
                "low_um": (d - w / 2)[keep].tolist(),
                "high_um": (d + w / 2)[keep].tolist(),
                "counts_m3": ni.mean(axis=0).tolist(),
            },
        }


def phips(path):
    with h5py.File(path) as f:
        name = np.char.strip(f["habit_class_name"][:].view("S22").ravel())
        t = f["Temperature"][:]
        d = np.maximum(f["dmax_C1"][:], f["dmax_C2"][:])
        ar = np.minimum(f["aspect_ratio_C1"][:], f["aspect_ratio_C2"][:])
        area = (f["roundness_C1"][:] + f["roundness_C2"][:]) / 2
        ok = (
            (t >= -50)
            & (t <= -42)
            & (f["lat"][:] < 66.5)
            & (f["DropletFlag"][:] == 0)
            & ~np.isin(name, [b"Droplet", b"Shattering"])
            & (d >= 20)
            & (d <= 1500)
            & (ar > 0)
            & (ar <= 1)
            & (area > 0)
            & (area <= 1)
        )
        kind = np.full(t.shape, h.IRREGULAR)
        kind[name == b"Frozen_Droplet"] = h.COMPACT
        kind[np.isin(name, [b"Plate", b"Skeleton_Plate", b"Sectored_Plate"])] = h.PLATE
        kind[np.isin(name, [b"Column", b"Bullet", b"Needle"])] = h.COLUMN
        kind[(kind == h.COLUMN) & (f["Hollow"][:] == 1)] = h.HOLLOW
        kind[np.isin(name, [b"Bullet_Rosette", b"Mixed_Rosette", b"Needle_Rosette"])] = h.ROSETTE
        kind[
            np.isin(
                name,
                [b"Other_Poly_Plate", b"Side_Plane", b"Other_Plate_Column_Mix", b"Capped_Column"],
            )
        ] = h.CROSS
        kind[f["Aggregate"][:] == 1] = h.PAIR
        edges = [20, 30, 50, 80, 120, 200, 350, 1501]
        rows = []
        for lo, hi in pairwise(edges):
            mask = ok & (d >= lo) & (d < hi)
            counts = np.bincount(kind[mask], minlength=len(h.NAMES))

            # For sparse classes, pool all sizes for the shape diagnostic.
            def quantiles(x, k, mask=mask):
                j = mask & (kind == k)
                if j.sum() < 15:
                    j = ok & (kind == k)
                return np.quantile(x[j], [0.1, 0.5, 0.9]).tolist()

            rows.append(
                {
                    "lower_um": lo,
                    "upper_um": hi,
                    "counts": counts.tolist(),
                    "ar_irregular": quantiles(ar, h.IRREGULAR),
                    "area_ratio": [quantiles(area, k) for k in range(len(h.NAMES))],
                }
            )
        rhi = f["S_ice"][:][ok]
        return {
            "file": path.name,
            "classes": h.NAMES,
            "n": int(ok.sum()),
            "bins": rows,
            "RHi_percent_particle_weighted": stats(100 * rhi[np.isfinite(rhi)]),
        }


def layers(path):
    # Mask entire contiguous layers, not just the cold portion of a deep cloud.
    with h5py.File(path) as f:
        if "ScienceData" in f:
            a = f["ScienceData"]
            lat = np.abs(a["latitude"][:])
            ok = (
                (a["quality_status"][:] == 0)
                & (a["convergence_status"][:] == 0)
                & (lat >= 30)
                & (lat <= 60)
            )
            iwc = a["ice_water_content"][:][ok] * 1e6
            z, t, p, q = (
                a[k][:][ok] for k in ("height", "temperature", "pressure", "specific_humidity")
            )
            day = None
        else:
            o, r = f.get("Obs", f), f.get("Retrieved", f)
            lat = np.abs(o["latitude"][:])
            ok = (lat >= 30) & (lat <= 60)
            levels = r["height"][:].astype(float)
            if "convergence_status" in r:
                ok &= r["convergence_status"][:] == 0
                day = o["CALIOP_Day_Night_Flag"][:][ok] == 0
            else:
                # The simplified 03 May 2007 granule stores heights in km.
                # It is summarized separately and never used for the pooled means.
                if not path.name.startswith("2007123"):
                    raise ValueError(f"No quality information for {path.name}")
                day = None
                levels *= 1000
            if not np.allclose(levels, 24900 - 60 * np.arange(433), atol=0.01):
                raise ValueError("Unexpected CCM-CAP vertical grid")
            iwc = r["ice_water_content"][:][ok] * 1e6
            z = np.broadcast_to(np.round(levels), iwc.shape)
            t, p, q = (o[k][:][ok] for k in ("Temperature", "Pressure", "Specific_humidity"))
    ice = (iwc >= 0.01) & (iwc < 1e4)
    row, edge = np.where(np.diff(ice, axis=1, prepend=False, append=False))
    ids, start, stop = row[::2], edge[::2], edge[1::2]
    kept = []
    eps = RD / RV
    for i, a, b in zip(ids, start, stop, strict=True):
        if a == 0 or b == ice.shape[1]:
            continue
        top = (z[i, a - 1] + z[i, a]) / 2
        base = (z[i, b - 1] + z[i, b]) / 2
        if not (300 <= top - base <= 3000 and base >= 6000 and top <= 16000):
            continue
        sl = (i, slice(a, b))
        if not (
            (180 <= t[sl])
            & (t[sl] <= 235.15)
            & (p[sl] > 3000)
            & (p[sl] < 60000)
            & (q[sl] > 0)
            & (q[sl] < 0.01)
        ).all():
            continue
        e = q[sl] * p[sl] / (eps + (1 - eps) * q[sl])
        kept.append(
            [
                (top + base) / 2,
                t[sl].mean() - 273.15,
                p[sl].mean() / 100,
                iwc[sl].mean(),
                (100 * e / saturation_ice(t[sl])).mean(),
                top,
                base,
                top - base,
                day[i] if day is not None else -1,
            ]
        )
    return np.array(kept, dtype=float).reshape(-1, 9)


def summarize_layers(x):
    labels = ["z_m", "T_C", "p_hPa", "IWC_mg_m3", "RHi_percent", "top_m", "base_m", "thickness_m"]
    if len(x) == 0:
        return {"layers": 0}
    out = summarize(dict(zip(labels, x.T[:-1])))
    if x[0, -1] != -1:
        out["day_layers"] = int(x[:, -1].sum())
    return out


def main():
    obs = {}
    manifest = json.loads((DATA / "sources.json").read_text())
    required = [RAW / m["file"] for m in manifest if "entries" not in m]
    required.extend(
        RAW / entry["output"] for m in manifest for entry in m.get("entries", {}).values()
    )
    if not all(path.exists() for path in required):
        raise FileNotFoundError("Missing source file. Run python -m scripts.fetch first.")
    files = sorted(p for p in required if p.parent.name == "colocated_data")
    if len(files) != 5:
        raise ValueError("Expected five EarthCARE underflights")
    for path in files:
        result = verify(path)
        if result:
            obs[path.name.split("_")[2]] = result
    obs["phips"] = phips(RAW / "PHIPS_CIRRUSHL_PbP_cirrus.nc")
    for key, pattern in [("ccm", "*_CCM-CAP_reduced.h5"), ("earthcare", "ECA_EXDB_ACM_CAP*.h5")]:
        per_file = {
            path.name: layers(path) for path in sorted(p for p in required if p.match(pattern))
        }
        if key == "ccm":
            reduced = next(name for name in per_file if name.startswith("2007123"))
            obs["ccm_no_convergence_flag"] = {reduced: summarize_layers(per_file.pop(reduced))}
        obs[key] = {
            "files": {k: summarize_layers(v) for k, v in per_file.items()},
            "all": summarize_layers(np.concatenate(list(per_file.values()))),
        }
    (DATA / "observations.json").write_text(json.dumps(obs, indent=2, allow_nan=False) + "\n")
    for key in ["verify6", "verify2", "ccm", "earthcare"]:
        rows = obs[key]["statistics"] if key.startswith("verify") else obs[key]["all"]
        print(
            key,
            rows["T_C"]["n"],
            {k: round(v["mean"], 3) for k, v in rows.items() if isinstance(v, dict)},
        )
    print("PHIPS", obs["phips"]["n"])


if __name__ == "__main__":
    main()
