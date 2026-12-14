"""Reproduce the two height profiles from the four colocated VERIFY files.

Source: Hogan et al. (2026), https://doi.org/10.5281/zenodo.22043988, CC BY 4.0.
Heights here are offsets from each individual aircraft observation. No stacking
of absolute altitudes or different aircraft records before the interpolation.
"""

import argparse
import json

import h5py
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.io import netcdf_file

from cirrus.air import RD, RV, saturation_ice
from cirrus.sampling import observations
from scripts.fetch import DATA, RAW, checked, earthcare


def variability(dz, mask, fields, forward):
    """Matched-record quartiles. No independence or Gaussian assumption."""
    i0 = int(np.flatnonzero(dz == 0)[0])
    levels = abs(dz) <= 500
    alpha, beta = fields["alpha_m_inv"], fields["beta_m_inv_sr_inv"]
    ratio = np.divide(alpha, beta, out=np.full_like(alpha, np.nan), where=beta > 0)
    series = {
        "iwc_mg_m3": fields["ice_kg_m3"] * 1e6,
        "alpha_km_inv": alpha * 1e3,
        "beta_Mm_inv_sr_inv": beta * 1e6,
        "s_sr": ratio,
        "mie_Mm_inv_sr_inv": fields["mie_m_inv_sr_inv"] * 1e6,
        "ray_Mm_inv_sr_inv": fields["ray_m_inv_sr_inv"] * 1e6,
    }
    stats = {}
    for key, values in series.items():
        x = values[mask][:, levels]
        stats[key] = {
            k: v.tolist()
            for k, v in zip(
                ("p25", "p50", "p75"), np.nanpercentile(x, [25, 50, 75], axis=0), strict=True
            )
        }
        stats[key]["n"] = np.isfinite(x).sum(axis=0).tolist()
    rh = {}
    for key, source in (("xmet", "pair_rhi"), ("faam_q", "pair_q_rhi"), ("faam_e", "pair_e_rhi")):
        x = 100 * fields[source][mask, i0]
        rh[key] = dict(
            mean=float(x.mean()),
            p25=float(np.percentile(x, 25)),
            p50=float(np.percentile(x, 50)),
            p75=float(np.percentile(x, 75)),
            below_100=int((x < 100).sum()),
        )
    predicted = {
        name: values[mask][:, levels].mean(axis=0).tolist() for name, values in forward.items()
    }
    return dict(
        level_m=dz[levels].tolist(),
        records=int(mask.sum()),
        humidity_pct=rh,
        properties=stats,
        acm_forward=predicted,
    )


def extract(case, statistics=None, records=None):
    flight = observations()[case]
    path = RAW / "colocated_data" / flight["file"]
    with netcdf_file(path, mmap=False) as g:

        def read(k):
            return g.variables[k][:].astype(float)

        z = read("ac_altitude")
        lat = read("ec_latitude")
        ta = read("ac_temperature") + 273.15
        pa = read("ac_pressure")
        speed = read("ac_vertical_air_velocity")
        counts = read("ac_oap_size_distribution")
        mid = np.round(read("particle_size") * 1e6, 3)
        size = np.round(read("bin_width") * 1e6, 3)
        keep = mid - size / 2 >= 15
        iwc_flight = read("ec_acmcap_ice_water_content")
        # Retain the aircraft estimates separately. Nevzorov measures total
        # condensed water and is not used as an ice-only calibration target.
        masses = {
            "acm": iwc_flight,
            "oap": read("ac_oap_ice_water_content"),
            "oap_ge100": read("ac_oap_ice_water_content_no_small"),
            "nevzorov_twc": read("ac_nevzorov_total_water_content"),
        }
        np.testing.assert_allclose(
            masses["oap"].mean() * 1e6, flight["statistics"]["IWC_OAP_mg_m3"]["mean"]
        )
        # Negative Nevzorov readings are possible near the noise floor.
        # Retain them in the comparison to avoid truncating the mean.
        if not all(
            np.isfinite(v).all() and (key == "nevzorov_twc" or (v >= 0).all())
            for key, v in masses.items()
        ):
            raise ValueError("Incomplete aircraft water measurements")
        n = counts[:, keep].sum(axis=1)
    if len(z) != flight["statistics"]["z_m"]["n"] or (counts < 0).any():
        raise ValueError("Unexpected flight selection")
    frame = path.stem.split("_")[-1]
    (file,) = RAW.glob(f"ECA_EXDB_ACM_CAP*_{frame}.h5")
    # Use one and the same set of matched observations at all column heights.
    dz = np.r_[np.arange(-500, 501, 25), np.arange(600, 4501, 100)]
    i0 = int(np.flatnonzero(dz == 0)[0])
    with h5py.File(file) as h:
        x = h["ScienceData"]
        dy = np.abs(x["latitude"][:][:, None] - lat)
        p = dy.argmin(axis=0)
        if dy.min(axis=0).max() > 0.01:
            raise ValueError("Latitude mismatch")
        heights = x["height"][:][p].astype(float)
        if not (np.diff(heights) < 0).all():
            raise ValueError("Non-monotone X-MET column")
        status = x["quality_status"][:][p]
        if not np.isin(status, [0, 1]).all():
            raise ValueError("Quality selection changed")
        # These are per-profile flags. Count an EarthCARE profile only once
        # even if it is paired with several aircraft records.
        used = {
            channel: x[f"ATLID_backscatter_{channel}_assimilation_status"][:][p] == 0
            for channel in ("mie", "rayleigh")
        }

        def raw(key):
            values = x[key][:][p].astype(float)
            values[np.abs(values) > 1e20] = np.nan
            return values

        def interp(values):
            return np.stack(
                [
                    np.interp(alt + dz, levels[::-1], row[::-1], left=np.nan, right=np.nan)
                    for alt, levels, row in zip(z, heights, values, strict=True)
                ]
            )

        ice = raw("ice_extinction")
        ber = raw("ice_lidar_bscat_extinction_ratio")
        # A missing BER in ice-free air is harmless. Do not mask positive ice.
        beta = ice * np.where(ice == 0, 0, ber)
        # Neither secondary constituent is always retrieved. Include only
        # available extinction, and expose its coverage separately.
        aerosol, liquid = raw("aerosol_extinction"), raw("liquid_extinction")
        other = np.nan_to_num(aerosol) + np.nan_to_num(liquid)
        # Measured apparent (attenuated) returns. Preserve negative noise.
        met = {k: interp(raw(k)) for k in ("temperature", "pressure", "specific_humidity")}
        tau = -cumulative_trapezoid(ice + other, heights, axis=1, initial=0)
        obs = {
            "ice_kg_m3": interp(raw("ice_water_content")),
            "alpha_m_inv": interp(ice),
            "beta_m_inv_sr_inv": interp(beta),
            "other_m_inv": interp(other),
            "aerosol_coverage": interp(np.isfinite(aerosol).astype(float)),
            "liquid_coverage": interp(np.isfinite(liquid).astype(float)),
            "tau_particles_above": interp(tau),
            "tau_ice_above": interp(-cumulative_trapezoid(ice, heights, axis=1, initial=0)),
            "mie_m_inv_sr_inv": interp(raw("ATLID_backscatter_mie")),
            "ray_m_inv_sr_inv": interp(raw("ATLID_backscatter_rayleigh")),
        }
        # Forward-modelled signals are independent of our receiver calculation.
        # They belong to the comparison data, never to the ice or attenuation.
        forward = {
            "mie_m_inv_sr_inv": interp(raw("ATLID_backscatter_mie_forward")),
            "ray_m_inv_sr_inv": interp(raw("ATLID_backscatter_rayleigh_forward")),
        }
    t, pr, q = met.values()
    e = pr * q / (RD / RV + (1 - RD / RV) * q)
    ratio = pa[:, None] / pr[:, i0, None]
    tf = t + (ta[:, None] - t[:, i0, None])
    rh = e / saturation_ice(t)
    rh_q = e * ratio / saturation_ice(tf)
    rh_e = e / saturation_ice(tf)
    np.testing.assert_allclose(
        rh[:, i0].mean() * 100, flight["statistics"]["XMET_RHi_percent"]["mean"]
    )
    np.testing.assert_allclose(n.mean(), flight["statistics"]["N_m3"]["mean"])
    fields = {
        **met,
        "faam_temperature": tf,
        "faam_pressure": pr * ratio,
        "pair_rhi": rh,
        "pair_q_rhi": rh_q,
        "pair_e_rhi": rh_e,
        **obs,
    }
    if not all(np.isfinite(v).all() for v in fields.values()):
        raise ValueError(
            "Incomplete fields: "
            + str(
                {
                    k: int((~np.isfinite(v)).sum())
                    for k, v in fields.items()
                    if not np.isfinite(v).all()
                }
            )
        )

    def summary(mask):
        psd = counts[mask].mean(axis=0)
        use = keep & (psd > 0)
        return dict(
            records=int(mask.sum()),
            profiles=len(np.unique(p[mask])),
            psd={
                "low_um": (mid - size / 2)[use].tolist(),
                "high_um": (mid + size / 2)[use].tolist(),
                "counts_m3": psd[use].tolist(),
            },
            iwc_flight_mg_m3=float(iwc_flight[mask].mean() * 1e6),
            altitude_m=float(z[mask].mean()),
            wind_m_s=float(speed[mask].mean()),
            n_m3=float(n[mask].mean()),
            level_m=dz.tolist(),
            **{k: v[mask].mean(axis=0).tolist() for k, v in fields.items()},
        )

    if records is not None:
        records[case] = dict(
            fields=fields,
            forward=forward,
            level_m=dz,
            status=status,
            profile_id=p,
            altitude_m=z,
            n_m3=n,
        )
    if statistics is not None:
        statistics[case] = {}
        for name, mask in (("all", status <= 1), ("converged", status == 0)):
            stats = variability(dz, mask, fields, forward)
            stats["assimilated_profiles"] = {
                channel: len(np.unique(p[mask & success])) for channel, success in used.items()
            }
            stats["aircraft_mass_mg_m3"] = {
                key: {
                    "mean": float(values[mask].mean() * 1e6),
                    "negative": int(np.count_nonzero(values[mask] < 0)),
                    **dict(
                        zip(
                            ("p25", "p50", "p75"),
                            np.percentile(values[mask] * 1e6, [25, 50, 75]).tolist(),
                            strict=True,
                        )
                    ),
                }
                for key, values in masses.items()
            }
            statistics[case][name] = stats
    return {
        "all": summary(status <= 1),
        "converged": summary(status == 0),
        "pair_below_saturation": {
            k: int((v[:, i0] < 1).sum())
            for k, v in (("xmet", rh), ("faam_q", rh_q), ("faam_e", rh_e))
        },
    }


def build(fetch=False, statistics=None, *, records=None):
    source = next(m for m in json.loads((DATA / "sources.json").read_text()) if "entries" in m)
    chosen = {k: v for k, v in source["entries"].items() if "verify2" in k or "verify6" in k}
    if fetch:
        earthcare({**source, "entries": chosen})
    entries = list(chosen.values())
    if len(entries) != 4 or not all(
        checked(RAW / e["output"], e["sha256"], "sha256") for e in entries
    ):
        raise ValueError(
            "Fetch the four VERIFY2/6 files using python -m scripts.column_data --fetch"
        )
    result = {
        "source": source["doi"],
        "license": "CC BY 4.0",
        "sha256": [e["sha256"] for e in entries],
    }
    if statistics is not None:
        statistics.update(result)
    result.update({case: extract(case, statistics, records) for case in ("verify2", "verify6")})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true", help="Fetch just the four matched files")
    stats = {}
    result = build(p.parse_args().fetch, stats)
    (DATA / "columns.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    (DATA / "column_stats.json").write_text(json.dumps(stats, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
