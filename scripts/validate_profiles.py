"""Check the light path with prescribed ACM-CAP extinction and backscatter.

No MBS-fast and no fitted optical coefficient. Run both a mean sounding and
the collection of individual matched soundings through the same receiver.
"""

from copy import copy
from dataclasses import replace
import json

import numpy as np

from cirrus.air import G, RD
from cirrus.atlid import (
    Receiver,
    simulate,
    rayleigh_tau,
    molecular_lidar_ratio,
    overlap,
    LASER,
    INST,
    EARTH_M,
)
from cirrus.column import Column, ColumnConfig
from cirrus.column_optics import Optics, OpticsConfig
from cirrus.lidar import ROOT
from scripts.column_data import build


def prescribed(column, state, obs, area, receiver=Receiver()):
    """Only total Mie and Rayleigh intensities are used in this control.

    The constant linear polarization fraction cancels when both analysers
    are summed, since the forward matrix is the identity here. Use exactly
    the five layer averages sampled at the flight level and +/-100, 200 m.
    """
    col = copy(column)
    levels = obs["level_m"]
    z = (np.arange(column.config.cells) - (column.config.cells - 1) / 2) * column.air.dz

    def interp(key):
        return np.interp(z, levels, obs[key])

    col.air = replace(column.air, obs=obs, reference={"other_m_inv": interp("other_m_inv")})
    snapshot = replace(state, t=interp("temperature"), p=interp("pressure"))
    alpha = interp("alpha_m_inv")
    beta = interp("beta_m_inv_sr_inv")
    optics = Optics(alpha, beta, np.zeros_like(beta), beta[:, None], np.full_like(alpha, area), {})
    r = simulate(col, snapshot, optics, OpticsConfig(), receiver)
    return 1e6 * r["apparent_total_m_inv_sr_inv"][len(z) // 2]


def signals(x):
    return {"mie": float(x[0]), "ray": float(x[1])}


def upper_molecular(records, take):
    """Pointwise control above each flight without local particle extinction.

    Absence of reported extinction is not a guarantee of pristine air.
    Preserve any measured optical depth of particles on the path above.
    """
    a = records["fields"]
    h = records["level_m"]
    valid = (
        take[:, None]
        & (h >= 3500)
        & (h <= 4500)
        & (a["alpha_m_inv"] == 0)
        & (a["other_m_inv"] == 0)
        & (a["tau_ice_above"] == 0)
    )
    altitude = records["altitude_m"][:, None] + h
    radius = EARTH_M + altitude
    rs = EARTH_M + INST["orbit_km"] * 1e3
    cosine = np.sqrt(1 - (rs / radius * np.sin(np.deg2rad(OpticsConfig().tilt_deg))) ** 2)
    settings = Receiver()
    w = np.tan(settings.divergence_urad * 0.5e-6) * np.sqrt(-2 / np.log1p(-LASER["ee"]))
    accepted = overlap(np.tan(settings.fov_urad * 0.5e-6), w)
    alpha = rayleigh_tau(a["pressure"]) * G / (RD * a["temperature"])
    tau = (rayleigh_tau(a["pressure"]) + a["tau_particles_above"]) / cosine
    factor = accepted * 1e6 * alpha * np.exp(-2 * tau)
    obs = 1e6 * a["ray_m_inv_sr_inv"]
    direct = 1e6 * records["forward"]["ray_m_inv_sr_inv"]

    def report(mask):
        observed = float(obs[mask].mean())

        def channel(cabannes):
            value = factor[mask] / molecular_lidar_ratio(cabannes)
            return dict(
                mean=float(value.mean()),
                relative_bias=float(value.mean() / observed - 1),
                rmse=float(np.sqrt(np.mean((value - obs[mask]) ** 2))),
            )

        return dict(
            points=int(mask.sum()),
            observed=observed,
            acm_forward=float(direct[mask].mean()),
            ideal=channel(False),
            cabannes=channel(True),
            aerosol_coverage=float(a["aerosol_coverage"][mask].mean()),
            liquid_coverage=float(a["liquid_coverage"][mask].mean()),
            tau_above=float(a["tau_particles_above"][mask].mean()),
        )

    return dict(reference=report(valid), upper_half=report(valid & (h >= 4000)))


def paired(case, records, profile, selection):
    """Treat repeated aircraft records as matched observations, not independent samples."""
    levels = records["level_m"]
    idx = np.flatnonzero(levels == 0)[0]
    take = records["status"] <= (0 if selection == "converged" else 1)
    column = Column(ColumnConfig(case=case, count=16, selection=selection))
    state = column.snapshot()
    # Hold the reference area fixed across the mean and all single profiles.
    # This avoids dividing by a zero count in short aircraft samples.
    area = profile["alpha_m_inv"][idx] / (2 * profile["n_m3"])

    def channels(values):
        return 1e6 * np.stack(
            [values[name][take, idx] for name in ("mie_m_inv_sr_inv", "ray_m_inv_sr_inv")], axis=1
        )

    observed = channels(records["fields"])
    forward = channels(records["forward"])
    predicted, moments = [], []
    quick = Receiver(path_samples=0)
    for j, i in enumerate(np.flatnonzero(take)):
        if j % 100 == 0:
            print(case, selection, j, int(take.sum()), flush=True)
        obs = {name: values[i] for name, values in records["fields"].items()}
        obs.update(level_m=levels, altitude_m=records["altitude_m"][i])
        predicted.append(prescribed(column, state, obs, area))
        moments.append(prescribed(column, state, obs, area, quick))
    predicted = np.asarray(predicted)
    avg = prescribed(column, state, profile, area)
    radii = {
        str(r): signals(prescribed(column, state, profile, area, Receiver(halo_um=r)))
        for r in (20, 40, 80)
    }
    if not np.isfinite(predicted).all() or np.any(predicted < 0):
        raise ArithmeticError("Нефизический приём на одном из профилей")
    return dict(
        records=len(predicted),
        profiles=len(np.unique(records["profile_id"][take])),
        equivalent_radius_um=float(np.sqrt(area / np.pi) * 1e6),
        observed=signals(observed.mean(axis=0)),
        acm_forward=signals(forward.mean(axis=0)),
        mean_profile=signals(avg),
        individual_profiles=signals(predicted.mean(axis=0)),
        path_samples=Receiver().path_samples,
        mean_profile_moments=signals(prescribed(column, state, profile, area, quick)),
        individual_profiles_moments=signals(np.mean(moments, axis=0)),
        mean_profile_single=signals(prescribed(column, state, profile, area, Receiver(orders=1))),
        averaging_relative_change=signals(predicted.mean(axis=0) / avg - 1),
        bias_individual_profiles=signals((predicted - observed).mean(axis=0)),
        rmse_individual_profiles=signals(np.sqrt(((predicted - observed) ** 2).mean(axis=0))),
        rmse_acm_forward=signals(np.sqrt(((forward - observed) ** 2).mean(axis=0))),
        sensitivity_to_halo_um=radii,
        upper_molecular=upper_molecular(records, take),
    )


def main():
    records = {}
    profiles = build(records=records)
    results = {"units": "Mm^-1 sr^-1", "sha256": profiles["sha256"], "source": profiles["source"]}
    for case in ("verify2", "verify6"):
        results[case] = {}
        for selection in ("all", "converged"):
            row = paired(case, records[case], profiles[case][selection], selection)
            results[case][selection] = row
            print(case, selection, row["mean_profile"], row["individual_profiles"], flush=True)
    target = ROOT / "results/column/profiles.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
