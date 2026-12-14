"""Nonlinear averaging of the growth law over collocated aircraft records.

Hold the flight's ice quadrature fixed. Each row is an independent sealed
parcel, with no transfer of particles or gas between the different records.
Use the same phase step and coupled saturation limiter as in the main solver.
"""

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from cirrus.air import LS, RD, saturation_ice
from cirrus.column import Column, ColumnConfig
from cirrus.column_air import CP, SOURCES, humidity, mixing_ratio
from cirrus.lidar import ROOT
from scripts.column_data import build


def forcing(records, source):
    i = int(np.flatnonzero(records["level_m"] == 0)[0])
    fields = records["fields"]
    prefix = "" if source == "xmet" else "faam_"
    rh = {"xmet": "pair_rhi", "faam_q": "pair_q_rhi", "faam_e": "pair_e_rhi", "legacy": "pair_rhi"}
    return tuple(fields[k][:, i] for k in (prefix + "temperature", prefix + "pressure", rh[source]))


def independent_parcels(cfg, t, p, rhi):
    """Vectorize the ice/vapour operator without any vertical flux.

    Column's leading dimension indexes unrelated observations here. Only
    the local phase step is used. Compute both budgets per parcel so opposing
    numerical errors could never cancel in an average.
    """
    if cfg.boundary != "closed" or not len(t) == len(p) == len(rhi):
        raise ValueError("Expected matched closed parcels")
    c = Column(replace(cfg, cells=len(t), dz_m=2.0, uniform=True))
    e = rhi * saturation_ice(t)
    rho = (p - e) / (RD * t)
    rv = mixing_ratio(e, p)
    pi = (p / 1e5) ** (RD / CP)
    c.air = replace(c.air, t=t, p=p, rho=rho, rv=rv, pi=pi)
    c.vapor = rv * rho
    c.theta = t / pi
    mass0 = c.ice.sum(axis=1)
    vapor0 = c.vapor.copy()
    while c.time < cfg.duration_s:
        dt = min(cfg.dt_s, cfg.duration_s - c.time)
        c._phase(dt)
        c.time += dt
    dm = c.ice.sum(axis=1) - mass0
    values = dict(
        ice_change_pct=100 * dm / mass0,
        final_rhi_pct=100 * humidity(c.temperature, p, c.vapor / rho),
        heating_k=c.temperature - t,
        water_residual_kg_m3=dm + c.vapor - vapor0,
        heat_residual_j_m3=CP * rho * (c.temperature - t) - LS * dm,
    )
    if (
        np.max(abs(values["water_residual_kg_m3"])) > 1e-16
        or np.max(abs(values["heat_residual_j_m3"])) > 1e-8
        or np.any((rhi - 1) * dm < -1e-20)
        or not all(np.isfinite(v).all() for v in values.values())
    ):
        raise ArithmeticError("Parcel budget or flux direction mismatch")
    return values


def run(cfg, records):
    t, p, r = forcing(records, cfg.source)
    # Keep batches small enough to fit intermediate BEM arrays in memory.
    chunks = []
    for i in range(0, len(t), 32):
        sl = slice(i, i + 32)
        chunks.append(independent_parcels(cfg, t[sl], p[sl], r[sl]))
    return dict(
        temperature_k=t,
        pressure_pa=p,
        first_rhi_pct=100 * r,
        **{k: np.concatenate([chunk[k] for chunk in chunks]) for k in chunks[0]},
    )


def summary(cfg, values):
    one = Column(cfg)
    initial = one.snapshot().ice[0]
    change = 100 * (one.advance(cfg.duration_s).ice[0] / initial - 1.0)
    a = values["ice_change_pct"]
    return dict(
        records=len(a),
        source=cfg.source,
        ice_start_mg_m3=float(initial * 1e6),
        mean_profile_change_pct=float(change),
        mean_change_pct=float(a.mean()),
        difference_pp=float(a.mean() - change),
        p25_p50_p75_pct=np.percentile(a, [25, 50, 75]).tolist(),
        sublimation=int(np.count_nonzero(a < 0)),
        growth=int(np.count_nonzero(a > 0)),
        max_abs_water_residual_kg_m3=float(np.max(abs(values["water_residual_kg_m3"]))),
        max_abs_heat_residual_j_m3=float(np.max(abs(values["heat_residual_j_m3"]))),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/column")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    records = {}
    profiles = build(records=records)
    study = dict(
        sha256=profiles["sha256"],
        source=profiles["source"],
        license=profiles["license"],
        count=1024,
        seed=42,
        dt_s=2.0,
        duration_s=120.0,
    )
    path = args.out / "humidity_records.csv"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        heading = True
        for case in ("verify2", "verify6"):
            data = records[case]
            study[case] = []
            for source in SOURCES:
                cfg = ColumnConfig(
                    case=case,
                    source=source,
                    cells=1,
                    count=study["count"],
                    seed=study["seed"],
                    calibrate=True,
                    boundary="closed",
                    dt_s=study["dt_s"],
                    duration_s=study["duration_s"],
                )
                values = run(cfg, data)
                if heading:
                    writer.writerow(["case", "source", "record", "profile_id", "status", *values])
                    heading = False
                for i, row in enumerate(zip(*values.values(), strict=True)):
                    writer.writerow(
                        [case, source, i, data["profile_id"][i], data["status"][i], *row]
                    )
                result = summary(cfg, values)
                study[case].append(result)
                print(
                    case,
                    source,
                    result["mean_profile_change_pct"],
                    result["mean_change_pct"],
                    flush=True,
                )
    tmp.replace(path)
    (args.out / "humidity.json").write_text(json.dumps(study, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
