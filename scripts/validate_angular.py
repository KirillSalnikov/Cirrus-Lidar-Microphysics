"""Paired repeatability of MBS-fast angular and fixed-backscatter signals."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from cirrus.atlid import Receiver, simulate
from cirrus.column import Column, ColumnConfig
from cirrus.column_optics import MeshSample, OpticsConfig, traced
from cirrus.lidar import ROOT


def evaluate(case, seed, count, workers, cache, grid):
    col = Column(ColumnConfig(vertical="iwc", count=count, seed=seed, case=case, calibrate=True))
    state = col.snapshot()
    opt = OpticsConfig(
        engine="mbs", varied=True, roughness_deg=1.0, depth=10, workers=workers, angular=True
    )
    sample = MeshSample(col, opt)

    def progress(j, done, total):
        if j == 0 and done % 128 == 0:
            print(case, seed, done, total, flush=True)

    ice = traced(state, sample, progress=progress, cache=cache, angular_grid=grid)
    central = col.config.cells // 2
    layer = ice.diagnostics["layers"][central]

    def signal(mode, path_samples=0):
        r = simulate(col, state, ice, opt, Receiver(cone_mode=mode, path_samples=path_samples))
        mie, ray = 1e6 * r["apparent_total_m_inv_sr_inv"][central]
        return dict(
            mie=float(mie),
            ray=float(ray),
            photons=float(r["photons"][central].sum()),
            cross=float(r["photons"][central, 2]),
            observation=(1e6 * r["observed_mie_ray_m_inv_sr_inv"][central]).tolist(),
            tail=r.get("max_cone_tail_probability"),
        )

    trial = {mode: signal(mode) for mode in ("flat", "auto", "coarse", "half_phi")}
    trial["paths"] = signal("auto", Receiver().path_samples)
    trial["flat_paths"] = signal("flat", Receiver().path_samples)
    return dict(
        case=case,
        seed=seed,
        count=count,
        depth=opt.depth,
        geometry=layer["geometry"],
        solver=layer["solver"],
        S_sr=float(ice.alpha[central] / ice.beta[central]),
        grid=ice.diagnostics["cone"],
        **trial,
    )


def summarize(rows, case):
    take = [r for r in rows if r["case"] == case]

    def sample(mode, key):
        return np.array([r[mode][key] for r in take])

    def stat(x):
        return {
            "mean": float(x.mean()),
            "batch_se": float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None,
        }

    a = sample("auto", "mie")
    flat = sample("flat", "mie")
    result = dict(
        batches=len(take),
        mie=stat(a),
        ray=stat(sample("auto", "ray")),
        fixed_mie=stat(flat),
        difference_mie=stat(a - flat),
        observed_mie=take[0]["auto"]["observation"][0],
        observed_ray=take[0]["auto"]["observation"][1],
        photons=stat(sample("auto", "photons")),
        cross=stat(sample("auto", "cross")),
        maximum_tail=float(sample("auto", "tail").max()),
    )
    if all("paths" in r for r in take):
        result["paths"] = dict(
            samples=Receiver().path_samples,
            mie=stat(sample("paths", "mie")),
            ray=stat(sample("paths", "ray")),
            difference_mie=stat(sample("paths", "mie") - a),
            difference_ray=stat(sample("paths", "ray") - sample("auto", "ray")),
            photons=stat(sample("paths", "photons")),
            cross=stat(sample("paths", "cross")),
            maximum_tail=float(sample("paths", "tail").max()),
        )
        if all("flat_paths" in r for r in take):
            fixed = sample("flat_paths", "mie")
            result["paths"].update(
                fixed_mie=stat(fixed),
                angular_effect=stat(sample("paths", "mie") - fixed),
            )
    for mode in ("coarse", "half_phi"):
        difference = sample(mode, "mie") - a
        result[mode] = {
            "paired_mie": stat(difference),
            "max_relative_change": float(np.max(abs(difference / a))),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/column/angular_series.json")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batches", type=int, default=12)
    parser.add_argument("--count", type=int, default=1024)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--full-grid", action="store_true")
    args = parser.parse_args()
    if args.batches < 1:
        parser.error("Choose at least one batch")
    grid = (80, 12) if args.full_grid else (40, 6)
    cases = ("verify2", "verify6")
    cache = ROOT / ".cirrus-cache/column" if args.cache else None
    rows = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for seed in range(42, 42 + args.batches):
        for case in cases:
            row = evaluate(case, seed, args.count, args.workers, cache, grid)
            if rows and row["solver"] != rows[0]["solver"]:
                raise RuntimeError("The solver changed during validation")
            rows.append(row)
            print("done", case, seed, row["auto"]["mie"], row["flat"]["mie"], flush=True)
        result = {
            "rows": rows,
            "units": "Mm^-1 sr^-1",
            "receiver": asdict(Receiver()),
            "moment_modes": ["flat", "auto", "coarse", "half_phi"],
            "summary": {case: summarize(rows, case) for case in cases},
        }
        path = args.out.with_suffix(".tmp")
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        path.replace(args.out)


if __name__ == "__main__":
    main()
