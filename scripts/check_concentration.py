"""Sensitivity of the full ATLID return to N(z), N at flight and mass calibration.

The same stratified size/habit draws are used in each pair. The upper path,
receiver and random sequence of the multiple scattering calculation are fixed.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np

from cirrus.column_air import columns
from cirrus.evolution import Experiment, calculate
from cirrus.lidar import ROOT
from scripts.check_spatial import CASES, export, series

MODES = {
    # Vertical closure, factor on measured N, scale diameters to maintain flight IWC
    "moments": ("moments", 1.0, True),
    "iwc": ("iwc", 1.0, True),
    "constant": ("constant", 1.0, True),
    "half": ("moments", 0.5, True),
    "double": ("moments", 2.0, True),
    "raw": ("moments", 1.0, False),
    "raw_half": ("moments", 0.5, False),
    "raw_double": ("moments", 2.0, False),
}


def configuration(case, mode, seed):
    vertical, factor, calibrate = MODES[mode]
    obs = columns()[case]["all"]
    new = factor * obs["n_m3"] * 0.001 if factor != 1.0 else None
    initial = Experiment(frames=2)
    cfg = replace(
        initial.column,
        case=case,
        seed=seed,
        count=1024,
        vertical=vertical,
        calibrate=calibrate,
        concentration_l=new,
    )
    return replace(initial, column=cfg)


def run(args):
    case, mode, seed = args
    cfg = configuration(case, mode, seed)
    data = calculate(cfg)
    row = dict(case=case, mode=mode, seed=seed, diameter_scale=data["diameter_scale"])
    for frame in data["frames"]:
        balance = frame["balance"]
        assert abs(balance["water_residual_kg_m2"]) < 1.0e-11
        t = str(int(frame["time_s"]))
        r = frame["receiver"]
        i = len(frame["z_m"]) // 2
        j = int(np.argmin(abs(np.asarray(r["levels_m"]) - frame["z_m"][i])))
        assert abs(r["levels_m"][j] - frame["z_m"][i]) < 1.0e-6
        mie, ray = np.array(r["apparent_total_m_inv_sr_inv"][j]) * 1.0e6
        row.update(
            {
                name + "_" + t: float(value)
                for name, value in {
                    "n_l": frame["n_m3"][i] * 0.001,
                    "diameter_um": frame["d_mean_um"][i],
                    "iwc_mg_m3": frame["iwc_mg_m3"][i],
                    "neighbor_mm": frame["poisson_neighbor_mm"][i],
                    "ext_km_inv": frame["alpha_km_inv"][i],
                    "beta_Mm_inv_sr_inv": frame["beta_km_inv_sr_inv"][i] * 1.0e3,
                    "tau_column": sum(frame["alpha_km_inv"]) * cfg.column.dz_m * 0.001,
                    "mie_Mm_inv_sr_inv": mie,
                    "ray_Mm_inv_sr_inv": ray,
                    "mean_mie_Mm_inv_sr_inv": np.mean(r["apparent_total_m_inv_sr_inv"], axis=0)[0]
                    * 1.0e6,
                }.items()
            }
        )
    return row


def summarize(rows):
    by_mode = {k: [r for r in rows if r["mode"] == k] for k in MODES}
    result = {}
    for mode, group in by_mode.items():
        ref = "moments" if MODES[mode][2] else "raw"
        reference = by_mode[ref]
        assert [x["seed"] for x in group] == [x["seed"] for x in reference]
        keys = list(group[0])[3:]

        def field(which, key):
            return np.array([x[key] for x in which])

        result[mode] = dict(
            reference=ref,
            stats={k: series(field(group, k)) for k in keys},
            paired_change_pct={
                k: series(100 * (field(group, k) / field(reference, k) - 1)) for k in keys
            }
            if mode != ref
            else {},
        )
    return result


def study(out, runs, jobs):
    out.mkdir(exist_ok=True, parents=True)
    seeds = list(range(42, 42 + runs))
    tasks = [(case, mode, seed) for case in CASES for seed in seeds for mode in MODES]
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, row in enumerate(pool.map(run, tasks), 1):
            rows.append(row)
            if i % 16 == 0:
                print(i, "/", len(tasks), flush=True)
    export(out / "profiles.csv", rows)
    summary = dict(
        seeds=seeds,
        settings={c: {m: asdict(configuration(c, m, seeds[0])) for m in MODES} for c in CASES},
        cases={c: summarize([r for r in rows if r["case"] == c]) for c in CASES},
    )
    file = out / "profiles.json"
    file.write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    print(file, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/parcel")
    parser.add_argument("--runs", type=int, default=24)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.runs < 2 or args.jobs < 1:
        parser.error("Нужно от двух выборок и от одного процесса")
    study(args.out, args.runs, args.jobs)


if __name__ == "__main__":
    main()
