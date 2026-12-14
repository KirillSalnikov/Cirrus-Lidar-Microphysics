"""Reproduce the 3-D controls using paired physical samples and independent seeds.

Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m scripts.check_spatial.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from cirrus.column import ColumnConfig
from cirrus.column_air import profile
from cirrus.lidar import ROOT
from cirrus.parcel_flow import wrap
from cirrus.parcel_model import Parcel, ParcelConfig, count_dispersion
from cirrus.parcel_optics import diagnose
from cirrus.spacing import patch_neighbors, poisson_mean, uniform_mean

CASES = ("verify2", "verify6")
SCENARIOS = {
    "clustered": {},
    "uniform": {"cluster": 0.0},
    "still": {"epsilon": 0.0},
}
METRICS = (
    "nearest0_mm",
    "nearest1_mm",
    "dispersion0",
    "dispersion1",
    "growth_ng",
    "beam0_Mm_inv_sr_inv",
    "beam1_Mm_inv_sr_inv",
    "scan_cv0",
    "scan_cv1",
    "atlid0",
    "atlid1",
)


def properties(frame, end):
    d, _ = frame.distances()
    x = wrap(frame.p.x, frame.L)
    optics = diagnose(frame).summary
    return {
        f"nearest{end}_mm": float(d.mean() * 1e3),
        f"dispersion{end}": count_dispersion(x, frame.L),
        f"beam{end}_Mm_inv_sr_inv": optics["probe_return_m_inv_sr_inv"] * 1e6,
        f"scan_cv{end}": optics["scan_cv"],
        f"atlid{end}": optics["atlid_cube_photons"],
        f"beta{end}_Mm_inv_sr_inv": optics["beta_m_inv_sr_inv"] * 1e6,
    }


def run(job):
    label, cfg = job
    parcel = Parcel(cfg)
    a, b = parcel.states()
    if a.n0 < 2 or len(b.p.ids) < 2:
        raise ArithmeticError("Недостаточно кристаллов для проверки")
    balance = b.balance()
    assert balance["water_relative"] < 1.0e-11 and balance["heat_relative"] < 1.0e-11
    assert a.n0 == len(b.p.ids) + len(b.events)
    return dict(
        case=cfg.case,
        scenario=label,
        seed=cfg.seed,
        flow_seed=cfg.flow_seed,
        count=a.n0,
        events=len(b.events),
        steps=b.steps,
        expected=parcel.meta["expected_count"],
        reference_mm=1e3 * uniform_mean(a.n0, a.L),
        mass0_ng=float(a.ice0 * 1e12),
        growth_ng=balance["ice_change_kg"] * 1e12,
        rhi_std_pct=float(100 * np.std(b.gas.scalars(b.y)[2])),
        water_relative=balance["water_relative"],
        heat_relative=balance["heat_relative"],
        **properties(a, 0),
        **properties(b, 1),
    )


def static(job):
    case, seed = job
    nb = patch_neighbors(case, seed)
    return dict(
        case=case,
        seed=seed,
        count=len(nb["id"]),
        outside=nb["index"].count(-1),
        full_mm=nb["mean_mm"],
        truncated_mm=float(np.mean(nb["inside_only_mm"])),
        poisson_mm=nb["poisson_mean_mm"],
        least_gap_mm=min(nb["gap_lower_mm"]),
    )


def series(values):
    a = np.asarray(values, dtype=float)
    mean = float(a.mean())
    sd = float(a.std(ddof=1))
    half = float(student.ppf(0.975, len(a) - 1) * sd / np.sqrt(len(a)))
    return dict(
        mean=mean,
        sd=sd,
        mean_ci95=[mean - half, mean + half],
        q10_median_q90=np.quantile(a, [0.1, 0.5, 0.9]).tolist(),
    )


def statistics(rows):
    by_key = {key: [e for e in rows if e["scenario"] == key] for key in SCENARIOS}
    out = {
        key: {metric: series([r[metric] for r in items]) for metric in METRICS}
        for key, items in by_key.items()
    }
    for key in ["uniform", "still"]:
        pairs = list(zip(by_key["clustered"], by_key[key], strict=True))
        for a, b in pairs:
            assert (
                a["seed"] == b["seed"]
                and a["count"] == b["count"]
                and a["mass0_ng"] == b["mass0_ng"]
            )
            assert a["beta0_Mm_inv_sr_inv"] == b["beta0_Mm_inv_sr_inv"]
            if key == "still":
                assert a["nearest0_mm"] == b["nearest0_mm"]
        out["paired_minus_" + key] = {
            metric: series([a[metric] - b[metric] for a, b in pairs]) for metric in METRICS
        }
    out["uniform_check_mm"] = series(
        [e["nearest0_mm"] - e["reference_mm"] for e in by_key["uniform"]]
    )
    out["count"] = series([e["count"] for e in by_key["uniform"]])
    out["water_worst"] = max(e["water_relative"] for e in rows)
    out["heat_worst"] = max(e["heat_relative"] for e in rows)
    out["events"] = sum(e["events"] for e in rows)
    return out


def column(case):
    values = []
    for mode in ("moments", "iwc", "constant"):
        c = ColumnConfig(case=case, vertical=mode)
        pr = profile(c)
        for i, z in enumerate(pr.z - pr.obs["altitude_m"]):
            values.append(
                dict(
                    profile=mode,
                    z_m=float(z),
                    n_l=float(pr.n[i] / 1e3),
                    size_factor=float(pr.size_factor[i]),
                    poisson_mm=1e3 * poisson_mean(pr.n[i]),
                )
            )
    return values


def controls(baseline):
    for g in [8, 12, 16, 24, 32]:
        yield f"grid_{g}", replace(baseline, grid=g)
        if g in [8, 16, 32]:
            yield f"raw_{g}", replace(baseline, grid=g, correct_self=False)
    for k in (2, 1, 0.5):
        yield f"dt_{k:g}ms", replace(baseline, dt_s=k * 0.001)
    for key in ("mixed", "grid"):
        yield key, replace(baseline, coupling=key)
    for key, values in SCENARIOS.items():
        if key != "clustered":
            yield key, replace(baseline, **values)
    for key, kwargs in {
        "no_growth": dict(growth="off"),
        "subsaturated": dict(
            rhi_pct=80.0, duration_s=3.0, width_m=0.10, concentration_l=800.0, grid=12
        ),
        "variable_rhi": dict(rhi_rms_pct=4.0, cluster=1.5, duration_s=2.0),
    }.items():
        yield key, replace(baseline, **kwargs)


def export(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def study(output, count, jobs):
    output.mkdir(exist_ok=True, parents=True)
    seeds = list(range(42, 42 + count))
    config = ParcelConfig(frames=2)
    result = {
        "samples": count,
        "seeds": seeds,
        "cases": {},
        "baseline": asdict(config),
        "scenarios": SCENARIOS,
    }
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        stat = list(pool.map(static, [(case, seed) for case in CASES for seed in seeds]))
        export(output / "static.csv", stat)
        print("Проверены пробы с внешними соседями", len(stat), flush=True)
        scenarios = [s for case in CASES for s in controls(replace(config, case=case))]
        tests = list(pool.map(run, scenarios))
        export(output / "convergence.csv", tests)
        print("Проверены сетка, шаг и обмен паром", len(tests), flush=True)
        ensemble = []
        all_jobs = [
            (label, replace(config, case=case, seed=seed, flow_seed=seed, **kw))
            for seed in seeds
            for case in CASES
            for label, kw in SCENARIOS.items()
        ]
        for row in pool.map(run, all_jobs):
            ensemble.append(row)
            if len(ensemble) % 12 == 0:
                print("Трёхмерные пробы", len(ensemble), "/", len(all_jobs), flush=True)
        export(output / "ensemble.csv", ensemble)
    for case in CASES:
        fixed = [v for v in stat if v["case"] == case]
        rows = [v for v in ensemble if v["case"] == case]
        check = statistics(rows)
        check["column"] = column(case)
        check["static"] = {
            metric: series([r[metric] for r in fixed])
            for metric in ("full_mm", "truncated_mm", "outside", "least_gap_mm")
        }
        check["static"]["poisson_mm"] = fixed[0]["poisson_mm"]
        check["static"]["example"] = fixed[0]
        check["tests"] = {v["scenario"]: v for v in tests if v["case"] == case}
        check["settings"] = {key: asdict(c) for key, c in controls(replace(config, case=case))}
        result["cases"][case] = check
    (output / "checks.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    print(output / "checks.json", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Сравнить трёхмерные расчёты на одних и тех же кристаллах"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "results/parcel")
    parser.add_argument("--runs", type=int, default=128)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.runs < 2 or not 1 <= args.jobs <= 16:
        parser.error("Нужно от двух выборок и от одного до 16 процессов.")
    study(args.out, args.runs, args.jobs)


if __name__ == "__main__":
    main()
