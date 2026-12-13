"""Reproduce the fixed-budget holdout comparison; optional NPZ reuse for interrupted runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from cirrus.importance import SAMPLERS
from cirrus.lidar import Shot
from cirrus.mbs import binary, command, identity, sample
from cirrus.transport import analyse, load, run, save


def record(s, m, raw):
    result, _ = analyse(s, m, raw)
    return {
        "seed": s.shot.seed,
        "sampling": s.sampling,
        "mode": s.mode,
        "count": len(s.indices),
        "depth": m["depth"],
        "seconds": m.get("execution", {}).get("seconds"),
        "photons": result["photons_range"][0],
        "received_fraction": result["received_fraction"],
        "relative_mc_error": result["relative_mc_error"],
        "depolarization": result["depolarization"],
        "depolarization_se": result["depolarization_se"],
        "effective_contributors": result["effective_contributors"],
        "largest_share": result["top"][0]["share"],
        "weight_ratio": result["weight_ratio"],
        "geometry_sha256": s.geometry_hash(),
    }


def summarize(records):
    """Treat the seed, rather than a prefix or an individual matrix, as the unit."""
    measures = {}
    for method in SAMPLERS:
        selected = [r for r in records if r["sampling"] == method]
        n = len(selected)
        photons = np.array([r["photons"] for r in selected])
        if method == "uniform":
            ref = photons
        diff = photons - ref
        spread = photons.std(ddof=1)
        half = t.ppf(0.975, df=n - 1) * diff.std(ddof=1) / np.sqrt(n)
        measures[method] = {
            "runs": n,
            "mean_photons": photons.mean(),
            "sd_photons": spread,
            "empirical_cv": spread / photons.mean(),
            "variance_reduction": ref.var(ddof=1) / spread**2,
            "median_rse": np.median([r["relative_mc_error"] for r in selected]),
            "median_largest_share": np.median([r["largest_share"] for r in selected]),
            "mean_weight_ratio": np.mean([r["weight_ratio"] for r in selected]),
            "mean_depolarization": np.mean([r["depolarization"] for r in selected]),
            "sd_depolarization": np.std([r["depolarization"] for r in selected], ddof=1),
            "median_seconds": np.median([r["seconds"] for r in selected]),
            "mean_difference": diff.mean(),
            "paired_95pct_interval": [diff.mean() - half, diff.mean() + half],
        }
    return measures


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Report directory")
    parser.add_argument(
        "--raw", type=Path, help="Optional directory of reusable per-seed NPZ files"
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--runs", type=int, default=32)
    parser.add_argument("--count", type=int, default=6000)
    args = parser.parse_args()
    if args.runs < 2 or args.count < 2:
        parser.error("Use at least two runs and two crystals")
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    exe = binary()
    seeds = list(range(201, 201 + args.runs))
    for seed in seeds:
        for method in SAMPLERS:
            s = sample(Shot(seed=seed), "beam", mode="fast", count=args.count, sampling=method)
            path = args.raw / method / f"{seed}.npz" if args.raw else None
            if path and path.is_file():
                m, raw = load(path)
                if (
                    m["geometry_sha256"] != s.geometry_hash()
                    or Shot(**m["shot"]) != s.shot
                    or m.get("sampling", "uniform") != method
                    or m["scope"] != "beam"
                    or m["args"] != command(exe, s.shot.laser["nm"], 8, 1, s.mode)[1:]
                    or m["executable_sha256"] != identity(exe)
                ):
                    raise ValueError(f"Incompatible reference {path}")
            else:
                m, raw = run(s, 8, workers=args.workers)
                if path:
                    save(path, m, raw)
            records.append(record(s, m, raw))
        print(f"Seed {seed} completed", flush=True)
    write_csv(args.out / "validation.csv", records)
    summary = {
        "seeds": seeds,
        "N": args.count,
        "case": "verify6",
        "device": "atlid",
        "depth": 8,
        "mode": "fast",
        "solver_sha256": identity(exe),
        "metrics": summarize(records),
    }
    (args.out / "validation.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
