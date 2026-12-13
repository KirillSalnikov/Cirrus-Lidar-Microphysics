"""Estimate changes between trace limits on independently seeded ATLID beams."""

import argparse
import json
from pathlib import Path

import numpy as np

from cirrus.depth import paired, settings, summarize
from cirrus.lidar import Shot
from cirrus.mbs import DEPTHS, binary, command, identity, sample
from cirrus.transport import load, run, save
from scripts.compare_sampling import write_csv


def run_series(out, raw=None, runs=16, count=1000, workers=6):
    """Treat a whole realization as one pair when estimating the error across seeds."""
    if runs < 2 or count < 2:
        raise ValueError("At least two independent beams and two representatives are required")
    out.mkdir(exist_ok=True, parents=True)
    records = []
    exe = binary()
    totals = {d: [] for d in DEPTHS}
    seeds = list(range(201, 201 + runs))
    for seed in seeds:
        s = sample(Shot(seed=seed), "beam", mode="fast", count=count, sampling="guided")
        data = {}
        for d in DEPTHS:
            path = raw / f"fast-{seed}-{count}-{d}.npz" if raw else None
            if path and path.is_file():
                meta, y = load(path)
                if (
                    meta["executable_sha256"] != identity(exe)
                    or meta["args"] != command(exe, s.shot.laser["nm"], d, 1, s.mode)[1:]
                ):
                    raise ValueError(f"Incompatible solver data at {path}")
            else:
                meta, y = run(s, d, workers)
                if path:
                    save(path, meta, y)
            data[d] = (meta, y)
        report, channels = summarize(s, data)
        for row in report["rows"]:
            d = row["depth"]
            co, cross = channels[d].sum(axis=0)
            totals[d].append([co, cross])
            records.append(
                {
                    "seed": seed,
                    "count": count,
                    "co": co,
                    "cross": cross,
                    "geometry_sha256": s.geometry_hash(),
                    **row,
                }
            )
        print(seed, flush=True)
    write_csv(out / "depth-validation.csv", records)
    summary = {}
    for d in DEPTHS:
        # Divide by runs to get an average layer return rather than a sum of pulses.
        stats = paired(np.asarray(totals[d]) / runs, np.asarray(totals[DEPTHS[-1]]) / runs)
        subset = [r for r in records if r["depth"] == d]
        summary[d] = {
            "mean_photons": np.mean([r["photons_min"] for r in subset]),
            "ratio_of_means_minus_one": stats["relative_change"],
            "paired_se": stats["change_se"],
            "depolarization": stats["depolarization"],
            "depolarization_change": stats["delta_change"],
            "depolarization_change_se": stats["delta_change_se"],
            "passed_5pct": sum(r["depth_gate"] <= 0.05 for r in subset),
        }
    config = {
        "settings": settings(s, identity(exe)),
        "mode": "fast",
        "sampling": "guided",
        "case": "verify6",
        "device": "atlid",
        "count": count,
        "seeds": seeds,
        "solver_sha256": identity(exe),
        "depths": summary,
    }
    (out / "depth-validation.json").write_text(json.dumps(config, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw", type=Path, help="Directory to save and reuse per-depth NPZ files")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--runs", type=int, default=16)
    parser.add_argument("--count", type=int, default=1000)
    run_series(**vars(parser.parse_args()))
