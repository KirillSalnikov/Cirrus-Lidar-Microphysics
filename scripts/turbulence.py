"""Paired wind realizations on the same initial ATLID populations."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from cirrus.habits import PLATE
from cirrus.lidar import ROOT, section
from cirrus.matrix_cache import MatrixCache
from cirrus.mbs import identity, sample
from cirrus.scatter import (
    EPSILONS,
    EXAMPLE_SHOT,
    FLOW_DIR,
    FLOW_SHOTS,
    FLOW_TRIALS,
    TRANSFER_SHOTS,
    reference,
)
from cirrus.transport import analyse, run
from scripts.compare_sampling import write_csv


def summarize(s, meta, y):
    r, row = analyse(s, meta, y)
    shot = s.shot
    mask = (row["kind"] == PLATE) & row["rotating"]
    wi = row["weight"]
    share = wi[row["aligned_plate"]].sum() / wi[mask].sum()
    c = row["co_after_extinction"] + row["cross_after_extinction"]
    _, patch, _ = section(shot)
    return {
        "epsilon": shot.epsilon,
        "flow_seed": shot.flow_seed,
        "tilt_deg": shot.pointing,
        "size": len(y),
        "count_plate_patch": int((patch["rotating"] & (patch["kind"] == PLATE)).sum()),
        "aligned_patch": int(patch["aligned_plate"].sum()),
        "aligned_plate_fraction": float(share),
        "aligned_return_share": float(c[row["aligned_plate"]].sum() / c.sum()),
        "raw": r["photons_range"][0],
        "single": r["segment_single_scattering"]["photons_range"][0],
        "single_rse": float(np.std(c, ddof=1) * np.sqrt(len(c)) / c.sum()),
        "largest_share": float(c.max() / c.sum()),
        "multi_flat": r["multiple_scattering"]["photons_range"][0],
        "depolarization": r["depolarization"],
        "computed": meta["execution"]["computed"],
        "geometry": s.geometry_hash(),
    }


def solve_series(cache, workers, out=FLOW_DIR):
    out.mkdir(exist_ok=True, parents=True)
    records = []
    for tilt in (0, None):
        base = replace(EXAMPLE_SHOT, cloud="dynamic", tilt=tilt)
        b = sample(base, "beam", mode="fast", sampling="guided")
        m0, y0 = reference(b, 12)
        records.append(summarize(b, m0, y0))
        src = ROOT / "results/transfer" / (TRANSFER_SHOTS[base] + ".npz")
        base_hash = identity(src)
        MatrixCache(cache, b, m0).store(y0)
        for i in range(FLOW_TRIALS):
            for eps in EPSILONS:
                shot = replace(base, epsilon=eps, flow_seed=i)
                s = sample(shot, "beam", mode="fast", sampling="guided")
                path = out / (FLOW_SHOTS[shot] + ".npz")
                stored = reference(s, 12) if path.is_file() and out == FLOW_DIR else None
                if stored is None:
                    m, y = run(s, 12, workers, cache=cache)
                    changed = np.flatnonzero(np.any(s.poses != b.poses, axis=(1, 2)))
                    still = np.setdiff1d(s.indices, changed)
                    if not np.array_equal(y[still], y0[still]):
                        raise ValueError("Stationary matrices changed")
                    with path.with_suffix(".partial").open("wb") as f:
                        np.savez_compressed(
                            f,
                            meta=json.dumps(m),
                            base_hash=base_hash,
                            ids=changed,
                            matrix=y[changed],
                        )
                    path.with_suffix(".partial").replace(path)
                else:
                    m, y = stored
                result = summarize(s, m, y)
                records.append(result)
                print(
                    shot.pointing,
                    i,
                    eps,
                    round(result["single"], 3),
                    round(result["single_rse"], 3),
                    result["computed"],
                    flush=True,
                )
    write_csv(out / "experiments.csv", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path(".cirrus-cache/flow"))
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    solve_series(args.cache, args.workers)
