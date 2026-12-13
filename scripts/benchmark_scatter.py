"""Recompute the original ATLID test case; compare uncached CLI and batch paths."""

import argparse
import json
from pathlib import Path

import numpy as np

from cirrus.lidar import N_MACRO, Shot
from cirrus.mbs import sample
from cirrus.scatter import REFERENCES
from cirrus.transport import analyse, load, run, save


def metrics(s, meta, matrix, baseline):
    now, rows = analyse(s, meta, matrix)
    ref, old = analyse(s, meta, baseline)
    db = matrix[:, -1] - baseline[:, -1]
    total = rows["co_fraction"] + rows["cross_fraction"]
    original = old["co_fraction"] + old["cross_fraction"]
    return dict(
        scope=s.scope,
        mode=s.mode,
        engine=meta["engine"],
        count=len(matrix),
        **meta["execution"],
        geometry_sha256=meta["geometry_sha256"],
        solver_sha256=meta["executable_sha256"],
        worker_sha256=meta["worker_sha256"],
        args=meta["args"],
        equal=bool(np.array_equal(matrix, baseline)),
        back_matrix_relative_l1=float(np.abs(db).sum() / np.abs(baseline[:, -1]).sum()),
        signal_relative_l1=float(np.abs(total - original).sum() / original.sum()),
        received_fraction=now["received_fraction"],
        depolarization=now["depolarization"],
        expected_photons=now["photons_range"][0],
        signal_change=now["received_fraction"] / ref["received_fraction"] - 1,
        relative_mc_error=now["relative_mc_error"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--count", type=int, default=N_MACRO)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--matrices", type=Path, help="Also retain each run as NPZ")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results = []

    def progress(n, total):
        if n > 0 and n % 2000 == 0:
            print(n, total, flush=True)

    for scope in ("patch", "beam"):
        _, ref = load(REFERENCES / (scope + ".npz"))
        for engine, mode in [("cli", "full"), ("worker", "full"), ("worker", "fast")]:
            s = sample(Shot(), scope, mode=mode, count=args.count if scope == "beam" else N_MACRO)
            print(scope, engine, mode, flush=True)
            meta, matrices = run(s, 8, args.workers, progress, engine=engine)
            if args.matrices:
                save(args.matrices / f"{scope}-{engine}-{mode}.npz", meta, matrices)
            rec = metrics(s, meta, matrices, ref[: len(matrices)])
            print(rec["seconds"], rec["equal"], rec["signal_change"], flush=True)
            results.append(rec)
            args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
