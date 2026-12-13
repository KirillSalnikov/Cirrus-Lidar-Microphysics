"""Measure incremental MBS-fast work on the guided ATLID beam using a clean cache."""

import argparse
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from cirrus.lidar import Shot
from cirrus.mbs import sample
from cirrus.scatter import reference
from cirrus.transport import run
from scripts.compare_sampling import record, write_csv


def benchmark(folder, workers):
    rows = []
    total = 0.0
    prev = 0
    for n in (1000, 3000, 6000, 12000):
        start = perf_counter()
        s = sample(Shot(), "beam", mode="fast", count=n, sampling="guided")
        meta, raw = run(s, 8, workers, cache=folder, engine="worker")
        item = record(s, meta, raw)
        elapsed = perf_counter() - start
        total += elapsed
        saved = reference(s, 8)
        if saved is not None:
            np.testing.assert_array_equal(raw, saved[1])
        info = meta["execution"]
        if info["reused"] != prev or info["computed"] != n - prev:
            raise RuntimeError("Incorrect prefix reuse")
        item.update(
            workers=workers,
            computed=info["computed"],
            reused=prev,
            elapsed=elapsed,
            total_elapsed=total,
            compared_to_reference=saved is not None,
        )
        print(n, elapsed, total, prev, flush=True)
        rows.append(item)
        prev = n
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as cache:
        write_csv(args.out, benchmark(Path(cache), args.workers))
