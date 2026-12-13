"""Reproduce the observed PSD and three gamma comparisons for the same ATLID beam."""

import argparse
from pathlib import Path

from cirrus.mbs import sample
from cirrus.scatter import EXAMPLE_SHOT, GAMMA_SHOTS
from cirrus.transport import analyse, save
from scripts.compare_sampling import write_csv
from scripts.regions import solve


def run_series(raw, out, workers):
    raw.mkdir(exist_ok=True, parents=True)
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for shot in (EXAMPLE_SHOT, *GAMMA_SHOTS):
        key = "base12" if shot.median_um is None else f"gamma-{shot.median_um:g}-{shot.gamma_k:g}"
        s = sample(shot, "beam", mode="fast", sampling="guided")
        meta, y = solve(s, 12, raw / (key + ".npz"), workers)
        r, _ = analyse(s, meta, y)
        b = r["beam"]
        p = b["spectrum"]
        if shot.median_um is not None:
            save(out / (key + ".npz"), meta, y)
        rows.append(
            dict(
                scenario=key,
                case=shot.case,
                seed=shot.seed,
                depth=12,
                count=len(y),
                **{k: v for k, v in p.items() if not isinstance(v, list)},
                max_sampled_um=float(s.rows["d_um"].max()),
                optical_depth=b["optical_depth"],
                photons=r["photons_range"][0],
                rse=r["relative_mc_error"],
                delta=r["depolarization"],
                photons_after_segment_extinction=r["segment_single_scattering"]["photons_range"][0],
            )
        )
        print(
            key,
            rows[-1]["photons"],
            rows[-1]["photons_after_segment_extinction"],
            p["iwc_mg_m3"],
            flush=True,
        )
    write_csv(out / "spectra.csv", rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/spectra"))
    parser.add_argument("--raw", type=Path, default=Path(".cirrus-cache/spectra"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run_series(args.raw, args.out, args.workers)
