"""Reproduce the rotating and multiple-scattering cases with local MBS-fast."""

import argparse
from pathlib import Path

from cirrus.mbs import sample
from cirrus.scatter import TRANSFER_SHOTS
from cirrus.transport import analyse, save
from scripts.compare_sampling import write_csv
from scripts.regions import solve


def run_series(raw, out, workers):
    raw.mkdir(exist_ok=True, parents=True)
    out.mkdir(exist_ok=True, parents=True)
    records = []
    for shot, name in TRANSFER_SHOTS.items():
        s = sample(shot, "beam", mode="fast", sampling="guided")
        meta, y = solve(s, 12, raw / (name + ".npz"), workers)
        r, _ = analyse(s, meta, y)
        save(out / (name + ".npz"), meta, y)
        m = r["multiple_scattering"]
        records.append(
            dict(
                scenario=name,
                tilt_deg=shot.pointing,
                cloud=shot.cloud,
                rotation_s=shot.rotation_s if shot.cloud == "dynamic" else 0,
                shear_s_1=shot.shear,
                length_m=shot.length,
                median_um=r["beam"]["spectrum"]["median_um"],
                gamma_k=r["beam"]["spectrum"]["gamma_k"],
                tau=r["beam"]["optical_depth"],
                raw_photons=r["photons_range"][0],
                raw_rse=r["relative_mc_error"],
                **{"order_" + str(v["order"]): v["photons_range"][0] for v in m["orders"]},
                total=m["photons_range"][0],
                extra=m["extra_photons_range"][0],
                multiple_share=m["multiple_share"],
                tail_bound=m["tail_photons_bound"][0],
            )
        )
        print(
            name,
            records[-1]["raw_photons"],
            records[-1]["order_1"],
            records[-1]["total"],
            records[-1]["multiple_share"],
            flush=True,
        )
    write_csv(out / "transfer.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/transfer"))
    parser.add_argument("--raw", type=Path, default=Path(".cirrus-cache/transfer"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run_series(args.raw, args.out, args.workers)
