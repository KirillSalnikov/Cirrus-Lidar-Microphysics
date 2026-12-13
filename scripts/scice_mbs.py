"""Estimate isotropic bulk optics for the same fixed 12k crystals at three wavelengths."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from cirrus.lidar import ROOT, Shot, beam
from cirrus.mbs import binary, identity, sample
from cirrus.scatter import EXAMPLE_SHOT, GAMMA_SHOTS, reference
from cirrus.transport import isotropic_optics, load, run, save


def measure(s, meta, y):
    return {
        **isotropic_optics(s.rows, y[:, -1]),
        "ri": meta["refractive_index"],
        "solver": meta["executable_sha256"],
        "geometry": s.geometry_hash(),
        "count": len(y),
    }


def generate(raw, workers):
    raw.mkdir(exist_ok=True, parents=True)
    target = ROOT / "results/scice/mbs.json"
    target.parent.mkdir(exist_ok=True, parents=True)
    all_cases = {}
    for shot in [*GAMMA_SHOTS, EXAMPLE_SHOT, Shot()]:
        name = shot.case if shot.median_um is None else f"gamma-{shot.median_um:g}-{shot.gamma_k:g}"
        s = sample(shot, "beam", mode="fast", sampling="guided")
        meta, y = reference(s, 12)
        spectrum = beam(shot)["spectrum"]
        row = {
            "case": shot.case,
            "seed": shot.seed,
            "median": spectrum["median_um"],
            "k": shot.gamma_k if shot.median_um else None,
            "iwc": spectrum["iwc_mg_m3"],
            "alpha": 1000 * spectrum["ext_m_1"],
            "n": spectrum["number_m3"],
            "obs": {"355": measure(s, meta, y)},
        }
        print(name, 355, row["obs"]["355"], flush=True)
        for channel, nm in enumerate([532, 1064]):
            # Only MBS material and wavelength are changed. Do not generate a
            # second population, change illumination or apply detector factors.
            paired = replace(s, shot=replace(shot, device="caliop", channel=channel))
            assert paired.shot.laser["nm"] == nm
            path = raw / f"{name}-{nm}.npz"
            if path.exists():
                meta, y = load(path)
                if (
                    meta["geometry_sha256"] != s.geometry_hash()
                    or meta["executable_sha256"] != identity(binary())
                    or meta["depth"] != 12
                    or Shot(**meta["shot"]) != paired.shot
                ):
                    raise ValueError("Incompatible spectral run")
            else:
                meta, y = run(paired, 12, workers, resume=path.with_suffix(".partial.npz"))
                save(path, meta, y)
                path.with_suffix(".partial.npz").unlink(missing_ok=True)
            row["obs"][str(nm)] = measure(s, meta, y)
            print(name, nm, row["obs"][str(nm)], flush=True)
        all_cases[name] = row
        target.with_suffix(".partial").write_text(json.dumps(all_cases, allow_nan=False, indent=2))
    target.with_suffix(".partial").replace(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path(".cirrus-cache/scice"))
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    generate(args.raw, args.workers)
