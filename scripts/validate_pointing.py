"""Isolate the pointing dependence of the single-scattering coefficients.

At every tilt use precisely the same isotropic population. Replace a fraction
of the eligible plates by the same weighted plates in near-horizontal poses.
The two subpopulations are integrated separately to avoid random thinning.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from cirrus.alignment import eligible
from cirrus.column import Column, ColumnConfig
from cirrus.column_optics import MeshSample, OpticsConfig, traced
from cirrus.lidar import ROOT, Shot

CASES = ("verify2", "verify6")
TILTS = (0, 1, 3, 5)
FRACTION = Shot().aligned
WIDTH = Shot().sigma
KEYS = ("alpha_km_inv", "beta_Mm_inv_sr_inv", "cross_Mm_inv_sr_inv")


def coefficients(ice):
    return np.array([ice.alpha[0] * 1e3, ice.beta[0] * 1e6, ice.beta_cross[0] * 1e6])


def mixed(total, plates, horizontal, fraction):
    """Replace only the selected fraction. All arguments are *extensive* moments."""
    if not 0 <= fraction <= 1:
        raise ValueError("The aligned fraction must be in [0,1]")
    return total + fraction * (horizontal - plates)


def evaluate(case, seed, workers, cache):
    column = Column(ColumnConfig(case=case, seed=seed, count=1024, cells=1, calibrate=True))
    state = column.snapshot()
    cfg = OpticsConfig(engine="mbs", varied=True, roughness_deg=1, depth=10, workers=workers)
    baseline = MeshSample(column, cfg)
    iso = traced(state, baseline, cache=cache)
    reference = iso.diagnostics["layers"][0]
    group = eligible(state.shapes.kind, state.shapes.d * 1e6)
    subset = replace(state, number=np.where(group, state.number, 0.0))
    plates = traced(subset, baseline, cache=cache)
    original, part = coefficients(iso), coefficients(plates)
    if np.any(part > original) or not np.any(group):
        raise ArithmeticError("Invalid subset of isolated plates")
    share = subset.number.sum() / state.number.sum()
    rows = []
    for tilt in (None, *TILTS):
        if tilt is None:
            geometry = None
            value = original
        else:
            optics = replace(cfg, tilt_deg=tilt, aligned=1.0, sigma_deg=WIDTH)
            aligned = MeshSample(column, optics)
            np.testing.assert_array_equal(aligned.rows["aligned_plate"], group[0])
            sample = traced(subset, aligned, cache=cache)
            info = sample.diagnostics["layers"][0]
            if info["solver"] != reference["solver"] or info["count"] != int(group.sum()):
                raise RuntimeError("The paired geometry or solver changed")
            geometry = info["geometry"]
            value = mixed(original, part, coefficients(sample), FRACTION)
        rows.append(
            dict(
                case=case,
                seed=seed,
                tilt_deg=tilt,
                aligned_fraction=FRACTION if tilt is not None else 0.0,
                eligible_fraction=float(share),
                eligible_count=int(group.sum()),
                geometry=reference["geometry"],
                solver=reference["solver"],
                plate_geometry=geometry,
                **dict(zip(KEYS, value.tolist(), strict=True)),
            )
        )
    return rows


def summarize(rows, case, tilt):
    sample = [v for v in rows if v["case"] == case and v["tilt_deg"] == tilt]
    iso = {v["seed"]: v for v in rows if v["case"] == case and v["tilt_deg"] is None}
    alpha, beta, cross = (np.array([v[k] for v in sample]) for k in KEYS)
    reference = np.array([iso[v["seed"]][KEYS[1]] for v in sample])

    def ratio(key, x, y):
        value = x.mean() / y.mean()
        difference = (x - value * y) / y.mean()
        se = difference.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else None
        return {key: float(value), key + "_se": float(se) if se is not None else None}

    return dict(
        case=case,
        tilt_deg=tilt,
        batches=len(sample),
        aligned_fraction=sample[0]["aligned_fraction"],
        aligned_of_all=float(
            np.mean([v["aligned_fraction"] * v["eligible_fraction"] for v in sample])
        ),
        alpha_km_inv=float(alpha.mean()),
        beta_Mm_inv_sr_inv=float(beta.mean()),
        **ratio("beta_ratio", beta, reference),
        **ratio("S_sr", 1e3 * alpha, beta),
        **ratio("delta", cross, beta - cross),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/column/pointing.json")
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batches", type=int, default=12)
    args = parser.parse_args()
    if args.batches < 1:
        parser.error("Choose at least one batch")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cache = ROOT / ".cirrus-cache/column" if args.cache else None
    rows = []
    for seed in range(42, 42 + args.batches):
        for case in CASES:
            batch = evaluate(case, seed, args.workers, cache)
            if rows and rows[0]["solver"] != batch[0]["solver"]:
                raise RuntimeError("The solver changed during validation")
            rows.extend(batch)
            print(case, seed, [round(v[KEYS[1]], 4) for v in batch], flush=True)
        result = dict(
            count=1024,
            depth=10,
            roughness_deg=1,
            sigma_deg=WIDTH,
            rows=rows,
            summary=[summarize(rows, case, t) for case in CASES for t in (None, *TILTS)],
        )
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        tmp.replace(args.out)


if __name__ == "__main__":
    main()
