"""Reproduce the sensitivity experiment for VERIFY2 at ATLID wavelength."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from cirrus import alignment
from cirrus import habits as h
from cirrus.depth import paired
from cirrus.geometry import Shapes, masses, parameters
from cirrus.importance import draw
from cirrus.lidar import Shot, beam, target
from cirrus.mbs import binary, command, identity, sample
from cirrus.transport import analyse, load, run, save
from scripts.compare_sampling import write_csv

BASE = Shot(case="verify2", seed=650716)
HABITS = (h.PLATE, h.COLUMN, h.HOLLOW, h.COMPACT)


def shaped(kind, shot=BASE):
    """Common sizes, positions, SO(3) proposal and rotations. Vary only the solid."""
    if kind not in HABITS:
        raise ValueError("Unsupported habit")
    s = sample(shot, "beam", mode="fast", sampling="guided")
    row = s.rows
    n = len(row["kind"])
    u, v = np.random.default_rng([shot.seed, 8614]).random((2, n))
    nominal = row["d_um"] / target(shot.case).pop.scale
    # Draw once using the compact-facet mixture. Its uniform part covers all orientations.
    row["kind"].fill(h.COMPACT)
    row["r"], row["q"] = parameters(row["kind"], nominal, u, v, None)
    s.poses = draw(shot, row)
    row["weight"] = (
        beam(shot)["expected"]
        / n
        * row["orientation_weight"]
        * row["size_weight"]
        * row["radial_weight"]
    )
    row["axis_tilt_deg"] = alignment.tilt(s.poses)
    row["kind"].fill(kind)
    row["r"], row["q"] = parameters(row["kind"], nominal, u, v, None)
    return s


def compute(s, d, raw, key, workers=6):
    path = raw / (key + ".npz")
    if path.exists():
        m, y = load(path)
        if (
            m["geometry_sha256"] != s.geometry_hash()
            or m["depth"] != d
            or m["executable_sha256"] != identity(binary())
            or m["args"] != command(binary(), s.shot.laser["nm"], d, 1, s.mode)[1:]
            or Shot(**m["shot"]) != s.shot
            or m["sampling"] != s.sampling
            or m["mode"] != s.mode
        ):
            raise ValueError("Incompatible matrices in " + str(path))
    else:
        m, y = run(s, d, workers, resume=path.with_suffix(".partial"))
        save(path, m, y)
    r, rows = analyse(s, m, y)
    print(
        key, len(y), r["photons_range"][0], r["relative_mc_error"], r["depolarization"], flush=True
    )
    return r, rows, y


ANGLES = [(a, sigma) for sigma in (0.1, 0.5, 1, 2) for a in (0, 0.3, 0.5, 1, 1.5, 2, 3)]


def oriented(angle, sigma):
    """Integrate over the plate stratum. Its size-dependent abundance enters later."""
    s = shaped(h.PLATE, replace(BASE, tilt=angle))
    shot = replace(s.shot, cloud="horizontal", aligned=1.0, sigma=sigma)
    s.shot = shot
    row = s.rows
    n = len(row["kind"])
    source = -np.column_stack([row[k] for k in ("kx", "ky", "kz")])
    s.poses, w, prop, width = alignment.aligned_draw(
        shot, row["d_um"], source, np.random.default_rng([shot.seed, 8261]), True
    )
    row["weight"] = beam(shot)["expected"] / n * row["size_weight"] * row["radial_weight"] * w
    row.update(
        orientation_weight=w,
        proposal=prop,
        proposal_width=width,
        aligned_plate=np.ones(n, dtype=bool),
        axis_tilt_deg=alignment.tilt(s.poses),
    )
    body = np.einsum("nji,nj->ni", s.poses, source)
    for i, axis in enumerate("xyz"):
        row["source_body_" + axis] = body[:, i]
    return s


def probability(pop, d):
    """P(eligible plate | calibrated maximum chord, in micrometres)."""
    nominal = d / pop.scale
    j = np.searchsorted(pop.edges, nominal, side="right")
    p = pop.habit_cdf[j, h.PLATE] - pop.habit_cdf[j, h.PLATE - 1]
    return np.where((d >= alignment.MIN_UM) & (d <= alignment.MAX_UM), p, 0.0)


def eligible_fraction(pop):
    """Integrate the piecewise-constant probabilities exactly in each PSD bin."""
    cuts = np.r_[pop.edges * pop.scale, alignment.MIN_UM, alignment.MAX_UM]
    total = 0.0
    for q, lo, hi in zip(
        np.diff(np.r_[0.0, pop.cdf]),
        1.25 * pop.scale * pop.lo,
        1.25 * pop.scale * pop.hi,
        strict=True,
    ):
        x = np.unique(np.r_[lo, cuts[(cuts > lo) & (cuts < hi)], hi])
        total += q * np.average(probability(pop, (x[1:] + x[:-1]) / 2), weights=np.diff(x))
    return float(total)


def channels(row):
    return np.column_stack((row["co_fraction"], row["cross_fraction"]))


def receiver(sample_at_angle, matrices):
    """Common isotropic ensemble in each ray's polarization frame. Recompute the footprint."""
    return channels(analyse(sample_at_angle, {}, matrices)[1])


def compare(x, ref, gain):
    d = paired(x, ref)
    co, cross = x.sum(axis=0) * gain
    return {
        "photons": float(co + cross),
        "co": float(co),
        "cross": float(cross),
        "delta": d["depolarization"],
        "rse": d["relative_mc_error"],
        "ratio": 1 + d["relative_change"],
        "ratio_se": d["change_se"],
        "delta_diff": d["delta_change"],
        "delta_diff_se": d["delta_change_se"],
    }


def report(raw, out, workers=6):
    pop = target(BASE.case).pop
    sb = sample(BASE, "beam", mode="fast", sampling="guided")
    data = {}

    def calc(s, d, key):
        r, rows, y = compute(s, d, raw, key, workers)
        data[key] = channels(rows)
        return r, y

    depths = (0, 1, 2, 3, 4, 6, 8, 10, 12)
    for d in depths:
        r, y = calc(sb, d, f"base{d}")
        if d == 8:
            base_report, bmat = r, y
        if d == 12:
            bmat12 = y
    gain = base_report["photons_range"][0] / base_report["received_fraction"]
    base = data["base8"]
    result = {
        "case": BASE.case,
        "seed": BASE.seed,
        "laser_nm": BASE.laser["nm"],
        "energy_mJ": BASE.laser["energy_mJ_range"][0],
        "n_m3": pop.n,
        "iwc_mg_m3": pop.iwc * 1e6,
        "temperature_C": pop.air.t - 273.15,
        "expected": beam(BASE)["expected"],
        "length_m": BASE.length,
        "eligible_fraction": eligible_fraction(pop),
        "representatives": len(base),
        "mbs_sha256": identity(binary()),
        "families": base_report["families"],
    }
    result["depth"] = [
        dict(depth=d, **compare(data[f"base{d}"], data["base12"], gain)) for d in depths
    ]
    result["density"] = [
        dict(
            scale=k,
            n_l=k * pop.n / 1e3,
            expected=beam(BASE)["expected"] * k,
            **compare(k * base, base, gain),
        )
        for k in (0.5, 1, 1.1, 2)
    ]
    result["sampling"] = [
        dict(count=k, **compare(base[:k] * (len(base) / k), base[:k] * (len(base) / k), gain))
        for k in (1000, 3000, 6000, 12000)
    ]
    result["shapes"] = []
    result["paths"] = []
    for kind in HABITS:
        name = h.NAMES[kind]
        s = shaped(kind)
        row = s.rows
        mass = masses(Shapes(row["kind"], row["d_um"] * 1.0e-6, row["r"], row["q"]))
        iwc = pop.n * np.mean(mass * row["size_weight"])
        for d in (
            (1, 2, 3, 8, 12)
            if kind in (h.PLATE, h.COLUMN)
            else ((8, 12) if kind == h.HOLLOW else (8,))
        ):
            key = name if d == 8 else f"{name}{d}"
            r, y = calc(s, d, key)
            if kind == h.PLATE and d == 8:
                pmat = y
            if kind == h.PLATE and d == 12:
                pmat12 = y
            if d in (8, 12):
                z = compare(data[key], data[f"base{d}"], gain)
                result["shapes"].append(
                    dict(
                        name=name,
                        depth=d,
                        iwc_mg_m3=iwc * 1e6,
                        photons_fixed_iwc=z["photons"] * pop.iwc / iwc,
                        **z,
                    )
                )
        if kind in (h.PLATE, h.COLUMN):
            for d in (1, 2, 3, 8, 12):
                result["paths"].append(
                    dict(
                        name=name,
                        depth=d,
                        max_internal=d - 1,
                        **compare(data[name if d == 8 else f"{name}{d}"], data[f"{name}12"], gain),
                    )
                )
    result["comparisons"] = [
        dict(test=a, reference=b, **compare(data[a], data[b], gain))
        for a, b in (
            ("column", "plate"),
            ("column", "hollow"),
            ("column12", "plate12"),
            ("column12", "hollow12"),
            ("base3", "base2"),
            ("column3", "column2"),
            ("plate3", "plate2"),
            ("base12", "base8"),
            ("base12", "base10"),
        )
    ]
    result["replacement"] = [
        dict(name=h.NAMES[k], **compare(0.9 * base + 0.1 * data[h.NAMES[k]], base, gain))
        for k in HABITS
    ]
    result["orientation"] = []
    # Conditional integration reduces variance. Keep the non-eligible contributions
    # from the original mixed beam. Replace only eligible plates by an integral
    # over all 12000 sizes weighted by their conditional probability.
    mask = alignment.eligible(sb.rows["kind"], sb.rows["d_um"])
    prob = probability(pop, sb.rows["d_um"])[:, None]
    for depth, grid, ymix, yplate in [
        (8, ANGLES, bmat, pmat),
        (12, [(0, 0.5), (3, 0.5)], bmat12, pmat12),
    ]:
        for angle, sigma in grid:
            aligned = oriented(angle, sigma)
            key = f"al-{angle:g}-{sigma:g}" + ("" if depth == 8 else "-12")
            calc(aligned, depth, key)
            shot = replace(BASE, tilt=angle)
            beam_data = sample(shot, "beam", mode="fast", sampling="guided")
            non = receiver(beam_data, ymix) * (~mask[:, None])
            iso = receiver(shaped(h.PLATE, shot), yplate) * prob
            hor = data[key] * prob
            ref = non + iso
            for f in (0.0, 0.01, 0.10, 1.0):
                sig = non + (1 - f) * iso + f * hor
                result["orientation"].append(
                    dict(
                        depth=depth,
                        tilt=angle,
                        incidence=beam(shot)["incidence_deg"],
                        sigma=sigma,
                        aligned=f,
                        fraction=f * result["eligible_fraction"],
                        plate_photons=float(f * hor.sum() * gain),
                        plate_share=float(f * hor.sum() / sig.sum()),
                        **compare(sig, ref, gain),
                    )
                )
    out.mkdir(exist_ok=True, parents=True)
    result["direct"] = []
    for a in (0, 3):
        shot = replace(BASE, tilt=a, cloud="horizontal")
        s = sample(shot, "beam", mode="fast", sampling="guided")
        r, rows, y = compute(s, 8, raw, f"mixture{a}", workers)
        sig = channels(rows)
        other = sample(replace(BASE, tilt=a), "beam", mode="fast", sampling="guided")
        result["direct"].append(
            dict(
                tilt=a,
                aligned=shot.aligned,
                sigma=shot.sigma,
                plate_share=r["aligned_plates"]["share"],
                **compare(sig, receiver(other, bmat), gain),
            )
        )
        save(out / f"mixture{a}.npz", r["meta"], y)
    (out / "factors.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    rows = [
        dict(experiment=label, **row)
        for label, table in result.items()
        if isinstance(table, list)
        for row in table
    ]
    cols = dict.fromkeys(k for row in rows for k in row)
    write_csv(out / "factors.csv", [cols | row for row in rows])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/factors"))
    parser.add_argument("--raw", type=Path, default=Path(".cirrus-cache/factors"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.raw.mkdir(exist_ok=True, parents=True)
    report(args.raw, args.out, args.workers)


if __name__ == "__main__":
    main()
