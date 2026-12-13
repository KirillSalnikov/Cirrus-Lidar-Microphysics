"""Convergence of independent spatial samples in isotropic VERIFY2 ice."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from cirrus.lidar import EDGE, Shot, beam, section, target
from cirrus.mbs import Sample, binary, command, identity, sample
from cirrus.transport import analyse, load, polar, run, save
from scripts.compare_sampling import write_csv

BASE = Shot(case="verify2", u=0.0, v=0.0, cloud="isotropic")
CHUNK = 8


def regions(count):
    """Choose one interior cube per distinct tile, prior to seeing any signal."""
    box = target(BASE.case)
    seen = set()
    ids = []
    for seed in range(730001, 750001):
        tile = int(np.random.default_rng([seed, 8192]).integers(box.tiles))
        if tile in seen:
            continue
        seen.add(tile)
        ids.append(seed)
        if len(ids) == count:
            return ids
    raise ValueError("Too many tiles")


def cubes(seeds, angle, scan=0.0):
    """Combine exact particles on the two-endpoint MBS angular grid used for beams."""
    chunks = []
    for seed in seeds:
        shot = replace(BASE, seed=seed, tilt=angle, scan=scan)
        meta, rows, poses = section(shot)
        if not (rows["in_core"] & rows["in_fov"] & rows["plane_ok"]).all():
            raise ValueError("Incomplete observation")
        chunks.append((meta, rows, poses))
    rows = {k: np.concatenate([chunk[1][k] for chunk in chunks]) for k in chunks[0][1]}
    rows["weight"] = np.ones(len(rows["id"]))
    # scope=beam uses the supplied shapes and rotations with grid 0,180.
    # No statistical representatives or rescaling of particle counts in this branch.
    s = Sample(
        replace(BASE, seed=seeds[0], tilt=angle, scan=scan),
        "beam",
        rows,
        np.arange(len(rows["id"])),
        np.concatenate([chunk[2] for chunk in chunks]),
        mode="fast",
        sampling="uniform",
    )
    return s, [c[0] for c in chunks]


def solve(s, depth, path, workers):
    if path.exists():
        m, y = load(path)
        if (
            m["geometry_sha256"] != s.geometry_hash()
            or m["depth"] != depth
            or m["executable_sha256"] != identity(binary())
            or m["args"] != command(binary(), s.shot.laser["nm"], depth, 1, "fast")[1:]
            or Shot(**m["shot"]) != s.shot
            or m["sampling"] != s.sampling
            or m["mode"] != s.mode
        ):
            raise ValueError("Incompatible matrices in " + str(path))
    else:
        m, y = run(s, depth, workers, resume=path.with_suffix(".partial"))
        save(path, m, y)
        path.with_suffix(".partial").unlink(missing_ok=True)
    return m, y


def spatial(raw, depth, angle, count, workers, scan=0.0):
    ids = regions(count)
    data = []
    for start in range(0, count, CHUNK):
        seeds = ids[start : start + CHUNK]
        s, meta = cubes(seeds, angle, scan)
        path = raw / f"cubes-{depth}-{angle:g}-{seeds[0]}-{len(seeds)}.npz"
        if scan:
            path = path.with_name(path.stem + f"-scan{scan:g}.npz")
        _, y = solve(s, depth, path, workers)
        values = polar(y[:, -1]) * 1.0e-12 / EDGE**3
        offsets = np.r_[0, np.cumsum([x["count"] for x in meta])]
        for j, seed in enumerate(seeds):
            group = values[offsets[j] : offsets[j + 1]]
            co, cross = group.sum(axis=0)
            x, y_center, z = meta[j]["center_m"]
            peak = int(group.sum(axis=1).argmax())
            particle = int(s.rows["id"][offsets[j] + peak])
            data.append(
                {
                    "seed": seed,
                    "tile": meta[j]["tile"],
                    "x_m": x,
                    "y_m": y_center,
                    "z_m": z,
                    "depth": depth,
                    "tilt": angle,
                    "scan": scan,
                    "count": len(group),
                    "co": co,
                    "cross": cross,
                    "largest_particle": group.sum(axis=1).max(),
                    "peak_id": particle,
                    "peak_idx": peak,
                }
            )
        print(path.stem, len(data), np.mean([r["co"] + r["cross"] for r in data]), flush=True)
    return data


def beams(raw, depth, count, workers, n=1000):
    """Independent importance samples of the beam expectation, not measured cubes."""
    data = []
    for seed in range(830001, 830001 + count):
        shot = replace(BASE, seed=seed, tilt=3)
        s = sample(shot, "beam", mode="fast", count=n, sampling="guided")
        path = raw / f"beam-{depth}-{seed}-{n}.npz"
        m, y = solve(s, depth, path, workers)
        values = (
            polar(y[:, -1]) * s.rows["weight"][s.indices, None] * 1e-12 / beam(shot)["volume_m3"]
        )
        co, cross = values.sum(axis=0)
        r, _ = analyse(s, m, y)
        data.append(
            {
                "seed": seed,
                "depth": depth,
                "tilt": shot.tilt,
                "count": n,
                "co": co,
                "cross": cross,
                "largest_particle": values.sum(axis=1).max(),
                "photons": r["photons_range"][0],
                "received_delta": r["depolarization"],
                "rse": r["relative_mc_error"],
            }
        )
        print(path.stem, len(data), np.mean([r["photons"] for r in data]), flush=True)
    return data


def metrics(rows):
    """Regional means of co+cross and ratio of their sums. One cube is one unit."""
    n = len(rows)
    co, cross = np.array([[r["co"], r["cross"]] for r in rows]).T
    total = co + cross
    beta = total.mean()
    delta = cross.sum() / co.sum()

    def se(x):
        return float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else None

    return {
        "observations": n,
        "particles": sum(r["count"] for r in rows),
        "beta": beta,
        "delta": delta,
        "beta_se": se(total),
        "relative_se": se(total) / beta if n > 1 else None,
        "delta_se": se(cross - delta * co) / co.mean() if n > 1 else None,
        "max_region_share": total.max() / total.sum(),
        "max_particle_share": max(r["largest_particle"] for r in rows) / total.sum(),
        "effective_regions": total.sum() ** 2 / np.sum(total**2),
    }


def bootstrap(rows, reps=20000):
    """Resample whole observations (not the particles), retaining both channels."""
    co, cross = np.array([[r["co"], r["cross"]] for r in rows]).T
    rng = np.random.default_rng(74471)
    draw = rng.integers(len(rows), size=(reps, len(rows)))
    a = co[draw].mean(axis=1)
    b = cross[draw].mean(axis=1)

    def interval(x):
        return np.quantile(x, [0.025, 0.975]).tolist()

    result = {"beta_95": interval(a + b), "delta_95": interval(b / a), "replicates": reps}
    if "photons" in rows[0]:
        p = np.array([r["photons"] for r in rows])
        result.update(
            photons=p.mean(),
            photons_se=p.std(ddof=1) / np.sqrt(len(p)),
            photons_95=interval(p[draw].mean(axis=1)),
        )
    return result


def compare_pairs(low, high):
    from cirrus.depth import paired

    def array(rows):
        return np.array([[r["co"], r["cross"]] for r in rows])

    if [(r["tile"], r["seed"], r["count"]) for r in low] != [
        (r["tile"], r["seed"], r["count"]) for r in high
    ]:
        raise ValueError("Depths require the same regions")
    q = paired(array(high), array(low))
    return {k: q[k] for k in ("relative_change", "change_se", "delta_change", "delta_change_se")}


def results(groups):
    series = {}
    table = []
    for group, rows in groups.items():
        stats = [metrics(rows[:n]) for n in range(1, len(rows) + 1)]
        for row in stats:
            table.append(dict(group=group, depth=rows[0]["depth"], **row))
        series[group] = dict(points=rows, stats=stats, **bootstrap(rows))
    return series, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/regions"))
    parser.add_argument("--raw", type=Path, default=Path(".cirrus-cache/regions"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.raw.mkdir(exist_ok=True, parents=True)
    args.out.mkdir(exist_ok=True, parents=True)
    a = spatial(args.raw, 12, 3, 128, args.workers)
    b = spatial(args.raw, 10, 3, 128, args.workers)
    c = beams(args.raw, 12, 32, args.workers)
    d = spatial(args.raw, 12, 3, 128, args.workers, scan=5)
    groups, stats = results({"cubes12": a, "cubes10": b, "beam12": c, "scan12": d})
    report = {
        "groups": groups,
        "depth": compare_pairs(b, a),
        "scan": compare_pairs(a, d),
        "scan_beam": beam(replace(BASE, scan=5)),
        "edge_m": EDGE,
        "solver": identity(binary()),
        "case": BASE.case,
        "beam": beam(BASE),
        "width_m": target(BASE.case).width,
    }
    (args.out / "regions.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    write_csv(args.out / "regions.csv", a + b + d)
    write_csv(args.out / "beams.csv", c)
    write_csv(args.out / "convergence.csv", stats)


if __name__ == "__main__":
    main()
