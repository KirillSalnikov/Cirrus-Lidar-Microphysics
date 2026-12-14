"""Paired optical experiment at flight level. Never rescale beta to ACM-CAP."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from cirrus.atlid import Receiver, simulate
from cirrus.column import Column, ColumnConfig
from cirrus.column_optics import MeshSample, OpticsConfig, tabulated, traced
from cirrus.evolution import Experiment, load_experiment, replay
from cirrus.lidar import ROOT
from cirrus.mbs import binary, identity


def evaluate(
    case, seed, count, depth, workers, scenario, calibrate, cache=None, *, mass_source=None
):
    c = Column(
        ColumnConfig(
            cells=1,
            vertical="iwc",
            count=count,
            case=case,
            seed=seed,
            calibrate=calibrate,
            mass_source=mass_source or "acm",
        )
    )
    state = c.snapshot()
    if scenario == "scice":
        cfg = OpticsConfig()
        op = tabulated(state)
    else:
        cfg = OpticsConfig(
            engine="mbs",
            varied=scenario != "regular",
            workers=workers,
            depth=depth,
            roughness_deg=1.0 if scenario == "relief" else 0.0,
        )
        op = traced(state, MeshSample(c, cfg), cache=cache)
    meta = op.diagnostics.get("layers", [{}])[0]
    r = flight_return(c, op, cfg)
    return dict(
        case=case,
        seed=seed,
        scenario=scenario,
        count=count,
        depth=depth,
        calibrate=calibrate,
        alpha=float(op.alpha[0] * 1e3),
        beta=float(op.beta[0] * 1e3),
        beta_cross=float(op.beta_cross[0] * 1e3),
        iwc=float(state.ice[0] * 1e6),
        largest_share=meta.get("largest_share"),
        rse=meta.get("rse_estimate"),
        geometry=meta.get("geometry"),
        solver=meta.get("solver"),
        **({"diameter_scale": c.scale} if mass_source is not None else {}),
        **r,
    )


def flight_return(c, op, cfg):
    """At t=0 every layer has identical shapes, with only the density varying."""
    if c.config.vertical != "iwc" and not c.config.uniform:
        raise ValueError("Для масштабирования оптики нужен одинаковый спектр по высоте")
    full = Column(replace(c.config, cells=5))
    state = full.snapshot()
    density = full.air.n / c.air.n[0]
    if not np.allclose(state.number, c.number * density[:, None], atol=0, rtol=1e-13):
        raise ArithmeticError("The initial PSD varies with height")
    optical = replace(
        op,
        alpha=op.alpha * density,
        beta_co=op.beta_co * density,
        beta_cross=op.beta_cross * density,
        kind_beta=op.kind_beta * density[:, None],
        mean_area=np.repeat(op.mean_area, len(density)),
        forward=None if op.forward is None else np.repeat(op.forward, len(density), axis=0),
        reversal=None if op.reversal is None else op.reversal * density[:, None, None],
        cross_sections=None
        if op.cross_sections is None
        else np.repeat(op.cross_sections, len(density), axis=0),
    )
    settings = Receiver()
    r = simulate(full, state, optical, cfg, settings)
    quick = simulate(full, state, optical, cfg, replace(settings, path_samples=0))
    mie_fast, ray_fast = quick["apparent_total_m_inv_sr_inv"][2] * 1e6
    mie, ray = r["apparent_total_m_inv_sr_inv"][2] * 1e6
    obs_mie, obs_ray = r["observed_mie_ray_m_inv_sr_inv"][2] * 1e6
    return dict(
        path_samples=settings.path_samples,
        mie_Mm_inv_sr_inv=float(mie),
        ray_Mm_inv_sr_inv=float(ray),
        mie_moments_Mm_inv_sr_inv=float(mie_fast),
        ray_moments_Mm_inv_sr_inv=float(ray_fast),
        observed_mie_Mm_inv_sr_inv=float(obs_mie),
        observed_ray_Mm_inv_sr_inv=float(obs_ray),
    )


def summarize(rows, case, scenario):
    ref = json.loads((ROOT / "data/scice-flights.json").read_text())[case]["target"]
    take = [row for row in rows if row["case"] == case and row["scenario"] == scenario]
    a, b, p = map(np.asarray, ([r[k] for r in take] for k in ("alpha", "beta", "beta_cross")))

    def ratio(x, y):
        mean = x.mean() / y.mean()
        err = (x - mean * y).std(ddof=1) / np.sqrt(len(x)) / y.mean() if len(x) > 1 else None
        return float(mean), float(err) if err is not None else None

    lr, err = ratio(a, b)
    delta, delta_err = ratio(p, b - p)

    def summary(k, output):
        x = np.array([r[k] for r in take])
        return {
            output: float(x.mean()),
            output + "_batch_se": float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None,
        }

    return dict(
        case=case,
        scenario=scenario,
        replicates=len(a),
        count=take[0]["count"],
        depth=take[0]["depth"],
        path_samples=take[0]["path_samples"],
        calibrate=take[0]["calibrate"],
        **summary("alpha", "alpha_km_inv"),
        **summary("beta", "beta_km_inv_sr_inv"),
        **summary("mie_Mm_inv_sr_inv", "mie_Mm_inv_sr_inv"),
        **summary("ray_Mm_inv_sr_inv", "ray_Mm_inv_sr_inv"),
        observed_mie_Mm_inv_sr_inv=take[0]["observed_mie_Mm_inv_sr_inv"],
        observed_ray_Mm_inv_sr_inv=take[0]["observed_ray_Mm_inv_sr_inv"],
        S_sr=lr,
        S_batch_se_sr=err,
        delta=delta,
        delta_batch_se=delta_err,
        acm_S_sr=ref["geolr"],
        acm_alpha_km_inv=ref["geo"],
        acm_beta_km_inv_sr_inv=ref["geo"] / ref["geolr"],
    )


def depth_study(args):
    """Keep the geometry, orientation, wavelength and receiver fixed across depths."""
    data = {}
    for case in ("verify2", "verify6"):
        rows = []
        for depth in (8, 10, 12):
            row = evaluate(
                case,
                42,
                args.count,
                depth,
                args.workers,
                "relief",
                not args.raw,
                ROOT / ".cirrus-cache/column" if args.cache else None,
            )
            row["S_sr"] = row["alpha"] / row["beta"]
            rows.append(row)
            print(case, depth, row["S_sr"], row["mie_Mm_inv_sr_inv"], flush=True)
        if len({(r["geometry"], r["solver"], r["alpha"]) for r in rows}) != 1:
            raise RuntimeError("The paired runs do not have identical inputs")
        for row in rows:
            row["beta_relative_to_depth_12"] = row["beta"] / rows[-1]["beta"] - 1
            row["mie_relative_to_depth_12"] = (
                row["mie_Mm_inv_sr_inv"] / rows[-1]["mie_Mm_inv_sr_inv"] - 1
            )
        data[case] = rows
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def mass_summary(rows, case, scenario):
    """Matched-particle sensitivity to the size constraint, for the rough meshes."""
    summary = summarize(rows, case, scenario)
    sample = [v for v in rows if v["case"] == case and v["scenario"] == scenario]
    acm = {v["seed"]: v for v in rows if v["case"] == case and v["scenario"] == "acm"}
    summary["iwc_mg_m3"] = float(np.mean([v["iwc"] for v in sample]))
    summary["diameter_scale"] = sample[0]["diameter_scale"]
    for key in ("mie_Mm_inv_sr_inv", "ray_Mm_inv_sr_inv"):
        delta = np.array([v[key] - acm[v["seed"]][key] for v in sample])
        summary["difference_" + key] = float(delta.mean())
        summary["difference_" + key + "_batch_se"] = (
            float(delta.std(ddof=1) / np.sqrt(len(delta))) if len(delta) > 1 else None
        )
    return summary


def mass_study(args):
    """Repeat one optical scenario with raw sizes, OAP mass, or ACM-CAP mass."""
    if args.raw:
        raise ValueError("The mass study already includes the uncalibrated spectrum")
    cases = ("verify2", "verify6")
    sources = ("acm", "oap", "raw")
    rows = []
    cache = ROOT / ".cirrus-cache/column" if args.cache else None
    solver = identity(binary())
    for seed in range(42, 42 + args.batches):
        for case in cases:
            for source in sources:
                row = evaluate(
                    case,
                    seed,
                    args.count,
                    args.depth,
                    args.workers,
                    "relief",
                    source != "raw",
                    cache,
                    mass_source="oap" if source == "oap" else "acm",
                )
                if row["solver"] != solver:
                    raise RuntimeError("The solver changed during validation")
                row["scenario"] = source
                row["mass_source"] = source
                rows.append(row)
                print(case, seed, source, row["iwc"], row["mie_Mm_inv_sr_inv"], flush=True)
        data = {
            "rows": rows,
            "optics": {"engine": "mbs", "varied": True, "roughness_deg": 1.0, "depth": args.depth},
            "summary": [mass_summary(rows, case, source) for case in cases for source in sources],
        }
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        tmp.replace(args.out)


def compare_angles(path):
    """Isolate angular sampling from population, depth and noise using one archive."""
    data, files = load_experiment(path)
    cfg = Experiment.parse(data["settings"])
    if not cfg.optics.angular or data["frames"][0]["time_s"] != 0:
        raise ValueError("Ожидается архив с угловой сеткой при t = 0")
    rows = []
    for mode in ("auto", "coarse", "half_phi", "flat"):
        # Isolate angular resolution from sampling noise on the path heights.
        settings = replace(cfg, receiver=replace(cfg.receiver, cone_mode=mode, path_samples=0))
        f = replay(settings, data, files)["frames"][0]
        rx = f["receiver"]
        z = data["observations"]["altitude_m"]
        k = int(np.argmin(abs(np.asarray(rx["levels_m"]) - z)))
        mie, ray = 1e6 * np.asarray(rx["apparent_total_m_inv_sr_inv"][k])
        obs_mie, obs_ray = 1e6 * np.asarray(rx["observed_mie_ray_m_inv_sr_inv"][k])
        co, ray_co, cross = rx["photons"][k]
        if rows:
            np.testing.assert_array_equal(rows[0]["single_photons"], rx["single_photons"][k])
            np.testing.assert_equal(rows[0]["ray_Mm_inv_sr_inv"], ray)
        rows.append(
            dict(
                mode=mode,
                path_samples=0,
                seed=cfg.column.seed,
                count=cfg.column.count,
                depth=cfg.optics.depth,
                solver=f["optical"]["layers"][0]["solver"],
                geometry=f["optical"]["layers"][0]["geometry"],
                polar_intervals=rx.get("cone_intervals", 0),
                azimuths=0
                if mode == "flat"
                else f["optical"]["cone"]["azimuths"] // (2 if mode == "half_phi" else 1),
                max_cone_tail_probability=rx.get("max_cone_tail_probability"),
                mie_Mm_inv_sr_inv=float(mie),
                ray_Mm_inv_sr_inv=float(ray),
                observed_mie_Mm_inv_sr_inv=float(obs_mie),
                observed_ray_Mm_inv_sr_inv=float(obs_ray),
                mie_relative_to_full=float(mie / rows[0]["mie_Mm_inv_sr_inv"] - 1) if rows else 0,
                photons_per_shot=co + ray_co + cross,
                mie_co=co,
                ray_co=ray_co,
                cross=cross,
                single_photons=rx["single_photons"][k],
            )
        )
    return rows


def angle_study(args):
    out = {}
    for case in ("verify2", "verify6"):
        out[case] = compare_angles(args.episodes / (case + "-cone.zip"))
        for r in out[case]:
            print(case, r["mode"], r["mie_Mm_inv_sr_inv"], r["mie_relative_to_full"], flush=True)
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--count", type=int, default=1024)
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batches", type=int, default=12)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--raw", action="store_true")
    study = parser.add_mutually_exclusive_group()
    study.add_argument(
        "--mass-study",
        action="store_true",
        help="Compare unscaled, ACM-CAP and aircraft OAP size constraints",
    )
    study.add_argument(
        "--depth-study",
        action="store_true",
        help="Compare depths 8, 10 and 12 on the same rough meshes of seed 42",
    )
    study.add_argument(
        "--angle-study",
        action="store_true",
        help="Compare angular grids using the two stored MBS-fast runs, no binary needed",
    )
    parser.add_argument(
        "--episodes",
        type=Path,
        default=ROOT / "results/column",
        help="Directory holding the two *-cone.zip files",
    )
    args = parser.parse_args()
    if args.out is None:
        filename = (
            "mass.json"
            if args.mass_study
            else "angles.json"
            if args.angle_study
            else "depth.json"
            if args.depth_study
            else "sensitivity.json"
        )
        args.out = ROOT / "results/column" / filename
    if args.batches < 1:
        parser.error("Choose at least one independent batch")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.mass_study:
        return mass_study(args)
    if args.depth_study:
        return depth_study(args)
    if args.angle_study:
        return angle_study(args)
    cases = ("verify2", "verify6")
    scenarios = ("regular", "varied", "scice", "relief")
    solver = identity(binary())
    rows = []
    for seed in range(42, 42 + args.batches):
        for scenario in scenarios:
            for case in cases:
                row = evaluate(
                    case,
                    seed,
                    args.count,
                    args.depth,
                    args.workers,
                    scenario,
                    not args.raw,
                    ROOT / ".cirrus-cache/column" if args.cache else None,
                )
                if row["solver"] is not None and row["solver"] != solver:
                    raise RuntimeError("The solver changed during validation")
                rows.append(row)
                result = {
                    "rows": rows,
                    "summary": [
                        summarize(rows, k, s)
                        for k, s in sorted({(x["case"], x["scenario"]) for x in rows})
                    ],
                }
                tmp = args.out.with_suffix(".tmp")
                tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
                tmp.replace(args.out)
                estimate = summarize(rows, case, scenario)
                print(
                    seed,
                    case,
                    scenario,
                    "S",
                    estimate["S_sr"],
                    "SE",
                    estimate["S_batch_se_sr"],
                    flush=True,
                )


if __name__ == "__main__":
    main()
