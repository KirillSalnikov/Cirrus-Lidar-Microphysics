"""Paired MBS depth diagnostics. Every column uses the same weighted beam."""

import hashlib
import io
import json
from dataclasses import asdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .lidar import ROOT, Shot, to_csv
from .mbs import DEPTHS, command
from .transport import analyse

SIZES = (1000, 3000, 6000, 12000)
SERIES = ROOT / "results/scatter/depth-validation.json"


def settings(sample, solver):
    """The layer and physics must match. The random seed and local cube may move."""
    shot = sample.shot
    fields = {k: v for k, v in asdict(shot).items() if k not in ("seed", "u", "v")}
    fields.update(tilt=shot.pointing, orbit=shot.altitude, divergence=shot.angle)
    digest = hashlib.sha256()
    for path in (
        "data/lidars.json",
        "data/observations.json",
        "cirrus/alignment.py",
        "cirrus/rotation.py",
        "cirrus/turbulence.py",
        "cirrus/multiple.py",
        "cirrus/importance.py",
        "cirrus/sampling.py",
        "cirrus/spectrum.py",
        "cirrus/physics.py",
        "data/area.npz",
        "cirrus/transport.py",
        "cirrus/lidar.py",
        "cirrus/mesh.py",
        "cirrus/geometry.py",
        "cirrus/mbs.py",
    ):
        digest.update((ROOT / path).read_bytes())
    return {
        "shot": fields,
        "sampling": sample.sampling,
        "mode": sample.mode,
        "model_sha256": digest.hexdigest(),
        "solver_sha256": solver,
        "args": command(Path("mbs_po"), shot.laser["nm"], DEPTHS[-1], 1, sample.mode)[1:],
    }


def matching_series(sample, solver):
    """Use only the calibrated depth differences, never a fitted signal or error bar."""
    try:
        series = json.loads(SERIES.read_text())
        if series["settings"] != settings(sample, solver):
            return None
        gate = 0.0
        for depth in reversed(DEPTHS):
            row = series["depths"][str(depth)]
            change, error = row["ratio_of_means_minus_one"], row["paired_se"]
            if not np.isfinite(change) or not np.isfinite(error) or error < 0:
                return None
            gate = max(gate, abs(change) + error)
            row["depth_gate"] = gate
        return series
    except (OSError, ValueError, TypeError, KeyError):
        return None


def stderr(values):
    """Standard error of the sum of independent per-representative contributions."""
    n = len(values)
    return float(np.sqrt(n) * np.std(values, ddof=1)) if n > 1 else None


def paired(x, ref):
    """Compare two aligned sets of (co, cross) energy fractions, retaining covariance."""
    if len(x) < 2 or x.shape != ref.shape or x.shape[1:] != (2,):
        raise ValueError("Для сравнения нужны два совпадающих набора пар каналов")
    p = x.sum(axis=1)
    y = ref.sum(axis=1)
    signal, base = float(p.sum()), float(y.sum())
    rel = signal / base if base else None
    a, b = x.sum(axis=0)
    c, e = ref.sum(axis=0)
    delta = float(b / a) if a else None
    delta_diff = delta_se = None
    if a and c:
        delta_diff = float(delta - e / c)
        delta_se = stderr((x[:, 1] - delta * x[:, 0]) / a - (ref[:, 1] - e / c * ref[:, 0]) / c)
    return {
        "received_fraction": signal,
        "relative_mc_error": stderr(p) / signal if signal else None,
        "depolarization": delta,
        "relative_change": rel - 1 if base else None,
        "change_se": stderr(p - rel * y) / base if base else None,
        "relative_l1": float(np.abs(p - y).sum()) / base if base else None,
        "delta_change": delta_diff,
        "delta_change_se": delta_se,
    }


def diagnostics(channels, n):
    """Each lower depth is checked against the deepest run on a common prefix."""
    reference = channels[DEPTHS[-1]][:n]
    rows = {}
    envelope = 0.0
    for depth in reversed(DEPTHS):
        row = paired(channels[depth][:n], reference)
        if row["relative_change"] is None:
            envelope = None
        elif envelope is not None:
            envelope = max(envelope, abs(row["relative_change"]) + row["change_se"])
        rows[depth] = {"depth": depth, **row, "depth_gate": envelope}
    return {d: rows[d] for d in DEPTHS}


def options(channels, rates):
    """Choose sizes from the UI grid. A quiet short prefix cannot erase pilot noise."""
    pilot = len(channels[DEPTHS[-1]])
    main = diagnostics(channels, pilot)
    plans = []
    for size in SIZES:
        rows = diagnostics(channels, size) if size < pilot else main
        for depth, row in rows.items():
            mc = main[depth]["relative_mc_error"]
            gate = main[depth]["depth_gate"]
            if (
                mc is None
                or row["relative_mc_error"] is None
                or row["depth_gate"] is None
                or gate is None
            ):
                continue
            projected = mc * np.sqrt(pilot / size)
            plans.append(
                {
                    "count": size,
                    "depth": depth,
                    "projected": size > pilot,
                    "mc_gate": float(
                        max(projected, row["relative_mc_error"]) if size <= pilot else projected
                    ),
                    "depth_gate": max(row["depth_gate"], gate),
                    "seconds": rates[depth] * size if rates[depth] is not None else None,
                }
            )
    # Rank by expected cold cost only when all depths have timings. Otherwise
    # compare the size and depth explicitly, without inventing timing data.
    timed = all(rate is not None for rate in rates.values())
    plans.sort(key=lambda p: (p["seconds"] if timed else p["count"], p["depth"]))
    return main, plans


def summarize(sample, runs):
    """Validate identities before reducing paired contributions or estimating cost."""
    n = len(sample.indices)
    if sample.scope != "beam" or n < 2 or set(runs) != set(DEPTHS):
        raise ValueError("Для пучка нужны все пять глубин и общая выборка")
    geometry = sample.geometry_hash()
    shot = asdict(sample.shot)
    exe = runs[DEPTHS[0]][0]["executable_sha256"]
    channels, details, rates, metadata = {}, {}, {}, {}
    for depth in DEPTHS:
        meta, matrix = runs[depth]
        if (
            meta["geometry_sha256"] != geometry
            or meta["depth"] != depth
            or Shot(**meta["shot"]) != sample.shot
            or meta["scope"] != "beam"
            or meta.get("mode", "full") != sample.mode
            or meta.get("sampling", "uniform") != sample.sampling
            or meta["executable_sha256"] != exe
        ):
            raise ValueError("Параметры, порядок частиц или версия MBS-fast различаются")
        info, rows = analyse(sample, meta, matrix)
        channels[depth] = np.column_stack((rows["co_fraction"], rows["cross_fraction"]))
        metadata[str(depth)] = meta
        timing = meta.get("execution", {})
        computed = timing.get("computed", 0)
        rate = timing["seconds"] / computed if computed else meta.get("seconds_per_particle")
        rates[depth] = rate
        details[depth] = {
            "photons_min": info["photons_range"][0] if info["photons_range"] else None,
            "photons_max": info["photons_range"][-1] if info["photons_range"] else None,
            "beta_unpolarized_m_sr": info["beta_unpolarized_m_sr"],
            "seconds": rate * n if rate is not None else None,
        }
    rows, plans = options(channels, rates)
    validation = matching_series(sample, exe)
    if validation is not None:
        for plan in plans:
            floor = validation["depths"][str(plan["depth"])]["depth_gate"]
            plan["combined_depth_gate"] = max(plan["depth_gate"], floor)
    report = {
        "scope": "study",
        "shot": shot,
        "source_nm": sample.shot.laser["nm"],
        "count": n,
        "mode": sample.mode,
        "sampling": sample.sampling,
        "reference_depth": DEPTHS[-1],
        "geometry_sha256": geometry,
        "metadata": metadata,
        "validation": validation,
        "rows": [{**rows[d], **details[d]} for d in DEPTHS],
        "plans": plans,
    }
    return report, channels


def export_study(sample, report, channels):
    buf = io.BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED, compresslevel=3) as z:
        z.writestr("study.json", json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False))
        for filename, key in (("depth.csv", "rows"), ("plans.csv", "plans")):
            data = report[key]
            if data:
                z.writestr(filename, to_csv({name: [r[name] for r in data] for name in data[0]}))
        table = {key: sample.rows[key][sample.indices] for key in ("id", "kind", "d_um", "weight")}
        for depth in DEPTHS:
            table[f"co_{depth}"], table[f"cross_{depth}"] = channels[depth].T
        z.writestr("pairs.csv", to_csv(table))
        z.writestr("README.md", (ROOT / "SCATTERING.md").read_bytes())
    return buf.getvalue()
