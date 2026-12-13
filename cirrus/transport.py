"""First scattering order. Keep different particles incoherent."""

import json
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .matrix_cache import MatrixCache
from .mbs import binary, command, identity, refractive_index, solve
from .worker import Sessions, accelerator


def run(
    sample,
    depth=8,
    workers=6,
    progress=None,
    cancel=None,
    resume=None,
    *,
    engine="auto",
    cache=None,
    cache_only=False,
):
    """Deterministic output order irrespective of worker count. Never omit failed particles."""
    start = time.monotonic()
    exe = binary()
    native = accelerator(exe, engine)
    nm = sample.shot.laser["nm"]
    args = command(exe, nm, depth, sample.intervals, sample.mode)
    indices = sample.indices
    count = len(indices)
    meta = {
        "version": 1,
        "shot": asdict(sample.shot),
        "scope": sample.scope,
        "depth": depth,
        "mode": sample.mode,
        "sampling": sample.sampling,
        "count": count,
        "engine": "worker" if native else "cli",
        "worker_sha256": identity(native) if native else None,
        "geometry_sha256": sample.geometry_hash(),
        "executable_sha256": identity(exe),
        "args": args[1:],
        "refractive_index": refractive_index(nm),
        "selected": int(indices[0]) if sample.scope == "crystal" else None,
    }
    if not 1 <= workers <= 32:
        raise ValueError("Недопустимое число процессов")
    out = np.full((count, sample.intervals + 1, 4, 4), np.nan)
    if resume and Path(resume).exists():
        with np.load(resume) as f:
            if (
                json.loads(str(f["meta"])) != json.loads(json.dumps(meta))
                or f["matrix"].shape != out.shape
            ):
                raise ValueError("Несовместимая контрольная точка")
            out[:] = f["matrix"]
    store = MatrixCache(cache, sample, meta) if cache else None
    if store:
        store.fill(out)
    pending = np.flatnonzero(~np.isfinite(out).all(axis=(1, 2, 3)))
    if progress:
        progress(count - len(pending), count)
    if cache_only and len(pending):
        return meta, None
    sessions = Sessions(native, args)

    def compute(j):
        if cancel and cancel.is_set():
            raise InterruptedError("Расчёт остановлен")
        i = indices[j]
        try:
            dat = sample.geometry(i)
            return sessions.solve(dat) if native else solve(dat, args)
        except Exception as e:
            raise RuntimeError(f"Частица № {sample.rows['id'][i]}. {e}") from e

    pool = ThreadPoolExecutor(max_workers=workers)
    completed = count - len(pending)
    try:
        if cancel and cancel.is_set():
            raise InterruptedError("Расчёт остановлен")
        # Bound submissions to avoid queuing all 12k tasks after an error or cancellation.
        remaining = iter(pending)
        futures = {pool.submit(compute, j): j for j in islice(remaining, 2 * workers)}
        while futures:
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            if cancel and cancel.is_set():
                raise InterruptedError("Расчёт остановлен")
            for fut in done:
                out[futures.pop(fut)] = fut.result()
                completed += 1
                if progress:
                    progress(completed, count)
                if completed % 1000 == 0 and completed < count:
                    if resume:
                        save(resume, meta, out, compressed=False)
                    if store:
                        store.store(out)
                j = next(remaining, None)
                if j is not None:
                    futures[pool.submit(compute, j)] = j
    except BaseException:
        if resume:
            save(resume, meta, out)
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        sessions.close()
        if store and len(pending):
            solved = completed - (count - len(pending))
            rate = (time.monotonic() - start) / solved if solved else None
            store.store(out, rate)
    if store and not len(pending) and store.rate is not None:
        meta["seconds_per_particle"] = store.rate
    meta["execution"] = {
        "seconds": time.monotonic() - start,
        "workers": workers,
        "computed": len(pending),
        "reused": count - len(pending),
    }
    return meta, out


def save(path, meta, matrix, *, compressed=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        write = np.savez_compressed if compressed else np.savez
        write(f, meta=json.dumps(meta), matrix=matrix)
    Path(f.name).replace(path)


def polar(matrix):
    """+Q incidence. Co and cross analyser intensities. Handle fixed-file rounding."""
    I = matrix[..., 0, 0] + matrix[..., 0, 1]
    Q = matrix[..., 1, 0] + matrix[..., 1, 1]
    elements = np.stack([I + Q, I - Q], axis=-1) * 0.5
    if np.any(elements < -2e-5 * matrix[..., 0, 0, None]):
        raise ValueError("Нефизическая интенсивность канала")
    return elements.clip(min=0)


def convergence(detected):
    """Re-estimate the whole beam from successive prefixes, rescaling W from N to m."""
    n = len(detected)
    if not n:
        return []
    sums = np.cumsum(detected)
    squares = np.cumsum(detected**2)
    result = []
    step = 250 if n >= 3000 else 50
    for m in [*range(step, n, step), n]:
        total = sums[m - 1]
        var = max(0.0, m * squares[m - 1] - total**2)
        err = np.sqrt(var / (m - 1)) * n / m if m > 1 else None
        result.append({"count": m, "received_fraction": total * n / m, "standard_error": err})
    return result


def isotropic_optics(row, m):
    # Volume mean. The radial proposal is ancillary and integrates to one.
    w = row.get("size_weight", 1.0) * row.get("orientation_weight", 1.0)
    i = w * m[:, 0, 0]
    # Average the analyzer over incident polarization azimuth at exact 180 deg.
    q = w * (m[:, 1, 1] - m[:, 2, 2]) / 2
    if len(i) < 2 or i.mean() <= 0 or abs(q.sum()) >= i.sum():
        return None
    depol = (i - q).sum() / (i + q).sum()
    return {
        "m11": float(i.mean()),
        "delta": float(depol),
        "beta_rse": float(i.std(ddof=1) / np.sqrt(len(i)) / i.mean()),
        "delta_se": float(
            ((i - q) - depol * (i + q)).std(ddof=1) / np.sqrt(len(i)) / (i + q).mean()
        ),
    }


def plate_cone(sample, meta):
    """Optional unpolarized diagnostic. Never add it to the polarized return."""
    from .lidar import N_MACRO, ROOT

    shot = sample.shot
    if (
        sample.scope != "beam"
        or sample.mode != "fast"
        or sample.sampling != "guided"
        or len(sample.indices) != N_MACRO
        or meta.get("depth") != 12
        or shot.cloud != "dynamic"
        or shot.pointing != 0
        or shot.flow_seed != 0
    ):
        return None
    path = ROOT / "results/turbulence/cone.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    settings = asdict(shot)
    for case in data["cases"]:
        # Moving the local inspection cube does not move the beam.
        if (
            all(case["shot"].get(k) == v for k, v in settings.items() if k not in ("u", "v"))
            and case["executable_sha256"] == meta.get("executable_sha256")
            and case["geometry_sha256"] == meta.get("geometry_sha256") == sample.geometry_hash()
        ):
            return {
                **case,
                "angle_deg": data["angle_deg"],
                "nphi": data["nphi"],
                "bin_probability": data["bin_probability"],
            }
    return None


def analyse(sample, meta, out):
    """MBS returns differential cross sections in µm²/sr. Use geometric area only."""
    from .habits import NAMES
    from .lidar import beam

    shot = sample.shot
    b = beam(shot)
    ids = sample.indices
    n = len(ids)
    if out.shape != (n, sample.intervals + 1, 4, 4) or not np.isfinite(out).all():
        raise ValueError("Нет полного набора матриц")
    row = {key: val[ids] for key, val in sample.rows.items()}
    weighted = row["weight"] * row["relative_fluence"]
    total_weight = weighted.sum()
    # Angular cut at phi=0 is an illumination weighted mean of local Stokes matrices.
    mean = np.einsum("i,itjk->tjk", weighted, out) / total_weight if n else None
    back = out[:, -1]
    range2 = (b["range_m"] + row["s_m"]) ** 2 + row["radial_m"] ** 2
    omega = np.pi * (shot.instrument["aperture_m"] / 2) ** 2 / range2
    # F_axis/E = 2/(pi*w^2). Samples outside the receiver contribute zero.
    factor = weighted * row["in_fov"] * (2e-12 / (np.pi * b["gaussian_w_m"] ** 2)) * omega
    transfer = np.einsum("i,ijk->jk", factor, back)
    channels = polar(back) * factor[:, None]
    co, cross = channels.sum(axis=0)
    detected = channels.sum(axis=1)
    power = co + cross
    energies = shot.laser["energy_mJ_range"]
    joules = None if energies is None else [e * 1e-3 * power for e in energies]
    photons = (
        None
        if joules is None
        else [x * b["wavelength_m"] / (6.62607015e-34 * 299792458) for x in joules]
    )

    # Extra single-scattering diagnostic within the chosen segment only.
    # No redirected flux from other particles enters this estimate.
    path = np.maximum(0.0, row["s_m"] + shot.length / 2) * np.hypot(
        1.0, row["radial_m"] / (b["range_m"] + row["s_m"])
    )
    transmission = np.exp(-2 * b["spectrum"]["ext_m_1"] * path)
    attenuated = channels * transmission[:, None]
    direct = float(attenuated.sum())
    row["segment_transmission"] = transmission
    row["co_after_extinction"], row["cross_after_extinction"] = attenuated.T

    def group(mask):
        return {
            "count": int(mask.sum()),
            "fraction": float(detected[mask].sum()),
            "share": float(detected[mask].sum() / power) if power else None,
        }

    families = {name: group(row["kind"] == i) for i, name in enumerate(NAMES)}
    top = []
    for j in np.argsort(-detected)[:10]:
        if not detected[j]:
            continue
        top.append(
            {
                "index": int(ids[j]),
                "id": int(row["id"][j]),
                "kind": int(row["kind"][j]),
                "d_um": float(row["d_um"][j]),
                "share": float(detected[j] / power),
                "m11": float(back[j, 0, 0]),
                "relative_fluence": float(row["relative_fluence"][j]),
            }
        )
    beam_scope = sample.scope == "beam"
    # Sum discrete contributions in equal-depth bins. This is not a sampled waveform.
    axial = row["s_m"]
    limit = b["length_m"] / 2
    edges = np.linspace(-limit, limit, 41)
    profile = np.array([np.histogram(axial, edges, weights=channel)[0] for channel in channels.T]).T
    rse = None
    if beam_scope and n > 1 and power > 0:
        rse = np.sqrt(n) * np.std(detected, ddof=1) / power
    beta = beta_linear = None
    if beam_scope:
        beta = 1.0e-12 * np.dot(row["weight"], back[:, 0, 0]) / b["volume_m3"]
        beta_linear = 1.0e-12 * np.dot(row["weight"], polar(back).sum(axis=1)) / b["volume_m3"]
    elif sample.scope == "patch" and n == len(sample.rows["id"]):
        from itertools import product

        from .lidar import EDGE, frame, illumination

        # A clipped corner can be empty, so counting centres alone is insufficient.
        corners = np.array(list(product([-1, 1], repeat=3))) * EDGE / 2
        xyz = corners @ frame(b).T + b["radius_m"] * np.array([shot.u, shot.v, 0.0])
        if illumination(b, xyz, 0.0)["in_core"].all():
            beta = 1.0e-12 * back[:, 0, 0].sum() / EDGE**3
            beta_linear = 1.0e-12 * polar(back).sum() / EDGE**3
    summary = {
        "meta": meta,
        "beam": b,
        "scope": sample.scope,
        "count": n,
        "accepted": int(row["in_fov"].sum()),
        "represented_count": float(np.sum(row["weight"])),
        "received_fraction": float(power),
        "co_fraction": float(co),
        "cross_fraction": float(cross),
        "depolarization": float(cross / co) if co else None,
        "return_matrix": transfer.tolist(),
        "received_J_range": joules,
        "photons_range": photons,
        "segment_single_scattering": {
            "received_fraction": direct,
            "transmission": direct / power if power else None,
            "photons_range": None
            if energies is None
            else [
                e * 1.0e-3 * direct * b["wavelength_m"] / (6.62607015e-34 * 299792458)
                for e in energies
            ],
            "interparticle_scattering": False,
        },
        "beta_unpolarized_m_sr": beta,
        "beta_linear_m_sr": beta_linear,
        "relative_mc_error": rse,
        "effective_contributors": float(power**2 / (detected @ detected)) if power > 0 else None,
        "source_nm": shot.laser["nm"],
        "families": families,
        "top": top,
        "selected_id": int(row["id"][0]) if sample.scope == "crystal" else None,
        "selected_in_core": bool(row["in_core"][0]) if sample.scope == "crystal" else None,
        "theta_deg": np.linspace(0, 180, sample.intervals + 1).tolist(),
        "angular_mean_um2_sr": None if mean is None else mean.tolist(),
        "range_edges_m": edges.tolist(),
        "range_fractions": profile.tolist(),
    }
    if shot.cloud == "dynamic":
        from .habits import PLATE

        summary["aligned_plates"] = group(row["aligned_plate"])
        summary["eligible_plates"] = group((row["kind"] == PLATE) & row["rotating"])
        summary["rotating"] = group(row["rotating"])
    if shot.cloud == "horizontal":
        from .alignment import eligible

        summary["aligned_plates"] = group(row["aligned_plate"])
        summary["eligible_plates"] = group(eligible(row["kind"], row["d_um"]))
    if beam_scope:
        # Use the known population nV, without self-normalizing the importance weights.
        from .multiple import calculate

        # A photon launched outside the receiver cone may enter it later.
        free = weighted * (2e-12 / (np.pi * b["gaussian_w_m"] ** 2)) * omega
        summary["multiple_scattering"] = calculate(
            shot, b, row, path, polar(back) * free[:, None], edges
        )
        if shot.cloud == "isotropic" and shot.laser["nm"] in (355, 532, 1064):
            summary["scice_optics"] = isotropic_optics(row, back)
        cone = plate_cone(sample, meta)
        if cone is not None:
            summary["plate_cone"] = cone
        summary["sampling"] = sample.sampling
        summary["weight_ratio"] = float(row["weight"].sum() / b["expected"])
        summary["convergence"] = convergence(detected)
        summary["depolarization_se"] = None
        if co > 0 and n > 1:
            residual = channels[:, 1] - cross / co * channels[:, 0]
            summary["depolarization_se"] = float(np.std(residual, ddof=1) * np.sqrt(n) / co)
        if sample.sampling != "uniform":
            summary["proposal_components"] = {
                name: group(row["proposal"] == i)
                for i, name in enumerate(
                    ("isotropic", "edge", "normal")
                    + (("tilt", "glint", "glint_wide") if shot.cloud == "horizontal" else ())
                )
            }
    row.update(solid_angle_sr=omega, co_fraction=channels[:, 0], cross_fraction=channels[:, 1])
    return summary, row


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return json.loads(str(data["meta"])), data["matrix"]


def export_zip(sample, meta, matrix):
    import io
    from zipfile import ZIP_DEFLATED, ZipFile

    from .lidar import ROOT, to_csv

    result, rows = analyse(sample, meta, matrix)
    fields = [f"M{i + 1}{j + 1}" for i in range(4) for j in range(4)]
    angles = {"theta_deg": result["theta_deg"]}
    if len(matrix):
        avg = np.array(result["angular_mean_um2_sr"]).reshape(len(angles["theta_deg"]), 16)
        angles.update(dict(zip(fields, avg.T, strict=True)))
    else:
        angles = {"theta_deg": []}
    rows.update(dict(zip(fields, matrix[:, -1].reshape(len(matrix), 16).T, strict=True)))
    rotations = sample.poses[sample.indices].reshape(len(matrix), 9)
    rows.update(
        {f"body_to_cloud_{i // 3 + 1}{i % 3 + 1}": col for i, col in enumerate(rotations.T)}
    )
    buf = io.BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED, compresslevel=3) as z:
        z.writestr("result.json", json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        z.writestr("backscatter.csv", to_csv(rows))
        z.writestr("angular_mean.csv", to_csv(angles))
        if "plate_cone" in result:
            cone = result["plate_cone"]
            profile = np.asarray(cone["profile"])
            z.writestr(
                "plate_cone.csv",
                to_csv(
                    {
                        "deviation_deg": cone["angle_deg"],
                        "profile_m11_photons": profile,
                        "bin_probability": cone["bin_probability"],
                        "contribution_photons": profile * cone["bin_probability"],
                    }
                ),
            )
        if sample.scope == "beam":
            orders = result["multiple_scattering"]["orders"]
            z.writestr(
                "orders.csv",
                to_csv(
                    {
                        key: [r[key] for r in orders]
                        for key in (
                            "order",
                            "co_fraction",
                            "cross_fraction",
                            "received_fraction",
                            "share",
                        )
                    }
                ),
            )
            z.writestr(
                "convergence.csv",
                to_csv(
                    {
                        name: [entry[name] for entry in result["convergence"]]
                        for name in ("count", "received_fraction", "standard_error")
                    }
                ),
            )
        z.writestr(
            "range.csv",
            to_csv(
                {
                    "start_m": result["range_edges_m"][:-1],
                    "end_m": result["range_edges_m"][1:],
                    "co_fraction": np.array(result["range_fractions"])[:, 0],
                    "cross_fraction": np.array(result["range_fractions"])[:, 1],
                }
            ),
        )
        binary_data = io.BytesIO()
        np.savez(
            binary_data,
            meta=json.dumps(meta),
            matrix=matrix,
            id=rows["id"],
            theta_deg=result["theta_deg"],
        )
        z.writestr("matrices.npz", binary_data.getvalue())
        # For the 12k population include the ten brightest examples. Other shapes
        # can be reconstructed from their geometry parameters and rotation.
        picked = sample.indices if sample.scope != "beam" else [v["index"] for v in result["top"]]
        for i in picked:
            z.writestr(f"particles/{sample.rows['id'][i]}.dat", sample.geometry(i))
        z.writestr("README.md", (ROOT / "SCATTERING.md").read_bytes())
        z.writestr("ROTATION.md", (ROOT / "ROTATION.md").read_bytes())
        if sample.shot.cloud == "dynamic":
            z.writestr("TURBULENCE.md", (ROOT / "TURBULENCE.md").read_bytes())
    return buf.getvalue()
