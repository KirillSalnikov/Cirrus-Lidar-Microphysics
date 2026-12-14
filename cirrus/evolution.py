"""One reproducible experiment from a matched sounding to detector counts."""

import argparse
import csv
from dataclasses import asdict, dataclass, fields
import hashlib
import io
import json
from pathlib import Path
import re
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED

import numpy as np

from .atlid import Receiver, simulate
from .column import Column, ColumnConfig, Snapshot
from .column_air import PROFILE, columns, variability
from .column_optics import MeshSample, Optics, OpticsConfig, optical_budget, tabulated, traced
from .geometry import Shapes
from .habits import NAMES
from .lidar import ROOT
from .spacing import poisson_mean


def _settings(cls, data):
    if not isinstance(data, dict):
        raise ValueError("Ожидался набор параметров")
    known = {f.name: f for f in fields(cls)}
    for k, v in data.items():
        f = known.get(k)
        if f is None:
            raise ValueError(f"Неизвестный параметр {k}")
        if v is None and f.default is None:
            continue
        if f.type in (bool, int, str):
            if type(v) is f.type:
                continue
        elif type(v) in (float, int) and abs(v) < 1e15:
            continue
        raise ValueError(f"Проверьте значение параметра {k}")
    return cls(**data)


@dataclass(frozen=True)
class Experiment:
    column: ColumnConfig = ColumnConfig()
    optics: OpticsConfig = OpticsConfig()
    receiver: Receiver = Receiver()
    frames: int = 3

    def __post_init__(self):
        if type(self.frames) is not int or not 1 <= self.frames <= 101:
            raise ValueError("От 1 до 101 снимка. Один снимок соответствует концу расчёта.")
        if not self.optics.angular and self.receiver.cone_mode not in ("auto", "flat"):
            raise ValueError("Для этой квадратуры включите угловую сетку MBS-fast")

    @classmethod
    def parse(cls, values):
        if not isinstance(values, dict) or set(values) - {"column", "optics", "receiver", "frames"}:
            raise ValueError("Проверьте структуру параметров опыта")
        column = values.get("column", {})
        # Complete parameter files saved before profile selection used N ∝ IWC.
        if (
            isinstance(column, dict)
            and "vertical" not in column
            and {"uniform", "duration_s", "cells", "growth", "source", "seed", "dz_m"}
            <= column.keys()
        ):
            column = dict(column, vertical="iwc")
        return cls(
            _settings(ColumnConfig, column),
            _settings(OpticsConfig, values.get("optics", {})),
            _settings(Receiver, values.get("receiver", {})),
            values.get("frames", 3),
        )


def ratio(a, b):
    return [float(x / y) if y > 0 else None for x, y in zip(a, b, strict=True)]


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)


def _serializable(data):
    return json.loads(json.dumps(data, default=_jsonable, allow_nan=False))


def _profile_id():
    return hashlib.sha256(PROFILE.read_bytes()).hexdigest()


def _frame(column, state, optical, received):
    n = state.number
    ref = column.air.reference
    c = column.config
    spread = variability()[c.case][c.selection]
    heights = received["levels_m"] - column.air.obs["altitude_m"]
    received["acm_forward_mie_ray_m_inv_sr_inv"] = np.column_stack(
        [
            np.interp(heights, spread["level_m"], spread["acm_forward"][name])
            for name in ("mie_m_inv_sr_inv", "ray_m_inv_sr_inv")
        ]
    )
    return dict(
        time_s=state.time_s,
        z_m=state.z,
        t_k=state.t,
        p_pa=state.p,
        rv_kg_kg=state.rv,
        rhi_pct=100 * state.rhi,
        wind_m_s=column.air.wind,
        n_m3=n.sum(axis=1),
        initial_n_m3=column.air.n,
        initial_size_factor=column.air.size_factor,
        poisson_neighbor_mm=[1e3 * poisson_mean(v) if v > 0 else None for v in n.sum(axis=1)],
        iwc_mg_m3=state.ice * 1e6,
        d_mean_um=ratio((n * state.shapes.d).sum(axis=1) * 1e6, n.sum(axis=1)),
        fall_m_s=ratio((n * state.speed).sum(axis=1), n.sum(axis=1)),
        alpha_km_inv=optical.alpha * 1e3,
        beta_km_inv_sr_inv=optical.beta * 1e3,
        beta_by_kind_km_inv_sr_inv=optical.kind_beta * 1e3,
        beta_cross_km_inv_sr_inv=optical.beta_cross * 1e3,
        s_sr=ratio(optical.alpha, optical.beta),
        delta=ratio(optical.beta_cross, optical.beta_co),
        ref_alpha_km_inv=ref["alpha_m_inv"] * 1e3,
        ref_beta_km_inv_sr_inv=ref["beta_m_inv_sr_inv"] * 1e3,
        ref_s_sr=ratio(ref["alpha_m_inv"], ref["beta_m_inv_sr_inv"]),
        ref_iwc_mg_m3=ref["ice_kg_m3"] * 1e6,
        balance=state.balance,
        layer_budget=state.layer_budget,
        optical=optical.diagnostics,
        receiver=received,
    )


def calculate(settings, *, progress=None, cancel=None, files=None, cache=None):
    """Advance once from t=0. Optional files holds the reproducible NPZ archive."""
    c, o, r = settings.column, settings.optics, settings.receiver
    column = Column(c, varied=o.varied, roughness_deg=o.roughness_deg)
    obs = column.air.obs
    index = obs["level_m"].index(0)
    times = (
        np.linspace(0, c.duration_s, settings.frames)
        if settings.frames > 1 and c.duration_s
        else [c.duration_s]
    )
    data = {
        "format": "cirrus-column-1",
        "settings": asdict(settings),
        "habits": NAMES,
        "source": columns()["source"],
        "spread": variability()[c.case][c.selection],
        "profile_sha256": _profile_id(),
        "observations": {
            k: obs[k] for k in ("altitude_m", "records", "profiles", "n_m3", "iwc_flight_mg_m3")
        },
        "aircraft_height": {
            k: obs[k][index]
            for k in (
                "pair_rhi",
                "pair_q_rhi",
                "pair_e_rhi",
                "temperature",
                "faam_temperature",
                "aerosol_coverage",
                "liquid_coverage",
            )
        },
        "diameter_scale": column.scale,
        "frames": [],
    }

    def report(stage, done, total):
        if progress:
            progress(stage, done, total)

    def store(name, **kwargs):
        if files is not None:
            stream = io.BytesIO()
            np.savez_compressed(stream, **kwargs)
            files[name + ".npz"] = stream.getvalue()

    def save_layer(snapshot, j, mesh, meta, out):
        store(
            f"mbs/t{frame_id:03d}_z{j:02d}",
            matrix=out,
            id=mesh.indices,
            body_to_cloud=mesh.poses[mesh.indices],
            axis=mesh.axis,
            weight=mesh.weight[mesh.indices],
            chord_m=mesh.chord[mesh.indices],
            projected_area_m2=mesh.area[mesh.indices],
            meta=json.dumps(meta),
        )

    def save_cone(key, meta, curves, indices):
        store("cone/" + key, meta=json.dumps(meta), id=indices, iq_um2_sr=curves)

    report("Геометрия", 0, len(times))
    mesh = MeshSample(column, o, cancel) if o.engine == "mbs" else None
    if len(times) > 1:
        data["optical_budget"] = []
    for frame_id, t in enumerate(times):
        report("Перенос и рост", frame_id, len(times))
        fraction = (
            (0.5 if mesh is not None else 1.0) if c.growth == "mesh" and t > column.time else 0
        )
        origin = column.time

        def surface_progress(moment):
            part = fraction * (moment - origin) / max(t - origin, 1e-10)
            report(f"Диффузия по сетке · {moment:.1f} с", frame_id + part, len(times))

        state = column.advance(float(t), cancel, sample=True, progress=surface_progress)
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Расчёт остановлен")
        if mesh is None:
            optical = tabulated(state)
        else:

            def update(j, done, total):
                part = fraction + (1 - fraction) * (j + done / max(1, total)) / c.cells
                report(f"MBS-fast · {t:g} с · слой {j + 1}/{c.cells}", frame_id + part, len(times))

            optical = traced(
                state,
                mesh,
                update,
                cancel,
                save_layer if files is not None else None,
                cache,
                save_cone if files is not None else None,
            )
        received = simulate(column, state, optical, o, r, cancel=cancel)
        data["frames"].append(_frame(column, state, optical, received))
        if len(times) > 1:
            if frame_id == 0:
                initial = state.number, optical.cross_sections
            data["optical_budget"].append(
                optical_budget(*initial, state.number, optical.cross_sections)
            )
        store(
            f"optics/t{frame_id:03d}",
            **{
                f.name: getattr(optical, f.name)
                for f in fields(Optics)
                if f.name != "diagnostics" and getattr(optical, f.name) is not None
            },
        )
        store(
            f"cloud/t{frame_id:03d}",
            time_s=t,
            z_m=state.z,
            number_m3=state.number,
            mass_kg=state.mass,
            fall_m_s=state.speed,
            area_m2=state.area,
            kind=state.shapes.kind,
            d_m=state.shapes.d,
            r=state.shapes.r,
            q=state.shapes.q,
            temperature_k=state.t,
            pressure_pa=state.p,
            mixing_ratio=state.rv,
        )
    report("Готово", len(times), len(times))
    return _serializable(data)


def load_experiment(path):
    """Read only the numeric payloads of a local archive, without extracting paths."""
    try:
        with ZipFile(path) as archive:
            data = json.loads(archive.read("experiment.json"))
            files = {
                name: archive.read(name)
                for name in archive.namelist()
                if re.fullmatch(
                    r"(?:(?:cloud|optics)/t\d{3}|mbs/t\d{3}_z\d{2}|cone/[0-9a-f]{64})\.npz", name
                )
            }
        if data.get("format") != "cirrus-column-1":
            raise ValueError("Неизвестный формат архива")
        return data, files
    except (BadZipFile, KeyError, AttributeError) as exc:
        raise ValueError("Ожидался ZIP опыта с сохранённой оптикой") from exc


def inspect_surface(data, files, frame_index, layer_index, kind=-1, particle=-1):
    """Reconstruct one instantaneous, pre-limiter vapour field from a saved state."""
    from .column_air import humidity
    from .morphology import solid
    from .surface_growth import surface

    cfg = Experiment.parse(data["settings"])
    c, o = cfg.column, cfg.optics
    if not (
        0 <= frame_index < len(data["frames"])
        and 0 <= layer_index < c.cells
        and -1 <= kind < len(NAMES)
        and -1 <= particle < c.count + 2
    ):
        raise ValueError("Снимок, слой или частица вне диапазона")
    j = layer_index
    with np.load(io.BytesIO(files[f"cloud/t{frame_index:03d}.npz"]), allow_pickle=False) as a:
        counts = a["number_m3"][j]
        mass = a["mass_kg"][j]
        kinds = a["kind"][j]
        sizes = a["d_m"][j]
        active = counts > 0
        if not active.any():
            return {"empty": True}
        groups = np.bincount(kinds[active].astype(int), minlength=len(NAMES))
        if kind == -1 or not groups[kind]:
            kind = int(np.argmax(np.bincount(kinds.astype(int), weights=counts * mass)))
        ids = np.flatnonzero(active & (kinds == kind))
        ids = ids[np.argsort(sizes[ids])]
        i = particle if particle in ids else int(ids[np.argmax((counts * mass)[ids])])
        shape = kind, sizes[i], a["r"][j, i], a["q"][j, i]
        t, p, rv = a["temperature_k"][j], a["pressure_pa"][j], a["mixing_ratio"][j]
        sigma = humidity(t, p, rv) - 1
        z, time = a["z_m"][j], a["time_s"].item()
    options = dict(seed=c.seed, index=i, varied=o.varied, roughness_deg=o.roughness_deg)
    flux = surface(shape, t, p, sigma, basal=c.basal, prism=c.prism, **options)
    mesh = solid(shape, kinetic=True, **options)
    return _serializable(
        dict(
            empty=False,
            kind=kind,
            id=i,
            groups=groups,
            ids=ids,
            diameters_um=sizes[ids] * 1e6,
            time_s=time,
            z_m=z,
            diameter_um=sizes[i] * 1e6,
            chord_um=mesh.chord * 1e6,
            ambient_sigma_pct=100 * sigma,
            air_temperature_k=t,
            pressure_pa=p,
            mass_kg=mass[i],
            mdot_kg_s=flux.mdot,
            capacitance_um=flux.capacitance * 1e6,
            heating_k=flux.heating,
            limited_area=flux.limited_area,
            vertices_um=mesh.faces * 1e6,
            basal_fraction=mesh.basal_fraction,
            normal_nm_s=flux.velocity * 1e9,
            sigma_pct=100 * flux.surface_sigma,
        )
    )


def replay(settings, data, files, *, progress=None, cancel=None):
    """Run the light path and detector again on exactly the archived cloud."""
    saved = Experiment.parse(data["settings"])
    if (saved.column, saved.optics, saved.frames) != (
        settings.column,
        settings.optics,
        settings.frames,
    ):
        raise ValueError(
            "Для повтора можно менять только параметры приёмника и переноса излучения."
        )
    if data.get("profile_sha256") != _profile_id():
        raise ValueError("Архив не соответствует локальному профилю атмосферы.")
    column = Column(
        saved.column, varied=saved.optics.varied, roughness_deg=saved.optics.roughness_deg
    )
    frames = []
    for i, frame in enumerate(data["frames"]):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Расчёт остановлен")
        try:
            with np.load(io.BytesIO(files[f"cloud/t{i:03d}.npz"]), allow_pickle=False) as a:
                state = Snapshot(
                    float(a["time_s"]),
                    a["z_m"],
                    a["temperature_k"],
                    a["pressure_pa"],
                    a["mixing_ratio"],
                    a["number_m3"],
                    Shapes(a["kind"], a["d_m"], a["r"], a["q"]),
                    a["mass_kg"],
                    a["area_m2"],
                    a["fall_m_s"],
                    frame["balance"],
                    frame.get("layer_budget", {}),
                )
            with np.load(io.BytesIO(files[f"optics/t{i:03d}.npz"]), allow_pickle=False) as a:
                optical = Optics(**a, diagnostics=frame["optical"])
        except (BadZipFile, KeyError, TypeError) as exc:
            raise ValueError("Нет полных массивов облака или матриц оптики") from exc
        received = simulate(column, state, optical, saved.optics, settings.receiver, cancel=cancel)
        frames.append(_frame(column, state, optical, received))
        if progress:
            progress("Пересчёт приёмника", i + 1, len(data["frames"]))
    return _serializable(dict(data, settings=asdict(settings), frames=frames))


def _csv(keys, rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(keys)
    writer.writerows(rows)
    return stream.getvalue()


def bundle(data, files=None):
    b = io.BytesIO()
    frames = data["frames"]
    with ZipFile(b, "w", ZIP_DEFLATED) as z:
        z.writestr(
            "experiment.json", json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
        )
        z.writestr("settings.json", json.dumps(data["settings"], ensure_ascii=False, indent=2))
        if "poisson_neighbor_mm" in frames[0]:
            keys = ["z_m", "initial_n_m3", "initial_size_factor", "n_m3", "poisson_neighbor_mm"]
            z.writestr(
                "concentration.csv",
                _csv(
                    ["time_s", *keys],
                    (
                        [f["time_s"], *[f[k][i] for k in keys]]
                        for f in frames
                        for i in range(len(f["z_m"]))
                    ),
                ),
            )
        if "spread" in data:
            spread = data["spread"]
            if "aircraft_mass_mg_m3" in spread:
                c = data["settings"]["column"]
                constraint = c.get("mass_source", "acm") if c["calibrate"] else None
                z.writestr(
                    "aircraft_mass.csv",
                    _csv(
                        [
                            "source",
                            "records",
                            "negative",
                            "mean_mg_m3",
                            "p25_mg_m3",
                            "p50_mg_m3",
                            "p75_mg_m3",
                            "used_for_calibration",
                        ],
                        (
                            [
                                name,
                                spread["records"],
                                *[row[k] for k in ("negative", "mean", "p25", "p50", "p75")],
                                int(name == constraint),
                            ]
                            for name, row in spread["aircraft_mass_mg_m3"].items()
                        ),
                    ),
                )
            z.writestr(
                "observations.csv",
                _csv(
                    ["offset_m", "variable", "records", "p25", "p50", "p75"],
                    (
                        [level, key, values["n"][i], *[values[q][i] for q in ("p25", "p50", "p75")]]
                        for i, level in enumerate(spread["level_m"])
                        for key, values in spread["properties"].items()
                    ),
                ),
            )
            z.writestr(
                "humidity.csv",
                _csv(
                    ["source", "records", "below_100", "mean_pct", "p25_pct", "p50_pct", "p75_pct"],
                    (
                        [
                            key,
                            spread["records"],
                            *[values[m] for m in ("below_100", "mean", "p25", "p50", "p75")],
                        ]
                        for key, values in spread["humidity_pct"].items()
                    ),
                ),
            )
        keys = "z_m t_k p_pa rv_kg_kg rhi_pct wind_m_s n_m3 iwc_mg_m3 d_mean_um fall_m_s alpha_km_inv beta_km_inv_sr_inv beta_cross_km_inv_sr_inv s_sr delta ref_alpha_km_inv ref_beta_km_inv_sr_inv ref_s_sr ref_iwc_mg_m3".split()
        z.writestr(
            "layers.csv",
            _csv(
                ["time_s", *keys, *["beta_" + k + "_km_inv_sr_inv" for k in NAMES]],
                (
                    [f["time_s"], *[f[k][i] for k in keys], *f["beta_by_kind_km_inv_sr_inv"][i]]
                    for f in frames
                    for i in range(len(f["z_m"]))
                ),
            ),
        )
        keys = list(frames[0]["balance"])
        if "optical_budget" in data:
            changes = data["optical_budget"]
            names = list(changes[0])
            z.writestr(
                "optical_budget.csv",
                _csv(
                    ["time_s", "z_m", *names],
                    (
                        [frame["time_s"], level, *[record[k][i] for k in names]]
                        for frame, record in zip(frames, changes, strict=True)
                        for i, level in enumerate(frame["z_m"])
                    ),
                ),
            )
        z.writestr(
            "balance.csv",
            _csv(
                ["time_s", *keys], ([f["time_s"], *[f["balance"][k] for k in keys]] for f in frames)
            ),
        )
        keys = list(frames[0].get("layer_budget", {}))
        if keys:
            z.writestr(
                "layer_budget.csv",
                _csv(
                    ["time_s", "z_m", *keys],
                    (
                        [f["time_s"], level, *[f["layer_budget"][k][i] for k in keys]]
                        for f in frames
                        for i, level in enumerate(f["z_m"])
                    ),
                ),
            )
        keys = "photons single_photons signal_e mean_e sd_e draw_e snr corrected_photons".split()
        if "corrected_sd_photons" in frames[0]["receiver"]:
            keys.append("corrected_sd_photons")

        def channels():
            for f in frames:
                rx = f["receiver"]
                for i, z in enumerate(rx["levels_m"]):
                    for j, name in enumerate(rx["channels"]):
                        yield [
                            f["time_s"],
                            z,
                            rx["range_m"][i],
                            rx["gate_coverage"][i],
                            name,
                            *[rx[k][i][j] for k in keys],
                        ]

        z.writestr(
            "channels.csv",
            _csv(["time_s", "z_m", "range_m", "gate_coverage", "channel", *keys], channels()),
        )
        z.writestr(
            "apparent.csv",
            _csv(
                [
                    "time_s",
                    "z_m",
                    "mie_m_inv_sr_inv",
                    "ray_m_inv_sr_inv",
                    "obs_mie_m_inv_sr_inv",
                    "obs_ray_m_inv_sr_inv",
                    "acm_forward_mie_m_inv_sr_inv",
                    "acm_forward_ray_m_inv_sr_inv",
                ],
                (
                    [
                        f["time_s"],
                        z,
                        *rx["apparent_total_m_inv_sr_inv"][i],
                        *rx["observed_mie_ray_m_inv_sr_inv"][i],
                        *rx["acm_forward_mie_ray_m_inv_sr_inv"][i],
                    ]
                    for f in frames
                    for rx in [f["receiver"]]
                    for i, z in enumerate(rx["levels_m"])
                ),
            ),
        )
        z.writestr(
            "orders.csv",
            _csv(
                ["time_s", "order", "mie_co", "rayleigh_co", "cross"],
                (
                    [f["time_s"], j + 1, *v]
                    for f in frames
                    for j, v in enumerate(f["receiver"]["by_order_photons"])
                ),
            ),
        )
        if (ROOT / "EVOLUTION.md").is_file():
            z.writestr("EVOLUTION.md", (ROOT / "EVOLUTION.md").read_bytes())
        for name, blob in (files or {}).items():
            z.writestr(name, blob, compress_type=0)
    return b.getvalue()


def control_archive(folder):
    """Provide comparable single-row CSVs plus the complete numerical controls."""
    source = folder / "sensitivity.json"
    cases = json.loads(source.read_text())
    output = io.BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as z:
        for name in (
            "EVOLUTION.md",
            "data/columns.json",
            "data/column_stats.json",
            "data/scice-flights.json",
        ):
            z.write(ROOT / name, name)
        for name in (
            "checks.json",
            "depth.json",
            "angles.json",
            "paths.json",
            "profiles.json",
            "multiscatter.json",
            "mass.json",
            "pointing.json",
            "sensitivity.json",
            "angular_series.json",
            "surface.json",
            "humidity.json",
            "humidity_records.csv",
            "surface.png",
            "comparison.pdf",
            "comparison.png",
        ):
            path = folder / name
            if path.is_file():
                z.write(path, "results/column/" + name)
        keys = list(cases["summary"][0])
        z.writestr("summary.csv", _csv(keys, ([row[k] for k in keys] for row in cases["summary"])))
        for label in ("mass", "pointing"):
            path = folder / (label + ".json")
            if not path.is_file():
                continue
            study = json.loads(path.read_text())
            for name in ("summary", "rows"):
                keys = list(study[name][0])
                z.writestr(
                    f"{label}_{name}.csv",
                    _csv(keys, ([row[k] for k in keys] for row in study[name])),
                )
        keys = ["case", "seed", "scenario", "count", "depth", "geometry", "solver"]
        if "path_samples" in cases["rows"][0]:
            keys.append("path_samples")
        z.writestr(
            "particles.csv",
            _csv(
                [
                    *keys,
                    "iwc_mg_m3",
                    "alpha_km_inv",
                    "beta_km_inv_sr_inv",
                    "S_sr",
                    "delta",
                    "mie_Mm_inv_sr_inv",
                    "ray_Mm_inv_sr_inv",
                    "observed_mie_Mm_inv_sr_inv",
                    "observed_ray_Mm_inv_sr_inv",
                ],
                (
                    [
                        *[row[k] for k in keys],
                        row["iwc"],
                        row["alpha"],
                        row["beta"],
                        row["alpha"] / row["beta"],
                        row["beta_cross"] / (row["beta"] - row["beta_cross"]),
                        row["mie_Mm_inv_sr_inv"],
                        row["ray_Mm_inv_sr_inv"],
                        row["observed_mie_Mm_inv_sr_inv"],
                        row["observed_ray_Mm_inv_sr_inv"],
                    ]
                    for row in cases["rows"]
                ),
            ),
        )
        series = folder / "angular_series.json"
        if series.is_file():
            data = json.loads(series.read_text())
            z.writestr(
                "angles.csv",
                _csv(
                    [
                        "case",
                        "seed",
                        "geometry",
                        "solver",
                        "S_sr",
                        "mode",
                        "path_samples",
                        "mie_Mm_inv_sr_inv",
                        "ray_Mm_inv_sr_inv",
                        "observed_mie_Mm_inv_sr_inv",
                        "observed_ray_Mm_inv_sr_inv",
                        "photons_per_shot",
                        "cross_per_shot",
                        "max_cone_tail_probability",
                    ],
                    (
                        [
                            row["case"],
                            row["seed"],
                            row["geometry"],
                            row["solver"],
                            row["S_sr"],
                            mode,
                            data["summary"][row["case"]]["paths"]["samples"]
                            if mode in ("paths", "flat_paths")
                            else 0,
                            v["mie"],
                            v["ray"],
                            *v["observation"],
                            v["photons"],
                            v["cross"],
                            v["tail"],
                        ]
                        for row in data["rows"]
                        for mode in ("flat", "auto", "coarse", "half_phi", "flat_paths", "paths")
                        if mode in row
                        for v in [row[mode]]
                    ),
                ),
            )
    return output.getvalue()


def main(argv=None):
    p = argparse.ArgumentParser(description="Согласованный расчёт перистого облака и ATLID")
    saved = p.add_mutually_exclusive_group()
    saved.add_argument("--settings", type=Path, help="settings.json из предыдущего опыта")
    saved.add_argument(
        "--replay", type=Path, help="Пересчитать приёмник по архиву ZIP без трассировки"
    )
    p.add_argument("--out", type=Path, required=True, help="Базовое имя JSON и ZIP")
    p.add_argument(
        "--frames", type=int, help="Число снимков от 1 до 101. Один снимок берётся в конце опыта"
    )
    p.add_argument("--cache", action="store_true", help="Хранить матрицы MBS по хэшу геометрии")
    choices = {
        "case": ("verify2", "verify6"),
        "selection": ("all", "converged"),
        "source": ("xmet", "faam_q", "faam_e", "legacy"),
        "growth": ("facets", "mesh", "similar", "off"),
        "boundary": ("open", "outflow", "closed"),
        "mass_source": ("acm", "oap"),
        "vertical": ("moments", "iwc", "constant"),
        "engine": ("scice", "mbs"),
        "cone_mode": ("auto", "flat", "coarse", "half_phi"),
        "path_samples": (0, 256, 1024, 4096),
    }
    descriptions = {
        "source": "Источник влажности над льдом",
        "calibrate": "Масштабировать размеры по средней ледности",
        "settling": "Гравитационное оседание и столкновения из-за разности скоростей оседания",
        "mass_source": "При --calibrate использовать ACM-CAP (acm) или самолётный зонд (oap)",
        "vertical": "Начальное число частиц по ледности и экстинкции, по ледности или постоянное",
        "concentration_l": "Концентрация на высоте самолёта в л⁻¹. По умолчанию берётся из спектра OAP",
        "growth": "Кинетика двух групп граней (facets), диффузия на сетке (mesh), самоподобный рост (similar) или без роста (off)",
        "angular": "Рассчитать угловые сечения для изотропного ансамбля MBS-fast",
        "path_samples": "Число путей для каждого порядка. Ноль включает расчёт по средним моментам",
        "cabannes": "Учитывать только центральную линию в молекулярном возврате",
        "orders": "Максимальный порядок рассеяния. Единица оставляет однократное",
        "above_tau": "Вертикальная оптическая толщина льда над колонкой вместо профиля частиц",
        "extra_tau": "Дополнительная односторонняя оптическая толщина по вертикали",
    }
    for name, cls in (("column", ColumnConfig), ("optics", OpticsConfig), ("receiver", Receiver)):
        group = p.add_argument_group(name)
        for f in fields(cls):
            kw = (
                {"action": argparse.BooleanOptionalAction}
                if f.type is bool
                else {"type": f.type if f.type in (int, str) else float}
            )
            if f.name in choices:
                kw["choices"] = choices[f.name]
            default = (
                {True: "включено", False: "выключено"}.get(f.default)
                if f.type is bool
                else f.default
            )
            hint = descriptions.get(f.name, "")
            if default is not None:
                hint = (hint + ". " if hint else "") + f"По умолчанию {default}"
            group.add_argument("--" + f.name.replace("_", "-"), help=hint, **kw)
    args = p.parse_args(argv)
    try:
        if args.replay:
            previous, files = load_experiment(args.replay)
            values = asdict(Experiment.parse(previous["settings"]))
        else:
            values = json.loads(args.settings.read_text()) if args.settings else {}
            files = {}
        if not isinstance(values, dict):
            raise ValueError("Проверьте файл настроек")
        values = asdict(Experiment.parse(values))
        for name, cls in (
            ("column", ColumnConfig),
            ("optics", OpticsConfig),
            ("receiver", Receiver),
        ):
            for f in fields(cls):
                value = getattr(args, f.name)
                if value is not None:
                    values.setdefault(name, {})[f.name] = value
        if args.frames is not None:
            values["frames"] = args.frames
        cfg = Experiment.parse(values)

        def progress(stage, done, total):
            if (
                done == int(done)
                or stage.startswith("MBS")
                and abs((done * cfg.column.cells) % 1) < 1e-10
            ):
                print(f"{stage} · {int(done)}/{total}", flush=True)

        if args.replay:
            result = replay(cfg, previous, files, progress=progress)
        else:
            result = calculate(
                cfg,
                progress=progress,
                files=files,
                cache=ROOT / ".cirrus-cache/column" if args.cache else None,
            )
    except (ValueError, RuntimeError, ArithmeticError, OSError) as exc:
        p.error(str(exc))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    args.out.with_suffix(".zip").write_bytes(bundle(result, files))
    for f in result["frames"]:
        k = cfg.column.cells // 2
        print(
            f"{f['time_s']:g} с   {f['z_m'][k]:.1f} м   IWC {f['iwc_mg_m3'][k]:.4g} мг/м³   "
            f"S {f['s_sr'][k]} ср   невязка воды {f['balance']['water_residual_kg_m2']:.3g} кг/м²"
        )


if __name__ == "__main__":
    main()
