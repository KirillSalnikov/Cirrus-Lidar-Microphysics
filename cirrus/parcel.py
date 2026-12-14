"""Run a 3-D ice particle experiment and export the complete trajectories and fields."""

import argparse
import base64
import csv
from dataclasses import asdict, fields
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

from . import habits
from .lidar import ROOT
from .parcel_flow import wrap
from .parcel_model import ParcelConfig, Parcel, count_dispersion
from .parcel_optics import diagnose
from .spacing import image, poisson_mean, uniform_mean

EVENTS = ("time_s", "event", "id", "survivor", "mass_kg")


def encode_field(y):
    """16-bit preview only. Full precision is retained in fields.npz."""
    lo, hi = float(y.min()), float(y.max())
    u = (
        np.rint((y - lo) * (65535 / (hi - lo))).astype("<u2")
        if hi > lo
        else np.zeros(y.shape, "<u2")
    )
    return [lo, hi, base64.b64encode(u.tobytes()).decode("ascii")]


def _mean(values):
    return float(np.mean(values)) if len(values) else None


def _ensure_frame(f):
    b = f.balance()
    if (
        not np.all(np.isfinite(list(b.values())))
        or max(b["water_relative"], b["heat_relative"]) > 1e-10
    ):
        raise ArithmeticError("Не замкнут баланс воды или тепла")
    if len(f.p.ids) + len(f.events) != f.n0 or not np.all(f.p.m > 0):
        raise ArithmeticError("Нарушен баланс числа или массы кристаллов")
    return b


def frame_data(f, cancel=None):
    balance = _ensure_frame(f)
    p = f.p
    g = f.cfg.grid
    n = len(p.ids)
    x = wrap(p.x, f.L)
    centered = x - f.L / 2
    displacement = p.x - f.L / 2
    d, j = f.distances()
    valid = n > 1
    other = p.ids[j] if valid else np.full(n, -1)
    delta = image(x[j] - x, f.L) if valid else np.zeros_like(x)
    through = np.any(abs(delta - (x[j] - x)) > f.L * 0.5, axis=1) if valid else np.zeros(n, bool)
    theory = poisson_mean(n / f.volume)
    t, vapor, rhi = f.gas.scalars(f.y)
    air = f.flow.centers(f.time)
    cell = np.minimum((x / f.h).astype(int), g - 1)
    counts = np.bincount(np.ravel_multi_index(tuple(cell.T), (g,) * 3), minlength=g**3).reshape(
        (g,) * 3
    )
    flux, rate = f.diagnostic(cancel)
    optical = diagnose(f)
    summary = dict(
        time_s=f.time,
        count=n,
        concentration_l=n / (f.volume * 1e3),
        ice_mg_m3=float(p.m.sum() * 1e6 / f.volume),
        mean_diameter_um=_mean(p.s.d * 1e6),
        mean_distance_mm=_mean(d * 1e3) if valid else None,
        min_distance_mm=float(1e3 * d.min()) if valid else None,
        median_distance_mm=float(np.median(d) * 1e3) if valid else None,
        volume_spacing_mm=1e3 * f.L / n ** (1 / 3) if n else None,
        uniform_periodic_mm=1e3 * uniform_mean(n, f.L) if valid else None,
        poisson_realized_mm=1e3 * theory if theory else None,
        distance_ratio=float(d.mean() / theory) if valid else None,
        dispersion=count_dispersion(x, f.L),
        periodic_links=int(through.sum()),
        neighbor_pairs=flux.pairs,
        mean_rhi_pct=float(rhi.mean() * 100),
        min_rhi_pct=float(rhi.min() * 100),
        max_rhi_pct=float(rhi.max() * 100),
        rhi_std_pct=float(rhi.std() * 100),
        mean_t_k=float(t.mean()),
        min_t_k=float(t.min()),
        max_t_k=float(t.max()),
        max_self_correction_pct=float(100 * np.max(abs(flux.sampled - flux.ambient), initial=0)),
        max_correction_pct=float(100 * np.max(abs(flux.effective - flux.ambient), initial=0)),
        growth_kg_s=float(rate.sum()),
        steps=f.steps,
        stuck=sum(e["event"] == "stick" for e in f.events),
        sublimated=sum(e["event"] == "sublimate" for e in f.events),
        **balance,
        **optical.summary,
    )
    # The browser only needs enough digits to track and inspect the scene.
    # Preserve the unrounded arrays for the trajectory table below.
    preview = dict(
        id=p.ids.tolist(),
        kind=p.s.kind.tolist(),
        aspect=p.s.r.tolist(),
        q=p.s.q.tolist(),
        x_mm=np.round(1e3 * displacement, 7).tolist(),
        v_mm_s=np.round(p.v * 1e3, 7).tolist(),
        diameter_um=np.round(1e6 * p.s.d, 7).tolist(),
        mass_ng=np.round(1e12 * p.m, 10).tolist(),
        growth_ng_s=np.round(1e12 * rate, 11).tolist(),
        speed_mm_s=np.round(1e3 * p.speed, 6).tolist(),
        next=j.tolist(),
        distance_mm=np.round(d * 1e3, 7).tolist() if valid else [None] * n,
        periodic=through.tolist(),
        sampled_pct=np.round(100 * (1 + flux.sampled), 10).tolist(),
        rhi_pct=np.round(100 * (1 + flux.ambient), 10).tolist(),
        effective_pct=np.round(100 * (1 + flux.effective), 10).tolist(),
        beam_Mm_inv_sr_inv=np.round((optical.probe_co + optical.probe_cross) * 1e6, 11).tolist(),
    )
    raw = dict(
        temperature_k=t,
        vapor_kg_m3=vapor,
        rhi_pct=rhi * 100,
        counts=counts.astype(np.int32),
        air_m_s=air,
        scan_m_inv_sr_inv=optical.raster,
    )
    maps = dict(
        rhi=encode_field(rhi * 100),
        temperature=encode_field(t),
        counts=encode_field(counts),
        wind=encode_field(air[..., 2]),
        scan=encode_field(optical.raster * 1e6),
    )
    frame = dict(stats=summary, particles=preview, maps=maps)
    # Coordinates are relative to the original centre. The final three lab
    # coordinates include mean wind but no periodic jumps.
    table = dict(
        time_s=np.full(n, f.time),
        id=p.ids,
        habit=np.asarray(habits.NAMES)[p.s.kind],
        x_m=centered[:, 0],
        y_m=centered[:, 1],
        z_m=centered[:, 2],
        unwrapped_x_m=displacement[:, 0],
        unwrapped_y_m=displacement[:, 1],
        unwrapped_z_m=displacement[:, 2],
        lab_z_m=displacement[:, 2] + f.air.w * f.time,
        vx_m_s=p.v[:, 0],
        vy_m_s=p.v[:, 1],
        vz_m_s=p.v[:, 2],
        lab_vz_m_s=p.v[:, 2] + f.air.w,
        terminal_m_s=p.speed,
        tau_horizontal_s=p.tau[:, 0],
        tau_vertical_s=p.tau[:, 2],
        diameter_m=p.s.d,
        aspect=p.s.r,
        q=p.s.q,
        mass_kg=p.m,
        area_m2=p.area,
        capacitance_m=p.cap,
        nearest_id=[int(k) if k >= 0 else None for k in other],
        distance_m=d if valid else [None] * n,
        gap_lower_m=np.maximum(0, d - 0.5 * (p.s.d + p.s.d[j])) if valid else [None] * n,
        neighbor_dx_m=delta[:, 0] if valid else [None] * n,
        neighbor_dy_m=delta[:, 1] if valid else [None] * n,
        neighbor_dz_m=delta[:, 2] if valid else [None] * n,
        periodic=through.astype(int),
        sampled_rhi_pct=100 * (1 + flux.sampled),
        rhi_pct=100 * (1 + flux.ambient),
        effective_rhi_pct=100 * (1 + flux.effective),
        growth_kg_s=rate,
        beta_co_m2_sr_inv=optical.co,
        beta_cross_m2_sr_inv=optical.cross,
        ext_m2=optical.ext,
        outside_table=optical.clipped.astype(int),
        probe_weight_m_inv2=optical.weight,
        probe_co_m_inv_sr_inv=optical.probe_co,
        probe_cross_m_inv_sr_inv=optical.probe_cross,
        atlid_co_photons=optical.atlid_co,
        atlid_cross_photons=optical.atlid_cross,
    )
    return frame, raw, table


def calculate(cfg, *, files=None, progress=None, cancel=None):
    parcel = Parcel(cfg)
    snapshots = []
    arrays = {}
    if files is not None:
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
    for i, f in enumerate(parcel.states(progress, cancel)):
        frame, raw, table = frame_data(f, cancel)
        snapshots.append(frame)
        if files is not None:
            if i == 0:
                writer.writerow(table)
            writer.writerows(zip(*table.values(), strict=True))
            for key, values in raw.items():
                arrays.setdefault(key, []).append(values)
    events = sorted(parcel.events, key=lambda e: e["time_s"])
    data = dict(
        format=1,
        settings=asdict(cfg),
        meta=parcel.meta,
        labels=habits.LABELS,
        scan_pixels=len(raw["scan_m_inv_sr_inv"]),
        frames=snapshots,
        events=events,
        steps=parcel.steps,
        min_dt_s=parcel.smallest_dt,
        max_dt_s=parcel.largest_dt,
        limited_steps=parcel.limited_steps,
        max_iterations=parcel.max_iterations,
        max_limited_area=parcel.max_limited_area,
    )
    if cancel is not None and cancel.is_set():
        raise InterruptedError
    if files is not None:
        files["trajectories.csv"] = stream.getvalue().encode()
        buff = io.BytesIO()
        np.savez(
            buff,
            time_s=np.array([v["stats"]["time_s"] for v in snapshots]),
            centers_m=(np.arange(cfg.grid) + 0.5) * parcel.h - parcel.L / 2,
            scan_centers_m=((np.arange(data["scan_pixels"]) + 0.5) / data["scan_pixels"] - 0.5)
            * parcel.L,
            **{name: np.asarray(values) for name, values in arrays.items()},
        )
        files["fields.npz"] = buff.getvalue()
    return data


def json_bytes(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def csv_bytes(rows, names):
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=names)
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode()


def bundle(data, files):
    """Deterministic archive. The same inputs produce byte-identical runs locally."""
    output = io.BytesIO()
    stats = [frame["stats"] for frame in data["frames"]]
    parts = {
        "settings.json": json_bytes(data["settings"]),
        "parcel.json": json_bytes(data),
        "summary.csv": csv_bytes(stats, list(stats[0])),
        "events.csv": csv_bytes(data["events"], EVENTS),
        **files,
    }
    if (ROOT / "PARCEL.md").is_file():
        parts["PARCEL.md"] = (ROOT / "PARCEL.md").read_bytes()
    with ZipFile(output, "w") as archive:
        for name, value in parts.items():
            archive.writestr(ZipInfo(name), value, compress_type=ZIP_DEFLATED, compresslevel=5)
    return output.getvalue()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Трёхмерная проба перистого облака и сигнал на 355 нм"
    )
    parser.add_argument(
        "--rescan",
        type=Path,
        help="Пересчитать пробный пучок по готовому ZIP без повторной интеграции",
    )
    parser.add_argument("--out", type=Path, default=Path("parcel"), help="Путь к архиву ZIP")
    parser.add_argument(
        "--settings", type=Path, help="Исходный файл settings.json из предыдущего опыта"
    )
    hints = dict(
        case="Пролёт verify2 или verify6",
        concentration_l="Заменить концентрацию на высоте самолёта, л⁻¹",
        width_m="Ребро пробы в метрах",
        epsilon="Параметр спектра скорости, м²/с³. Ноль отключает турбулентность",
        cluster="Стандартное отклонение логарифма начальной плотности. Ноль для однородной пробы",
        grid="Число ячеек вдоль одной оси",
        duration_s="Продолжительность в секундах",
        dt_s="Верхняя граница шага в секундах",
        growth="Закон роста facets, similar, mesh или off",
        settling="Гравитационное оседание относительно воздуха",
        coupling="Обмен паром local, grid или mixed",
        rhi_rms_pct="Начальные флуктуации RHᵢ в процентных пунктах",
        probe_mm="Радиус 1/e² пробного пучка в миллиметрах",
        offset_m="Высота относительно самолёта, м",
    )
    for f in fields(ParcelConfig):
        kw = (
            {"action": argparse.BooleanOptionalAction}
            if f.type is bool
            else {"type": f.type if f.type in (int, str) else float}
        )
        hint = hints.get(f.name, "")
        if f.default is not None:
            hint += (" · " if hint else "") + f"по умолчанию {f.default}"
        parser.add_argument(
            "--" + f.name.replace("_", "-"), **kw, help=hint, default=argparse.SUPPRESS
        )
    args = vars(parser.parse_args(argv))
    settings = args.pop("settings")
    rescan_path = args.pop("rescan")
    out = args.pop("out")
    try:
        from .parcel_scan import rescan, source_settings

        if rescan_path and settings:
            raise ValueError("Параметры для --rescan берутся из архива, без --settings")
        values = (
            asdict(source_settings(rescan_path))
            if rescan_path
            else (json.loads(settings.read_text()) if settings else {})
        )
        if not isinstance(values, dict):
            raise ValueError("Ожидался объект с параметрами опыта")
        cfg = ParcelConfig.parse({**values, **args})
        files = {}
        data = rescan(cfg, rescan_path, files) if rescan_path else calculate(cfg, files=files)
        raw = bundle(data, files)
        out = out if out.suffix == ".zip" else out.with_name(out.name + ".zip")
        if rescan_path and out.resolve() == rescan_path.resolve():
            raise ValueError("Укажите другой путь --out, чтобы сохранить исходную пробу")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(raw)
    except (OSError, ValueError, ArithmeticError) as exc:
        parser.error(str(exc))
    end = data["frames"][-1]["stats"]
    print(
        f"{out} · {end['count']} кристаллов · {end['concentration_l']:.4f} л⁻¹ · {data['steps']} шагов"
    )
    if end["mean_distance_mm"] is not None:
        print(f"Среднее расстояние до соседа {end['mean_distance_mm']:.5f} мм")
    print(f"Пробный пучок {end['probe_return_m_inv_sr_inv'] * 1e6:.5g} Мм⁻¹ ср⁻¹")
    print(f"Вклад пробы в ATLID {end['atlid_cube_photons']:.6g} фотона за импульс")


if __name__ == "__main__":
    main()
