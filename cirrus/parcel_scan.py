"""Re-evaluate the virtual beam on the unrounded trajectories of a completed run."""

import csv
from dataclasses import asdict, replace
import io
import json
from zipfile import ZipFile, BadZipFile

import numpy as np

from .parcel_model import ParcelConfig
from .parcel_optics import probe_values

BEAM = ("probe_mm", "probe_x_mm", "probe_y_mm")


def source_settings(source):
    try:
        with ZipFile(source) as archive:
            return source_settings_from_zip(archive)
    except (BadZipFile, KeyError, UnicodeDecodeError) as exc:
        raise ValueError("Нужен ZIP трёхмерной пробы с исходными параметрами") from exc


def rescan(cfg, source, files, *, cancel=None, progress=None):
    """Only the beam axis and radius may differ. Never regenerate gas or particles."""
    from .parcel import encode_field

    try:
        with ZipFile(source) as archive:
            data = json.loads(archive.read("parcel.json"))
            old = ParcelConfig.parse(data["settings"])
            if data["format"] != 1 or old != source_settings_from_zip(archive):
                raise ValueError("Не совпадают параметры пробы и траекторий")
            if replace(old, **{name: getattr(cfg, name) for name in BEAM}) != cfg:
                raise ValueError("Для повторного сканирования меняйте только радиус и ось пучка")
            data["settings"] = asdict(cfg)
            fields = archive.read("fields.npz")
            raw = io.StringIO(archive.read("trajectories.csv").decode())
    except (BadZipFile, KeyError, UnicodeDecodeError) as exc:
        raise ValueError("Нужен ZIP трёхмерной пробы с траекториями и сеткой") from exc
    reader = csv.DictReader(raw)
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=reader.fieldnames)
    writer.writeheader()
    maps = []
    for i, frame in enumerate(data["frames"]):
        if cancel is not None and cancel.is_set():
            raise InterruptedError
        particles = frame["particles"]
        n = len(particles["id"])
        rows = [next(reader, None) for _ in range(n)]
        if any(
            not row or int(row["id"]) != key or float(row["time_s"]) != frame["stats"]["time_s"]
            for row, key in zip(rows, particles["id"], strict=True)
        ):
            raise ValueError("Таблица не соответствует моментам времени или номерам кристаллов")

        def column(name):
            return np.fromiter((float(row[name]) for row in rows), float, count=n)

        x = np.column_stack([column(k + "_m") for k in "xyz"])
        weight, a, b, raster, summary = probe_values(
            cfg,
            x,
            column("ext_m2"),
            column("beta_co_m2_sr_inv"),
            column("beta_cross_m2_sr_inv"),
            data["scan_pixels"],
        )
        frame["stats"].update(summary)
        particles["beam_Mm_inv_sr_inv"] = np.round((a + b) * 1.0e6, 11).tolist()
        frame["maps"]["scan"] = encode_field(raster * 1e6)
        maps.append(raster)
        for row, w, u, v in zip(rows, weight, a, b, strict=True):
            row.update(probe_weight_m_inv2=w, probe_co_m_inv_sr_inv=u, probe_cross_m_inv_sr_inv=v)
        writer.writerows(rows)
        if progress:
            progress(i + 1, len(data["frames"]))
    if next(reader, None) is not None:
        raise ValueError("В таблице есть посторонние записи")
    files["trajectories.csv"] = output.getvalue().encode()
    if old.probe_mm != cfg.probe_mm:
        with np.load(io.BytesIO(fields), allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files if key != "scan_m_inv_sr_inv"}
        rebuilt = io.BytesIO()
        np.savez(rebuilt, **arrays, scan_m_inv_sr_inv=np.asarray(maps))
        fields = rebuilt.getvalue()
    files["fields.npz"] = fields
    return data


def source_settings_from_zip(archive):
    return ParcelConfig.parse(json.loads(archive.read("settings.json")))
