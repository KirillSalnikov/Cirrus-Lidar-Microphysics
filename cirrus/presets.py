"""Read-only previews of implicit model inputs. The solvers still receive None."""

from dataclasses import replace
from functools import lru_cache
from types import SimpleNamespace
from urllib.parse import parse_qsl

import numpy as np

from .atlid import equivalent_radius, upper_intervals, upper_radii
from .column import ColumnConfig, flight_population
from .column_air import columns, profile
from .parcel_model import ParcelConfig
from .parcel_web import validate_work
from .spacing import poisson_mean


@lru_cache(maxsize=12)
def _spectrum(case, selection, calibrate, mass_source):
    """Reuse the OAP quantile and the exact calibration pilot across heights."""
    cfg = ColumnConfig(case=case, selection=selection, calibrate=calibrate, mass_source=mass_source)
    pop = flight_population(cfg, columns()[case][selection])
    return float(pop.quantile_um([0.5])[0]), float(pop.n)


def settings_preview(query):
    pairs = parse_qsl(query, strict_parsing=True, max_num_fields=20)
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Повтор параметра профиля")
    mode = values.pop("mode", "")
    adjustments = {"delta_t_k", "rhi_pct", "wind_m_s"}
    common = {"case", "selection", "uniform", "source", "vertical"} | adjustments
    work = {"width_m", "duration_s", "grid", "dt_s", "frames", "growth"}
    extra = {
        "parcel": {"offset_m", "calibrate", "mass_source", "concentration_l"} | work,
        "column": {"cells", "dz_m", "boundary"},
    }
    if mode not in extra or values.keys() - common - extra[mode]:
        raise ValueError("Неизвестный параметр профиля")
    for key in values.keys() & {"uniform", "calibrate"}:
        if values[key] not in ("true", "false"):
            raise ValueError("Ожидалось логическое значение")
        values[key] = values[key] == "true"
    numbers = {"offset_m", "cells", "dz_m", "concentration_l"} | (work - {"growth"})
    for key in values.keys() & numbers:
        values[key] = (int if key in {"cells", "grid", "frames"} else float)(values[key])
    overrides = {key: float(values.pop(key)) for key in adjustments & values.keys()}

    if mode == "parcel":
        cfg = ParcelConfig(**values)
        air, i = cfg.profile()
        rhi = air.rhi[i]
    else:
        cfg = ColumnConfig(**values)
        air = profile(cfg)
        # With an even number of layers the flight lies between the two middle cells.
        rhi = np.interp(air.obs["altitude_m"], air.z, air.rhi)
    obs = air.obs
    result = dict(
        concentration_l=obs["n_m3"] / 1000,
        wind_m_s=0.0 if mode == "column" and cfg.boundary == "closed" else obs["wind_m_s"],
        rhi_pct=float(100 * rhi),
        rhi_min_pct=float(100 * air.rhi.min()),
        rhi_max_pct=float(100 * air.rhi.max()),
    )
    # Keep automatic fields anchored to the unmodified observation, even
    # when previewing a manually specified humidity or temperature correction.
    adjusted = replace(cfg, **overrides)
    if adjusted == cfg:
        actual = air
    else:
        try:
            actual = adjusted.profile()[0] if mode == "parcel" else profile(adjusted)
        except ValueError:
            actual = None
            result["air_error"] = "Поправка выводит температуру или влажность за пределы модели."
    if actual is not None:
        result.update(
            initial_min_pct=float(100 * actual.rhi.min()),
            initial_max_pct=float(100 * actual.rhi.max()),
        )
    if mode == "parcel":
        try:
            validate_work(cfg)
        except ValueError as exc:
            result["work_error"] = str(exc)
        median, n = _spectrum(cfg.case, cfg.selection, cfg.calibrate, cfg.mass_source)
        if cfg.calibrate and cfg.concentration_l is not None:
            median *= np.cbrt(n / (cfg.concentration_l * 1000))
        result.update(
            median_um=float(median),
            local_l=float(air.n[i] / 1000),
            reference_neighbor_mm=1e3 * poisson_mean(air.n[i]) if air.n[i] else None,
            temperature_k=float(air.t[i]),
            pressure_pa=float(air.p[i]),
        )
        if actual is not None:
            result.update(
                local_wind_m_s=float(actual.wind[i]),
                initial_temperature_k=float(actual.t[i]),
                initial_rhi_pct=float(100 * actual.rhi[i]),
            )
    else:
        ztop = 0.5 * cfg.cells * cfg.dz_m
        levels, weights = upper_intervals(obs, ztop)
        radii = upper_radii(SimpleNamespace(config=cfg, air=air), levels, None)
        result.update(
            above_tau=float(np.interp(ztop, obs["level_m"], obs["tau_ice_above"])),
            halo_um=equivalent_radius(radii, weights),
        )
    return result
