"""Matched forcing and thermodynamics of a shallow anelastic column, in SI."""

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .air import Air, RD, RV, saturation_ice

EPS = RD / RV
CP = 1004.0
SOURCES = ("xmet", "faam_q", "faam_e", "legacy")
VERTICAL = ("moments", "iwc", "constant")
PROFILE = Path(__file__).resolve().parents[1] / "data/columns.json"


@lru_cache(maxsize=1)
def columns():
    return json.loads(PROFILE.read_text())


@lru_cache(maxsize=1)
def variability():
    data = json.loads(PROFILE.with_name("column_stats.json").read_text())
    if data["sha256"] != columns()["sha256"]:
        raise ValueError("Разные версии сводных профилей и квартилей наблюдений")
    return data


def specific_to_pressure(q, p):
    """Specific humidity uses total moist mass in the denominator."""
    return p * q / (EPS + (1 - EPS) * q)


def mixing_ratio(e, p):
    """Water vapour per unit *dry* mass, the conserved tracer."""
    return EPS * e / (p - e)


def humidity(t, p, rv):
    return p * rv / ((EPS + rv) * saturation_ice(t))


@dataclass
class Profile:
    z: np.ndarray
    dz: float
    t: np.ndarray
    p: np.ndarray
    rv: np.ndarray
    rho: np.ndarray
    pi: np.ndarray
    wind: np.ndarray
    n: np.ndarray
    size_factor: np.ndarray
    obs: dict
    reference: dict

    @property
    def rhi(self):
        return humidity(self.t, self.p, self.rv)

    def air(self, i):
        return Air(self.t[i], self.p[i], self.z[i], self.wind[i], self.rhi[i])


def population_profile(config, obs, offsets):
    """Local number per m³ and linear size relative to the OAP spectrum.

    With fixed shape fractions, mass scales as ND³ and extinction as ND².
    Only the *ratios* of retrieved moments to their flight values are used.
    """
    level = obs["level_m"]
    origin = level.index(0)
    n0 = obs["n_m3"] if config.concentration_l is None else 1e3 * config.concentration_l
    n = np.full_like(offsets, n0, dtype=float)
    scale = np.ones_like(n)
    if config.uniform:
        return n, scale

    def relative(key):
        x = obs[key]
        if x[origin] <= 0:
            raise ValueError("Нет положительной опорной величины на высоте самолёта")
        return np.interp(offsets, level, x) / x[origin]

    ice = relative("ice_kg_m3")
    if np.any(ice < 0):
        raise ValueError("Отрицательная ледность в профиле")
    present = ice > 0
    if config.vertical == "moments":
        ext = relative("alpha_m_inv")
        if np.any((ext <= 0) & present) or np.any((ext != 0) & ~present):
            raise ValueError("Ледность и экстинкция несовместимы для оценки двух моментов")
        np.divide(ice, ext, out=scale, where=present)
    elif config.vertical == "constant":
        scale[present] = np.cbrt(ice[present])
    elif config.vertical != "iwc":
        raise ValueError("Неизвестный профиль концентрации")
    n *= ice / scale**3
    return n, scale


def profile(config, *, offsets=None):
    obs = columns()[config.case][config.selection]
    z = (
        (np.arange(config.cells) - (config.cells - 1) / 2) * config.dz_m
        if offsets is None
        else np.asarray(offsets, dtype=float)
    )
    levels = obs["level_m"]
    if np.any(np.abs(z) > 500) or np.any(np.diff(z) < 0):
        raise ValueError("Высоты должны возрастать в пределах ±500 м от самолёта")

    def at(k):
        return np.interp(z, levels, obs[k])

    if config.source == "xmet":
        # Aggregate the prognostic variables. Diagnose saturation just once.
        t, p = at("temperature"), at("pressure")
        e = specific_to_pressure(at("specific_humidity"), p)
    else:
        t, p = at("faam_temperature"), at("faam_pressure")
        # Transfer at each matched observation first. Preserve the resulting
        # mean RH over ice at each level, then reconstruct a single gas state.
        key = {"faam_q": "pair_q_rhi", "faam_e": "pair_e_rhi", "legacy": "pair_rhi"}
        e = at(key[config.source]) * saturation_ice(t)
    if config.rhi_pct is not None:
        e = config.rhi_pct * 0.01 * saturation_ice(t)
    t = t + config.delta_t_k  # at fixed pressure and vapour abundance
    if config.uniform:
        t, p, e = (np.full_like(z, np.interp(0, z, v)) for v in (t, p, e))
    rv = mixing_ratio(e, p)
    rho = (p - e) / (RD * t)
    pi = (p / 1e5) ** (RD / CP)
    # A constant dry-air mass flux avoids spurious changes of a uniform tracer.
    w = obs["wind_m_s"] if config.wind_m_s is None else config.wind_m_s
    if config.boundary == "closed":
        w = 0.0
    wind = w * np.interp(0, z, rho) / rho
    n, size_factor = population_profile(config, obs, z)
    reference = {
        k: at(k)
        for k in (
            "ice_kg_m3",
            "alpha_m_inv",
            "beta_m_inv_sr_inv",
            "mie_m_inv_sr_inv",
            "ray_m_inv_sr_inv",
            "other_m_inv",
        )
    }
    out = Profile(
        z + obs["altitude_m"], config.dz_m, t, p, rv, rho, pi, wind, n, size_factor, obs, reference
    )
    for i in range(len(t)):
        out.air(i)  # same validity tests as for a single air parcel
    return out
