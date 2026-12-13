"""Inverse CDF sampling of the flight PSD and conditional PHIPS habits."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .air import Air
from .geometry import Shapes, masses, parameters
from .habits import NAMES
from .spectrum import distribution

DATA = Path(__file__).resolve().parents[1] / "data" / "observations.json"


@lru_cache(maxsize=1)
def observations():
    obs = json.loads(DATA.read_text())
    if tuple(obs["phips"]["classes"]) != NAMES:
        raise ValueError("PHIPS table and generator disagree")
    return obs


class Population:
    def __init__(self, case="verify6", calibrate=True, median_um=None, gamma_k=2.0):
        obs = observations()
        flight = obs[case]
        self.case = case
        s = flight["statistics"]
        self.air = Air(
            s["T_C"]["mean"] + 273.15,
            s["p_hPa"]["mean"] * 100,
            s["z_m"]["mean"],
            s["w_m_s"]["mean"],
            s["XMET_RHi_percent"]["mean"] / 100,
        )
        self.iwc = s["IWC_mg_m3"]["mean"] * 1e-6
        psd = flight["psd"]
        self.n = sum(psd["counts_m3"])
        self.cdf = np.cumsum(psd["counts_m3"]) / self.n
        self.cdf[-1] = 1.0
        self.lo, self.hi = np.array(psd["low_um"]), np.array(psd["high_um"])
        bins = obs["phips"]["bins"]
        self.edges = np.array([b["lower_um"] for b in bins[1:]])
        self.habit_cdf = np.cumsum([b["counts"] for b in bins], axis=1, dtype=float)
        self.habit_cdf /= self.habit_cdf[:, -1:]
        self.ar = np.array([b["ar_irregular"] for b in bins])
        self.scale = 1.0
        self.observed_iwc = self.iwc
        self.gamma = distribution(median_um, gamma_k)
        if self.gamma:
            # Keep number concentration and requested physical diameters. Estimate
            # ice content with a separate reproducible, area-weighted pilot.
            pilot, w = self.area_sample(np.random.default_rng(8731), 131072)
            self.iwc = float(self.n * np.mean(masses(pilot) * w))
        elif calibrate:
            # Stratification in PSD quantile reduces noise in the upper tail.
            count = 262144
            pilot = self.sample(np.random.default_rng(8731), count, stratify=True)
            self.scale = np.cbrt(self.iwc / (self.n * masses(pilot).mean()))

    def sample(self, rng, count, stratify=False):
        x = rng.random(count)
        if stratify:
            x = (x + np.arange(count)) / count
        if self.gamma:
            return self.from_diameters(rng, self.gamma.quantile(x))
        i = np.searchsorted(self.cdf, x)
        return self._from_bins(rng, i)

    def area_sample(self, rng, count):
        """Tilt the size-bin probabilities, keeping conditional microphysics intact."""
        if self.gamma:
            d, w = self.gamma.guided(rng, count)
            return self.from_diameters(rng, d), w
        p = np.diff(np.r_[0.0, self.cdf])
        d2 = (self.lo**2 + self.lo * self.hi + self.hi**2) / 3
        ratio = 0.2 + 0.8 * d2 / (p @ d2)
        cdf = np.cumsum(p * ratio)
        cdf[-1] = 1.0
        i = np.searchsorted(cdf, rng.random(count), side="right")
        return self._from_bins(rng, i), 1 / ratio[i]

    def _from_bins(self, rng, i):
        count = len(i)
        nominal = 1.25 * (self.lo[i] + rng.random(count) * (self.hi[i] - self.lo[i]))
        return self.from_diameters(rng, nominal)

    def quantile_um(self, u):
        if self.gamma:
            return self.gamma.quantile(u)
        u = np.asarray(u)
        cdf = np.r_[0.0, self.cdf]
        i = np.minimum(np.searchsorted(self.cdf, u, side="right"), len(self.lo) - 1)
        p = (u - cdf[i]) / (cdf[i + 1] - cdf[i])
        return 1.25 * self.scale * (self.lo[i] + p * (self.hi[i] - self.lo[i]))

    def above_um(self, d):
        if self.gamma:
            return self.gamma.above(d)
        residual = (self.hi - np.asarray(d)[..., None] / (1.25 * self.scale)) / (self.hi - self.lo)
        return np.clip(residual, 0, 1) @ np.diff(np.r_[0.0, self.cdf])

    def from_diameters(self, rng, nominal):
        count = len(nominal)
        row = np.searchsorted(self.edges, nominal, side="right")
        y = rng.random(count)
        kind = np.zeros(count, dtype=np.uint8)
        for col in self.habit_cdf.T[:-1]:
            kind += y >= col[row]
        u, v = rng.random((2, count))
        # Interpolate PHIPS q10, median and q90. Winsorize the two tails.
        a, b, c = self.ar.T
        ar = b[row] + np.clip((u - 0.5) / 0.4, -1, 1) * np.where(
            u < 0.5, b[row] - a[row], c[row] - b[row]
        )
        r, q = parameters(kind, nominal, u, v, ar)
        return Shapes(kind, nominal * (1e-6 * self.scale), r, q)


@lru_cache(maxsize=24)
def describe(pop):
    """Cached PSD quantiles and an independent pilot for projected area and speeds."""
    from .geometry import properties
    from .physics import fall_speed

    pilot, w = pop.area_sample(np.random.default_rng(21638), 65536)
    mass, area, _ = properties(pilot)
    speed = fall_speed(pop.air, pilot.d, mass, area)
    q = pop.quantile_um([0.0, 0.1, 0.5, 0.9, 0.99, 1.0])
    edges = np.geomspace(15, 10000, 42)
    probs = np.maximum(0, -np.diff(pop.above_um(edges)))
    return {
        "source": "gamma" if pop.gamma else "flight",
        "median_um": float(q[2]),
        "d10_um": float(q[1]),
        "d90_um": float(q[3]),
        "d99_um": float(q[4]),
        "min_um": float(q[0]),
        "max_um": float(q[5]),
        "gamma_k": pop.gamma.k if pop.gamma else None,
        "theta_um": pop.gamma.theta if pop.gamma else None,
        "above_1mm": float(pop.above_um(1000)),
        "above_1500um": float(pop.above_um(1500)),
        "above_5mm": float(pop.above_um(5000)),
        "edges_um": edges.tolist(),
        "prob": probs.tolist(),
        "iwc_mg_m3": pop.iwc * 1.0e6,
        "observed_iwc_mg_m3": pop.observed_iwc * 1.0e6,
        "number_m3": pop.n,
        "wind_m_s": pop.air.w,
        "mean_fall_m_s": float(np.mean(w * speed)),
        "fraction_rising": float(np.mean(w * (speed < pop.air.w)) / np.mean(w)),
        "ext_m_1": float(2 * pop.n * np.mean(w * area)),
    }
