"""Truncated number distribution of maximum 3-D chord D, in micrometres."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammainc, gammaincc, gammainccinv, gammaincinv

MIN_UM, MAX_UM = 15.0, 10000.0


@dataclass(frozen=True)
class Gamma:
    median: float
    k: float
    theta: float

    def norm(self, k):
        return gammainc(k, MAX_UM / self.theta) - gammainc(k, MIN_UM / self.theta)

    def above(self, d):
        """Survival probability, evaluated without subtracting two nearly equal CDFs."""
        return np.clip(
            (
                gammaincc(self.k, np.clip(d, MIN_UM, MAX_UM) / self.theta)
                - gammaincc(self.k, MAX_UM / self.theta)
            )
            / self.norm(self.k),
            0,
            1,
        )

    def quantile(self, u, order=0):
        """Multiplication by D**order shifts k without changing theta or the bounds."""
        k = self.k + order
        z = self.norm(k)
        u = np.asarray(u, dtype=float)
        left = gammainc(k, MIN_UM / self.theta) + u * z
        right = gammaincc(k, MAX_UM / self.theta) + (1 - u) * z
        # The upper tail can be much smaller than the floating-point spacing at 1.
        low = left <= 0.5
        x = np.empty_like(u)
        x[low] = gammaincinv(k, left[low])
        x[~low] = gammainccinv(k, right[~low])
        return np.where(
            u <= 0, MIN_UM, np.where(u >= 1, MAX_UM, np.clip(x * self.theta, MIN_UM, MAX_UM))
        )

    @property
    def second(self):
        return self.theta**2 * self.k * (self.k + 1) * self.norm(self.k + 2) / self.norm(self.k)

    def guided(self, rng, n):
        use_area = rng.random(n) < 0.8
        u = rng.random(n)
        d = np.empty(n)
        for mask, order in ((use_area, 2), (~use_area, 0)):
            d[mask] = self.quantile(u[mask], order)
        return d, 1 / (0.2 + 0.8 * d**2 / self.second)


@lru_cache(maxsize=128)
def distribution(median, k):
    if not 0.5 <= k <= 20:
        raise ValueError("Форма гамма-распределения k должна быть от 0,5 до 20")
    if median is None:
        return None
    if not 20 <= median <= 2000:
        raise ValueError("Медиана D50 должна быть от 20 до 2000 мкм")

    def residual(log_theta):
        theta = np.exp(log_theta)
        lower = gammainc(k, MIN_UM / theta)
        return (gammainc(k, median / theta) - lower) / (gammainc(k, MAX_UM / theta) - lower) - 0.5

    scale = np.exp(brentq(residual, np.log(MIN_UM / (k + 4)), np.log(1.0e7)))
    return Gamma(median, k, float(scale))
