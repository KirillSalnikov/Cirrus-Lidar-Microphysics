"""Air properties in SI. RHi is a ratio to ice saturation, not percent."""

from dataclasses import dataclass

import numpy as np

RD, RV, LS, RHO_ICE, G = 287.05, 461.5, 2.834e6, 917.0, 9.80665


def saturation_ice(t):
    """Murphy & Koop (2005), eq. 7. Kelvin to Pa."""
    return np.exp(9.550426 - 5723.265 / t + 3.53068 * np.log(t) - 0.00728332 * t)


def viscosity(t):
    return 1.716e-5 * (t / 273.15) ** 1.5 * (273.15 + 111) / (t + 111)


def diffusivity(t, p):
    return 2.11e-5 * (t / 273.15) ** 1.94 * (101325 / p)


def conductivity(t):
    return 0.0241 * (t / 273.15) ** 1.5 * (273.15 + 194) / (t + 194)


def growth_coefficient(t, p):
    """Diffusion and latent heat resistances, kg / (m s) per unit supersaturation."""
    thermal = LS / (conductivity(t) * t) * (LS / (RV * t) - 1)
    vapor = RV * t / (diffusivity(t, p) * saturation_ice(t))
    return 4 * np.pi / (thermal + vapor)


@dataclass(frozen=True)
class Air:
    t: float
    p: float
    z: float
    w: float
    rhi: float = 1.0

    def __post_init__(self):
        if not (
            180 <= self.t <= 235.15
            and 3000 < self.p < 60000
            and 0 <= self.rhi <= 2
            and np.isfinite([self.z, self.w]).all()
        ):
            raise ValueError("Air outside the cirrus model domain")

    @property
    def density(self):
        e = self.rhi * saturation_ice(self.t)
        return (self.p - e) / (RD * self.t) + e / (RV * self.t)

    @property
    def viscosity(self):
        return viscosity(self.t)

    @property
    def diffusivity(self):
        return diffusivity(self.t, self.p)

    @property
    def conductivity(self):
        return conductivity(self.t)

    @property
    def growth_coefficient(self):
        """Diffusion and latent heat resistances, kg / (m s) per unit supersaturation."""
        return growth_coefficient(self.t, self.p)
