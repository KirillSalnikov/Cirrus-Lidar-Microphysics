"""A stationary solenoidal velocity field at the dissipation scale, in SI.

This is a synthetic field evaluated on unperturbed settling paths, not a DNS.
The translational response is linearized around the steady vertical slip.
"""

from functools import lru_cache

import numpy as np

from .air import RHO_ICE, G
from .physics import DELTA

MODES = 32


def scales(air, epsilon):
    if not epsilon:
        return None
    nu = air.viscosity / air.density
    return {
        "eta_m": (nu**3 / epsilon) ** 0.25,
        "tau_s": np.sqrt(nu / epsilon),
        "u_m_s": (nu * epsilon) ** 0.25,
        "epsilon_m2_s3": epsilon,
        "modes": MODES,
    }


@lru_cache(maxsize=48)
def modes(air, epsilon, seed):
    """Random wave directions, transverse polarizations and stationary phases."""
    scale = scales(air, epsilon)
    rng = np.random.default_rng([147228, seed])

    def unit(v):
        return v / np.linalg.norm(v, axis=1)[:, None]

    direction = unit(rng.normal(size=(MODES, 3)))
    pol = unit(np.cross(direction, rng.normal(size=direction.shape)))
    k = direction / scale["eta_m"]
    amplitude = pol * (np.sqrt(2 / MODES) * scale["u_m_s"])
    frequency = rng.normal(size=MODES) / scale["tau_s"]
    phase = rng.uniform(0, 2 * np.pi, size=MODES)
    return k, amplitude, frequency, phase


def cross(a, b):
    # Avoid per-step axis machinery in numpy.cross.
    x, y, z = a.T
    i, j, k = b.T
    return np.column_stack((y * k - z * j, z * i - x * k, x * j - y * i))


class Flow:
    def __init__(self, air, epsilon, seed, xyz, speed, diameter):
        k, amp, freq, phase = modes(air, epsilon, seed)
        self.phase = xyz @ k.T + phase
        self.rate = freq - speed[:, None] * k[:, 2]
        self.amplitude = amp
        self.gradient = -(amp[:, :, None] * k[:, None, :]).reshape(MODES, 9)
        self.speed = speed
        # The transverse and longitudinal derivatives of the drag are F/W
        # and dF/dW. Solve the forced linear ODE mode by mode in steady state.
        self.tau = speed / (G * (1 - air.density / RHO_ICE))
        slope = 1 + 1 / (1 + DELTA * np.sqrt(air.viscosity / (air.density * diameter * speed)))
        self.vertical_tau = self.tau / slope
        self.response = []
        for t in (self.tau, self.vertical_tau):
            arg = t[:, None] * self.rate
            q = arg / (1 + arg**2)
            self.response.append((-arg * q, q))
        # Interpolate velocity and gradient, not the orientation. A substep spans
        # at most 0.16 radians of the fastest mode or 0.5 ms.
        self.interval = min(0.0005, 0.16 / max(1, np.max(abs(self.rate))))
        self.reset()

    def reset(self):
        self.idx = -1

    def evaluate(self, t):
        """Columns 0:3 are u', 3:6 the slip v-u, 6:15 the gradient of u'."""
        phase = self.phase + t * self.rate
        c, s = np.cos(phase), np.sin(phase)
        u = c @ self.amplitude
        a, b = self.response[0]
        horizontal = (a * c + b * s) @ self.amplitude[:, :2]
        a, b = self.response[1]
        vertical = (a * c + b * s) @ self.amplitude[:, 2] - self.speed
        return np.column_stack((u, horizontal, vertical, s @ self.gradient))

    def at(self, t):
        x = t / self.interval
        i = int(x)
        if i != self.idx:
            self.lo = (
                self.hi if self.idx >= 0 and i == self.idx + 1 else self.evaluate(i * self.interval)
            )
            self.hi = self.evaluate((i + 1) * self.interval)
            self.idx = i
        return self.lo + (x - i) * (self.hi - self.lo)

    def torque(self, t, n, k, zeta, shape):
        sample = self.at(t)
        slip = sample[:, 3:6] / self.speed[:, None]
        gradient = sample[:, 6:].reshape(-1, 3, 3)
        operator = (0.5 * (1 + shape))[:, None] * np.einsum("ijk,ik->ij", gradient, n)
        operator += (0.5 * (shape - 1))[:, None] * np.einsum("ijk,ij->ik", gradient, n)
        return cross(n, (k * np.sum(n * slip, axis=1))[:, None] * slip + zeta[:, None] * operator)

    def diagnostics(self, t):
        sample = self.at(t)
        velocity, slip = sample[:, :3], sample[:, 3:6]
        return {
            "air_fluctuation_m_s": np.linalg.norm(velocity, axis=1),
            "slip_tilt_deg": np.rad2deg(
                np.arctan2(np.linalg.norm(slip[:, :2], axis=1), -slip[:, 2])
            ),
            "slip_m_s": np.linalg.norm(slip, axis=1),
            "gradient_norm_s_1": np.linalg.norm(sample[:, 6:], axis=1),
        }
