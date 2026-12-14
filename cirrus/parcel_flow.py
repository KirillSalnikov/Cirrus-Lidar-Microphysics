"""Periodic incompressible flow, scalar transport and inertial trajectories.

Arrays are cell centred on [0,L)^3 with the x index first. Face fluxes use
exact averages of the same Fourier modes evaluated along particle paths.
The frame translates with the mean vertical wind.
"""

import numpy as np
from scipy.fft import ifftn

from .air import G, RHO_ICE
from .physics import DELTA

AXES = (0, 1, 2)


def wrap(x, L):
    # Floating point remainder of a tiny negative displacement can round to L.
    y = np.remainder(x, L)
    return np.where(y >= L, 0.0, y)


def waves(seed, count=24):
    """Choose one representative of ±k, eight per spherical shell."""
    rng = np.random.default_rng(seed)
    q = np.indices((7, 7, 7)).reshape(3, -1).T - 3
    q = q[(q @ np.array([49, 7, 1])) > 0]
    shell = np.rint(np.linalg.norm(q, axis=1))
    parts = []
    for j in (1, 2, 3):
        pool = q[shell == j]
        parts.append(pool[rng.choice(len(pool), count // 3, replace=False)])
    q = np.vstack(parts)
    a = np.cross(q, rng.normal(size=q.shape))
    a /= np.linalg.norm(a, axis=1)[:, None]
    return q, a, rng.uniform(0, 2 * np.pi, len(a)), rng.normal(size=len(a))


class PeriodicFlow:
    """Truncated k^-5/3 kinetic energy spectrum with a viscous cutoff."""

    def __init__(self, width, grid, epsilon, nu, seed):
        self.width = width
        self.grid = grid
        self.epsilon = epsilon
        self.eta = (nu**3 / epsilon) ** 0.25 if epsilon else None
        self.tau = (nu / epsilon) ** 0.5 if epsilon else None
        self.nu = nu
        q, pol, self.phase, random = waves([seed, 981])
        dk = 2 * np.pi / width
        self.k = q * dk
        norm = np.linalg.norm(self.k, axis=1)
        self.omega = random * epsilon ** (1 / 3) * norm ** (2 / 3)
        energy = 1.5 * epsilon ** (2 / 3) * norm ** (-5 / 3) * dk / 8
        if self.eta:
            energy *= np.exp(-((norm * self.eta) ** 2))
        # 1/2 <|u|²> for one cosine equals |A|²/4.
        self.amplitude = pol * (2 * np.sqrt(energy))[:, None]
        self.rms = np.sqrt(2 * energy.sum())
        self.gradient_scale = np.sqrt(np.sum(2 * energy * norm**2))
        self.peak = np.abs(self.amplitude).sum(axis=0)
        self._indices = tuple((q % grid).T)
        # Each component lives on the positive face of a finite volume.
        # Integrate the cosine across both transverse dimensions exactly.
        transverse = np.sinc(q / grid)
        offsets = np.pi * (q.sum(axis=1)[:, None] + q) / grid
        self._coeff = (
            self.amplitude
            * np.exp(1j * offsets)
            * np.prod(transverse, axis=1)[:, None]
            / transverse
        )
        self._center_coeff = self.amplitude * np.exp(1j * np.pi * q.sum(axis=1)[:, None] / grid)
        self._axes = (0, 1, 2)

    def air_speed(self, x, t):
        if not self.epsilon:
            return np.zeros_like(x)
        return np.cos(x @ self.k.T + self.phase + self.omega * t) @ self.amplitude

    def faces(self, t):
        if not self.epsilon:
            return None
        return self._transform(self._coeff, t)

    def centers(self, t):
        """Actual velocity at cell centres, for field diagnostics."""
        return self._transform(self._center_coeff, t)

    def _transform(self, coeff, t):
        spec = np.zeros((self.grid,) * 3 + (3,), complex)
        spec[self._indices] = coeff * np.exp(1j * (self.phase + self.omega * t))[:, None]
        return ifftn(spec, axes=self._axes, norm="forward", overwrite_x=True).real


def variation(seed, grid):
    """Smooth periodic zero-mean unit-rms humidity pattern at cell centres."""
    q, _, phase, _ = waves([seed, 214])
    spec = np.zeros((grid,) * 3, complex)
    spec[tuple((q % grid).T)] = np.exp(
        1j * (phase + np.pi * q.sum(axis=1) / grid)
    ) / np.linalg.norm(q, axis=1)
    f = ifftn(spec, norm="forward", overwrite_x=True).real
    return (f - f.mean()) / f.std()


def sample_locations(rng, n, width, contrast, seed):
    """Independent positions conditional on a common smooth log-density field.

    Use a fixed piecewise constant intensity on 48³ cells, independent of the
    grid used for transport. The number of centres is unchanged by contrast.
    """
    if contrast == 0:
        return rng.random((n, 3)) * width
    m = 48
    density = np.exp(contrast * variation(seed + 17, m)).ravel()
    cdf = np.cumsum(density)
    idx = np.searchsorted(cdf, rng.random(n) * cdf[-1])
    cell = np.stack(np.unravel_index(idx, (m,) * 3), axis=1)
    return width / m * (cell + rng.random((n, 3)))


def stencil(x, grid, width):
    """Eight periodic trilinear weights shared by gather and scatter."""
    u = x * (grid / width) - 0.5
    i = np.floor(u).astype(np.int64)
    f = u - i
    i %= grid
    j = (i + 1) % grid
    idx = (i[:, 0] * grid + i[:, 1]) * grid + i[:, 2]
    stride = (j - i) * np.array([grid * grid, grid, 1])
    a, b, c = stride.T
    indices = np.stack(
        (idx, idx + c, idx + b, idx + b + c, idx + a, idx + a + c, idx + a + b, idx + a + b + c),
        axis=1,
    )
    x, y, z = f.T
    w0, w1, w2, w3 = (1 - x) * (1 - y), (1 - x) * y, x * (1 - y), x * y
    weights = np.stack(
        (w0 * (1 - z), w0 * z, w1 * (1 - z), w1 * z, w2 * (1 - z), w2 * z, w3 * (1 - z), w3 * z),
        axis=1,
    )
    return indices, weights


def gather(field, scheme):
    idx, weights = scheme
    return np.sum(field.ravel()[idx] * weights, axis=1)


def scatter(values, scheme, grid):
    idx, weights = scheme
    return np.bincount(
        idx.ravel(), weights=(weights * values[:, None]).ravel(), minlength=grid**3
    ).reshape((grid,) * 3)


def divergence(faces, h):
    return sum(faces[..., a] - np.roll(faces[..., a], 1, axis=a) for a in AXES) / h


def scalar_rhs(y, faces, diff, h):
    """Periodic finite-volume advection and diffusion with MC-limited slopes.

    y[...,0] and y[...,1] contain anomalies of vapour and temperature. Removing
    a constant baseline improves roundoff because ∇·u = 0 on the grid.
    """
    out = np.zeros_like(y)
    for axis in AXES:
        right = np.roll(y, -1, axis=axis)
        jump = right - y
        flux = -diff * jump / h
        if faces is not None:
            left_jump = np.roll(jump, 1, axis=axis)
            center = (jump + left_jump) * 0.5
            slope = np.where(
                jump * left_jump > 0,
                np.sign(center)
                * np.minimum(abs(center), 2 * np.minimum(abs(jump), abs(left_jump))),
                0,
            )
            v = faces[..., axis, None]
            flux += v * np.where(
                v > 0, y + 0.5 * slope, right - 0.5 * np.roll(slope, -1, axis=axis)
            )
        out += np.roll(flux, 1, axis=axis) - flux
    return out / h


def scalar_step(field, faces, diff, h, dt):
    """SSP RK2 with velocities evaluated at the step midpoint."""
    first = field + dt * scalar_rhs(field, faces, diff, h)
    return 0.5 * (field + first + dt * scalar_rhs(first, faces, diff, h))


def response_times(speed, diameter, air):
    """Drag linearized about terminal vertical settling, for both directions."""
    tau = speed / (G * (1 - air.density / RHO_ICE))
    slope = 1 + 1 / (1 + DELTA * np.sqrt(air.viscosity / (air.density * diameter * speed)))
    return np.column_stack((tau, tau, tau / slope))


def relax(v, terminal, tau, dt):
    """Exact velocity and displacement under constant local forcing, even for dt≫τ."""
    e = -np.expm1(-dt / tau)
    return v + e * (terminal - v), terminal * dt + (v - terminal) * tau * e


def motion(flow, time, x, v, speed, tau, dt):
    """Exponential midpoint update, evaluated on the changing particle position."""
    u = flow.air_speed(x, time)
    u[:, 2] -= speed
    _, dx = relax(v, u, tau, 0.5 * dt)
    terminal = flow.air_speed(x + dx, time + 0.5 * dt)
    terminal[:, 2] -= speed
    v1, dx = relax(v, terminal, tau, dt)
    return v1, dx
