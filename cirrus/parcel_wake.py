"""Estimate the *self* part of the sampled gas disturbances.

A growth law for an isolated crystal already includes resistance between the
ambient gas and its surface. Feeding the crystal its own regularized point sink
a second time would make this resistance dependent on grid spacing. Keep
the full prognostic gas fields for transport, budgets and other crystals.
Only the interpolation used by the source crystal gets a correction.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import ive

from .air import LS
from .column_air import CP
from .spacing import image


def lattice_response(x, centers, ages, h, diff):
    """Infinite Cartesian heat kernel including CIC deposit and interpolation.

    Output shape (history, crystal, 2), units 1/m³ for vapour and heat.
    exp(-2λ) I_|j|(2λ) is the impulse response of the semi-discrete 1-D
    central-difference Laplacian, λ = D t / h². The product in 3-D factorizes.
    For each coordinate the two CIC stencils give three distinct offsets.
    """
    s = 2 * np.asarray(diff)[None, :] * np.asarray(ages)[:, None] / h**2
    # Terms beyond the largest eight-sigma diffusion distance are negligible.
    radius = int(np.ceil(8 * np.sqrt(s.max(initial=0)))) + 6
    lookup = ive(np.arange(radius + 1)[None, :, None], s[:, None, :])
    lookup[:, -1] = 0.0
    rows = np.arange(len(ages))[:, None]
    result = np.full((len(ages), len(x), len(diff)), 1 / h**3)
    for k in range(3):
        q = x[:, k] / h - 0.5
        a = np.floor(q)
        f = q - a
        u = centers[:, :, k] / h - 0.5
        b = np.floor(u)
        g = u - b
        delta = (a - b).astype(np.int64)

        def B(j):
            return lookup[rows, np.minimum(abs(j), radius)]

        w0 = (1 - f) * (1 - g) + f * g
        wm = (1 - f) * g
        wp = f * (1 - g)
        result *= (
            w0[..., None] * B(delta) + wm[..., None] * B(delta - 1) + wp[..., None] * B(delta + 1)
        )
    return result


@dataclass(frozen=True)
class Wake:
    """Recent releases and a hierarchy of progressively wider time bins.

    This history has no water inventory of its own. It approximates the part
    of the concentration and temperature already present in the Eulerian
    grid, ignoring strain within each individual release.
    """

    xyz: np.ndarray
    mass: np.ndarray
    ages: np.ndarray
    spans: np.ndarray
    widths: np.ndarray | None = None

    @classmethod
    def empty(cls, n):
        return cls(np.empty((0, n, 3)), np.empty((0, n)), np.zeros(0), np.zeros(0, dtype=int))

    def advance(self, source_x, mass, flow, time, dt, old_ids, new_ids, events, keep=5):
        """Transport the source centres and record the mass actually exchanged."""
        xyz = np.concatenate([source_x[None, ...], self.xyz])
        if flow.epsilon:
            # One locally uniform advective velocity per release. The newest
            # one starts at the midpoint. Older releases live for the full step.
            u = flow.air_speed(xyz.reshape(-1, 3), time + dt / 2).reshape(xyz.shape)
            u[0] *= 0.5
            xyz += u * dt
        m = np.concatenate([mass[None, :], self.mass])
        widths = np.r_[dt, self.widths if self.widths is not None else []]
        spans = np.r_[1, self.spans]
        # Merge the two oldest bins of equal width. Use a weighted centroid
        # of absolute exchanged mass so opposing signs cannot give a pole.
        # The signed integrated source remains exact.
        start = 0
        while len(spans) > start + keep and spans[start] == spans[start + keep]:
            j = start + keep - 1
            weight = abs(m[j]) + abs(m[j + 1])
            f = np.divide(abs(m[j + 1]), weight, out=np.full_like(weight, 0.5), where=weight > 0)
            xyz[j] += (xyz[j + 1] - xyz[j]) * f[:, None]
            m[j] += m[j + 1]
            widths[j] += widths[j + 1]
            spans[j] *= 2
            idx = np.arange(len(spans)) != j + 1
            xyz, m, widths, spans = xyz[idx], m[idx], widths[idx], spans[idx]
            start = j
        if len(new_ids) != len(old_ids):
            # A new aggregate starts with its ambient gas. Its precursors'
            # plumes remain fully present in the resolved Eulerian fields.
            active = np.searchsorted(old_ids, new_ids)
            xyz, m = xyz[:, active], m[:, active]
            for event in events:
                if event["survivor"] is not None:
                    m[:, new_ids == event["survivor"]] = 0.0
        ages = np.cumsum(widths) - 0.5 * widths
        return Wake(xyz, m, ages, spans, widths)

    def correction(self, x, h, L, diff, rho):
        """Return excess vapour deficit and excess warming caused by self.

        Do not remove the spatially uniform reservoir change. Unwrapped
        coordinates keep recirculation from other periodic images intact.
        """
        if not len(self.ages):
            return np.zeros((len(x), 2))
        kernel = lattice_response(x, self.xyz, self.ages, h, diff)
        kernel = np.maximum(kernel - 1 / L**3, 0.0)
        own = np.einsum("aji,aj->ji", kernel, self.mass)
        own[:, 1] *= LS / (rho * CP)
        return own

    def recent_age(self, age):
        # Integrate the four most recent releases analytically for the
        # near field. They are never merged by the history compression.
        if len(self.ages) <= 4:
            return age
        return max(0.0, age - self.widths[4:].sum())

    def neighbors(self, x, i, j, taper, h, L, diff, rho):
        """Remove the CIC-filtered plume from neighbouring sources, then
        restore the unfiltered contribution from older releases.

        The remaining four recent intervals are treated implicitly with
        the analytic drifting diffusion solution in parcel_growth.
        """
        grid = np.zeros((len(x), 2))
        past = np.zeros_like(grid)
        if not len(self.ages):
            return grid, past
        age = self.ages[4:]
        variance = 2 * age[:, None, None] * np.asarray(diff)[None, None, :]
        norm = (2 * np.pi * variance) ** -1.5
        for start in range(0, len(i), 2048):
            idx = slice(start, start + 2048)
            a, b = i[idx], j[idx]
            target = x[b] + image(x[a] - x[b], L)
            source = self.xyz[:, b]
            kernel = lattice_response(target, source, self.ages, h, diff)
            amount = self.mass[:, b] * taper[idx]
            resolved = np.einsum("aji,aj->ji", kernel, amount)
            # Old releases have moved with the flow. Their distance to the
            # target generally differs from the present pair separation.
            dr = target - source[4:]
            r2 = np.einsum("aji,aji->aj", dr, dr)
            heat = norm * np.exp(-0.5 * r2[..., None] / variance)
            old = np.einsum("aji,aj->ji", heat, amount[4:])
            for k in (0, 1):
                grid[:, k] += np.bincount(a, resolved[:, k], minlength=len(x))
                past[:, k] += np.bincount(a, old[:, k], minlength=len(x))
        grid[:, 1] *= LS / (rho * CP)
        past[:, 1] *= LS / (rho * CP)
        return grid, past
