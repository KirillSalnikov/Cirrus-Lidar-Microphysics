"""One Lagrangian particle per ice crystal. Distances use periodic images."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from . import habits
from .column import flight_population
from .geometry import Shapes, masses, properties
from .lidar import EDGE, patch, target
from .parcel_flow import response_times, sample_locations, wrap
from .physics import fall_speed
from .sampling import Population
from .spacing import image


def subset(s, indices):
    return Shapes(*(a[indices] for a in (s.kind, s.d, s.r, s.q)))


def resize(kind, m, aspect, q):
    unit = masses(Shapes(kind, np.ones_like(m), aspect, q))
    return Shapes(kind, np.cbrt(m / unit), aspect, q)


def initial_particles(cfg, profile, index):
    """Reuse the physical patch where possible, including its original particle IDs."""
    L = cfg.width_m
    n = profile.n[index]
    expected = n * L**3
    if expected > 50000:
        raise ValueError(
            "Ожидается больше 50 000 кристаллов. Уменьшите ребро куба или концентрацию."
        )
    shared = (
        L == EDGE
        and cfg.selection == "all"
        and (cfg.uniform or cfg.offset_m == 0)
        and cfg.concentration_l is None
    )
    if cfg.median_um is None:
        pop = flight_population(cfg, profile.obs)
    else:
        pop = Population(cfg.case, False, cfg.median_um, cfg.gamma_k)
    factor = profile.size_factor[index]
    rng = np.random.default_rng([cfg.seed, 951])
    if shared:
        _, center, ids, s, pos, _ = patch(cfg.case, cfg.seed, cfg.median_um, cfg.gamma_k)
        # patch() and target() return cached objects used by the static viewer.
        s = subset(s, np.arange(len(s)))
        ratio = pop.scale / target(cfg.case, cfg.median_um, cfg.gamma_k).pop.scale
        s.d *= ratio * factor
        x = wrap(pos - center + L / 2, L)
    else:
        count = np.random.default_rng([cfg.seed, 952]).poisson(expected)
        ids = np.arange(count, dtype=np.int64)
        s = pop.sample(np.random.default_rng([cfg.seed, 953]), count)
        s.d *= factor
    if not shared or cfg.cluster:
        x = sample_locations(rng, len(ids), L, cfg.cluster, cfg.seed)
    retries = separate(x, s.d, cfg, rng)
    meta = dict(
        shared_patch=shared,
        redrawn=retries,
        diameter_factor=float(pop.scale * factor),
        level_size_factor=float(factor),
        expected_count=float(expected),
        expected_m3=float(n),
        flight_m3=float(
            profile.obs["n_m3"] if cfg.concentration_l is None else cfg.concentration_l * 1e3
        ),
    )
    return ids, s, x, meta


def separate(x, d, cfg, rng):
    """Reject initial hard-sphere overlaps, including through periodic faces."""
    if not len(d):
        return 0
    L = cfg.width_m
    if np.max(d) >= L / 4 or np.pi / 6 * np.sum(d**3) > 0.1 * L**3:
        raise ValueError(
            "Размеры частиц слишком велики для разреженной пробы. Проверьте концентрацию и калибровку."
        )
    retries = 0
    for _ in range(64):
        pairs = cKDTree(x, boxsize=L).query_pairs(d.max(), output_type="ndarray")
        i, j = pairs.T
        dr = image(x[i] - x[j], L)
        overlap = np.sum(dr * dr, axis=1) < (0.5 * (d[i] + d[j])) ** 2
        if not overlap.any():
            return retries
        redo = np.unique(j[overlap])
        x[redo] = sample_locations(rng, len(redo), L, cfg.cluster, cfg.seed)
        retries += len(redo)
    raise ValueError("Слишком плотная проба. Не удалось разнести центры кристаллов.")


@dataclass
class Particles:
    ids: np.ndarray
    s: Shapes
    m: np.ndarray
    x: np.ndarray  # unwrapped in a frame following the mean wind
    v: np.ndarray
    area: np.ndarray
    cap: np.ndarray
    speed: np.ndarray
    tau: np.ndarray

    @classmethod
    def make(cls, ids, s, m, x, v, air, *, settling=True):
        nominal, area, cap = properties(s)
        if m is None:
            m = nominal
        speed = fall_speed(air, s.d, m, area)
        # A no-settling control suppresses the gravitational drift, preserving
        # the particle's inertial response to fluctuations of the air velocity.
        tau = response_times(speed, s.d, air)
        if not settling:
            speed = np.zeros_like(speed)
        return cls(ids, s, m, x, v, area, cap, speed, tau)


def crossings(x, dx, d0, d1, L):
    """First chord contact along linear paths with linearly changing radii.

    The step limit keeps every relative displacement below L/2 - max(D).
    Solve |r0 + u Δr|² - (R0 + u ΔR)² = 0 for the first time in [0,1].
    """
    if len(d0) < 2:
        return np.empty((0, 2), dtype=int), np.zeros(0)
    search = max(np.max(d0), np.max(d1)) + 2 * np.max(np.linalg.norm(dx, axis=1))
    if search >= L / 2:
        raise ArithmeticError("Слишком большое смещение за шаг для поиска контактов.")
    pairs = cKDTree(wrap(x, L), boxsize=L).query_pairs(search, output_type="ndarray")
    if not len(pairs):
        return pairs, np.zeros(0)
    i, j = pairs.T
    r = image(x[i] - x[j], L)
    v = dx[i] - dx[j]
    R0 = 0.5 * (d0[i] + d0[j])
    dR = 0.5 * (d1[i] + d1[j]) - R0
    a = np.sum(v * v, axis=1) - dR * dR
    b = np.sum(r * v, axis=1) - R0 * dR
    c = np.sum(r * r, axis=1) - R0 * R0
    det = b * b - a * c
    # Stable smaller root for c>0. A convex increasing quadratic can only
    # have negative roots. A concave one can have one positive root.
    den = np.sqrt(np.maximum(0, det)) - b
    u = np.divide(c, den, out=np.full_like(c, np.inf), where=(den > 0) & (det >= 0))
    u[c <= 0] = 0
    which = np.flatnonzero(u <= 1)
    order = which[np.argsort(u[which], kind="stable")]
    return pairs[order], u[order]


def merge(ids, s, m, x, v, pairs, fractions, L, time, dt, events):
    """Unit sticking efficiency, no breakup. Keep the more massive particle's ID.

    Resolve independent swept contacts in chronological order. Represent the
    aggregate by a pair habit with its exact combined mass. A second pass
    handles any new overlaps at the end of the step.
    """
    while len(pairs):
        live = np.ones(len(m), bool)
        untouched = live.copy()
        for (i, j), f in zip(pairs, fractions, strict=True):
            if not (untouched[i] and untouched[j]):
                continue
            if m[j] > m[i]:
                i, j = j, i
            events.append(
                dict(
                    time_s=float(time + dt * f),
                    event="stick",
                    id=int(ids[j]),
                    survivor=int(ids[i]),
                    mass_kg=float(m[j]),
                )
            )
            mt = m[i] + m[j]
            x[i] += image(x[j] - x[i], L) * (m[j] / mt)
            v[i] = (v[i] * m[i] + v[j] * m[j]) / mt
            m[i] = mt
            s.kind[i], s.r[i], s.q[i] = habits.PAIR, 0.2, 0.75
            live[j] = False
            untouched[i] = untouched[j] = False
        ids, m, x, v = ids[live], m[live], x[live], v[live]
        s = resize(s.kind[live], m, s.r[live], s.q[live])
        if np.max(s.d) >= L / 4:
            raise ArithmeticError("Агрегат вышел за пределы модели разреженного облака.")
        pairs, _ = crossings(x, np.zeros_like(x), s.d, s.d, L)
        fractions = np.ones(len(pairs))
    return ids, s, m, x, v


def finish_step(p, v, dx, flux, L, time, dt, air, events, stick=True, *, settling=True):
    """Remove fully sublimated particles and form aggregates with stable IDs."""
    live = flux.mass > 0
    for j in np.flatnonzero(~live):
        events.append(
            dict(
                time_s=float(time + dt),
                event="sublimate",
                id=int(p.ids[j]),
                survivor=None,
                mass_kg=float(p.m[j]),
            )
        )
    ids, m = p.ids[live], flux.mass[live]
    x = p.x[live] + dx[live]
    v = v[live]
    s = resize(p.s.kind[live], m, flux.aspect[live], p.s.q[live])
    stationary = (p.m[live] == m) & (p.s.r[live] == s.r)
    s.d[stationary] = p.s.d[live][stationary]
    if stick:
        pairs, fractions = crossings(p.x[live], dx[live], p.s.d[live], s.d, L)
        if len(pairs):
            ids, s, m, x, v = merge(ids, s, m, x, v, pairs, fractions, L, time, dt, events)
    if len(ids) == len(p.ids) and np.all(stationary):
        return Particles(p.ids, p.s, p.m, x, v, p.area, p.cap, p.speed, p.tau)
    return Particles.make(ids, s, m, x, v, air, settling=settling)
