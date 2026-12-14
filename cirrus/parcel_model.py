"""A small periodic volume following the mean wind, with individual ice crystals."""

from copy import copy
from dataclasses import dataclass, fields

import numpy as np

from .air import LS, saturation_ice
from .column import ColumnConfig
from .column_air import CP, mixing_ratio, profile
from .parcel_flow import PeriodicFlow, motion, scalar_step, variation, wrap
from .parcel_growth import Exchange
from .parcel_particles import Particles, finish_step, initial_particles
from .parcel_wake import Wake
from .spacing import nearest, poisson_mean
from .spectrum import distribution


@dataclass(frozen=True)
class ParcelConfig:
    case: str = "verify6"
    seed: int = 42
    source: str = "xmet"
    selection: str = "all"
    vertical: str = "moments"
    offset_m: float = 0.0
    uniform: bool = False
    concentration_l: float | None = None
    calibrate: bool = True
    mass_source: str = "acm"
    median_um: float | None = None
    gamma_k: float = 2.0
    rhi_pct: float | None = None
    delta_t_k: float = 0.0
    wind_m_s: float | None = None
    growth: str = "facets"
    basal: int = 1
    prism: int = 1
    width_m: float = 0.2
    grid: int = 16
    epsilon: float = 0.001
    flow_seed: int = 42
    cluster: float = 0.8
    rhi_rms_pct: float = 0.0
    coupling: str = "local"
    correct_self: bool = True
    stick: bool = True
    dt_s: float = 0.02
    duration_s: float = 1.0
    frames: int = 21
    probe_mm: float = 25.0
    probe_x_mm: float = 0.0
    probe_y_mm: float = 0.0
    settling: bool = True

    def __post_init__(self):
        # Reuse the column conventions for temperature, RH, concentration and habits.
        self.column()
        distribution(self.median_um, self.gamma_k)
        if self.median_um is not None and (self.mass_source != "acm" or self.selection != "all"):
            raise ValueError(
                "Для гамма-спектра выберите полную выборку и отключите калибровку по зонду."
            )
        if self.coupling not in ("mixed", "grid", "local"):
            raise ValueError("Режим обмена паром должен быть mixed, grid или local")
        if self.coupling == "mixed" and self.rhi_rms_pct:
            raise ValueError("В однородном резервуаре начальные флуктуации влажности равны нулю.")
        if not (
            type(self.flow_seed) is int
            and 0 <= self.flow_seed < 2**31
            and type(self.grid) is int
            and 8 <= self.grid <= 64
            and type(self.frames) is int
            and 1 <= self.frames <= 301
        ):
            raise ValueError("Проверьте сетку (8–64), число кадров (1–301) и seed потока")
        if not (
            -500 <= self.offset_m <= 500
            and 0.05 <= self.width_m <= 0.6
            and 0 <= self.epsilon <= 0.1
            and 0 <= self.cluster <= 2
            and 0 <= self.rhi_rms_pct <= 10
            and 0.00001 <= self.dt_s <= 0.2
            and 0 <= self.duration_s <= 60
        ):
            raise ValueError(
                "Параметры движения, начальных флуктуаций или размеров пробы вне диапазона"
            )
        if not (
            1 <= self.probe_mm <= 500 * self.width_m
            and max(abs(self.probe_x_mm), abs(self.probe_y_mm)) <= 500 * self.width_m
        ):
            raise ValueError(
                "Радиус пучка от 1 мм до половины ребра. Ось должна быть внутри пробы."
            )

    def column(self):
        names = {f.name for f in fields(ColumnConfig)} - {"dt_s", "duration_s"}
        return ColumnConfig(
            **{f.name: getattr(self, f.name) for f in fields(self) if f.name in names}
        )

    @classmethod
    def parse(cls, data):
        from .evolution import _settings

        return _settings(cls, data)

    def profile(self):
        offsets = sorted({0.0, self.offset_m})
        return profile(self.column(), offsets=offsets), offsets.index(self.offset_m)


def count_dispersion(x, L, bins=4):
    """Variance/mean of subcube counts relative to independent uniform positions.

    With a fixed total N, the variance of a single count is N p (1-p).
    """
    if len(x) < 2:
        return None
    ids = np.minimum((x * (bins / L)).astype(int), bins - 1)
    counts = np.bincount(np.ravel_multi_index(tuple(ids.T), (bins,) * 3), minlength=bins**3)
    return float(counts.var() / (counts.mean() * (1 - 1 / bins**3)))


def smooth_initial_field(cfg, air, exchange):
    y = np.zeros((cfg.grid,) * 3 + (2,))
    if cfg.rhi_rms_pct:
        # Prescribe standard deviation in RH percentage points, changing no
        # total water. The inverse transfer accounts for p - e in the dry ratio.
        signal = variation(cfg.flow_seed + 71, cfg.grid)
        sat = saturation_ice(air.t)
        ratio = cfg.rhi_rms_pct * 0.01
        rh = air.rhi + ratio * signal
        if rh.min() < 0 or rh.max() > 2:
            raise ValueError("Заданные флуктуации выводят влажность за пределы 0–200 %.")
        v = exchange.rho * mixing_ratio(rh * sat, air.p)
        y[..., 0] = v - v.mean()
        if np.min(exchange.vapor + y[..., 0]) < 0:
            raise ValueError("Задайте меньшие флуктуации влажности.")
    return y


class Parcel:
    """Conservative explicit time integration. A frame never changes the time step."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.time = 0.0
        self.steps = 0
        self.events = []
        self.limited_steps = 0
        self.max_iterations = 0
        self.max_limited_area = 0.0
        self.smallest_dt = None
        self.largest_dt = 0.0
        self.profile, self.index = pr, i = cfg.profile()
        self.air = air = pr.air(i)
        self.rho = pr.rho[i]
        self.L = cfg.width_m
        self.volume = self.L**3
        self.h = self.L / cfg.grid
        self.flow = PeriodicFlow(
            self.L, cfg.grid, cfg.epsilon, air.viscosity / air.density, cfg.flow_seed
        )
        self.diff = np.array([air.diffusivity, air.conductivity / (self.rho * CP)])
        self.gas = Exchange(cfg, air, self.rho, pr.rv[i] * self.rho)
        self.y = smooth_initial_field(cfg, air, self.gas)
        ids, s, x, self.meta = initial_particles(cfg, pr, i)
        v = self.flow.air_speed(x, 0.0)
        self.p = Particles.make(ids, s, None, x, v, air, settling=cfg.settling)
        v[:, 2] -= self.p.speed
        self.n0 = len(ids)
        self.wake = (
            Wake.empty(self.n0)
            if (
                (cfg.correct_self or cfg.coupling == "local")
                and cfg.coupling != "mixed"
                and cfg.growth != "off"
            )
            else None
        )
        self.ice0 = self.p.m.sum()
        self.water0 = self.ice0 + self.gas.vapor * self.volume
        self.transport_step = 0.4 / (
            self.flow.peak.sum() / self.h + 6 * self.diff.max() / self.h**2
        )
        self.meta.update(
            dict(
                altitude_m=float(air.z),
                wind_m_s=float(air.w),
                dry_density_kg_m3=float(self.rho),
                temperature_k=float(air.t),
                pressure_pa=float(air.p),
                rhi_pct=float(100 * air.rhi),
                cell_mm=self.h * 1e3,
                volume_l=self.volume * 1e3,
                air_rms_m_s=float(self.flow.rms),
                eta_mm=float(self.flow.eta * 1e3) if self.flow.eta is not None else None,
                kolmogorov_time_s=float(self.flow.tau) if self.flow.tau is not None else None,
                resolved_dissipation_m2_s3=float(self.flow.gradient_scale**2 * self.flow.nu),
                diffusivity_m2_s=float(self.diff[0]),
                thermal_diffusivity_m2_s=float(self.diff[1]),
                reference_neighbor_mm=1e3 * poisson_mean(pr.n[i]) if pr.n[i] else None,
            )
        )

    def timestep(self):
        # Upper bound in each component is conserved by exponential drag.
        limit = self.cfg.dt_s
        # Keep the scalar stability limit for the mixed control as well.
        # This avoids comparing different trajectory step sizes by accident.
        limit = min(limit, self.transport_step)
        if len(self.p.ids):
            upper = self.flow.peak.copy()
            upper[2] += self.p.speed.max()
            velocity = np.linalg.norm(np.maximum(upper, np.max(abs(self.p.v), axis=0)))
            if velocity > 0:
                limit = min(limit, 0.45 * self.h / velocity)
        return limit

    def own(self, x):
        if self.wake is None or not self.cfg.correct_self or not len(x):
            return None
        return self.wake.correction(x, self.h, self.L, self.diff, self.rho)

    def step(self, dt, cancel=None):
        if cancel is not None and cancel.is_set():
            raise InterruptedError
        p = self.p
        mid = self.time + dt / 2
        v, dx = motion(self.flow, self.time, p.x, p.v, p.speed, p.tau, dt)
        x = p.x + dx / 2
        relative = self.flow.air_speed(x, mid) - dx / dt
        if self.cfg.growth != "off" and len(p.ids):
            # Two half source updates surround the conservative scalar transport.
            # The crystal samples gas at the path midpoint. The second half of
            # the integral is the same flux as the first, no second growth solve.
            flux, scheme = self.gas.evaluate(
                p.s, p.m, p.cap, x, relative, self.y, mid, dt, cancel, self.own(x), self.wake
            )
            delta = self.gas.apply(self.y, p.s, p.m, flux, scheme) - self.y
            self.max_iterations = max(self.max_iterations, flux.iterations)
            self.max_limited_area = max(self.max_limited_area, flux.max_limited_area)
            self.limited_steps += int(flux.fraction < 1)
        else:
            from .parcel_growth import Fluxes

            flux = Fluxes(p.m, p.s.r, None, None)
            delta = 0.0
        if self.cfg.coupling != "mixed" and (np.any(self.y) or np.any(delta)):
            faces = self.flow.faces(mid)
            self.y = scalar_step(self.y + delta * 0.5, faces, self.diff, self.h, dt) + delta * 0.5
        else:
            self.y = self.y + delta
        if not np.isfinite(self.y).all() or self.y[..., 0].min() < -self.gas.vapor - 1e-16:
            raise ArithmeticError("Некорректное поле пара. Уменьшите шаг и проверьте концентрацию.")
        before = len(self.events)
        self.p = finish_step(
            p,
            v,
            dx,
            flux,
            self.L,
            self.time,
            dt,
            self.air,
            self.events,
            self.cfg.stick,
            settling=self.cfg.settling,
        )
        if self.wake is not None and len(self.p.ids):
            self.wake = self.wake.advance(
                x,
                flux.mass - p.m,
                self.flow,
                self.time,
                dt,
                p.ids,
                self.p.ids,
                self.events[before:],
            )
        self.time += dt
        self.smallest_dt = min(self.smallest_dt or dt, dt)
        self.largest_dt = max(self.largest_dt, dt)
        self.steps += 1

    def states(self, progress=None, cancel=None):
        """Yield independent states at requested times, including off-step frames.

        Only the last step of the main integration is shortened. The state
        used to sample a time between steps is a temporary branch.
        """
        cfg = self.cfg
        duration = cfg.duration_s
        targets = (
            np.linspace(0, duration, cfg.frames) if duration and cfg.frames > 1 else [duration]
        )
        for target in targets:
            if cancel is not None and cancel.is_set():
                raise InterruptedError
            frame = self
            while self.time < target - 1e-12:
                dt = min(self.timestep(), duration - self.time)
                if self.time + dt > target + 1e-12:
                    frame = copy(self)
                    frame.events = self.events.copy()
                    frame.step(target - self.time, cancel)
                    break
                self.step(dt, cancel)
                if progress and self.steps % 8 == 0:
                    progress(self.time, duration)
            frame = copy(frame)
            frame.events = frame.events.copy()
            frame.time = float(target)
            yield frame
            if progress:
                progress(target, duration)

    def diagnostic(self, cancel=None):
        p = self.p
        x = p.x
        slip = self.flow.air_speed(x, self.time) - p.v
        dt = min(0.0001, self.cfg.dt_s)
        flux, _ = self.gas.evaluate(
            p.s, p.m, p.cap, x, slip, self.y, self.time, dt, cancel, self.own(p.x), self.wake
        )
        return flux, (flux.mass - p.m) / dt

    def distances(self):
        x = wrap(self.p.x, self.L)
        return nearest(x, self.L)

    def balance(self):
        dm = self.p.m.sum() - self.ice0
        dv = self.y[..., 0].mean() * self.volume
        q = self.y[..., 1].mean() * self.volume * self.rho * CP
        error = dm + dv
        enthalpy = q + LS * dv
        scale = max(self.water0, 1e-30)
        return dict(
            water_residual_kg=float(error),
            water_relative=float(abs(error) / scale),
            heat_residual_j=float(enthalpy),
            heat_relative=float(abs(enthalpy) / (LS * scale)),
            ice_change_kg=float(dm),
            vapor_change_kg=float(dv),
            sensible_heat_j=float(q),
        )
