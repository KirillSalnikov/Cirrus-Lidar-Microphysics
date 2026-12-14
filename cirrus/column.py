"""Conservative 1-D ice and vapour transport. Height increases from bottom to top.

Each size/shape cohort carries number, ice mass and a mass-weighted log aspect.
Transporting *both* number and mass avoids artificial growth when the cohorts
of two neighbouring cells mix. The same cohorts are passed to the optics.
"""

from copy import copy
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from . import habits as h
from .air import LS, RD, RV, viscosity
from .column_air import CP, SOURCES, VERTICAL, humidity, profile, variability
from .column_growth import propose
from .geometry import Shapes, masses, properties
from .physics import fall_speed
from .sampling import Population


@dataclass(frozen=True)
class ColumnConfig:
    case: str = "verify6"
    source: str = "xmet"
    selection: str = "all"
    seed: int = 42
    count: int = 512
    cells: int = 5
    dz_m: float = 100.0
    dt_s: float = 2.0
    duration_s: float = 120.0
    growth: str = "facets"
    basal: int = 1
    prism: int = 1
    uniform: bool = False
    vertical: str = "moments"
    concentration_l: float | None = None
    calibrate: bool = False
    mass_source: str = "acm"
    rhi_pct: float | None = None
    delta_t_k: float = 0.0
    wind_m_s: float | None = None
    boundary: str = "open"
    mixing_m2_s: float = 0.0
    nucleation_m3_s: float = 0.0
    threshold_pct: float = 130.0
    collision_efficiency: float = 0.0
    settling: bool = True

    def __post_init__(self):
        if self.case not in ("verify2", "verify6") or self.selection not in ("all", "converged"):
            raise ValueError("Неизвестный пролёт или выборка наблюдений")
        if self.source not in SOURCES or self.growth not in ("similar", "facets", "mesh", "off"):
            raise ValueError("Проверьте источник влажности и закон роста")
        if type(self.settling) is not bool:
            raise ValueError("Оседание задаётся логическим значением")
        if self.mass_source not in ("acm", "oap"):
            raise ValueError("Источник ледности для калибровки должен быть acm или oap")
        if self.vertical not in VERTICAL:
            raise ValueError(
                "Выберите профиль концентрации по ледности и экстинкции, по ледности или постоянный"
            )
        if self.concentration_l is not None and not (
            isinstance(self.concentration_l, (float, int, np.floating, np.integer))
            and not isinstance(self.concentration_l, bool)
            and 0 < self.concentration_l <= 1e4
        ):
            raise ValueError("Концентрация должна быть больше нуля и не выше 10 000 л⁻¹")
        if self.mass_source == "oap" and not self.calibrate:
            raise ValueError(
                "Для калибровки по самолётному зонду укажите --calibrate --mass-source oap"
            )
        if self.boundary not in ("open", "closed", "outflow"):
            raise ValueError("Неизвестные граничные условия")
        if not (
            all(type(v) is int for v in (self.seed, self.cells, self.count, self.basal, self.prism))
            and 0 <= self.seed < 2**31
            and 1 <= self.cells <= 41
            and 16 <= self.count <= 32768
            and self.basal in (1, 3, 15)
            and self.prism in (1, 3, 15)
        ):
            raise ValueError(
                "Проверьте число слоёв, число представителей, показатель кинетики и seed"
            )
        if not (
            2 <= self.dz_m <= 200
            and self.cells * self.dz_m <= 900
            and 0.05 <= self.dt_s <= 30
            and 0 <= self.duration_s <= 3600
            and -3 <= self.delta_t_k <= 3
            and 0 <= self.mixing_m2_s <= 30
            and 0 <= self.nucleation_m3_s <= 1e4
            and 100 <= self.threshold_pct <= 195
            and 0 <= self.collision_efficiency <= 1
        ):
            raise ValueError("Параметры колонки выходят за допустимые пределы")
        if self.rhi_pct is not None and not 0 <= self.rhi_pct <= 180:
            raise ValueError("Допустимая влажность от 0 до 180 %")
        if self.wind_m_s is not None and not -3 <= self.wind_m_s <= 3:
            raise ValueError("Допустимая вертикальная скорость от −3 до 3 м/с")
        if self.boundary == "closed" and self.wind_m_s not in (None, 0):
            raise ValueError("В закрытой колонке поток воздуха через границы равен нулю")


@dataclass
class Snapshot:
    time_s: float
    z: np.ndarray
    t: np.ndarray
    p: np.ndarray
    rv: np.ndarray
    number: np.ndarray
    shapes: Shapes
    mass: np.ndarray
    area: np.ndarray
    speed: np.ndarray
    balance: dict
    layer_budget: dict

    @property
    def rhi(self):
        return humidity(self.t, self.p, self.rv)

    @property
    def ice(self):
        return (self.number * self.mass).sum(axis=1)


def _flux(quantity, velocity, reservoir, dz, diffusivity):
    """Signed upwind fluxes at all interfaces, plus centred interior diffusion."""
    v = np.concatenate((velocity[:1], 0.5 * (velocity[1:] + velocity[:-1]), velocity[-1:]))
    left = np.concatenate((reservoir[:1], quantity))
    right = np.concatenate((quantity, reservoir[-1:]))
    result = v * np.where(v >= 0, left, right)
    if diffusivity:
        result[1:-1] -= diffusivity * np.diff(quantity, axis=0) / dz
    return result


def encounter_rate(number, diameter, speed, efficiency):
    """Differential settling kernel summed in O(n log n) per layer.

    Sum n_j (D_i+D_j)^2 |v_i-v_j| using the six sorted prefix sums. The
    diagonal contributes zero even for several cohorts with identical speed.
    """
    idx = np.argsort(speed, axis=1)
    n, d, v = (np.take_along_axis(a, idx, axis=1) for a in (number, diameter, speed))

    def signed(a):
        return 2 * np.cumsum(a, axis=1) - a.sum(axis=1, keepdims=True)

    def integral(a):
        return v * signed(a) - signed(a * v)

    rate = (
        np.pi
        / 4
        * efficiency
        * (d * d * integral(n) + 2 * d * integral(n * d) + integral(n * d * d))
    )
    out = np.empty_like(rate)
    np.put_along_axis(out, idx, np.maximum(rate, 0.0), axis=1)
    return out


def flight_population(config, obs):
    """The same number spectrum for physical particles and weighted cohorts."""
    subset = config.selection != "all"
    use_default = not subset and config.mass_source == "acm"
    pop = Population(config.case, calibrate=config.calibrate and use_default)
    if subset:
        psd = obs["psd"]
        pop.n = sum(psd["counts_m3"])
        pop.cdf = np.cumsum(psd["counts_m3"]) / pop.n
        pop.cdf[-1] = 1
        pop.lo, pop.hi = np.array(psd["low_um"]), np.array(psd["high_um"])
    if config.calibrate and not use_default:
        # Draw from the unscaled spectrum. The OAP option does not depend on
        # the mass reported by the retrieval used for the optical comparison.
        stats = variability()[config.case][config.selection]["aircraft_mass_mg_m3"]
        target = stats[config.mass_source]["mean"] * 1e-6
        pilot = pop.sample(np.random.default_rng(8731), 262144, stratify=True)
        pop.scale = np.cbrt(target / (pop.n * masses(pilot).mean()))
    if config.concentration_l is not None:
        n = config.concentration_l * 1e3
        if config.calibrate:
            pop.scale *= np.cbrt(pop.n / n)
        pop.n = n
    return pop


def _column_sample(config, obs):
    """Stratify the area-weighted PSD without changing the historical beam sampler."""
    pop = flight_population(config, obs)

    rng = np.random.default_rng([config.seed, 501])
    p = np.diff(np.r_[0.0, pop.cdf])
    d2 = (pop.lo**2 + pop.lo * pop.hi + pop.hi**2) / 3
    density = 0.2 + 0.8 * d2 / (p @ d2)
    cdf = np.cumsum(p * density)
    cdf[-1] = 1
    quantiles = (rng.random(config.count) + np.arange(config.count)) / config.count
    bins = np.searchsorted(cdf, quantiles, side="right")
    return pop._from_bins(rng, bins), 1 / density[bins], float(pop.scale)


class Column:
    def __init__(self, config, *, varied=False, roughness_deg=0.0):
        self.config = c = config
        self.varied = varied
        self.roughness_deg = roughness_deg
        self.max_limited_area = 0.0
        self.air = a = profile(c)
        self.time = 0.0
        self.vapor = a.rv * a.rho
        self.theta = a.t / a.pi
        s, w, self.scale = _column_sample(c, a.obs)
        self.seed_index = self.aggregate_index = None

        # Reserve a separate cohort for newly activated ice and for collision products.
        def add(kind, diameter, aspect, q):
            for field, value in zip(
                ("kind", "d", "r", "q"), (kind, diameter, aspect, q), strict=True
            ):
                x = getattr(s, field)
                setattr(s, field, np.append(x, np.asarray(value, dtype=x.dtype)))
            return len(s.d) - 1

        if c.nucleation_m3_s:
            self.seed_index = add(h.PLATE, 15e-6, 1, 0)
        if c.collision_efficiency:
            self.aggregate_index = add(h.PAIR, 100e-6, 0.2, 0.75)
        w = np.pad(w / w.sum(), (0, len(s) - len(w)))
        self.kind, self.q = (np.broadcast_to(x, (c.cells, len(w))) for x in (s.kind, s.q))
        self.base = s
        self.m0 = masses(s)
        self.number = a.n[:, None] * w
        self.ice = self.number * self.m0 * a.size_factor[:, None] ** 3
        self.aspect = self.ice * np.log(s.r)
        self.reservoir = tuple(x.copy() for x in (self.number, self.ice, self.aspect))
        self.initial_water = self.water()
        self.initial_number = self.number.sum() * a.dz
        self.initial_heat = self.heat()
        self.flux = dict(
            ice_in=0.0,
            ice_out=0.0,
            vapor_net=0.0,
            heat_net=0.0,
            number_net=0.0,
            activated=0.0,
            collisions=0.0,
            vanished=0.0,
            deposited=0.0,
        )
        self.net_ice = np.zeros(c.cells)
        self.net_vapor = np.zeros(c.cells)
        self.phase_mass = np.zeros(c.cells)
        self.steps = 0
        self.collision_steps = 0

    @property
    def temperature(self):
        return self.theta * self.air.pi

    def heat(self):
        return float(CP * np.dot(self.temperature, self.air.rho) * self.air.dz)

    def water(self):
        return float((self.vapor.sum() + self.ice.sum()) * self.air.dz)

    def balance(self):
        f = self.flux
        dw = self.water() - self.initial_water
        dn = self.number.sum() * self.air.dz - self.initial_number
        return dict(
            initial_water_kg_m2=self.initial_water,
            water_kg_m2=self.water(),
            ice_in_kg_m2=f["ice_in"],
            ice_out_kg_m2=f["ice_out"],
            vapor_net_kg_m2=f["vapor_net"],
            deposited_kg_m2=f["deposited"],
            water_residual_kg_m2=dw - f["ice_in"] + f["ice_out"] - f["vapor_net"],
            heat_residual_j_m2=self.heat()
            - self.initial_heat
            - f["heat_net"]
            - LS * f["deposited"],
            number_net_m2=f["number_net"],
            activated_m2=f["activated"],
            collisions_m2=f["collisions"],
            vanished_m2=f["vanished"],
            number_residual_m2=float(
                dn - f["number_net"] - f["activated"] + f["collisions"] + f["vanished"]
            ),
            steps=self.steps,
            **(
                {"collision_steps": self.collision_steps}
                if self.aggregate_index is not None
                else {}
            ),
            **(
                {"max_limited_area_fraction": self.max_limited_area}
                if self.config.growth == "mesh"
                else {}
            ),
        )

    def layer_budget(self):
        """Cumulative changes per unit volume at each fixed height."""
        initial_ice = self.reservoir[1].sum(axis=1)
        ice_residual = self.ice.sum(axis=1) - initial_ice - self.net_ice - self.phase_mass
        vapor_residual = self.vapor - self.air.rv * self.air.rho - self.net_vapor + self.phase_mass
        return dict(
            initial_ice_mg_m3=initial_ice * 1e6,
            phase_mg_m3=self.phase_mass * 1e6,
            advected_ice_mg_m3=self.net_ice * 1e6,
            advected_vapor_mg_m3=self.net_vapor * 1e6,
            phase_heating_k=self.phase_mass * LS / (CP * self.air.rho),
            ice_residual_kg_m3=ice_residual,
            vapor_residual_kg_m3=vapor_residual,
        )

    def particles(self):
        # Empty cohorts retain a finite reference size, with exactly zero optical weight.
        m = np.divide(
            self.ice,
            self.number,
            out=np.broadcast_to(self.m0, self.ice.shape).copy(),
            where=self.number > 0,
        )
        r = np.exp(
            np.divide(
                self.aspect,
                self.ice,
                out=np.broadcast_to(np.log(self.base.r), self.ice.shape).copy(),
                where=self.ice > 0,
            )
        )
        # Undo roundoff from forming extensive moments. A concentration
        # gradient alone must not change initial mesh vertices or their hashes.
        r = np.where(np.isclose(r, self.base.r, rtol=1e-14, atol=0), self.base.r, r)
        sh = Shapes(self.kind, np.ones_like(r), r, self.q)
        sh.d = np.cbrt(m / masses(sh))
        original = self.base.d * self.air.size_factor[:, None]
        sh.d = np.where(np.isclose(sh.d, original, rtol=1e-14, atol=0), original, sh.d)
        return sh, m

    def state(self):
        shapes, m = self.particles()
        _, area, cap = properties(shapes)
        if not self.config.settling:
            # Differential settling is also the only collision kernel in 1-D.
            return shapes, m, area, cap, np.zeros_like(m)
        t = self.temperature[:, None]
        rho = self.air.p[:, None] / (RD * t)
        rv = self.vapor[:, None] / self.air.rho[:, None]
        rho *= (1 + rv) / (1 + rv * RV / RD)
        speed = fall_speed(SimpleNamespace(density=rho, viscosity=viscosity(t)), shapes.d, m, area)
        return shapes, m, area, cap, speed

    def snapshot(self):
        shapes, m, area, _, speed = self.state()
        return Snapshot(
            self.time,
            self.air.z,
            self.temperature,
            self.air.p,
            self.vapor / self.air.rho,
            self.number.copy(),
            shapes,
            m,
            area,
            speed,
            self.balance(),
            self.layer_budget(),
        )

    def _clear_numerical_tail(self):
        # Exponentially depleted cohorts eventually underflow. The three
        # extensive moments have different units, so underflow at different
        # times would give unbounded mass/number or aspect/ice ratios.
        # This threshold is far below the precision of the initial ledger.
        tiny = np.sqrt(np.finfo(float).tiny)
        empty = (self.number < tiny) & (self.ice < tiny)
        if empty.any():
            self.number[empty] = self.ice[empty] = self.aspect[empty] = 0

    def _transport(self, speed, dt):
        a, c, f = self.air, self.config, self.flux
        vel = a.wind[:, None] - speed
        for field, initial, name in zip(
            (self.number, self.ice, self.aspect),
            self.reservoir,
            ("number", "ice", "aspect"),
            strict=True,
        ):
            ext = initial if c.boundary == "open" else np.zeros_like(field)
            faces = _flux(field, vel, ext, a.dz, c.mixing_m2_s)
            if c.boundary == "closed":
                faces[[0, -1]] = 0
            field -= dt / a.dz * np.diff(faces, axis=0)
            if name == "ice":
                self.net_ice -= dt / a.dz * np.diff(faces.sum(axis=1))
                inward = np.r_[faces[0], -faces[-1]]
                f["ice_in"] += dt * float(np.maximum(inward, 0).sum())
                f["ice_out"] += dt * float(np.maximum(-inward, 0).sum())
            elif name == "number":
                f["number_net"] += dt * float((faces[0] - faces[-1]).sum())
        # Advect mixing ratio and potential temperature by a constant dry-air
        # mass flux. Boundary air is supplied by the initial sounding.
        dry = a.rho * a.wind
        for field, initial, gas in (
            (self.vapor / a.rho, a.rv, True),
            (self.theta, a.t / a.pi, False),
        ):
            flux = _flux(field, dry, initial, a.dz, 0)
            flux[1:-1] -= c.mixing_m2_s * 0.5 * (a.rho[1:] + a.rho[:-1]) * np.diff(field) / a.dz
            change = -dt * np.diff(flux) / a.dz
            if gas:
                f["vapor_net"] += dt * float(flux[0] - flux[-1])
                self.net_vapor += change
                self.vapor += change
            else:
                f["heat_net"] += CP * a.dz * float(change @ a.pi)
                self.theta += change / a.rho
        if min(self.number.min(), self.ice.min(), self.vapor.min()) < 0:
            raise ArithmeticError("Нарушена положительность при переносе")
        self._clear_numerical_tail()

    def _phase(self, dt, cancel=None, progress=None):
        a, c, f = self.air, self.config, self.flux
        t = self.temperature
        sigma = humidity(t, a.p, self.vapor / a.rho) - 1
        shapes, m = self.particles()
        if c.growth == "off":
            target, new_r = m, shapes.r
        elif c.growth == "mesh":
            from .surface_growth import propose as mesh_proposal

            def update(done, total):
                if progress:
                    progress(self.time + dt * done / total)

            target, new_r, limited = mesh_proposal(
                shapes,
                m,
                self.number > 0,
                t,
                a.p,
                sigma,
                dt,
                c,
                self.varied,
                self.roughness_deg,
                cancel,
                update,
            )
            self.max_limited_area = max(limited, self.max_limited_area)
        else:
            cap = properties(shapes)[2]
            target, new_r = propose(shapes, m, cap, t, a.p, sigma, dt, c)
        dm = (target - m) * self.number
        birth = np.zeros_like(t)
        if self.seed_index is not None:
            birth = c.nucleation_m3_s * dt * (1 + sigma >= c.threshold_pct * 0.01)
            dm[:, self.seed_index] += birth * self.m0[self.seed_index]
        trial = dm.sum(axis=1)

        def residual(gain):
            return humidity(t + LS * gain / (a.rho * CP), a.p, (self.vapor - gain) / a.rho) - 1

        # Deposition warms the cell, sublimation cools it. Stop at the first
        # zero of the coupled ice saturation equation, not at a fixed-T limit.
        fraction = np.ones_like(t)
        overshoot = (trial > self.vapor) | (sigma * residual(np.minimum(trial, self.vapor)) < 0)
        fraction[abs(sigma) <= 1e-13] = 0
        if overshoot.any():
            lo, hi = np.zeros_like(t), np.ones_like(t)
            for _ in range(50):
                mid = (lo + hi) / 2
                good = (trial * mid <= self.vapor) & (
                    sigma * residual(np.minimum(trial * mid, self.vapor)) >= 0
                )
                lo, hi = np.where(good, mid, lo), np.where(good, hi, mid)
            fraction[overshoot] = lo[overshoot]
        frac = fraction[:, None]
        old = self.ice
        # Completely sublimated particles are removed, including their number.
        gone = (target <= 0) & (frac == 1) & (self.number > 0)
        f["vanished"] += float(self.number[gone].sum() * a.dz)
        self.number[gone] = 0
        if self.seed_index is not None:
            self.number[:, self.seed_index] += birth * fraction
            f["activated"] += float((birth * fraction).sum() * a.dz)
        self.ice = np.where(gone, 0, old + dm * frac)
        rlog = np.log(shapes.r) + frac * np.log(new_r / shapes.r)
        self.aspect = self.ice * rlog
        if self.seed_index is not None:
            j = self.seed_index
            self.aspect[:, j] += (
                birth * fraction * self.m0[j] * (np.log(self.base.r[j]) - rlog[:, j])
            )
        gain = (self.ice - old).sum(axis=1)
        self.phase_mass += gain
        self.vapor -= gain
        self.theta += LS * gain / (CP * a.rho * a.pi)
        f["deposited"] += float(gain.sum() * a.dz)

    def _collide(self, dt, cancel=None):
        """Subcycle the explicit pair sink without clipping either parent.

        The fastest occupied cohort sets a common step. Independently clipping
        each parent would violate pair symmetry and the number ledger. Update
        the aggregate size and settling speed between collision substeps.
        """
        j = self.aggregate_index
        if j is None:
            return
        remaining = dt
        while remaining > 0:
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Расчёт остановлен")
            shapes, _, _, _, speed = self.state()
            rate = encounter_rate(self.number, shapes.d, speed, self.config.collision_efficiency)
            rate[self.number == 0] = 0
            peak = rate.max()
            if peak == 0:
                return
            interval = min(remaining, 0.25 / peak)
            fraction = rate * interval
            count = (self.number * fraction).sum(axis=1) / 2
            mass = (self.ice * fraction).sum(axis=1)
            self.number *= 1 - fraction
            self.ice *= 1 - fraction
            self.aspect *= 1 - fraction
            self.number[:, j] += count
            self.ice[:, j] += mass
            self.aspect[:, j] += mass * np.log(self.base.r[j])
            self.flux["collisions"] += float(count.sum() * self.air.dz)
            self.collision_steps += 1
            self._clear_numerical_tail()
            remaining -= interval

    def _trial(self):
        trial = copy(self)
        for key in (
            "number",
            "ice",
            "aspect",
            "theta",
            "vapor",
            "flux",
            "phase_mass",
            "net_ice",
            "net_vapor",
        ):
            setattr(trial, key, getattr(self, key).copy())
        return trial

    def advance(self, until, cancel=None, *, sample=False, progress=None):
        """With sample=True an off-grid snapshot never changes later integration steps."""
        if not self.time <= until <= self.config.duration_s:
            raise ValueError("Время вне интервала расчёта")
        a, c = self.air, self.config
        while self.time < until - 1e-10:
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Расчёт остановлен")
            speed = self.state()[-1]
            # Both faces may carry material away from the same cell.
            rate = max(np.max(abs(a.wind[:, None] - speed)), np.max(abs(a.wind)))
            cfl = 0.4 * a.dz / max(rate + 2 * c.mixing_m2_s / a.dz, 1e-12)
            dt = min(c.dt_s, c.duration_s - self.time, cfl)
            if sample and until - self.time < dt - 1e-10:
                # Evaluate just the partial step on private prognostic arrays.
                # The next call resumes at the previous complete integration step.
                return self._trial().advance(until, cancel, progress=progress)
            dt = min(dt, until - self.time)
            # Mesh growth and collision substeps can be interrupted mid-step.
            # Commit the whole step only after its local sources are complete.
            interruptible = cancel is not None and (
                c.growth == "mesh" or self.aggregate_index is not None
            )
            target = self._trial() if interruptible else self
            target._transport(speed, dt)
            target._phase(dt, cancel, progress)
            target._collide(dt, cancel)
            if not (
                np.all(np.isfinite(target.ice))
                and np.all(target.ice >= 0)
                and np.all((target.temperature >= 180) & (target.temperature <= 235.15))
            ):
                raise ArithmeticError("Состояние вышло из диапазона модели")
            if interruptible:
                if cancel.is_set():
                    raise InterruptedError("Расчёт остановлен")
                self.__dict__.update(vars(target))
            self.steps += 1
            self.time += dt
        self.time = until
        return self.snapshot()
