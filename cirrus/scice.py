"""ScIce-2025 optics of randomly oriented populations. All fractions are by number."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .air import RHO_ICE
from .spectrum import MAX_UM, MIN_UM, distribution

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "results/scice"
HABITS = ("Droxtal", "Plate", "Column", "Bullet", "Arbitrary")
WAVES = (355, 532, 1064)
LABELS = ("Дрокстали", "Пластинки", "Столбики", "Пули", "Неправильные")
# State = log(number median), log(gamma shape), number fractions.
BASE = np.array([np.log(100.0), np.log(2.0), *([0.2] * 5)])
MODES = {
    "base": (),
    "median": (0,),
    "width": (1,),
    "size": (0, 1),
    "mix": (2,),
    "median_mix": (0, 2),
    "all": (0, 1, 2),
}
LIMITS = np.log([[20.0, 2000.0], [0.5, 20.0]])
OUTPUTS = (
    "iwc",
    "geo",
    "geolr",
    *[f"{name}{nm}" for nm in WAVES for name in ("alpha", "beta", "lr", "delta")],
)
SPECTRAL = ("geo", *[f"{name}{nm}" for nm in WAVES for name in ("beta", "delta")])


@lru_cache(maxsize=1)
def tables():
    with np.load(ROOT / "data/scice-2025.npz") as data:
        return {key: data[key] for key in data.files}


def interpolate(name, nm, d):
    """Piecewise linear in Dmax. Never extrapolate, including at the upper cutoff."""
    t = tables()[f"{name}_{nm}"]
    if np.min(d) < t[0, 0] or np.max(d) > t[-1, 0]:
        raise ValueError("Размер за пределами базы")
    return np.column_stack([np.interp(d, t[:, 0], v) for v in t[:, 1:].T])


@lru_cache(maxsize=3)
def grid(count=2048):
    # Log-midpoints include the Jacobian D in weights(), not in the kernels.
    edges = np.geomspace(MIN_UM, MAX_UM, count + 1)
    d = np.sqrt(edges[:-1] * edges[1:])
    cols = []
    for h in HABITS:
        names = [h] if h != "Arbitrary" else [h + str(i) for i in range(1, 5)]
        waves = [np.mean([interpolate(name, nm, d) for name in names], axis=0) for nm in WAVES]
        # IWC [mg/m3] and alpha, beta [km^-1, km^-1 sr^-1] per unit n [m^-3].
        cols.append(
            np.column_stack(
                [
                    waves[0][:, 0] * RHO_ICE * 1e-12,
                    *[v[:, 1:4] * 1e-9 for v in waves],
                    2 * waves[0][:, 4] * 1e-9,
                ]
            )
        )
    return d, np.log(d), np.stack(cols, axis=1)


def spectrum(median, k, count=2048):
    g = distribution(median, k)
    d, ld, _ = grid(count)
    p = k * ld - d / g.theta
    p = np.exp(p - p.max())
    return p / p.sum()


@lru_cache(maxsize=128)
def bulk(median, k, count=2048):
    return np.einsum("i,ijk->jk", spectrum(median, k, count), grid(count)[2])


def optical(data):
    """Ratios of sums. Rows contain ice mass, then Cext, M11 and M22 per wavelength."""
    values = [data[..., 0], data[..., 10], data[..., 10] / data[..., 2]]
    for j in (1, 4, 7):
        a, b, q = [data[..., l] for l in range(j, j + 3)]
        values.extend((a, b, a / b, (b - q) / (b + q)))
    return np.stack(values, axis=-1)


def params(x):
    d, k = np.exp(x[:2])
    return float(np.clip(d, 20, 2000)), float(np.clip(k, 0.5, 20))


def state(median, k, weights):
    distribution(median, k)
    w = np.asarray(weights, dtype=float)
    if w.shape != (5,) or not np.isfinite(w).all() or w.min() < 0 or not 0 < w.sum() < np.inf:
        raise ValueError("Нужны пять неотрицательных долей с ненулевой суммой")
    return np.r_[np.log([median, k]), w / w.sum()]


def scenario(n, x, target=None):
    if not 0 < n <= 1e10:
        raise ValueError("Недопустимая концентрация")
    d, k = params(x)
    w = x[2:] / x[2:].sum()
    terms = bulk(d, k) * n * w[:, None]
    total = terms.sum(axis=0)
    values = dict(zip(OUTPUTS, optical(total).tolist(), strict=True))
    g = distribution(d, k)
    d10, d90 = g.quantile([0.1, 0.9])
    errors = {key: values[key] / y - 1 for key, y in (target or {}).items()}
    score = float(np.sqrt(np.mean(np.log1p(list(errors.values())) ** 2))) if errors else None
    mape = float(np.mean(np.abs(list(errors.values())))) if errors else None
    return {
        "n": n,
        "median": d,
        "k": k,
        "mape": mape,
        "theta": g.theta,
        "d10": float(d10),
        "d90": float(d90),
        "weights": w.tolist(),
        "mass_share": (terms[:, 0] / total[0]).tolist(),
        "beta_share": (terms[:, 2] / total[2]).tolist(),
        "values": values,
        "errors": errors,
        "score": score,
    }


def derivatives(x):
    """Size derivative by symmetric log perturbation, fractions enter linearly."""
    low, high = LIMITS.T
    h = 1e-5
    ds = []
    for i in range(2):
        u, v = x[:2].copy(), x[:2].copy()
        u[i] = max(x[i] - h, low[i])
        v[i] = min(x[i] + h, high[i])
        ds.append(x[2:] @ (bulk(*params(v)) - bulk(*params(u))) / (v[i] - u[i]))
    return np.vstack([*ds, bulk(*params(x))])


def forward_gradient(x, n):
    t = n * (x[2:] @ bulk(*params(x)))
    dt = derivatives(x) * n
    jac = [dt[:, 0] / t[0], dt[:, 10] / t[10], dt[:, 10] / t[10] - dt[:, 2] / t[2]]
    for j in (1, 4, 7):
        a, i, q = t[j : j + 3]
        da, di, dq = dt[:, j : j + 3].T
        jac.extend((da / a, di / i, da / a - di / i, (di - dq) / (i - q) - (di + dq) / (i + q)))
    return np.log(optical(t)), np.stack(jac)


def fit(n, target, mode="all", start=BASE, initial=(), multi=True):
    """Constrained multi-start least squares in the log of each positive observable."""
    if (
        not 0 < n <= 1e10
        or not target
        or not all(k in OUTPUTS and 0 < v < np.inf for k, v in target.items())
    ):
        raise ValueError("Некорректная цель подбора")
    free = MODES[mode]
    if not free:
        return scenario(n, start, target)
    f = np.array([i for i in range(7) if min(i, 2) in free])
    bounds = [tuple(LIMITS[i]) if i < 2 else (0.0, 1.0) for i in f]

    def expand(v):
        x = start.copy()
        x[f] = v
        return x

    ids = [OUTPUTS.index(k) for k in target]
    obs = np.log(list(target.values()))

    def objective(v):
        x = expand(v)
        val, jac = forward_gradient(x, n)
        residual = val[ids] - obs
        return 0.5 * (residual @ residual), residual @ jac[ids][:, f]

    cons = []
    if 2 in free:
        cons = [
            {
                "type": "eq",
                "fun": lambda v: v[-5:].sum() - 1,
                "jac": lambda v: (f >= 2).astype(float),
            }
        ]
    guesses = [start, *initial]
    if multi and (0 in free or 1 in free):
        guesses.extend(
            [
                state(45, 5, [0.4, 0.15, 0.1, 0.25, 0.1]),
                state(165, 0.8, [0.05, 0.2, 0.05, 0.4, 0.3]),
            ]
        )
        if 2 in free:
            guesses.extend(
                [
                    state(95, 10, [0.02, 0.04, 0.02, 0.9, 0.02]),
                    state(220, 3, [0.15, 0.04, 0.02, 0.02, 0.77]),
                ]
            )
    candidates = []
    for x0 in guesses:
        v = x0[f]
        r = minimize(
            objective,
            v,
            jac=True,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"ftol": 1e-13, "maxiter": 180},
        )
        for sol in [v, r.x]:
            x = expand(sol)
            if np.isfinite(x).all() and abs(x[2:].sum() - 1) < 1e-7 and x[2:].min() >= -1e-10:
                x[2:] = x[2:].clip(min=0) / x[2:].clip(min=0).sum()
                pred = scenario(n, x, target)
                candidates.append(pred)
    return min(candidates, key=lambda t: t["score"])


def as_state(row):
    return state(row["median"], row["k"], row["weights"])


def compare(n, target):
    results = {}
    for mode in MODES:
        extra = {
            "size": ["median", "width"],
            "median_mix": ["median", "mix"],
            "all": ["size", "median_mix"],
        }.get(mode, [])
        results[mode] = fit(n, target, mode, initial=[as_state(results[m]) for m in extra])
    return results
