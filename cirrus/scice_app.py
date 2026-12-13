"""Loopback ScIce viewer and export. The scattering tables are orientation averages."""

import json
from urllib.parse import parse_qsl

import numpy as np

from .air import RHO_ICE
from .lidar import to_csv
from .sampling import Population, observations
from .scice import (
    FOLDER,
    HABITS,
    MODES,
    WAVES,
    compare,
    fit,
    interpolate,
    scenario,
    state,
)
from .spectrum import distribution


def particles(model, seed=650716, count=12000):
    """Fixed-N ideal gas, with the selected mixture independent of Dmax."""
    rng = np.random.default_rng(seed)
    side = (count / model["n"]) ** (1 / 3)
    xyz = rng.uniform(-0.5 * side, 0.5 * side, (3, count))
    size = distribution(model["median"], model["k"]).quantile(rng.random(count))
    classes = rng.choice(HABITS, size=count, p=model["weights"]).astype("U12")
    mask = classes == "Arbitrary"
    classes[mask] = [f"Arbitrary{i}" for i in rng.integers(1, 5, mask.sum())]
    data = {
        "id": np.arange(count),
        "x_m": xyz[0],
        "y_m": xyz[1],
        "z_m": xyz[2],
        "habit": classes,
        "Dmax_um": size,
    }
    for nm in WAVES:
        terms = np.empty((count, 5))
        for key in np.unique(classes):
            mask = classes == key
            terms[mask] = interpolate(key, nm, size[mask])
        if nm == 355:
            data["mass_kg"] = terms[:, 0] * RHO_ICE * 1e-18
            data["area_um2"] = terms[:, 4]
        data[f"Cext_{nm}_um2"] = terms[:, 1]
        data[f"M11_{nm}_um2_sr"] = terms[:, 2]
        data[f"M22_{nm}_um2_sr"] = terms[:, 3]
    return data


def reference_cdf(case, row, d):
    if row["type"] == "flight":
        psd = observations()[case]["psd"]
        lo, hi, p = [np.array(psd[k]) for k in ("low_um", "high_um", "counts_m3")]
        return np.clip((d[:, None] / 1.25 - lo) / (hi - lo), 0, 1) @ (p / p.sum())
    t = row["truth"]
    if t["k"] is None:
        return 1 - Population(t["case"]).above_um(d)
    return 1 - distribution(t["median"], t["k"]).above(d)


def current_beam(args):
    """Single-wavelength isotropic MBS-fast target sent by the result panel."""
    nm = int(args.pop("nm", "0"))
    case = args.pop("case", "")
    count = int(args.pop("count", "0"))
    n, d, k, geo, beta, delta, iwc = [
        float(args.pop(key, "nan")) for key in ("n", "d0", "k0", "geo", "beta", "delta", "iwc")
    ]
    if (
        case not in ("verify2", "verify6")
        or nm not in WAVES
        or not 2 <= count <= 12000
        or not 1 <= n <= 1e9
        or not 0 < d <= 10000
        or not (k == 0 or 0.5 <= k <= 20)
        or not all(0 < a < 1e10 for a in (geo, beta, delta, iwc))
    ):
        raise ValueError("Проверьте параметры пучка")
    if k:
        distribution(d, k)
    return {
        "type": "beam",
        "n": n,
        "nm": nm,
        "count": count,
        "target": {"geo": geo, f"beta{nm}": beta, f"delta{nm}": delta},
        "truth": {"case": case, "median": d, "k": k or None, "iwc": iwc},
    }


def query_model(query, download=False):
    args = dict(parse_qsl(query, strict_parsing=True, max_num_fields=24))
    preset = args.pop("preset", "verify2")
    cases = json.loads((FOLDER / "fits.json").read_text())
    if preset == "beam":
        row = current_beam(args)
        n, target = row["n"], row["target"]
        if args.pop("compare", "0") == "1" and not args and not download:
            row["fits"] = compare(n, target)
            return "application/json; charset=utf-8", json.dumps(row, allow_nan=False).encode()
    elif preset == "custom":
        row = None
        target = {k: float(args.pop(k, "nan")) for k in ("geo", "iwc", "geolr")}
        if not all(1e-10 < v < 1e6 for v in target.values()):
            raise ValueError("Проверьте наблюдения")
        n = float(args.pop("n", "nan"))
    elif preset in cases:
        row = cases[preset]
        n = row["n"]
        target = row["target"]
    else:
        raise ValueError("Нет такого опыта")
    x = state(
        float(args.pop("median", "100")),
        float(args.pop("k", "2")),
        [float(args.pop(f"w{j}", ".2")) for j in range(5)],
    )
    mode = args.pop("fit", "base")
    seed = int(args.pop("seed", "650716"))
    if mode not in MODES or args or not 0 <= seed <= 2**31 - 1 or not 1 <= n <= 1e9:
        raise ValueError("Недопустимый параметр")
    model = fit(n, target, mode, start=x) if mode != "base" else scenario(n, x, target)
    if download:
        return "text/csv; charset=utf-8", to_csv(particles(model, seed)).encode()
    d = np.geomspace(15, 10000, 160)
    g = distribution(model["median"], model["k"])
    out = {
        "model": model,
        "target": target,
        "diameters": d.tolist(),
        "cdf": (1 - g.above(d)).tolist(),
        "reference": None if row is None else reference_cdf(preset, row, d).tolist(),
    }
    return "application/json; charset=utf-8", json.dumps(out, allow_nan=False).encode()
