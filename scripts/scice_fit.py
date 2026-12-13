"""Fit bulk observations, withhold contiguous satellite profile groups, compare known clouds."""

import csv
import json

import numpy as np
from scipy.optimize import least_squares

from cirrus.scice import (
    BASE,
    FOLDER,
    HABITS,
    LIMITS,
    ROOT,
    SPECTRAL,
    as_state,
    compare,
    fit,
    params,
    scenario,
    state,
)
from cirrus.spectrum import distribution


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def projected_size(check):
    # Independent size constraint. Do not apply the generator's IWC calibration.
    ref = np.array([check[k] for k in ("d10", "d50", "d90")]) * 1.25

    def residual(x):
        return np.log(distribution(*params(x)).quantile([0.1, 0.5, 0.9]) / ref)

    res = least_squares(residual, BASE[:2], bounds=LIMITS.T)
    return state(*params(res.x), BASE[2:])


def flight_fit(f):
    fits = compare(f["n"], f["target"])
    fits["oap"] = fit(f["n"], f["target"], "mix", start=projected_size(f["check"]))
    return fits


def alternatives(n, t, best):
    solutions = [best]
    rng = np.random.default_rng(42)
    for i in range(24):
        w = np.eye(5)[i] if i < 5 else rng.dirichlet(np.ones(5))
        x = state(65 if i < 5 else rng.uniform(30, 145), 2 if i < 5 else rng.uniform(0.5, 11), w)
        trial = fit(n, t, start=x, multi=False)
        if trial["score"] <= best["score"] + 1e-4:
            solutions.append(trial)
    return [
        {"median": s["median"], "k": s["k"], "weights": s["weights"], "score": s["score"]}
        for s in solutions
    ]


def flights():
    cases = json.loads((ROOT / "data/scice-flights.json").read_text())
    for name, row in cases.items():
        row["type"] = "flight"
        row["fits"] = flight_fit(row)
        row["alternatives"] = alternatives(row["n"], row["target"], row["fits"]["all"])
        tests = []
        for fold in row.pop("folds"):
            train, test = fold["train"], fold["test"]
            preds = {
                key: scenario(test["n"], as_state(p), test["target"])
                for key, p in flight_fit(train).items()
            }
            tests.append(
                {
                    "records": test["records"],
                    "profiles": test["profiles"],
                    "n": test["n"],
                    "target": test["target"],
                    "check": test["check"],
                    "predictions": preds,
                }
            )
        for mode, model in row["fits"].items():
            pp = [test["predictions"][mode] for test in tests]
            model["test_mape"] = float(np.mean([z["mape"] for z in pp]))
            model["test_errors"] = {
                k: float(np.mean([abs(z["errors"][k]) for z in pp])) for k in row["target"]
            }
        write_json(FOLDER / (name + "-folds.json"), tests)
    return cases


def controls():
    n = 42201.0
    x = state(124.0, 2.0, [0.13, 0.14, 0.08, 0.23, 0.42])
    truth = scenario(n, x)
    obs = {k: truth["values"][k] for k in SPECTRAL}
    row = {"type": "test", "n": n, "target": obs, "truth": truth, "fits": compare(n, obs)}
    rng = np.random.default_rng(11497)
    draws = []
    for i in range(32):
        perturbed = {key: float(v * np.exp(rng.normal(0, 0.02))) for key, v in obs.items()}
        s = fit(n, perturbed)
        draws.append(
            {
                "trial": i,
                "median": s["median"],
                "k": s["k"],
                "score": s["score"],
                "weights": s["weights"],
                "mixture_tv": float(0.5 * np.abs(x[2:] - s["weights"]).sum()),
                "target": perturbed,
            }
        )
    write_json(FOLDER / "noise.json", draws)
    row["noise"] = {
        k: np.quantile([r[k] for r in draws], [0.1, 0.5, 0.9], axis=0).tolist()
        for k in ["median", "k", "mixture_tv", "weights"]
    }
    return {"control": row}


def model_cases():
    out = {}
    for name, m in json.loads((FOLDER / "mbs.json").read_text()).items():
        t = {"geo": m["alpha"]}
        for nm, obs in m["obs"].items():
            t["beta" + nm] = m["n"] * obs["m11"] * 1e-9
            t["delta" + nm] = obs["delta"]
        fits = compare(m["n"], t)
        if m["k"] is not None:
            fits["known"] = fit(m["n"], t, "mix", start=state(m["median"], m["k"], BASE[2:]))
        out["mbs-" + name] = {"type": "mbs", "n": m["n"], "target": t, "truth": m, "fits": fits}
    return out


def report(cases):
    write_json(FOLDER / "fits.json", cases)
    rows = []
    for name, case in cases.items():
        t = case["target"]
        for mode, m in case["fits"].items():
            row = dict(
                case=name,
                mode=mode,
                n_m3=m["n"],
                d50_um=m["median"],
                gamma_k=m["k"],
                theta_um=m["theta"],
                d10_um=m["d10"],
                d90_um=m["d90"],
                **dict(zip(HABITS, m["weights"], strict=True)),
                rms_log=m["score"],
                mape=m["mape"],
                test_mape=m.get("test_mape"),
                **m["values"],
            )
            for key in ["geo", "iwc", "geolr", *SPECTRAL[1:]]:
                row["target_" + key] = t.get(key)
                row["relative_error_" + key] = m["errors"].get(key)
            rows.append(row)
            if mode in ["size", "all", "known", "oap"]:
                print(
                    name,
                    mode,
                    round(m["median"], 2),
                    round(m["k"], 3),
                    np.around(m["weights"], 3),
                    "MAPE",
                    round(m["mape"] * 100, 3),
                    "test",
                    round(m.get("test_mape", 0) * 100, 2),
                )
    with (FOLDER / "fits.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    FOLDER.mkdir(exist_ok=True, parents=True)
    report({**flights(), **controls(), **model_cases()})
