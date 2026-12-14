"""Check forward-scattering heights by an independent Fourier–Bessel integral."""

import argparse
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from scipy.special import j1

from cirrus.atlid import EARTH_M, INST, LASER, WAVE, overlap, upper_radii
from cirrus.column import Column
from cirrus.evolution import Experiment, load_experiment, replay
from cirrus.lidar import ROOT
from cirrus.paths import Screens, path_quadrature

SIZES = (256, 1024, 4096)


def hankel(screens, fov, w, count, nodes=100):
    """Accepted fraction at each order for a mixture of circular Gaussians.

    The Fourier transform of the displacement distribution of j events is
    the j-th power of the transform of a single event. Angular integration
    of the inverse transform over the disk gives its J1 radial kernel.
    """
    disp = screens.width2 * screens.location**2  # reversal at zero
    k, weight = np.polynomial.legendre.leggauss(nodes)
    k = (k + 1) * np.sqrt(96) / w
    kernel = weight * np.sqrt(96) / w * fov * j1(k * fov) * np.exp(-k * k * w * w / 8)
    transform = np.exp(-(k[:, None] ** 2) * disp / 4) @ (screens.depth / screens.depth.sum())
    return kernel @ (transform[:, None] ** np.arange(count))


def at_flight(config, area, alpha):
    """Build the geometry independently, with the turn at the aircraft itself."""
    column = Column(config.column)
    a = column.air
    obs = a.obs
    r = config.receiver
    angle = np.deg2rad(config.optics.tilt_deg)
    rs = EARTH_M + INST["orbit_km"] * 1e3
    rc = EARTH_M + obs["altitude_m"]
    cosine = np.sqrt(1 - (rs / rc * np.sin(angle)) ** 2)
    center = rs * np.cos(angle) - rc * cosine
    fov = center * np.tan(r.fov_urad * 0.5e-6)
    w = center * np.tan(r.divergence_urad * 0.5e-6) * np.sqrt(-2 / np.log1p(-LASER["ee"]))
    top = a.dz * len(a.z) / 2
    z = np.asarray(obs["level_m"])
    levels = np.r_[top, z[z > top]]
    tau = np.interp(levels, z, obs["tau_ice_above"])
    upper = (levels + np.r_[levels[1:], levels[-1]]) / 2
    depth = np.maximum(0, -np.diff(tau, append=0))
    radii = upper_radii(column, levels, None)
    lower = np.arange(top) + 0.5
    idx = np.floor((lower + top) / a.dz).astype(int)
    var = np.r_[(WAVE / (np.pi * radii)) ** 2, WAVE**2 / (np.pi * area[idx])]
    screens = Screens(np.r_[depth, alpha[idx]] / cosine, -np.r_[upper, lower] / cosine, var)
    ti = screens.depth.sum()
    prob = np.cumprod(np.r_[1.0, ti / np.arange(1, r.orders)]) * np.exp(-ti)
    exact = hankel(screens, fov, w, r.orders)
    refined = hankel(screens, fov, w, r.orders, nodes=200)
    np.testing.assert_allclose(refined, exact, atol=2e-12, rtol=0)
    mean_disp = (screens.depth @ (var * screens.location**2)) / ti
    fast = overlap(fov, w, np.arange(r.orders) * mean_disp)

    def evaluate(value):
        return dict(
            acceptance=float(value @ prob),
            relative_error=float((value @ prob) / (exact @ prob) - 1),
            by_order=value.tolist(),
        )

    estimates = {}
    for n in SIZES:
        accept, _, _ = path_quadrature(
            screens, np.array([0.0]), np.array([ti]), np.array([w]), np.array([fov]), r.orders, n
        )
        estimates[str(n)] = evaluate(accept[:, 0])
    return dict(
        tau=float(ti),
        fov_m=float(fov),
        w_m=float(w),
        hankel=evaluate(exact),
        moments=evaluate(fast),
        sobol=estimates,
        relative_gain=float((exact @ prob) / (fast @ prob) - 1),
    )


def evaluate(file):
    data, files = load_experiment(file)
    cfg = Experiment.parse(data["settings"])
    with np.load(BytesIO(files["optics/t000.npz"]), allow_pickle=False) as op:
        analytic = at_flight(cfg, op["mean_area"], op["alpha"])
    trials = []
    for n in (0, *SIZES):
        test = replace(cfg, receiver=replace(cfg.receiver, path_samples=n))
        rx = replay(test, data, files)["frames"][0]["receiver"]
        j = len(rx["levels_m"]) // 2
        mie, ray = np.asarray(rx["apparent_total_m_inv_sr_inv"][j]) * 1e6
        trials.append(
            dict(
                path_samples=n,
                mie=float(mie),
                ray=float(ray),
                photons=float(sum(rx["photons"][j])),
                cross=rx["photons"][j][2],
                maximum_tail=rx["max_cone_tail_probability"],
            )
        )
    return dict(
        flight_level=analytic,
        gate=trials,
        units="Mm^-1 sr^-1",
        archive=file.name,
        seed=cfg.column.seed,
        particles=cfg.column.count,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, default=ROOT / "results/column")
    parser.add_argument("--out", type=Path, default=ROOT / "results/column/paths.json")
    args = parser.parse_args()
    result = {}
    for case in ("verify2", "verify6"):
        result[case] = evaluate(args.episodes / f"{case}-cone.zip")
        direct = result[case]["flight_level"]
        print(
            case,
            direct["relative_gain"],
            direct["sobol"]["4096"]["relative_error"],
            result[case]["gate"][-1],
            flush=True,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
