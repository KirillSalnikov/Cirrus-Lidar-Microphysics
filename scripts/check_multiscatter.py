"""Cross-check the ice-only scalar lidar return with Hogan's Multiscatter 1.2.11.

The external executable is only required to repeat this comparison. It is
not linked into the model. Its inputs are generated from the same five
prescribed layers and overlying ice as in the main receiver calculation.
"""

import argparse
from dataclasses import replace
import hashlib
from io import StringIO
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.special import erf, j1

from cirrus.atlid import EARTH_M, INST, LASER, WAVE, Receiver, simulate, upper_radii
from cirrus.column import Column, ColumnConfig
from cirrus.column_optics import Optics, OpticsConfig
from cirrus.lidar import ROOT

SOURCE = "https://www.met.reading.ac.uk/clouds/multiscatter/multiscatter-1.2.11.tar.gz"
SOURCE_SHA256 = "c7fb1277d0836febea67e49f5be543743956a1a52b495422db24abf691ce9f17"
STEPS = (25, 5, 2.5, 1.25, 0.625)


def controls(case):
    col = Column(ColumnConfig(case=case, count=16, growth="off"))
    air = col.air
    obs = air.obs
    # Match the atmospheric terms in both programs. Isolate the purely
    # scattering ice without ozone, air, aerosol or liquid water.
    air.obs = dict(obs, tau_particles_above=obs["tau_ice_above"])
    air.reference["other_m_inv"][:] = 0
    alpha = air.reference["alpha_m_inv"]
    beta = air.reference["beta_m_inv_sr_inv"]
    area = np.full_like(alpha, alpha[2] / (2 * obs["n_m3"]))
    op = Optics(alpha, beta, np.zeros_like(beta), beta[:, None], area, {})
    rx = Receiver(pulse_ns=0, orders=32, molecular=False, cone_mode="flat")
    return col, op, rx


def geometry(col, rx):
    angle = np.deg2rad(OpticsConfig().tilt_deg)
    sat = EARTH_M + INST["orbit_km"] * 1000
    rc = EARTH_M + col.air.obs["altitude_m"]
    cosine = np.sqrt(1 - (sat * np.sin(angle) / rc) ** 2)
    distance = sat * np.cos(angle) - rc * cosine
    # Multiscatter takes 1/e angular radius and receiver half-width.
    tx = np.tan(rx.divergence_urad * 0.5e-6) / np.sqrt(-np.log1p(-LASER["ee"]))
    fov = np.tan(rx.fov_urad * 0.5e-6)
    return distance, cosine, tx, fov


def ice_layers(col, op):
    """Boundaries rise from -250 m. Intervals above the top conserve optical depth."""
    obs = col.air.obs
    z = np.asarray(obs["level_m"])
    upper = z[z >= 250]
    tau = np.interp(upper, z, obs["tau_ice_above"])
    if tau[-1] != 0 or np.any(np.diff(tau) > 0):
        raise ValueError("Incomplete upper column")
    alpha = np.r_[op.alpha, -np.diff(tau) / np.diff(upper)]
    # Only the five lower gates are compared. The constant aloft is an
    # arbitrary nonzero denominator in gates above the comparison region.
    ratio = np.r_[op.alpha / op.beta, np.full(len(upper) - 1, 30.0)]
    radius = np.r_[np.sqrt(op.mean_area / np.pi), upper_radii(col, upper, None)[:-1]]
    edges = np.r_[np.arange(-250, 250, 100), upper]
    return edges, alpha, ratio, radius


def input_profile(col, op, rx, step, asymmetry):
    edges, alpha, ratio, radius = ice_layers(col, op)
    distance, cosine, tx, fov = geometry(col, rx)
    if np.any(np.diff(edges) % step != 0):
        raise ValueError("The reference grid must subdivide every layer")
    heights = np.arange(edges[-1] - step / 2, edges[0], -step)
    i = np.searchsorted(edges, heights) - 1
    # Use flight level as zero in the external code. The instrument altitude
    # and all distances from this level are along the slant path.
    line = f"{len(i)} {WAVE:.16g} {distance:.16g} {tx:.16g} {fov:.16g}\n"
    return line + "".join(
        f"{z / cosine:.16g} {alpha[k]:.16g} {radius[k]:.16g} {ratio[k]:.16g} 0 1 {asymmetry} 1\n"
        for z, k in zip(heights, i, strict=True)
    )


def external(executable, col, op, rx, step, small, wide, asymmetry=0.85):
    text = input_profile(col, op, rx, step, asymmetry)
    proc = subprocess.run(
        [str(executable), "-quiet", "-algorithms", small, wide],
        input=text,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode:
        raise RuntimeError(f"Multiscatter {small}/{wide}: {proc.stderr}")
    x = np.loadtxt(StringIO(proc.stdout))
    if x.shape != (int(text.split()[0]), 5) or not np.isfinite(x).all():
        raise ValueError("Unexpected output from Multiscatter")
    # Its first field of view is calibrated to unit direct response.
    # Convert that convention back to photons accepted by a finite disk.
    _, _, tx, fov = geometry(col, rx)
    accepted = -np.expm1(-((fov / tx) ** 2))
    last = x[-int(500 / step) :, 4]
    return last.reshape(5, -1).mean(axis=1)[::-1] * accepted * 1e6


def analytic(col, op, rx):
    _, cosine, tx, fov = geometry(col, rx)
    edges, alpha, _, _ = ice_layers(col, op)
    dt = np.diff(edges) * alpha / cosine
    above = np.cumsum(dt[::-1])[::-1][1:6]
    return (
        op.beta
        * 1e6
        * -np.expm1(-((fov / tx) ** 2))
        * np.exp(-2 * above)
        * -np.expm1(-2 * dt[:5])
        / (2 * dt[:5])
    )


def hankel(col, op, rx, *, nodes=64):
    """All orders for a Gaussian diffraction lobe in continuous ice layers.

    The probability-generating function of the Poisson forward events
    turns their weighted sum into one exponential. Integrate its exponent
    exactly in each layer with erf, independently of the sampled paths and
    the external model. Only the disk transform and target height use
    Gauss-Legendre quadrature. Radial frequencies run to exp(-48).
    """
    distance, cosine, tx, fov = geometry(col, rx)
    edges, alpha, _, radius = ice_layers(col, op)
    x, w = np.polynomial.legendre.leggauss(nodes // 4)
    z = np.arange(-200, 201, 100)[:, None] + 50 * x
    ds = np.maximum(0, edges[None, :] - z.reshape(-1, 1)) / cosine
    tau = np.diff(ds, axis=1) @ alpha
    u, du = np.polynomial.legendre.leggauss(nodes)
    u = (1 + u) * np.sqrt(48) / 2
    kernel = du * np.sqrt(48) * (fov / tx) * j1(2 * u * fov / tx) * np.exp(-(u**2))
    k = 2 * u[None, :] / (tx * (distance - z.reshape(-1, 1) / cosine))
    b = k[:, :, None] * (WAVE / (2 * np.pi * radius))
    transform = np.sqrt(np.pi) / (2 * b) * (erf(b * ds[:, None, 1:]) - erf(b * ds[:, None, :-1]))
    forward = np.einsum("ijk,k->ij", transform, alpha)
    accepted = np.exp(forward - 2 * tau[:, None]) @ kernel
    return op.beta * 1e6 * (accepted.reshape(z.shape) @ w) / 2


def internal(col, op, rx):
    state = col.snapshot()
    result = {}
    for key, r in (
        ("single", replace(rx, orders=1)),
        ("moments", replace(rx, path_samples=0)),
        ("default", replace(rx, orders=Receiver().orders)),
        ("paths", replace(rx, path_samples=4096)),
    ):
        f = simulate(col, state, op, OpticsConfig(), r)
        result[key] = (1e6 * f["apparent_total_m_inv_sr_inv"][:, 0]).tolist()
    return result


def compare(case, executable):
    col, op, rx = controls(case)
    reference = analytic(col, op, rx)
    model = internal(col, op, rx)
    np.testing.assert_allclose(model["single"], reference, atol=0, rtol=4e-7)
    continuous = hankel(col, op, rx, nodes=128)
    np.testing.assert_allclose(continuous, hankel(col, op, rx), atol=0, rtol=1e-10)
    rows = []
    for step in STEPS:
        single = external(executable, col, op, rx, step, "single", "none")
        np.testing.assert_allclose(single, reference, atol=0, rtol=6e-6)
        pvc = external(executable, col, op, rx, step, "fast", "none")
        wide = external(executable, col, op, rx, step, "fast", "lidar")
        rows.append(dict(step_m=step, single=single.tolist(), pvc=pvc.tolist(), tdts=wide.tolist()))
        print(case, step, single[2], pvc[2], wide[2], flush=True)
    sensitivity = {
        str(g): external(executable, col, op, rx, STEPS[-1], "fast", "lidar", g).tolist()
        for g in (0.75, 0.9)
    }
    edges, alpha, _, _ = ice_layers(col, op)
    _, cosine, tx, fov = geometry(col, rx)
    tau = float(np.diff(edges.clip(min=0)) @ alpha / cosine)
    return dict(
        tau_to_flight=tau,
        acceptance=float(-np.expm1(-((fov / tx) ** 2))),
        analytic_single=reference.tolist(),
        hankel=continuous.tolist(),
        tdts_asymmetry=sensitivity,
        model=model,
        external=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True, help="Multiscatter 1.2.11 executable")
    parser.add_argument("--out", type=Path, default=ROOT / "results/column/multiscatter.json")
    args = parser.parse_args()
    exe = args.binary.resolve(strict=True)
    result = dict(
        source=SOURCE,
        source_sha256=SOURCE_SHA256,
        executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
        units="Mm^-1 sr^-1",
        offsets_m=[-200, -100, 0, 100, 200],
        asymmetry=0.85,
        albedo=1.0,
        path_samples=4096,
        default_path_samples=Receiver().path_samples,
    )
    for case in ("verify2", "verify6"):
        result[case] = compare(case, exe)
        print(case, result[case]["model"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
