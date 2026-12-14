"""Verification of the grid self-interaction correction."""

import numpy as np
import pytest
from scipy.fft import fftn, ifftn
from cirrus.air import LS
from cirrus.parcel_flow import PeriodicFlow, gather, scatter, stencil
from cirrus.parcel_model import Parcel, ParcelConfig
from cirrus.parcel_wake import Wake, lattice_response


def test_discrete_fundamental_solution_against_fourier_propagation():
    n = 48
    L = 0.3
    h = L / n
    rng = np.random.default_rng(42)
    sources = rng.uniform(0.11, 0.18, size=(3, 4, 3))
    x = sources[0] + rng.uniform(-h, h, (4, 3))
    sources[1:] = x + rng.uniform(-2 * h, 2 * h, (2, 4, 3))
    D = np.array([4.61e-5, 5.25e-5])
    times = np.array([0.0, 0.04, 0.67])
    a = lattice_response(x, sources, times, h, D)
    # Independent integration of the same stencil in a much larger box.
    k = -4 * np.sin(np.pi * np.fft.fftfreq(n)) ** 2 / h**2
    lap = k[:, None, None] + k[None, :, None] + k[None, None, :]
    for j, time in enumerate(times):
        for i, point in enumerate(x):
            p = stencil(sources[j, i : i + 1], n, L)
            y = fftn(scatter(np.ones(1), p, n) / h**3)
            for m, d in enumerate(D):
                z = ifftn(np.exp(time * d * lap) * y).real
                expected = gather(z, stencil(point[None, :], n, L))[0]
                assert a[j, i, m] == pytest.approx(expected, rel=1e-10, abs=1e-8)


def test_log_history_preserves_exchange_and_bounds_memory():
    ids = np.arange(4)
    flow = PeriodicFlow(0.2, 12, 0, 3e-5, 22)
    dt = 0.002
    x = np.array([[0.02, 0.16, 0.12], [0.15, 0.06, 0.044], [0.033, 0.1, 0.18], [0.2, 0.09, 0.13]])
    v = np.array([[0, 0, -u] for u in [0.0, 0.014, 0.1, 0.3]])
    m = np.array([1.0, -2.0, 1.0, 0.75]) * 1e-15
    a = b = Wake.empty(len(ids))
    for k in range(500):
        kw = (x + v * dt * (k + 0.5), m, flow, k * dt, dt, ids, ids, [])
        a = a.advance(*kw)
        b = b.advance(*kw, keep=500)
    assert a.spans.sum() == 500 and len(a.spans) <= 5 * np.log2(500)
    np.testing.assert_allclose(a.mass.sum(axis=0), m * 500, rtol=1e-14)
    args = (x + v, 0.2 / 12, 0.2, np.array([5e-5, 4e-5]), 0.45)
    np.testing.assert_allclose(a.correction(*args), b.correction(*args), rtol=0.02)
    # Replacing two precursors by an aggregate should not retain either plume as its own.
    c = a.advance(x, m, flow, 1.0, dt, ids, ids[[0, 2, 3]], [dict(survivor=2)])
    assert not c.mass[:, 1].any()
    assert c.mass[:, 0].sum() == pytest.approx(m[0] * 501, rel=1e-14, abs=0)


def test_stationary_single_crystal_only_feels_mean_depletion():
    # Keep one actual crystal near a cell corner, then suppress its motion.
    settings = dict(
        concentration_l=0.1,
        cluster=0.0,
        calibrate=False,
        epsilon=0.0,
        rhi_pct=120.0,
        growth="similar",
        grid=10,
        frames=1,
        dt_s=0.01,
        duration_s=0.3,
    )
    seed = next(s for s in range(20) if np.random.default_rng([s, 952]).poisson(0.8) == 1)

    def calculate(correct_self, coupling):
        f = Parcel(
            ParcelConfig(seed=seed, correct_self=correct_self, coupling=coupling, **settings)
        )
        assert f.n0 == 1
        f.p.v[:] = 0
        # Keep the slip at exactly zero on each step. Drag relaxation times are
        # evaluated before fixing speed, to avoid a singular zero response time.
        for _ in range(30):
            f.p.speed[:] = 0
            f.step(0.01)
        assert f.balance()["heat_residual_j"] == pytest.approx(0, abs=1.0e-16)
        assert (f.p.m.sum() - f.ice0) * LS == pytest.approx(
            f.balance()["sensible_heat_j"], rel=1e-10, abs=0
        )
        return f

    a = calculate(True, "local")
    b = calculate(False, "local")
    ref = calculate(False, "mixed")
    sa = a.diagnostic()[0]
    sb = b.diagnostic()[0]
    sr = ref.diagnostic()[0]
    assert abs(sa.ambient[0] - sr.ambient[0]) < 0.02 * abs(sb.ambient[0] - sr.ambient[0])
    assert abs(a.p.m[0] - ref.p.m[0]) < 0.02 * abs(b.p.m[0] - ref.p.m[0])
    assert sa.sampled[0] < sa.ambient[0] < 0.2
    assert np.ptp(a.y[..., 0]) > 0


def test_no_duplicate_self_across_boundary():
    L = 0.2
    wake = Wake(np.array([[[0.0, 0.0, 0.0]]]), np.array([[1.0]]), np.array([0.01]), np.array([1]))
    args = (0.01, L, np.array([5e-5, 4e-5]), 0.45)
    assert np.min(wake.correction(np.array([[0.002, 0, 0]]), *args)) > 0.0
    assert not wake.correction(np.array([[L + 0.002, 0, 0]]), *args).any()


def fixed_pair(r, coupling, dt=0.01):
    """Two immobile plates at fixed geometry, subject to a 20% initial excess."""
    from cirrus.geometry import Shapes, properties
    from cirrus.habits import PLATE
    from cirrus.parcel_particles import Particles

    cfg = ParcelConfig(
        epsilon=0.0,
        rhi_pct=120.0,
        duration_s=1.0,
        dt_s=dt,
        frames=1,
        growth="similar",
        stick=False,
        coupling=coupling,
    )
    a = Parcel(cfg)
    # Off-centre so the two CIC stencils differ. No sedimentation.
    x = np.array([[0.31, 0.41, 0.62], [0.31, 0.41, 0.62]]) * a.L
    x[1, 2] += r
    s = Shapes(np.full(2, PLATE), np.full(2, 0.0002), np.full(2, 0.2), np.zeros(2))
    m, _, cap = properties(s)
    fixed = Particles.make(np.arange(2), s, m, x, np.zeros_like(x), a.air)
    fixed.speed[:] = 0.0
    a.p = fixed
    a.wake = Wake.empty(2)
    for _ in range(round(1 / dt)):
        a.step(dt)
        # Keep the deposited mass in the gas history but the sink geometry
        # fixed, so the reference has a constant capacitance.
        a.p = fixed
    return 0.2 - a.diagnostic()[0].effective, a.air, a.diff, cap[0]


def analytical_pair(r, air, diff, cap):
    # Independent Volterra solver. Integrate the exact free-space responses
    # to each previous interval of forcing, using a fine piecewise constant
    # history of the unknown flux. Symmetry gives one scalar equation.
    from scipy.special import erfc
    from cirrus.air import RV, saturation_ice

    vapor = RV * air.t / (4 * np.pi * air.diffusivity * saturation_ice(air.t))
    thermal = 1 / air.growth_coefficient - vapor
    t = np.arange(1, 2001) / 2000.0
    step = (
        cap
        * air.growth_coefficient
        * (
            vapor * erfc(r / np.sqrt(4 * diff[0] * t))
            + thermal * erfc(r / np.sqrt(4 * diff[1] * t))
        )
        / r
    )
    k = np.diff(step, prepend=0.0)
    sigma = np.empty(len(t))
    for j in range(len(t)):
        sigma[j] = (0.2 - np.dot(k[1 : j + 1], sigma[:j][::-1])) / (1 + k[0])
    return 0.2 - sigma[-1]


@pytest.mark.parametrize("r", [0.001, 0.003, 0.006, 0.012])
def test_pair_feedback_against_transient_diffusion_and_heat(r):
    deficit, air, diff, cap = fixed_pair(r, "local")
    reference = analytical_pair(r, air, diff, cap)
    # Check the small depletion itself, not the much larger ambient RH.
    np.testing.assert_allclose(deficit, reference, rtol=0.02)
    if r == 0.003:
        grid, *_ = fixed_pair(r, "grid")
        assert np.all(grid < 0.25 * reference)
