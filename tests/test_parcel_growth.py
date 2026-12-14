from types import SimpleNamespace
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import erfc

from cirrus.air import Air, LS
from cirrus.column_air import CP, mixing_ratio, saturation_ice
from cirrus.geometry import Shapes, properties
from cirrus.parcel_flow import stencil
from cirrus.parcel_growth import Exchange, Fluxes, coupled_flux, interactions, plume_fraction


def config(coupling="local", growth="similar"):
    return SimpleNamespace(
        width_m=0.2, grid=10, coupling=coupling, growth=growth, basal=1, prism=1, seed=12
    )


def state(saturation=1.1, coupling="local", growth="similar"):
    air = Air(228.0, 27000.0, 10000.0, 0.02, saturation)
    e = saturation * saturation_ice(air.t)
    rho = air.density - e / (461.5 * air.t)
    s = Shapes(np.array([2, 2]), np.full(2, 0.0002), np.full(2, 0.2), np.zeros(2))
    m, _, cap = properties(s)
    x = np.array([[0.0005, 0.1, 0.1], [0.1995, 0.1, 0.1]])
    ex = Exchange(config(coupling, growth), air, rho, rho * mixing_ratio(e, air.p))
    return ex, x, s, m, cap, np.zeros((10, 10, 10, 2))


def test_kernel_limits_and_drifting_green_function():
    r = np.array([0.0008, 0.001, 0.005, 0.012])
    u = np.array([0.02, 0.04, 0.067, 0.5])
    proj = u * r * np.array([1, -0.5, 0.9, 1])
    D = 5e-5
    age = 0.12
    np.testing.assert_allclose(
        plume_fraction(r, 0, 0, D, age), erfc(r / np.sqrt(4 * D * age)), rtol=1e-14
    )
    np.testing.assert_allclose(plume_fraction(r, proj, u, D, 0), 0)

    # Independent quadrature of the time-dependent fundamental solution.
    def integral(r, p, v):
        def kernel(t):
            d2 = r * r - 2 * t * p + t * t * v * v
            return np.exp(-d2 / (4 * D * t)) / (4 * np.pi * D * t) ** 1.5

        return 4 * np.pi * D * r * quad(kernel, 0, age, epsabs=1e-12, epsrel=1e-11)[0]

    expected = [integral(*a) for a in zip(r, proj, u, strict=True)]
    np.testing.assert_allclose(plume_fraction(r, proj, u, D, age), expected, rtol=1e-10)
    with np.errstate(over="raise"):
        np.testing.assert_allclose(plume_fraction(r, 100 * r, 100, D, 10), 1)


@pytest.mark.parametrize("rh", [0.95, 1.1])
def test_symmetric_pair_converges_to_analytic_shielding(rh):
    ex, x, s, m, cap, y = state(rh)
    flux, _ = ex.evaluate(s, m, cap, x, np.zeros_like(x), y, 1e12, 1e-4)
    factor = cap[0] / 0.001
    # mdot = G C (sigma - mdot/(rG)) in the differential limit.
    np.testing.assert_allclose(flux.effective, (rh - 1) / (1 + factor), rtol=5e-8)
    np.testing.assert_allclose(flux.mass[0], flux.mass[1])
    assert flux.iterations > 0 and flux.pairs == 1
    assert np.all(abs(flux.effective) < abs(flux.ambient))


def test_no_self_no_remote_and_downstream_only_in_high_peclet_limit():
    ex, x, s, m, cap, y = state()
    v = np.tile([3.0, 0, 0], (2, 1))
    # Particle 0 is downstream from 1 through the periodic face.
    flux, _ = ex.evaluate(s, m, cap, x, v, y, 1.0, 0.001)
    assert flux.effective[0] < 0.099 and abs(flux.effective[1] - 0.1) < 1e-10
    x[1, 0] = 0.05
    i, j, w, _ = interactions(x, s.d, v, 0.2, 0.02, 1, ex.air, ex.rho)
    assert not len(w)
    flux, _ = ex.evaluate(s, m, cap, x, v, y, 1.0, 0.001)
    np.testing.assert_array_equal(flux.effective, flux.ambient)


@pytest.mark.parametrize("growth", ["similar", "facets", "mesh", "off"])
@pytest.mark.parametrize("rh", [0.9, 1.0, 1.1])
def test_transfer_with_actual_kinetics(growth, rh):
    ex, x, s, m, cap, y = state(rh, growth=growth)
    flux, scheme = ex.evaluate(s, m, cap, x, np.zeros_like(x), y, 1.0, 0.005)
    updated = ex.apply(y, s, m, flux, scheme)
    if growth == "off" or rh == 1:
        np.testing.assert_array_equal(flux.mass, m)
        np.testing.assert_array_equal(updated, y)
        return
    dm = flux.mass - m
    assert np.all(dm * (rh - 1) > 0)
    assert np.all(abs(flux.effective) < abs(flux.ambient))
    assert updated[..., 0].sum() * ex.h**3 == pytest.approx(-dm.sum(), rel=1e-13, abs=0)
    assert updated[..., 1].sum() * ex.h**3 * ex.rho * CP == pytest.approx(
        LS * dm.sum(), rel=1e-13, abs=0
    )
    assert np.count_nonzero(updated[..., 0]) == 8
    near, _ = ex.evaluate(s, m, cap, x, np.zeros_like(x), updated, 1.0, 0.005)
    assert np.all(abs(near.ambient) < abs(flux.ambient))


def test_grid_and_mixed_limits():
    for coupling in ["grid", "mixed"]:
        ex, x, s, m, cap, y = state(coupling=coupling)
        flux = Fluxes(m + 1e-4, s.r, np.zeros(2), np.zeros(2))
        updated = ex.apply(y, s, m, flux, stencil(x, 10, 0.2))
        t, v, rhi = ex.scalars(updated)
        assert np.min(v) >= 0
        assert flux.fraction < 1
        assert updated[..., 0].sum() * ex.h**3 == pytest.approx(
            -(flux.mass - m).sum(), rel=1e-13, abs=0
        )
        if coupling == "mixed":
            np.testing.assert_allclose(rhi, 1, atol=1e-9, rtol=0)
        else:
            assert rhi.max() == pytest.approx(1.1)


def test_empty_exchange_noop():
    ex, x, s, m, cap, y = state()
    s = Shapes(*(a[:0] for a in (s.kind, s.d, s.r, s.q)))
    flux = coupled_flux(s, m[:0], cap[:0], m[:0], m[:0], m[:0], 0.1, config())
    assert not len(flux.mass)
    assert ex.apply(y, s, m[:0], flux, stencil(x[:0], 10, 0.2)) is y
