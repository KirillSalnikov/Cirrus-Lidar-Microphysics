"""Numerical and physical checks for the two-axis moving-boundary model."""

from dataclasses import replace

import numpy as np
import pytest

from cirrus.air import LS, RHO_ICE, RV, saturation_ice
from cirrus.bem import FOUR_PI, operator
from cirrus.crystal import grow_seed
from cirrus.facets import (
    Kinetics,
    RateTable,
    attachment,
    axes,
    axis_rates,
    fields,
    surface,
)
from cirrus.geometry import HEX, Shapes, masses
from cirrus.growth import evolve_facets
from cirrus.habits import COLUMN, PLATE
from cirrus.sampling import Population


@pytest.fixture(scope="module")
def air():
    return Population(calibrate=False).air


@pytest.mark.parametrize("r", [0.1, 0.2, 1.0, 2.0, 5.0])
def test_prism_operator(r):
    op = operator(r, 4)
    assert op.area[:16].sum() == pytest.approx(2 * HEX)
    assert op.area[16:].sum() == pytest.approx(12 * r)
    # Independent electrostatic fit from Westbrook et al. (2008).
    assert op.capacitance == pytest.approx(0.58 * (1 + 0.95 * r**0.75), rel=0.012)
    assert (np.linalg.solve(op.resistance, np.ones(32)) > 0).all()


@pytest.mark.parametrize("m", [1, 3, 15])
def test_kinetic_jacobian(m):
    s = np.geomspace(0.01, 0.6, 50)
    ds = s * 1.0e-6
    f, slope = attachment(s, 0.15, m)
    fd = (attachment(s + ds, 0.15, m)[0] - attachment(s - ds, 0.15, m)[0]) / (2 * ds)
    assert np.allclose(slope, fd, rtol=1.0e-7, atol=0.0)
    assert ((f > 0) & (f <= s * (1 + 1e-14))).all()


@pytest.mark.parametrize("sigma", [0.0178, 0.0, -0.06])
def test_surface_balances(air, sigma):
    a = np.array([5e-6, 20e-6, 80e-6])
    r = 0.18
    op = operator(r)
    result = surface(air, a, r, sigma, kinetics=Kinetics(3, 1))
    da, dc = axis_rates(result)
    geo = 2 * RHO_ICE * HEX * (2 * a * a * r * da + a * a * dc)
    np.testing.assert_allclose(geo, result.mdot_kg_s, rtol=1e-13)
    heat = FOUR_PI * air.conductivity * a * op.capacitance * result.heating_K
    np.testing.assert_allclose(LS * geo, heat, rtol=1e-13)
    assert (np.sign(result.velocity) == np.sign(sigma)).all()
    assert (np.abs(result.supersaturation) <= abs(sigma)).all()
    if sigma == 0:
        assert not result.heating_K.any()
        assert not result.supersaturation.any()


def test_exterior_limits(air):
    a, r = 23e-6, 0.4
    op = operator(r)
    p = op.centers.copy()
    p[:16, 2] += 1.0e-7
    p[16:, :2] *= 1 + 1.0e-7
    p = np.vstack([p, [0.0, 0.0, 5000.0]])
    s, heat = fields(air, a, r, p * a)
    solved = surface(air, a, r)
    np.testing.assert_allclose(s[:-1], solved.supersaturation[0], atol=2e-8)
    np.testing.assert_allclose(heat[:-1], solved.heating_K[0], atol=2e-8)
    # Far-field 1/R coefficient is fixed by the total deposition and heat flow.
    coeff = solved.mdot_kg_s[0] / (FOUR_PI * 5000 * a)
    assert heat[-1] == pytest.approx(LS * coeff / air.conductivity, rel=1e-5)
    gamma = 5723.265 / air.t**2 + 2.53068 / air.t - 0.00728332
    rho = saturation_ice(air.t) / (RV * air.t)
    assert air.rhi - 1 - s[-1] - gamma * heat[-1] == pytest.approx(
        coeff / (air.diffusivity * rho), rel=1e-5
    )
    with pytest.raises(ValueError):
        fields(air, a, r, [[0, 0, 0]])


@pytest.mark.parametrize("sigma", [0.0178, -0.03])
def test_interpolation(air, sigma):
    law = Kinetics(1, 3)
    table = RateTable(air, law, panels=3)
    a = np.array([4.3, 9, 38, 51]) * 1e-6
    r = np.array([0.15, 0.85, 1.3, 3.8])
    y = table.rates(a, r * a, sigma)
    direct = np.hstack(
        [axis_rates(surface(air, ai, ri, sigma, law, 3)) for ai, ri in zip(a, r, strict=True)]
    )
    np.testing.assert_allclose(y, direct, rtol=0.003, atol=0.0)


def test_kinetics_changes_form(air):
    sizes = []
    for law in [Kinetics(3, 1), Kinetics(1, 3)]:
        a, c = grow_seed(air, 1e-5, 1e-5, [0, 1800], law, panels=2)
        assert np.all(np.diff([a, c]) > 0)
        sizes.append(c[-1] / a[-1])
    assert sizes[0] < 0.75 and sizes[1] > 1.5


def test_time_integration(air):
    a0, c0 = 16e-6, 5.5e-6
    s = Shapes(
        np.array([PLATE]), np.array([2 * np.hypot(a0, c0)]), np.array([c0 / a0]), np.zeros(1)
    )
    # One crystal per cubic metre approximates a maintained vapor bath.
    exact = grow_seed(air, a0, c0, [0, 240.25], panels=3)[:, -1]
    result = evolve_facets(s, air, 1.0, 240.25, 4.0, panels=3)
    assert result.history[-1]["t_s"] == 240.25
    predicted = np.array(axes(result.shapes.d, result.shapes.r)).ravel()
    np.testing.assert_allclose(predicted - [a0, c0], exact - [a0, c0], rtol=0.002, atol=0.0)


@pytest.mark.parametrize("rh", [0.96, 1.0, 1.02])
def test_shared_water(air, rh):
    pop = Population()
    s = pop.sample(np.random.default_rng(16), 1000)
    initial = s.d.copy()
    ev = evolve_facets(s, replace(air, rhi=rh), len(s) / pop.n, 30, dt=2, panels=2)
    assert np.array_equal(s.d, initial)
    assert np.array_equal(ev.resolved, np.isin(s.kind, [PLATE, COLUMN]))
    assert 0 < ev.resolved.sum() < len(s)
    assert (ev.dz < 0).all()
    assert np.array_equal(ev.shapes.r[~ev.resolved], s.r[~ev.resolved])
    if rh == 1:
        np.testing.assert_allclose(ev.shapes.d, s.d, rtol=1.0e-14, atol=0.0)
    else:
        assert ((ev.shapes.d - s.d) * (rh - 1) > 0).all()
        assert (ev.shapes.r[ev.resolved] != s.r[ev.resolved]).any()
    total = [x["ice_kg"] + x["vapor_kg"] for x in ev.history]
    np.testing.assert_allclose(total, total[0], rtol=1e-14)
    assert ev.history[-1]["ice_kg"] == pytest.approx(masses(ev.shapes).sum(), rel=1e-13, abs=0.0)
    assert min(1.0, rh) - 1e-13 <= ev.history[-1]["rhi"] <= max(1.0, rh) + 1e-13


def test_saturation_and_disappearance(air):
    s = Shapes(np.array([COLUMN]), np.array([20e-6]), np.array([1.2]), np.zeros(1))
    ev = evolve_facets(s, air, 1e-9, 1000, dt=500, panels=2)
    assert ev.history[-1]["rhi"] == pytest.approx(1.0, abs=1e-11)
    assert ev.history[-1]["ice_kg"] > ev.history[0]["ice_kg"]
    dry = evolve_facets(s, replace(air, rhi=0.0), 1.0, 1000, dt=500, panels=2)
    assert dry.history[1]["active"] == dry.history[2]["active"] == 0
    assert dry.history[1]["mean_dz_m"] == dry.history[2]["mean_dz_m"]
    assert dry.shapes.d[0] == 0.0


def test_kinetic_bounds():
    with pytest.raises(ValueError):
        Kinetics().critical(200)
    with pytest.raises(ValueError):
        Kinetics(critical_prism=-0.1).critical(230)
    assert np.array_equal(Kinetics(1, 3, 0.12, 0.15).critical(200), [0.12, 0.15])
