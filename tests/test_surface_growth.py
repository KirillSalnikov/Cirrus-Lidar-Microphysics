"""Surface BEM, flux signs, mesh consistency and transport coupling."""

from dataclasses import replace
from threading import Event

import numpy as np
import pytest

from cirrus import habits as h
from cirrus.air import LS, RHO_ICE, conductivity
from cirrus.bem import FOUR_PI, mesh_operator
from cirrus.column import Column, ColumnConfig
from cirrus.evolution import Experiment, calculate, load_experiment, replay
from cirrus.evolution_web import example_path
from cirrus.geometry import masses
from cirrus.morphology import solid
from cirrus.sampling import Population
from cirrus.surface_growth import boundary, subdivide, surface
from scripts.check_surface import convergence


@pytest.fixture(scope="module")
def shapes():
    return Population("verify2").sample(np.random.default_rng(16), 10000)


def test_symmetry_reduced_prism_independent_boundary_discretization():
    for row in convergence():
        coarse, fine = row["base"], row["refined"]
        assert fine["elements"] == 4 * coarse["elements"]
        assert abs(fine["relative_rate_error"]) < abs(coarse["relative_rate_error"]) < 0.04
        assert abs(fine["relative_rate_error"]) < 0.013
        assert abs(fine["relative_basal_error"]) < 0.10
        assert abs(fine["relative_prism_error"]) < 0.10


@pytest.mark.parametrize("kind", range(8))
def test_growth_and_optics_share_the_actual_ice_surface(shapes, kind):
    index = int(np.flatnonzero(shapes.kind == kind)[0])
    shape = shapes.at(index)
    k, d, r, q = shape
    opts = dict(seed=42, index=index, roughness_deg=1.0, varied=True)
    physical = solid(shape, **opts)
    kinetic = solid(shape, **opts, kinetic=True)
    np.testing.assert_array_equal(physical.faces, kinetic.faces)
    assert np.all((kinetic.basal_fraction >= 0) & (kinetic.basal_fraction <= 1))
    op, w = boundary(k, r, q, **opts)
    assert 0 < op.capacitance <= physical.chord / d
    np.testing.assert_allclose(w, kinetic.basal_fraction, atol=1e-14)
    area = op.area * d * d
    for sigma in (-0.1, 0.03):
        sol = surface(shape, 228.0, 28000.0, sigma, **opts, basal=3, prism=1)
        assert sol.mdot * sigma > 0 and (sol.velocity * sigma >= 0).all()
        assert 0 <= sol.limited_area < 0.2
        assert sol.mdot == pytest.approx(RHO_ICE * (area @ sol.velocity), rel=1e-12, abs=0)
        expected_heat = LS * sol.mdot / (FOUR_PI * conductivity(228.0) * sol.capacitance)
        assert sol.heating == pytest.approx(expected_heat, rel=1e-13)
        assert np.isfinite(sol.surface_sigma).all()
    assert surface(shape, 228.0, 28000.0, 0.0, **opts).mdot == 0


def test_mesh_capacity_scale_and_orientation():
    x = solid((h.HOLLOW, 1.0, 2.0, 0.7), 42, 0).faces
    op = mesh_operator(x)
    shifted = mesh_operator(x * 2 + np.array([3.0, 1.0, -5.0]))
    assert shifted.capacitance == pytest.approx(2 * op.capacitance, rel=1e-12)
    np.testing.assert_allclose(shifted.resistance, 2 * op.resistance, atol=3e-13)
    with pytest.raises(ArithmeticError):
        mesh_operator(x[:-1])
    with pytest.raises(ArithmeticError):
        mesh_operator(x[:, ::-1])
    with pytest.raises(ValueError):
        mesh_operator(np.zeros((1, 3, 3)))
    assert len(subdivide(x)) == 4 * len(x)


def test_growth_on_surface_conserves_water_heat_and_geometry():
    cfg = ColumnConfig(
        cells=1, count=16, case="verify2", growth="mesh", boundary="closed", duration_s=4.0
    )
    c = Column(cfg, varied=True, roughness_deg=1)
    first = c.snapshot()
    last = c.advance(4.0)
    assert last.ice[0] > first.ice[0] and last.t[0] > first.t[0]
    assert last.rhi[0] < first.rhi[0]
    assert abs(last.balance["heat_residual_j_m2"]) < 1e-6
    assert abs(last.balance["water_residual_kg_m2"]) < 1e-14
    np.testing.assert_allclose(masses(last.shapes), last.mass, rtol=1e-12)
    plain = Column(cfg).advance(4.0)
    assert plain.ice[0] != last.ice[0]
    assert not np.array_equal(first.shapes.r, last.shapes.r)
    x = Experiment(column=cfg, frames=4)
    result = calculate(x)
    assert result["frames"][-1] == calculate(replace(x, frames=1))["frames"][0]
    assert result["frames"][-1]["iwc_mg_m3"][0] == plain.ice[0] * 1e6


def test_interrupt_between_two_mesh_solves():
    stop = Event()
    c = Column(ColumnConfig(cells=1, count=16, case="verify2", growth="mesh"))
    with pytest.raises(InterruptedError):
        c.advance(2, stop, progress=lambda t: stop.set())


@pytest.mark.parametrize("case", ("verify2", "verify6"))
def test_saved_surface_ensemble(case, monkeypatch):
    path = example_path("example-" + case + "-mesh")
    if not path.is_file():
        pytest.skip("Optional mesh example not installed")
    monkeypatch.setenv("MBS_FAST_BIN", "/dev/null")
    data, files = load_experiment(path)
    cfg = Experiment.parse(data["settings"])
    assert cfg.optics.varied and cfg.column.growth == "mesh"
    assert cfg.optics.engine == "mbs" and cfg.optics.roughness_deg == 1.0
    assert cfg.optics.angular and cfg.receiver.path_samples == 1024
    assert len([k for k in files if k.startswith("cone/")]) == 7
    assert [f["time_s"] for f in data["frames"]] == [0, 60, 120]
    assert replay(cfg, data, files) == data
    for frame in data["frames"]:
        assert abs(frame["balance"]["water_residual_kg_m2"]) < 1e-14
        assert frame["receiver"]["cone_intervals"] == 80
        assert frame["receiver"]["path_samples"] == 1024
