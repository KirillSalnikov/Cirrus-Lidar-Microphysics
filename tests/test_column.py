"""Conservation and source checks independent of a native scattering executable."""

from dataclasses import replace

import numpy as np
import pytest

from cirrus.air import LS, saturation_ice
from cirrus.column import Column, ColumnConfig, encounter_rate
from cirrus.column_air import CP, columns, mixing_ratio, profile, specific_to_pressure
from cirrus.column_growth import speeds
from cirrus.facets import surface
from cirrus.geometry import masses

BASE = ColumnConfig(case="verify2", count=128, cells=5, dz_m=50, duration_s=40)


def test_no_settling_suppresses_only_gravitational_transport_and_encounters():
    config = replace(
        BASE,
        growth="off",
        boundary="outflow",
        wind_m_s=0,
        collision_efficiency=1,
        settling=False,
    )
    still = Column(config)
    start = still.snapshot()
    end = still.advance(40)
    assert np.all(end.speed == 0)
    np.testing.assert_array_equal(end.number, start.number)
    np.testing.assert_array_equal(end.ice, start.ice)
    assert end.balance["collisions_m2"] == 0
    windy = Column(replace(config, wind_m_s=0.5)).advance(40)
    assert windy.ice.sum() < start.ice.sum()
    assert windy.balance["collisions_m2"] == 0
    falling = Column(replace(config, settling=True)).advance(40)
    assert falling.ice.sum() < start.ice.sum()
    assert falling.balance["collisions_m2"] > 0


def test_paired_forcing_and_units():
    obs = columns()["verify2"]
    assert obs["pair_below_saturation"] == {"xmet": 251, "faam_q": 804, "faam_e": 944}
    assert obs["all"]["records"] == 1115
    assert obs["converged"]["records"] == 621
    for name, value in [
        ("legacy", 1.02404438),
        ("faam_q", 0.9830794),
        ("faam_e", 0.95880656),
        ("xmet", 1.02776646),
    ]:
        a = profile(replace(BASE, source=name))
        assert a.rhi[2] == pytest.approx(value)
        rv = a.rv
        e = specific_to_pressure(rv / (1 + rv), a.p)
        np.testing.assert_allclose(mixing_ratio(e, a.p), rv)
        np.testing.assert_allclose(e / saturation_ice(a.t), a.rhi)
    warm = profile(replace(BASE, delta_t_k=1))
    np.testing.assert_allclose(warm.rv, a.rv)
    assert np.all(warm.rhi < a.rhi)


@pytest.mark.parametrize("case", ("verify2", "verify6"))
@pytest.mark.parametrize("selection", ("all", "converged"))
def test_mass_source_only_scales_sizes_and_not_particle_counts(case, selection):
    from cirrus.column_air import variability
    from cirrus.sampling import observations

    cfg = replace(BASE, case=case, selection=selection, calibrate=True)
    stats = variability()[case][selection]["aircraft_mass_mg_m3"]
    assert stats["acm"]["mean"] == columns()[case][selection]["iwc_flight_mg_m3"]
    if selection == "all":
        assert stats["oap"]["mean"] == pytest.approx(
            observations()[case]["statistics"]["IWC_OAP_mg_m3"]["mean"]
        )
        assert stats["nevzorov_twc"]["negative"] == (15 if case == "verify6" else 0)
    scale3 = stats["oap"]["mean"] / stats["acm"]["mean"]
    sat = Column(cfg).snapshot()
    probe = Column(replace(cfg, mass_source="oap")).snapshot()
    np.testing.assert_array_equal(probe.shapes.kind, sat.shapes.kind)
    np.testing.assert_array_equal(probe.shapes.r, sat.shapes.r)
    np.testing.assert_array_equal(probe.number, sat.number)
    np.testing.assert_array_equal(probe.rhi, sat.rhi)
    np.testing.assert_allclose(probe.shapes.d, sat.shapes.d * np.cbrt(scale3), rtol=2e-14)
    np.testing.assert_allclose(probe.ice, sat.ice * scale3, rtol=2e-14)
    np.testing.assert_allclose(probe.area, sat.area * scale3 ** (2 / 3), rtol=2e-14)


def test_reduced_bem_against_resolved_prism():
    air = profile(BASE).air(2)
    a = np.array([5, 50, 200]) * 1e-6
    for r in (0.1, 0.5, 1, 2, 5):
        for sigma in (-0.02, 0.02):
            sol = surface(air, a, r, sigma)
            b, p, efficiency = speeds(
                a, np.full_like(a, r), np.array([air.t]), np.array([air.p]), np.array([sigma]), 1, 1
            )
            np.testing.assert_allclose(b, sol.mean_basal, rtol=0.075)
            np.testing.assert_allclose(p, sol.mean_prism, rtol=0.075)
            assert np.all((efficiency > 0) & (efficiency <= 1))


@pytest.mark.parametrize("source,sign", [("xmet", 1), ("faam_q", -1)])
def test_latent_heat_and_saturation(source, sign):
    c = Column(replace(BASE, source=source, boundary="closed", cells=1))
    s = c.snapshot()
    final = c.advance(40)
    delta = final.ice - s.ice
    assert sign * delta[0] > 0
    np.testing.assert_allclose((final.rv - s.rv) * c.air.rho, -delta, atol=1e-18)
    np.testing.assert_allclose(CP * c.air.rho * (final.t - s.t), LS * delta, atol=1e-9)
    assert sign * (s.rhi[0] - 1) > sign * (final.rhi[0] - 1) >= 0


@pytest.mark.parametrize("boundary", ["open", "outflow", "closed"])
def test_water_number_and_heat_ledger(boundary):
    c = Column(
        replace(
            BASE,
            boundary=boundary,
            mixing_m2_s=5,
            rhi_pct=135,
            nucleation_m3_s=50,
            collision_efficiency=0.25,
        )
    )
    result = c.advance(40)
    b = result.balance
    assert b["activated_m2"] > 0 and b["collisions_m2"] > 0
    assert (b["ice_in_kg_m2"] > 0) == (boundary == "open")
    assert (b["ice_out_kg_m2"] > 0) == (boundary != "closed")
    assert abs(b["water_residual_kg_m2"]) < 1e-14
    assert abs(b["number_residual_m2"]) < 1e-6
    assert abs(b["heat_residual_j_m2"]) < 1e-6
    np.testing.assert_allclose(masses(result.shapes), result.mass, rtol=1e-12)
    assert np.all(result.number >= 0)


def test_open_reservoir_stationary_column_and_outflow():
    cfg = replace(BASE, uniform=True, growth="off", wind_m_s=-1, dz_m=10)
    c = Column(cfg)
    a, b = c.snapshot(), c.advance(40)
    np.testing.assert_allclose(a.number, b.number)
    np.testing.assert_allclose(a.mass, b.mass)
    assert b.balance["ice_in_kg_m2"] == pytest.approx(b.balance["ice_out_kg_m2"])
    d = Column(replace(cfg, boundary="outflow"))
    assert d.advance(40).ice.sum() < a.ice.sum() / 5


def test_sublimation_removes_empty_cohorts_and_conserves_water():
    c = Column(replace(BASE, boundary="closed", rhi_pct=0.1, growth="similar", dt_s=10))
    out = c.advance(40)
    assert out.balance["vanished_m2"] > 0
    assert np.all((c.number == 0) == (c.ice == 0))
    assert abs(out.balance["water_residual_kg_m2"]) < 1e-13


def test_differential_settling_uses_both_parents():
    rng = np.random.default_rng(42)
    n, d, v = rng.random((3, 4, 50))
    d *= 1e-4
    v[:, 3] = v[:, 2]
    kernel = np.pi / 4 * (d[:, :, None] + d[:, None, :]) ** 2 * abs(v[:, :, None] - v[:, None, :])
    np.testing.assert_allclose(
        encounter_rate(n, d, v, 0.5), 0.5 * (kernel * n[:, None, :]).sum(axis=2)
    )


@pytest.mark.parametrize(
    "option",
    [
        dict(dz_m=0),
        dict(boundary="bad"),
        dict(dt_s=np.nan),
        dict(growth="invalid"),
        dict(source="???"),
        dict(mass_source="nevzorov_twc", calibrate=True),
        dict(mass_source="oap", calibrate=False),
        dict(cells=0),
        dict(collision_efficiency=-0.1),
        dict(count=0),
        dict(seed=-1),
    ],
)
def test_bad_options(option):
    with pytest.raises(ValueError):
        replace(BASE, **option)


def test_forced_settling_converges_as_time_step_shrinks():
    cfg = replace(BASE, vertical="iwc", wind_m_s=-0.6, boundary="outflow", rhi_pct=108)
    ice = []
    for step in (2.0, 1.0, 0.5, 0.25):
        col = Column(replace(cfg, dt_s=step))
        ice.append(col.advance(40).ice.sum())
    errors = abs(np.diff(ice))
    assert np.all(errors[1:] < 0.8 * errors[:-1])


@pytest.mark.parametrize("vertical", ["iwc", "moments", "constant"])
def test_settling_profile_converges_in_every_scheme(vertical):
    # The vertical integral can cancel large opposite layer errors. Check the
    # L1 norm of the actual resolved profile before summing signed changes.
    cfg = replace(BASE, vertical=vertical, wind_m_s=-0.6, boundary="outflow", rhi_pct=108)
    ice = [Column(replace(cfg, dt_s=dt)).advance(40).ice for dt in (2, 1, 0.5, 0.25, 0.125)]
    diff = np.diff(ice, axis=0)
    errors = np.abs(diff).sum(axis=1)
    assert np.all(errors[1:] < 0.55 * errors[:-1])
    assert abs(diff[-1].sum()) < 2e-6 * ice[-1].sum()


def test_saturation_limiter_on_abrupt_activation():
    cfg = replace(
        BASE,
        boundary="closed",
        cells=1,
        count=16,
        dt_s=30,
        rhi_pct=100.0001,
        nucleation_m3_s=1e4,
        threshold_pct=100.0,
    )
    col = Column(cfg)
    st = col.advance(30)
    assert 0 < st.balance["activated_m2"] < 1e4 * 30 * cfg.dz_m
    np.testing.assert_allclose(st.rhi, [1.0], rtol=0, atol=5e-14)
    assert abs(st.balance["water_residual_kg_m2"]) < 1e-14


@pytest.mark.parametrize("basal,prism", [(1, 15), (15, 1), (3, 15), (15, 3), (15, 15)])
def test_steep_attachment_laws_at_high_supersaturation(basal, prism):
    rng = np.random.default_rng(42)
    n = 256
    a = np.exp(rng.uniform(np.log(1e-6), np.log(5e-4), n))
    aspect = np.exp(rng.uniform(np.log(0.03), np.log(20), n))
    temp = rng.uniform(220, 235, n)
    p = rng.uniform(21000, 31000, n)
    sig = rng.uniform(0.25, 0.8, n)
    u, v, ratio = speeds(a, aspect, temp, p, sig, basal, prism)
    assert np.isfinite(u + v + ratio).all()
    assert np.all((u > 0) & (v > 0) & (ratio > 0) & (ratio <= 1))


def test_layer_phase_and_transport_are_independent_ledgers():
    for boundary in ("open", "closed", "outflow"):
        c = Column(
            replace(
                BASE,
                boundary=boundary,
                collision_efficiency=0.35,
                nucleation_m3_s=100,
                rhi_pct=140,
                mixing_m2_s=5,
            )
        )
        s = c.advance(40)
        b = s.layer_budget
        np.testing.assert_allclose(
            s.ice * 1e6, b["initial_ice_mg_m3"] + b["phase_mg_m3"] + b["advected_ice_mg_m3"]
        )
        np.testing.assert_allclose(b["ice_residual_kg_m3"], 0, atol=1e-18)
        np.testing.assert_allclose(b["vapor_residual_kg_m3"], 0, atol=1e-18)
        assert s.balance["deposited_kg_m2"] == pytest.approx(
            b["phase_mg_m3"].sum() * c.air.dz * 1e-6
        )
        assert b["advected_ice_mg_m3"].sum() * c.air.dz * 1e-6 == pytest.approx(
            s.balance["ice_in_kg_m2"] - s.balance["ice_out_kg_m2"], abs=1e-15
        )


def test_strong_nucleation_uses_conservative_collision_substeps():
    cfg = replace(
        BASE,
        cells=1,
        count=512,
        rhi_pct=150,
        threshold_pct=101,
        nucleation_m3_s=1e4,
        boundary="closed",
        dz_m=200,
        collision_efficiency=1,
        dt_s=30,
        duration_s=30,
    )
    col = Column(cfg)
    result = col.advance(30)
    balance = result.balance
    assert balance["collision_steps"] > 1 and balance["steps"] == 1
    assert balance["collisions_m2"] > 0
    assert abs(balance["number_residual_m2"]) < 1e-6
    assert abs(balance["water_residual_kg_m2"]) < 1e-14
    assert (result.number >= 0).all() and (result.mass > 0).all()
    np.testing.assert_allclose(result.layer_budget["ice_residual_kg_m3"], 0, atol=1e-18)


def test_underflow_tail_cannot_change_aspect_or_create_large_speeds():
    c = Column(replace(BASE, boundary="outflow", cells=1, count=16, growth="off"))
    base = c.snapshot()
    for field in (c.number, c.ice, c.aspect):
        field *= 1e-180
    state = c.advance(2)
    assert not state.number.any()
    np.testing.assert_array_equal(state.shapes.d, base.shapes.d)
    np.testing.assert_array_equal(state.shapes.r, base.shapes.r)
    np.testing.assert_allclose(state.speed, base.speed, rtol=1e-13)


def test_cancel_inside_mesh_solve_preserves_last_complete_step():
    from threading import Event

    cfg = replace(BASE, growth="mesh", cells=1, count=16, boundary="outflow")
    baseline = Column(cfg)
    c = Column(cfg)
    cancel = Event()
    with pytest.raises(InterruptedError):
        c.advance(2, cancel, progress=lambda _: cancel.set())
    assert c.time == 0
    assert c.balance() == baseline.balance()
    np.testing.assert_array_equal(c.ice, baseline.ice)
    np.testing.assert_array_equal(c.vapor, baseline.vapor)
    cancel.clear()
    final = c.advance(2, cancel)
    expected = baseline.advance(2)
    np.testing.assert_array_equal(final.ice, expected.ice)
    assert final.balance == expected.balance
