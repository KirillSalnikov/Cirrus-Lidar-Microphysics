from dataclasses import replace
import numpy as np
import pytest

from cirrus import habits
from cirrus.air import LS
from cirrus.geometry import Shapes, masses
from cirrus.lidar import patch
from cirrus.parcel_flow import wrap
from cirrus.parcel_growth import Fluxes
from cirrus.parcel_model import Parcel, ParcelConfig, count_dispersion
from cirrus.parcel_particles import Particles, crossings, finish_step, separate
from cirrus.spacing import nearest


def last(**kw):
    return list(Parcel(ParcelConfig(**kw)).states())[-1]


@pytest.mark.parametrize(
    "kw",
    [
        {"uniform": "x"},
        {"grid": 8.0},
        {"grid": 7},
        {"grid": 65},
        {"duration_s": -1},
        {"flow_seed": True},
        {"offset_m": 501},
        {"width_m": 0.04},
        {"probe_mm": 0},
        {"probe_x_mm": 101},
        {"epsilon": 0.11},
        {"extra": 0},
        {"dt_s": float("inf")},
        {"coupling": "mixed", "rhi_rms_pct": 0.1},
        {"coupling": "other"},
        {"median_um": 10},
        {"seed": -3},
        {"vertical": "unknown"},
        {"selection": "converged", "median_um": 30},
        {"frames": 0},
        {"concentration_l": True},
        {"concentration_l": -1},
        {"cluster": 2.1},
    ],
)
def test_bad_options(kw):
    with pytest.raises(ValueError):
        ParcelConfig.parse(kw)


@pytest.mark.parametrize("case", ["verify2", "verify6"])
@pytest.mark.parametrize("median", [None, 154.0])
def test_patch_consistency_and_immutable_cache(case, median):
    c = ParcelConfig(case=case, median_um=median, cluster=0.0)
    _, center, ids, s, x, _ = patch(case, c.seed, median, c.gamma_k)
    before = s.d.copy()
    a = Parcel(c)
    assert a.meta["shared_patch"] and not a.meta["redrawn"]
    np.testing.assert_array_equal(a.p.ids, ids)
    np.testing.assert_allclose(a.p.x - 0.1, x - center, atol=1e-14)
    np.testing.assert_array_equal(a.p.s.d, s.d)
    b = Parcel(replace(c, cluster=1.5))
    np.testing.assert_array_equal(a.p.s.d, b.p.s.d)
    np.testing.assert_array_equal(a.p.ids, b.p.ids)
    assert count_dispersion(b.p.x, b.L) > count_dispersion(a.p.x, a.L)
    assert a.distances()[0].mean() > b.distances()[0].mean()
    d = Parcel(replace(c, calibrate=False))
    if median is None:
        np.testing.assert_allclose(d.p.s.d * a.meta["diameter_factor"], a.p.s.d)
    np.testing.assert_array_equal(s.d, before)


@pytest.mark.parametrize("coupling", ["mixed", "grid", "local"])
@pytest.mark.parametrize("rh", [0, 95, 100, 130])
def test_conservation_and_growth(coupling, rh):
    c = ParcelConfig(rhi_pct=rh, coupling=coupling, grid=8, duration_s=0.08, frames=4)
    a = Parcel(c)
    frames = list(a.states())
    for f in frames:
        b = f.balance()
        assert b["water_relative"] < 5e-14
        assert b["heat_relative"] < 5e-14
        assert len(f.p.ids) + len(f.events) == f.n0
        np.testing.assert_allclose(f.p.m, masses(f.p.s), rtol=3e-15, atol=0.0)
        _, vapor, rhi = f.gas.scalars(f.y)
        assert vapor.min() >= 0 and rhi.min() >= 0
    start, end = frames[0], frames[-1]
    if rh == 100:
        np.testing.assert_array_equal(end.p.m, start.p.m)
        assert not end.y.any()
    else:
        assert b["ice_change_kg"] * (rh - 100) > 0
        assert b["sensible_heat_j"] == pytest.approx(LS * b["ice_change_kg"], rel=2e-9, abs=0)
        if coupling == "mixed":
            assert np.ptp(rhi) == 0
        else:
            assert np.ptp(rhi) > 0


def test_frame_times_do_not_change_integrator_or_prior_states():
    opts = dict(case="verify6", grid=8, duration_s=0.113, rhi_rms_pct=0.5)
    a = last(frames=1, **opts)
    b = last(frames=35, **opts)
    for i, j in [(a.p.s.d, b.p.s.d), (a.y, b.y), (a.p.x, b.p.x), (a.p.m, b.p.m)]:
        np.testing.assert_array_equal(i, j)
    assert a.steps == b.steps
    t0 = last(frames=1, **dict(opts, duration_s=0.0))
    assert t0.time == 0
    assert abs(t0.y[..., 0].mean()) < 1e-19
    assert t0.gas.scalars(t0.y)[2].std() == pytest.approx(0.005, rel=1e-8)


def test_quiescent_individual_settling_across_periodic_boundaries():
    a = Parcel(
        ParcelConfig(
            epsilon=0, growth="off", wind_m_s=0.25, stick=False, duration_s=1.0, grid=8, frames=4
        )
    )
    t0, *_, b = a.states()
    np.testing.assert_allclose(b.p.x[:, :2], t0.p.x[:, :2])
    np.testing.assert_allclose(b.p.x[:, 2], t0.p.x[:, 2] - t0.p.speed, atol=1e-14)
    assert np.min(b.p.x) < 0
    assert np.max(wrap(b.p.x, b.L)) < b.L
    assert not np.array_equal(b.distances()[0], t0.distances()[0])
    np.testing.assert_array_equal(b.p.m, t0.p.m)
    assert b.air.w == 0.25


def test_suppress_drift_without_changing_inertia_or_stopping_growth():
    cfg = ParcelConfig(
        epsilon=0, wind_m_s=0.25, stick=False, grid=8, frames=3, duration_s=0.1, rhi_pct=120
    )
    usual = Parcel(cfg)
    control = Parcel(replace(cfg, settling=False))
    np.testing.assert_array_equal(usual.p.x, control.p.x)
    np.testing.assert_array_equal(usual.p.tau, control.p.tau)
    np.testing.assert_array_equal(usual.p.m, control.p.m)
    assert np.all(usual.p.speed > 0) and np.all(control.p.speed == 0)
    start, middle, final = control.states()
    for frame in (middle, final):
        assert frame.air.w == 0.25
        assert np.all(frame.p.speed == 0)
        assert np.all(frame.p.v == 0)
        np.testing.assert_array_equal(frame.p.x, start.p.x)
        assert frame.p.m.sum() > start.p.m.sum()
        assert frame.balance()["water_relative"] < 1e-12
    moving = Parcel(replace(cfg, settling=False, epsilon=0.001))
    assert np.any(moving.p.v != 0)
    assert np.all(moving.p.tau > 0)


def test_turbulence_and_kinetics_are_separate_controls():
    opts = dict(case="verify6", grid=8, duration_s=0.12, rhi_pct=120.0, frames=2, cluster=1.5)
    local = last(**opts)
    grid = last(coupling="grid", **opts)
    well = last(coupling="mixed", **opts)
    still = last(epsilon=0, **opts)
    assert np.ptp(local.y[..., 0]) > 0
    assert np.linalg.norm(local.p.x - still.p.x) > 0.01
    assert np.max(abs(grid.p.m - well.p.m)) > 1.0e-19
    assert np.max(abs(local.p.m - grid.p.m)) > 1.0e-19


@pytest.mark.parametrize(
    "offset,vertical,n", [(-200, "moments", None), (200, "iwc", 100.0), (350, "constant", 23.5)]
)
def test_custom_density_and_height_match_column(offset, vertical, n):
    cfg = ParcelConfig(offset_m=offset, concentration_l=n, vertical=vertical)
    a = Parcel(cfg)
    pr, i = cfg.profile()
    assert a.meta["expected_m3"] == pr.n[i]
    assert a.meta["level_size_factor"] == pr.size_factor[i]
    assert a.meta["expected_count"] == pytest.approx(pr.n[i] * 0.008)
    assert not a.meta["shared_patch"]
    assert abs(a.n0 - a.meta["expected_count"]) < 4 * np.sqrt(a.meta["expected_count"])


def test_rare_and_empty_cubes():
    cfg = ParcelConfig(concentration_l=0.1, calibrate=False, grid=8, duration_s=0.03, frames=2)
    seen = set()
    for seed in range(10):
        p = list(Parcel(replace(cfg, seed=seed)).states())[-1]
        if p.n0 <= 1:
            seen.add(p.n0)
            d, j = p.distances()
            assert np.all(j == -1) and np.all(np.isinf(d))
            assert len(p.diagnostic()[1]) == p.n0
    assert seen == {0, 1}


def test_crossings_and_new_contact_not_detectable_from_endpoint_distances():
    x = np.array([[0.001, 0.1, 0.1], [0.199, 0.1, 0.1], [0.07, 0.1, 0.1], [0.073, 0.1, 0.1]])
    d = np.full(4, 0.0002)
    dx = np.zeros_like(x)
    dx[:, 0] = [-0.002, 0.002, 0.003, -0.003]
    assert not len(crossings(x, 0 * dx, d, d, 0.2)[0])
    assert not len(crossings(x + dx, 0 * dx, d, d, 0.2)[0])
    pairs, f = crossings(x, dx, d, d, 0.2)
    assert pairs.tolist() == [[0, 1], [2, 3]]
    np.testing.assert_allclose(f, [0.45, 0.0028 / 0.006])
    # Here only growth can touch.
    pairs, f = crossings(x, 0 * dx, d, d * 14, 0.2)
    assert pairs.tolist() == [[0, 1]]
    assert f[0] == pytest.approx(0.0018 / 0.0026)


def test_sticking_preserves_momentum_mass_and_other_frames():
    state = Parcel(ParcelConfig())
    x = np.array([[0.001, 0.1, 0.1], [0.199, 0.1, 0.1], [0.1, 0.1, 0.1]])
    s = Shapes(
        np.array([2, 2, 2]), np.array([0.0002, 0.0002, 0.0001]), np.full(3, 0.2), np.zeros(3)
    )
    v = np.zeros_like(x)
    v[:, 0] = [-0.2, 0.3, 0.04]
    p = Particles.make(np.arange(3), s, None, x, v, state.air)
    flux = Fluxes(p.m, p.s.r, None, None)
    events = []
    a = finish_step(p, v, v * 0.01, flux, 0.2, 0.3, 0.01, state.air, events)
    assert len(events) == 1 and events[0]["id"] == 1 and events[0]["survivor"] == 0
    assert events[0]["time_s"] == pytest.approx(0.3 + 0.0018 / 0.5)
    assert a.s.kind[0] == habits.PAIR
    assert p.s.kind[0] == habits.PLATE and len(p.m) == 3
    assert a.m.sum() == pytest.approx(p.m.sum(), abs=0)
    np.testing.assert_allclose(a.m @ a.v, p.m @ p.v, rtol=1e-12)
    np.testing.assert_allclose(a.m, masses(a.s))
    assert wrap(a.x[0, 0], 0.2) == pytest.approx(0.0005)
    # Complete disappearance is a different event, with no successor.
    flux.mass = p.m.copy()
    flux.mass[0] = 0
    b = finish_step(p, v, v * 0.01, flux, 0.2, 0.3, 0.01, state.air, events)
    assert len(b.m) == 2 and b.ids[0] == 1
    assert events[-1]["event"] == "sublimate"


def test_rejection_checks_periodic_images():
    cfg = ParcelConfig(cluster=0.0)
    x = np.array([[0, 0.01, 0], [0.199999, 0.01, 0]])
    d = np.array([0.001, 0.001])
    retries = separate(x, d, cfg, np.random.default_rng(42))
    assert retries == 1
    assert np.min(nearest(x, 0.2)[0]) > 0.001
