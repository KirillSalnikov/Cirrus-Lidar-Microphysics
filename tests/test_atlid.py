"""Analytic limits of the received photon and detector calculations."""

from dataclasses import replace
import numpy as np
import pytest

from cirrus.atlid import (
    C,
    H,
    INST,
    THROUGHPUT,
    WAVE,
    Receiver,
    detect,
    orders,
    overlap,
    rayleigh_tau,
    response,
    simulate,
)
from cirrus.column import Column, ColumnConfig
from cirrus.column_optics import OpticsConfig, tabulated


def test_collect_entire_accepted_beam():
    w = 2.3
    r = w * np.sqrt(-np.log(1 - 0.86) / 2)
    assert overlap(r, w) == pytest.approx(0.86)
    f = overlap(r * 66.5 / 36, w)
    assert f == pytest.approx(0.998779908, abs=1e-8)
    assert f / 0.86 == pytest.approx(1.161371986, abs=1e-8)
    assert overlap(0, w) == 0
    assert overlap(1e8, w) == 1


def test_rayleigh_pressure_scaling_and_gate_convolution():
    assert 0.55 < rayleigh_tau(101325) < 0.63
    assert rayleigh_tau(40000) == pytest.approx(2 * rayleigh_tau(20000))
    r = np.array([0.0, 5.0, 8.0])
    centers = np.arange(-100.0, 101.0, 10.0)
    g = response(centers, 10, r, 35)
    np.testing.assert_allclose(g.sum(axis=0), 1, rtol=1e-13)
    assert g[10, 1] == pytest.approx(g[11, 1])
    g = response(centers, 10, r, 0)
    np.testing.assert_array_equal(g.sum(axis=0), 1)
    assert np.all((g == 0) | (g == 1))


@pytest.mark.parametrize("pulse_ns", [0.0, 0.1, 1.0, 35.0, 200.0])
def test_finite_gate_response_matches_independent_quadrature(pulse_ns):
    from scipy.integrate import quad

    centers = np.array([-5.1, 0, 5.1])
    ranges = np.array([-8.1, -3.05, 0.0, 2.55, 2.81, 5.64, 13.0])
    gate, step = 5.1, 1.0
    result = response(centers, gate, ranges, pulse_ns, slice_m=step)
    assert np.all((result >= 0) & (result <= 1))
    assert np.max(result.sum(axis=0)) <= 1 + 1e-14
    for i, center in enumerate(centers):
        for j, r in enumerate(ranges):

            def at(x):
                return response(np.array([center]), gate, np.array([x]), pulse_ns)[0, 0]

            expected, _ = quad(
                at,
                r - step / 2,
                r + step / 2,
                points=[center - gate / 2, center + gate / 2],
                epsabs=1e-12,
                epsrel=1e-12,
            )
            assert result[i, j] == pytest.approx(expected / step, abs=1e-12)


@pytest.mark.parametrize("pulse_ns", [0.0, 0.25, 1.0])
def test_short_pulse_with_nonintegral_gate_width_conserves_photons(pulse_ns):
    c = Column(ColumnConfig(cells=1, count=64, uniform=True))
    state = c.snapshot()
    optics = tabulated(state)
    cfg = OpticsConfig(tilt_deg=8)
    rx = Receiver(pulse_ns=pulse_ns, gate_m=5.1, orders=1)
    narrow = simulate(c, state, optics, cfg, rx)
    # The 19 centered gates fit inside the column with 1.55 m to spare.
    np.testing.assert_allclose(narrow["gate_coverage"], np.ones(19), rtol=0, atol=1e-13)
    big = simulate(c, state, optics, cfg, replace(rx, gate_m=120))
    np.testing.assert_allclose(
        narrow["photons"].sum(axis=0) + narrow["outside_gates_photons"],
        big["photons"].sum(axis=0),
        rtol=2e-14,
    )
    refined = simulate(c, state, optics, cfg, rx, spacing_m=0.1)
    np.testing.assert_allclose(narrow["photons"], refined["photons"], rtol=2e-5)


def test_poisson_series_and_stokes_double():
    tau = np.array([0.1, 1.0, 2.0])
    n = len(tau)
    forward = np.tile(np.eye(4), (n, 1, 1))
    back = forward[:, None]
    result = orders(back, forward, tau, tau, 2, 100, 0, 32)
    np.testing.assert_allclose(result[0, :, 0, 0], np.exp(-2 * tau))
    np.testing.assert_allclose(result[:, :, :, 1], 0)
    np.testing.assert_allclose(result.sum(axis=0)[:, 0, 0], np.exp(-tau))
    forward[:, 1, 1] = 0.6
    result = orders(back.copy(), forward, tau, tau, 2, 100, 0, 2)
    # back is a view of forward. A single forward and one reverse give Q=0.36.
    np.testing.assert_allclose(result[1, :, 0, 1], 0.32 * tau * np.exp(-2 * tau))


def test_noise_and_spectral_mixing():
    r = Receiver(shots=2, background=3, read_rms=1.5, dark=0.2)
    photons = np.array([[100.0, 0.0, 0.0], [0.0, 100.0, 1.0]])
    x = detect(photons, r, 5)
    np.testing.assert_allclose((x["signal_e"] / THROUGHPUT).sum(axis=1), [200, 202])
    np.testing.assert_allclose(x["signal_e"][0] / THROUGHPUT, [168, 32, 0])
    np.testing.assert_allclose(x["sd_e"] ** 2, x["signal_e"] + 6.4 + 1.5**2)
    np.testing.assert_array_equal(x["draw_e"], detect(photons, r, 5)["draw_e"])
    assert not np.array_equal(x["draw_e"], detect(photons, r, 6)["draw_e"])
    with pytest.raises(ValueError):
        Receiver(mie_to_ray=0.75, ray_to_mie=0.25)


def test_spectral_correction_propagates_correlated_detector_noise():
    settings = Receiver(shots=5, background=2.3, read_rms=1.5, dark=0.2, gate_m=70)
    photons = np.array([4.3, 0.6, 1.9])
    n = 120000
    result = detect(np.broadcast_to(photons, (n, 3)), settings, 20)
    cov = result["corrected_covariance"][0]
    sigma = result["corrected_sd_photons"][0]
    np.testing.assert_allclose(sigma**2, np.diag(cov), rtol=2e-15)
    assert cov[0, 1] < 0 and cov[0, 2] == cov[1, 2] == 0
    assert np.all(np.linalg.eigvalsh(cov) > 0)
    # Independent repeated detections, including the read of the odd final shot.
    draws = result["corrected_photons"]
    assert np.all(abs(draws.mean(axis=0) - photons) < 5 * sigma / np.sqrt(n))
    sample = np.cov(draws.T)
    assert np.max(abs(sample - cov) / np.outer(sigma, sigma)) < 0.02
    ideal = Receiver(shots=8, mie_to_ray=0, ray_to_mie=0)
    output = detect(photons[None, :], ideal, 20)
    np.testing.assert_allclose(
        output["corrected_covariance"][0], np.diag(photons / (THROUGHPUT * ideal.shots))
    )


def test_photon_budget_and_full_path_attenuation():
    c = Column(ColumnConfig(cells=1, count=128, uniform=True, case="verify2"))
    s = c.snapshot()
    op = tabulated(s)
    r = Receiver(above_tau=0, orders=1, molecular=False, pulse_ns=0)
    c.air.reference["other_m_inv"][:] = 0
    o = OpticsConfig(tilt_deg=0)
    x = simulate(c, s, op, o, r)
    expected = (
        r.energy_mj
        * 1e-3
        * WAVE
        / (H * C)
        * np.pi
        * (INST["aperture_m"] / 2) ** 2
        / x["range_m"][0] ** 2
        * x["fraction_in_fov"]
        * op.beta[0]
        * (-np.expm1(-2 * op.alpha[0] * 100))
        / (2 * op.alpha[0])
    )
    assert x["photons"].sum() == pytest.approx(expected, rel=2e-5)
    y = simulate(c, s, op, o, replace(r, extra_tau=0.5))
    np.testing.assert_allclose(y["photons"], x["photons"] * np.exp(-1))
    np.testing.assert_allclose(x["photons"][:, 1], 0)


def test_range_resolution_and_emitted_energy():
    c = Column(ColumnConfig(count=128))
    s = c.advance(120)
    op = tabulated(s)
    r = Receiver()
    x = simulate(c, s, op, OpticsConfig(), r)
    y = simulate(c, s, op, OpticsConfig(), replace(r, energy_mj=70), spacing_m=0.5)
    np.testing.assert_allclose(y["photons"], 2 * x["photons"], rtol=2e-4)
    assert 0 < x["multiple_share"] < 1
    assert np.all(x["photons"] >= x["single_photons"])
    np.testing.assert_allclose(y["by_order_photons"].sum(axis=0), y["photons"].sum(axis=0))
    assert np.all(x["outside_gates_photons"] > 0)


def test_full_receiver_estimate_uses_exact_radial_integral():
    from cirrus.lidar import Shot, beam
    from cirrus.mbs import sample
    from cirrus.atlid import uniform_receiver

    for shot in (Shot(), Shot(divergence=120)):
        s = sample(shot, "beam", sampling="guided")
        b = beam(shot)
        out = np.tile(np.eye(4), (len(s.indices), 1, 1))
        row = dict(s.rows)
        row["weight"] = row["radial_weight"] * b["expected"] / len(out)
        d = uniform_receiver(shot, b, row, out)
        expected = (
            1e-12
            * b["spectrum"]["number_m3"]
            * b["detector_fraction"]
            * np.pi
            * (shot.instrument["aperture_m"] / 2) ** 2
            * shot.length
            / (b["range_m"] ** 2 - (shot.length / 2) ** 2)
        )
        assert d["received_fraction"] == pytest.approx(expected, abs=0, rel=1e-12)
        assert d["photons_range"][0] > d["segment_photons_range"][0]
        if shot.divergence:
            assert d["ratio_to_core"] == 1.0
        else:
            assert d["ratio_to_core"] == pytest.approx(1.161371986)


def test_original_beam_archive_exposes_independent_full_field_estimate(monkeypatch):
    from io import BytesIO
    import json
    from zipfile import ZipFile
    from cirrus.lidar import Shot
    from cirrus.mbs import sample
    from cirrus.scatter import receiver_summary, receiver_archive, reference

    monkeypatch.setenv("MBS_FAST_BIN", "/dev/null")
    s = sample(Shot(), "beam", mode="fast", count=1000, sampling="guided")
    meta, matrix = reference(s, 12)
    result = receiver_summary(s, meta, matrix)
    full = result["uniform_full_fov"]
    assert full["ratio_to_core"] == pytest.approx(1.161371986)
    with ZipFile(BytesIO(receiver_archive((s, meta, matrix), result))) as z:
        assert json.loads(z.read("uniform_full_fov.json")) == full
        assert json.loads(z.read("result.json"))["photons_range"] == result["photons_range"]


def test_upper_ice_profile_keeps_single_scattering_fixed():
    from cirrus.atlid import upper_radii

    c = Column(ColumnConfig(count=64, case="verify2"))
    r = Receiver()
    state = c.snapshot()
    opt = tabulated(state)
    config = OpticsConfig()
    grid = np.array([250.0, 500.0, 1000.0, 2000.0, 2500.0])
    radii = upper_radii(c, grid, None)
    assert np.all(np.diff(radii) < 0)
    np.testing.assert_allclose(upper_radii(c, grid, 40), 40e-6)
    auto = simulate(c, state, opt, config, r)
    small = simulate(c, state, opt, config, replace(r, halo_um=20))
    large = simulate(c, state, opt, config, replace(r, halo_um=80))
    assert 20 < auto["upper_equivalent_radius_um"] < 80
    assert large["upper_equivalent_radius_um"] == pytest.approx(80)
    for result in (small, large):
        np.testing.assert_array_equal(result["single_photons"], auto["single_photons"])
        assert result["tau_top_ice"] == auto["tau_top_ice"]
    assert small["multiple_share"] < auto["multiple_share"] < large["multiple_share"]
    clear = simulate(c, state, opt, config, replace(r, above_tau=0))
    assert clear["upper_equivalent_radius_um"] is None
    other = simulate(c, state, opt, config, replace(r, above_tau=0, halo_um=20))
    np.testing.assert_array_equal(clear["photons"], other["photons"])


@pytest.mark.parametrize("case", ["verify2", "verify6"])
def test_prescribed_optics_control_matches_reference(case):
    from cirrus.column_air import columns
    from cirrus.lidar import ROOT
    from scripts.validate_profiles import prescribed
    import json

    ctrl = json.loads((ROOT / "results/column/profiles.json").read_text())
    assert ctrl["sha256"] == columns()["sha256"]
    for selection in ("all", "converged"):
        c = Column(ColumnConfig(case=case, selection=selection, count=16))
        study = ctrl[case][selection]
        assert study["records"] == c.air.obs["records"]
        assert study["profiles"] == c.air.obs["profiles"]
        area = np.pi * (study["equivalent_radius_um"] * 1e-6) ** 2
        assert study["path_samples"] == Receiver().path_samples
        y = prescribed(c, c.snapshot(), c.air.obs, area)
        np.testing.assert_allclose(
            y, [study["mean_profile"][k] for k in ("mie", "ray")], rtol=1e-12
        )
        moments = prescribed(c, c.snapshot(), c.air.obs, area, Receiver(path_samples=0))
        np.testing.assert_allclose(
            moments, [study["mean_profile_moments"][k] for k in ("mie", "ray")], rtol=1e-12
        )
        i = c.air.obs["level_m"].index(0)
        for k in ("mie", "ray"):
            assert study["observed"][k] == pytest.approx(c.air.obs[k + "_m_inv_sr_inv"][i] * 1e6)
            assert study["individual_profiles"][k] - study["observed"][k] == pytest.approx(
                study["bias_individual_profiles"][k], rel=1e-10
            )
            assert study["rmse_individual_profiles"][k] >= abs(study["bias_individual_profiles"][k])


def test_cabannes_changes_molecular_return_and_preserves_extinction():
    from cirrus.atlid import molecular_lidar_ratio

    s0 = molecular_lidar_ratio(False)
    s1 = molecular_lidar_ratio(True)
    assert s0 == pytest.approx(8 * np.pi / 3)
    assert s1 == pytest.approx(8.73977, abs=1e-5)
    assert Receiver().ray_delta == pytest.approx(0.003945)
    with pytest.raises(ValueError):
        Receiver(cabannes=1)
    c = Column(ColumnConfig(count=32, case="verify2"))
    snap = c.snapshot()
    op = tabulated(snap)
    opt = OpticsConfig()
    ideal = simulate(c, snap, op, opt, Receiver(cabannes=False))
    central = simulate(c, snap, op, opt, Receiver(cabannes=True))
    for k in ("transmission", "tau_top_air", "tau_bottom", "fraction_in_fov"):
        np.testing.assert_array_equal(ideal[k], central[k])
    assert central["molecular_lidar_ratio_sr"] == s1
    for key in ("photons", "single_photons", "apparent_total_m_inv_sr_inv", "by_order_photons"):
        np.testing.assert_array_equal(ideal[key][:, 0], central[key][:, 0])
        np.testing.assert_allclose(ideal[key][:, 1] * s0 / s1, central[key][:, 1], rtol=2e-14)
    off = simulate(c, snap, op, opt, Receiver(molecular=False))
    assert off["molecular_lidar_ratio_sr"] is None
    np.testing.assert_array_equal(off["photons"][:, 1], 0)


def test_control_molecular_bandwidth_without_local_ice():
    import json
    from cirrus.atlid import molecular_lidar_ratio
    from cirrus.lidar import ROOT

    study = json.loads((ROOT / "results/column/profiles.json").read_text())
    for case in ("verify2", "verify6"):
        for selection in ("all", "converged"):
            d = study[case][selection]
            upper = d["upper_molecular"]
            assert (
                0
                < upper["upper_half"]["points"]
                <= upper["reference"]["points"]
                <= 11 * d["records"]
            )
            for row in upper.values():
                for model in ("cabannes", "ideal"):
                    x = row[model]
                    assert x["relative_bias"] == pytest.approx(x["mean"] / row["observed"] - 1)
                assert row["ideal"]["mean"] / row["cabannes"]["mean"] == pytest.approx(
                    molecular_lidar_ratio(True) / molecular_lidar_ratio(False)
                )
