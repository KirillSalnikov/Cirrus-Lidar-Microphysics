"""Near-backscatter integration, basis conventions and repeatable angular data."""

from dataclasses import replace
from io import BytesIO, StringIO
import os

import numpy as np
import pytest

from cirrus.atlid import Receiver, cone_weights, simulate
from cirrus.column import Column, ColumnConfig
from cirrus.column_cone import NPHI, NTH, SPAN_DEG, parse_cone
from cirrus.column_optics import OpticsConfig, tabulated
from cirrus.evolution import Experiment, bundle, calculate, load_experiment, replay
from cirrus.evolution_web import example_path
from scripts.validate_column import compare_angles


def test_polarization_basis_at_and_off_pole():
    # A perfect mirror expressed on the native polar grid. At the pole the
    # lab basis is fixed for all azimuths. Off the pole Q and U rotate by 2φ.
    m = np.zeros((NTH + 1, NPHI, 19))
    m[..., 0] = np.linspace(180 - SPAN_DEG, 180, NTH + 1)[:, None]
    m[..., 1] = np.arange(NPHI) * 360 / NPHI
    phi = np.deg2rad(m[..., 1])
    phi[-1] = 0
    m[..., 3] = 1
    m[..., 8] = np.cos(2 * phi)
    m[..., 13] = -np.cos(2 * phi)
    m[..., 12] = m[..., 9] = np.sin(2 * phi)

    def serialize():
        f = StringIO()
        f.write(f"{NTH} {NPHI}\n")
        np.savetxt(f, m.reshape(-1, 19))
        return f.getvalue()

    np.testing.assert_allclose(parse_cone(serialize()), 1, atol=2e-15)
    m[2, 5, 0] += 1
    with pytest.raises(ValueError):
        parse_cone(serialize())
    m[2, 5, 0] -= 1
    m[3, 0, 8] = 2
    with pytest.raises(ValueError):
        parse_cone(serialize())


def test_conditional_angular_weights_gaussian_integral_and_zero_scattering():
    # Multiplication by exp(-|Y|²/b²) gives a narrower Gaussian in X, so
    # both the numerator and denominator of the FOV integral are analytic.
    angles = np.linspace(0, 0.02, 2001)
    vy = 0.003**2
    w, fov, displacement = 3.0, 4.0, 10.0
    vx = w**2 / 2 + displacement
    b2 = 0.002**2
    cov = np.array([0.0, 0.004, 0.009])
    p = cone_weights(angles, np.full(3, vy), cov, displacement, w, fov)
    np.testing.assert_allclose(p.sum(axis=1), 1)
    assert np.all(p >= 0)
    expected = (
        (-np.expm1(-(fov**2) / (vx - cov**2 / (b2 + vy))))
        / (-np.expm1(-(fov**2) / vx))
        / (1 + vy / b2)
    )
    np.testing.assert_allclose(p @ np.exp(-(angles**2) / b2), expected, rtol=2e-6)
    p = cone_weights(angles, np.zeros(1), np.zeros(1), 0, w, fov)
    assert p[0, 0] == 1 and not p[0, 1:].any()


def test_constant_curve_and_sharp_peak_with_stokes_transfer():
    c = Column(ColumnConfig(cells=1, count=64, case="verify2"))
    s = c.snapshot()
    opt = tabulated(s)
    r = Receiver(forward_flip=0.12, orders=7, path_samples=0)
    a = np.deg2rad(np.linspace(0, SPAN_DEG, NTH + 1))
    conf = OpticsConfig(engine="mbs", angular=True)
    opt.cone_rad = a
    iq = np.stack((opt.beta, opt.beta_co - opt.beta_cross), axis=-1)
    opt.cone_iq = np.broadcast_to(iq[:, None, None, :], (1, len(a), 2, 2)).copy()
    baseline = simulate(c, s, opt, conf, replace(r, cone_mode="flat"))
    for mode in ("auto", "coarse", "half_phi"):
        trial = simulate(c, s, opt, conf, replace(r, cone_mode=mode))
        np.testing.assert_allclose(trial["photons"], baseline["photons"], rtol=2e-14)
        assert 0 < trial["max_cone_tail_probability"] < 1
    opt.cone_iq *= np.exp(-((a / 0.001) ** 2))[None, :, None, None]
    sharp = simulate(c, s, opt, conf, r)
    np.testing.assert_array_equal(sharp["single_photons"], baseline["single_photons"])
    np.testing.assert_array_equal(sharp["photons"][:, 1], baseline["photons"][:, 1])
    assert np.all(sharp["photons"][:, [0, 2]] < baseline["photons"][:, [0, 2]])
    assert np.all(sharp["photons"] > sharp["single_photons"])


def test_only_isotropic_native_for_angular_optics():
    with pytest.raises(ValueError):
        OpticsConfig(engine="mbs", aligned=0.01, angular=True)
    with pytest.raises(ValueError):
        OpticsConfig(angular=True)
    with pytest.raises(ValueError):
        Experiment(receiver=Receiver(cone_mode="coarse"))
    with pytest.raises(ValueError):
        Receiver(cone_mode="unknown")


@pytest.mark.skipif(
    not os.environ.get("MBS_FAST_BIN") or os.environ.get("MBS_FAST_BIN") == "/dev/null",
    reason="optional MBS-fast",
)
def test_native_angular_bundle_cache_and_offline_replay(tmp_path, monkeypatch):
    cfg = Experiment(
        column=ColumnConfig(vertical="iwc", cells=3, count=16, case="verify2", duration_s=0),
        optics=OpticsConfig(engine="mbs", angular=True, workers=2, depth=4),
        frames=1,
    )
    files = {}
    data = calculate(cfg, files=files, cache=tmp_path)
    assert len(list(tmp_path.glob("cone-*"))) == 1

    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected second trace")

    monkeypatch.setattr("cirrus.column_cone.solve_cone", forbidden)
    assert calculate(cfg, cache=tmp_path) == data
    archive = tmp_path / "cached.zip"
    archive.write_bytes(bundle(data, files))
    monkeypatch.setenv("MBS_FAST_BIN", "/dev/null")
    meta, saved = load_experiment(archive)
    assert meta == data and saved == files
    assert replay(cfg, meta, saved) == data
    rows = compare_angles(archive)
    assert {row["azimuths"] for row in rows} == {0, NPHI // 2, NPHI}
    assert rows[-1]["mie_relative_to_full"] != 0


@pytest.mark.parametrize("case", ["verify2", "verify6"])
def test_stored_angular_archives(case, monkeypatch):
    path = example_path("example-" + case + "-cone")
    if not path.is_file():
        pytest.skip("Optional angular run not installed")
    monkeypatch.setenv("MBS_FAST_BIN", "/dev/null")
    data, files = load_experiment(path)
    f = data["frames"][0]
    assert len(data["frames"]) == 1 and f["time_s"] == 0 and data["settings"]["optics"]["angular"]
    geometry = f["optical"]["layers"][0]["geometry"]
    with np.load(BytesIO(files[f"cone/{geometry}.npz"]), allow_pickle=False) as table:
        assert table["iq_um2_sr"].shape == (1024, NTH + 1, 2, 2)
    with np.load(BytesIO(files["optics/t000.npz"]), allow_pickle=False) as opt:
        np.testing.assert_allclose(
            opt["cone_iq"][:, 0, :, 0].mean(axis=-1), opt["reversal"][:, 0, 0], rtol=3e-5
        )
    cfg = Experiment.parse(data["settings"])
    flat = replay(replace(cfg, receiver=replace(cfg.receiver, cone_mode="flat")), data, files)[
        "frames"
    ][0]
    other = example_path("example-" + case)
    regular, _ = load_experiment(other)
    ref = regular["frames"][0]
    assert ref["optical"]["layers"][0]["solver"] == f["optical"]["layers"][0]["solver"]
    assert ref["optical"]["layers"][0]["geometry"] == geometry
    assert flat["s_sr"] == ref["s_sr"]
    np.testing.assert_allclose(flat["receiver"]["photons"], ref["receiver"]["photons"], rtol=2e-14)


def test_angular_statistics_use_paired_differences():
    from scripts.validate_angular import summarize

    def trial(value):
        return dict(
            mie=float(value),
            ray=1.0,
            photons=float(value),
            cross=0.2 * value,
            observation=[2.0, 1.0],
            tail=0.001,
        )

    rows = [
        dict(
            case="verify2",
            auto=trial(a),
            flat=trial(a + 1),
            coarse=trial(a + 0.05),
            half_phi=trial(a - 0.02),
        )
        for a in (1, 3)
    ]
    result = summarize(rows, "verify2")
    assert result["mie"] == dict(mean=2.0, batch_se=1.0)
    assert result["difference_mie"] == dict(mean=-1.0, batch_se=0.0)
    assert result["coarse"]["max_relative_change"] == pytest.approx(0.05)
