"""Tests independent of the MBS solver for weighted beam sampling and error bars."""

import csv
import io
from zipfile import ZipFile

import numpy as np
import pytest
from scipy.integrate import quad

from cirrus.habits import NAMES
from cirrus.importance import MIX, SAMPLERS, relative_density, sample_family
from cirrus.lidar import Shot, beam, target
from cirrus.mbs import sample
from cirrus.scatter import Jobs, reference
from cirrus.transport import analyse, convergence, export_zip


def check_mean(x, expected):
    err = x.std(axis=0, ddof=1) / np.sqrt(len(x))
    assert np.all(abs(x.mean(axis=0) - expected) < 6 * err + 1e-12)


@pytest.mark.parametrize("w", [0.001, 0.02, 0.1])
def test_normalization(w):
    # For one axis |e.v| is uniform on [0,1] and both densities are even.
    pole = np.array([[[0.0, 0.0, 1.0]]])
    for mix in [(1.0, 0.0), (0.0, 1.0), (0.55, 0.22)]:

        def density(z, mix=mix):
            v = np.array([[np.sqrt(1 - z * z), 0.0, z]])
            return relative_density(v, pole, pole, np.array([w]), mix)[0]

        integral = quad(density, 0, 1, points=[w, 1 - w * w], epsabs=1e-10)[0]
        assert integral == pytest.approx(1, rel=1e-8)


@pytest.mark.parametrize("kind", range(len(NAMES)))
def test_unbiased_isotropic_moments_and_narrow_reflection(kind):
    n = 40000
    rng = np.random.default_rng([823, kind])
    v, q, branch = sample_family(
        rng, kind, rng.uniform(0.25, 2, n), rng.uniform(0.7, 1, n), np.full(n, 0.008)
    )
    a, b = MIX[kind]
    assert q.min() >= 1 - a - b and q.min() > 0
    check_mean(np.eye(3)[branch], np.array([1 - a - b, a, b]))
    weights = 1 / q
    check_mean(weights, 1.0)
    check_mean(v * weights[:, None], 0.0)
    check_mean(v[:, :, None] * v[:, None, :] * weights[:, None, None], np.eye(3) / 3)
    # Known integrals of a narrow belt and two caps, using their solid angles.
    check_mean(weights * (abs(v[:, 0]) < 0.003), 0.003)
    check_mean(weights * (abs(v[:, 2]) > 1 - 0.00005), 0.00005)


@pytest.mark.parametrize("method", ["orientation", "guided"])
def test_mapping_and_factors(method):
    shot = Shot(device="caliop", channel=1)
    s = sample(shot, "beam", sampling=method)
    ordinary = sample(shot, "beam")
    row = s.rows
    b = beam(shot)
    np.testing.assert_allclose(np.linalg.det(s.poses), 1, atol=1e-14)
    v = np.column_stack([row["source_body_" + k] for k in "xyz"])
    k = np.column_stack([row["k" + k] for k in "xyz"])
    np.testing.assert_allclose(np.einsum("nij,nj->ni", s.poses, v), -k, atol=1e-14)
    factors = row["orientation_weight"].copy()
    if method == "guided":
        factors *= row["radial_weight"] * row["size_weight"]
        ee = b["energy_fraction"]
        f = row["relative_fluence"] * row["radial_weight"] * (1 + row["s_m"] / b["range_m"]) ** 2
        np.testing.assert_allclose(f, -ee / np.log1p(-ee), rtol=1e-12)
    else:
        for name in ("id", "kind", "u_m", "v_m", "s_m", "d_um", "r", "q", "relative_fluence"):
            np.testing.assert_array_equal(row[name], ordinary.rows[name])
    np.testing.assert_allclose(row["weight"], factors * b["expected"] / len(s.indices))
    check_mean(factors, 1.0)
    check_mean(s.poses**2 * factors[:, None, None], np.full((3, 3), 1 / 3))
    # A constant 1 µm²/sr backscatter cross section gives n * 1e-12.
    matrix = np.zeros((len(factors), 2, 4, 4))
    matrix[:, :, :, 0] = [1, 0.2, 0, 0]
    result, _ = analyse(s, {}, matrix)
    assert result["depolarization"] == pytest.approx(2 / 3)
    assert result["depolarization_se"] < 1e-12
    beta = target(shot.case).pop.n * 1e-12
    assert result["beta_unpolarized_m_sr"] == pytest.approx(beta * factors.mean(), abs=1e-22)


@pytest.mark.parametrize("case", ["verify6", "verify2"])
def test_size_measure(case):
    pop = target(case).pop
    rng = np.random.default_rng(42)
    shapes, w = pop.area_sample(rng, 100000)
    p = np.diff(np.r_[0.0, pop.cdf])
    d2 = (pop.lo**2 + pop.lo * pop.hi + pop.hi**2) / 3
    d = shapes.d * 1e6 / (1.25 * pop.scale)
    check_mean(w, 1)
    check_mean(w * d**2, p @ d2)
    check_mean(w * d, p @ ((pop.lo + pop.hi) / 2))


@pytest.mark.parametrize("mode", ["fast", "full"])
@pytest.mark.parametrize("method", SAMPLERS)
def test_reference_prefix_with_new_weights(monkeypatch, method, mode):
    monkeypatch.setenv("MBS_FAST_BIN", "/missing/mbs_po")
    s = sample(Shot(), "beam", mode=mode, sampling=method)
    small = sample(Shot(), "beam", mode=mode, sampling=method, count=1000)
    meta, y = reference(s, 8)
    m, part = reference(small, 8)
    assert m["sampling"] == method and m["mode"] == mode and "execution" not in m
    np.testing.assert_array_equal(y[:1000], part)
    np.testing.assert_array_equal(small.poses[:1000], s.poses[:1000])
    np.testing.assert_allclose(small.rows["weight"][:1000], 12 * s.rows["weight"][:1000])
    result, _ = analyse(s, meta, y)
    reduced, rows = analyse(small, m, part)
    first = next(p for p in result["convergence"] if p["count"] == 1000)
    assert first["received_fraction"] == pytest.approx(reduced["received_fraction"], abs=1e-30)
    assert first["standard_error"] / first["received_fraction"] == pytest.approx(
        reduced["relative_mc_error"]
    )
    co, cross = rows["co_fraction"], rows["cross_fraction"]
    delta = cross.sum() / co.sum()
    cov = np.cov([co, cross])
    g = np.array([-delta, 1]) / co.mean()
    assert reduced["depolarization_se"] == pytest.approx(np.sqrt(g @ cov @ g / len(co)))
    if method == "guided":
        with ZipFile(io.BytesIO(export_zip(small, m, part))) as archive:
            reader = csv.DictReader(io.StringIO(archive.read("backscatter.csv").decode()))
            assert {"orientation_weight", "radial_weight", "size_weight", "proposal"} <= set(
                reader.fieldnames
            )
            assert "convergence.csv" in archive.namelist()


def test_single_sample_and_rejected_modes():
    assert convergence(np.array([1.0]))[0]["standard_error"] is None
    assert convergence(np.zeros(500))[-1]["standard_error"] == 0
    for scope, method in [("patch", "guided"), ("crystal", "orientation"), ("beam", "bad")]:
        with pytest.raises(ValueError):
            sample(Shot(), scope, sampling=method)
        with pytest.raises(ValueError):
            Jobs().start(Shot(), scope, 0, 8, sampling=method)


def test_quick_sampler_change(monkeypatch):
    monkeypatch.setattr("cirrus.scatter.threading.Thread.start", lambda self: None)
    jobs = Jobs()
    requests = [jobs.start(Shot(), "beam", 0, 8, True, sampling=m) for m in SAMPLERS]
    assert len({r["id"] for r in requests}) == 3
    assert not jobs.start(Shot(), "beam", 0, 8, sampling="guided")["saved_only"]


@pytest.mark.parametrize("method", ["orientation", "guided"])
@pytest.mark.parametrize("mode", ["fast", "full"])
def test_strong_returns_with_original_solver(method, mode):
    from cirrus.mbs import binary, command, solve

    s = sample(Shot(), "beam", mode=mode, sampling=method)
    try:
        args = command(binary(), s.shot.laser["nm"], 8, s.intervals, mode)
    except RuntimeError:
        pytest.skip("Optional MBS-fast executable is absent")
    saved = reference(s, 8)
    if saved is None:
        pytest.skip("Different local solver version")
    meta, y = saved
    summary, _ = analyse(s, meta, y)
    for top in summary["top"][:3]:
        i = top["index"]
        np.testing.assert_array_equal(solve(s.geometry(i), args), y[i])


def test_web_comparison_is_paired():
    import json

    from cirrus.web import response
    from scripts.compare_sampling import summarize

    r = json.loads(response("/validation.json", "")[1])
    rows = list(csv.DictReader(io.StringIO(response("/validation.csv", "")[1].decode())))
    assert len(rows) == len(r["seeds"]) * len(SAMPLERS)
    for method in SAMPLERS:
        assert [int(row["seed"]) for row in rows if row["sampling"] == method] == r["seeds"]
    stats = summarize(
        [
            {
                k: (v if k in ("geometry_sha256", "sampling", "mode") else float(v))
                for k, v in row.items()
            }
            for row in rows
        ]
    )
    for method in SAMPLERS:
        for name, value in stats[method].items():
            assert value == pytest.approx(r["metrics"][method][name])
