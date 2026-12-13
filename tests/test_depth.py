"""Paired estimators, run compatibility and offline depth diagnostics."""

import csv
import io
import json
from threading import Event
from zipfile import ZipFile

import numpy as np
import pytest

from cirrus import transport
from cirrus.depth import diagnostics, export_study, options, paired, summarize
from cirrus.lidar import Shot
from cirrus.mbs import DEPTHS, sample
from cirrus.scatter import REFERENCES, Job, Jobs, reference, study


def test_paired_constant_ratio():
    y = np.array([[1.0, 2.0], [20.0, 0.1], [12.0, 4.0], [5.0, 7.0]])
    row = paired(0.75 * y, y)
    assert row["relative_change"] == pytest.approx(-0.25)
    assert row["relative_l1"] == pytest.approx(0.25)
    assert row["relative_mc_error"] > 0.1
    assert row["change_se"] < 1e-14
    assert abs(row["delta_change"]) < 1e-14
    assert row["delta_change_se"] < 1e-14


def test_paired_errors_from_joint_covariance():
    data = np.random.default_rng(234).lognormal(size=(340, 4))
    x, y = data[:, :2], data[:, 2:]
    stats = paired(x, y)
    a, b, c, d = data.mean(axis=0)
    ratio = (a + b) / (c + d)
    gs = np.array([1.0, 1.0, -ratio, -ratio]) / (c + d)
    gd = np.array([-b / a**2, 1 / a, d / c**2, -1 / c])
    covariance = np.cov(data.T) / len(data)
    assert stats["change_se"] == pytest.approx(np.sqrt(gs @ covariance @ gs))
    assert stats["delta_change_se"] == pytest.approx(np.sqrt(gd @ covariance @ gd))
    assert stats["delta_change"] == pytest.approx(b / a - d / c)
    assert stats["relative_l1"] > abs(stats["relative_change"])


def test_zero_base_no_recommendation():
    values = {d: np.zeros((16, 2)) for d in DEPTHS}
    rows, plans = options(values, {d: None for d in DEPTHS})
    assert not plans
    for row in rows.values():
        assert row["relative_change"] is None and row["delta_change_se"] is None
    json.dumps(rows, allow_nan=False)
    with pytest.raises(ValueError):
        paired(np.zeros((3, 2)), np.zeros((2, 2)))


def test_nonmonotonic_depth_and_uncertain_short_prefix():
    x = np.ones((3000, 2))
    x[2500] *= 100
    channels = {d: x.copy() for d in DEPTHS}
    channels[10] *= 0.8
    rows, plans = options(channels, {d: 1.0e-3 * d for d in DEPTHS})
    assert rows[8]["relative_change"] == 0
    assert rows[8]["depth_gate"] == pytest.approx(0.2)
    assert rows[12]["depth_gate"] == 0
    assert [p["seconds"] for p in plans] == sorted(p["seconds"] for p in plans)
    for p in plans:
        assert p["mc_gate"] == pytest.approx(
            rows[p["depth"]]["relative_mc_error"] * np.sqrt(3000 / p["count"])
        )
        assert p["projected"] == (p["count"] > 3000)
    assert diagnostics(channels, 1000)[8]["relative_mc_error"] == 0


@pytest.mark.parametrize("mode", ["fast", "full"])
def test_reference_series_and_export(monkeypatch, mode):
    monkeypatch.setenv("MBS_FAST_BIN", "/missing/mbs_po")
    s = sample(Shot(u=-0.9), "beam", mode=mode, count=1000, sampling="guided")
    summary, channels = study(s, 2, references_only=True)
    assert len(summary["plans"]) == 20
    assert summary["rows"][2]["received_fraction"] == pytest.approx(channels[8].sum(), abs=1e-29)
    assert all(r["seconds"] > 0 for r in summary["rows"])
    assert summary["rows"][2]["relative_change"] == pytest.approx(-0.0467, abs=0.001)
    for d in DEPTHS:
        meta, mat = reference(s, d)
        assert meta["shot"]["u"] == -0.9 and meta["depth"] == d and len(mat) == 1000
        assert "execution" not in meta
    with ZipFile(io.BytesIO(export_study(s, summary, channels))) as z:
        assert z.testzip() is None
        assert json.loads(z.read("study.json"))["plans"] == summary["plans"]
        records = list(csv.DictReader(io.StringIO(z.read("pairs.csv").decode())))
        assert len(records) == 1000
        for d in DEPTHS:
            pair = np.array([[float(r[f"co_{d}"]), float(r[f"cross_{d}"])] for r in records])
            np.testing.assert_array_equal(pair, channels[d])


@pytest.mark.parametrize("mode", ["fast", "full"])
def test_control_gates_and_paired_reproducibility(monkeypatch, mode):
    monkeypatch.setenv("MBS_FAST_BIN", "/missing/mbs_po")
    s = sample(Shot(), "beam", mode=mode, sampling="guided")
    data = {d: reference(s, d) for d in DEPTHS}
    summary, _ = summarize(s, data)

    def pick(tol, mc=0.1):
        return next(
            (p for p in summary["plans"] if p["mc_gate"] <= mc and p["depth_gate"] <= tol), None
        )

    assert pick(0.05)["depth"] == 8 and pick(0.05)["count"] == 12000
    assert pick(0.02)["depth"] == 10
    assert pick(0.005)["depth"] == 12
    assert pick(0.05, 0.03) is None
    for key, value in [
        ("geometry_sha256", "other"),
        ("depth", 6),
        ("sampling", "uniform"),
        ("executable_sha256", "wrong"),
    ]:
        broken = {**data, 10: ({**data[10][0], key: value}, data[10][1])}
        with pytest.raises(ValueError):
            summarize(s, broken)


def test_cached_series_and_cancellation(tmp_path, monkeypatch):
    s = sample(Shot(seed=381), "beam", mode="fast", count=4, sampling="guided")
    calls = []

    def solve(dat, args):
        calls.append(int(args[args.index("-n") + 1]))
        return np.tile(np.eye(4), (2, 1, 1))

    monkeypatch.setattr(transport, "solve", solve)
    monkeypatch.setattr(transport, "binary", lambda: REFERENCES / "depth.csv")
    cancel = Event()

    def report(d, completed, prior, done):
        if completed == 4:
            cancel.set()

    with pytest.raises(InterruptedError):
        study(s, 1, engine="cli", cancel=cancel, progress=report, cache=tmp_path)
    assert calls == [4] * 4
    first, _ = study(s, 1, engine="cli", cache=tmp_path)
    assert calls == [d for d in DEPTHS for _ in range(4)]
    again, _ = study(s, 1, engine="cli", cache=tmp_path)
    assert len(calls) == 20
    assert all(row["seconds"] > 0 for row in again["rows"])
    assert [row["relative_change"] for row in first["rows"]] == [0] * 5
    assert study(s, 1, references_only=True) is None


def test_offline_job_state_and_download(monkeypatch):
    monkeypatch.setenv("MBS_FAST_BIN", "/missing/mbs_po")
    monkeypatch.setattr("cirrus.scatter.CACHE", REFERENCES / "absent")
    jobs = Jobs()
    assert jobs.start(Shot(seed=9), "study", 0, 8, True, sampling="guided") == {"state": "idle"}
    with pytest.raises(ValueError):
        jobs.start(Shot(), "study", 0, 8, count=1)
    monkeypatch.setattr("cirrus.scatter.threading.Thread.start", lambda self: None)
    reply = jobs.start(Shot(), "study", 0, 8, True, count=1000, sampling="guided", mode="fast")
    job = jobs.get(reply["id"])
    assert isinstance(job, Job)
    job.calculate()
    assert job.state == "done" and job.reused == job.completed == 5000
    assert job.current_depth == 12
    assert job.result["scope"] == "study"
    assert (
        jobs.start(Shot(), "study", 0, 10, count=1000, sampling="guided", mode="fast")["id"]
        == job.id
    )
    assert jobs.download(job.id).startswith(b"PK")


def test_external_series_only_for_matching_parameters(monkeypatch):
    from cirrus.depth import matching_series

    monkeypatch.setenv("MBS_FAST_BIN", "/missing/mbs_po")

    def beam_sample(shot):
        return sample(shot, "beam", mode="fast", sampling="guided")

    s = beam_sample(Shot())
    solver = reference(s, 12)[0]["executable_sha256"]
    assert matching_series(beam_sample(Shot(seed=6, u=-1, divergence=36)), solver)
    for shot in (Shot(length=20), Shot(case="verify2"), Shot(device="caliop"), Shot(divergence=40)):
        assert matching_series(beam_sample(shot), solver) is None
    assert matching_series(s, "unknown solver") is None
    assert matching_series(sample(Shot(), "beam", mode="full", sampling="guided"), solver) is None
    assert matching_series(sample(Shot(), "beam", mode="fast", sampling="uniform"), solver) is None
    report, _ = study(s, 2, references_only=True)
    chosen = next(
        p for p in report["plans"] if p["mc_gate"] <= 0.10 and p["combined_depth_gate"] <= 0.05
    )
    assert (chosen["count"], chosen["depth"]) == (12000, 10)
    assert chosen["combined_depth_gate"] == pytest.approx(0.02853, abs=0.00001)


def test_pooled_estimate_matches_csv():
    summary = json.loads((REFERENCES / "depth-validation.json").read_text())
    with (REFERENCES / "depth-validation.csv").open() as stream:
        raw = list(csv.DictReader(stream))
    channels = {}
    for depth in DEPTHS:
        selected = [r for r in raw if int(r["depth"]) == depth]
        assert [int(r["seed"]) for r in selected] == summary["seeds"]
        channels[depth] = np.array([[float(r["co"]), float(r["cross"])] for r in selected])
    for depth in DEPTHS:
        row = paired(channels[depth], channels[12])
        stored = summary["depths"][str(depth)]
        assert row["relative_change"] == pytest.approx(stored["ratio_of_means_minus_one"])
        assert row["change_se"] == pytest.approx(stored["paired_se"])
