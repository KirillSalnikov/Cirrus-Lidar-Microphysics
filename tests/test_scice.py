"""Reproducibility and inversion checks for the ScIce optical model."""

import csv
import io
import json
from urllib.parse import urlencode

import numpy as np
import pytest

from cirrus.mbs import sample
from cirrus.scatter import GAMMA_SHOTS, reference
from cirrus.scice import (
    BASE,
    FOLDER,
    HABITS,
    MODES,
    WAVES,
    as_state,
    bulk,
    fit,
    forward_gradient,
    grid,
    interpolate,
    optical,
    scenario,
    spectrum,
    state,
    tables,
)
from cirrus.scice_app import particles
from cirrus.spectrum import distribution
from cirrus.transport import analyse
from cirrus.web import response
from scripts.fetch import RAW
from scripts.scice_data import collocate, kernels


def cases():
    return json.loads((FOLDER / "fits.json").read_text())


def test_scice_table_layout_and_nodes():
    assert len(tables()) == 24
    for name, t in tables().items():
        assert (np.diff(t[:, 0]) > 0).all()
        assert np.isfinite(t).all() and (t[:, 1:4] > 0).all()
        h, nm = name.split("_")
        assert int(nm) in WAVES
        assert np.allclose(interpolate(h, int(nm), t[::40, 0]), t[::40, 1:])
        assert np.all(np.abs(t[:, 4]) <= t[:, 3])
    with pytest.raises(ValueError):
        interpolate("Droxtal", 355, np.array([10001]))


@pytest.mark.skipif(not (RAW / "scice-2025.tar").exists(), reason="Optional ScIce archive")
def test_scice_raw_import():
    for key, table in kernels().items():
        assert np.array_equal(table, tables()[key])


@pytest.mark.skipif(
    not (RAW / "colocated_data").exists(), reason="Optional raw satellite and aircraft data"
)
def test_scice_recreate_profiles():
    for case in ["verify2", "verify6"]:
        value = collocate(case)
        row = cases()[case]
        assert value["target"] == pytest.approx(row["target"])
        assert value["check"] == pytest.approx(row["check"])
        assert sum(f["test"]["profiles"] for f in value["folds"]) == row["profiles"]
        assert sum(f["test"]["records"] for f in value["folds"]) == row["records"]


@pytest.mark.parametrize(
    "median,k", [(20, 0.5), (20, 20), (124, 2), (2000, 0.5), (2000, 20), (52.08, 6.53)]
)
def test_scice_number_quadrature(median, k):
    d = grid()[0]
    p = spectrum(median, k)
    assert np.sum(p) == pytest.approx(1, abs=1e-13)
    assert np.dot(p, d * d) == pytest.approx(distribution(median, k).second, rel=1e-4)
    assert np.allclose(
        optical(bulk(median, k)), optical(bulk(median, k, 8192)), rtol=0.0004, atol=0.0
    )


def test_scice_units_and_ratio_of_sums():
    n = 12345.0
    mix = state(80, 1.3, [0, 3, 7, 0, 0])
    pred = scenario(n, mix)
    s = pred["values"]
    d = grid()[0]
    p = spectrum(80, 1.3)
    v, c, i, q, area = p @ (
        0.3 * interpolate("Plate", 355, d) + 0.7 * interpolate("Column", 355, d)
    )
    assert s["beta355"] == pytest.approx(i * n * 1e-9)
    assert s["lr355"] == pytest.approx(c / i)
    assert s["geo"] == pytest.approx(2 * area * n * 1e-9)
    assert s["iwc"] == pytest.approx(917 * n * 1e-12 * v)
    assert s["delta355"] == pytest.approx((i - q) / (i + q))
    for k in ("mass_share", "beta_share", "weights"):
        assert sum(pred[k]) == pytest.approx(1)
    assert scenario(n * 2, mix)["values"]["delta355"] == pytest.approx(s["delta355"])


def test_scice_jacobian_and_inverse():
    x = state(124, 2, [0.13, 0.14, 0.08, 0.23, 0.42])
    _, jac = forward_gradient(x, 42201.0)
    for e in np.eye(7):
        dx = e * 1e-6
        numeric = (
            forward_gradient(x + dx, 42201.0)[0] - forward_gradient(x - dx, 42201.0)[0]
        ) / 2e-6
        assert np.allclose(jac @ e, numeric, atol=1e-7)
    t = cases()["control"]
    p = fit(t["n"], t["target"])
    assert p["score"] < 1e-6
    assert np.allclose(as_state(p), x, atol=0.0002)
    assert fit(t["n"], t["target"], mode="mix")["median"] == pytest.approx(np.exp(BASE[0]))


def test_scice_cases_and_withheld_errors():
    assert len(cases()) == 8
    for key, c in cases().items():
        assert set(MODES) <= set(c["fits"])
        for name, m in c["fits"].items():
            rep = scenario(c["n"], as_state(m), c["target"])
            assert rep["mape"] == pytest.approx(m["mape"], abs=1e-8)
            assert m["score"] + 1e-8 >= c["fits"]["all"]["score"]
        if c["type"] == "flight":
            folds = json.loads((FOLDER / (key + "-folds.json")).read_text())
            assert len(folds) == 5
            for name, m in c["fits"].items():
                e = []
                for t in folds:
                    v = t["predictions"][name]["values"]
                    e.extend([abs(v[k] / y - 1) for k, y in t["target"].items()])
                assert np.mean(e) == pytest.approx(m["test_mape"])
        if c["type"] == "mbs":
            assert len({m["geometry"] for m in c["truth"]["obs"].values()}) == 1
    assert cases()["verify6"]["fits"]["all"]["test_mape"] > 0.5


def test_scice_generated_particles():
    row = cases()["control"]["truth"]
    a = particles(row, 17)
    assert np.array_equal(a["Dmax_um"], particles(row, 17)["Dmax_um"])
    assert set(a["habit"]) == {*HABITS[:-1], *[f"Arbitrary{i}" for i in range(1, 5)]}
    assert np.median(a["Dmax_um"]) == pytest.approx(row["median"], rel=0.03)
    assert (a["mass_kg"] > 0).all()
    assert a["M11_355_um2_sr"].mean() * 1e-9 * row["n"] == pytest.approx(
        row["values"]["beta355"], rel=0.10
    )
    r = particles(scenario(20000.0, state(100, 2, [0, 0, 1, 0, 0])), count=10)
    assert (r["habit"] == "Column").all()


def test_scice_live_beam(monkeypatch):
    monkeypatch.setenv("MBS_FAST_BIN", "/nonexistent")
    s = sample(GAMMA_SHOTS[0], "beam", mode="fast", sampling="guided")
    summary, _ = analyse(s, *reference(s, 12))
    optics = summary["scice_optics"]
    t = cases()["mbs-gamma-124-2"]
    for k in ("m11", "delta", "delta_se", "beta_rse"):
        assert optics[k] == pytest.approx(t["truth"]["obs"]["355"][k])
    q = urlencode(
        {
            "preset": "beam",
            "case": "verify2",
            "nm": 355,
            "count": 12000,
            "n": t["n"],
            "geo": t["target"]["geo"],
            "d0": 124,
            "k0": 2,
            "beta": optics["m11"] * t["n"] * 1e-9,
            "delta": optics["delta"],
            "iwc": t["truth"]["iwc"],
        }
    )
    r = json.loads(response("/api/scice", q + "&compare=1")[1])
    assert len(r["target"]) == 3 and r["fits"]["all"]["mape"] < 0.02
    assert len(json.loads(response("/api/scice", q)[1])["reference"]) == 160


def test_scice_viewer():
    assert b"ScIce" in response("/scice", "")[1]
    result = json.loads(response("/api/scice", "preset=verify2&fit=all")[1])
    assert result["model"]["mape"] == pytest.approx(0.18607, abs=0.0001)
    q = "preset=custom&n=40000&geo=.8&iwc=40&geolr=21"
    r = json.loads(response("/api/scice", q + "&fit=median")[1])
    assert r["model"]["k"] == pytest.approx(2)
    mime, contents = response("/scice-particles.csv", q)
    assert mime.startswith("text/csv")
    assert len(list(csv.DictReader(io.StringIO(contents.decode())))) == 12000


@pytest.mark.parametrize(
    "q",
    [
        "preset=bad",
        "preset=beam",
        "n=4",
        "preset=custom&geo=nan",
        "fit=bad",
        "w1=-1",
        "w2=inf",
        "median=nan",
        "k=50",
        "w0=0&w1=0&w2=0&w3=0&w4=0",
    ],
)
def test_scice_input_validation(q):
    with pytest.raises(ValueError):
        response("/api/scice", q)
