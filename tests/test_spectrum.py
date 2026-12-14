"""Truncated Dmax law, MBS beam weighting, dynamic force balance and segment transmission."""

import csv
import io
import json
from dataclasses import replace
from zipfile import ZipFile

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.spatial.distance import pdist

from cirrus.air import RHO_ICE, G
from cirrus.lidar import beam, bundle, cloud_box, section, trajectory
from cirrus.mbs import sample
from cirrus.sampling import Population, describe
from cirrus.scatter import EXAMPLE_SHOT, GAMMA_SHOTS, reference
from cirrus.spectrum import distribution
from cirrus.transport import analyse
from cirrus.web import params, response


@pytest.mark.parametrize(
    "m,k", [(20, 0.5), (20, 20), (124, 2), (180, 0.8), (2000, 0.5), (2000, 20)]
)
def test_truncated_law(m, k):
    g = distribution(m, k)
    assert g.quantile(0.5) == pytest.approx(m)
    assert g.above(m) == pytest.approx(0.5)
    u = np.array([0.0, 0.001, 0.1, 0.25, 0.5, 0.75, 0.9, 0.999, 1.0])
    q = g.quantile(u)
    assert np.all(np.diff(q) > 0)
    assert (q[0], q[-1]) == (15.0, 10000.0)
    assert np.allclose(g.above(q), 1 - u, rtol=0, atol=2.0e-11)
    assert g.second == pytest.approx(
        quad(lambda d: 2 * d * g.above(d), 15, 10000, points=[m])[0] + 15**2, rel=1.0e-7
    )


@pytest.mark.parametrize(
    "query",
    ["median_um=0", "median_um=nan", "median_um=2001", "gamma_k=21", "gamma_k=.49", "gamma_k=nan"],
)
def test_ranges(query):
    with pytest.raises(ValueError):
        params(query)


def test_weighted_gamma_is_unbiased():
    p = Population("verify2", median_um=180, gamma_k=0.8)
    s, w = p.area_sample(np.random.default_rng(42), 90000)
    d = s.d * 1.0e6
    for z, mean in [
        (w, 1.0),
        (w * (d <= 180), 0.5),
        (w * d * d, p.gamma.second),
        (w * (d > 1000), p.above_um(1000)),
    ]:
        assert abs(z.mean() - mean) < 5 * z.std() / np.sqrt(len(w))
    unweighted = p.sample(np.random.default_rng(43), 25000, stratify=True)
    assert np.median(unweighted.d) * 1e6 == pytest.approx(180, abs=0.04)
    assert p.scale == 1.0 and p.iwc > p.observed_iwc and p.n == cloud_box(EXAMPLE_SHOT).pop.n
    assert sum(describe(p)["prob"]) == pytest.approx(1.0)


def test_sizes_compatible_with_physical_box_and_lidar():
    s = replace(EXAMPLE_SHOT, median_um=2000, gamma_k=0.5)
    meta, row, rot = section(s)
    assert row["d_um"].max() > 9500 and row["d_um"].max() <= 10000
    idx = int(np.argmax(row["d_um"]))
    shape, position = cloud_box(s).lookup(int(row["id"][idx]))
    assert shape[1] == pytest.approx(row["d_um"][idx] * 1e-6)
    xyz = np.column_stack([row[k + "_m"] for k in "xyz"])
    assert np.allclose(position, xyz[idx])
    assert np.all(pdist(xyz) > 0)
    assert meta["count"] == len(rot)
    for k in ["terminal_drag_N", "fall_m_s", "mean_area_m2"]:
        assert (row[k] > 0).all() and np.isfinite(row[k]).all()
    assert np.allclose(row["terminal_drag_N"] + row["buoyancy_N"], row["gravity_N"], atol=1.0e-25)
    assert np.allclose(row["fall_m_s"] + row["vz_m_s"], cloud_box(s).pop.air.w)
    assert np.allclose(rot, section(replace(s, scan=2))[2])


def test_transient_and_light_export():
    s = GAMMA_SHOTS[0]
    _, row, _ = section(s)
    air = cloud_box(s).pop.air
    z = trajectory(s, 2)
    assert z["relative_down_m_s"][0] == 0.0
    assert z["drag_N"][0] == 0.0
    assert z["az_m_s2"][0] == pytest.approx(-G * (1 - air.density / RHO_ICE))
    assert np.all(np.diff(z["relative_down_m_s"]) > 0)
    assert z["relative_down_m_s"][60] == pytest.approx(0.95 * row["fall_m_s"][2])
    assert z["dz_60_m"] > 60 * row["vz_m_s"][2]
    assert z["dz_60_m"] + z["fall_60_m"] == pytest.approx(60 * air.w)
    data = json.loads(
        response("/api/dynamics", "case=verify2&seed=650716&median_um=124&gamma_k=2&i=2")[1]
    )
    assert data == z
    with ZipFile(io.BytesIO(bundle(s, 2))) as archive:
        assert json.loads(archive.read("motion.json")) == z
        assert json.loads(archive.read("beam.json"))["beam"]["spectrum"][
            "median_um"
        ] == pytest.approx(124)
        head = archive.read("representatives.csv").splitlines()[0]
        assert b"fall_m_s" in head and b"terminal_drag_N" in head


def test_spectra_and_initial_results(monkeypatch):
    monkeypatch.setenv("MBS_FAST_BIN", "/missing/mbs_po")
    table = list(csv.DictReader(io.StringIO(response("/spectra.csv", "")[1].decode())))
    assert len(table) == 4
    for shot, entry in zip(GAMMA_SHOTS, table[1:], strict=True):
        s = sample(shot, "beam", mode="fast", sampling="guided")
        result, rows = analyse(s, *reference(s, 12))
        assert result["photons_range"][0] == pytest.approx(float(entry["photons"]))
        single = result["segment_single_scattering"]
        assert single["photons_range"][0] == pytest.approx(
            float(entry["photons_after_segment_extinction"])
        )
        assert not single["interparticle_scattering"]
        assert 0 < single["received_fraction"] < result["received_fraction"]
        assert single["received_fraction"] == pytest.approx(
            sum(rows["co_after_extinction"] + rows["cross_after_extinction"]), abs=1e-25
        )
        assert np.all((rows["segment_transmission"] > 0) & (rows["segment_transmission"] < 1))
        assert np.allclose(
            s.rows["d_um"], sample(replace(shot, scan=5), "beam", sampling="guided").rows["d_um"]
        )
        assert (
            reference(
                sample(replace(shot, median_um=125), "beam", mode="fast", sampling="guided"), 12
            )
            is None
        )


def test_extinction_geometry():
    b = beam(EXAMPLE_SHOT)
    t = b["optical_depth"]
    assert t == pytest.approx(b["spectrum"]["ext_m_1"] * EXAMPLE_SHOT.length)
    assert b["mean_single_transmission"] == pytest.approx(
        quad(lambda x: np.exp(-2 * t * x), 0, 1)[0]
    )
    assert b["spectrum"]["median_um"] == pytest.approx(124.3314, abs=0.001)
    assert b["spectrum"]["max_um"] == pytest.approx(981.648, abs=0.001)
