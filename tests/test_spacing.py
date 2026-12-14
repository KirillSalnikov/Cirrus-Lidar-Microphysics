"""Concentrations, particle separations and the vertical moment closure."""

from dataclasses import replace, asdict
import csv
import io
import json
from zipfile import ZipFile

import numpy as np
import pytest
from scipy.spatial import cKDTree
from cirrus.column import Column, ColumnConfig
from cirrus.column_air import population_profile
from cirrus.evolution import Experiment, bundle, calculate
from cirrus.lidar import target, patch
from cirrus.spacing import image, nearest, poisson_mean, patch_neighbors
from cirrus.web import response


@pytest.mark.parametrize("case", ("verify2", "verify6"))
@pytest.mark.parametrize("selection", ("all", "converged"))
@pytest.mark.parametrize("vertical", ("moments", "iwc", "constant"))
def test_number_mass_and_extinction(case, selection, vertical):
    cfg = ColumnConfig(case=case, selection=selection, count=256, vertical=vertical)
    c = Column(cfg)
    s = c.snapshot()
    ref = c.air.reference
    n = s.number.sum(axis=1)
    ext = 2 * (s.area * s.number).sum(axis=1)
    assert n[2] == pytest.approx(c.air.obs["n_m3"])
    np.testing.assert_allclose(
        s.ice / s.ice[2], ref["ice_kg_m3"] / ref["ice_kg_m3"][2], rtol=1.0e-13
    )
    if vertical == "moments":
        np.testing.assert_allclose(
            ext / ext[2], ref["alpha_m_inv"] / ref["alpha_m_inv"][2], rtol=1.0e-13
        )
        assert np.ptp(s.shapes.d[:, 0]) > 0
    elif vertical == "iwc":
        np.testing.assert_array_equal(s.shapes.d, np.broadcast_to(c.base.d, s.shapes.d.shape))
    else:
        np.testing.assert_allclose(n, n[2])
    s1 = Column(replace(cfg, uniform=True)).snapshot()
    np.testing.assert_allclose(s1.number.sum(axis=1), n[2])
    np.testing.assert_allclose(s1.ice, s.ice[2])


@pytest.mark.parametrize("calibrate,mass", [(True, "oap"), (True, "acm"), (False, "acm")])
def test_user_number_override(calibrate, mass):
    cfg = ColumnConfig(count=64, calibrate=calibrate, mass_source=mass)
    s = Column(cfg).snapshot()
    next_n = s.number[2].sum() / 1e3 * 8
    q = Column(replace(cfg, concentration_l=next_n)).snapshot()
    np.testing.assert_allclose(q.number, s.number * 8)
    np.testing.assert_allclose(q.shapes.d, s.shapes.d / (2 if calibrate else 1))
    np.testing.assert_allclose(q.ice, s.ice * (1 if calibrate else 8))
    assert poisson_mean(q.number[2].sum()) == pytest.approx(poisson_mean(s.number[2].sum()) / 2)


def test_profile_invalid_or_vacuum():
    for k in (0, -5, True, np.inf, np.nan):
        with pytest.raises(ValueError):
            ColumnConfig(concentration_l=k)
    cfg = ColumnConfig()
    obs = dict(level_m=[0, 1], n_m3=1200.0, ice_kg_m3=[1.0, 0.0], alpha_m_inv=[2.0, 0.0])
    n, d = population_profile(cfg, obs, np.arange(2))
    np.testing.assert_array_equal(n, [1200, 0])
    np.testing.assert_array_equal(d, [1, 1])
    obs["alpha_m_inv"][-1] = 0.1
    with pytest.raises(ValueError):
        population_profile(cfg, obs, np.arange(2))
    assert poisson_mean(0) is None


def test_concentration_archive_and_backwards_compatibility():
    c = ColumnConfig(case="verify2", concentration_l=50, count=32, duration_s=0)
    cfg = Experiment(column=c)
    d = calculate(cfg)
    old = asdict(cfg)
    del old["column"]["vertical"], old["column"]["concentration_l"]
    assert Experiment.parse(old).column.vertical == "iwc"
    assert Experiment.parse({}).column.vertical == "moments"
    with ZipFile(io.BytesIO(bundle(d))) as z:
        r = list(csv.DictReader(z.read("concentration.csv").decode().splitlines()))[2]
        assert float(r["initial_n_m3"]) == 50000.0
        assert float(r["poisson_neighbor_mm"]) == pytest.approx(1e3 * poisson_mean(50000))


@pytest.mark.parametrize(
    "case,total,count,mean",
    [("verify2", 42201.0931, 345, 16.09443), ("verify6", 27759.737, 227, 18.64303)],
)
def test_xyz_using_the_entire_block(case, total, count, mean):
    x = patch_neighbors(case, 42)
    assert x["mean_mm"] == pytest.approx(mean)
    assert x["poisson_mean_mm"] == pytest.approx(1e3 * poisson_mean(total))
    box = target(case)
    tile, center, ids, _, coords, _ = patch(case, 42)
    assert len(coords) == count
    xyz = box.tile(tile)[1]
    d, idx = cKDTree(xyz).query(coords, k=2)
    np.testing.assert_allclose(d[:, 1] * 1e3, x["distance_mm"])
    np.testing.assert_array_equal(box.start[tile] + idx[:, 1], x["id"])
    assert np.any(np.array(x["index"]) < 0)
    assert np.mean(x["inside_only_mm"]) > x["mean_mm"]
    raw = list(
        csv.DictReader(response("/api/neighbors.csv", "case=" + case)[1].decode().splitlines())
    )
    assert len(raw) == count
    np.testing.assert_allclose([float(r["distance_mm"]) for r in raw], x["distance_mm"])
    for row in raw:
        delta = [float(row["nearest_" + k + "_mm"]) - float(row[k + "_mm"]) for k in "xyz"]
        assert np.linalg.norm(delta) == pytest.approx(float(row["distance_mm"]))
    assert json.loads(response("/api/scene", "case=" + case)[1])["neighbors"] == x


def test_periodic_nearest_and_singleton():
    x = np.array([[0.005, 0.9, 0.9], [0.995, 0.9, 0.9], [0.5, 0.9, 0.9]])
    d, idx = nearest(x, 1.0)
    np.testing.assert_allclose(d, [0.01, 0.01, 0.495])
    np.testing.assert_allclose(d, np.linalg.norm(image(x[idx] - x, 1.0), axis=1))
    np.testing.assert_allclose(nearest(x)[0], [0.495, 0.495, 0.495])
    assert nearest(x[:1])[1][0] == -1
    assert len(nearest(x[:0])[0]) == 0


def test_seed_with_neighbor_in_adjacent_block():
    # Selected from the unmodified generator by looking only at cube centres.
    box = target("verify6")
    seed = 1690  # Cube edge 1.66 mm from the negative x face.
    tile = patch("verify6", seed)[0]
    x = patch_neighbors("verify6", seed)
    assert np.min(x["id"]) < box.start[tile]
    pts = patch("verify6", seed)[4]
    both = np.vstack([box.tile(i)[1] for i in [tile, tile - box.side**2]])
    d = cKDTree(both).query(pts, k=2)[0][:, 1]
    np.testing.assert_allclose(1e3 * d, x["distance_mm"])


def test_cube_fraction_and_finite_nearest_expectation():
    from cirrus.spacing import torus_fraction, uniform_mean

    assert torus_fraction(0.5) == pytest.approx(np.pi / 6)
    assert torus_fraction(0) == 0 and torus_fraction(1) == 1
    assert np.min(np.diff([torus_fraction(r) for r in np.linspace(0, 0.866, 120)])) > 0
    assert uniform_mean(1, 0.2) is None
    # Mean distance to the centre of a cube, equivalent to two periodic points.
    exact = (np.sqrt(3) + 2 * np.log(2 + np.sqrt(3)) - np.pi / 6) / 8
    assert uniform_mean(2, 1.0) == pytest.approx(exact, rel=1e-11)
    assert uniform_mean(2, 0.2) == pytest.approx(0.2 * exact)
    assert uniform_mean(50000, 0.2) == pytest.approx(poisson_mean(50000 / 0.2**3), rel=3e-6)
    rng = np.random.default_rng(42)
    x = rng.random((50000, 4, 3)) - 0.5
    assert np.min(np.linalg.norm(x, axis=2), axis=1).mean() == pytest.approx(
        uniform_mean(5, 1.0), abs=0.002
    )


@pytest.mark.parametrize("case", ("verify2", "verify6"))
@pytest.mark.parametrize("selection", ("all", "converged"))
@pytest.mark.parametrize("vertical", ("moments", "constant", "iwc"))
def test_preview_matches_initial_concentration_for_any_height(case, selection, vertical):
    from cirrus.parcel_model import ParcelConfig

    for z in (-500.0, -250.0, -161.736, 0.0, 55.2, 200.0, 500.0):
        cfg = ParcelConfig(
            case=case, selection=selection, vertical=vertical, offset_m=z, concentration_l=40.0
        )
        pr, i = cfg.profile()
        url = f"case={case}&selection={selection}&vertical={vertical}&offset_m={z}"
        factors = json.loads(response("/api/parcel/level", url)[1])
        assert pr.n[i] == pytest.approx(40000 * factors["number_factor"])
        assert pr.size_factor[i] == pytest.approx(factors["size_factor"])


def test_preview_rejects_incorrect_parameters():
    url = "case=verify6&selection=all&vertical=iwc&offset_m="
    for s in (
        "",
        url + "nan",
        url + "0&extra=a",
        url + "-501",
        url + "1e300",
        url.replace("iwc", "other") + "0",
    ):
        with pytest.raises(ValueError):
            response("/api/parcel/level", s)


def test_number_study_for_column_page():
    d = json.loads(response("/api/evolution", "")[1])["concentration"]
    for case in ("verify2", "verify6"):
        assert d[case]["samples"] == 24
        r = d[case]["rows"]
        assert len(r) == 8
        assert r["moments"]["change"] is None
        assert r["double"]["n_l_0"] == pytest.approx(2 * r["moments"]["n_l_0"])
        assert r["double"]["neighbor_mm_0"] == pytest.approx(
            r["moments"]["neighbor_mm_0"] / np.cbrt(2)
        )
        assert r["double"]["change"] < r["raw_double"]["change"]
