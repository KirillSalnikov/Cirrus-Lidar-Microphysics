"""Cross-track geometry, exact spatial cubes, and convergence based on whole observations."""

import csv
import io
import json
from dataclasses import replace

import numpy as np
import pytest

from cirrus.lidar import EARTH_M, Shot, beam, frame, illumination, section, target
from cirrus.mbs import sample
from cirrus.scatter import reference
from cirrus.transport import analyse
from cirrus.web import params, response
from scripts.regions import BASE, bootstrap, compare_pairs, cubes, metrics, regions


@pytest.mark.parametrize(
    "along,scan", [(0, 0), (3, 0), (0, 5), (3, 5), (3, -5), (10, 10), (10, -10)]
)
def test_beam_scan(along, scan):
    shot = replace(BASE, tilt=along, scan=scan)
    b = beam(shot)
    r = frame(b)
    assert np.linalg.det(r) == pytest.approx(1)
    np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1.0e-14)
    rc = EARTH_M + target(shot.case).pop.air.z
    rs = EARTH_M + shot.altitude * 1000
    sat = np.array([0.0, 0.0, rc]) - b["range_m"] * r[2]
    assert np.linalg.norm(sat) == pytest.approx(rs)
    assert np.cos(np.radians(b["off_nadir_deg"])) == pytest.approx(
        np.cos(np.radians(along)) * np.cos(np.radians(scan))
    )
    assert np.cos(np.radians(b["off_nadir_deg"])) == pytest.approx(-np.dot(sat, r[2]) / rs)
    assert b["cross_track_m"] == pytest.approx(
        rc * np.arcsin(b["range_m"] * np.sin(np.radians(scan)) / rc)
    )
    point = illumination(b, np.zeros((1, 3)), np.array([0.0001]))
    assert np.allclose([point[key][0] for key in ("kx", "ky", "kz")], b["axis"])
    assert np.sign(r[2, 1]) == np.sign(scan)
    rev = beam(replace(shot, scan=-scan))
    assert b["range_m"] == rev["range_m"]
    assert b["cross_track_m"] == -rev["cross_track_m"]


@pytest.mark.parametrize("value", ["nan", "-10.01", "10.001", "inf"])
def test_scan_bounds(value):
    with pytest.raises(ValueError):
        params("scan=" + value)


def test_scan_is_independent_of_tilt_and_divergence():
    s, i = params("scan=-0.001&tilt=3&divergence=36&i=1")
    assert s == Shot(scan=-0.001, tilt=3, divergence=36) and i == 1
    metadata = json.loads(response("/api/scene", "scan=5&tilt=3")[1])
    assert metadata["beam"]["scan_deg"] == 5
    assert metadata["beam"]["off_nadir_deg"] > 5
    assert metadata["shot"]["scan"] == 5
    initial = sample(Shot(), "patch")
    changed = sample(Shot(scan=5), "patch")
    assert np.array_equal(initial.poses, changed.poses)
    assert np.array_equal(initial.rows["id"], changed.rows["id"])
    assert not np.array_equal(initial.rows["ky"], changed.rows["ky"])
    assert initial.geometry_hash() != changed.geometry_hash()
    assert reference(changed, 8) is None


def test_pooled_two_angle_geometry_matches_patch():
    seeds = regions(2)
    batch, meta = cubes(seeds, 3, scan=5)
    assert batch.intervals == 1
    assert len(set(batch.rows["id"])) == len(batch.indices)
    assert np.all(batch.rows["weight"] == 1)
    offset = 0
    for seed, m in zip(seeds, meta, strict=True):
        shot = replace(BASE, seed=seed, tilt=3, scan=5)
        patch = sample(shot, "patch", mode="fast")
        assert len(patch.indices) == m["count"]
        for j in (0, m["count"] - 1):
            assert patch.geometry(j) == batch.geometry(offset + j)
        offset += m["count"]
    assert offset == len(batch.indices)


def test_region_statistics_and_pairing():
    rows = [
        {"seed": j, "tile": j, "count": 10, "co": a, "cross": b, "largest_particle": 1}
        for j, (a, b) in enumerate([(9, 1), (1, 1)])
    ]
    s = metrics(rows)
    assert s["beta"] == 6 and s["beta_se"] == 4
    assert s["delta"] == pytest.approx(0.2)
    assert s["delta_se"] == pytest.approx(0.16)
    assert s["max_particle_share"] == pytest.approx(1 / 12)
    assert metrics(rows[:1])["relative_se"] is None
    d = compare_pairs(rows, [dict(x, co=2 * x["co"], cross=2 * x["cross"]) for x in rows])
    assert d["relative_change"] == 1 and d["change_se"] == 0
    with pytest.raises(ValueError):
        compare_pairs(rows, rows[::-1])
    assert bootstrap(rows, 500)["beta_95"] == [2, 10]


def test_region_results():
    report = json.loads(response("/regions.json", "")[1])
    groups = report["groups"]
    for key in ("cubes12", "cubes10", "scan12", "beam12"):
        g = groups[key]
        rows = g["points"]
        assert len(rows) == len(g["stats"]) == (32 if key == "beam12" else 128)
        if key != "beam12":
            assert len({r["tile"] for r in rows}) == 128
            assert [r["seed"] for r in rows] == regions(128)
            r = max(rows, key=lambda a: a["co"] + a["cross"])
            m, values, _ = section(replace(BASE, seed=r["seed"], scan=r["scan"]))
            assert r["peak_id"] == values["id"][r["peak_idx"]]
            assert m["count"] == r["count"]
        assert g["stats"][-1] == pytest.approx(metrics(rows))
        assert g["stats"][-1]["relative_se"] == pytest.approx(metrics(rows[::-1])["relative_se"])
    assert len(list(csv.DictReader(io.StringIO(response("/regions.csv", "")[1].decode())))) == 384
    assert (
        len(list(csv.DictReader(io.StringIO(response("/convergence.csv", "")[1].decode())))) == 416
    )


def test_linear_beta_in_a_cube_and_beam():
    for scope in ("patch", "beam"):
        s = sample(replace(BASE, scan=5), scope, mode="fast", count=4 if scope == "beam" else 12000)
        n = len(s.indices)
        m = np.zeros((n, s.intervals + 1, 4, 4))
        m[:, :, 0, 0] = 2.0
        m[:, :, 0, 1] = 0.5
        result, _ = analyse(s, {}, m)
        assert result["beta_linear_m_sr"] == pytest.approx(
            1.25 * result["beta_unpolarized_m_sr"], abs=1.0e-20
        )
