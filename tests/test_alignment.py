"""Physical orientations, importance sampling, saved MBS runs and the sensitivity report."""

import csv
import io
import json
from dataclasses import replace
from zipfile import ZipFile

import numpy as np
import pytest

from cirrus import alignment
from cirrus import habits as h
from cirrus.lidar import beam, bundle, mesh_for, section, target
from cirrus.mbs import TRACE_DEPTHS, sample
from cirrus.scatter import reference
from cirrus.transport import analyse
from cirrus.web import params, response
from scripts.factors import BASE, eligible_fraction, probability, shaped

HORIZONTAL = replace(BASE, cloud="horizontal")


@pytest.mark.parametrize(
    "query", ["aligned=-0.1", "sigma=0", "sigma=nan", "aligned=1.01", "sigma=5.1", "cloud=other"]
)
def test_bad_options(query):
    with pytest.raises(ValueError):
        params(query)


def test_physical_cloud_and_mesh():
    shot = replace(HORIZONTAL, aligned=1)
    assert params("cloud=horizontal&case=verify2&seed=650716&aligned=1&sigma=0.5")[0] == shot
    meta, rows, r = section(shot)
    _, old, original = section(BASE)
    mask = alignment.eligible(rows["kind"], rows["d_um"])
    assert meta["aligned_plates"] == meta["eligible_plates"] == mask.sum() > 0
    assert np.array_equal(rows["aligned_plate"], mask)
    assert np.all(rows["axis_tilt_deg"][mask] < 3)
    assert np.array_equal(r[~mask], original[~mask])
    assert np.array_equal(rows["id"], old["id"])
    assert np.array_equal(r, section(replace(shot, device="caliop", tilt=6))[2])
    j = np.flatnonzero(mask)[0]
    assert not np.allclose(mesh_for(shot, j), mesh_for(BASE, j))
    assert np.allclose(mesh_for(shot, j) @ r[j], mesh_for(BASE, j) @ original[j])
    assert np.array_equal(original, section(BASE)[2])
    with ZipFile(io.BytesIO(bundle(shot, j))) as z:
        exported = list(csv.DictReader(io.StringIO(z.read("patch.csv").decode())))
        assert exported[j]["aligned_plate"] == "True"
        assert "body_to_cloud_33" in z.read("representatives.csv").decode().splitlines()[0]
        pose = json.loads(z.read("frames.json"))[str(rows["id"][j])]
        assert np.allclose(pose["body_to_cloud"], r[j])


def test_nested_populations():
    small = sample(HORIZONTAL, "beam")
    large = sample(replace(HORIZONTAL, aligned=1), "beam")
    mask = small.rows["aligned_plate"]
    assert mask.sum() > 0
    assert np.array_equal(small.poses[mask], large.poses[mask])
    assert np.array_equal(small.poses, sample(replace(HORIZONTAL, tilt=0), "beam").poses)
    assert np.allclose(np.linalg.det(large.poses), 1.0)
    assert np.array_equal(
        alignment.eligible(np.array([2, 2, 2, 2, 3]), np.array([99, 100, 3000, 3001, 200])),
        [False, True, True, False, False],
    )


@pytest.mark.parametrize("sampling", ["uniform", "orientation", "guided"])
def test_zero_fraction_preserves_original(sampling):
    a = sample(BASE, "beam", sampling=sampling)
    b = sample(replace(HORIZONTAL, aligned=0), "beam", sampling=sampling)
    assert a.geometry_hash() == b.geometry_hash()
    assert np.array_equal(a.rows["weight"], b.rows["weight"])
    assert not b.rows["aligned_plate"].any()


@pytest.mark.parametrize("angle,sigma", [(0, 0.05), (0, 0.5), (3, 0.5), (3, 2), (10, 5)])
def test_weighted_normal_moments(angle, sigma):
    n = 60000
    shot = replace(HORIZONTAL, sigma=sigma, tilt=angle)
    source = -np.broadcast_to(beam(shot)["axis"], (n, 3))
    r, w, _, _ = alignment.aligned_draw(
        shot, np.full(n, 280.0), source, np.random.default_rng(333), True
    )
    unit = np.tan(np.deg2rad(sigma))
    slope = r[:, :2, 2] / r[:, 2:, 2] / unit
    assert np.isfinite(w).all() and w.max() <= 2 + 1.0e-10
    assert np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3))
    assert abs(w.mean() - 1) < 0.022
    assert np.max(abs(np.mean(w[:, None] * slope, axis=0))) < 0.03
    assert np.max(abs(np.mean(w[:, None] * slope**2, axis=0) - 1)) < 0.045
    # Probability of falling inside the unit disc of a standard 2D Gaussian.
    assert abs(np.mean(w * (np.sum(slope * slope, axis=1) < 1)) - (1 - np.exp(-0.5))) < 0.012


def test_guided_mixture():
    s = sample(HORIZONTAL, "beam", sampling="guided")
    row = s.rows
    m = alignment.eligible(row["kind"], row["d_um"])
    a = row["aligned_plate"]
    assert (a <= m).all()
    assert np.array_equal(a, row["proposal"] >= 3)
    assert np.all(row["alignment_weight"][a] == 0.2)
    assert np.all(row["alignment_weight"][m & ~a] == 1.8)
    assert np.all(row["alignment_weight"][~m] == 1)
    recovered = row["weight"] * row["relative_fluence"]
    assert np.isfinite(recovered).all()
    assert np.allclose(
        row["weight"],
        beam(HORIZONTAL)["expected"]
        / len(a)
        * row["size_weight"]
        * row["radial_weight"]
        * row["orientation_weight"]
        * row["alignment_weight"],
    )
    src = np.column_stack([row["source_body_" + axis] for axis in "xyz"])
    assert np.allclose(
        np.einsum("nij,nj->ni", s.poses, src), -np.column_stack([row["k" + k] for k in "xyz"])
    )


def test_shape_contrast_and_psd():
    pop = target(BASE.case).pop
    plate = shaped(h.PLATE)
    col = shaped(h.COLUMN)
    for k in ("d_um", "weight", "u_m", "v_m", "s_m"):
        assert np.array_equal(plate.rows[k], col.rows[k])
    assert np.array_equal(col.poses, plate.poses)
    assert np.array_equal(col.rows["r"], shaped(h.HOLLOW).rows["r"])
    assert np.all(col.rows["q"] == 0)
    p = probability(pop, plate.rows["d_um"])
    assert abs(np.mean(p * plate.rows["size_weight"]) - eligible_fraction(pop)) < 0.001


def test_saved_mixtures_and_report(monkeypatch):
    # Read the archived matrices even on machines with a different native build.
    monkeypatch.setenv("MBS_FAST_BIN", "/missing/mbs_po")
    report = json.loads(response("/factors.json", "")[1])
    csvrows = list(csv.DictReader(io.StringIO(response("/factors.csv", "")[1].decode())))
    assert len(csvrows) == sum(len(v) for v in report.values() if isinstance(v, list))
    assert [r["depth"] for r in report["depth"]] == list(TRACE_DEPTHS)
    assert report["density"][-1]["ratio"] == pytest.approx(2)
    assert report["density"][-1]["delta_diff"] == pytest.approx(0)
    for x in report["direct"]:
        shot = replace(HORIZONTAL, tilt=x["tilt"])
        s = sample(shot, "beam", mode="fast", sampling="guided")
        result, _ = analyse(s, *reference(s, 8))
        assert result["photons_range"][0] == pytest.approx(x["photons"])
        assert result["aligned_plates"]["share"] == pytest.approx(x["plate_share"])
        assert reference(s, 6) is None
        assert (
            reference(sample(replace(shot, sigma=0.8), "beam", mode="fast", sampling="guided"), 8)
            is None
        )
        orient = [
            row
            for row in report["orientation"]
            if row["tilt"] == x["tilt"] and row["depth"] == 8 and row["sigma"] == 0.5
        ]
        start, _, middle, end = orient
        for key in ("co", "cross", "photons"):
            assert middle[key] == pytest.approx(0.90 * start[key] + 0.10 * end[key])
        assert middle["delta"] == pytest.approx(middle["cross"] / middle["co"])
        assert abs(middle["photons"] - x["photons"]) < 3 * x["photons"] * x["rse"]
