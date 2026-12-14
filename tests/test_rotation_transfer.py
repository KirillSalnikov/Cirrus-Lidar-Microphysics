"""Attitude integration, independent attenuation/transport and UI exports."""

import csv
import io
import json
from dataclasses import replace
from zipfile import ZipFile

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cirrus import multiple, rotation
from cirrus.habits import COLUMN, PLATE
from cirrus.lidar import bundle, cloud_box, cloud_patch, section
from cirrus.matrix_cache import MatrixCache
from cirrus.mbs import sample
from cirrus.scatter import EXAMPLE_SHOT, TRANSFER_SHOTS, reference
from cirrus.transport import analyse, export_zip
from cirrus.web import params, response

SPIN = replace(EXAMPLE_SHOT, cloud="dynamic")


@pytest.mark.parametrize("value", ["rotation_s=-1", "rotation_s=2.1", "shear=nan", "shear=11"])
def test_input_limits(value):
    with pytest.raises(ValueError):
        params("cloud=dynamic&" + value)


def test_rotational_coefficients():
    # Analytic sphere and infinitely thin disk limits.
    assert rotation.resistance(1.0, 1.0, 1.0) == pytest.approx(8 * np.pi)
    assert rotation.resistance(1.0, 1.0, 1e-8) == pytest.approx(32 / 3)
    assert rotation.restoring(1 / 3, 3) == pytest.approx(0.681)
    assert rotation.restoring(3, 3) == pytest.approx(-0.244)
    n = Rotation.random(12, random_state=10).as_matrix()[:, :, 2]
    args = (np.ones(12), np.ones(12), np.linspace(-1, 1, 12), 2)
    torque = rotation.torques(n, *args)
    assert np.allclose((torque * n).sum(axis=1), 0)
    assert np.allclose(torque, rotation.torques(-n, *args))


def test_turning_rest_and_energy():
    _, p, initial = section(EXAMPLE_SHOT)
    t0 = section(replace(SPIN, rotation_s=0))[2]
    assert np.array_equal(t0, initial)
    meta, r, out = section(SPIN)
    assert np.array_equal(out[~r["rotating"]], initial[~r["rotating"]])
    assert np.allclose(out.transpose(0, 2, 1) @ out, np.eye(3), atol=2e-12)
    assert np.allclose(np.linalg.det(out), 1)
    assert meta["aligned_plates"] == 9 and meta["eligible_plates"] == 13
    assert np.array_equal(p["id"], r["id"])
    plate = (p["kind"] == PLATE) & r["rotating"]
    column = (p["kind"] == COLUMN) & r["rotating"]
    assert plate.any() and column.any()
    assert np.all(r["axis_tilt_deg"][plate] < p["axis_tilt_deg"][plate])
    assert np.all(r["axis_tilt_deg"][column] > p["axis_tilt_deg"][column])
    # Energy must not increase in still air.
    de = r["inertia_kg_m2"] * r["angular_speed_rad_s"] ** 2 - r["restoring_Nm"] * (
        out[:, 2, 2] ** 2 - initial[:, 2, 2] ** 2
    )
    assert (de <= 1e-28).all()
    assert np.array_equal(out, section(replace(SPIN, scan=3, tilt=6))[2])
    assert not np.allclose(out, section(replace(SPIN, shear=3))[2])
    assert np.array_equal(cloud_patch(SPIN)[-1], initial)


def test_rotation_step_and_re_domain():
    _, p, initial = section(EXAMPLE_SHOT)
    air = cloud_box(EXAMPLE_SHOT).pop.air
    finer, _, _ = rotation.evolve(air, p, initial, 0.25, 0, step=0.00005)
    out = section(SPIN)[2]
    diff = Rotation.from_matrix(finer @ out.transpose(0, 2, 1)).magnitude()
    assert np.max(np.rad2deg(diff)) < 0.003
    fast = dict(p, fall_m_s=np.full(len(p["id"]), 500.0))
    static, r, _ = rotation.evolve(air, fast, initial, 0.25, 0)
    assert not r["rotating"].any()
    assert np.array_equal(static, initial)


def test_dynamic_importance_and_cache(tmp_path):
    a = sample(EXAMPLE_SHOT, "beam", mode="fast", count=300, sampling="guided")
    b = sample(replace(SPIN, rotation_s=0.01), "beam", mode="fast", count=300, sampling="guided")
    c = sample(replace(SPIN, rotation_s=0.02), "beam", mode="fast", count=300, sampling="guided")
    assert np.array_equal(a.rows["weight"], b.rows["weight"])
    assert np.array_equal(a.rows["source_body_x"], b.rows["initial_source_body_x"])
    assert b.geometry_hash() != a.geometry_hash()
    meta = {"args": [], "mode": "fast", "worker_sha256": "a", "executable_sha256": "b"}
    values = np.tile(np.eye(4), (300, 2, 1, 1))
    MatrixCache(tmp_path, b, meta).store(values)
    empty = np.full_like(values, np.nan)
    MatrixCache(tmp_path, c, meta).fill(empty)
    changed = (b.poses[:300] != c.poses[:300]).any(axis=(1, 2))
    assert 0 < changed.sum() < 300
    assert np.isnan(empty[changed]).all()
    assert np.array_equal(empty[~changed], values[~changed])


def test_time_history_matches_particle_and_export():
    _, r, _ = section(SPIN)
    with ZipFile(io.BytesIO(bundle(SPIN))) as z:
        a = json.loads(z.read("rotation.json"))
        assert a["ids"] == r["id"][r["rotating"]].tolist()
        assert a["history"][-1]["time_s"] == pytest.approx(0.25)
        assert np.allclose(a["history"][-1]["tilt_deg"], r["axis_tilt_deg"][r["rotating"]])
        assert all(
            k in z.read("patch.csv").decode().splitlines()[0]
            for k in ["angular_speed_rad_s", "initial_tilt_deg"]
        )


def test_orders_large_aperture_exact_and_truncation():
    x = np.array([0.0, 0.002, 0.1, 1.0, 3.0, 15.0])
    w, tail = multiple.weights(x, x, np.ones_like(x), np.full_like(x, 1e9), np.ones((11, 4)))
    assert np.allclose(w[:, 0], np.exp(-2 * x))
    assert np.allclose(w[:, 1], np.exp(-2 * x) * x)
    assert np.allclose(w[:, 2], np.exp(-2 * x) * x * x / 2)
    assert np.allclose(w.sum(axis=1) + tail, np.exp(-x), atol=1e-15)
    assert w[0, 1:].sum() == 0
    assert tail[-1] > w[-1].sum()


def test_interparticle_can_enter_or_leave_receiver():
    r = np.array([0.0, 1.0, 2.0, 1.05, 0.0])
    fov = np.ones_like(r)
    path = np.array([1.0, 1.0, 1.0, 1.0, 2.0])
    trans = multiple.acceptance(r, fov, path, np.array([1.0]))
    assert (
        trans[0] == 1
        and trans[1] == pytest.approx(1 / 3)
        and trans[2] == 0
        and 0 < trans[3] < 1
        and trans[4] == 0
    )
    w, _ = multiple.weights(path, path, r, fov, np.array([[1.0]]))
    assert w[3, 0] == 0 and w[3, 1] > 0 and w[4, 0] > 0 and w[4, 1] == 0


def test_order_export(monkeypatch):
    monkeypatch.setenv("MBS_FAST_BIN", "/missing/mbs_po")
    s = sample(EXAMPLE_SHOT, "beam", count=1000, mode="fast", sampling="guided")
    m, y = reference(s, 12)
    with ZipFile(io.BytesIO(export_zip(s, m, y))) as z:
        result = json.loads(z.read("result.json"))
        orders = list(csv.DictReader(io.StringIO(z.read("orders.csv").decode())))
        assert len(orders) == 12
        assert float(orders[0]["received_fraction"]) == pytest.approx(
            result["segment_single_scattering"]["received_fraction"], rel=1e-12, abs=0
        )
        assert "co_multiple" in z.read("backscatter.csv").decode().splitlines()[0]
    patch = sample(SPIN, "crystal", 0)
    assert "multiple_scattering" not in analyse(patch, {}, np.tile(np.eye(4), (1, 181, 1, 1)))[0]


def test_transfer_saved_profiles_and_photons(monkeypatch):
    monkeypatch.setenv("MBS_FAST_BIN", "/missing/mbs_po")
    table = {
        r["scenario"]: r
        for r in csv.DictReader(io.StringIO(response("/transfer.csv", "")[1].decode()))
    }
    for shot, name in TRANSFER_SHOTS.items():
        s = sample(shot, "beam", mode="fast", sampling="guided")
        result, r = analyse(s, *reference(s, 12))
        m = result["multiple_scattering"]
        assert m["interparticle_scattering"] and not m["wide_angle"]
        assert m["photons_range"][0] == pytest.approx(float(table[name]["total"]))
        assert sum(o["share"] for o in m["orders"]) == pytest.approx(1.0)
        assert m["orders"][0]["photons_range"] == pytest.approx(
            result["segment_single_scattering"]["photons_range"]
        )
        assert m["received_fraction"] == pytest.approx(
            sum(o["received_fraction"] for o in m["orders"]), rel=1e-12, abs=0
        )
        assert m["extra_fraction"] == pytest.approx(
            np.sum(m["extra_range_fractions"]), rel=1e-12, abs=0
        )
        assert m["extra_fraction"] == pytest.approx(
            np.sum(r["co_multiple"] + r["cross_multiple"]), rel=1e-12, abs=0
        )
        assert m["gain"] > 1 and m["received_fraction"] <= result["received_fraction"]
