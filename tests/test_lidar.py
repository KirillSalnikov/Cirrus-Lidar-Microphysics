"""Geometry, targeting, plane-wave assumptions and the hand-off to MBS-fast."""

import json
from dataclasses import replace
from io import BytesIO, StringIO
from zipfile import ZipFile

import numpy as np
import pytest
from scipy.integrate import quad

from cirrus.air import RHO_ICE
from cirrus.lidar import (
    DEVICES,
    EARTH_M,
    N_MACRO,
    Shot,
    beam,
    bundle,
    frame,
    illumination,
    mesh_for,
    patch,
    representatives,
    section,
    target,
)
from cirrus.web import params, response


@pytest.mark.parametrize(
    "device,channel",
    [(name, i) for name, inst in DEVICES.items() for i in range(len(inst["channels"]))],
)
def test_angular_convention(device, channel):
    s = Shot(device=device, channel=channel)
    b = beam(s)
    r = b["radius_m"]
    distance = b["range_m"]
    assert 2 * np.arctan(r / distance) == pytest.approx(s.angle * 1e-6)
    assert np.abs(np.linalg.det(frame(b)) - 1) < 1e-13
    np.testing.assert_allclose(frame(b) @ frame(b).T, np.eye(3), atol=1e-14)
    # From the target, trace backwards along the local axis to the satellite.
    observer = np.array([0, 0, EARTH_M + target(s.case).pop.air.z]) - distance * frame(b)[-1]
    assert np.linalg.norm(observer) == pytest.approx(EARTH_M + s.altitude * 1000, rel=1e-12)
    volume = quad(lambda z: np.pi * (r * (1 + z / distance)) ** 2, -s.length / 2, s.length / 2)[0]
    assert b["volume_m3"] == pytest.approx(volume, rel=1.0e-12)
    assert b["expected"] == pytest.approx(volume * target(s.case).pop.n)
    w = b["gaussian_w_m"]

    def flux(x):
        return 2 * np.pi * x * np.exp(-2 * (x / w) ** 2)

    fraction = quad(flux, 0, r)[0] / quad(flux, 0, w * 10)[0]
    assert fraction == pytest.approx(b["energy_fraction"])
    if b["axis_fluence_J_m2_range"]:
        assert quad(flux, 0, 10 * w)[0] * b["axis_fluence_J_m2_range"][0] * 1.0e3 == pytest.approx(
            s.laser["energy_mJ_range"][0]
        )
    assert b["edge_phase_rad"] > 0.1
    sample = representatives(s, b)
    assert np.all(sample["in_core"])
    assert sample["weight"].sum() == pytest.approx(b["expected"])
    assert len(sample["weight"]) == N_MACRO
    assert np.mean((sample["radial_m"] / r) ** 2) == pytest.approx(0.5, abs=0.012)
    assert np.mean(sample["relative_fluence"]) == pytest.approx(
        fraction * w**2 / (2 * r * r), abs=0.01
    )


def test_separate_detector_and_laser():
    s = Shot(device="caliop", channel=1, divergence=140)
    b = beam(s)
    assert b["radius_m"] > b["fov_radius_m"]
    r = b["radius_m"]
    p = np.array([[0.99 * r, 0, 0], [1.2 * r, 0, 0], [0, 0, 8], [0, 0, 0]])
    row = illumination(b, p, np.array([100, 100, 100, 100]) * 1e-6)
    assert row["in_core"].tolist() == [True, False, False, True]
    assert row["in_fov"].tolist() == [False, False, False, True]
    assert row["relative_fluence"][-1] == 1 and row["relative_fluence"][1] > 0
    assert 0 < b["expected_in_fov"] < b["expected"]


def test_plane_wave_error():
    b = beam(Shot())
    p = np.array([[b["radius_m"], 0, 0]] * 3)
    d = np.array([44e-6, 0.01, 1.0])
    row = illumination(b, p, d)
    assert row["plane_ok"].tolist() == [True, True, False]
    assert row["axial_tilt_phase_rad"][0] > row["phase_rad"][0]
    for sign in (-1, 1):
        next_row = illumination(b, p + sign * d[:, None] * np.ones((3, 3)) / (2 * np.sqrt(3)), d)
        delta = np.abs(np.sqrt(next_row["relative_fluence"] / row["relative_fluence"]) - 1)
        assert np.all(delta <= row["amplitude_bound"])
    assert row["phase_rad"][0] == pytest.approx(1.116e-8, rel=0.01, abs=0)


@pytest.mark.parametrize("case", ["verify6", "verify2"])
def test_sample_tracks_original_box(case):
    s = Shot(case=case, u=0, v=0)
    meta, rows, rotation = section(s)
    assert meta["count"] == meta["in_core"] > 20
    assert np.all(rows["plane_ok"])
    _, _, ids, _, p, _ = patch(case, s.seed)
    shape, pos = target(case).lookup(int(ids[0]))
    assert np.array_equal(pos, p[0])
    assert shape[0] == rows["kind"][0]
    assert shape[1] == pytest.approx(rows["d_um"][0] * 1e-6)
    other, side, r = section(replace(s, u=1))
    assert 0 < other["in_core"] < meta["count"]
    assert np.array_equal(rows["id"], side["id"])
    assert np.array_equal(r, rotation)
    assert section(replace(s, u=1.5))[0]["in_core"] == 0
    assert section(replace(s, seed=43))[0]["center_m"] != meta["center_m"]


def test_export_particle_frame():
    s = Shot(u=1, v=0)
    meta, rows, _ = section(s)
    i = np.flatnonzero(rows["in_core"])[0]
    ident = str(rows["id"][i])
    with ZipFile(BytesIO(bundle(s, int(i)))) as z:
        assert z.testzip() is None
        info = json.loads(z.read("beam.json"))
        assert info["wavelength_um"] == pytest.approx(0.355)
        assert info["selected_id"] == int(ident)
        assert len([n for n in z.namelist() if n.endswith(".dat")]) == meta["in_core"]
        assert len(z.read("representatives.csv").splitlines()) == N_MACRO + 1
        matrix = np.array(json.loads(z.read("frames.json"))[ident]["cloud_to_mbs"])
        incoming = [rows[a][i] for a in ("kx", "ky", "kz")]
        np.testing.assert_allclose(matrix @ incoming, [0.0, 0.0, -1.0], atol=1.0e-13)
        dat = z.read("particles/" + ident + ".dat").decode().strip().split("\n\n")
        tri = np.array([np.loadtxt(StringIO(face)) for face in dat[1:]])
        assert tri.shape[1:] == (3, 3) and len(tri) < 256
        np.testing.assert_allclose(tri @ matrix, mesh_for(s, i), atol=1.0e-10)
        vol = np.einsum("ij,ij->", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6
        assert vol * 1.0e-18 * RHO_ICE == pytest.approx(rows["mass_kg"][i], rel=1.0e-10, abs=0.0)


def test_web_data():
    assert "text/html" in response("/", "")[0]
    assert json.loads(response("/api/catalog", "")[1])["devices"] == DEVICES
    info = json.loads(response("/api/scene", "device=atlas&length=1")[1])
    blob = response("/api/points", "device=atlas&length=1")[1]
    xyz = np.frombuffer(blob, "<f4").reshape(-1, 6)
    assert np.hypot(*xyz[:, :2].T).max() <= info["beam"]["radius_m"] * 1.00001
    vertices = np.frombuffer(response("/api/meshes", "device=atlas&length=1")[1], "<f4")
    n = 0
    for _ in range(info["patch"]["count"]):
        n += int(vertices[n]) * 9 + 1
    assert n == len(vertices)
    with pytest.raises(FileNotFoundError):
        response("/../data/observations.json", "")


@pytest.mark.parametrize(
    "query",
    [
        "device=fake",
        "length=nan",
        "case=other",
        "channel=-1",
        "u=2.1",
        "tilt=80",
        "divergence=0",
        "orbit=inf",
        "seed=-5",
        "i=-1",
        "other=42",
    ],
)
def test_invalid_parameters(query):
    with pytest.raises(ValueError):
        params(query)
