"""Wind field, particle trajectories and matching the precomputed MBS cone."""

import csv
import io
import json
from dataclasses import replace
from zipfile import ZipFile

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cirrus import rotation, turbulence
from cirrus.lidar import ROOT, Shot, cloud_box, cloud_patch, section
from cirrus.mbs import identity, sample
from cirrus.scatter import EXAMPLE_SHOT, FLOW_DIR, FLOW_SHOTS, TRANSFER_SHOTS, reference
from cirrus.transport import analyse, export_zip, plate_cone
from cirrus.web import params

WIND = replace(EXAMPLE_SHOT, cloud="dynamic", epsilon=1e-4)


@pytest.mark.parametrize(
    "query",
    [
        "epsilon=nan",
        "epsilon=1e-9",
        "epsilon=0.1",
        "flow_seed=-1",
        "flow_seed=1.1",
        "flow_seed=2147483648",
    ],
)
def test_wind_limits(query):
    with pytest.raises(ValueError):
        params("cloud=dynamic&" + query)


def test_wind_input():
    with pytest.raises(ValueError):
        params("epsilon=1e-5")
    assert params("cloud=dynamic&epsilon=1e-5&flow_seed=11")[0] == Shot(
        cloud="dynamic", epsilon=1e-5, flow_seed=11
    )


def test_field_normalization_gradient_and_drag():
    air = cloud_box(WIND).pop.air
    nu = air.viscosity / air.density
    k, amp, _, _ = turbulence.modes(air, WIND.epsilon, 4)
    assert np.allclose((k * amp).sum(axis=1), 0, atol=1e-14)
    dissipation = 0.5 * nu * ((k * k).sum(axis=1) @ (amp * amp).sum(axis=1))
    assert dissipation == pytest.approx(WIND.epsilon, rel=1e-12)
    dx = 1e-7
    xyz = np.vstack([np.zeros(3), np.eye(3) * dx, -np.eye(3) * dx])
    speed = np.full(len(xyz), 0.37)
    flow = turbulence.Flow(air, WIND.epsilon, 4, xyz, speed, np.full(len(xyz), 320e-6))
    t = 0.037
    val = flow.evaluate(t)
    grad = val[0, 6:].reshape(3, 3)
    assert abs(np.trace(grad)) < 1e-13
    assert np.allclose(grad, (val[1:4, :3] - val[4:, :3]).T / (2 * dx), atol=1e-8)
    # Along the unperturbed settling path, dv/dt = -(v-u+W e_z)/tau.
    dt = 1e-7
    change = (flow.evaluate(t + dt) - flow.evaluate(t - dt)) / (2 * dt)
    slip = val[:, 3:6].copy()
    slip[:, 2] += speed
    tau = np.column_stack([flow.tau, flow.tau, flow.vertical_tau])
    assert np.allclose(change[:, :3] + change[:, 3:6], -slip / tau, atol=2e-9)


def test_wind_rotation_step_and_paired_seeds():
    air = cloud_box(WIND).pop.air
    _, center, _, _, xyz, initial = cloud_patch(WIND)
    _, r, poses = section(WIND)
    _, other, moved = section(replace(WIND, flow_seed=1))
    for k in ("id", "kind", "d_um", "initial_tilt_deg"):
        assert np.array_equal(other[k], r[k])
    assert not np.allclose(poses, moved)
    assert np.array_equal(poses[~r["rotating"]], initial[~r["rotating"]])
    assert np.array_equal(poses, section(replace(WIND, tilt=0, scan=3))[2])
    quiet = replace(WIND, epsilon=0, rotation_s=0.02)
    assert np.array_equal(section(quiet)[2], section(replace(quiet, flow_seed=3))[2])
    finer, _, _ = rotation.evolve(
        air, r, initial, WIND.rotation_s, 0, epsilon=WIND.epsilon, xyz=xyz - center, step=0.00005
    )
    diff = Rotation.from_matrix(finer @ poses.transpose(0, 2, 1)).magnitude()
    assert np.max(np.rad2deg(diff)) < 0.004
    assert np.all(r["slip_m_s"][r["rotating"]] > 0)


def test_archive_matches_wind_series():
    with (FLOW_DIR / "experiments.csv").open() as f:
        rows = list(csv.DictReader(f))
    keyed = {(float(r["tilt_deg"]), float(r["epsilon"]), int(r["flow_seed"])): r for r in rows}
    assert len(keyed) == len(rows) == 122
    assert len(set(FLOW_SHOTS.values())) == 120
    for shot, name in FLOW_SHOTS.items():
        row = keyed[shot.pointing, shot.epsilon, shot.flow_seed]
        base = TRANSFER_SHOTS[replace(shot, epsilon=0, flow_seed=0)]
        with np.load(FLOW_DIR / (name + ".npz")) as patch:
            assert str(patch["base_hash"]) == identity(ROOT / "results/transfer" / (base + ".npz"))
            meta = json.loads(str(patch["meta"]))
            assert Shot(**meta["shot"]) == shot
            assert meta["geometry_sha256"] == row["geometry"]
            ids = patch["ids"]
            assert np.all(np.diff(ids) > 0) and 0 <= ids[0] <= ids[-1] < int(row["size"])
            assert patch["matrix"].shape == (len(ids), 2, 4, 4)


@pytest.mark.parametrize("angle", [0, 3])
def test_precomputed_cone_export(offline_path, angle):
    shot = replace(WIND, tilt=angle)
    s = sample(shot, "beam", mode="fast", sampling="guided")
    meta, y = reference(s, 12)
    result, _ = analyse(s, meta, y)
    assert result["meta"]["shot"]["epsilon"] == shot.epsilon
    assert "turbulence" in result["beam"]
    with ZipFile(io.BytesIO(export_zip(s, meta, y))) as data:
        assert "TURBULENCE.md" in data.namelist()
        if angle:
            assert "plate_cone" not in result and "plate_cone.csv" not in data.namelist()
            return
        c = result["plate_cone"]
        assert plate_cone(s, dict(meta, executable_sha256="changed")) is None
        assert plate_cone(s, dict(meta, depth=8)) is None
        assert plate_cone(replace(s, shot=replace(shot, scan=1)), meta) is None
        bins = list(csv.DictReader(io.StringIO(data.read("plate_cone.csv").decode())))
        assert len(bins) == 501
        assert float(bins[0]["deviation_deg"]) == 0 and float(bins[-1]["deviation_deg"]) == 2
        assert sum(float(v["contribution_photons"]) for v in bins) == pytest.approx(
            c["angular"], rel=1e-12
        )
        assert float(bins[0]["profile_m11_photons"]) * c["cone_probability"] == pytest.approx(
            c["flat"]
        )
        assert c["angular"] == pytest.approx(0.648889, rel=1e-5)


@pytest.fixture
def offline_path(monkeypatch):
    monkeypatch.setenv("MBS_FAST_BIN", "/nonexistent/mbs_po")


def test_all_angular_grids():
    data = json.loads((FLOW_DIR / "cone.json").read_text())
    weights = np.array(data["bin_probability"])
    assert np.all(weights >= -1e-15) and 0.99999 < weights.sum() <= 1
    assert len(data["cases"]) == 6 and data["nphi"] == 36
    for c in data["cases"]:
        assert weights @ c["profile"] == pytest.approx(c["angular"], rel=1e-12)
        assert c["coarse"] == pytest.approx(c["angular"], rel=0.001)
        assert c["half_phi"] == pytest.approx(c["angular"], rel=0.01)
