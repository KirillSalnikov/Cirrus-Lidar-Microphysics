"""One physical sample through the CLI, browser API, archives and raw arrays."""

import base64
import csv
from dataclasses import asdict, replace
import io
import json
import threading
import time
from zipfile import ZipFile

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

from cirrus.parcel import ParcelConfig, calculate, bundle, main, json_bytes
from cirrus.parcel_flow import PeriodicFlow
from cirrus.parcel_web import ParcelJobs, Job, validate_work, crystal_mesh, EXAMPLES
from cirrus.web import response

FAST = ParcelConfig(grid=8, duration_s=0.03, width_m=0.09, frames=4, rhi_rms_pct=0.5)


def read_csv(z, name):
    return list(csv.DictReader(io.StringIO(z.read(name).decode())))


def verify_zip(blob):
    with ZipFile(io.BytesIO(blob)) as z:
        assert z.testzip() is None
        cfg = ParcelConfig.parse(json.loads(z.read("settings.json")))
        data = json.loads(z.read("parcel.json"))
        assert data["settings"] == asdict(cfg)
        traj = read_csv(z, "trajectories.csv")
        stats = read_csv(z, "summary.csv")
        assert len(stats) == len(data["frames"])
        assert len(traj) == sum(int(x["count"]) for x in stats)
        assert len(read_csv(z, "events.csv")) == len(data["events"])
        with np.load(io.BytesIO(z.read("fields.npz")), allow_pickle=False) as raw:
            time = raw["time_s"]
            x = raw["centers_m"]
            assert raw["air_m_s"].shape == (len(time), cfg.grid, cfg.grid, cfg.grid, 3)
            assert raw["counts"].shape == (len(time), cfg.grid, cfg.grid, cfg.grid)
            assert len(x) == cfg.grid and np.mean(x) == pytest.approx(0.0, abs=1e-14)
            voxels = {
                name: raw[name]
                for name in (
                    "rhi_pct",
                    "temperature_k",
                    "counts",
                    "scan_m_inv_sr_inv",
                    "vapor_kg_m3",
                    "air_m_s",
                )
            }
            for j, (t, f) in enumerate(zip(time, data["frames"], strict=True)):
                s = f["stats"]
                assert t == s["time_s"] == float(stats[j]["time_s"])
                assert np.sum(voxels["counts"][j]) == s["count"]
                assert np.isclose(voxels["rhi_pct"][j].mean(), s["mean_rhi_pct"])
                assert voxels["scan_m_inv_sr_inv"][j].mean() == pytest.approx(
                    s["beta_m_inv_sr_inv"], rel=2.0e-13
                )
                assert np.min(voxels["vapor_kg_m3"][j]) >= 0
                for name, field in [
                    ("rhi", "rhi_pct"),
                    ("temperature", "temperature_k"),
                    ("counts", "counts"),
                    ("scan", "scan_m_inv_sr_inv"),
                    ("wind", "air_m_s"),
                ]:
                    a, b, enc = f["maps"][name]
                    y = voxels[field][j]
                    if name == "wind":
                        y = y[..., 2]
                    if name == "scan":
                        y = y * 1e6
                    u = np.frombuffer(base64.b64decode(enc), dtype="<u2").reshape(y.shape)
                    np.testing.assert_allclose(
                        a + u.astype(float) * (b - a) / 65535,
                        y,
                        atol=1.0e-12 + (b - a) * 0.51 / 65535,
                        rtol=0.0,
                    )
                rows = [r for r in traj if float(r["time_s"]) == t]
                assert len(rows) == s["count"]
                if not rows:
                    assert s["mean_distance_mm"] is None
                    continue
                total = sum(float(r["mass_kg"]) for r in rows)
                assert total == pytest.approx(
                    s["ice_mg_m3"] * 1.0e-6 * cfg.width_m**3, abs=0, rel=1.0e-12
                )
                for key in [
                    "probe_co_m_inv_sr_inv",
                    "probe_cross_m_inv_sr_inv",
                    "atlid_co_photons",
                    "atlid_cross_photons",
                    "growth_kg_s",
                ]:
                    assert sum(float(r[key]) for r in rows) == pytest.approx(
                        s[key], rel=1.0e-11, abs=1.0e-30
                    )
                for r in rows:
                    lab = float(r["unwrapped_z_m"]) + t * data["meta"]["wind_m_s"]
                    assert lab == pytest.approx(float(r["lab_z_m"]))
                if len(rows) > 1:
                    xyz = (
                        np.array([[float(r[k + "_m"]) for k in "xyz"] for r in rows])
                        + 0.5 * cfg.width_m
                    )
                    dist, k = cKDTree(xyz, boxsize=cfg.width_m).query(xyz, k=2)
                    assert s["mean_distance_mm"] == pytest.approx(1e3 * dist[:, 1].mean())
                    np.testing.assert_allclose(
                        dist[:, 1], [float(r["distance_m"]) for r in rows], atol=1e-14
                    )
                    assert [rows[i]["id"] for i in k[:, 1]] == [r["nearest_id"] for r in rows]
                    assert min(float(r["gap_lower_m"]) for r in rows) >= 0
                else:
                    assert rows[0]["nearest_id"] == rows[0]["distance_m"] == ""
    return data


@pytest.mark.parametrize(
    "cfg",
    [
        FAST,
        replace(FAST, concentration_l=0.00001, calibrate=False),
        replace(FAST, frames=1, duration_s=0.0),
        replace(FAST, width_m=0.2, seed=2, concentration_l=0.1, calibrate=False),
    ],
)
def test_archive_reconstructs_budgets(cfg):
    files = {}
    data = calculate(cfg, files=files)
    blob = bundle(data, files)
    assert blob == bundle(data, files)
    assert verify_zip(blob) == json.loads(json_bytes(data))


@pytest.mark.parametrize("key", sorted(EXAMPLES))
def test_ready_examples(key):
    kind, blob = response("/api/parcel/" + key + ".zip", "")
    assert kind == "application/zip"
    data = verify_zip(blob)
    assert data["settings"] == asdict(ParcelConfig(case=key.removeprefix("example-")))
    assert data == json.loads(response("/api/parcel/" + key, "")[1])["result"]
    first = data["frames"][0]["particles"]
    v = first["id"][0]
    shape = json.loads(response("/api/parcel/shape/" + key + "/" + str(v), "")[1])
    faces = np.frombuffer(base64.b64decode(shape["triangles"][0]), dtype="<f4").reshape(-1, 3)
    assert pdist(faces).max() == pytest.approx(1.0, rel=1.0e-6)
    assert len(shape["triangles"]) == len(data["frames"])


def test_cli_repeatable_and_override(tmp_path):
    cfg = tmp_path / "settings.json"
    cfg.write_text(json.dumps(asdict(FAST)))
    for n in range(2):
        main(
            [
                "--settings",
                str(cfg),
                "--duration-s",
                "0.01",
                "--no-stick",
                "--out",
                str(tmp_path / f"run{n}"),
            ]
        )
    z = (tmp_path / "run0.zip").read_bytes()
    assert z == (tmp_path / "run1.zip").read_bytes()
    data = verify_zip(z)
    assert not data["settings"]["stick"] and data["frames"][-1]["stats"]["time_s"] == 0.01
    with pytest.raises(SystemExit):
        main(["--settings", str(cfg), "--grid", "0"])


def test_online_jobs_and_limits():
    jobs = ParcelJobs()
    for payload in [
        b"{]",
        b"[]",
        b"false",
        b"null",
        b'{"seed":null}',
        b'{"rhi_pct":NaN}',
        b'{"settings":1}',
    ]:
        with pytest.raises(ValueError):
            jobs.start(payload)
    for cfg in [
        replace(FAST, frames=301, grid=32),
        replace(FAST, width_m=0.4, growth="mesh"),
        replace(FAST, grid=64, duration_s=60.0),
    ]:
        with pytest.raises(ValueError):
            validate_work(cfg)
    payload = json_bytes(asdict(FAST))
    status = jobs.start(payload)
    key = status["id"]
    task = jobs.get(key)
    assert jobs.start(payload)["id"] == key
    start = time.monotonic()
    while task.state == "running" and time.monotonic() - start < 20:
        threading.Event().wait(0.02)
    assert task.state == "done", task.message
    result = json.loads(jobs.response("/api/parcel/" + key)[1])
    assert result["state"] == "done"
    assert verify_zip(jobs.response("/api/parcel/" + key + ".zip")[1]) == result["result"]
    selected = task.data["frames"][0]["particles"]["id"][0]
    assert crystal_mesh(task.data, selected)["id"] == selected
    for url in [
        "shape/not-a-key/1",
        "shape/../12",
        "shape/" + key + "/9999999999",
        "../settings.json",
        "unavailable",
    ]:
        with pytest.raises(FileNotFoundError):
            jobs.response("/api/parcel/" + url)
    cancelled = Job(FAST)
    cancelled.stop.set()
    cancelled.execute()
    assert cancelled.state == "cancelled" and cancelled.archive is None
    failed = Job(replace(FAST, rhi_pct=0.0))
    failed.execute()
    assert failed.state == "error" and failed.archive is None


def test_catalog_and_static_assets():
    cat = json.loads(response("/api/parcel", "")[1])
    assert cat["defaults"] == asdict(ParcelConfig())
    assert cat["flight"]["verify6"]["all"] == pytest.approx(27.75973697)
    for endpoint in ["/parcel", "/parcel.js", "/parcel_view.js", "/parcel_plots.js", "/parcel.css"]:
        kind, body = response(endpoint, "")
        assert kind.startswith("text/") and len(body) > 100


def test_field_velocity_agrees_with_particle_forcing():
    f = PeriodicFlow(0.2, 12, 0.006, 3e-5, 34)
    pts = (np.indices((12,) * 3).reshape((3, -1)).T + 0.5) * 0.2 / 12
    np.testing.assert_allclose(f.air_speed(pts, 1.3), f.centers(1.3).reshape((-1, 3)), atol=1.0e-14)


@pytest.mark.parametrize("cfg", [FAST, replace(FAST, concentration_l=1e-5, calibrate=False)])
def test_rescan_reuses_trajectories_and_matches_full_run(cfg, tmp_path):
    from cirrus.parcel_scan import rescan, source_settings

    files = {}
    data = calculate(cfg, files=files)
    path = tmp_path / "ref.zip"
    path.write_bytes(bundle(data, files))
    assert source_settings(path) == cfg
    for new in (replace(cfg, probe_x_mm=-19.0, probe_y_mm=7.0), replace(cfg, probe_mm=8.0)):
        recon = {}
        scan = rescan(new, path, recon)
        direct = {}
        rerun = calculate(new, files=direct)
        assert bundle(scan, recon) == bundle(rerun, direct)
        if cfg.probe_mm == new.probe_mm:
            assert files["fields.npz"] == recon["fields.npz"]
        with (
            np.load(io.BytesIO(files["fields.npz"])) as a,
            np.load(io.BytesIO(recon["fields.npz"])) as b,
        ):
            for k in a.files:
                if k != "scan_m_inv_sr_inv":
                    np.testing.assert_array_equal(a[k], b[k])
    with pytest.raises(ValueError, match="только радиус"):
        rescan(replace(cfg, cluster=0.0), path, {})
    flag = threading.Event()
    flag.set()
    with pytest.raises(InterruptedError):
        rescan(cfg, path, {}, cancel=flag)
    with pytest.raises(SystemExit):
        main(["--rescan", str(path), "--out", str(path)])
    main(["--rescan", str(path), "--probe-mm", "8", "--out", str(tmp_path / "test")])
    assert (tmp_path / "test.zip").read_bytes() == bundle(scan, recon)


def test_online_rescan_and_control_preserve_parent():
    jobs = ParcelJobs()

    def submit(cfg, **options):
        key = jobs.start(json_bytes(asdict(cfg)), **options)["id"]
        task = jobs.get(key)
        start = time.monotonic()
        while task.state == "running" and time.monotonic() - start < 20:
            threading.Event().wait(0.01)
        assert task.state == "done", task.message
        return task

    ref = submit(FAST)
    with pytest.raises(FileNotFoundError):
        jobs.start(json_bytes(asdict(FAST)), parent="unavailable", scan=True)
    for x in (4.0, 7.0, -32.0):
        moved = submit(replace(FAST, probe_y_mm=x), parent=ref.id, scan=True)
        assert moved.data["settings"]["probe_y_mm"] == x
        assert jobs.get(ref.id) is ref
    ctrl = submit(replace(FAST, cluster=0.0), parent=ref.id)
    assert jobs.get(ref.id) is ref
    assert ctrl.data["frames"][0]["particles"]["id"] == ref.data["frames"][0]["particles"]["id"]
    assert len(jobs.tasks) == 3
