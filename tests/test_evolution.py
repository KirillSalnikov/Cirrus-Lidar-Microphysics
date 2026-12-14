"""Public CLI, saved states and loopback API, with and without MBS-fast."""

from dataclasses import asdict, replace
import io
import json
import threading
import time
from zipfile import ZipFile

import numpy as np
import pytest

from cirrus import evolution_web as api
from cirrus.column import ColumnConfig
from cirrus.column_air import columns, variability
from cirrus.evolution import Experiment, calculate, load_experiment, main, replay
from cirrus.web import response
from scripts.column_data import build

CFG = Experiment(
    column=ColumnConfig(case="verify2", count=64, duration_s=11, cells=3, dt_s=2.3), frames=4
)


def test_cli_zip_and_replay(tmp_path):
    base = tmp_path / "a"
    main(
        [
            "--case",
            "verify2",
            "--cells",
            "3",
            "--count",
            "64",
            "--dt-s",
            "2.3",
            "--duration-s",
            "11",
            "--frames",
            "4",
            "--out",
            str(base),
        ]
    )
    data, files = load_experiment(base.with_suffix(".zip"))
    assert data == json.loads(base.with_suffix(".json").read_text())
    assert Experiment.parse(data["settings"]) == CFG
    assert replay(CFG, data, files) == data
    with ZipFile(base.with_suffix(".zip")) as z:
        assert len(z.read("layers.csv").splitlines()) == 13
        assert len(z.read("layer_budget.csv").splitlines()) == 13
        assert len(z.read("optical_budget.csv").splitlines()) == 13
        assert len(z.read("humidity.csv").splitlines()) == 4
        assert len(z.read("observations.csv").splitlines()) == 6 * 41 + 1
        assert len(z.read("channels.csv").splitlines()) == 37
        assert b"corrected_sd_photons" in z.read("channels.csv").splitlines()[0]
        assert len(z.read("balance.csv").splitlines()) == 5
        assert len(z.read("apparent.csv").splitlines()) == 13
        assert b"acm_forward_mie_m_inv_sr_inv" in z.read("apparent.csv")
        assert len(z.read("orders.csv").splitlines()) == 65
        with np.load(z.open("cloud/t003.npz"), allow_pickle=False) as a:
            iwc = (a["number_m3"] * a["mass_kg"]).sum(axis=1) * 1e6
            np.testing.assert_array_equal(iwc, data["frames"][-1]["iwc_mg_m3"])
        settings = tmp_path / "input.json"
        settings.write_bytes(z.read("settings.json"))
    second = tmp_path / "b"
    main(["--settings", str(settings), "--out", str(second)])
    assert base.with_suffix(".json").read_bytes() == second.with_suffix(".json").read_bytes()
    main(["--replay", str(base.with_suffix(".zip")), "--energy-mj", "70", "--out", str(second)])
    new, _ = load_experiment(second.with_suffix(".zip"))
    for first, later in zip(data["frames"], new["frames"], strict=True):
        assert first["balance"] == later["balance"] and first["optical"] == later["optical"]
        np.testing.assert_allclose(
            later["receiver"]["photons"], np.array(first["receiver"]["photons"]) * 2
        )
    with pytest.raises(ValueError):
        replay(replace(CFG, frames=1), data, files)
    with pytest.raises(ValueError):
        replay(CFG, dict(data, profile_sha256="changed"), files)
    with pytest.raises(ValueError):
        replay(CFG, data, {})
    with pytest.raises(ValueError):
        load_experiment(settings)


def test_snapshot_frequency_does_not_change_physics():
    frames = calculate(CFG)["frames"]
    assert frames[-1] == calculate(replace(CFG, frames=1))["frames"][0]
    assert frames[-1] == calculate(replace(CFG, frames=16))["frames"][-1]
    assert frames[0]["time_s"] == 0 and frames[-1]["time_s"] == 11
    zero = calculate(replace(CFG, column=replace(CFG.column, duration_s=0)))
    assert zero["frames"] == [frames[0]]
    assert "optical_budget" not in zero
    result = calculate(CFG)
    for f, budget in zip(result["frames"], result["optical_budget"], strict=True):
        for key in ("alpha_km_inv", "beta_km_inv_sr_inv"):
            initial = np.array(frames[0][key])
            np.testing.assert_allclose(
                initial + budget["number_" + key] + budget["section_" + key], f[key], rtol=1e-13
            )


def test_aircraft_calibration_csv_replays_without_retrieval_size_constraint(tmp_path):
    import csv

    path = tmp_path / "oap"
    main(
        [
            "--case",
            "verify6",
            "--duration-s",
            "0",
            "--calibrate",
            "--mass-source",
            "oap",
            "--count",
            "64",
            "--out",
            str(path),
        ]
    )
    data, files = load_experiment(path.with_suffix(".zip"))
    cfg = Experiment.parse(data["settings"])
    assert cfg.column.mass_source == "oap"
    with ZipFile(path.with_suffix(".zip")) as z:
        rows = list(csv.DictReader(z.read("aircraft_mass.csv").decode().splitlines()))
    assert [r["source"] for r in rows if int(r["used_for_calibration"])] == ["oap"]
    for r in rows:
        stats = data["spread"]["aircraft_mass_mg_m3"][r["source"]]
        assert float(r["mean_mg_m3"]) == stats["mean"]
        assert int(r["negative"]) == stats["negative"]
    assert data == replay(cfg, data, files)
    with pytest.raises(ValueError):
        replay(replace(cfg, column=replace(cfg.column, mass_source="acm")), data, files)


def test_reproduction_from_four_raw_files():
    stats = {}
    try:
        generated = build(statistics=stats)
    except ValueError as exc:
        if str(exc).startswith("Fetch the four"):
            pytest.skip("Optional VERIFY2/6 raw files unavailable")
        raise
    for case in ("verify2", "verify6"):
        for key in ("all", "converged"):
            expected = variability()[case][key]
            got = stats[case][key]
            for name, values in got["acm_forward"].items():
                np.testing.assert_allclose(values, expected["acm_forward"][name], rtol=1e-12)
            assert got["records"] == expected["records"]
            assert got["assimilated_profiles"] == expected["assimilated_profiles"]
            assert got["assimilated_profiles"] == {
                k: generated[case][key]["profiles"] for k in ("mie", "rayleigh")
            }
            for name, row in got["aircraft_mass_mg_m3"].items():
                assert row == pytest.approx(expected["aircraft_mass_mg_m3"][name], rel=1e-12)
            for name, series in got["properties"].items():
                for q, v in series.items():
                    np.testing.assert_allclose(v, expected["properties"][name][q], rtol=1e-12)
            for source, values in expected["humidity_pct"].items():
                assert got["humidity_pct"][source] == pytest.approx(values)
            for name, value in generated[case][key].items():
                if name == "psd":
                    for k, v in value.items():
                        np.testing.assert_allclose(v, columns()[case][key][name][k], rtol=1e-12)
                else:
                    np.testing.assert_allclose(value, columns()[case][key][name], rtol=1e-12)


def test_observation_intervals_follow_matching_quality_subset():
    for selection in ("all", "converged"):
        cfg = replace(CFG, column=replace(CFG.column, selection=selection, duration_s=0))
        data = calculate(cfg)
        spread = data["spread"]
        assert spread["records"] == data["observations"]["records"]
        for series in spread["properties"].values():
            assert np.all(np.asarray(series["p25"]) <= series["p50"])
            assert np.all(np.asarray(series["p50"]) <= series["p75"])
        if selection == "all":
            assert spread["humidity_pct"]["xmet"]["below_100"] == 251
            assert spread["humidity_pct"]["faam_q"]["below_100"] == 804
            rx = data["frames"][0]["receiver"]
            np.testing.assert_allclose(
                np.asarray(rx["acm_forward_mie_ray_m_inv_sr_inv"])[1] * 1e6,
                [2.8470573835, 0.2853680677],
            )
            np.testing.assert_allclose(
                np.asarray(rx["observed_mie_ray_m_inv_sr_inv"])[1] * 1e6,
                [2.7380531365, 0.3713495764],
            )


@pytest.mark.parametrize(
    "bad",
    [
        {"column": {"count": 128.5}},
        {"column": {"growth": 123}},
        {"receiver": {"shots": False}},
        {"column": {"seed": 1e100}},
        {"column": {"calibrate": 1}},
        {"column": {"dz_m": float("inf")}},
        {"frames": False},
        {"receiver": {"pulse_ns": float("nan")}},
        {"column": {"count": None}},
        {"optics": {"engine": "scice", "aligned": 0.3}},
        {"unknown": 2},
        {"column": []},
    ],
)
def test_bad_request_types(bad):
    with pytest.raises(ValueError):
        Experiment.parse(bad)


def wait(tasks, job):
    end = time.monotonic() + 8
    while job["state"] == "running":
        assert time.monotonic() < end
        time.sleep(0.01)
        job = json.loads(tasks.response("/api/evolution/" + job["id"])[1])
    return job


def test_local_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "EXAMPLES", tmp_path)
    monkeypatch.setattr(api, "native_available", lambda: False)
    tasks = api.Experiments()
    payload = json.dumps(asdict(CFG)).encode()
    job = wait(tasks, tasks.start(payload))
    assert job["state"] == "done" and job["fraction"] == 1
    assert tasks.start(payload)["id"] == job["id"]
    mime, data = tasks.response("/api/evolution/" + job["id"] + ".zip")
    assert mime == "application/zip"
    with ZipFile(io.BytesIO(data)) as z:
        assert json.loads(z.read("experiment.json")) == job["result"]
    (tmp_path / "verify2.zip").write_bytes(data)
    assert json.loads(tasks.response("/api/evolution")[1])["examples"] == ["verify2"]
    assert (
        json.loads(tasks.response("/api/evolution/example-verify2")[1])["result"] == job["result"]
    )
    for key in (job["id"], "example-verify2"):
        result = wait(tasks, tasks.start(payload, key))
        assert result["result"] == job["result"]
    with pytest.raises(FileNotFoundError):
        tasks.response("/api/evolution/example-../../private")
    with pytest.raises(ValueError):
        tasks.start(b"not JSON")
    with pytest.raises(ValueError):
        tasks.start(b'{"optics":{"engine":"mbs"}}')
    with pytest.raises(ValueError):
        tasks.start(b'{"column":{"count":32768,"cells":40,"dz_m":10}}')
    assert b"evolution.js" in response("/evolution", "")[1]


def test_cancel_job_and_cleanup(monkeypatch):
    started = threading.Event()

    def slow(settings, *, cancel, progress, files, cache):
        files["partial"] = b""
        started.set()
        assert cancel.wait(10)
        raise InterruptedError

    monkeypatch.setattr(api, "calculate", slow)
    tasks = api.Experiments()
    job = tasks.start(b"{}")
    assert started.wait(4)
    with pytest.raises(ValueError):
        tasks.start(b'{"frames":1}')
    tasks.cancel(job["id"])
    assert wait(tasks, job)["state"] == "cancelled"
    assert not tasks.get(job["id"]).files


@pytest.mark.parametrize("case", ["verify2", "verify6"])
def test_stored_mbs_example_without_native_binary(case, monkeypatch):
    path = api.example_path("example-" + case)
    if not path.exists():
        pytest.skip("Example archive not installed")
    monkeypatch.setattr(api, "native_available", lambda: False)
    data, files = load_experiment(path)
    settings = Experiment.parse(data["settings"])
    assert settings.optics.engine == "mbs" and settings.column.case == case
    assert settings.column.cells * len(data["frames"]) == sum(k.startswith("mbs/") for k in files)
    settings = replace(settings, receiver=replace(settings.receiver, energy_mj=70))
    tasks = api.Experiments()
    result = wait(tasks, tasks.start(json.dumps(asdict(settings)), "example-" + case))
    assert result["state"] == "done"
    for old, new in zip(data["frames"], result["result"]["frames"], strict=True):
        np.testing.assert_allclose(
            new["receiver"]["photons"], np.array(old["receiver"]["photons"]) * 2
        )
        assert abs(new["balance"]["water_residual_kg_m2"]) < 1e-12


def test_saved_surface_endpoint_reports_physical_mesh_and_no_paths(monkeypatch):
    from cirrus.air import RHO_ICE

    monkeypatch.setattr(api, "native_available", lambda: False)
    tasks = api.Experiments()
    job = wait(tasks, tasks.start(json.dumps(asdict(CFG))))
    prefix = "/api/evolution/surface/" + job["id"] + "/"
    picked = json.loads(tasks.response(prefix + "0/1/-1/-1")[1])
    assert not picked["empty"]
    frame = job["result"]["frames"][0]
    assert picked["z_m"] == frame["z_m"][1]
    assert picked["ambient_sigma_pct"] == pytest.approx(frame["rhi_pct"][1] - 100)
    assert sum(picked["groups"]) == CFG.column.count
    assert picked["ids"][np.argmax(picked["diameters_um"])] == picked["ids"][-1]
    verts = np.asarray(picked["vertices_um"]) * 1e-6
    a, b, c = verts.transpose(1, 0, 2)
    dA = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rate = RHO_ICE * (dA @ (np.array(picked["normal_nm_s"]) * 1e-9))
    assert rate == pytest.approx(picked["mdot_kg_s"], abs=0, rel=1e-11)
    selected = f"{picked['kind']}/{picked['id']}"
    other = json.loads(tasks.response(prefix + "3/1/" + selected)[1])
    assert other["id"] == picked["id"] and other["time_s"] == 11
    assert other["mass_kg"] != picked["mass_kg"]
    assert "message" in json.loads(tasks.response(prefix + "0/9/-1/-1")[1])
    for key in ("../0/0/1/1", "example-verify2/../../../tmp", "unlisted/7/2/-1/-1"):
        with pytest.raises(FileNotFoundError):
            tasks.response("/api/evolution/surface/" + key)
    assert b"crystalInspector" in response("/surface.js", "")[1]


def test_empty_cohort_inspector():
    from cirrus.evolution import inspect_surface

    empty = replace(
        CFG,
        column=replace(
            CFG.column,
            cells=1,
            rhi_pct=0,
            duration_s=3600,
            boundary="closed",
            growth="similar",
            dt_s=30,
        ),
        frames=1,
    )
    files = {}
    data = calculate(empty, files=files)
    assert data["frames"][0]["n_m3"] == [0.0]
    assert inspect_surface(data, files, 0, 0) == {"empty": True}


@pytest.mark.skipif(not api.native_available(), reason="optional MBS-fast")
def test_angular_replay_after_complete_sublimation(tmp_path):
    settings = replace(
        CFG,
        column=replace(
            CFG.column,
            cells=1,
            rhi_pct=0,
            duration_s=3600,
            boundary="closed",
            growth="similar",
            dt_s=30,
        ),
        optics=replace(CFG.optics, engine="mbs", angular=True),
        receiver=replace(CFG.receiver, path_samples=256),
        frames=1,
    )
    files = {}
    data = calculate(settings, files=files, cache=tmp_path)
    frame = data["frames"][0]
    assert frame["n_m3"] == [0] and frame["beta_km_inv_sr_inv"] == [0]
    assert frame["s_sr"] == [None] and frame["delta"] == [None]
    mie, ray, cross = frame["receiver"]["photons"][0]
    assert mie == 0 and ray > 0 and cross > 0
    clear = replace(settings, receiver=replace(settings.receiver, molecular=False))
    empty = replay(clear, data, files)["frames"][0]["receiver"]
    assert empty["photons"] == empty["single_photons"] == [[0.0, 0.0, 0.0]]
    assert np.count_nonzero(empty["corrected_covariance"]) == 0
