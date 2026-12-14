"""Fixed MBS output, optical scale, single-scatter integrals and reproducibility."""

import json
import subprocess
from io import BytesIO
from threading import Event
from zipfile import ZipFile

import numpy as np
import pytest

from cirrus import transport
from cirrus.lidar import DEVICES, Shot
from cirrus.mbs import binary, command, identity, parse_fixed, refractive_index, sample
from cirrus.scatter import REFERENCES, Jobs, reference
from cirrus.transport import analyse, export_zip, load, polar, run


def executable():
    try:
        return binary()
    except RuntimeError:
        pytest.skip("Optional local MBS-fast executable is absent")


def test_ice_constants_and_solver_options():
    for device in DEVICES.values():
        for laser in device["channels"]:
            n, k = refractive_index(laser["nm"])
            assert 1.29 < n < 1.33 and k > 0
    assert refractive_index(355) == pytest.approx((1.324325, 2e-11), abs=1e-18)
    args = command("mbs_po", 1064, 10, 180)
    assert args[args.index("-w") + 1] == "1.064"
    assert args[args.index("--grid") + 4] == "180"
    with pytest.raises(ValueError):
        refractive_index(905)
    with pytest.raises(ValueError):
        command("x", 355, -1, 180)


def test_fixed_grid_shape_order_and_guard():
    matrix = " ".join(map(str, np.eye(4).ravel()))
    data = f"1 1\n0 0 1000 {matrix}\n180 0 1000 {matrix}\n"
    parsed = parse_fixed(data, 1)
    np.testing.assert_array_equal(parsed, np.stack([np.eye(4)] * 2))
    for bad in (
        data[:-4],
        data.replace("180", "179"),
        data.replace("1 1\n", "1 2\n"),
        data.replace("1.0", "nan"),
        data.replace("1.0 0.0", "1.0 2.0"),
    ):
        with pytest.raises(RuntimeError):
            parse_fixed(bad, 1)


def test_polar_uses_both_columns():
    matrix = np.eye(4)
    np.testing.assert_array_equal(polar(matrix), [1, 0])
    matrix[1, 1] = -1
    np.testing.assert_array_equal(polar(matrix), [0, 1])
    matrix[:2, :2] = [[2, 0.5], [0.5, 0.25]]
    np.testing.assert_allclose(polar(matrix), [1.625, 0.875])
    matrix[1, 1] = 4
    with pytest.raises(ValueError):
        polar(matrix)


def test_real_fresnel_hexagonal_plate(tmp_path):
    exe = executable()
    args = "--po -p 1 4 44 --ri 1.324325 0 -w 0.355 -n 0 --fixed 0 0 --grid 0 180 1 1 --shadow --threads 1 --close -o out"
    subprocess.run([exe, *args.split()], cwd=tmp_path, check=True, timeout=30, capture_output=True)
    back = parse_fixed((tmp_path / "out/out.dat").read_text(), 1)[1]
    area = 3 * np.sqrt(3) / 2 * 22**2
    expected = (area / 0.355 * (0.324325 / 2.324325)) ** 2
    np.testing.assert_allclose(back.diagonal(), expected * np.array([1, 1, -1, -1]), rtol=5e-6)
    assert polar(back)[1] < expected * 1e-7


@pytest.mark.parametrize(
    "scope, size, angles, photons, delta",
    [
        ("patch", 227, 181, 4.234203537e-5, 0.486463896),
        ("beam", 12000, 2, 7.715133315, 0.411777731),
    ],
)
def test_reference_and_signal(monkeypatch, scope, size, angles, photons, delta):
    monkeypatch.setenv("MBS_FAST_BIN", "/missing/mbs_po")
    s = sample(Shot(), scope)
    meta, output = reference(s, 8)
    assert output.shape == (size, angles, 4, 4)
    assert meta["geometry_sha256"] == s.geometry_hash()
    result, rows = analyse(s, meta, output)
    assert result["count"] == result["accepted"] == size
    assert result["photons_range"] == pytest.approx([photons] * 2, rel=1e-8)
    assert result["depolarization"] == pytest.approx(delta, rel=1e-8)
    p = result["received_fraction"]
    assert p == pytest.approx(result["co_fraction"] + result["cross_fraction"], rel=1e-12, abs=0)
    np.testing.assert_allclose(
        np.sum(result["range_fractions"], axis=0),
        [result["co_fraction"], result["cross_fraction"]],
        rtol=1e-10,
    )
    np.testing.assert_allclose(polar(np.array(result["return_matrix"])).sum(), p, rtol=1e-7)
    assert sum(v["share"] for v in result["families"].values()) == pytest.approx(1)
    if scope == "beam":
        assert result["relative_mc_error"] == pytest.approx(0.2075304765)
        assert result["effective_contributors"] == pytest.approx(23.1757, rel=1e-4)
        assert np.sum(rows["weight"]) == pytest.approx(result["beam"]["expected"])
    else:
        assert result["top"][0]["id"] == 85259458
        assert result["relative_mc_error"] is None
        np.testing.assert_allclose(
            result["beta_unpolarized_m_sr"], 1e-12 * output[:, -1, 0, 0].sum() / 0.2**3
        )
    assert reference(s, 10) is None
    s.indices = s.indices[::-1]
    assert reference(s, 8) is None


def test_single_crystal_export(monkeypatch):
    monkeypatch.setenv("MBS_FAST_BIN", "/missing/mbs_po")
    s = sample(Shot(), "crystal", 113)
    meta, raw = reference(s, 8)
    assert meta["selected"] == 113 and meta["geometry_sha256"] == s.geometry_hash()
    with ZipFile(BytesIO(export_zip(s, meta, raw))) as z:
        assert z.testzip() is None
        assert z.read("particles/85323739.dat").decode() == s.geometry(113)
        assert json.loads(z.read("result.json"))["selected_id"] == 85323739
        assert len(z.read("angular_mean.csv").splitlines()) == 182
        assert b"body_to_cloud_33" in z.read("backscatter.csv")
        with np.load(BytesIO(z.read("matrices.npz")), allow_pickle=False) as data:
            np.testing.assert_array_equal(data["matrix"], raw)
            assert data["id"][0] == 85323739
            assert data["theta_deg"][-1] == 180
            assert raw[0, -1, 0, 0] == pytest.approx(0.403403)


def test_moving_probe_keeps_beam_only(monkeypatch):
    monkeypatch.setenv("MBS_FAST_BIN", "/missing/mbs_po")
    moved = Shot(u=1, v=0)
    assert reference(sample(moved, "patch"), 8) is None
    meta, output = reference(sample(moved, "beam"), 8)
    assert Shot(**meta["shot"]) == moved
    assert output.shape == (12000, 2, 4, 4)


def test_foreign_solver_cannot_reuse_archived_matrices(monkeypatch):
    import sys

    s = sample(Shot(), "beam", mode="fast", sampling="guided")
    monkeypatch.setenv("MBS_FAST_BIN", "/missing/mbs_po")
    assert reference(s, 12) is not None
    # Only the file digest is consulted. No executable is launched by reference().
    monkeypatch.setenv("MBS_FAST_BIN", sys.executable)
    assert reference(s, 12) is None


def test_real_fixed_orientation_reproduces_reference():
    exe = executable()
    s = sample(Shot(), "crystal", 113)
    meta, output = run(s, workers=1)
    stored, ref = load(REFERENCES / "patch.npz")
    if stored["executable_sha256"] == identity(exe):
        np.testing.assert_allclose(output[0], ref[113], atol=1e-8, rtol=1e-5)
    assert analyse(s, meta, output)[0]["selected_id"] == 85323739


def test_zero_receiver_overlap_and_empty_core():
    s = sample(Shot(device="caliop", channel=1, divergence=140, u=0.97, v=0), "patch")
    assert len(s.indices) == 227
    out = np.tile(np.eye(4), (227, 181, 1, 1))
    result, _ = analyse(s, {}, out)
    assert result["accepted"] == 0 and result["received_fraction"] == 0
    assert result["beta_unpolarized_m_sr"] > 0
    assert result["depolarization"] is None and not result["top"]
    outside = sample(Shot(u=1.5, v=0), "patch")
    empty = out[:0]
    result, _ = analyse(outside, {}, empty)
    assert result["count"] == 0 and result["angular_mean_um2_sr"] is None
    assert result["beta_unpolarized_m_sr"] is None
    with (
        ZipFile(BytesIO(export_zip(outside, {}, empty))) as z,
        np.load(BytesIO(z.read("matrices.npz"))) as f,
    ):
        assert f["theta_deg"].size == 181 and f["matrix"].shape == (0, 181, 4, 4)
    tail = sample(Shot(u=1.5, v=0), "crystal")
    result, _ = analyse(tail, {}, out[:1])
    assert not result["selected_in_core"] and result["received_fraction"] > 0


def test_channel_energies_and_clipping():
    out = np.tile(np.eye(4), (1, 181, 1, 1))
    cats = sample(Shot(device="cats"), "crystal")
    signal, _ = analyse(cats, {}, out)
    assert signal["received_fraction"] > 0 and signal["photons_range"] is None
    atlas = sample(Shot(device="atlas"), "crystal")
    signal, _ = analyse(atlas, {}, out)
    assert 0 < signal["photons_range"][0] < signal["photons_range"][1]
    clipped = sample(Shot(u=1, v=0), "patch")
    result, _ = analyse(clipped, {}, np.repeat(out, len(clipped.indices), axis=0))
    assert result["beta_unpolarized_m_sr"] is None
    with pytest.raises(ValueError):
        analyse(clipped, {}, out)


def test_cancel_resume_and_mismatch(monkeypatch, tmp_path):
    # The checkpoint protocol must work even when no solver is installed.
    checkpoint = tmp_path / "checkpoint.npz"
    s = sample(Shot(), "crystal", 0)
    monkeypatch.setattr(transport, "binary", lambda: REFERENCES / "depth.csv")
    monkeypatch.setattr(transport, "solve", lambda dat, args: np.tile(np.eye(4), (181, 1, 1)))
    stop = Event()
    stop.set()
    with pytest.raises(InterruptedError):
        run(s, workers=1, cancel=stop, resume=checkpoint)
    assert checkpoint.is_file()
    with pytest.raises(ValueError, match="Несовместимая"):
        run(s, depth=6, resume=checkpoint)
    with pytest.raises(ValueError, match="Несовместимая"):
        run(sample(Shot(), "crystal", 1), resume=checkpoint)
    stop.clear()
    _, output = run(s, workers=1, cancel=stop, resume=checkpoint)
    assert output.shape == (1, 181, 4, 4) and np.isfinite(output).all()


def test_job_validation_and_single_active_request(monkeypatch, tmp_path):
    monkeypatch.setattr("cirrus.scatter.CACHE", tmp_path / "unused")
    jobs = Jobs()
    assert jobs.start(Shot(seed=43), "patch", 0, 8, True) == {"state": "idle"}
    for mode, depth in (("bad", 8), ("beam", 21)):
        with pytest.raises(ValueError):
            jobs.start(Shot(), mode, 0, depth)
    with pytest.raises(ValueError):
        sample(Shot(), "crystal", 900)
    monkeypatch.setattr("cirrus.scatter.threading.Thread.start", lambda self: None)
    job = jobs.start(Shot(), "patch", 0, 8)
    assert jobs.start(Shot(), "patch", 113, 8)["id"] == job["id"]
    with pytest.raises(ValueError):
        jobs.start(Shot(), "beam", 0, 8)
    with pytest.raises(ValueError):
        jobs.download(job["id"])
    jobs.cancel(job["id"])
    assert jobs.get(job["id"]).stop.is_set()
