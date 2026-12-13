"""Conservation of geometry, exact native solver, nested samples and cache isolation."""

from itertools import pairwise
from threading import Event

import numpy as np
import pytest

from cirrus import transport, worker
from cirrus.lidar import N_MACRO, Shot, beam
from cirrus.mbs import FAST_CUTOFF, binary, command, sample
from cirrus.scatter import REFERENCES, Jobs, reference
from cirrus.transport import analyse, run


def faces(dat):
    return [np.fromstring(block, sep=" ").reshape(-1, 3) for block in dat.strip().split("\n\n")[1:]]


def surface(polygons):
    all_tri = np.array([[p[0], x, y] for p in polygons for x, y in pairwise(p[1:])])
    a, b, c = all_tri.transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    return np.linalg.norm(normals, axis=1).sum() / 2, (a * normals).sum() / 6


def test_convex_merge_preserves_geometry_and_winding():
    old = sample(Shot(), "beam")
    fast = sample(Shot(), "beam", mode="fast")
    for kind in range(8):
        for i in np.flatnonzero(old.rows["kind"] == kind)[:3]:
            a, b = old.geometry(i), fast.geometry(i)
            if kind >= 4:
                assert a == b
                continue
            before, after = faces(a), faces(b)
            assert len(after) == (20 if kind < 2 else 8)
            assert len(before) == (44 if kind < 2 else 20)
            np.testing.assert_array_equal(
                np.unique(np.vstack(before), axis=0), np.unique(np.vstack(after), axis=0)
            )
            np.testing.assert_allclose(surface(before), surface(after), rtol=1e-11)
            for poly in after:
                normal = np.cross(poly[1] - poly[0], poly[2] - poly[0])
                assert poly[0] @ normal > 0
                height = (poly - poly[0]) @ normal / np.linalg.norm(normal)
                assert np.max(abs(height)) < 1e-9


def test_fast_switch_preserves_optical_properties():
    for nm in (355, 532, 1064):
        full = command("x", nm, 8, 1)
        fast = command("x", nm, 8, 1, mode="fast")
        i = fast.index("--trace_cutoff_importance")
        assert fast[i + 1] == FAST_CUTOFF and fast[:i] + fast[i + 2 :] == full
        assert float(fast[fast.index("--ri") + 2]) > 0
    assert reference(sample(Shot(), "patch", mode="fast"), 8) is None


def test_prefix_and_volume_weights(monkeypatch):
    monkeypatch.setenv("MBS_FAST_BIN", "/does/not/exist")
    full = sample(Shot(), "beam")
    small = sample(Shot(), "beam", count=1000)
    meta, output = reference(small, 8)
    np.testing.assert_array_equal(small.indices, full.indices[:1000])
    np.testing.assert_array_equal(small.poses[:1000], full.poses[:1000])
    np.testing.assert_array_equal(output, reference(full, 8)[1][:1000])
    r, _ = analyse(small, meta, output)
    assert r["count"] == 1000
    assert r["represented_count"] == pytest.approx(beam(Shot())["expected"])
    assert r["photons_range"][0] == pytest.approx(4.35055618)
    assert meta["geometry_sha256"] == small.geometry_hash()
    assert meta["count"] == 1000


@pytest.mark.parametrize(
    "scope,mode,n",
    [
        ("beam", "full", 0),
        ("beam", "fast", N_MACRO + 1),
        ("patch", "fast", 1000),
        ("crystal", "other", N_MACRO),
    ],
)
def test_bad_work_sizes(scope, mode, n):
    with pytest.raises(ValueError):
        sample(Shot(), scope, mode=mode, count=n)
    with pytest.raises(ValueError):
        Jobs().start(Shot(), scope, 0, 8, mode=mode, count=n)


def test_native_worker_matches_cli_across_jobs():
    try:
        exe = binary()
        worker.accelerator(exe, "worker")
    except RuntimeError:
        pytest.skip("Optional CPU worker unavailable")
    for shot, mode, depth in ((Shot(), "full", 8), (Shot(device="caliop", channel=1), "fast", 10)):
        s = sample(shot, "beam", mode=mode, count=8)
        m1, y1 = run(s, depth, workers=1, engine="worker")
        m2, y2 = run(s, depth, workers=2, engine="cli")
        assert m1["engine"] == "worker" and m2["engine"] == "cli"
        np.testing.assert_array_equal(y1, y2)


def test_unverified_worker_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "BUILD", tmp_path)
    (tmp_path / "worker.json").write_text('{"solver":"different"}')
    assert worker.accelerator(REFERENCES / "depth.csv") is None
    with pytest.raises(RuntimeError):
        worker.accelerator(REFERENCES / "depth.csv", "worker")


@pytest.fixture()
def fake_solver(monkeypatch):
    calls = []

    def solve(dat, args):
        calls.append(dat)
        return np.tile(np.eye(4), (int(args[args.index("--grid") + 4]) + 1, 1, 1))

    monkeypatch.setattr(transport, "binary", lambda: REFERENCES / "depth.csv")
    monkeypatch.setattr(transport, "solve", solve)
    return calls


def test_cache_isolation_and_extension(fake_solver, tmp_path):
    def compute(n, shot=None, mode="fast", depth=8, **opts):
        s = sample(shot or Shot(), "beam", count=n, mode=mode)
        return run(s, depth, workers=2, engine="cli", cache=tmp_path, **opts)

    _, empty = compute(3, cache_only=True)
    assert empty is None and not fake_solver
    compute(3)
    assert len(fake_solver) == 3
    meta, mat = compute(5)
    assert len(fake_solver) == 5 and mat.shape == (5, 2, 4, 4)
    assert meta["execution"]["reused"] == 3
    compute(2, shot=Shot(u=1, v=0))
    assert len(fake_solver) == 5
    compute(1, mode="full")
    compute(1, shot=Shot(seed=43))
    compute(1, shot=Shot(device="caliop"))
    compute(1, depth=6)
    assert len(fake_solver) == 9
    for p in tmp_path.glob("mbs-*.npz"):
        p.write_bytes(b"truncated")
    meta, _ = compute(2)
    assert meta["execution"]["computed"] == 2


def test_resume_cancelled_web_job_and_select_crystal(fake_solver, tmp_path):
    stop = Event()

    def report(done, total):
        if done == 2:
            stop.set()

    s = sample(Shot(), "beam", count=12)
    with pytest.raises(InterruptedError):
        run(s, workers=1, progress=report, cancel=stop, cache=tmp_path)
    meta, _ = run(s, workers=2, cache=tmp_path)
    assert meta["execution"]["reused"] >= 2
    assert meta["execution"]["computed"] + meta["execution"]["reused"] == 12
    patch = sample(Shot(), "patch")
    patch.indices = patch.indices[:2]
    run(patch, workers=1, cache=tmp_path)
    meta, one = run(sample(Shot(), "crystal", 1), cache=tmp_path, cache_only=True)
    assert meta["execution"]["computed"] == 0 and one.shape == (1, 181, 4, 4)
