"""Geometry closure and end-to-end optics, including a real worker when installed."""

from collections import Counter
import os

import numpy as np
import pytest

from cirrus import habits as h
from cirrus.column import Column, ColumnConfig
from cirrus.column_optics import MeshSample, OpticsConfig, optical_budget, tabulated, traced
from cirrus.geometry import radius, volume
from cirrus.morphology import measure, solid
from cirrus.sampling import Population


@pytest.fixture(scope="module")
def all_kinds():
    return Population("verify2").sample(np.random.default_rng(16), 10000)


@pytest.mark.parametrize("kind", range(8))
def test_deformed_particle_is_closed_and_mass_preserving(all_kinds, kind):
    i = np.flatnonzero(all_kinds.kind == kind)[0]
    shape = all_kinds.at(i)
    k, d, r, q = shape
    ideal = solid(shape, 42, i, varied=False)
    assert ideal.chord == pytest.approx(d, rel=1e-8)
    for angle in (0, 1.5, 5):
        body = solid(shape, 42, i, roughness_deg=angle)
        assert len(body.faces) <= 240
        vol, center = measure(body.faces)
        assert vol == pytest.approx(volume(k, radius(k, d, r, q), r, q), rel=2e-10, abs=1e-30)
        np.testing.assert_allclose(center, [0, 0, 0], atol=1e-10 * d)
        assert 0 < body.area(np.array([0.0, 0.0, 1.0])) <= np.pi * body.chord**2 / 4
        _, ids = np.unique(body.faces.reshape(-1, 3), axis=0, return_inverse=True)
        edges = Counter(
            (a, b) for face in ids.reshape(-1, 3) for a, b in zip(face, np.roll(face, 1))
        )
        assert all(a != b and n == 1 and edges[b, a] == 1 for (a, b), n in edges.items())
        np.testing.assert_array_equal(body.faces, solid(shape, 42, i, roughness_deg=angle).faces)
        if k in (h.PAIR, h.ROSETTE, h.IRREGULAR, h.CROSS):
            assert not np.isclose(body.chord, d, rtol=1e-6, atol=0)


def test_scice_positive_uses_updated_surface_and_retains_all_classes():
    c = Column(ColumnConfig(cells=3, count=256, case="verify2"))
    s = c.snapshot()
    a = tabulated(s)
    end = tabulated(c.advance(120))
    np.testing.assert_allclose(a.alpha, 2 * (s.area * s.number).sum(axis=1))
    np.testing.assert_allclose(a.beta, a.kind_beta.sum(axis=1))
    assert np.all(a.beta_co > 0) and np.all(a.beta_cross > 0)
    assert np.max(abs(a.beta / end.beta - 1)) > 0.001
    with pytest.raises(ValueError):
        OpticsConfig(roughness_deg=1)


def test_symmetric_optical_budget_counts_birth_and_removal_as_number_change():
    # One entering group, one leaving, and one whose concentration and
    # cross section both change. The empty-end values must not affect either term.
    n0, n1 = np.array([[0, 7, 3.0]]), np.array([[2, 0, 5.0]])
    a = np.array([[[999, 999], [2, 6], [3, 5]]], dtype=float)
    b = np.array([[[4, 1], [999, 999], [7, 4]]], dtype=float)
    split = optical_budget(n0, a, n1, b)
    rev = optical_budget(n1, b, n0, a)
    for k in split:
        np.testing.assert_array_equal(split[k], -rev[k])
    for j, key in enumerate(["alpha_km_inv", "beta_km_inv_sr_inv"]):
        population = split["number_" + key]
        section = split["section_" + key]
        expected = 1e3 * (n1 * b[..., j] - n0 * a[..., j]).sum(axis=1)
        np.testing.assert_array_equal(section, [4e3 * (b[0, 2, j] - a[0, 2, j])])
        np.testing.assert_array_equal(population + section, expected)


@pytest.mark.parametrize("growth,boundary", [("facets", "closed"), ("off", "outflow")])
def test_single_mechanism_of_optical_change(growth, boundary):
    c = Column(ColumnConfig(cells=1, count=64, case="verify2", growth=growth, boundary=boundary))
    a = c.snapshot()
    b = c.advance(120)
    x, y = tabulated(a), tabulated(b)
    d = optical_budget(a.number, x.cross_sections, b.number, y.cross_sections)
    zero = "number" if boundary == "closed" else "section"
    for key in ("alpha_km_inv", "beta_km_inv_sr_inv"):
        np.testing.assert_allclose(d[zero + "_" + key], 0, atol=1e-14)
    assert abs(y.beta[0] / x.beta[0] - 1) > 1e-4


def test_mesh_inputs_follow_transport_and_weights():
    c = Column(ColumnConfig(case="verify2", cells=3, count=64))
    m = MeshSample(c, OpticsConfig(engine="mbs", varied=True, roughness_deg=1, aligned=0.25))
    m.prepare(c.snapshot(), 1)
    k = m.geometry_hash()
    w = m.weight.copy()
    d = m.chord.copy()
    assert np.all(w >= 0) and np.isfinite(w).all()
    assert all(m.geometry(i).count("\n\n") <= 240 for i in m.indices)
    m.prepare(c.advance(120), 1)
    assert m.geometry_hash() != k
    assert np.any(abs(m.chord / d - 1) > 0.001)
    np.testing.assert_array_equal(m.weight, w)
    np.testing.assert_allclose(
        m.poses @ m.poses.transpose(0, 2, 1), np.tile(np.eye(3), (len(w), 1, 1)), atol=1e-12
    )


@pytest.mark.parametrize("aspect", (0.08, 1.0, 4.0))
def test_projected_hexagonal_prism_at_different_look_angles(aspect):
    a = 80e-6
    height = 2 * a * aspect
    kind = h.PLATE if aspect <= 1 else h.COLUMN
    shape = (kind, 2 * a * np.hypot(1, aspect), aspect, 0.0)
    obj = solid(shape, 42, 0, varied=False)
    end = 1.5 * np.sqrt(3) * a * a
    for angle in np.deg2rad([0, 3, 33, 90, 120, 180]):
        for phi in np.deg2rad([0, 15, 30, 90]):
            view = np.array(
                [np.sin(angle) * np.cos(phi), np.sin(angle) * np.sin(phi), np.cos(angle)]
            )
            width = a * np.ptp(np.sin(np.arange(6) * np.pi / 3 - phi))
            expected = end * abs(np.cos(angle)) + height * width * abs(np.sin(angle))
            assert obj.area(view) == pytest.approx(expected, abs=0, rel=1e-12)


@pytest.mark.skipif(
    not os.environ.get("MBS_FAST_BIN") or os.environ.get("MBS_FAST_BIN") == "/dev/null",
    reason="optional MBS-fast",
)
def test_aligned_extinction_and_polarized_backscatter_use_same_native_poses():
    from cirrus.atlid import Receiver, simulate

    column = Column(ColumnConfig(cells=1, count=32, case="verify2", seed=4))
    state = column.snapshot()
    for angle in (0, 3):
        opts = OpticsConfig(engine="mbs", aligned=1.0, tilt_deg=angle, depth=4, workers=2)
        sample = MeshSample(column, opts)
        assert sample.rows["aligned_plate"].sum() >= 2
        layers = []
        op = traced(state, sample, save_layer=lambda st, j, m, meta, out: layers.append(out))
        weight = state.number[0] * sample.weight
        # Reproject the actual vertices independently in the direction of
        # the beam. Retain the M12 contribution of the incident linear state.
        areas = [
            sample.make(state.shapes.at((0, i)), i).area(-(sample.poses[i].T @ sample.axis))
            for i in sample.indices
        ]
        assert op.alpha[0] == pytest.approx(2 * weight @ areas, rel=1e-12, abs=0)
        back = layers[0][:, -1]
        intensity = weight @ (back[:, 0, 0] + back[:, 0, 1]) * 1e-12
        q = weight @ (back[:, 1, 0] + back[:, 1, 1]) * 1e-12
        assert op.beta[0] == pytest.approx(intensity, rel=1e-10, abs=0)
        assert op.beta_cross[0] == pytest.approx((intensity - q) / 2, rel=1e-9, abs=0)
        rx = simulate(column, state, op, opts, Receiver(orders=1, molecular=False))
        co, ray, cross = rx["photons"][0]
        assert ray == 0
        assert cross / co == pytest.approx(op.beta_cross[0] / op.beta_co[0], rel=1e-9)


@pytest.mark.skipif(
    not os.environ.get("MBS_FAST_BIN") or os.environ.get("MBS_FAST_BIN") == "/dev/null",
    reason="optional MBS-fast",
)
def test_native_column_end_to_end():
    from cirrus.atlid import Receiver, simulate

    c = Column(ColumnConfig(case="verify6", cells=1, count=16))
    opts = OpticsConfig(engine="mbs", varied=True, roughness_deg=0.5, depth=4, workers=2)
    m = MeshSample(c, opts)
    out = []
    for t in (0, 120):
        st = c.advance(t)
        op = traced(st, m)
        assert np.isfinite(op.forward).all() and np.isfinite(op.reversal).all()
        np.testing.assert_allclose(op.reversal[:, 0, 0], op.beta, rtol=1e-6)
        out.append(simulate(c, st, op, opts, Receiver())["photons"])
    assert np.all(np.asarray(out) > 0)
    assert not np.array_equal(*out)


def test_density_gradient_alone_does_not_change_traced_geometry():
    col = Column(ColumnConfig(vertical="iwc", case="verify2", cells=3, count=64))
    st = col.snapshot()
    assert np.ptp(st.number.sum(axis=1)) > 0
    sample = MeshSample(col, OpticsConfig(engine="mbs", varied=True, roughness_deg=1))
    keys = []
    for layer in range(3):
        sample.prepare(st, layer)
        keys.append(sample.geometry_hash())
    assert len(set(keys)) == 1


def test_optional_dynamic_polygon_workspace(tmp_path):
    from scripts.build_column_mbs import growable_storage, prepare

    source = tmp_path / "source"
    dest = tmp_path / "build"
    template = (
        '#include "geometry_lib.h"\nclass PolygonArray { Polygon arr[MAX_POLYGON_NUM];\n'
        "void Push(const Polygon &p){arr[size++] = p;} };"
    )
    for key in ("Makefile", "scripts/detect_arch_flags.sh", "LICENSE", "src/geometry/Polygon.h"):
        path = source / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(template)
    prepare(source, dest)
    assert (source / "src/geometry/Polygon.h").read_text() == template
    copy = (dest / "src/geometry/Polygon.h").read_text()
    assert "std::vector<Polygon>" in copy and "emplace_back()" in copy
    with pytest.raises(ValueError):
        growable_storage("unknown build")
    with pytest.raises(ValueError):
        prepare(source, dest)


def test_t0_vertical_scaling_equals_full_layer_evaluation():
    from cirrus.atlid import Receiver, simulate
    from scripts.validate_column import flight_return

    c = Column(ColumnConfig(vertical="iwc", cells=1, count=64))
    st = c.snapshot()
    full = Column(ColumnConfig(vertical="iwc", cells=5, count=64))
    state = full.snapshot()
    o = OpticsConfig()
    expected = simulate(full, state, tabulated(state), o, Receiver())
    x = flight_return(c, tabulated(st), o)
    np.testing.assert_allclose(
        [x["mie_Mm_inv_sr_inv"], x["ray_Mm_inv_sr_inv"]],
        expected["apparent_total_m_inv_sr_inv"][2] * 1e6,
    )


def test_cancel_resume_from_partial_mbs_layer(tmp_path, monkeypatch):
    from pathlib import Path
    from threading import Event
    from cirrus import column_optics, transport

    for module in (column_optics, transport):
        monkeypatch.setattr(module, "binary", lambda: Path(__file__))
        monkeypatch.setattr(module, "accelerator", lambda *args: None)
    monkeypatch.setattr(transport, "solve", lambda dat, args: np.tile(np.eye(4), (2, 1, 1)))
    col = Column(ColumnConfig(cells=1, count=16))
    m = MeshSample(col, OpticsConfig(engine="mbs", workers=1))
    m.prepare(col.snapshot(), 0)
    stop = Event()

    def interrupt(done, total):
        if done >= 4:
            stop.set()

    with pytest.raises(InterruptedError):
        column_optics.compute_layer(m, interrupt, stop, tmp_path)
    assert len(list(tmp_path.glob("partial-*.npz"))) == 1
    assert not list(tmp_path.glob("column-*.npz"))
    meta, output = column_optics.compute_layer(m, None, None, tmp_path)
    assert 4 <= meta["execution"]["reused"] < 16
    assert not list(tmp_path.glob("partial-*.npz"))
    meta, cached = column_optics.compute_layer(m, None, None, tmp_path)
    assert meta["execution"]["reused"] == 16
    np.testing.assert_array_equal(output, cached)
