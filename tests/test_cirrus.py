from dataclasses import replace
from math import gamma, pi

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

from cirrus.air import RHO_ICE, G, saturation_ice
from cirrus.box import Box, audit, positions
from cirrus.geometry import Shapes, masses, properties
from cirrus.habits import CROSS, NAMES, PAIR, ROSETTE
from cirrus.mesh import triangles
from cirrus.physics import drag, evolve, fall_speed
from cirrus.sampling import Population, observations
from scripts.area_table import bases, projected


@pytest.fixture(scope="module")
def examples():
    p = Population("verify2")
    return p, p.sample(np.random.default_rng(16), 50000)


@pytest.mark.parametrize("k", range(len(NAMES)))
def test_geometry(examples, k):
    _, s = examples
    m, area, _ = properties(s)
    for i in np.flatnonzero(s.kind == k)[:24]:
        t = triangles(s.at(i))
        vertices, idx = np.unique(t.reshape(-1, 3), axis=0, return_inverse=True)
        idx = idx.reshape(-1, 3)
        edges = np.stack((idx, np.roll(idx, 1, 1)), axis=-1).reshape(-1, 2)
        assert len(edges) == len(set(map(tuple, edges)))
        assert set(map(tuple, edges)) == set(map(tuple, edges[:, ::-1]))
        normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        assert (np.linalg.norm(normal, axis=1) > 0).all()
        vol = np.einsum("ij,ij->", t[:, 0], normal) / 6
        assert vol > 0
        assert vol * RHO_ICE / m[i] == pytest.approx(1.0, rel=1e-12)
        assert pdist(vertices).max() / s.d[i] == pytest.approx(1.0, rel=1e-12)
        if k <= 3:
            assert np.linalg.norm(normal, axis=1).sum() / (8 * area[i]) == pytest.approx(
                1.0, rel=1e-12
            )


@pytest.mark.parametrize("k", [CROSS, PAIR, ROSETTE])
def test_silhouette_quadrature(examples, k):
    _, s = examples
    i = np.flatnonzero(s.kind == k)[10]
    _, area, _ = properties(s)
    assert projected(s.at(i), bases(512)) / area[i] == pytest.approx(1.0, rel=0.025)


def test_drag_balance(examples):
    p, s = examples
    mass, area, cap = properties(s)
    assert np.allclose(mass, masses(s), rtol=1e-13, atol=0.0)
    assert (mass <= RHO_ICE * pi / 6 * s.d**3).all()
    assert ((area > 0) & (area <= pi / 4 * s.d**2)).all()
    assert ((cap > 0) & (cap <= s.d / 2)).all()
    speed = fall_speed(p.air, s.d, mass, area)
    weight = mass * G * (1 - p.air.density / RHO_ICE)
    force = drag(p.air, s.d, area, speed)
    assert np.allclose(force / weight, -1, rtol=1e-12, atol=0.0)
    assert (drag(p.air, s.d, area, 0.0) == 0).all()
    assert np.array_equal(-force, drag(p.air, s.d, area, -speed))
    assert saturation_ice(273.16) == pytest.approx(611.657, rel=1e-4)


@pytest.mark.parametrize("case", ["verify6", "verify2"])
def test_observation_closure(case):
    p = Population(case)
    f = observations()[case]
    assert p.n == pytest.approx(f["statistics"]["N_m3"]["mean"])
    s = p.sample(np.random.default_rng(1313), 300000)
    assert (s.d > 0).all() and set(np.unique(s.kind)) == set(range(len(NAMES)))
    assert masses(s).mean() * p.n / p.iwc == pytest.approx(1.0, rel=0.03)
    assert (
        sum(sum(row["counts"]) for row in observations()["phips"]["bins"])
        == observations()["phips"]["n"]
    )


def test_box():
    box = Box(30000, seed=5, target=5000)
    blocks = [box.tile(i) for i in range(box.tiles)]
    xyz = np.concatenate([b[1] for b in blocks])
    d = np.concatenate([b[0].d for b in blocks])
    assert len(xyz) == box.count
    for i in [0, box.start[1], box.count - 1]:
        shape, pos = box.lookup(i)
        assert shape[1] == d[i] and np.array_equal(pos, xyz[i])
    with pytest.raises(IndexError):
        box.lookup(box.count)
    assert (xyz >= d[:, None] / 2).all() and (xyz <= box.width - d[:, None] / 2).all()
    nn = cKDTree(xyz).query(xyz, k=2)[0][:, 1]
    reference = gamma(4 / 3) * (3 / (4 * pi * box.pop.n)) ** (1 / 3)
    assert nn.min() > d.max()
    assert nn.mean() / reference == pytest.approx(1.0, rel=0.05)


def test_rejection_under_crowding():
    d = np.full(1200, 0.025)
    xyz, retries = positions(np.random.default_rng(5), d, 1.0)
    assert retries > 0 and pdist(xyz).min() >= d[0]


def test_worker_independence():
    box = Box(4000, target=300)
    assert audit(box, 1) == audit(box, 2)


@pytest.mark.parametrize("rh", [0.1, 0.95, 1.0, 1.05])
def test_water_closure(examples, rh):
    p, _ = examples
    s = p.sample(np.random.default_rng(9), 2000)
    d, dz, log = evolve(s, replace(p.air, rhi=rh), len(s) / p.n, 100)
    water = np.array([a["ice_kg"] + a["vapor_kg"] for a in log])
    assert np.isfinite(dz).all() and (d >= 0).all()
    assert np.ptp(water) / water[0] < 1e-13
    end = Shapes(s.kind, d, s.r, s.q)
    assert masses(end).sum() / log[-1]["ice_kg"] == pytest.approx(1.0, rel=1e-12)
    if rh == 1:
        assert np.allclose(d, s.d, rtol=1e-12, atol=0)
    else:
        assert ((d - s.d) * (rh - 1) > 0).all()
        assert abs(log[-1]["rhi"] - 1) < abs(rh - 1)
