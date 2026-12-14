"""Cross-check the browser geometry with independent convex distances."""

import json
import shutil
import subprocess

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from cirrus.habits import PLATE
from cirrus.lidar import ROOT
from cirrus.mesh import triangles


def mesh_gaps(pairs):
    node = shutil.which("node")
    if not node:
        pytest.skip("Optional JavaScript check needs Node.js")
    script = (
        (ROOT / "web/gap.js").read_text()
        + """
import {readFileSync} from "node:fs";
const values=JSON.parse(readFileSync(0,"utf8"));
console.log(JSON.stringify(values.map(args=>meshGap(...args))));
"""
    )
    values = [
        [a.ravel().tolist(), b.ravel().tolist(), list(dx), sa, sb] for a, b, dx, sa, sb in pairs
    ]
    out = subprocess.run(
        [node, "--input-type=module", "-e", script],
        input=json.dumps(values),
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(out.stdout)


def convex_reference(a, b, delta, sa, sb):
    # Minimize the distance between two arbitrary convex combinations of
    # vertices. This calculation never uses faces, edges or normals.
    a, b = [np.unique(u.reshape(-1, 3), axis=0) for u in (a, b)]
    n, m = len(a), len(b)
    vertices = np.vstack((-sa * a, sb * b))
    coeff = np.vstack((np.r_[np.ones(n), np.zeros(m)], np.r_[np.zeros(n), np.ones(m)]))

    def fun(z):
        d = z @ vertices + delta
        return d @ d, 2 * vertices @ d

    res = minimize(
        fun,
        np.r_[np.full(n, 1 / n), np.full(m, 1 / m)],
        method="SLSQP",
        jac=True,
        bounds=[(0, 1)] * (n + m),
        options={"ftol": 1.0e-12},
        constraints=dict(type="eq", fun=lambda z: coeff @ z - 1, jac=lambda z: coeff),
    )
    assert np.max(abs(coeff @ res.x - 1)) < 1.0e-8
    return np.sqrt(res.fun)


def test_separated_mesh_gap():
    rng = np.random.default_rng(42)
    pairs = []
    for _ in range(32):

        def plate():
            return (
                triangles((PLATE, 1.0, rng.uniform(0.02, 0.5), 0.0))
                @ Rotation.random(random_state=rng).as_matrix()
            )

        a, b = plate(), plate()
        v = rng.normal(size=3)
        delta = v * rng.uniform(1.02, 3.0) / np.linalg.norm(v)
        pairs.append((a, b, delta, *rng.uniform(0.2, 1.0, 2)))
    expected = [convex_reference(*p) for p in pairs]
    np.testing.assert_allclose(mesh_gaps(pairs), expected, rtol=1.0e-8)
    np.testing.assert_allclose(
        mesh_gaps([(b, a, -d, y, x) for a, b, d, x, y in pairs]), expected, rtol=1.0e-8
    )


def test_crossing_edges_and_interior_face_projection():
    a = np.array([[-1.0, 0, 0], [1.0, 0, 0], [0.0, 0, -1.0]])
    b = np.array([[0.0, -1.0, 0], [0.0, 1.0, 0], [0.0, 0, 1.0]])
    c = np.array([[-2.0, -2.0, 0], [2.0, -2.0, 0], [0.0, 3.0, 0]])
    delta = [0, 0, 9.0]
    assert mesh_gaps(
        [(a, b, delta, 1, 1), (c, b, delta, 0.9, 0.3), (c, c, delta, 1, 1)]
    ) == pytest.approx([9.0, 9.0, 9.0])
