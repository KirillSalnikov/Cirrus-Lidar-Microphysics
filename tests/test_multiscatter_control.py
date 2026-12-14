"""Independent scalar transport checks. No external executable required."""

import io
import json

import numpy as np
import pytest

from cirrus.atlid import Receiver, simulate
from cirrus.column_optics import OpticsConfig
from cirrus.evolution_web import CASES, EXAMPLES
from scripts.check_multiscatter import (
    STEPS,
    SOURCE,
    SOURCE_SHA256,
    analytic,
    controls,
    geometry,
    hankel,
    ice_layers,
    input_profile,
)


@pytest.mark.parametrize("case", CASES)
def test_external_input_conserves_depth_and_matches_slant_geometry(case):
    col, op, rx = controls(case)
    distance, cosine, tx, fov = geometry(col, rx)
    edges, alpha, _, _ = ice_layers(col, op)
    for step in STEPS:
        head, text = input_profile(col, op, rx, step, 0.85).split("\n", 1)
        n, wavelength, location, beam, disk = map(float, head.split())
        data = np.loadtxt(io.StringIO(text))
        assert data.shape == (int(n), 8)
        np.testing.assert_allclose([wavelength, location, beam, disk], [355e-9, distance, tx, fov])
        np.testing.assert_allclose(np.diff(data[:, 0]), -step / cosine)
        assert np.all(data[:, 1] >= 0) and np.all(data[:, 2:4] > 0)
        assert np.all(data[:, 4:] == [0, 1, 0.85, 1])
        np.testing.assert_allclose(data[:, 1].sum() * step, np.diff(edges) @ alpha, rtol=1e-14)
        # Match the backscatter of the five comparison layers independently.
        local = data[-int(500 / step) :]
        np.testing.assert_allclose(
            (local[:, 1] / local[:, 3]).reshape(5, -1).mean(axis=1)[::-1], op.beta
        )


@pytest.mark.parametrize("case", CASES)
def test_return_against_continuous_layers_and_archived_multiscatter(case):
    raw = json.loads((EXAMPLES / "multiscatter.json").read_text())
    assert raw["source"] == SOURCE and raw["source_sha256"] == SOURCE_SHA256
    assert raw["default_path_samples"] == Receiver().path_samples == 1024
    study = raw[case]
    col, op, rx = controls(case)
    direct = analytic(col, op, rx)
    exact = hankel(col, op, rx)
    np.testing.assert_allclose(direct, study["analytic_single"], rtol=1e-12)
    np.testing.assert_allclose(exact, study["hankel"], rtol=1e-10)
    r = Receiver(molecular=False, pulse_ns=0)
    run = simulate(col, col.snapshot(), op, OpticsConfig(), r)
    result = run["apparent_total_m_inv_sr_inv"][:, 0] * 1e6
    np.testing.assert_allclose(result, study["model"]["default"], rtol=1e-12)
    np.testing.assert_allclose(result, exact, rtol=1e-4)
    np.testing.assert_allclose(study["model"]["paths"], exact, rtol=5e-5)
    np.testing.assert_allclose(study["model"]["single"], direct, rtol=4e-7)
    assert np.all(exact > direct)
    ext = study["external"]
    assert tuple(row["step_m"] for row in ext) == STEPS
    for row in ext:
        np.testing.assert_allclose(row["single"], direct, rtol=6e-6)
        assert np.all(np.asarray(row["pvc"]) > direct)
        assert np.all(np.asarray(row["tdts"]) >= row["pvc"])
    np.testing.assert_allclose(ext[-1]["pvc"], ext[-2]["pvc"], rtol=1e-4)
    np.testing.assert_allclose(ext[-1]["tdts"], ext[-2]["tdts"], rtol=1e-3)
    assert set(study["tdts_asymmetry"]) == {"0.75", "0.9"}
