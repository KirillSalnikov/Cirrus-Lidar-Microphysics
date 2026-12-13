"""Saved examples in the browser must show the exact published data without MBS-fast."""

import csv
import io
import json
from dataclasses import replace
from zipfile import ZipFile

import numpy as np
import pytest

from cirrus.lidar import Shot
from cirrus.mbs import sample
from cirrus.scatter import EXAMPLE_KEYS, EXAMPLE_SHOT, reference
from cirrus.transport import analyse
from cirrus.web import response


@pytest.mark.parametrize("key", EXAMPLE_KEYS)
def test_served_examples_match_matrices(key, monkeypatch):
    monkeypatch.setenv("MBS_FAST_BIN", "/missing/mbs_po")
    page = response("/examples/", "")[1].decode()
    assert f"/?example={key}" in page and f'href="{key}.zip"' in page
    table = csv.DictReader(io.StringIO(response("/examples/summary.csv", "")[1].decode()))
    saved = next(row for row in table if row["example"] == key)
    s = sample(
        EXAMPLE_SHOT, saved["scope"], 2, saved["mode"], sampling=saved["sampling"] or "uniform"
    )
    meta, y = reference(s, 8)
    summary, _ = analyse(s, meta, y)
    assert s.geometry_hash() == saved["geometry_sha256"]
    assert summary["photons_range"][0] == pytest.approx(float(saved["photons"]), rel=1e-10, abs=0)
    with ZipFile(io.BytesIO(response("/examples/" + key + ".zip", "")[1])) as z:
        with np.load(io.BytesIO(z.read("matrices.npz")), allow_pickle=False) as raw:
            np.testing.assert_array_equal(raw["matrix"], y)
        assert (
            json.loads(z.read("result.json"))["received_fraction"] == summary["received_fraction"]
        )


def test_example_requires_matching_configuration():
    for shot in [replace(EXAMPLE_SHOT, length=5), Shot(seed=EXAMPLE_SHOT.seed)]:
        assert reference(sample(shot, "beam", mode="fast", sampling="guided"), 8) is None
    s = sample(EXAMPLE_SHOT, "beam", mode="fast", sampling="guided")
    assert reference(s, 10) is None
    with pytest.raises(FileNotFoundError):
        response("/examples/../patch.zip", "")
