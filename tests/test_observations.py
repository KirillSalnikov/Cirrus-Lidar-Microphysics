"""Small integration checks for the fixed, published input sample."""

import json
from pathlib import Path

import numpy as np
import pytest

from cirrus.sampling import observations
from scripts.observe import RAW, layers, summarize_layers, verify

ROOT = Path(__file__).resolve().parents[1]


def test_profile_weights_and_units():
    obs = observations()
    for product, count in (("ccm", 2677), ("earthcare", 1853)):
        cohort = obs[product]
        rows = list(cohort["files"].values())
        for variable in ("z_m", "T_C", "p_hPa", "IWC_mg_m3", "RHi_percent"):
            counts = [r[variable]["n"] for r in rows]
            assert sum(counts) == count
            mean = np.average([r[variable]["mean"] for r in rows], weights=counts)
            assert mean == pytest.approx(cohort["all"][variable]["mean"])
        assert 8000 < cohort["all"]["z_m"]["mean"] < 12500
        assert 150 < cohort["all"]["p_hPa"]["mean"] < 350
        assert -70 < cohort["all"]["T_C"]["mean"] < -38


@pytest.mark.skipif(not (RAW / "colocated_data").exists(), reason="Raw observations optional")
def test_reproduce_input():
    obs = observations()
    for case in ("verify6", "verify2"):
        path = RAW / "colocated_data" / obs[case]["file"]
        assert verify(path) == obs[case]


@pytest.mark.parametrize("key", ["ccm", "earthcare"])
def test_reproduce_satellite_layer(key):
    # The four-file column download omits both of these independent products.
    name, result = next(iter(observations()[key]["files"].items()))
    if not (RAW / name).is_file():
        pytest.skip(f"Optional input {name}")
    assert summarize_layers(layers(RAW / name)) == result


def test_saved_population():
    result = json.loads((ROOT / "results/billion.json").read_text())
    assert sum(result["classes"].values()) == result["count"] == 10**9
    assert result["IWC_mg_m3"] / result["target_IWC_mg_m3"] == pytest.approx(1.0, rel=0.01)
    assert result["mean_sampled_neighbor_m"] / result["mean_poisson_neighbor_m"] == pytest.approx(
        1.0, rel=0.01
    )
    assert result["air"]["rhi"] == pytest.approx(
        observations()["verify6"]["statistics"]["XMET_RHi_percent"]["mean"] / 100
    )
