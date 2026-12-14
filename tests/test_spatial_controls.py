"""Recompute the plotted estimates from the portable, paired source tables."""

import csv
import io
import json
from zipfile import ZipFile

import numpy as np
import pytest

from cirrus.parcel_model import ParcelConfig
from cirrus.parcel_web import CONTROLS, FOLDER
from cirrus.web import response
from scripts import check_concentration as column
from scripts import check_spatial as study


def read(name):
    with (FOLDER / name).open() as f:
        return [
            {k: v if k in ("case", "scenario", "mode") else float(v) for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


def test_portable_controls():
    kind, blob = response("/api/parcel/controls.zip", "")
    assert kind == "application/zip"
    with ZipFile(io.BytesIO(blob)) as archive:
        assert archive.testzip() is None
        for name in CONTROLS:
            assert archive.read(name) == (FOLDER / name).read_bytes()
        assert archive.read("PARCEL.md") == response("/api/parcel/method", "")[1]
        assert archive.read("comparison.pdf") == response("/api/parcel/comparison.pdf", "")[1]
        assert archive.read("comparison.png") == response("/api/parcel/comparison.png", "")[1]


def test_spatial_controls():
    raw = json.loads((FOLDER / "checks.json").read_text())
    rows, probes, control = read("ensemble.csv"), read("static.csv"), read("convergence.csv")
    assert len(rows) == len(probes) * len(study.SCENARIOS)
    assert len(probes) == 2 * raw["samples"] == 256
    for case, report in raw["cases"].items():
        fixed = [v for v in probes if v["case"] == case]
        assert [x["seed"] for x in fixed] == raw["seeds"]
        assert all(v["full_mm"] <= v["truncated_mm"] and v["least_gap_mm"] >= 0 for v in fixed)
        for k in ("full_mm", "truncated_mm", "outside", "least_gap_mm"):
            assert study.series([r[k] for r in fixed]) == report["static"][k]
        q = report["static"]["full_mm"]["mean_ci95"]
        assert q[0] < report["static"]["poisson_mm"] < q[1]
        subset = [v for v in rows if v["case"] == case]
        assert [r["seed"] for r in subset if r["scenario"] == "uniform"] == raw["seeds"]
        assert report["column"] == study.column(case)
        summary = study.statistics(subset)
        assert all(report[k] == v for k, v in summary.items())
        low, high = summary["uniform_check_mm"]["mean_ci95"]
        assert low < 0 < high
        paired = summary["paired_minus_uniform"]
        assert paired["nearest1_mm"]["mean_ci95"][1] < 0
        assert paired["scan_cv1"]["mean_ci95"][0] > 0
        assert summary["water_worst"] < 1.0e-11 and summary["heat_worst"] < 1.0e-11
        trials = {r["scenario"]: r for r in control if r["case"] == case}
        assert report["tests"] == trials
        assert trials["grid_16"] == dict(subset[0], scenario="grid_16")
        assert trials["no_growth"]["growth_ng"] == 0
        assert trials["subsaturated"]["growth_ng"] < 0
        assert trials["variable_rhi"]["rhi_std_pct"] > 0

        def growth(x):
            return trials[x]["growth_ng"]

        assert abs(growth("grid_32") - growth("grid_16")) < abs(growth("raw_32") - growth("raw_16"))
        assert abs(growth("dt_0.5ms") - growth("dt_1ms")) < abs(growth("dt_2ms") - growth("dt_1ms"))
        with ZipFile(FOLDER / (case + ".zip")) as z:
            data = json.loads(z.read("parcel.json"))
            for k, frame in enumerate([data["frames"][0], data["frames"][-1]]):
                stats = frame["stats"]
                assert stats["mean_distance_mm"] == pytest.approx(
                    trials["grid_16"][f"nearest{k}_mm"]
                )
                assert stats["scan_cv"] == pytest.approx(trials["grid_16"][f"scan_cv{k}"])
                assert stats["probe_return_m_inv_sr_inv"] * 1.0e6 == pytest.approx(
                    trials["grid_16"][f"beam{k}_Mm_inv_sr_inv"]
                )
            assert 0 < stats["atlid_cube_photons"] < 1.0e-3
    key = "uniform"
    cfg = ParcelConfig.parse(raw["cases"]["verify6"]["settings"][key])
    recomputed = study.run((key, cfg))
    for k, v in recomputed.items():
        ref = raw["cases"]["verify6"]["tests"][key][k]
        if isinstance(v, str):
            assert v == ref
        else:
            assert v == pytest.approx(ref, rel=1.0e-7, abs=1.0e-12)


def test_concentration_and_ice_controls():
    data = json.loads((FOLDER / "profiles.json").read_text())
    rows = read("profiles.csv")
    assert len(rows) == len(data["seeds"]) * len(column.MODES) * len(study.CASES)
    for case, report in data["cases"].items():
        subset = [v for v in rows if v["case"] == case]
        assert column.summarize(subset) == report
        for seed in data["seeds"]:
            r = {v["mode"]: v for v in subset if v["seed"] == seed}
            assert len(r) == len(column.MODES)
            mass = r["moments"]["iwc_mg_m3_0"]
            for k in ("iwc", "constant", "half", "double"):
                assert r[k]["iwc_mg_m3_0"] == pytest.approx(mass)
            assert r["raw_double"]["iwc_mg_m3_0"] == pytest.approx(2 * r["raw"]["iwc_mg_m3_0"])
            assert r["double"]["diameter_um_0"] == pytest.approx(
                r["moments"]["diameter_um_0"] / np.cbrt(2)
            )
            assert r["raw_double"]["diameter_um_0"] == r["raw"]["diameter_um_0"]
            for k in ("double", "raw_double"):
                assert r[k]["neighbor_mm_0"] == pytest.approx(
                    r["moments"]["neighbor_mm_0"] / np.cbrt(2)
                )
