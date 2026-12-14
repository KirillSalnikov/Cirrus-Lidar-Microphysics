"""Cross-check the archived numerical controls without running a native solver."""

from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from zipfile import ZipFile

import numpy as np
import pytest

from cirrus.atlid import Receiver
from cirrus.column_air import PROFILE, variability
from cirrus.column_optics import optical_budget
from cirrus.evolution import Experiment, load_experiment
from cirrus.evolution_web import CASES, EXAMPLES, VARIANTS, Experiments
from scripts.validate_column import mass_summary, summarize
from scripts.validate_angular import summarize as summarize_angular
from scripts.validate_pointing import FRACTION, TILTS, mixed, summarize as summarize_pointing


def read(name):
    return json.loads((EXAMPLES / (name + ".json")).read_text())


def test_pointing_replaces_only_the_requested_fraction_of_plates():
    rest, plates, horizontal = np.array([[8, 4, 3], [2, 1, 0.5], [2.4, 9.1, 0.1]])
    for f in (0, 0.1, 1):
        np.testing.assert_allclose(
            mixed(rest + plates, plates, horizontal, f), rest + (1 - f) * plates + f * horizontal
        )
    with pytest.raises(ValueError):
        mixed(rest + plates, plates, horizontal, 2)


def test_paired_pointing_uses_same_populations_and_optical_baseline():
    data = read("pointing")
    rows = data["rows"]
    baseline = {
        (r["case"], r["seed"]): r for r in read("sensitivity")["rows"] if r["scenario"] == "relief"
    }
    assert len(rows) == len(baseline) * (1 + len(TILTS))
    for (case, seed), ref in baseline.items():
        group = [r for r in rows if r["case"] == case and r["seed"] == seed]
        assert [x["tilt_deg"] for x in group] == [None, *TILTS]
        assert len({x["eligible_fraction"] for x in group}) == 1
        assert len({x["plate_geometry"] for x in group}) == len(group)
        assert 0 < group[0]["eligible_fraction"] < 1 and group[0]["eligible_count"] > 0
        for r in group:
            assert r["geometry"] == ref["geometry"] and r["solver"] == ref["solver"]
            assert 0 <= r["cross_Mm_inv_sr_inv"] <= r["beta_Mm_inv_sr_inv"]
            assert r["aligned_fraction"] == (0.0 if r["tilt_deg"] is None else FRACTION)
        assert group[0]["alpha_km_inv"] == pytest.approx(ref["alpha"], rel=1e-12)
        assert group[0]["beta_Mm_inv_sr_inv"] == pytest.approx(1000 * ref["beta"], rel=1e-12)
        assert group[0]["cross_Mm_inv_sr_inv"] == pytest.approx(1000 * ref["beta_cross"], rel=1e-12)
    assert len(data["summary"]) == len(CASES) * (len(TILTS) + 1)
    for row in data["summary"]:
        assert row["batches"] == 12
        assert row == pytest.approx(summarize_pointing(rows, row["case"], row["tilt_deg"]))
        if row["tilt_deg"] is None:
            assert row["beta_ratio"] == 1 and row["beta_ratio_se"] == 0
    assert json.loads(Experiments().response("/api/evolution")[1])["pointing"] == data["summary"]


def test_complete_pairing_and_statistics_of_shape_study():
    sample = read("sensitivity")
    groups = ("regular", "varied", "scice", "relief")
    rows = sample["rows"]
    lookup = {(r["case"], r["seed"], r["scenario"]): r for r in rows}
    assert len(lookup) == len(rows)
    assert lookup.keys() == set(product(CASES, range(42, 54), groups))
    assert len({r["solver"] for r in rows if r["scenario"] != "scice"}) == 1
    assert len(sample["summary"]) == len(groups) * len(CASES)
    for case in CASES:
        for seed in range(42, 54):
            assert len({lookup[case, seed, g]["iwc"] for g in groups}) == 1
        for group in groups:
            expected = summarize(rows, case, group)
            record = next(
                x for x in sample["summary"] if x["case"] == case and x["scenario"] == group
            )
            assert record.keys() == expected.keys()
            for k, v in expected.items():
                if isinstance(v, float):
                    assert record[k] == pytest.approx(v, rel=1e-12)
                else:
                    assert record[k] == v
            assert expected["S_batch_se_sr"] > 0
            assert expected["S_sr"] == pytest.approx(
                expected["alpha_km_inv"] / expected["beta_km_inv_sr_inv"]
            )


def test_mass_controls_compare_the_same_particles_and_preserve_the_retrieval_baseline():
    sample = read("mass")
    rows = sample["rows"]
    sources = ("acm", "oap", "raw")
    lookup = {(r["case"], r["seed"], r["scenario"]): r for r in rows}
    assert len(lookup) == len(rows) == 72
    assert lookup.keys() == set(product(CASES, range(42, 54), sources))
    assert len({r["solver"] for r in rows}) == 1
    assert len(sample["summary"]) == 6
    for ref in read("sensitivity")["rows"]:
        if ref["scenario"] != "relief":
            continue
        case, seed = ref["case"], ref["seed"]
        a, o, r = (lookup[case, seed, s] for s in sources)
        assert r["diameter_scale"] == 1 and not r["calibrate"]
        assert a["calibrate"] and o["calibrate"]
        assert len({rec["geometry"] for rec in (a, o, r)}) == 3
        for k in (
            "geometry",
            "solver",
            "iwc",
            "alpha",
            "beta",
            "mie_Mm_inv_sr_inv",
            "ray_Mm_inv_sr_inv",
        ):
            assert a[k] == ref[k]
        stats = variability()[case]["all"]["aircraft_mass_mg_m3"]
        for pair in (a, o):
            assert pair["iwc"] / r["iwc"] == pytest.approx(pair["diameter_scale"] ** 3, rel=1e-12)
        assert o["iwc"] / a["iwc"] == pytest.approx(
            stats["oap"]["mean"] / stats["acm"]["mean"], rel=1e-12
        )
    for row in sample["summary"]:
        expected = mass_summary(rows, row["case"], row["scenario"])
        for k, value in expected.items():
            assert row[k] == (
                pytest.approx(value, rel=1e-12) if isinstance(value, float) else value
            )
    assert json.loads(Experiments().response("/api/evolution")[1])["mass"] == sample["summary"]


@pytest.mark.parametrize("case", CASES)
def test_depth_and_fov_controls_share_the_same_geometry(case):
    angles = read("angles")[case]
    paths = read("paths")[case]
    depth = read("depth")[case]
    assert [r["depth"] for r in depth] == [8, 10, 12]
    assert len({(r["geometry"], r["solver"]) for r in angles + depth}) == 1
    assert [r["mode"] for r in angles] == ["auto", "coarse", "half_phi", "flat"]
    assert all(r["single_photons"] == angles[0]["single_photons"] for r in angles)
    assert angles[-1]["mie_Mm_inv_sr_inv"] == pytest.approx(
        depth[1]["mie_moments_Mm_inv_sr_inv"], rel=1e-12
    )
    assert all(r["path_samples"] == 0 for r in angles)
    assert all(r["path_samples"] == Receiver().path_samples for r in depth)
    assert [r["path_samples"] for r in paths["gate"]] == [0, 256, 1024, 4096]
    for key in ("mie", "ray"):
        assert paths["gate"][0][key] == pytest.approx(angles[0][key + "_Mm_inv_sr_inv"], rel=1e-12)
    level = paths["flight_level"]
    assert abs(level["sobol"]["4096"]["relative_error"]) < 6e-5
    assert 0 < level["hankel"]["acceptance"] < 1
    np.testing.assert_allclose(
        level["sobol"]["4096"]["by_order"][0], level["hankel"]["by_order"][0], rtol=1e-12
    )


@pytest.mark.parametrize("case,variant", list(product(CASES, VARIANTS)))
def test_complete_archived_case_has_consistent_matrices_and_budgets(case, variant):
    archive = EXAMPLES / f"{case}{variant}.zip"
    data, files = load_experiment(archive)
    cfg = Experiment.parse(data["settings"])
    assert cfg.column.case == case
    assert data["profile_sha256"] == sha256(PROFILE.read_bytes()).hexdigest()
    with ZipFile(archive) as z:
        assert set(z.namelist()) >= {
            "EVOLUTION.md",
            "layers.csv",
            "channels.csv",
            "apparent.csv",
            "settings.json",
            "balance.csv",
        }
        assert json.loads(z.read("settings.json")) == asdict(cfg)
        assert len(z.read("aircraft_mass.csv").splitlines()) == 5
        assert ("optical_budget.csv" in z.namelist()) == (len(data["frames"]) > 1)
        assert b"acm_forward_mie_m_inv_sr_inv" in z.read("apparent.csv").splitlines()[0]
    for i, frame in enumerate(data["frames"]):
        assert abs(frame["balance"]["water_residual_kg_m2"]) < 1e-13
        assert abs(frame["balance"]["heat_residual_j_m2"]) < 1e-6
        np.testing.assert_allclose(frame["layer_budget"]["ice_residual_kg_m3"], 0, atol=1e-18)
        rx = frame["receiver"]
        np.testing.assert_allclose(
            np.sum(rx["by_order_photons"], axis=0), np.sum(rx["photons"], axis=0), rtol=1e-12
        )
        with np.load(BytesIO(files[f"cloud/t{i:03d}.npz"]), allow_pickle=False) as cloud:
            assert cloud["time_s"].item() == frame["time_s"]
            n = cloud["number_m3"]
            np.testing.assert_allclose(
                (n * cloud["mass_kg"]).sum(axis=1) * 1e6, frame["iwc_mg_m3"], rtol=1e-12
            )
        with np.load(BytesIO(files[f"optics/t{i:03d}.npz"]), allow_pickle=False) as op:
            x = op["cross_sections"]
            values = (n[..., None] * x).sum(axis=1) * 1e3
            for j, key in enumerate(("alpha_km_inv", "beta_km_inv_sr_inv")):
                np.testing.assert_allclose(values[:, j], frame[key], rtol=1e-12)
            if len(data["frames"]) > 1:
                if i == 0:
                    initial = n, x
                changes = optical_budget(*initial, n, x)
                for key, v in changes.items():
                    np.testing.assert_allclose(data["optical_budget"][i][key], v, rtol=1e-12)
                for key in ("alpha_km_inv", "beta_km_inv_sr_inv"):
                    np.testing.assert_allclose(
                        data["frames"][0][key]
                        + changes["number_" + key]
                        + changes["section_" + key],
                        frame[key],
                        rtol=1e-12,
                    )
        for j, layer in enumerate(frame["optical"]["layers"]):
            with np.load(BytesIO(files[f"mbs/t{i:03d}_z{j:02d}.npz"]), allow_pickle=False) as m:
                meta = json.loads(str(m["meta"]))
                assert meta["geometry_sha256"] == layer["geometry"]
                assert meta["executable_sha256"] == layer["solver"]
                concentration = n[j, m["id"]] * m["weight"]
                alpha = 2 * concentration @ m["projected_area_m2"]
                beta = 1e-12 * concentration @ m["matrix"][:, -1, 0, 0]
                assert alpha == pytest.approx(frame["alpha_km_inv"][j] * 0.001, abs=0, rel=2e-12)
                assert beta == pytest.approx(
                    frame["beta_km_inv_sr_inv"][j] * 0.001, abs=0, rel=2e-12
                )
            if cfg.optics.angular:
                with np.load(
                    BytesIO(files[f"cone/{layer['geometry']}.npz"]), allow_pickle=False
                ) as m:
                    assert json.loads(str(m["meta"]))["solver"] == layer["solver"]
                    check = 1e-12 * concentration @ m["iq_um2_sr"][:, 0, :, 0].mean(axis=-1)
                    assert check == pytest.approx(beta, abs=0, rel=3e-5)


def test_paired_angular_signals_have_identical_inputs_and_consistent_uncertainties():
    data = read("angular_series")
    baseline = {
        (r["case"], r["seed"]): r for r in read("sensitivity")["rows"] if r["scenario"] == "relief"
    }
    assert data["receiver"] == asdict(Receiver())
    assert set(data["moment_modes"]) == {"flat", "auto", "coarse", "half_phi"}
    assert len(data["rows"]) == len(baseline)
    for row in data["rows"]:
        ref = baseline.pop((row["case"], row["seed"]))
        for key in ("geometry", "solver", "depth", "count"):
            assert row[key] == ref[key]
        assert row["S_sr"] == pytest.approx(ref["alpha"] / ref["beta"], rel=1e-12)
        assert row["flat"]["ray"] == row["auto"]["ray"]
        assert row["flat_paths"]["ray"] == row["paths"]["ray"]
        for key in ("mie", "ray"):
            assert row["flat"][key] == pytest.approx(ref[key + "_moments_Mm_inv_sr_inv"], rel=1e-12)
            assert row["flat_paths"][key] == pytest.approx(ref[key + "_Mm_inv_sr_inv"], rel=1e-12)
    catalog = json.loads(Experiments().response("/api/evolution")[1])
    assert catalog["angular_series"] == data["summary"]
    for case in CASES:
        summary = data["summary"][case]
        assert summary["batches"] == 12
        expected = summarize_angular(data["rows"], case)
        for key in ("mie", "fixed_mie", "difference_mie", "ray"):
            assert summary[key] == pytest.approx(expected[key], rel=1e-12)
        for key in (
            "mie",
            "difference_mie",
            "ray",
            "difference_ray",
            "fixed_mie",
            "angular_effect",
        ):
            assert summary["paths"][key] == pytest.approx(expected["paths"][key], rel=1e-12)


def test_batched_parcels_match_separate_closed_cells():
    from dataclasses import replace
    from cirrus.column import Column, ColumnConfig
    from cirrus.column_air import profile
    from scripts.validate_humidity import independent_parcels

    base = ColumnConfig(case="verify2", cells=1, count=64, boundary="closed", duration_s=10)
    cfgs = [replace(base, source=key) for key in ("xmet", "faam_q", "faam_e", "legacy")]
    states = [profile(cfg) for cfg in cfgs]
    result = independent_parcels(
        base, *(np.array([getattr(s, k)[0] for s in states]) for k in ("t", "p", "rhi"))
    )
    for i, cfg in enumerate(cfgs):
        c = Column(cfg)
        before = c.snapshot()
        after = c.advance(cfg.duration_s)
        expected = 100 * (after.ice[0] / before.ice[0] - 1)
        assert result["ice_change_pct"][i] == pytest.approx(expected, abs=1e-10)
        assert result["final_rhi_pct"][i] == pytest.approx(100 * after.rhi[0], abs=1e-10)
        assert result["heating_k"][i] == pytest.approx(after.t[0] - before.t[0], abs=1e-10)


def test_control_exports_match_sources_and_numerical_averages():
    import csv
    from cirrus.column_air import columns

    catalog = json.loads(Experiments().response("/api/evolution")[1])
    mime, content = Experiments().response("/api/evolution/verification.zip")
    assert mime == "application/zip"
    with ZipFile(BytesIO(content)) as z:

        def rows(path):
            return list(csv.DictReader(z.read(path).decode().splitlines()))

        assert len(rows("summary.csv")) == 8
        assert len(rows("mass_summary.csv")) == 6
        assert len(rows("mass_rows.csv")) == 72
        assert len(rows("pointing_summary.csv")) == 10
        assert len(rows("pointing_rows.csv")) == 120
        particles = rows("particles.csv")
        assert len(particles) == 96
        for line in particles:
            assert float(line["S_sr"]) == pytest.approx(
                float(line["alpha_km_inv"]) / float(line["beta_km_inv_sr_inv"])
            )
        assert len(rows("angles.csv")) == 24 * 6
        assert json.loads(z.read("results/column/multiscatter.json")) == catalog["multiscatter"]
        assert catalog["comparison_pdf"]
        media, chart = Experiments().response("/api/evolution/comparison.pdf")
        assert media == "application/pdf" and chart.startswith(b"%PDF-")
        assert z.read("results/column/comparison.pdf") == chart
        assert z.read("results/column/comparison.png").startswith(b"\x89PNG")
        assert json.loads(z.read("data/columns.json")) == columns()
        assert z.read("EVOLUTION.md") == (EXAMPLES.parents[1] / "EVOLUTION.md").read_bytes()
        table = rows("results/column/humidity_records.csv")
    assert len(table) == 4 * sum(columns()[case]["all"]["records"] for case in CASES)
    humidity = catalog["humidity"]
    assert humidity["sha256"] == columns()["sha256"]
    for case in CASES:
        ref = {r["source"]: r["ice_change_pct"] for r in catalog["checks"][case]["humidity_closed"]}
        for study in humidity[case]:
            key = study["source"]
            assert study["mean_profile_change_pct"] == pytest.approx(ref[key], abs=1e-12)
            selected = [r for r in table if r["case"] == case and r["source"] == key]
            assert len(selected) == study["records"]
            assert len(set(r["profile_id"] for r in selected)) == columns()[case]["all"]["profiles"]
            changes = np.array([float(r["ice_change_pct"]) for r in selected])
            assert changes.mean() == pytest.approx(study["mean_change_pct"], abs=1e-12)
            assert np.count_nonzero(changes < 0) == study["sublimation"]
            assert np.count_nonzero(changes > 0) == study["growth"]
            if key != "legacy":
                assert study["sublimation"] == columns()[case]["pair_below_saturation"][key]
            assert study["max_abs_water_residual_kg_m3"] < 1e-16
