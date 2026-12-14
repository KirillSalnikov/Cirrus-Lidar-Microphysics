"""The isolated viewer uses the cloud geometry, scale and surface solver."""

import json
from urllib.parse import urlencode

import numpy as np
import pytest
from scipy.spatial.distance import pdist

from cirrus.air import RHO_ICE
from cirrus.evolution import inspect_surface, load_experiment
from cirrus.evolution_web import example_path
from cirrus.forms import forms_catalog, inspect_form
from cirrus.habits import LABELS, NAMES, PAIR, ROSETTE
from cirrus.morphology import measure
from cirrus.web import response


def check_surface(data):
    v = np.array(data["vertices_um"])
    a, b, c = v.transpose(1, 0, 2)
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    assert np.all(area > 0)
    assert area.sum() == pytest.approx(data["surface_um2"])
    assert pdist(v.reshape(-1, 3)).max() == pytest.approx(data["chord_um"])
    volume, center = measure(v)
    assert np.allclose(center, 0, atol=1e-8)
    assert data["volume_um3"] == pytest.approx(volume)
    assert data["mass_ng"] == pytest.approx(volume * RHO_ICE * 1e-6)
    assert "flux_error" not in data
    for name in ("normal_nm_s", "sigma_pct", "basal_fraction"):
        assert len(data[name]) == len(v)
    assert np.all(
        (0 <= np.asarray(data["basal_fraction"])) & (np.asarray(data["basal_fraction"]) <= 1)
    )
    mdot = RHO_ICE * (area @ data["normal_nm_s"]) * 1e-6
    assert data["growth_pg_s"] == pytest.approx(mdot)
    assert data["capacitance_um"] > 0
    json.dumps(data, allow_nan=False)


def test_forms_page_catalog_and_dependencies():
    mime, page = response("/forms", "")
    assert mime.startswith("text/html") and b"/forms.js" in page
    for asset in (
        "forms.js",
        "forms.css",
        "crystal.js",
        "crystal.css",
        "raster.js",
        "settings.js",
        "settings.css",
        "help.js",
        "help.css",
        "physics.js",
        "guidance.js",
    ):
        mime, body = response("/" + asset, "")
        assert mime.startswith("text/") and len(body)
    catalog = json.loads(response("/api/forms", "")[1])
    assert [f["name"] for f in catalog["families"]] == list(LABELS)
    assert [f["key"] for f in catalog["families"]] == list(NAMES)
    assert set(catalog["air"]) == {"verify2", "verify6"}
    example = json.loads(response("/api/form", "")[1])
    assert example["kind"] == ROSETTE
    assert example == inspect_form("")


@pytest.mark.parametrize("kind", range(len(NAMES)))
def test_one_reference_and_one_perturbed_crystal_per_family(kind):
    family = forms_catalog()["families"][kind]
    base = inspect_form(f"kind={kind}")
    assert np.allclose(base["vertices_um"], family["vertices_um"])
    assert base["diameter_um"] == pytest.approx(base["chord_um"])
    assert base["growth_pg_s"] > 0
    varied = inspect_form(f"kind={kind}&varied=true&roughness_deg=2&seed=37&index=91")
    for d in (base, varied):
        check_surface(d)
    assert varied["mass_ng"] == pytest.approx(base["mass_ng"])
    assert varied["surface_um2"] != pytest.approx(base["surface_um2"])
    assert varied["fall_mm_s"] == base["fall_mm_s"]


@pytest.mark.parametrize("rh, sign", [(80, -1), (100, 0), (115, 1)])
def test_humidity_sign_temperature_and_wind(rh, sign):
    d = inspect_form(f"kind=4&rhi_pct={rh}&wind_m_s=-0.2&case=verify2")
    check_surface(d)
    assert np.sign(d["growth_pg_s"]) == np.sign(d["heating_mk"]) == sign
    assert d["vertical_mm_s"] == pytest.approx(-200 - d["fall_mm_s"])
    assert d["fall_mm_s"] > 0
    assert np.all(sign * np.array(d["normal_nm_s"]) >= 0)


def test_thin_aggregate_flux_uses_matching_subdivided_mesh():
    query = f"kind={PAIR}&diameter_um=100&r=0.01&q=0.55&rhi_pct=105&basal=15"
    d = inspect_form(query)
    check_surface(d)
    assert d["growth_pg_s"] > 0
    assert d["refined"]
    assert len(d["vertices_um"]) == 4 * len(forms_catalog()["families"][PAIR]["vertices_um"])


def test_editable_copy_of_a_saved_irregular_surface():
    path = example_path("example-verify6-mesh")
    if not path.is_file():
        pytest.skip("Optional mesh example not installed")
    raw, files = load_experiment(path)
    v = inspect_surface(raw, files, 0, 0)
    fields = ("kind", "diameter_um", "q", "seed", "varied", "roughness_deg", "basal", "prism")
    query = {key: v[key] for key in fields}
    query.update(
        r=v["aspect"],
        index=v["id"],
        temperature_k=v["air_temperature_k"],
        pressure_hpa=v["pressure_pa"] / 100,
        rhi_pct=100 + v["ambient_sigma_pct"],
        varied=str(v["varied"]).lower(),
    )
    d = inspect_form(urlencode(query))
    check_surface(d)
    assert np.allclose(d["vertices_um"], v["vertices_um"])
    assert np.allclose(d["normal_nm_s"], v["normal_nm_s"])
    assert d["chord_um"] == pytest.approx(v["chord_um"])
    assert d["growth_pg_s"] == pytest.approx(v["mdot_kg_s"] * 1e15)


@pytest.mark.parametrize(
    "query",
    [
        "kind=8",
        "kind=-1",
        "kind=1&kind=1",
        "kind=2&q=0.5",
        "kind=5&r=0.5",
        "diameter_um=0",
        "diameter_um=NaN",
        "diameter_um=inf",
        "seed=1.5",
        "index=-1",
        "rhi_pct=200",
        "wind_m_s=4",
        "temperature_k=235.2",
        "roughness_deg=6",
        "pressure_hpa=0",
        "varied=1",
        "prism=2",
        "basal=4",
        "case=unknown",
        "filename=test",
    ],
)
def test_bad_form_request(query):
    with pytest.raises(ValueError):
        response("/api/form", query)


def test_geometry_is_still_available_outside_the_surface_models_temperature_range():
    from cirrus.forms import inspect_mesh

    shape = PAIR, 0.0004, 0.2, 0.72
    d = inspect_mesh(shape, 218, 30000, 0.03, basal=1, prism=3, seed=3, index=2, varied=False)
    assert d["flux_error"] and "mdot_kg_s" not in d and "normal_nm_s" not in d
    assert len(d["vertices_um"]) == len(d["basal_fraction"])
    assert d["chord_um"] == pytest.approx(400.0)
