"""Read-only settings previews agree with the solvers without replacing defaults."""

import json
from urllib.parse import urlencode

import numpy as np
import pytest

from cirrus.column_optics import OpticsConfig
from cirrus.column import ColumnConfig, flight_population
from cirrus.column_air import profile
from cirrus.evolution import Experiment, calculate
from cirrus.parcel_model import ParcelConfig
from cirrus.spacing import poisson_mean
from cirrus.web import response


def preview(mode, **kwargs):
    query = urlencode({"mode": mode, **kwargs}).lower()
    mime, payload = response("/api/initial", query)
    assert mime.startswith("application/json")
    return json.loads(payload)


@pytest.mark.parametrize("case", ["verify2", "verify6"])
@pytest.mark.parametrize(
    "values",
    [
        {},
        dict(offset_m=-200, source="faam_q", selection="converged", mass_source="oap"),
        dict(offset_m=310.5, concentration_l=80, delta_t_k=1.5, wind_m_s=0.3),
        dict(offset_m=-200, concentration_l=100, uniform=True, rhi_pct=105, delta_t_k=-1),
        dict(offset_m=200, vertical="constant", calibrate=False, rhi_pct=0, wind_m_s=0),
    ],
)
def test_local_conditions_and_automatic_oap_median(case, values):
    cfg = ParcelConfig(case=case, **values)
    air, i = cfg.profile()
    pop = flight_population(cfg, air.obs)
    v = preview("parcel", case=case, **values)
    assert v["local_l"] == pytest.approx(air.n[i] / 1000)
    assert v["median_um"] == pytest.approx(pop.quantile_um([0.5])[0])
    assert v["reference_neighbor_mm"] == pytest.approx(poisson_mean(air.n[i]) * 1000)
    assert v["initial_rhi_pct"] == pytest.approx(air.rhi[i] * 100, abs=1e-10)
    assert v["initial_temperature_k"] == pytest.approx(air.t[i])
    assert v["local_wind_m_s"] == pytest.approx(air.wind[i])
    assert v["pressure_pa"] == pytest.approx(air.p[i])
    # Restoring automatic mode must return to the observations, even after
    # editing an explicit zero, a vertical wind or the humidity.
    assert v["concentration_l"] == pytest.approx(air.obs["n_m3"] / 1000)
    assert v["wind_m_s"] == pytest.approx(air.obs["wind_m_s"])
    clean = {k: x for k, x in values.items() if k not in ("rhi_pct", "wind_m_s", "delta_t_k")}
    initial, _ = ParcelConfig(case=case, **clean).profile()
    assert v["rhi_pct"] == pytest.approx(initial.rhi[i] * 100)


@pytest.mark.parametrize("case", ["verify2", "verify6"])
@pytest.mark.parametrize(
    "values",
    [
        dict(cells=4, dz_m=80, boundary="closed", source="faam_e"),
        dict(cells=5, dz_m=100, selection="converged", delta_t_k=-0.7),
        dict(cells=1, dz_m=20, rhi_pct=90.0, uniform=True),
    ],
)
def test_column_profile_and_optical_path_match_a_real_return(case, values):
    c = ColumnConfig(case=case, duration_s=0, count=32, **values)
    a = profile(c)
    v = preview("column", case=case, **values)
    if c.rhi_pct is None and not c.delta_t_k:
        flight = np.interp(a.obs["altitude_m"], a.z, a.rhi)
        assert v["rhi_pct"] == pytest.approx(flight * 100)
    assert v["initial_min_pct"] == pytest.approx(a.rhi.min() * 100)
    assert v["initial_max_pct"] == pytest.approx(a.rhi.max() * 100)
    assert v["wind_m_s"] == (0 if c.boundary == "closed" else a.obs["wind_m_s"])
    # The input is a vertical optical depth. Do not compare it to a slant path.
    cfg = Experiment(column=c, optics=OpticsConfig(tilt_deg=0))
    rx = calculate(cfg)["frames"][0]["receiver"]
    assert v["above_tau"] == pytest.approx(rx["tau_top_ice"])
    assert v["halo_um"] == pytest.approx(rx["upper_equivalent_radius_um"])


@pytest.mark.parametrize(
    "query",
    [
        "",
        "mode=ice",
        "mode=parcel&case=test",
        "mode=column&cells=3.1",
        "mode=parcel&concentration_l=0",
        "mode=column&offset_m=1",
        "mode=parcel&uniform=0",
        "mode=parcel&calibrate=False",
        "mode=parcel&offset_m=nan",
        "mode=column&cells=10&dz_m=100",
        "mode=column&cells=1&cells=2",
        "mode=parcel&offset_m=501",
        "mode=parcel&wind_m_s=inf",
        "mode=column&rhi_pct=-1",
    ],
)
def test_reject_invalid_profile(query):
    with pytest.raises(ValueError):
        response("/api/initial", query)


def test_triangles_preview_checks_the_actual_3d_work_limit():
    full = preview("parcel", growth="mesh")
    assert "треугольниках" in full["work_error"]
    small = preview(
        "parcel", growth="mesh", width_m=0.08, duration_s=0.1, dt_s=0.02, grid=8, frames=4
    )
    assert "work_error" not in small
    assert small["local_l"] == full["local_l"]
    assert small["median_um"] == full["median_um"]


def test_unphysical_humidity_after_cooling_keeps_the_reset_value_available():
    cold = preview("parcel", rhi_pct=180, delta_t_k=-3)
    assert cold["air_error"]
    assert "initial_rhi_pct" not in cold
    assert cold["rhi_pct"] == preview("parcel")["rhi_pct"]
