from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad

from cirrus.atlid import Receiver
from cirrus.column_optics import tabulated
from cirrus.geometry import Shapes
from cirrus.parcel_model import Parcel, ParcelConfig
from cirrus.parcel_optics import gaussian, attenuation, local_beam, diagnose, atlid_cube, scan


@pytest.mark.parametrize("w", [0.001, 0.025, 0.1])
def test_periodic_gaussian_is_normalized_and_scan_conserves_at_all_widths(w):
    L = 0.2
    assert quad(lambda u: gaussian(u, w, L), -0.1, 0.1, points=[0])[0] == pytest.approx(
        1, rel=1e-11
    )
    assert gaussian(-0.099, w, L) == pytest.approx(gaussian(0.101, w, L))
    x = np.array([[-0.1, -0.1], [0.09999, -0.01], [0.021, 0.001]])
    beta = np.array([1.0, 2.0, 3.0])
    for m in (8, 32, 55):
        z = scan(x, beta, w, L, pixels=m)
        assert np.min(z) >= 0
        assert np.mean(z) == pytest.approx(beta.sum() / L**3, rel=1e-13)


def test_scanned_beam_peak_and_moving_axis():
    x = np.array([[0.045, -0.025]])
    z = scan(x, np.array([1.0]), 0.02, 0.2, pixels=20)
    assert np.unravel_index(z.argmax(), z.shape) == (7, 14)
    expected = quad(lambda u: gaussian(u, 0.02, 0.2), -0.005, 0.005)[0] ** 2 / 0.01**2 / 0.2
    assert z[7, 14] == pytest.approx(expected)


def test_depth_order_transmission_and_exact_slab():
    z = np.array([0.01, 0.04, 0.05, -0.03, 0.04, 0.0])
    tau = np.array([0.01, 0.4, 0.7, 0.5, 0.13, 0.0])
    t = attenuation(z, tau)
    assert t[1] == t[4]
    assert np.all(np.diff(t[np.argsort(z)]) >= 0)
    assert t @ tau == pytest.approx(0.5 * (1 - np.exp(-2 * tau.sum())))
    np.testing.assert_array_equal(attenuation(z, np.zeros_like(z)), 1.0)


def test_local_backscatter_compared_to_analytic_slab():
    x = np.array([[0, 0, 0.03], [0, 0, -0.01], [0.001, 0.005, 0.01]])
    ext = np.array([1e-6, 1e-4, 2e-6])
    w, tau, a, b = local_beam(x, 0.2, 0.025, [0.0, 0.0], ext, 0.03 * ext, 0.01 * ext)
    assert w[0] == pytest.approx(2 / np.pi / 0.025**2)
    assert a.sum() == pytest.approx(0.03 * (-np.expm1(-2 * tau.sum())) / 0.4)
    np.testing.assert_allclose(a, 3 * b)


@pytest.mark.parametrize("case", ["verify2", "verify6"])
def test_scice_consistent_with_column_and_position_independent_bulk(case):
    cfg = ParcelConfig(case=case, cluster=0.0)
    parcel = Parcel(cfg)
    o = diagnose(parcel)
    b = diagnose(Parcel(replace(cfg, cluster=1.5)))
    s = parcel.p.s
    snap = SimpleNamespace(
        shapes=Shapes(*(q[None, :] for q in (s.kind, s.d, s.r, s.q))),
        area=parcel.p.area[None, :],
        number=np.full((1, len(s)), 1 / parcel.volume),
    )
    optic = tabulated(snap)
    assert o.summary["alpha_m_inv"] == pytest.approx(optic.alpha[0])
    assert o.summary["beta_m_inv_sr_inv"] == pytest.approx(optic.beta[0])
    assert o.summary["beta_m_inv_sr_inv"] == b.summary["beta_m_inv_sr_inv"]
    assert (
        abs(b.summary["probe_return_m_inv_sr_inv"] / o.summary["probe_return_m_inv_sr_inv"] - 1)
        > 0.05
    )
    assert o.summary["probe_return_m_inv_sr_inv"] <= o.summary["probe_thin_m_inv_sr_inv"]
    assert 0 < o.summary["probe_effective_count"] <= len(s)
    assert 0 < o.summary["atlid_cube_photons"] < 1e-3
    assert o.summary["atlid_cube_photons"] == pytest.approx(
        b.summary["atlid_cube_photons"], rel=1e-3
    )


def test_atlid_beam_range_gate_energy_and_optical_path():
    frame = Parcel(ParcelConfig())
    x = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 200.0], [18.0, 0.0, 0.0]])
    ext = np.zeros(3)
    co = np.full(3, 1e-9)
    cross = np.full(3, 2e-10)
    r = Receiver(pulse_ns=0.0, molecular=False, above_tau=0.0, energy_mj=25.0)
    a, b, meta = atlid_cube(frame, x, ext, co, cross, r)
    assert a[0] > 0 and a[1] == a[2] == 0
    assert b[0] == pytest.approx(0.2 * a[0])
    u, v, _ = atlid_cube(frame, x, ext, co, cross, replace(r, energy_mj=50.0, extra_tau=0.5))
    # Extra attenuation uses the slant depth near 3 degrees off nadir.
    assert u[0] / a[0] == pytest.approx(2 / np.e, rel=0.002)
    assert 6 < meta["atlid_radius_m"] < 8
    assert 380e3 < meta["atlid_range_m"] < 390e3


def test_empty_optical_volume():
    cfg = ParcelConfig(concentration_l=1e-6, calibrate=False)
    a = Parcel(cfg)
    assert a.n0 == 0
    o = diagnose(a)
    for name in (
        "alpha_m_inv",
        "beta_m_inv_sr_inv",
        "probe_effective_count",
        "atlid_cube_photons",
        "probe_return_m_inv_sr_inv",
        "outside_table",
    ):
        assert o.summary[name] == 0
    assert not o.raster.any()
