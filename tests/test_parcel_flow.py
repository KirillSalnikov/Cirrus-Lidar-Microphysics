"""Transport independent of any ice closure."""

import numpy as np
import pytest

from cirrus.air import Air
from cirrus.parcel_flow import (
    PeriodicFlow,
    divergence,
    gather,
    scatter,
    motion,
    response_times,
    relax,
    sample_locations,
    scalar_step,
    stencil,
    variation,
    wrap,
)
from cirrus.physics import drag, fall_speed


@pytest.mark.parametrize("grid", [8, 11, 16, 25])
def test_velocity_solenoidal_rms_and_faces(grid):
    L = 0.2
    f = PeriodicFlow(L, grid, 1e-3, 3e-5, 42)
    t = 7.1
    xyz = np.indices((grid,) * 3).reshape((3, -1)).T * (L / grid)
    u = f.air_speed(xyz, t)
    assert np.mean(u, axis=0) == pytest.approx(np.zeros(3), abs=1e-14)
    assert np.mean((u * u).sum(axis=1)) == pytest.approx(f.rms**2, rel=1e-12)
    np.testing.assert_allclose(u, f.air_speed(xyz + [-L, L, 2 * L], t), atol=2e-15)
    faces = f.faces(t)
    assert np.max(abs(divergence(faces, L / grid))) < 2e-13
    # Compare one face with direct quadrature in physical space.
    x, w = np.polynomial.legendre.leggauss(12)
    uv = np.array(np.meshgrid(x, x)).reshape(2, -1).T
    for axis in range(3):
        q = np.insert((uv + 1) / 2, axis, 1, axis=1)
        pts = (q + np.array([3, 5, 7])) * L / grid
        integral = f.air_speed(pts, t)[:, axis] @ np.outer(w, w).ravel() / 4
        assert integral == pytest.approx(faces[3, 5, 7, axis], abs=1e-14)


def test_periodic_assignment_is_conservative_and_adjoint():
    rng = np.random.default_rng(42)
    x = rng.random((555, 3)) - 0.5
    x[:3] = [[0, 0.2, 0], [0.2, 0.2, 0.2], [0, 0, 0]]
    scheme = stencil(x, 12, 0.2)
    y = rng.normal(size=len(x))
    f = rng.normal(size=(12,) * 3)
    v = gather(f, scheme)
    assert v[1] == pytest.approx(v[0])
    assert v[2] == pytest.approx(v[0])
    s = scatter(y, scheme, 12)
    assert s.sum() == pytest.approx(y.sum(), abs=1e-13)
    assert v @ y == pytest.approx((s * f).sum(), abs=1e-13)
    assert wrap(np.array([-1e-20, 0.2, 0]), 0.2).tolist() == [0, 0, 0]
    assert np.min(scheme[1]) >= 0
    np.testing.assert_allclose(scheme[1].sum(axis=1), 1)
    assert not scatter(np.zeros(0), stencil(x[:0], 8, 0.2), 8).any()


def test_scalars_conservation_no_new_extrema():
    rng = np.random.default_rng(47)
    L = 0.2
    n = 12
    h = L / n
    f = PeriodicFlow(L, n, 0.004, 3e-5, 17)
    y = rng.random((n, n, n, 2))
    diff = np.array([5e-5, 4e-5])
    dt = 0.4 / (f.peak.sum() / h + 6 * max(diff) / h**2)
    sums = y.sum(axis=(0, 1, 2))
    z = np.ones_like(y)
    for k in range(15):
        u = f.faces((k + 0.5) * dt)
        z = scalar_step(z, u, diff, h, dt)
        y = scalar_step(y, u, diff, h, dt)
        assert y.min() >= 0 and y.max() <= 1
    np.testing.assert_allclose(z, 1, atol=2e-14, rtol=0)
    np.testing.assert_allclose(y.sum(axis=(0, 1, 2)), sums, rtol=5e-15)


def test_decay_of_sine_converges_with_refinement():
    diff = np.array([0.00005, 0.000035])
    errors = []
    for n in (8, 16, 32):
        h = 0.2 / n
        y = np.broadcast_to(
            np.cos((np.arange(n) + 0.5) * 2 * np.pi / n)[:, None, None, None], (n, n, n, 2)
        ).copy()
        initial = y.copy()
        dt = 0.25 * h * h / diff.max() / 6
        steps = int(np.ceil(1 / dt))
        for _ in range(steps):
            y = scalar_step(y, None, diff, h, 1 / steps)
        exact = initial * np.exp(-diff * (2 * np.pi / 0.2) ** 2)
        errors.append(np.max(abs(y - exact)))
    assert np.max(np.array(errors[1:]) / errors[:-1]) < 0.28


def test_response_matches_derivative_and_zero_flow():
    air = Air(228.0, 27000.0, 10000.0, 0.02)
    d = np.array([1e-5, 1e-4, 1e-3])
    area = 0.6 * d**2
    m = 200 * d**3
    vt = fall_speed(air, d, m, area)
    tau = response_times(vt, d, air)
    dv = 1e-5 * vt
    deriv = (drag(air, d, area, vt + dv) - drag(air, d, area, vt - dv)) / (2 * dv)
    np.testing.assert_allclose(tau[:, 2], -m / deriv, rtol=3e-10)
    flow = PeriodicFlow(0.2, 12, 0, 3e-5, 42)
    v = np.zeros((3, 3))
    v[:, 2] = -vt
    assert flow.faces(0) is None
    v1, dx = motion(flow, 10.0, np.zeros_like(v), v, vt, tau, 2.1)
    np.testing.assert_allclose(v1, v)
    np.testing.assert_allclose(dx, 2.1 * v)
    v1, dx = relax(v, 0.0, tau, 1e-15)
    np.testing.assert_allclose(dx, 1e-15 * v, rtol=1e-11)


def test_motion_converges_for_same_continuous_forcing():
    f = PeriodicFlow(0.2, 16, 0.003, 3e-5, 31)
    vt = np.array([0.01, 0.18])
    tau = np.array([[0.001, 0.001, 0.0009], [0.017, 0.017, 0.013]])

    def final(n):
        x = np.array([[0.04, 0.013, 0.072], [0.1, 0.19, 0.018]])
        v = f.air_speed(x, 0.0)
        v[:, 2] -= vt
        dt = 0.2 / n
        for i in range(n):
            v, dx = motion(f, dt * i, x, v, vt, tau, dt)
            x += dx
        return x

    exact = final(512)
    err = [np.linalg.norm(final(n) - exact) for n in (12, 24, 48)]
    assert err[1] < 0.5 * err[0] and err[2] < 0.5 * err[1]


def test_clustering_changes_occupation_at_fixed_number():
    rng = np.random.default_rng(123)
    L = 0.2
    y = variation(10, 12)
    assert abs(y.mean()) < 1e-12 and abs(y.std() - 1) < 1e-12

    def variance(c):
        x = sample_locations(rng, 15000, L, c, 21)
        assert x.shape == (15000, 3) and np.all((0 <= x) & (x < L))
        return np.var(np.histogramdd(x, 8, range=[(0, L)] * 3)[0])

    assert variance(1.0) > 10 * variance(0)
