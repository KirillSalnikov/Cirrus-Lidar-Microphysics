"""Location integration independent of the moment and angular approximations."""

from dataclasses import replace
from itertools import product
import threading

import numpy as np
import pytest

from cirrus.atlid import Receiver, overlap, simulate
from cirrus.column import Column, ColumnConfig
from cirrus.column_optics import OpticsConfig, tabulated
from cirrus.paths import Screens, path_quadrature
from scripts.check_paths import hankel


def test_distinct_forward_heights_against_exact_binomial_mixture():
    # A dyadic 1:3 probability ensures all combinations up to j=3 are
    # represented by the scrambled net. Brute force here has at most 8 cases.
    screens = Screens(np.array([0.25, 0.75]), np.array([-2.0, -5.0]), np.array([0.1, 0.4]))
    w, fov = 2.0, 3.0
    result, curves, tail = path_quadrature(
        screens, np.array([0.0]), np.array([1.0]), np.array([w]), np.array([fov]), 4, 4096
    )
    assert curves is None and tail is None
    expected = []
    for j in range(4):
        values = []
        for selection in product(range(2), repeat=j):
            dispersion = sum(screens.location[i] ** 2 * screens.width2[i] for i in selection)
            values.append(
                np.prod([screens.depth[i] for i in selection]) * overlap(fov, w, dispersion)
            )
        expected.append(sum(values))
    np.testing.assert_allclose(result[:, 0], expected, atol=2e-14)
    np.testing.assert_allclose(hankel(screens, fov, w, 4), expected, atol=2e-14)


def test_one_screen_angular_return_matches_closed_conditional_integral():
    dist = np.array([0.0, 2.0, 4.0])
    width = 0.003**2
    screens = Screens(np.array([1.0]), np.array([-1000.0]), np.array([width]))
    w, fov = np.full(3, 3.0), np.full(3, 4.0)
    tau = np.ones(3)
    b2 = 0.002**2
    angles = np.linspace(0, 0.02, 2001)
    curve = np.exp(-(angles**2) / b2)
    iq = np.stack((curve, curve * 0.4), axis=-1)[None, :, :]
    calc = path_quadrature(
        screens, dist, tau, w, fov, 3, 4096, angular=(angles, iq, np.zeros(3, dtype=int))
    )
    accepted, scattering, tail = calc
    assert 0 < tail < 0.0001
    for j in range(3):
        vy = width * j
        cov = vy * (dist + 1000)
        vx = w**2 / 2 + vy * (dist + 1000) ** 2
        expected = -np.expm1(-(fov**2) / vx)
        weighted = -np.expm1(-(fov**2) / (vx - cov**2 / (vy + b2))) / (1 + vy / b2)
        np.testing.assert_allclose(accepted[j], expected, rtol=1e-14)
        np.testing.assert_allclose(scattering[j, :, 0] * expected, weighted, atol=0.0005)
        np.testing.assert_allclose(scattering[j, :, 1], 0.4 * scattering[j, :, 0], rtol=1e-13)


def test_half_slice_and_clear_air():
    centers = np.array([0.0, 1.0, 2.0])
    depth = np.array([0.0, 1.0, 2.0])
    screens = Screens(depth, centers, np.array([100.0, 1.0, 2.0]))
    accepted, _, _ = path_quadrature(
        screens, centers, np.cumsum(depth) - depth / 2, np.ones(3), np.ones(3), 2, 256
    )
    direct = overlap(1.0, 1.0)
    np.testing.assert_allclose(accepted[0], direct)
    np.testing.assert_allclose(accepted[1], [direct, direct, (direct + overlap(1.0, 1.0, 1.0)) / 2])


def test_sobol_deterministic_and_independent_of_noise_and_cancellation():
    c = Column(ColumnConfig(cells=1, count=16, case="verify6"))
    state = c.snapshot()
    op = tabulated(state)
    r = Receiver(orders=5, path_samples=0)
    o = OpticsConfig()
    baseline = simulate(c, state, op, o, r)
    rx = replace(r, path_samples=256)
    trial = simulate(c, state, op, o, rx)
    assert trial["path_samples"] == 256 and trial["multiple_share"] > baseline["multiple_share"]
    np.testing.assert_array_equal(baseline["single_photons"], trial["single_photons"])
    other = simulate(c, state, op, o, replace(rx, orders=7, noise_seed=21))
    np.testing.assert_allclose(trial["by_order_photons"], other["by_order_photons"][:5], rtol=2e-15)
    stop = threading.Event()
    stop.set()
    with pytest.raises(InterruptedError):
        simulate(c, state, op, o, rx, cancel=stop)
    for n in (False, 128, 3.5, 65536):
        with pytest.raises(ValueError):
            Receiver(path_samples=n)
    single = simulate(c, state, op, o, replace(rx, orders=1))
    assert single["path_samples"] == 0
    np.testing.assert_allclose(single["photons"], trial["single_photons"], rtol=2e-15)


def test_path_integration_with_constant_angular_table_preserves_stokes():
    c = Column(ColumnConfig(cells=1, count=16, case="verify2"))
    state = c.snapshot()
    op = tabulated(state)
    iq = np.stack((op.beta, op.beta_co - op.beta_cross), axis=-1)
    op.cone_iq = np.broadcast_to(iq[:, None, None, :], (1, 21, 2, 2))
    op.cone_rad = np.linspace(0, 0.02, 21)
    opt = OpticsConfig(engine="mbs", angular=True)
    r = Receiver(orders=4, path_samples=256, forward_flip=0.15)
    angle = simulate(c, state, op, opt, r)
    flat = simulate(c, state, op, opt, replace(r, cone_mode="flat"))
    np.testing.assert_allclose(angle["by_order_photons"], flat["by_order_photons"], rtol=1e-13)
    assert angle["max_cone_tail_probability"] > 0
