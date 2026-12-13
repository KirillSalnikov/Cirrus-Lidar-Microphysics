"""Dilute, isothermal parcel with orientation-averaged drag."""

import numpy as np

from .air import RHO_ICE, RV, G, saturation_ice
from .geometry import properties

C0, DELTA = 0.35, 8.0


def fall_speed(air, d, mass, area):
    """Positive down relative to air. Heymsfield & Westbrook (2010), plus buoyancy."""
    rho, mu = air.density, air.viscosity
    ar = 4 * area / (np.pi * d * d)
    weight = mass * G * (1 - rho / RHO_ICE)
    x = 8 * weight * rho / (np.pi * mu * mu * np.sqrt(ar))
    y = 4 * np.sqrt(x / C0) / DELTA**2
    re = (DELTA / 2 * y / (np.sqrt(1 + y) + 1)) ** 2
    return mu * re / (rho * d)


def drag(air, d, area, slip):
    """Signed resisting force on a particle, including its limit at zero slip."""
    rho, mu = air.density, air.viscosity
    ar = 4 * area / (np.pi * d * d)
    return (
        -0.5
        * rho
        * area
        * C0
        / np.sqrt(ar)
        * slip
        * (np.sqrt(np.abs(slip)) + DELTA * np.sqrt(mu / (rho * d))) ** 2
    )


def evolve(shapes, air, volume, seconds, dt=1.0):
    """Closed water budget, fixed T,p,w and shape ratios. Returns a new diameter array.

    The common integral of supersaturation is advanced with the exact linearized
    vapor relaxation over a substep. Scale squared then evolves analytically.
    """
    if not (np.isfinite([volume, seconds, dt]).all() and volume > 0 and seconds >= 0 and dt > 0):
        raise ValueError("Invalid box or time")
    mass0, area0, cap0 = properties(shapes)
    sat = saturation_ice(air.t) / (RV * air.t) * volume
    total = mass0.sum() + air.rhi * sat
    coeff = air.growth_coefficient * cap0
    scale = np.ones_like(mass0)
    dz = np.zeros_like(mass0)
    time = 0.0
    history = []

    def diagnostic():
        ice = np.sum(mass0 * scale**3)
        rh = (total - ice) / sat
        history.append(
            {
                "t_s": time,
                "ice_kg": float(ice),
                "vapor_kg": float(total - ice),
                "rhi": float(rh),
                "active": int(np.count_nonzero(scale)),
                "mean_dz_m": float(dz.mean()),
            }
        )
        return rh

    rh = diagnostic()
    while time < seconds:
        step = min(dt, seconds - time)
        active = scale > 0
        if not active.any():
            break
        s = scale[active]
        rate = np.sum(coeff[active] * s) / sat
        exposure = (rh - 1) * (-np.expm1(-step * rate)) / rate
        delta = (2 / 3) * coeff[active] / mass0[active] * exposure

        # Prevent a discrete step from consuming more than the vapor excess.
        def residual(factor, active=active, s=s, delta=delta):
            return np.sum(mass0[active] * np.maximum(0, s * s + factor * delta) ** 1.5) - (
                total - sat
            )

        if (rh - 1) * residual(1.0) > 0 and abs(rh - 1) > 1e-13:
            from scipy.optimize import brentq

            delta *= brentq(residual, 0.0, 1.0)
        s2 = np.maximum(0, s * s + delta)
        mid = np.sqrt(0.5 * (s * s + s2))
        speed = fall_speed(
            air, shapes.d[active] * mid, mass0[active] * mid**3, area0[active] * mid**2
        )
        fraction = np.ones_like(s)
        gone = s2 == 0
        fraction[gone] = -(s[gone] ** 2) / delta[gone]
        dz[active] += (air.w - speed) * step * fraction
        scale[active] = np.sqrt(s2)
        time += step
        rh = diagnostic()
    return shapes.d * scale, dz, history


def motion_fields(air, shapes):
    """Terminal fall and force budget, +z upwards. Sizes in metres and forces in N."""
    m, area, _ = properties(shapes)
    fall = fall_speed(air, shapes.d, m, area)
    return {
        "mass_kg": m,
        "mean_area_m2": area,
        "fall_m_s": fall,
        "vz_m_s": air.w - fall,
        "gravity_N": m * G,
        "buoyancy_N": m * G * air.density / RHO_ICE,
        "terminal_drag_N": drag(air, shapes.d, area, -fall),
        "terminal_Re": air.density * shapes.d * fall / air.viscosity,
    }


def transient(air, d, m, area):
    """Release at the air velocity. Fixed shape and mean silhouette during acceleration."""
    from scipy.integrate import solve_ivp

    vt = float(fall_speed(air, d, m, area))
    g_eff = G * (1 - air.density / RHO_ICE)
    scale = vt / g_eff

    def rhs(t, state):
        down = state[0] * vt
        return [1 - float(drag(air, d, area, -down)) / (m * g_eff), state[0]]

    def reached(t, state):
        return state[0] - 0.95

    sol = solve_ivp(
        rhs, (0.0, 30.0), [0.0, 0.0], rtol=1.0e-10, atol=1.0e-12, dense_output=True, events=reached
    )
    if not sol.success or not len(sol.t_events[0]):
        raise ValueError("Не удалось вычислить время разгона")
    t95 = float(sol.t_events[0][0] * scale)
    t = np.linspace(0, 2 * t95, 121)
    speed, travel = sol.sol(t / scale)
    down = speed * vt
    drag_n = drag(air, d, area, -down)
    delay = vt * scale * (30.0 - sol.y[1, -1])
    return {
        "time_s": t.tolist(),
        "relative_down_m_s": down.tolist(),
        "distance_down_m": (travel * vt * scale).tolist(),
        "drag_N": drag_n.tolist(),
        "az_m_s2": (drag_n / m - g_eff).tolist(),
        "time95_s": t95,
        "fall_m_s": vt,
        "w_m_s": air.w,
        "fall_60_m": vt * 60 - delay,
        "dz_60_m": (air.w - vt) * 60 + delay,
    }
