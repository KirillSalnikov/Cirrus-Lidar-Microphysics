"""A single growing hexagonal seed in a maintained vapor and temperature bath."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from .air import RHO_ICE
from .facets import DEFAULT_KINETICS, Kinetics, axis_rates, surface
from .geometry import HEX
from .habits import COLUMN, PLATE
from .mesh import write_obj
from .physics import fall_speed
from .sampling import Population


def grow_seed(air, a0, c0, times, kinetics=DEFAULT_KINETICS, panels=4):
    """Integrate da/dt, dc/dt directly, solving the moving boundary at each stage."""
    times = np.asarray(times, float)
    if times.ndim != 1 or len(times) < 2 or times[0] != 0 or not np.all(np.diff(times) > 0):
        raise ValueError("Provide increasing times starting at zero")
    if air.rhi < 1 or min(a0, c0) <= 0 or not np.isfinite([a0, c0, times[-1]]).all():
        raise ValueError("Seed growth requires positive axes and RHi >= 100%")

    def rhs(_, state):
        a, c = state
        rates = surface(air, a, c / a, kinetics=kinetics, panels=panels)
        da, dc = axis_rates(rates)
        return [da[0], dc[0]]

    solution = solve_ivp(
        rhs, (0, times[-1]), [a0, c0], t_eval=times, method="DOP853", rtol=2e-7, atol=1.0e-14
    )
    if not solution.success:
        raise ArithmeticError(solution.message)
    return solution.y


def shape(a, c):
    return PLATE if c < a else COLUMN, 2 * np.hypot(a, c), c / a, 0.0


def save_trajectory(path, air, times, a, c):
    """SI except for geometry columns with explicit micrometre labels."""
    mass = 2 * RHO_ICE * HEX * a * a * c
    d = 2 * np.hypot(a, c)
    speed = fall_speed(air, d, mass, 0.5 * HEX * a * a + 3 * a * c)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t_s", "width_um", "height_um", "c_over_a", "mass_kg", "fall_m_s"])
        writer.writerows(zip(times, 2e6 * a, 2e6 * c, c / a, mass, speed, strict=True))
    write_obj(path.with_suffix(".obj"), shape(a[-1], c[-1]))


def facet_arguments(parser):
    parser.add_argument(
        "--basal", type=int, choices=[1, 3, 15], default=1, help="Показатель для торцов"
    )
    parser.add_argument(
        "--prism", type=int, choices=[1, 3, 15], default=1, help="Показатель для боковых граней"
    )
    parser.add_argument(
        "--critical-basal", type=float, help="Критическое пересыщение торцов, доля единицы"
    )
    parser.add_argument(
        "--critical-prism", type=float, help="Критическое пересыщение боковых граней, доля единицы"
    )
    parser.add_argument(
        "--panels",
        type=int,
        choices=range(1, 11),
        default=4,
        help="Число делений на ось для расчёта диффузии",
    )


def law(args):
    return Kinetics(args.basal, args.prism, args.critical_basal, args.critical_prism)


def main():
    parser = argparse.ArgumentParser(description="Рост одиночной затравки в постоянной среде")
    parser.add_argument("--case", choices=["verify6", "verify2"], default="verify6")
    parser.add_argument("--rhi", type=float, help="Влажность относительно льда, %")
    parser.add_argument("--seconds", type=float, default=3600.0)
    parser.add_argument("--a-um", type=float, default=10.0, help="Радиус основания, мкм")
    parser.add_argument("--c-um", type=float, default=10.0, help="Половина высоты, мкм")
    parser.add_argument("--out", type=Path, required=True, help="Базовое имя CSV и OBJ")
    facet_arguments(parser)
    args = parser.parse_args()
    air = Population(args.case, calibrate=False).air
    if args.rhi is not None:
        air = replace(air, rhi=args.rhi / 100)
    times = np.linspace(0, args.seconds, 121)
    a, c = grow_seed(air, args.a_um / 1e6, args.c_um / 1e6, times, law(args), args.panels)
    save_trajectory(args.out, air, times, a, c)
    print(f"Ширина {2e6 * a[-1]:.3f} мкм, высота {2e6 * c[-1]:.3f} мкм, c/a = {c[-1] / a[-1]:.4f}")


if __name__ == "__main__":
    main()
