"""Reproduce the moisture, boundary and discretization checks without MBS-fast."""

from dataclasses import asdict, replace
import json

import numpy as np

from cirrus.atlid import Receiver, simulate
from cirrus.column import Column, ColumnConfig
from cirrus.column_air import SOURCES
from cirrus.column_optics import OpticsConfig, tabulated
from cirrus.lidar import ROOT


def check(config):
    column = Column(config)
    start = column.snapshot()
    end = column.advance(config.duration_s)
    opt = tabulated(end)
    receiver = Receiver()
    signal = simulate(column, end, opt, OpticsConfig(), receiver)
    return dict(
        cells=config.cells,
        dz_m=config.dz_m,
        dt_s=config.dt_s,
        source=config.source,
        boundary=config.boundary,
        initial_ice_g_m2=float(start.ice.sum() * config.dz_m * 1000),
        final_ice_g_m2=float(end.ice.sum() * config.dz_m * 1000),
        first_rhi_pct=float(100 * start.rhi[config.cells // 2]),
        final_rhi_pct=float(100 * end.rhi[config.cells // 2]),
        ice_change_pct=float(100 * (end.ice.sum() / start.ice.sum() - 1)),
        phase_change_pct=float(
            100 * end.balance["deposited_kg_m2"] / (start.ice.sum() * config.dz_m)
        ),
        ice_tau=float(opt.alpha.sum() * config.dz_m),
        photons_at_aperture=float(signal["photons"].sum()),
        multiple_share=signal["multiple_share"],
        balance=end.balance,
    )


def study(case):
    base = ColumnConfig(vertical="iwc", case=case, count=1024, calibrate=True)
    uniform = replace(base, boundary="closed", cells=1)
    # Force constant height and the same weighted particle quadrature.
    time = [check(replace(base, dt_s=s)) for s in (4.0, 2.0, 1.0, 0.5)]
    grid = [time[1]] + [check(replace(base, cells=n, dz_m=500 / n)) for n in (10, 20, 40)]
    humid = [check(replace(uniform, source=key)) for key in SOURCES]
    edges = [time[1]] + [check(replace(base, boundary=b)) for b in ("outflow", "closed")]
    # Use a fixed end state for a separate order/receiver refinement test.
    column = Column(base)
    state = column.advance(120)
    optics = tabulated(state)
    beam = []
    for orders, spacing in (
        (1, 1.0),
        (4, 1.0),
        (8, 1.0),
        (16, 1.0),
        (32, 1.0),
        (32, 0.5),
        (32, 0.25),
    ):
        r = simulate(
            column, state, optics, OpticsConfig(), Receiver(orders=orders), spacing_m=spacing
        )
        beam.append(
            dict(
                orders=orders,
                spacing_m=spacing,
                photons_at_aperture=float(r["photons"].sum()),
                channels=r["photons"].sum(axis=0).tolist(),
                max_order_tail_probability=r["max_order_tail_probability"],
            )
        )
    for row in time + grid + humid + edges:
        residual = row["balance"]["water_residual_kg_m2"]
        if not np.isfinite(residual) or abs(residual) > 1e-12:
            raise ValueError(f"{case} water residual {residual}")
    return dict(
        defaults=asdict(base),
        receiver=asdict(Receiver()),
        optics=asdict(OpticsConfig()),
        time=time,
        grid=grid,
        humidity_closed=humid,
        boundaries=edges,
        beam=beam,
    )


def main():
    path = ROOT / "results/column/checks.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    result = {case: study(case) for case in ("verify2", "verify6")}
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for case, data in result.items():
        print(case)
        for key in ("time", "grid", "humidity_closed", "boundaries"):
            print(key, [round(row["ice_change_pct"], 5) for row in data[key]])
        print("photons", [round(row["photons_at_aperture"], 5) for row in data["beam"]])


if __name__ == "__main__":
    main()
