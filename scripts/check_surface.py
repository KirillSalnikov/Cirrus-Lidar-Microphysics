"""Refinement, flux and conservation diagnostics for the exterior mesh solve."""

from dataclasses import replace
import json

import numpy as np

from cirrus import habits as h
from cirrus.air import Air
from cirrus.bem import operator
from cirrus.column import Column, ColumnConfig
from cirrus.column_growth import propose
from cirrus.facets import surface as prism_surface
from cirrus.geometry import Shapes, properties
from cirrus.lidar import ROOT
from cirrus.sampling import Population
from cirrus.surface_growth import surface


def convergence():
    """Compare two discretizations developed independently for the same prism."""
    air = Air(228.0, 28000.0, 9200.0, 0.0, 1.02)
    a = 50e-6
    rows = []
    for r in (0.1, 0.5, 1.0, 2.0, 5.0):
        ref = prism_surface(air, a, r, 0.02, panels=5)
        shape = (h.COLUMN, 2 * a * np.hypot(1, r), r, 0)
        data = dict(
            aspect=r,
            symmetry_mdot_kg_s=float(ref.mdot_kg_s[0]),
            symmetry_capacitance_m=operator(r, 5).capacitance * a,
        )
        for refine in (False, True):
            x = surface(shape, air.t, air.p, 0.02, refine=refine)
            data["refined" if refine else "base"] = dict(
                elements=len(x.velocity),
                capacitance_m=x.capacitance,
                mdot_kg_s=x.mdot,
                relative_rate_error=x.mdot / data["symmetry_mdot_kg_s"] - 1.0,
                relative_basal_error=float(x.basal / ref.mean_basal[0] - 1),
                relative_prism_error=float(x.prism / ref.mean_prism[0] - 1),
            )
        rows.append(data)
    return rows


def representatives():
    """One reproducible particle of each PHIPS family. No population averaging."""
    pop = Population("verify2").sample(np.random.default_rng(16), 10000)
    rows = []
    for kind, name in enumerate(h.NAMES):
        i = int(np.flatnonzero(pop.kind == kind)[0])
        shape = pop.at(i)
        k, d, r, q = shape
        a = Shapes(*(np.array([[v]]) for v in shape))
        mass, _, cap = properties(a)
        row = dict(
            family=name,
            index=i,
            diameter_um=d * 1e6,
            aspect=r,
            q=q,
            approximate_capacitance_over_diameter=cap.item() / d,
        )
        for sigma, label in ((0.02, "growth"), (-0.02, "sublimation")):
            dt = 1e-4
            change = propose(
                a,
                mass,
                cap,
                np.array([228.0]),
                np.array([28000.0]),
                np.array([sigma]),
                dt,
                ColumnConfig(),
            )[0]
            values = dict(reduced_kg_s=float((change - mass).item() / dt))
            for variant, rough in (("regular", 0.0), ("varied", 1.0)):
                data = []
                for refine in (False, True):
                    x = surface(
                        shape,
                        228.0,
                        28000.0,
                        sigma,
                        index=i,
                        varied=bool(rough),
                        roughness_deg=rough,
                        refine=refine,
                    )
                    data.append(
                        dict(
                            elements=len(x.velocity),
                            capacitance_over_diameter=x.capacitance / d,
                            mdot_kg_s=x.mdot,
                            limited_area=x.limited_area,
                        )
                    )
                values[variant] = data
            row[label] = values
        rows.append(row)
    return rows


def evolve(case):
    base = ColumnConfig(case=case, count=32, cells=1, boundary="closed", calibrate=True)
    records = []
    for growth in ("facets", "mesh"):
        for dt in (4.0, 2.0, 1.0):
            col = Column(replace(base, growth=growth, dt_s=dt))
            before = col.snapshot()
            state = col.advance(base.duration_s)
            records.append(
                dict(
                    dt_s=dt,
                    growth=growth,
                    ice_change_pct=float(100 * (state.ice.sum() / before.ice.sum() - 1)),
                    final_rhi_pct=float(100 * state.rhi[0]),
                    balance=state.balance,
                )
            )
            print(case, growth, dt, records[-1]["ice_change_pct"], flush=True)
    return records


def main():
    report = dict(
        prisms=convergence(),
        particles=representatives(),
        closed={case: evolve(case) for case in ("verify2", "verify6")},
    )
    target = ROOT / "results/column/surface.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
