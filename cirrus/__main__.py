import argparse
import json
from pathlib import Path

import numpy as np

from .air import Air
from .box import Box, audit
from .crystal import facet_arguments, law
from .geometry import Shapes, properties
from .growth import evolve_facets
from .mesh import write_obj
from .physics import evolve, fall_speed


def main():
    parser = argparse.ArgumentParser(
        description="Генератор частиц перистого облака",
        epilog="Для вертикальной колонки с переносом, тепловой связью и ATLID выполните python -m cirrus.evolution --help",
    )
    parser.add_argument(
        "--median-um",
        type=float,
        default=None,
        help="Медиана D по числу в мкм, включает гамма-распределение",
    )
    parser.add_argument(
        "--gamma-k", type=float, default=2.0, help="Параметр формы k усечённого гамма-распределения"
    )
    parser.add_argument("--case", choices=["verify6", "verify2"], default="verify6")
    parser.add_argument("--count", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--raw-psd", action="store_true", help="Без согласования масштаба с IWC")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--id", type=int, help="Получить один кристалл по номеру, начиная с нуля")
    parser.add_argument("--obj", type=Path)
    parser.add_argument("--tile", type=int, help="Сохранить блок в NPZ")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seconds", type=float, default=0)
    parser.add_argument(
        "--rhi", type=float, default=None, help="Влажность относительно льда в процентах"
    )
    parser.add_argument("--growth", choices=["similar", "facets"], default="similar")
    parser.add_argument("--dt", type=float, default=1.0, help="Шаг по времени, с")
    facet_arguments(parser)
    args = parser.parse_args()
    if args.growth == "facets" and args.tile is None:
        parser.error("--growth facets требует --tile")
    if args.growth != "facets" and (
        args.basal != 1
        or args.prism != 1
        or args.panels != 4
        or args.critical_basal is not None
        or args.critical_prism is not None
    ):
        parser.error("Для задания кинетики используйте --growth facets")
    if args.rhi is not None and args.tile is None:
        parser.error("--rhi применяется при расчёте блока с --tile")
    if args.count <= 0 or args.seed < 0 or args.jobs < 1:
        parser.error("Нужны положительные count и jobs, seed должен быть неотрицательным")
    if args.id is not None and (args.tile is not None or args.out or args.report or args.seconds):
        parser.error("Режим --id предназначен для одного OBJ")
    if args.tile is not None and (args.obj or args.report):
        parser.error("Для блока используйте --out")
    box = Box(
        args.count,
        args.seed,
        args.case,
        calibrate=not args.raw_psd,
        median_um=args.median_um,
        gamma_k=args.gamma_k,
    )
    if args.id is not None:
        if not args.obj:
            parser.error("--id requires --obj")
        shape, pos = box.lookup(args.id)
        write_obj(args.obj, shape)
        print("xyz (m)", pos)
        return
    if args.tile is not None:
        if args.out is None:
            parser.error("--tile requires --out")
        i = args.tile
        shapes, xyz, _ = box.tile(i)
        a = box.pop.air
        air = a if args.rhi is None else Air(a.t, a.p, a.z, a.w, args.rhi / 100)
        volume = (box.width / box.side) ** 3
        metadata = {}
        if args.growth == "facets":
            kinetics = law(args)
            result = evolve_facets(
                shapes, air, volume, args.seconds, args.dt, kinetics, args.panels
            )
            final, dz, history = result.shapes, result.dz, result.history
            metadata = {
                "facet_resolved": result.resolved,
                "basal": args.basal,
                "prism": args.prism,
                "critical": kinetics.critical(air.t),
                "panels": args.panels,
            }
        else:
            d1, dz, history = evolve(shapes, air, volume, args.seconds, args.dt)
            final = Shapes(shapes.kind, d1, shapes.r, shapes.q)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        final_mass, final_area, _ = properties(final)
        alive = final.d > 0
        final_fall = np.zeros_like(final.d)
        final_air = Air(a.t, a.p, a.z, a.w, max(0.0, history[-1]["rhi"]))
        final_fall[alive] = fall_speed(
            final_air, final.d[alive], final_mass[alive], final_area[alive]
        )
        mass, area, _ = properties(shapes)
        np.savez(
            args.out,
            case=box.case,
            psd="gamma" if box.pop.gamma else "flight",
            median_um=box.pop.quantile_um(0.5),
            gamma_k=args.gamma_k if box.pop.gamma else np.nan,
            seed=box.seed,
            total=box.count,
            side_m=box.width,
            tile=i,
            initial_rhi=air.rhi,
            duration_s=args.seconds,
            t_K=air.t,
            p_Pa=air.p,
            z_center_m=air.z,
            w_m_s=air.w,
            xyz_m=xyz,
            initial_mass_kg=mass,
            initial_mean_area_m2=area,
            initial_fall_m_s=fall_speed(air, shapes.d, mass, area),
            kind=shapes.kind,
            d_m=shapes.d,
            r=shapes.r,
            q=shapes.q,
            first_id=box.start[i],
            dt_s=args.dt,
            growth=args.growth,
            final_d_m=final.d,
            final_r=final.r,
            final_mass_kg=final_mass,
            final_mean_area_m2=final_area,
            final_fall_m_s=final_fall,
            **metadata,
            dz_m=dz,
        )
        args.out.with_suffix(".json").write_text(json.dumps(history, indent=2) + "\n")
        return
    if args.seconds or args.out or args.obj:
        parser.error("Specify --tile for evolution/export or --id for OBJ")
    report = json.dumps(audit(box, args.jobs), indent=2, allow_nan=False)
    if args.report:
        args.report.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
