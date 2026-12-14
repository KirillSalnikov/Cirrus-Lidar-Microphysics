"""Reference habits and instantaneous, single-crystal diagnostics for the viewer."""

from functools import lru_cache
from urllib.parse import parse_qsl

import numpy as np

from . import habits as h
from .air import Air, RHO_ICE
from .column import ColumnConfig
from .column_air import profile
from .geometry import TAN22, Shapes, parameters, properties
from .morphology import solid
from .physics import fall_speed
from .sampling import Population
from .surface_growth import subdivide, surface

# Domain of the interactive shape parameters. In particular, stay inside the
# tabulated compound areas and keep the wings inside the main plate.
LIMITS = (
    ((0.5, 1.5), (0.95, 1.0)),
    ((0.1, 1.5), (0.55, 1.0)),
    ((0.01, 0.5), None),
    ((1, 50), None),
    ((1, 50), (0.35, 0.85)),
    ((0.1, TAN22), (0.65, 1.0)),
    ((0.01, 0.5), (0.55, 0.77)),
    ((0.01, 0.5), (0.55, 0.9)),
)
VARIABLE = (h.IRREGULAR, h.ROSETTE, h.CROSS, h.PAIR)
DEFAULT_D = 300.0


def reference(kind, diameter):
    """Use the same geometry law as the sampler, at both median shape variates."""
    pop = Population(calibrate=False)
    i = np.searchsorted(pop.edges, diameter, side="right")
    r, q = parameters(
        np.array([kind]), np.array([diameter]), np.array([0.5]), np.array([0.5]), pop.ar[i, 1:2]
    )
    return float(r[0]), float(q[0])


@lru_cache(maxsize=1)
def forms_catalog():
    families = []
    for k, label in enumerate(h.LABELS):
        r, q = reference(k, DEFAULT_D)
        obj = solid((k, DEFAULT_D, r, q), 42, 0, varied=False)
        families.append(
            dict(
                kind=k,
                key=h.NAMES[k],
                name=label,
                r=r,
                q=q,
                limits=LIMITS[k],
                varied=k in VARIABLE,
                vertices_um=obj.faces.tolist(),
            )
        )
    air = {}
    for case in ("verify6", "verify2"):
        a = profile(ColumnConfig(case=case), offsets=[0]).air(0)
        air[case] = dict(
            temperature_k=a.t, pressure_hpa=a.p / 100, rhi_pct=a.rhi * 100, wind_m_s=a.w
        )
    return dict(
        families=families,
        air=air,
        defaults=dict(
            kind=h.ROSETTE,
            diameter_um=DEFAULT_D,
            case="verify6",
            roughness_deg=0.0,
            seed=42,
            index=0,
            varied=False,
            basal=1,
            prism=1,
        ),
    )


def inspect_form(query):
    """Small, bounded query. No cohort generation or simulation is launched."""
    pairs = parse_qsl(query, strict_parsing=True, max_num_fields=16)
    raw = dict(pairs)
    catalog = forms_catalog()
    defaults = catalog["defaults"]
    case = raw.get("case", defaults["case"])
    if case not in catalog["air"]:
        raise ValueError("Неизвестный пролёт")
    allowed = {*defaults, *catalog["air"][case], "r", "q"}
    if len(raw) != len(pairs) or raw.keys() - allowed:
        raise ValueError("Неизвестный или повторный параметр кристалла")

    def get(key, default, lo, hi, cast=float):
        value = cast(raw.get(key, default))
        if not lo <= value <= hi:
            raise ValueError(f"{key} вне диапазона {lo}…{hi}")
        return value

    k = get("kind", defaults["kind"], 0, len(h.NAMES) - 1, int)
    d = get("diameter_um", DEFAULT_D, 15, 10000)
    r0, q0 = reference(k, d)
    rlim, qlim = LIMITS[k]
    r = get("r", r0, *rlim)
    q = get("q", q0, *(qlim or (0, 0)))
    if raw.get("varied", "false") not in ("true", "false"):
        raise ValueError("Проверьте режим формы")
    options = dict(
        seed=get("seed", 42, 0, 2**31 - 1, int),
        index=get("index", 0, 0, 2**31 - 1, int),
        varied=raw.get("varied") == "true" and k in VARIABLE,
        roughness_deg=get("roughness_deg", 0, 0, 5),
    )
    base = catalog["air"][case]
    air = Air(
        get("temperature_k", base["temperature_k"], 220, 235.15),
        get("pressure_hpa", base["pressure_hpa"], 31, 599) * 100,
        0.0,
        get("wind_m_s", base["wind_m_s"], -3, 3),
        get("rhi_pct", base["rhi_pct"], 0, 180) / 100,
    )
    basal = int(raw.get("basal", 1))
    prism = int(raw.get("prism", 1))
    if basal not in (1, 3, 15) or prism not in (1, 3, 15):
        raise ValueError("Показатели кинетики должны быть 1, 3 или 15")

    shape = k, d * 1e-6, r, q
    s = Shapes(*(np.array([v]) for v in shape))
    m, area, _ = properties(s)
    speed = fall_speed(air, s.d, m, area)[0]
    result = inspect_mesh(shape, air.t, air.p, air.rhi - 1, basal=basal, prism=prism, **options)
    if "mdot_kg_s" in result:
        result.update(
            growth_pg_s=result.pop("mdot_kg_s") * 1e15, heating_mk=result.pop("heating_k") * 1e3
        )
    result.update(
        kind=k,
        diameter_um=d,
        r=r,
        q=q,
        reference_r=r0,
        reference_q=q0,
        volume_um3=float(m[0] * 1e18 / RHO_ICE),
        mass_ng=float(m[0] * 1e12),
        reference_area_um2=float(area[0] * 1e12),
        fall_mm_s=float(speed * 1e3),
        vertical_mm_s=float((air.w - speed) * 1e3),
    )
    return result


def inspect_mesh(shape, temperature, pressure, sigma, *, basal, prism, **options):
    """Geometry and optional steady flux on matching panels. All inputs in SI."""
    mesh = solid(shape, **options, kinetic=True)
    a, b, c = mesh.faces.transpose(1, 0, 2)
    result = dict(
        vertices_um=(mesh.faces * 1e6).tolist(),
        basal_fraction=mesh.basal_fraction.tolist(),
        chord_um=mesh.chord * 1e6,
        surface_um2=float(5e11 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()),
    )
    if not 220 <= temperature <= 235.15:
        result["flux_error"] = "Диагностика роста по граням доступна при 220–235,15 К."
        return result
    # Closely spaced faces of very thin aggregates can defeat Newton iteration
    # on the coarse panels. Keep the same shape, boundary conditions and
    # tolerance, and show the actual panels of the successful solve.
    for refine in (False, True):
        try:
            flux = surface(
                shape,
                temperature,
                pressure,
                sigma,
                **options,
                basal=basal,
                prism=prism,
                refine=refine,
            )
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            if refine:
                # The geometry remains available even at a numerical limit.
                result["flux_error"] = str(exc)
                return result
        else:
            break
    if refine:
        result.update(
            vertices_um=(subdivide(mesh.faces) * 1e6).tolist(),
            basal_fraction=np.tile(mesh.basal_fraction, 4).tolist(),
        )
    result.update(
        refined=refine,
        normal_nm_s=(flux.velocity * 1e9).tolist(),
        sigma_pct=(flux.surface_sigma * 100).tolist(),
        mdot_kg_s=flux.mdot,
        heating_k=flux.heating,
        capacitance_um=flux.capacitance * 1e6,
        limited_area=flux.limited_area,
    )
    return result
