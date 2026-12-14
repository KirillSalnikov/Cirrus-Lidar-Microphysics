"""Bulk optics of the transported ice cohorts. Every coefficient uses SI."""

from dataclasses import dataclass
import hashlib

import numpy as np
from scipy.spatial.transform import Rotation

from . import alignment, habits as h, scice
from .column_cone import NPHI, NTH, SPAN_DEG, angular_sample
from .importance import frame
from .lidar import Shot, particle_dat
from .morphology import solid
from .transport import load, polar, run, save
from .mbs import binary, identity, command
from .worker import accelerator


@dataclass(frozen=True)
class OpticsConfig:
    engine: str = "scice"
    tilt_deg: float = 3.0
    varied: bool = False
    roughness_deg: float = 0.0
    aligned: float = 0.0
    sigma_deg: float = 0.5
    depth: int = 8
    workers: int = 6
    angular: bool = False

    def __post_init__(self):
        if self.engine not in ("scice", "mbs"):
            raise ValueError("Расчёт оптики доступен через ScIce или MBS-fast")
        if not (
            0 <= self.tilt_deg <= 10
            and 0 <= self.roughness_deg <= 5
            and 0 <= self.aligned <= 1
            and 0.05 <= self.sigma_deg <= 5
        ):
            raise ValueError("Углы или доля пластинок за пределами модели")
        if self.engine == "scice" and (self.aligned or self.varied or self.roughness_deg):
            raise ValueError("Изменение геометрии и ориентации требует MBS-fast")
        if self.angular and (self.engine != "mbs" or self.aligned):
            raise ValueError("Угловая сетка в колонке доступна для изотропного ансамбля MBS-fast")
        if (
            type(self.workers) is not int
            or not 1 <= self.workers <= 16
            or type(self.depth) is not int
            or self.depth not in (4, 6, 8, 10, 12)
        ):
            raise ValueError("Проверьте глубину трассировки и число исполнителей")


@dataclass
class Optics:
    alpha: np.ndarray
    beta_co: np.ndarray
    beta_cross: np.ndarray
    kind_beta: np.ndarray
    mean_area: np.ndarray
    diagnostics: dict
    forward: np.ndarray | None = None
    reversal: np.ndarray | None = None
    cone_rad: np.ndarray | None = None
    cone_iq: np.ndarray | None = None
    # [layer, cohort, (extinction, backscatter)] including orientation weights.
    cross_sections: np.ndarray | None = None

    @property
    def beta(self):
        return self.beta_co + self.beta_cross


def optical_budget(n0, x0, n, x):
    """Split the change in n*x symmetrically between number and cross section.

    Use a single local reference for each cohort at each fixed height. An
    unoccupied cohort has no measurable cross section there. When it enters
    or leaves, attribute the entire change to number by extending the exposed
    cross section to the empty endpoint.
    """
    if not (x.shape == x0.shape == (*n.shape, 2) and n0.shape == n.shape):
        raise ValueError("Разные сетки частиц при сравнении оптических коэффициентов")
    a = np.where((n0 > 0)[..., None], x0, x)
    b = np.where((n > 0)[..., None], x, x0)
    number = np.sum((n - n0)[..., None] * (a + b), axis=1) / 2
    cross_section = np.sum((n + n0)[..., None] * (b - a), axis=1) / 2
    return {
        "number_alpha_km_inv": 1e3 * number[:, 0],
        "section_alpha_km_inv": 1e3 * cross_section[:, 0],
        "number_beta_km_inv_sr_inv": 1e3 * number[:, 1],
        "section_beta_km_inv_sr_inv": 1e3 * cross_section[:, 1],
    }


def _collect(snapshot, ext, co, cross, area, diagnostics):
    n = snapshot.number
    signal = n * (co + cross)
    by_kind = np.stack(
        [np.sum(signal * (snapshot.shapes.kind == k), axis=1) for k in range(len(h.NAMES))], axis=1
    )
    avg_area = np.divide(
        (area * n).sum(axis=1), n.sum(axis=1), out=np.zeros(len(n)), where=n.sum(axis=1) > 0
    )
    return Optics(
        (n * ext).sum(axis=1),
        (n * co).sum(axis=1),
        (n * cross).sum(axis=1),
        by_kind,
        avg_area,
        diagnostics,
        cross_sections=np.stack((ext, co + cross), axis=-1),
    )


def tabulated_sections(s, area):
    """Isotropic 355-nm proxy using ScIce efficiencies, scaled by the actual area.

    The table contains no rosette, crossed, hollow or aggregate habit. Use the
    four arbitrary solids for irregular and compound ice, a column for hollow.
    Keep the geometric extinction convention of the aircraft comparison.
    """
    co, cross = np.zeros_like(s.d), np.zeros_like(s.d)
    clipped = np.zeros_like(s.kind, dtype=bool)
    proxies = ("Droxtal", None, "Plate", "Column", "Column", None, None, None)
    for k, proxy in enumerate(proxies):
        mask = s.kind == k
        if not mask.any():
            continue
        d = s.d[mask] * 1e6
        names = [proxy] if proxy else [f"Arbitrary{i}" for i in range(1, 5)]
        optical = np.zeros((len(d), 3))
        for name in names:
            table = scice.tables()[name + "_355"]
            sizes = np.clip(d, table[0, 0], table[-1, 0])
            clipped[mask] |= d != sizes
            optical += scice.interpolate(name, 355, sizes)[:, 2:5]
        m11, m22, a = optical.T
        weight = area[mask] / a
        co[mask] = weight * (m11 + m22) / 2
        cross[mask] = weight * (m11 - m22) / 2
    return co, cross, clipped


def tabulated(snapshot):
    """Combine the same per-particle cross sections as in the 3-D probe."""
    co, cross, clipped = tabulated_sections(snapshot.shapes, snapshot.area)
    return _collect(
        snapshot,
        2 * snapshot.area,
        co,
        cross,
        snapshot.area,
        {
            "method": "scice_area",
            "outside_table_m3": (snapshot.number * clipped).sum(axis=1).tolist(),
        },
    )


def _oriented(faces, width, rng):
    """Importance proposal on the sphere using *actual* edges and facet normals.

    The uniform component guarantees support at every direction. Face areas
    and edge lengths are used only for the proposal, never for physical weights.
    """
    edges = np.roll(faces, -1, axis=1) - faces
    normals = np.cross(edges[:, 0], edges[:, 1])
    edges = edges.reshape(-1, 3)
    lengths = np.linalg.norm(edges, axis=1)
    areas = np.linalg.norm(normals, axis=1)
    normals /= areas[:, None]
    edges /= lengths[:, None]
    areas /= areas.sum()
    lengths /= lengths.sum()
    a, b = 0.37, 0.22
    pick, u, phi, sign = rng.random(4)
    scale = width**2 / 2
    if pick < a:
        pole = edges[rng.choice(len(edges), p=lengths)]
        mu = width * np.tan((2 * u - 1) * np.arctan(1 / width))
    elif pick < a + b:
        pole = normals[rng.choice(len(normals), p=areas)]
        mu = np.sign(sign - 0.5) * (1 - scale * u / (1 + scale - u))
    else:
        pole = np.array([0.0, 0.0, 1.0])
        mu = 2 * u - 1
    sine = np.sqrt(max(0, 1 - mu**2))
    loc = np.array([sine * np.cos(2 * np.pi * phi), sine * np.sin(2 * np.pi * phi), mu])
    direction = frame(pole[None, :])[0] @ loc
    belts = 1 / (np.arctan(1 / width) * width * (1 + ((edges @ direction) / width) ** 2))
    delta = np.maximum(0, 1 - abs(normals @ direction))
    caps = scale * (1 + scale) / (scale + delta) ** 2
    pdf = (1 - a - b) + a * (lengths @ belts) + b * (areas @ caps)
    return direction, 1 / pdf


class MeshSample:
    """A fixed optical quadrature tied to cohort identity, shared across times.

    No draw of diameter, altitude, number or aspect is made here. Orientations
    are drawn once on the initial mesh and reused with the same weights. A
    cohort's changed shape can thus be traced at precisely the same attitude.
    """

    scope = "beam"
    mode = "fast"
    sampling = "column"
    intervals = 1

    def __init__(self, column, optics, cancel=None):
        self.optics = optics
        c = column.config
        self.shot = shot = Shot(
            case=c.case,
            seed=c.seed,
            tilt=optics.tilt_deg,
            cloud="horizontal" if optics.aligned else "isotropic",
            aligned=optics.aligned,
            sigma=optics.sigma_deg,
        )
        # Exact ray at the centre of the field. The small across-footprint
        # variation is neglected in this plane-parallel column quadrature.
        from .lidar import beam

        self.axis = np.array(beam(shot)["axis"])
        self.seed = c.seed
        self.rows = {
            "id": np.arange(len(column.base)),
            "kind": column.base.kind,
            "d_um": column.base.d * 1e6,
            "weight": np.ones(len(column.base)),
            "orientation_weight": np.ones(len(column.base)),
        }
        self.indices = self.rows["id"]
        for key, v in zip(("kx", "ky", "kz"), self.axis, strict=True):
            self.rows[key] = np.full(len(self.indices), v)
        for key in (
            "proposal",
            "proposal_width",
            "source_body_x",
            "source_body_y",
            "source_body_z",
        ):
            self.rows[key] = np.zeros(len(self.indices))
        rng = np.random.default_rng([self.seed, 510])
        body = np.zeros((len(self.indices), 3))
        for i in self.indices:
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Расчёт остановлен")
            initial = self.make(column.base.at(i), i)
            width = 0.85 * shot.laser["nm"] * 1e-9 / initial.chord
            body[i], self.rows["orientation_weight"][i] = _oriented(initial.faces, width, rng)
        roll = Rotation.from_euler("z", rng.uniform(0, 2 * np.pi, (len(body), 1))).as_matrix()
        self.poses = frame(-self.axis[None, :]) @ roll @ frame(body).transpose(0, 2, 1)
        if optics.aligned:
            alignment.weighted(shot, self.rows, self.poses)
        self.source = np.einsum("nji,j->ni", self.poses, -self.axis)
        self.weight = self.rows["orientation_weight"] * self.rows["weight"]
        self.area = np.zeros(len(body))
        self.chord = np.zeros(len(body))
        self.dat = {}

    def make(self, shape, index):
        return solid(
            shape,
            self.seed,
            int(index),
            varied=self.optics.varied,
            roughness_deg=self.optics.roughness_deg,
        )

    def prepare(self, snapshot, layer, cancel=None):
        s = snapshot.shapes
        self.indices = np.flatnonzero(snapshot.number[layer] > 0)
        self.dat.clear()
        self.area.fill(0)
        self.chord.fill(0)
        digest = hashlib.sha256()
        for i in self.indices:
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Расчёт остановлен")
            shape = s.at((layer, i))
            obj = self.make(shape, i)
            self.area[i] = obj.area(self.source[i])
            self.chord[i] = obj.chord
            kind = shape[0] if obj.convex else h.HOLLOW
            merge = obj.convex and not (self.optics.varied and kind == h.IRREGULAR)
            data = particle_dat(obj.faces @ self.poses[i].T * 1e6, kind, self.axis, merge=merge)[0]
            self.dat[i] = data
            digest.update(int(i).to_bytes(4, "little"))
            digest.update(data.encode("ascii"))
        self.digest = digest.hexdigest()

    def geometry(self, i):
        return self.dat[i]

    def geometry_hash(self):
        return self.digest


def compute_layer(sample, progress, cancel, cache):
    """Reuse matrices only for identical native input, binary and trace settings."""
    cfg = sample.optics
    if cache is None:
        return run(sample, cfg.depth, cfg.workers, progress=progress, cancel=cancel)
    exe = binary()
    engine = accelerator(exe, "auto")
    sha = identity(exe)
    worker = identity(engine) if engine else None
    args = command(exe, sample.shot.laser["nm"], cfg.depth, 1, "fast")[1:]
    fingerprint = (sha, worker, args, sample.geometry_hash())
    name = hashlib.sha256(repr(fingerprint).encode()).hexdigest()
    target = cache / f"column-{name}.npz"
    if target.exists():
        meta, y = load(target)
        if (
            (
                meta["executable_sha256"],
                meta["worker_sha256"],
                meta["args"],
                meta["geometry_sha256"],
            )
            == fingerprint
            and y.shape == (len(sample.indices), 2, 4, 4)
            and np.isfinite(y).all()
        ):
            meta["execution"] = {"reused": len(y), "computed": 0, "seconds": 0, "workers": 0}
            return meta, y
    # A layer with complex shapes can take minutes. Keep partial rows apart
    # from validated, complete layers. The resume loader also checks Shot.
    interim = hashlib.sha256(repr((fingerprint, sample.shot)).encode()).hexdigest()
    checkpoint = cache / f"partial-{interim}.npz"
    meta, y = run(
        sample,
        cfg.depth,
        cfg.workers,
        progress=progress,
        cancel=cancel,
        resume=checkpoint,
    )
    save(target, meta, y)
    checkpoint.unlink(missing_ok=True)
    return meta, y


def traced(
    snapshot,
    sample,
    progress=None,
    cancel=None,
    save_layer=None,
    cache=None,
    save_cone=None,
    *,
    angular_grid=(NTH, NPHI),
):
    """Recompute every changed mesh. Reuse an identical vertical quadrature."""
    cfg = sample.optics
    n = snapshot.number
    area, co, cross = (np.zeros_like(n) for _ in range(3))
    forward = np.tile(np.eye(4), (len(n), 1, 1))
    reversal = np.zeros_like(forward)
    solved = {}
    diagnostics = {"method": "mbs", "layers": [], "depth": cfg.depth}
    if cfg.angular:
        intervals, azimuths = angular_grid
        if intervals < 2 or azimuths < 2 or intervals % 2 or azimuths % 2:
            raise ValueError(
                "Число угловых интервалов и азимутов должно быть положительным и чётным"
            )
        cone_iq = np.zeros((len(n), intervals + 1, 2, 2))
        diagnostics["cone"] = {
            "span_deg": SPAN_DEG,
            "polar_intervals": intervals,
            "azimuths": azimuths,
        }
    s = snapshot.shapes
    for j in range(len(n)):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Расчёт остановлен")
        # A change in the concentration gradient alone does not change any
        # vertex, attitude or extinction cross section. Reuse those exact
        # inputs, but still recompute the concentration-weighted moments.
        if (
            j == 0
            or not np.array_equal(n[j] > 0, n[j - 1] > 0)
            or any(not np.array_equal(a[j], a[j - 1]) for a in (s.d, s.kind, s.r, s.q))
        ):
            sample.prepare(snapshot, j, cancel)
        key = sample.geometry_hash()
        if key not in solved:

            def report(done, total):
                if progress:
                    progress(j, done, total * (2 if cfg.angular else 1))

            meta, out = compute_layer(sample, report, cancel, cache)
            curves = None
            if cfg.angular:

                def angle_progress(done, total):
                    if progress:
                        progress(j, total + done, 2 * total)

                cone_meta, curves = angular_sample(
                    sample, out, cache, angle_progress, cancel, grid=angular_grid
                )
                if save_cone:
                    save_cone(key, cone_meta, curves, sample.indices)
            solved[key] = meta, out, curves
        elif progress:
            progress(j, len(sample.indices), len(sample.indices))
        meta, out, curves = solved[key]
        if save_layer:
            save_layer(snapshot, j, sample, meta, out)
        idx = sample.indices
        back = out[:, -1]
        weights = sample.weight[idx]
        area[j] = sample.area * sample.weight
        fwd = out[:, 0]
        fw = n[j, idx] * area[j, idx]
        if fw.sum() > 0:
            if np.any(fwd[:, 0, 0] <= 0):
                raise ArithmeticError("Нулевая прямая интенсивность в матрице MBS-fast")
            forward[j] = np.einsum("i,ijk->jk", fw / fw.sum() / fwd[:, 0, 0], fwd)
        reversal[j] = np.einsum("i,ijk->jk", n[j, idx] * weights * 1e-12, back)
        if cfg.angular:
            cone_iq[j] = np.einsum("i,ijkl->jkl", n[j, idx] * weights * 1e-12, curves)
        if cfg.aligned:
            pair = polar(back)
        else:
            # Rao–Blackwellization over roll for a random orientation ensemble.
            f = forward[j]
            lin = 0.5 * (f[1, 1] + f[2, 2])
            forward[j] = np.diag([1.0, lin, lin, f[3, 3]])
            b = reversal[j]
            lin = 0.5 * (b[1, 1] - b[2, 2])
            reversal[j] = np.diag([b[0, 0], lin, -lin, b[3, 3]])
            i = back[:, 0, 0]
            q = (back[:, 1, 1] - back[:, 2, 2]) / 2
            pair = np.column_stack((i + q, i - q)).clip(min=0) / 2
        co[j, idx], cross[j, idx] = (pair * weights[:, None] * 1e-12).T
        v = (co[j] + cross[j]) * n[j]
        diagnostics["layers"].append(
            {
                "geometry": key,
                "count": len(idx),
                "solver": meta["executable_sha256"],
                "largest_share": float(v.max() / v.sum()) if v.sum() else None,
                "rse_estimate": float(v.std(ddof=1) * np.sqrt(v.size) / v.sum())
                if v.sum()
                else None,
                "mean_chord_um": float(np.average(sample.chord, weights=n[j]) * 1e6)
                if n[j].sum()
                else None,
            }
        )
    result = _collect(snapshot, 2 * area, co, cross, area, diagnostics)
    result.forward = forward
    result.reversal = reversal
    if cfg.angular:
        result.cone_rad = np.deg2rad(np.linspace(0, SPAN_DEG, intervals + 1))
        result.cone_iq = cone_iq
    return result
