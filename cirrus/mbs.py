"""Adapter for the fixed-orientation MBS-fast PO executable. No scattering surrogate."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from . import alignment, rotation
from .importance import SAMPLERS, draw
from .lidar import (
    N_MACRO,
    ROOT,
    beam,
    cloud_box,
    mesh_for,
    particle_dat,
    representatives,
    section,
)
from .mesh import triangles

ICE = np.loadtxt(ROOT / "data/ice_wb08.csv", delimiter=",", skiprows=1)
DEPTHS = (4, 6, 8, 10, 12)
TRACE_DEPTHS = (0, 1, 2, 3, *DEPTHS)
SCOPES = ("crystal", "patch", "beam")
MODES = ("full", "fast")
FAST_CUTOFF = "1e-7"


def refractive_index(nm):
    """Warren & Brandt 2008 (266 K). Interpolate only inside the tabulated brackets."""
    for a, b in ICE.reshape(-1, 2, 3):
        if a[0] <= nm <= b[0]:
            f = (nm - a[0]) / (b[0] - a[0])
            return float(a[1] + f * (b[1] - a[1])), float(a[2] * (b[2] / a[2]) ** f)
    raise ValueError("Нет данных о преломлении для выбранного канала")


def binary():
    configured = os.getenv("MBS_FAST_BIN")
    path = Path(configured).expanduser() if configured else ROOT.parent / "MBS-fast/bin/mbs_po"
    if not configured and not path.is_file() and shutil.which("mbs_po"):
        path = Path(shutil.which("mbs_po"))
    if not path.is_file() or not os.access(path, os.X_OK):
        raise RuntimeError("Не найден mbs_po. Задайте MBS_FAST_BIN и перезапустите сервер.")
    return path.resolve()


@lru_cache(maxsize=3)
def fingerprint(path, mtime, size):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(path):
    stat = path.stat()
    return fingerprint(path, stat.st_mtime_ns, stat.st_size)


@dataclass
class Sample:
    shot: object
    scope: str
    rows: dict
    indices: np.ndarray
    poses: np.ndarray
    mode: str = "full"
    sampling: str = "uniform"

    @property
    def intervals(self):
        return 1 if self.scope == "beam" else 180

    def geometry_hash(self):
        """Check particle order and input parameters across saved and current runs."""
        digest = hashlib.sha256()
        for key in ("id", "kind"):
            digest.update(self.rows[key][self.indices].astype("<i8").tobytes())
        for key in ("d_um", "r", "q", "kx", "ky", "kz", "u_m", "v_m", "s_m"):
            values = self.rows[key][self.indices]
            digest.update(np.rint(values * 1e10).astype("<i8").tobytes())
        digest.update(np.rint(self.poses[self.indices] * 1e10).astype("<i8").tobytes())
        return digest.hexdigest()

    def geometry(self, i):
        row = self.rows
        if self.scope == "beam":
            shape = (
                int(row["kind"][i]),
                row["d_um"][i] * 1e-6,
                row["r"][i],
                row["q"][i],
            )
            mesh = triangles(shape) @ self.poses[i].T * 1e6
        else:
            mesh = mesh_for(self.shot, i)
        k = [row[axis][i] for axis in ("kx", "ky", "kz")]
        return particle_dat(mesh, row["kind"][i], k, merge=self.mode == "fast")[0]


def sample(shot, scope, selected=0, mode="full", count=N_MACRO, sampling="uniform"):
    if scope not in SCOPES:
        raise ValueError("Нет такого режима")
    if mode not in MODES or not 1 <= count <= N_MACRO or (scope != "beam" and count != N_MACRO):
        raise ValueError("Неизвестный режим или размер выборки")
    if sampling not in SAMPLERS or (scope != "beam" and sampling != "uniform"):
        raise ValueError("Взвешенная выборка доступна только для пучка")
    if scope == "beam":
        b = beam(shot)
        row = representatives(shot, b, guided=sampling == "guided")
        row["id"] = np.arange(N_MACRO)
        row["weight"].fill(b["expected"] / count)
        if sampling == "uniform":
            rng = np.random.default_rng([shot.seed, 8194])
            poses = Rotation.random(N_MACRO, random_state=rng).as_matrix()
            poses, row["aligned_plate"] = alignment.physical(
                shot, row["kind"], row["d_um"], poses, 8212
            )
        else:
            poses = draw(shot, row)
            if shot.cloud == "horizontal":
                alignment.weighted(shot, row, poses)
            row["weight"] *= row["orientation_weight"]
            if sampling == "guided":
                row["weight"] *= row["size_weight"] * row["radial_weight"]
        if shot.cloud == "dynamic":
            # The proposal and p/q refer to INITIAL attitudes. Transport both
            # measures by the same deterministic map, with no density refit.
            poses, fields, _ = rotation.evolve(
                cloud_box(shot).pop.air,
                row,
                poses,
                shot.rotation_s,
                shot.shear,
                epsilon=shot.epsilon,
                flow_seed=shot.flow_seed,
                xyz=np.column_stack([row[key] for key in ("u_m", "v_m", "s_m")])
                @ np.array(b["beam_frame"]),
            )
            row.update(fields)
            if sampling != "uniform":
                source = -np.column_stack([row[key] for key in ("kx", "ky", "kz")])
                body = np.einsum("nji,nj->ni", poses, source)
                for j, axis in enumerate("xyz"):
                    key = "source_body_" + axis
                    row["initial_" + key] = row[key]
                    row[key] = body[:, j]
        row["axis_tilt_deg"] = alignment.tilt(poses)
    else:
        _, row, poses = section(shot)
        count = len(row["kind"])
        row["weight"] = np.ones(count)
    if scope == "crystal":
        if not 0 <= selected < count:
            raise ValueError("Частица отсутствует в пробе")
        ids = np.array([selected])
    else:
        ids = np.flatnonzero(row["in_core"])[:count]
    if not row["plane_ok"][ids].all():
        raise ValueError("Нарушен допуск для локальной плоской волны")
    return Sample(shot, scope, row, ids, poses, mode, sampling)


def command(executable, nm, depth, intervals, mode="full"):
    if depth not in TRACE_DEPTHS or intervals not in (1, 180) or mode not in MODES:
        raise ValueError("Недопустимая глубина или сетка")
    n, k = refractive_index(nm)
    return [
        str(executable),
        "--po",
        "--pf",
        "ice.dat",
        "--ri",
        f"{n:.12g}",
        f"{k:.12g}",
        "-w",
        f"{nm / 1000:.12g}",
        "-n",
        str(depth),
        "--fixed",
        "0",
        "0",
        "--grid",
        "0",
        "180",
        "1",
        str(intervals),
        "--shadow",
        *(["--trace_cutoff_importance", FAST_CUTOFF] if mode == "fast" else []),
        "--trace_max_beams",
        "1500000",
        "--threads",
        "1",
        "--close",
        "-o",
        "out",
    ]


def parse_fixed(text, intervals):
    # Fixed format: Ntheta Nphi, then theta phi 1000 M11 ... M44.
    header, _, raw = text.partition("\n")
    if header.split() != [str(intervals), "1"]:
        raise RuntimeError("Неверная сетка MBS-fast")
    values = np.fromstring(raw, sep=" ")
    if values.size != (intervals + 1) * 19 or not np.isfinite(values).all():
        raise RuntimeError("Неполная или нечисловая матрица MBS-fast")
    table = values.reshape(-1, 19)
    if not (
        np.array_equal(table[:, 0], np.linspace(0, 180, intervals + 1)) and (table[:, 1] == 0).all()
    ):
        raise RuntimeError("Углы MBS-fast не совпали с запросом")
    result = table[:, 3:].reshape(-1, 4, 4)
    if (
        np.any(np.max(abs(result), axis=(1, 2)) > result[:, 0, 0] * (1 + 3e-5))
        or result[0, 0, 0] <= 0
    ):
        raise RuntimeError("Нарушено ограничение на матрицу Мюллера")
    return result


def solve(dat, args):
    """Isolate files: MBS appends to existing output and writes diagnostics in cwd."""
    with TemporaryDirectory(prefix="cirrus-mbs-") as name:
        work = Path(name)
        (work / "ice.dat").write_text(dat)
        if os.name == "posix":
            (work / "beam_log.dat").symlink_to(os.devnull)
        cmd = ["nice", "-n", "12", *args] if shutil.which("nice") else args
        env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        try:
            run = subprocess.run(
                cmd, check=False, cwd=work, capture_output=True, timeout=90, env=env
            )
        except subprocess.TimeoutExpired as e:
            raise RuntimeError("Превышено время расчёта одной частицы (90 с)") from e
        output = work / "out/out.dat"
        if run.returncode or not output.is_file():
            raise RuntimeError(
                f"MBS-fast завершился с кодом {run.returncode}. "
                + run.stderr[-350:].decode(errors="replace")
            )
        return parse_fixed(output.read_text(), int(args[args.index("--grid") + 4]))
