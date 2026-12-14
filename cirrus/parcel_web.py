"""Loopback job adapter for small 3-D probes. All file names are server-side."""

import base64
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
import json
import io
import re
import threading
import uuid
from urllib.parse import parse_qsl
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np
from scipy.spatial.transform import Rotation

from .column_air import columns, population_profile
from .lidar import ROOT, patch
from .mesh import triangles
from .parcel import ParcelConfig, bundle, calculate, json_bytes
from .parcel_scan import rescan

FOLDER = ROOT / "results/parcel"
EXAMPLES = {f"example-{name}": FOLDER / (name + ".zip") for name in ("verify2", "verify6")}
JSON = "application/json; charset=utf-8"
CONTROLS = (
    "checks.json",
    "ensemble.csv",
    "static.csv",
    "convergence.csv",
    "profiles.json",
    "profiles.csv",
    "comparison.pdf",
    "comparison.png",
)


def controls_zip():
    if not (FOLDER / "checks.json").is_file():
        raise FileNotFoundError
    buf = io.BytesIO()
    with ZipFile(buf, "w") as archive:
        for path in [ROOT / "PARCEL.md", *(FOLDER / k for k in CONTROLS)]:
            if path.is_file():
                archive.writestr(ZipInfo(path.name), path.read_bytes(), compress_type=ZIP_DEFLATED)
    return buf.getvalue()


def level_factor(query):
    """Preview the selected height with the exact same closure as the solver."""
    data = dict(parse_qsl(query, strict_parsing=True, max_num_fields=4))
    if set(data) != {"case", "selection", "vertical", "offset_m"}:
        raise ValueError("Укажите профиль, отбор и высоту")
    data["offset_m"] = float(data["offset_m"])
    cfg = ParcelConfig.parse(data)
    obs = columns()[cfg.case][cfg.selection]
    n, size = population_profile(cfg, obs, np.array([cfg.offset_m]))
    return dict(number_factor=float(n[0] / obs["n_m3"]), size_factor=float(size[0]))


def validate_work(cfg):
    """Bound web memory and computation. Larger experiments still have the CLI."""
    pr, i = cfg.profile()
    n = pr.n[i] * cfg.width_m**3
    frames = cfg.frames if cfg.duration_s else 1
    cells = cfg.grid**3
    steps = max(cfg.duration_s / cfg.dt_s, cfg.duration_s * cfg.grid / (0.5 * cfg.width_m))
    if (
        n > 4500
        or n * frames > 50000
        or cells * frames > 900000
        or steps > 15000
        or (n + cells / 10) * steps > 18e6
    ):
        raise ValueError(
            "Большой объём расчёта. Уменьшите ребро куба, сетку, время или число кадров либо используйте python -m cirrus.parcel."
        )
    if cfg.growth == "mesh" and n * (steps + frames) > 1600:
        raise ValueError(
            "Для расчёта на треугольниках уменьшите пробу и время или используйте python -m cirrus.parcel. Для полной пробы доступна кинетика граней."
        )


@dataclass
class Job:
    cfg: ParcelConfig
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    stop: threading.Event = field(default_factory=threading.Event)
    state: str = "running"
    message: str = "Подготовка пробы"
    fraction: float = 0.0
    data: dict | None = None
    archive: bytes | None = None

    def progress(self, t, duration):
        self.fraction = 0.91 * t / duration if duration else 0.91
        self.message = f"Движение и рост · {t:.3f} с из {duration:g} с"

    def status(self):
        state = self.state
        return dict(
            id=self.id,
            state=state,
            message=self.message,
            fraction=self.fraction,
            result=self.data if state == "done" else None,
        )

    def scan_progress(self, i, n):
        self.fraction = 0.91 * i / n
        self.message = f"Оптика по траекториям · кадр {i} из {n}"

    def execute(self, source=None):
        try:
            files = {}
            if source is not None:
                data = rescan(
                    self.cfg, source, files, progress=self.scan_progress, cancel=self.stop
                )
            else:
                data = calculate(self.cfg, files=files, progress=self.progress, cancel=self.stop)
            self.fraction = 0.94
            self.message = "Сохранение полей и траекторий"
            output = bundle(data, files)
            if self.stop.is_set():
                raise InterruptedError
            self.archive = output
            self.data = data
            self.fraction = 1.0
            self.message = "Расчёт готов"
            self.state = "done"
        except InterruptedError:
            self.message = "Расчёт остановлен"
            self.state = "cancelled"
        except Exception as exc:
            self.message = str(exc)
            self.state = "error"


def crystal_mesh(data, particle):
    """Fixed display attitude. ScIce itself is averaged over orientations."""
    cfg = ParcelConfig.parse(data["settings"])
    if particle not in data["frames"][0]["particles"]["id"]:
        raise FileNotFoundError
    if data["meta"]["shared_patch"]:
        _, _, ids, _, _, poses = patch(cfg.case, cfg.seed, cfg.median_um, cfg.gamma_k)
        rotation = poses[np.searchsorted(ids, particle)]
    else:
        rng = np.random.default_rng([cfg.seed, particle, 1124])
        rotation = Rotation.random(random_state=rng).as_matrix()
    sequence = []
    for frame in data["frames"]:
        p = frame["particles"]
        if particle not in p["id"]:
            sequence.append(None)
            continue
        i = p["id"].index(particle)
        shape = (p["kind"][i], 1.0, p["aspect"][i], p["q"][i])
        xyz = triangles(shape) @ rotation.T
        sequence.append(base64.b64encode(xyz.astype("<f4").tobytes()).decode("ascii"))
    return dict(id=particle, triangles=sequence)


class ParcelJobs:
    def __init__(self):
        self.tasks = OrderedDict()
        self.lock = threading.Lock()

    def start(self, payload, *, parent=None, scan=False):
        try:
            cfg = ParcelConfig.parse(json.loads(payload))
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
            raise ValueError("Некорректный JSON параметров") from None
        validate_work(cfg)
        with self.lock:
            source = None
            if parent:
                if parent in EXAMPLES:
                    source = EXAMPLES[parent]
                elif parent in self.tasks and self.tasks[parent].state == "done":
                    self.tasks.move_to_end(parent)
                    if scan:
                        source = io.BytesIO(self.tasks[parent].archive)
                else:
                    raise FileNotFoundError
            if scan and not source:
                raise ValueError("Не выбрана исходная проба")
            for task in self.tasks.values():
                if task.cfg == cfg and task.state in ("running", "done") and not task.stop.is_set():
                    self.tasks.move_to_end(task.id)
                    return task.status()
            if any(task.state == "running" for task in self.tasks.values()):
                raise ValueError(
                    "Уже идёт расчёт трёхмерной пробы. Дождитесь окончания или остановите его."
                )
            task = Job(cfg)
            self.tasks[task.id] = task
            while len(self.tasks) > 3:
                self.tasks.popitem(last=False)
            threading.Thread(
                target=task.execute, args=(source if scan else None,), daemon=True
            ).start()
            return task.status()

    def get(self, key):
        with self.lock:
            if key not in self.tasks:
                raise FileNotFoundError
            return self.tasks[key]

    def cancel(self, key):
        task = self.get(key)
        if task.state == "running":
            task.stop.set()
        return task.status()

    def response(self, path, query=""):
        key = path.removeprefix("/api/parcel").lstrip("/")
        if key == "level":
            return JSON, json_bytes(level_factor(query))
        if not key:
            checks = FOLDER / "checks.json"
            data = dict(
                defaults=asdict(ParcelConfig()),
                flight={
                    case: {key: columns()[case][key]["n_m3"] * 1e-3 for key in ("all", "converged")}
                    for case in ("verify2", "verify6")
                },
                examples=[k for k, p in EXAMPLES.items() if p.is_file()],
                checks=json.loads(checks.read_text()) if checks.is_file() else None,
            )
            return JSON, json_bytes(data)
        if key == "method":
            return "text/plain; charset=utf-8", (ROOT / "PARCEL.md").read_bytes()
        if key == "controls.zip":
            return "application/zip", controls_zip()
        if key == "comparison.pdf":
            return "application/pdf", (FOLDER / key).read_bytes()
        if key == "comparison.png":
            return "image/png", (FOLDER / key).read_bytes()
        if key.startswith("shape/"):
            match = re.fullmatch(r"shape/([a-z0-9-]{1,48})/([0-9]{1,10})", key)
            if not match:
                raise FileNotFoundError
            owner, particle = match.groups()
            if owner in EXAMPLES:
                with ZipFile(EXAMPLES[owner]) as archive:
                    data = json.loads(archive.read("parcel.json"))
            else:
                job = self.get(owner)
                if job.state != "done":
                    raise ValueError("Расчёт ещё не готов")
                data = job.data
            return JSON, json_bytes(crystal_mesh(data, int(particle)))
        download = key.endswith(".zip")
        key = key.removesuffix(".zip")
        if key in EXAMPLES:
            path = EXAMPLES[key]
            if download:
                return "application/zip", path.read_bytes()
            with ZipFile(path) as archive:
                result = json.loads(archive.read("parcel.json"))
            return JSON, json_bytes(
                dict(id=key, state="done", fraction=1.0, message="Готовая проба", result=result)
            )
        task = self.get(key)
        if download:
            if task.state != "done":
                raise ValueError("Архив ещё не готов")
            return "application/zip", task.archive
        return JSON, json_bytes(task.status())
