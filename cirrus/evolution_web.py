"""Small loopback job adapter for column runs. No paths or executables in requests."""

from collections import OrderedDict
from dataclasses import asdict, dataclass, field
import json
import re
import threading
import uuid
from zipfile import ZipFile

from .evolution import (
    Experiment,
    bundle,
    calculate,
    control_archive,
    load_experiment,
    replay,
    inspect_surface,
)
from .lidar import ROOT
from .mbs import binary


EXAMPLES = ROOT / "results/column"
CASES = ("verify2", "verify6")
VARIANTS = ("", "-cone", "-mesh")


def number_study():
    """Only transport the compact summary used by the comparison table."""
    path = ROOT / "results/parcel/profiles.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text())
    fields = ("n_l_0", "diameter_um_0", "neighbor_mm_0", "iwc_mg_m3_0", "mie_Mm_inv_sr_inv_120")
    results = {}
    for case, scenarios in data["cases"].items():
        rows = {}
        for key, values in scenarios.items():
            row = {k: values["stats"][k]["mean"] for k in fields}
            change = values["paired_change_pct"].get(fields[-1])
            rows[key] = dict(row, change=change["mean"] if change else None)
        results[case] = dict(samples=len(data["seeds"]), rows=rows)
    return results


def native_available():
    try:
        binary()
        return True
    except RuntimeError:
        return False


def example_path(key):
    if key not in {f"example-{case}{variant}" for case in CASES for variant in VARIANTS}:
        raise FileNotFoundError
    return EXAMPLES / (key.removeprefix("example-") + ".zip")


@dataclass
class Task:
    settings: Experiment
    replay_id: str | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    stop: threading.Event = field(default_factory=threading.Event)
    state: str = "running"
    message: str = ""
    fraction: float = 0.0
    data: dict | None = None
    files: dict = field(default_factory=dict)

    def update(self, stage, done, total):
        self.fraction = done / total
        self.message = stage

    def execute(self, source=None):
        try:
            if source is None:
                self.data = calculate(
                    self.settings,
                    progress=self.update,
                    cancel=self.stop,
                    files=self.files,
                    cache=ROOT / ".cirrus-cache/column"
                    if self.settings.optics.engine == "mbs"
                    else None,
                )
            else:
                previous, files = source
                self.files = files.copy()
                self.data = replay(
                    self.settings, previous, self.files, progress=self.update, cancel=self.stop
                )
            if self.stop.is_set():
                raise InterruptedError
            self.state = "done"
        except InterruptedError:
            self.message = "Расчёт остановлен"
            self.state = "cancelled"
        except Exception as exc:
            self.message = str(exc)
            self.state = "error"
        if self.state != "done":
            self.files.clear()
            self.data = None

    def status(self):
        state = self.state
        return dict(
            id=self.id,
            state=state,
            message=self.message,
            fraction=self.fraction,
            result=self.data if state == "done" else None,
        )


class Experiments:
    def __init__(self):
        self.tasks = OrderedDict()
        self.lock = threading.Lock()

    def start(self, payload, replay_id=None):
        try:
            settings = Experiment.parse(json.loads(payload))
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
            raise ValueError("Некорректный JSON параметров") from None
        c = settings.column
        if replay_id is None and settings.optics.engine == "mbs" and not native_available():
            raise ValueError("MBS-fast недоступен. Выберите готовый опыт или ScIce.")
        samples = c.cells * (c.count + 2)
        # Limit the in-memory web archive, not the command-line calculation.
        if (
            samples * settings.frames > 750000
            or samples > 150000
            or c.duration_s / c.dt_s * samples > 300_000_000
            or (settings.optics.engine == "mbs" and samples * settings.frames > 75000)
        ):
            raise ValueError(
                "Для такого объёма используйте python -m cirrus.evolution или уменьшите сетку."
            )
        source = None
        if replay_id is not None:
            if replay_id.startswith("example-"):
                source = load_experiment(example_path(replay_id))
            else:
                saved = self.get(replay_id)
                if saved.state != "done":
                    raise ValueError("Исходный расчёт ещё не готов")
                source = saved.data, saved.files
        with self.lock:
            for task in self.tasks.values():
                if (
                    task.replay_id == replay_id
                    and task.settings == settings
                    and task.state in ("running", "done")
                    and not task.stop.is_set()
                ):
                    return task.status()
            if any(task.state == "running" for task in self.tasks.values()):
                raise ValueError("Уже идёт расчёт колонки. Дождитесь окончания или остановите его.")
            task = Task(settings, replay_id)
            self.tasks[task.id] = task
            while len(self.tasks) > 3:
                self.tasks.popitem(last=False)
            threading.Thread(target=task.execute, args=(source,), daemon=True).start()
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

    def surface(self, key):
        match = re.fullmatch(
            r"surface/([a-z0-9-]{1,48})/(\d{1,3})/(\d{1,2})/(-?\d)/(-?\d{1,5})", key
        )
        if not match:
            raise FileNotFoundError
        owner, *indices = match.groups()
        frame, layer, kind, particle = map(int, indices)
        if owner.startswith("example-"):
            path = example_path(owner)
            name = f"cloud/t{frame:03d}.npz"
            with ZipFile(path) as archive:
                data = json.loads(archive.read("experiment.json"))
                if name not in archive.namelist():
                    raise ValueError("Снимок отсутствует в архиве")
                files = {name: archive.read(name)}
        else:
            task = self.get(owner)
            if task.state != "done":
                raise ValueError("Расчёт ещё не готов")
            data, files = task.data, task.files
        try:
            return inspect_surface(data, files, frame, layer, kind, particle)
        except (ValueError, ArithmeticError) as exc:
            return {"message": str(exc)}

    def response(self, path):
        key = path.removeprefix("/api/evolution").lstrip("/")
        if not key:
            bench = EXAMPLES / "sensitivity.json"
            mass = EXAMPLES / "mass.json"
            pointing = EXAMPLES / "pointing.json"
            angular = EXAMPLES / "angles.json"
            ensemble = EXAMPLES / "angular_series.json"
            paths = EXAMPLES / "paths.json"
            depths = EXAMPLES / "depth.json"
            profiles = EXAMPLES / "profiles.json"
            transfer = EXAMPLES / "multiscatter.json"
            checks = EXAMPLES / "checks.json"
            humidity = EXAMPLES / "humidity.json"
            summary = {}
            if checks.is_file():
                summary = {
                    case: {key: values[key] for key in ("humidity_closed", "boundaries")}
                    for case, values in json.loads(checks.read_text()).items()
                }
            data = dict(
                defaults=asdict(Experiment()),
                native=native_available(),
                comparison_pdf=(EXAMPLES / "comparison.pdf").is_file(),
                examples=[k for k in CASES if example_path("example-" + k).is_file()],
                angular_examples=[
                    k for k in CASES if example_path("example-" + k + "-cone").is_file()
                ],
                mesh_examples=[
                    k for k in CASES if example_path("example-" + k + "-mesh").is_file()
                ],
                angles=json.loads(angular.read_text()) if angular.is_file() else {},
                angular_series=json.loads(ensemble.read_text())["summary"]
                if ensemble.is_file()
                else {},
                paths=json.loads(paths.read_text()) if paths.is_file() else {},
                depths=json.loads(depths.read_text()) if depths.is_file() else {},
                profiles=json.loads(profiles.read_text()) if profiles.is_file() else {},
                concentration=number_study(),
                multiscatter=json.loads(transfer.read_text()) if transfer.is_file() else {},
                checks=summary,
                humidity=json.loads(humidity.read_text()) if humidity.is_file() else {},
                mass=json.loads(mass.read_text())["summary"] if mass.is_file() else [],
                pointing=json.loads(pointing.read_text())["summary"] if pointing.is_file() else [],
                sensitivity=json.loads(bench.read_text())["summary"] if bench.exists() else [],
            )
        elif key == "comparison.pdf":
            return "application/pdf", (EXAMPLES / key).read_bytes()
        elif key == "verification.zip":
            return "application/zip", control_archive(EXAMPLES)
        elif key.startswith("surface/"):
            data = self.surface(key)
        elif key.startswith("example-"):
            file = example_path(key.removesuffix(".zip"))
            if key.endswith(".zip"):
                return "application/zip", file.read_bytes()
            with ZipFile(file) as z:
                data = {"id": key, "state": "done", "result": json.loads(z.read("experiment.json"))}
        elif key.endswith(".zip"):
            task = self.get(key[:-4])
            if task.state != "done":
                raise ValueError("Расчёт ещё не готов")
            return "application/zip", bundle(task.data, task.files)
        else:
            data = self.get(key).status()
        return "application/json; charset=utf-8", json.dumps(
            data, ensure_ascii=False, allow_nan=False
        ).encode()
