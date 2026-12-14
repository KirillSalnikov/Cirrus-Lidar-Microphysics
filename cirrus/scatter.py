"""CLI and bounded, cancellable web jobs for the local MBS-fast executable."""

from __future__ import annotations

import argparse
import io
import json
import os
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .alignment import CLOUDS
from .atlid import uniform_receiver
from .depth import export_study, summarize
from .importance import SAMPLERS
from .lidar import DEVICES, N_MACRO, ROOT, Shot
from .matrix_cache import CACHE, MatrixCache
from .mbs import DEPTHS, MODES, SCOPES, TRACE_DEPTHS, binary, identity, sample
from .transport import analyse, export_zip, load, run, save
from .worker import ENGINES, accelerator

REFERENCES = ROOT / "results/scatter"
EXAMPLE_SHOT = Shot(case="verify2", seed=650716)
TRANSFER_SHOTS = {
    EXAMPLE_SHOT: "base12",
    replace(EXAMPLE_SHOT, length=150): "long",
    replace(EXAMPLE_SHOT, cloud="dynamic"): "wind",
    replace(EXAMPLE_SHOT, cloud="dynamic", tilt=0): "nadir",
    replace(EXAMPLE_SHOT, cloud="dynamic", shear=3): "wind3",
    replace(EXAMPLE_SHOT, length=150, median_um=180, gamma_k=0.8): "thick",
}
EPSILONS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
FLOW_TRIALS = 12
FLOW_SHOTS = {
    replace(
        EXAMPLE_SHOT, cloud="dynamic", tilt=tilt, epsilon=eps, flow_seed=i
    ): f"flow-{3 if tilt is None else tilt}-{eps:g}-{i}"
    for tilt in (0, None)
    for eps in EPSILONS
    for i in range(FLOW_TRIALS)
}
FLOW_DIR = ROOT / "results/turbulence"

GAMMA_SHOTS = tuple(
    replace(EXAMPLE_SHOT, median_um=m, gamma_k=k) for m, k in ((124, 2.0), (124, 0.8), (180, 0.8))
)
HORIZONTAL_SHOTS = tuple(replace(EXAMPLE_SHOT, cloud="horizontal", tilt=angle) for angle in (0, 3))
EXAMPLES = REFERENCES / "verify2-650716"
EXAMPLE_KEYS = (
    "crystal",
    "patch",
    "fast-uniform",
    "fast-orientation",
    "fast-guided",
    "full-orientation",
)


def worker_count():
    try:
        return min(12, max(1, int(os.environ.get("CIRRUS_WORKERS", "6"))))
    except ValueError:
        return 6


def solver_info():
    try:
        engine = "worker" if accelerator(binary()) else "cli"
    except RuntimeError:
        engine = "offline"
    return {"engine": engine, "workers": worker_count()}


def reference_shot(shot, scope):
    # Moving the local cube has no effect on a full-beam sample.
    if scope == "beam":
        shot = replace(shot, u=Shot.u, v=Shot.v)
        if shot.cloud == "dynamic" and shot.tilt == shot.instrument["tilt_deg"]:
            shot = replace(shot, tilt=None)
        if shot in GAMMA_SHOTS or shot in TRANSFER_SHOTS or shot in FLOW_SHOTS:
            return shot
        if shot.cloud == "horizontal":
            shot = replace(shot, tilt=shot.pointing)
            return shot if shot in HORIZONTAL_SHOTS else None
    return shot if shot in (Shot(), EXAMPLE_SHOT) else None


def reference(s, depth):
    """Reuse only an exact reference geometry and instrument configuration."""
    base = reference_shot(s.shot, s.scope)
    if base is None:
        return None
    if depth != 8 and (s.scope != "beam" or s.sampling != "guided" or depth not in DEPTHS):
        return None
    kind = "patch" if s.scope == "crystal" else s.scope
    if kind == "patch" and s.mode != "full":
        return None
    suffix = "" if s.sampling == "uniform" and s.mode == "full" else f"-{s.sampling}-{s.mode}"
    if depth != 8:
        suffix += f"-d{depth}"
    if base in FLOW_SHOTS and depth == 12:
        if s.mode != "fast" or s.sampling != "guided" or s.scope != "beam":
            return None
        name = TRANSFER_SHOTS[replace(base, epsilon=0, flow_seed=0)]
        src = ROOT / "results/transfer" / (name + ".npz")
        patch = FLOW_DIR / (FLOW_SHOTS[base] + ".npz")
        if not patch.is_file() or not src.is_file():
            return None
        _, output = load(src)
        with np.load(patch, allow_pickle=False) as data:
            if str(data["base_hash"]) != identity(src):
                return None
            meta = json.loads(str(data["meta"]))
            output[data["ids"]] = data["matrix"]
    elif base in TRANSFER_SHOTS and depth == 12:
        if s.mode != "fast" or s.sampling != "guided" or s.scope != "beam":
            return None
        path = ROOT / "results/transfer" / (TRANSFER_SHOTS[base] + ".npz")
        if not path.is_file():
            return None
        meta, output = load(path)
    elif base in GAMMA_SHOTS:
        if s.mode != "fast" or s.sampling != "guided" or depth != 12:
            return None
        path = ROOT / "results/spectra" / f"gamma-{base.median_um:g}-{base.gamma_k:g}.npz"
        if not path.is_file():
            return None
        meta, output = load(path)
    elif base in HORIZONTAL_SHOTS:
        if s.mode != "fast" or s.sampling != "guided" or depth != 8:
            return None
        path = ROOT / "results/factors" / f"mixture{base.tilt:g}.npz"
        if not path.is_file():
            return None
        meta, output = load(path)
    elif base == EXAMPLE_SHOT:
        key = "patch" if kind == "patch" else f"{s.mode}-{s.sampling}"
        path = EXAMPLES / (key + ".zip")
        if depth != 8 or key not in EXAMPLE_KEYS or not path.is_file():
            return None
        with ZipFile(path) as archive:
            meta, output = load(io.BytesIO(archive.read("matrices.npz")))
    else:
        path = REFERENCES / (kind + suffix + ".npz")
        if not path.is_file():
            return None
        meta, output = load(path)
    subset = s.scope == "beam" and len(s.indices) < N_MACRO
    population = (
        sample(s.shot, kind, mode=s.mode, sampling=s.sampling)
        if s.scope == "crystal" or subset
        else s
    )
    if (
        meta["scope"] != kind
        or meta.get("sampling", "uniform") != s.sampling
        or meta.get("mode", "full") != s.mode
        or meta["depth"] != depth
        or Shot(**meta["shot"]) != base
        or meta["version"] != 1
        or meta.get("geometry_sha256") != population.geometry_hash()
        or output.shape != (len(population.indices), s.intervals + 1, 4, 4)
    ):
        return None
    try:
        if identity(binary()) != meta["executable_sha256"]:
            return None
    except RuntimeError:
        pass  # Saved reference shots can also be viewed offline.
    meta["shot"] = asdict(s.shot)
    meta.setdefault("engine", "cli")
    meta.update(mode=s.mode, sampling=s.sampling, count=len(s.indices))
    if subset:
        if not (population.indices[: len(s.indices)] == s.indices).all():
            return None
        meta["geometry_sha256"] = s.geometry_hash()
        timing = meta.pop("execution", {})
        if timing.get("computed"):
            meta["seconds_per_particle"] = timing["seconds"] / timing["computed"]
        output = output[: len(s.indices)].copy()
    if s.scope == "crystal":
        meta.pop("execution", None)
        i = int(s.indices[0])
        pos = population.indices.searchsorted(i)
        if pos == len(population.indices) or population.indices[pos] != i:
            return None
        meta.update(scope="crystal", selected=i, geometry_sha256=s.geometry_hash())
        output = output[pos : pos + 1].copy()
    return meta, output


def study(
    s,
    workers,
    *,
    cache=None,
    cancel=None,
    progress=None,
    use_reference=True,
    engine="auto",
    references_only=False,
):
    """Five ordinary fixed-depth runs, all on the same Sample. Keep the matrix cache usable."""
    runs = {}
    reused = 0
    n = len(s.indices)
    if s.scope != "beam" or n < 2:
        raise ValueError("Для проверки глубин выберите пучок и хотя бы двух представителей")
    for level, depth in enumerate(DEPTHS):
        if cancel and cancel.is_set():
            raise InterruptedError

        def update(done, total, level=level, depth=depth, prior=reused):
            if progress:
                progress(depth, level * total + done, prior, done)

        saved = reference(s, depth) if use_reference else None
        if saved is not None:
            runs[depth] = saved
            update(n, n)
            reused += n
        elif references_only:
            return None
        else:
            runs[depth] = run(s, depth, workers, update, cancel, cache=cache, engine=engine)
            reused += runs[depth][0]["execution"]["reused"]
    if cancel and cancel.is_set():
        raise InterruptedError
    return summarize(s, runs)


def receiver_summary(sample, meta, out):
    """Keep the original core estimator for the published depth experiment."""
    result, rows = analyse(sample, meta, out)
    if sample.scope == "beam" and sample.shot.cloud == "isotropic":
        result["uniform_full_fov"] = uniform_receiver(
            sample.shot, result["beam"], rows, out[:, -1]
        )
    return result


def receiver_archive(raw, result):
    archive = export_zip(*raw)
    if "uniform_full_fov" not in result:
        return archive
    buf = io.BytesIO(archive)
    with ZipFile(buf, "a") as z:
        z.writestr(
            "uniform_full_fov.json",
            json.dumps(result["uniform_full_fov"], indent=2, allow_nan=False),
        )
    return buf.getvalue()


@dataclass
class Job:
    key: tuple
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    stop: threading.Event = field(default_factory=threading.Event)
    state: str = "running"
    message: str = ""
    completed: int = 0
    reused: int = 0
    started: float = 0
    count: int = 0
    saved_only: bool = False
    source: str = "live"
    result: dict | None = None
    raw: tuple | None = None
    current_depth: int | None = None

    def status(self):
        elapsed = time.monotonic() - self.started if self.started else 0
        computed = self.completed - self.reused
        eta = (
            elapsed * (self.count - self.completed) / computed
            if computed >= 10 and elapsed > 0.3
            else None
        )
        return {
            "id": self.id,
            "state": self.state,
            "current_depth": self.current_depth,
            "completed": self.completed,
            "count": self.count,
            "reused": self.reused,
            "eta_seconds": eta,
            "message": self.message,
            "source": self.source,
            "saved_only": self.saved_only,
            "result": self.result,
        }

    def progress(self, n, total):
        if not self.started:
            self.started = time.monotonic()
            self.reused = n
        self.completed = n

    def study_progress(self, depth, completed, prior, done):
        if self.current_depth != depth:
            self.current_depth = depth
            self.reused = prior + done
        if not self.started:
            self.started = time.monotonic()
        self.completed = completed

    def calculate(self):
        shot, scope, idx, depth, mode, count, sampling = self.key
        try:
            if scope == "study":
                self.count = len(DEPTHS) * count
                s = sample(shot, "beam", mode=mode, count=count, sampling=sampling)
                comparison = study(
                    s,
                    worker_count(),
                    cache=CACHE,
                    cancel=self.stop,
                    progress=self.study_progress,
                    references_only=self.saved_only,
                )
                if comparison is None:
                    self.state = "idle"
                    return
                self.result, channels = comparison
                self.raw = (s, self.result, channels)
                self.source = "study"
                self.state = "done"
                return
            s = sample(shot, scope, idx, mode, count, sampling)
            self.count = len(s.indices)
            saved = reference(s, depth)
            if saved is not None:
                self.source = "reference"
                meta, out = saved
                # Start a time sweep with the stationary rows of a verified
                # reference. Do not overwrite partially completed local work.
                if shot.cloud == "dynamic" and len(s.indices) == N_MACRO:
                    cached = MatrixCache(CACHE, s, meta)
                    if not cached.path.exists():
                        cached.store(out)
            else:
                meta, out = run(
                    s,
                    depth,
                    worker_count(),
                    self.progress,
                    self.stop,
                    cache=CACHE,
                    cache_only=self.saved_only,
                )
                if out is None:
                    self.state = "idle"
                    return
                if self.count and self.reused == self.count:
                    self.source = "cache"
            if self.stop.is_set():
                raise InterruptedError
            self.result = receiver_summary(s, meta, out)
            self.raw = (s, meta, out)
            self.completed = self.count
            self.state = "done"
        except InterruptedError:
            self.state = "cancelled"
        except Exception as exc:  # noqa: BLE001 - report the job error to the browser
            self.message = str(exc)
            self.state = "error"


class Jobs:
    """One active solver group. Repeated clicks share an existing calculation."""

    def __init__(self):
        self.jobs = OrderedDict()
        self.lock = threading.Lock()

    def start(
        self,
        shot,
        scope,
        i,
        depth,
        saved_only=False,
        *,
        mode="full",
        count=N_MACRO,
        sampling="uniform",
    ):
        if scope not in (*SCOPES, "study") or depth not in TRACE_DEPTHS or mode not in MODES:
            raise ValueError("Неизвестный режим или глубина")
        if scope == "study":
            if count < 2:
                raise ValueError("Для проверки глубин выберите несколько представителей")
            if saved_only and (sampling != "guided" or reference_shot(shot, "beam") != Shot()):
                return {"state": "idle"}
            depth = None
        beam = scope in ("beam", "study")
        if not 1 <= count <= N_MACRO or (not beam and count != N_MACRO):
            raise ValueError("Недопустимый размер выборки")
        if sampling not in SAMPLERS or (not beam and sampling != "uniform"):
            raise ValueError("Неизвестный метод выборки для заданной области")
        key = (
            shot,
            scope,
            i if scope == "crystal" else 0,
            depth,
            mode,
            count,
            sampling,
        )
        with self.lock:
            for job in self.jobs.values():
                if (
                    job.key == key
                    and not job.stop.is_set()
                    and (
                        job.state == "done"
                        or (job.state == "running" and (saved_only or not job.saved_only))
                    )
                ):
                    return job.status()
            if (
                saved_only
                and scope != "study"
                and not CACHE.is_dir()
                and (
                    (mode != "full" and scope != "beam")
                    or (depth != 8 and sampling != "guided")
                    or reference_shot(shot, scope) is None
                )
            ):
                return {"state": "idle"}
            # Changing a tab can start another read while the preceding reference
            # loads. Only one job may start the solver. Bound simultaneous reads.
            active = [j for j in self.jobs.values() if j.state == "running"]
            if len(active) >= 4 or any(not j.saved_only for j in active):
                raise ValueError("Уже выполняется расчёт. Дождитесь его завершения или отмените.")
            job = Job(key, saved_only=saved_only)
            self.jobs[job.id] = job
            while len(self.jobs) > 6:
                oldest = next(k for k, v in self.jobs.items() if v.state != "running")
                del self.jobs[oldest]
            threading.Thread(target=job.calculate, daemon=True, name="cirrus-scatter").start()
            return job.status()

    def get(self, name):
        with self.lock:
            if name not in self.jobs:
                raise ValueError("Расчёт недоступен. Повторите запуск.")
            return self.jobs[name]

    def cancel(self, name):
        job = self.get(name)
        if job.state == "running":
            job.stop.set()
        return job.status()

    def download(self, name):
        job = self.get(name)
        if job.state != "done":
            raise ValueError("Нет завершённого расчёта")
        if job.source == "study":
            return export_study(*job.raw)
        return receiver_archive(job.raw, job.result)


def main():
    parser = argparse.ArgumentParser(description="Рассеяние MBS-fast и малоугловой перенос в пучке")
    parser.add_argument("--device", choices=DEVICES, default="atlid")
    parser.add_argument("--channel", type=int, default=0, help="Канал с нуля")
    parser.add_argument("--cloud", choices=CLOUDS, default=Shot.cloud)
    parser.add_argument(
        "--rotation-s", type=float, default=Shot.rotation_s, help="Секунды вращения"
    )
    parser.add_argument(
        "--epsilon", type=float, default=Shot.epsilon, help="Диссипация турбулентной энергии, м²/с³"
    )
    parser.add_argument(
        "--flow-seed", type=int, default=Shot.flow_seed, help="Номер реализации турбулентного поля"
    )
    parser.add_argument("--shear", type=float, default=Shot.shear, help="Градиент du_x/dz, 1/с")
    parser.add_argument(
        "--aligned",
        type=float,
        default=Shot.aligned,
        help="Доля ориентированных пластинок из подходящих, от 0 до 1",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=Shot.sigma,
        help="Разброс наклона по каждой оси, градусы",
    )
    parser.add_argument(
        "--median-um",
        type=float,
        default=None,
        help="Медиана D по числу в мкм, включает гамма-распределение",
    )
    parser.add_argument(
        "--gamma-k",
        type=float,
        default=2.0,
        help="Параметр формы k усечённого гамма-распределения",
    )
    parser.add_argument("--case", choices=["verify6", "verify2"], default="verify6")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--length", type=float, default=10)
    parser.add_argument("--u", type=float, default=0.36)
    parser.add_argument("--v", type=float, default=0.16)
    parser.add_argument(
        "--scan",
        type=float,
        default=Shot.scan,
        help="Поперечный угол сканирования, от −10° до +10°",
    )
    for name in ("divergence", "orbit", "tilt"):
        parser.add_argument("--" + name, type=float)
    parser.add_argument("--scope", choices=(*SCOPES, "study"), default="patch")
    parser.add_argument(
        "--sampling",
        choices=SAMPLERS,
        default="uniform",
        help="Пучок. uniform — обычная, orientation — по ориентациям, guided — с учётом размеров и освещения",
    )
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="full",
        help="full — исходная трассировка, fast — объединение граней и отсечение",
    )
    parser.add_argument("--engine", choices=ENGINES, default="auto")
    parser.add_argument(
        "--count",
        type=int,
        default=N_MACRO,
        help="Размер выборки для пучка, от 1 до 12000",
    )
    parser.add_argument(
        "--cache",
        action="store_true",
        help="Переиспользовать матрицы из локального кэша",
    )
    parser.add_argument("--index", type=int, default=0, help="Индекс в пробе, начиная с нуля")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--depth", type=int, choices=TRACE_DEPTHS, default=8)
    parser.add_argument("--out", type=Path, required=True, help="Базовое имя NPZ, JSON и ZIP")
    args = parser.parse_args()
    shot = Shot(**{name: getattr(args, name) for name in Shot.__dataclass_fields__})
    if args.scope == "study":
        s = sample(shot, "beam", mode=args.mode, count=args.count, sampling=args.sampling)
        result, channels = study(
            s,
            args.workers,
            cache=CACHE if args.cache else None,
            use_reference=False,
            engine=args.engine,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False))
        args.out.with_suffix(".zip").write_bytes(export_study(s, result, channels))
        for row in result["rows"]:
            print(f"Глубина {row['depth']} · доля энергии {row['received_fraction']:.6g}")
        return
    s = sample(shot, args.scope, args.index, args.mode, args.count, args.sampling)

    def report(n, total):
        if n % 100 == 0 or n == total:
            print(f"{n}/{total}", flush=True)

    checkpoint = args.out.with_suffix(".partial.npz")
    meta, out = run(
        s,
        args.depth,
        args.workers,
        report,
        resume=checkpoint,
        engine=args.engine,
        cache=CACHE if args.cache else None,
    )
    result = receiver_summary(s, meta, out)
    save(args.out.with_suffix(".npz"), meta, out)
    args.out.with_suffix(".json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    )
    args.out.with_suffix(".zip").write_bytes(receiver_archive((s, meta, out), result))
    checkpoint.unlink(missing_ok=True)
    print(f"Доля энергии на апертуре {result['received_fraction']:.6g}")
    stats = meta["execution"]
    print(
        f"{meta['engine']} · {stats['seconds']:.2f} с · вычислено {stats['computed']} · повторно использовано {stats['reused']}"
    )


if __name__ == "__main__":
    main()
