"""One fixed-PO MBS process per thread. Supported accelerators are explicitly built locally."""

import json
import os
import shutil
import subprocess
import threading
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from .lidar import ROOT
from .mbs import identity, parse_fixed

BUILD = ROOT / ".cirrus-build"
ENGINES = ("auto", "worker", "cli")


def accelerator(executable, engine="auto"):
    if engine not in ENGINES:
        raise ValueError("Неизвестный вычислитель")
    if engine == "cli":
        return None
    target = BUILD / "mbs_worker"
    try:
        info = json.loads((BUILD / "worker.json").read_text())
        if (
            info["solver"] == identity(executable)
            and info["worker"] == identity(target)
            and info["source"] == identity(ROOT / "scripts/mbs_worker.cpp")
            and os.access(target, os.X_OK)
        ):
            return target
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if engine == "worker":
        raise RuntimeError("Нужна совместимая сборка. Выполните python -m scripts.build_worker")
    return None


class Worker:
    """One private working directory and a fresh MBS tracer and handler per response."""

    def __init__(self, path, args):
        self.stack = ExitStack()
        self.grid = int(args[args.index("--grid") + 4])
        ri = args.index("--ri")
        cutoff = (
            args[args.index("--trace_cutoff_importance") + 1]
            if "--trace_cutoff_importance" in args
            else "0"
        )
        cmd = [
            str(path),
            args[ri + 1],
            args[ri + 2],
            args[args.index("-w") + 1],
            args[args.index("-n") + 1],
            str(self.grid),
            cutoff,
        ]
        if shutil.which("nice"):
            cmd = ["nice", "-n", "12", *cmd]
        with self.stack as stack:
            self.work = Path(stack.enter_context(TemporaryDirectory(prefix="cirrus-worker-")))
            (self.work / "beam_log.dat").symlink_to(os.devnull)
            self.log = stack.enter_context((self.work / "stderr").open("w+b"))
            self.proc = subprocess.Popen(
                cmd,
                cwd=self.work,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.log,
                env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
            )
            self.resources = stack.pop_all()

    def solve(self, dat):
        (self.work / "ice.dat").write_text(dat)
        out = self.work / "out.dat"
        out.unlink(missing_ok=True)
        try:
            self.proc.stdin.write(b"trace\n")
            self.proc.stdin.flush()
            if self.proc.stdout.readline() == b"done\n" and out.exists():
                return parse_fixed(out.read_text(), self.grid)
        except BrokenPipeError:
            pass
        self.log.seek(0)
        raise RuntimeError(
            "Ошибка пакетной трассировки MBS-fast. "
            + self.log.read()[-350:].decode(errors="replace")
        )

    def close(self):
        try:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=2)
            except (subprocess.TimeoutExpired, BrokenPipeError):
                self.proc.kill()
                self.proc.wait()
            self.proc.stdout.close()
        finally:
            self.resources.close()


class Sessions:
    def __init__(self, path, args):
        self.path, self.args = path, args
        self.local = threading.local()
        self.workers = []
        self.lock = threading.Lock()

    def solve(self, dat):
        if not hasattr(self.local, "worker"):
            worker = Worker(self.path, self.args)
            self.local.worker = worker
            with self.lock:
                self.workers.append(worker)
        return self.local.worker.solve(dat)

    def close(self):
        for worker in self.workers:
            worker.close()
