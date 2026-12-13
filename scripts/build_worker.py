"""Build and validate the optional CPU adapter against the user's MBS-fast objects."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from cirrus.lidar import ROOT, Shot
from cirrus.mbs import binary, command, identity, sample, solve
from cirrus.worker import BUILD, Worker

ABI = "_ZN6Tracks12RecoverTrackERK4BeamiRSt6vectorIiSaIiEE"
INCLUDES = ". math handler common geometry geometry/intrinsic geometry/sse particle scattering tracer splitting cuda bigint"


def verify(target, exe):
    seen = 0
    s = sample(Shot(), "beam")
    indices = [int(np.flatnonzero(s.rows["kind"] == k)[0]) for k in range(8)]
    for nm, depth, grid in ((355, 8, 1), (532, 12, 1), (1064, 6, 180)):
        args = command(exe, nm, depth, grid)
        if nm == 532:
            args.extend(["--trace_cutoff_importance", "1e-7"])
        worker = Worker(target, args)
        try:
            for i in indices if grid == 1 and nm == 355 else indices[1::3]:
                dat = s.geometry(i)
                raw = solve(dat, args)
                np.testing.assert_array_equal(worker.solve(dat), raw)
                seen += 1
        finally:
            worker.close()
    return seen


def main():
    parser = argparse.ArgumentParser(description="Сборка обработчика для CPU-версии MBS-fast")
    parser.add_argument(
        "--root", type=Path, help="Каталог с исходниками и объектными файлами MBS-fast"
    )
    parser.add_argument("--cxx", default=os.getenv("CXX", "g++"))
    args = parser.parse_args()
    exe = binary()
    src = (args.root or exe.parent.parent).resolve() / "src"
    if not (src / "main.cpp").is_file():
        parser.error("Нужна сборка MBS-fast с каталогом src. Укажите --root")
    inputs = [p for p in src.rglob("*.cpp") if p.name != "main.cpp"] + list(
        (src / "bigint").glob("*.cc")
    )
    objects = [str(p.with_suffix(".o")) for p in sorted(inputs)]
    if not objects or not all(Path(p).is_file() for p in objects):
        parser.error("Нужны объектные файлы основной CPU-сборки MBS-fast в src")
    source = ROOT / "scripts/mbs_worker.cpp"
    BUILD.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=BUILD) as d:
        target = Path(d) / "mbs_worker"
        cmd = [
            args.cxx,
            "-O3",
            "-march=native",
            "-std=gnu++11",
            "-fopenmp",
            f'-DCIRRUS_TRACK_ABI="{ABI}"',
            f"-Wl,--wrap={ABI}",
            *[f"-I{src / p}" for p in INCLUDES.split()],
            str(source),
            *objects,
            "-lm",
            "-lgomp",
            "-o",
            str(target),
        ]
        subprocess.run(cmd, check=True)
        n = verify(target, exe)
        path = Path(d) / "worker.json"
        path.write_text(
            json.dumps(
                {
                    "solver": identity(exe),
                    "worker": identity(target),
                    "source": identity(source),
                    "comparisons": n,
                },
                indent=2,
            )
        )
        target.replace(BUILD / target.name)
        path.replace(BUILD / path.name)
    print(f"Проверено {n} расчётов MBS-fast. Все матрицы совпали с CLI.")


if __name__ == "__main__":
    main()
