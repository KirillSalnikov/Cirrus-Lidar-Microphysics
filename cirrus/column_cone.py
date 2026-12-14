"""Near-backscatter quadrature for the isotropic column at 355 nm.

Store two interleaved azimuth averages for every particle. This lets the
receiver check both azimuthal and polar resolution without a second trace.
"""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from .mbs import binary, command, identity
from .transport import load, save

SPAN_DEG = 1.2
NTH = 80
NPHI = 12


def parse_cone(data, intervals=NTH, azimuths=NPHI):
    """For isotropic ice, the observable terms after averaging the scattering plane are I and Q."""
    header, _, raw = data.partition("\n")
    if (
        header.split() != [str(intervals), str(azimuths)]
        or azimuths % 2
        or azimuths < 2
        or intervals < 2
    ):
        raise ValueError("Неверная размерность угловой сетки")
    row = np.fromstring(raw, sep=" ").reshape(intervals + 1, azimuths, 19)
    if not (
        np.isfinite(row).all()
        and (row[..., 3] >= 0).all()
        and np.allclose(
            row[..., 0],
            np.linspace(180 - SPAN_DEG, 180, intervals + 1)[:, None],
            rtol=0,
            atol=0.00051,
        )
        and np.allclose(row[..., 1], np.arange(azimuths) * 360 / azimuths, rtol=0, atol=0.00051)
    ):
        raise ValueError("Проверьте углы и интенсивности MBS-fast")
    # MBS uses a fixed incident basis, but rotates its output basis by
    # azimuth off the pole. Undo this rotation on output Q,U before the
    # roll integral (M22-M33)/2. At 180° the output basis is fixed again.
    phi = np.deg2rad(row[..., 1])
    phi[-1] = 0.0
    lin = (
        np.cos(2 * phi) * (row[..., 8] - row[..., 13])
        + np.sin(2 * phi) * (row[..., 12] + row[..., 9])
    ) / 2
    iq = np.stack((row[..., 3], lin), axis=-1)[::-1]
    if np.any(abs(iq[..., 1]) > iq[..., 0] * (1 + 3e-5) + 1e-20):
        raise ValueError("Нефизическая интенсивность вблизи обратного направления")
    return iq.reshape(intervals + 1, azimuths // 2, 2, 2).mean(axis=1)


def solve_cone(dat, args):
    with TemporaryDirectory(prefix="cirrus-cone-") as directory:
        folder = Path(directory)
        (folder / "ice.dat").write_text(dat)
        (folder / "beam_log.dat").symlink_to(os.devnull)
        cmd = ["nice", "-n", "12", *args] if shutil.which("nice") else args
        proc = subprocess.run(
            cmd,
            cwd=folder,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=240,
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
        )
        if proc.returncode:
            raise RuntimeError(
                f"MBS-fast, код {proc.returncode}. " + proc.stderr[-240:].decode(errors="replace")
            )
        grid = args.index("--grid")
        return parse_cone(
            (folder / "out/out.dat").read_text(), int(args[grid + 4]), int(args[grid + 3])
        )


def angular_sample(sample, exact, cache=None, progress=None, cancel=None, *, grid=(NTH, NPHI)):
    """Run actual off-axis calculations with the very same input meshes."""
    cfg = sample.optics
    exe = binary()
    args = command(exe, sample.shot.laser["nm"], cfg.depth, 1, "fast")
    a = args.index("--grid")
    intervals, azimuths = grid
    args[a + 1 : a + 5] = [str(180 - SPAN_DEG), "180", str(azimuths), str(intervals)]
    meta = {
        "version": 2,
        "geometry": sample.geometry_hash(),
        "solver": identity(exe),
        "args": args[1:],
    }
    key = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    filename = cache / f"cone-{key}.npz" if cache is not None else None
    ids = sample.indices
    n = len(ids)
    curves = np.full((n, intervals + 1, 2, 2), np.nan)
    if filename is not None and filename.exists():
        previous, x = load(filename)
        if previous == meta and x.shape == curves.shape:
            curves = x

    def verify(j, v):
        b = exact[j, -1]
        expect = np.array([b[0, 0], (b[1, 1] - b[2, 2]) / 2])
        if np.max(abs(v[0] - expect)) > 3e-5 * max(expect[0], 1e-16):
            raise ArithmeticError(f"Разные матрицы MBS-fast при 180° для частицы {ids[j]}")

    for j in np.flatnonzero(np.isfinite(curves).all(axis=(1, 2, 3))):
        verify(j, curves[j])
    missing = np.flatnonzero(~np.isfinite(curves).all(axis=(1, 2, 3)))
    done = n - len(missing)
    if progress:
        progress(done, n)

    def calculate(j):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Расчёт остановлен")
        try:
            values = solve_cone(sample.geometry(ids[j]), args)
        except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"Угловая сетка, частица {ids[j]}. {exc}") from exc
        verify(j, values)
        return values

    if missing.size:
        with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
            jobs = iter(missing)
            futures = {pool.submit(calculate, j): j for j in islice(jobs, cfg.workers)}
            try:
                while futures:
                    ready, _ = wait(futures, return_when=FIRST_COMPLETED)
                    for future in ready:
                        curves[futures.pop(future)] = future.result()
                        done += 1
                        if progress:
                            progress(done, n)
                        if cancel is not None and cancel.is_set():
                            raise InterruptedError("Расчёт остановлен")
                        if filename is not None and done % 64 == 0:
                            save(filename, meta, curves, compressed=False)
                        j = next(jobs, None)
                        if j is not None:
                            futures[pool.submit(calculate, j)] = j
            finally:
                for future in futures:
                    future.cancel()
                if filename is not None:
                    save(filename, meta, curves)
    return meta, curves
