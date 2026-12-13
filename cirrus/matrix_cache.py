"""Bounded local cache for fixed-orientation MBS matrices, before receiver weighting."""

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

from .lidar import ROOT

CACHE = ROOT / ".cirrus-cache"
MAX_BYTES = 256 * 1024**2


@lru_cache(maxsize=1)
def _geometry_version():
    digest = hashlib.sha256()
    for module in (
        "mbs",
        "lidar",
        "geometry",
        "mesh",
        "habits",
        "importance",
        "alignment",
        "rotation",
        "turbulence",
        "sampling",
        "spectrum",
    ):
        digest.update((ROOT / "cirrus" / (module + ".py")).read_bytes())
    return digest.digest()


def key(sample, meta):
    """Include the entire ordered population, even if only a subset is requested."""
    digest = hashlib.sha256(_geometry_version())
    for name in ("args", "mode", "worker_sha256", "executable_sha256"):
        digest.update(json.dumps(meta[name]).encode())
    digest.update(sample.sampling.encode())
    for key in ("id", "kind", "d_um", "r", "q", "kx", "ky", "kz"):
        digest.update(np.ascontiguousarray(sample.rows[key]).tobytes())
    if sample.shot.cloud == "dynamic":
        # Time and shear sweeps keep the same base population. Each cached
        # orientation is checked separately, including the non-rotating rows.
        digest.update(b"dynamic")
    else:
        digest.update(sample.poses.tobytes())
    return digest.hexdigest()


class MatrixCache:
    def __init__(self, directory, sample, meta):
        self.path = Path(directory) / ("mbs-" + key(sample, meta) + ".npz")
        self.ids = sample.indices
        self.poses = sample.poses if sample.shot.cloud == "dynamic" else None
        self.shape = (len(sample.poses), sample.intervals + 1, 4, 4)
        self.rate = None

    def _read(self):
        try:
            with np.load(self.path, allow_pickle=False) as data:
                m = data["matrix"]
                if m.dtype == np.float64 and m.shape == self.shape:
                    if self.poses is not None:
                        poses = data["poses"]
                        if poses.shape != self.poses.shape:
                            return None
                        m[np.any(poses != self.poses, axis=(1, 2))] = np.nan
                    if "seconds_per_particle" in data:
                        rate = float(data["seconds_per_particle"])
                        if np.isfinite(rate) and rate > 0:
                            self.rate = rate
                    return m
        except (OSError, ValueError, KeyError, BadZipFile, EOFError):
            pass
        return None

    def fill(self, output):
        data = self._read()
        if data is not None:
            rows = data[self.ids]
            mask = np.isfinite(rows).all(axis=(1, 2, 3))
            output[mask] = rows[mask]

    def store(self, output, rate=None):
        """A missing or read-only cache must never invalidate a successful run."""
        good = np.isfinite(output).all(axis=(1, 2, 3))
        if not good.any():
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            data = self._read()
            if data is None:
                data = np.full(self.shape, np.nan)
            data[self.ids[good]] = output[good]
            with NamedTemporaryFile(dir=self.path.parent, delete=False) as f:
                temp = Path(f.name)
                try:
                    extra = {"poses": self.poses} if self.poses is not None else {}
                    np.savez(f, matrix=data, seconds_per_particle=rate or self.rate or 0.0, **extra)
                    f.close()
                    temp.replace(self.path)
                finally:
                    temp.unlink(missing_ok=True)
            entries = sorted(
                (
                    (p.stat().st_mtime_ns, p.stat().st_size, p)
                    for p in self.path.parent.glob("mbs-*.npz")
                    if re.fullmatch(r"mbs-[a-f0-9]{64}\.npz", p.name)
                ),
                reverse=True,
            )
            size = 0
            for _, length, path in entries:
                size += length
                if size > MAX_BYTES:
                    path.unlink(missing_ok=True)
        except OSError:
            return
