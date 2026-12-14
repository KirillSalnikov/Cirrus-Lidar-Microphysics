"""Loopback-only viewer, with no access to arbitrary project files."""

import argparse
import csv
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, urlencode, urlsplit

import numpy as np

from .evolution_web import Experiments
from .forms import forms_catalog, inspect_form
from .presets import settings_preview
from .lidar import (
    N_MACRO,
    ROOT,
    Shot,
    beam,
    bundle,
    catalog,
    cloud_patch,
    mesh_for,
    representatives,
    scene,
    trajectory,
)
from .scatter import EXAMPLE_KEYS, EXAMPLES, Jobs, solver_info
from .spacing import patch_neighbors
from .parcel_web import ParcelJobs

JOBS = Jobs()
EVOLUTION = Experiments()
PARCELS = ParcelJobs()
ASSETS = {
    "/forms": ("forms.html", "text/html"),
    "/forms.js": ("forms.js", "text/javascript"),
    "/forms.css": ("forms.css", "text/css"),
    "/crystal.js": ("crystal.js", "text/javascript"),
    "/crystal.css": ("crystal.css", "text/css"),
    "/raster.js": ("raster.js", "text/javascript"),
    "/physics.js": ("physics.js", "text/javascript"),
    "/settings.js": ("settings.js", "text/javascript"),
    "/settings.css": ("settings.css", "text/css"),
    "/guidance.js": ("guidance.js", "text/javascript"),
    "/help.js": ("help.js", "text/javascript"),
    "/help.css": ("help.css", "text/css"),
    "/parcel": ("parcel.html", "text/html"),
    "/parcel.js": ("parcel.js", "text/javascript"),
    "/gap.js": ("gap.js", "text/javascript"),
    "/profile_link.js": ("profile_link.js", "text/javascript"),
    "/parcel_plots.js": ("parcel_plots.js", "text/javascript"),
    "/parcel_view.js": ("parcel_view.js", "text/javascript"),
    "/parcel.css": ("parcel.css", "text/css"),
    "/evolution": ("evolution.html", "text/html"),
    "/evolution.js": ("evolution.js", "text/javascript"),
    "/surface.js": ("surface.js", "text/javascript"),
    "/evolution.css": ("evolution.css", "text/css"),
    "/scice": ("scice.html", "text/html"),
    "/scice.js": ("scice.js", "text/javascript"),
    "/scice.css": ("scice.css", "text/css"),
    "/": ("index.html", "text/html"),
    "/regions": ("regions.html", "text/html"),
    "/regions.js": ("regions.js", "text/javascript"),
    "/regions.css": ("regions.css", "text/css"),
    "/factors": ("factors.html", "text/html"),
    "/factors.js": ("factors.js", "text/javascript"),
    "/factors.css": ("factors.css", "text/css"),
    "/turbulence": ("turbulence.html", "text/html"),
    "/turbulence.css": ("turbulence.css", "text/css"),
    "/turbulence.js": ("turbulence.js", "text/javascript"),
    "/dynamics.js": ("dynamics.js", "text/javascript"),
    "/micro.js": ("micro.js", "text/javascript"),
    "/micro.css": ("micro.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
    "/scene.js": ("scene.js", "text/javascript"),
    "/scatter.js": ("scatter.js", "text/javascript"),
    "/depth.js": ("depth.js", "text/javascript"),
    "/scatter.css": ("scatter.css", "text/css"),
    "/app.css": ("app.css", "text/css"),
    "/logo.svg": ("logo.svg", "image/svg+xml"),
}


def params(query):
    values = dict(parse_qsl(query, strict_parsing=True, max_num_fields=32))
    selected = int(values.pop("i", 0))
    if not 0 <= selected < 100000:
        raise ValueError("Недопустимый индекс")
    data = {}
    for k, v in values.items():
        if k not in Shot.__dataclass_fields__:
            raise ValueError("Неизвестный параметр")
        data[k] = (
            v
            if k in ("device", "case", "cloud")
            else int(v)
            if k in ("channel", "seed", "flow_seed")
            else float(v)
        )
    return Shot(**data), selected


def response(path, query):
    if path == "/api/parcel" or path.startswith("/api/parcel/"):
        return PARCELS.response(path, query)
    if path == "/api/evolution" or path.startswith("/api/evolution/"):
        return EVOLUTION.response(path)
    if path in ("/api/scice", "/scice-particles.csv"):
        from .scice_app import query_model

        return query_model(query, download=path.endswith(".csv"))
    if path in (
        "/scice.json",
        "/scice.csv",
        "/verify2-folds.json",
        "/verify6-folds.json",
        "/noise.json",
    ):
        mime = "text/csv" if path.endswith(".csv") else "application/json"
        name = path[1:].replace("scice.", "fits.")
        return mime + "; charset=utf-8", (ROOT / "results/scice" / name).read_bytes()
    if path in ("/experiments.csv", "/cone.csv", "/cone.json", "/turbulence.json"):
        folder = ROOT / "results/turbulence"
        if path == "/turbulence.json":
            with (folder / "experiments.csv").open() as f:
                rows = [
                    {k: float(v) for k, v in row.items() if k != "geometry"}
                    for row in csv.DictReader(f)
                ]
            data = {"trials": rows, "cone": json.loads((folder / "cone.json").read_text())}
            return "application/json; charset=utf-8", json.dumps(data, allow_nan=False).encode()
        mime = "text/csv" if path.endswith(".csv") else "application/json"
        return mime + "; charset=utf-8", (folder / path[1:]).read_bytes()
    if path == "/transfer.csv":
        return "text/csv; charset=utf-8", (ROOT / "results/transfer/transfer.csv").read_bytes()
    if path == "/spectra.csv":
        return "text/csv; charset=utf-8", (ROOT / "results/spectra/spectra.csv").read_bytes()
    if path in ("/regions.json", "/regions.csv", "/beams.csv", "/convergence.csv"):
        kind = "application/json" if path.endswith(".json") else "text/csv"
        return kind + "; charset=utf-8", (ROOT / "results/regions" / path[1:]).read_bytes()
    if path in ("/factors.json", "/factors.csv"):
        kind = "application/json" if path.endswith(".json") else "text/csv"
        return kind + "; charset=utf-8", (ROOT / "results/factors" / path[1:]).read_bytes()
    if path == "/examples/":
        return "text/html; charset=utf-8", (EXAMPLES / "index.html").read_bytes()
    if path == "/examples/summary.csv":
        return "text/csv; charset=utf-8", (EXAMPLES / "summary.csv").read_bytes()
    if path in {f"/examples/{name}.zip" for name in EXAMPLE_KEYS}:
        return "application/zip", (EXAMPLES / path.split("/")[-1]).read_bytes()
    if path in ASSETS:
        name, kind = ASSETS[path]
        return kind + "; charset=utf-8", (ROOT / "web" / name).read_bytes()
    if path in ("/validation.json", "/validation.csv"):
        kind = "application/json" if path.endswith(".json") else "text/csv"
        return kind + "; charset=utf-8", (ROOT / "results/scatter" / path[1:]).read_bytes()
    if path == "/api/forms":
        data = forms_catalog()
    elif path == "/api/form":
        data = inspect_form(query)
    elif path == "/api/initial":
        data = settings_preview(query)
    elif path == "/api/catalog":
        data = catalog()
        data["solver"] = solver_info()
    elif path.startswith("/api/scatter/"):
        job_id = path.removeprefix("/api/scatter/")
        if job_id.endswith(".zip"):
            return "application/zip", JOBS.download(job_id[:-4])
        data = JOBS.get(job_id).status()
    else:
        shot, i = params(query)
        if path == "/api/scene":
            data = scene(shot)
            data["neighbors"] = patch_neighbors(shot.case, shot.seed, shot.median_um, shot.gamma_k)
        elif path == "/api/neighbors.csv":
            from .lidar import to_csv

            _, center, ids, shapes, xyz, _ = cloud_patch(shot)
            nb = patch_neighbors(shot.case, shot.seed, shot.median_um, shot.gamma_k)
            delta = np.asarray(nb["delta_mm"]).reshape(-1, 3)
            local = 1e3 * (xyz - center)
            fields = {
                "id": ids,
                "diameter_um": shapes.d * 1e6,
                **{k + "_mm": x for k, x in zip("xyz", local.T, strict=True)},
                "nearest_id": nb["id"],
                "nearest_diameter_um": nb["diameter_um"],
                **{
                    "nearest_" + k + "_mm": x for k, x in zip("xyz", (local + delta).T, strict=True)
                },
                "nearest_in_probe": [int(v >= 0) for v in nb["index"]],
                "distance_mm": nb["distance_mm"],
                "gap_lower_mm": nb["gap_lower_mm"],
                "inside_only_mm": nb["inside_only_mm"],
            }
            return "text/csv; charset=utf-8", to_csv(fields).encode()
        elif path == "/api/dynamics":
            data = trajectory(shot, i)
        elif path == "/api/points":
            sample = representatives(shot, beam(shot))
            fields = ["u_m", "v_m", "s_m", "relative_fluence", "d_um", "kind"]
            points = np.column_stack([sample[k] for k in fields])
            return "application/octet-stream", points.astype("<f4").tobytes()
        elif path == "/api/meshes":
            count = len(cloud_patch(shot)[2])
            blocks = []
            for j in range(count):
                mesh = mesh_for(shot, j)
                blocks.extend(([len(mesh)], mesh.ravel()))
            blob = np.concatenate(blocks).astype("<f4").tobytes() if blocks else b""
            return "application/octet-stream", blob
        elif path == "/api/mesh":
            data = mesh_for(shot, i).tolist()
        elif path == "/api/export":
            count = len(cloud_patch(shot)[2])
            if i >= max(count, 1):
                raise ValueError("Нет такого кристалла")
            return "application/zip", bundle(shot, i)
        else:
            raise FileNotFoundError
    return "application/json; charset=utf-8", json.dumps(
        data, ensure_ascii=False, allow_nan=False
    ).encode()


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        parts = urlsplit(self.path)
        action = "evolution" if parts.path.startswith("/api/evolution") else "scatter"
        if parts.path.startswith("/api/parcel"):
            action = "parcel"
        if (
            self.headers.get("X-Cirrus-Action") != action
            or self.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin"
        ):
            self.send_error(403)
            return
        try:
            replay_path = "/api/evolution/replay/"
            if parts.path == "/api/parcel" or parts.path.startswith(
                ("/api/parcel/scan/", "/api/parcel/compare/")
            ):
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 16384:
                    raise ValueError("Некорректная длина запроса")
                parent = parts.path.rsplit("/", 1)[1] if parts.path != "/api/parcel" else None
                result = PARCELS.start(
                    self.rfile.read(size),
                    parent=parent,
                    scan=parts.path.startswith("/api/parcel/scan/"),
                )
            elif parts.path.startswith("/api/parcel/cancel/"):
                result = PARCELS.cancel(parts.path.removeprefix("/api/parcel/cancel/"))
            elif parts.path == "/api/evolution" or parts.path.startswith(replay_path):
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 16384:
                    raise ValueError("Некорректная длина запроса")
                source = (
                    parts.path[len(replay_path) :] if parts.path.startswith(replay_path) else None
                )
                result = EVOLUTION.start(self.rfile.read(size), source)
            elif parts.path.startswith("/api/evolution/cancel/"):
                result = EVOLUTION.cancel(parts.path.removeprefix("/api/evolution/cancel/"))
            elif parts.path == "/api/scatter":
                args = dict(parse_qsl(parts.query, strict_parsing=True, max_num_fields=32))
                scope = args.pop("scope", "patch")
                depth = int(args.pop("depth", "8"))
                saved_only = args.pop("saved", "0") == "1"
                mode = args.pop("mode", "full")
                count = int(args.pop("count", str(N_MACRO)))
                sampling = args.pop("sampling", "uniform")
                shot, idx = params(urlencode(args))
                result = JOBS.start(
                    shot, scope, idx, depth, saved_only, mode=mode, count=count, sampling=sampling
                )
            elif parts.path.startswith("/api/cancel/"):
                result = JOBS.cancel(parts.path.removeprefix("/api/cancel/"))
            else:
                self.send_error(404)
                return
        except FileNotFoundError:
            self.send_error(404)
            return
        except ValueError as exc:
            self.reply("application/json", json.dumps({"message": str(exc)}).encode(), 400)
            return
        self.reply("application/json", json.dumps(result, allow_nan=False).encode())

    def do_GET(self):
        parts = urlsplit(self.path)
        try:
            kind, data = response(parts.path, parts.query)
        except (ValueError, OverflowError) as exc:
            self.send_error(400, "Invalid input", str(exc))
            return
        except FileNotFoundError:
            self.send_error(404)
            return
        self.reply(kind, data)

    def reply(self, kind, data, status=200):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
        )
        if kind == "application/zip":
            name = "cirrus-scatter" if self.path.startswith("/api/scatter/") else "cirrus-lidar"
            if self.path.startswith("/examples/"):
                name = urlsplit(self.path).path.split("/")[-1][:-4]
            elif self.path.startswith("/api/parcel/"):
                name = "cirrus-parcel"
                if urlsplit(self.path).path.endswith("/controls.zip"):
                    name += "-controls"
                elif "/example-" in self.path:
                    name += "-" + urlsplit(self.path).path.rsplit("/example-", 1)[-1].removesuffix(
                        ".zip"
                    )
            elif self.path.startswith("/api/evolution/"):
                key = urlsplit(self.path).path.rsplit("/", 1)[-1]
                name = "cirrus-column"
                if key == "verification.zip":
                    name += "-verification"
                elif key.startswith("example-"):
                    name += "-" + key.removeprefix("example-").removesuffix(".zip")
            self.send_header("Content-Disposition", f'attachment; filename="{name}.zip"')
        self.end_headers()
        try:
            self.wfile.write(data)
        except (ConnectionResetError, BrokenPipeError):
            pass


def main():
    parser = argparse.ArgumentParser(description="Веб-приложение для моделирования пучка лидара")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
