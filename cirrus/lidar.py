"""One-way illumination only. Positions are metres, angles in SI unless labelled."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from . import alignment, rotation, turbulence
from .box import Box
from .geometry import Shapes
from .habits import HOLLOW, LABELS, NAMES
from .mesh import triangles
from .physics import motion_fields, transient
from .sampling import describe
from .spectrum import distribution

ROOT = Path(__file__).resolve().parents[1]
DEVICES = json.loads((ROOT / "data/lidars.json").read_text())
EARTH_M = 6371000.0
EDGE = 0.20
N_MACRO = 12000


@dataclass(frozen=True)
class Shot:
    device: str = "atlid"
    channel: int = 0
    case: str = "verify6"
    seed: int = 42
    divergence: float | None = None
    orbit: float | None = None
    tilt: float | None = None
    length: float = 10.0
    u: float = 0.36
    v: float = 0.16
    cloud: str = "isotropic"
    aligned: float = 0.10
    sigma: float = 0.5
    scan: float = 0.0
    median_um: float | None = None
    gamma_k: float = 2.0
    rotation_s: float = 0.25
    shear: float = 0.0
    epsilon: float = 0.0
    flow_seed: int = 0

    def __post_init__(self):
        distribution(self.median_um, self.gamma_k)
        if not (self.epsilon == 0 or 1e-8 <= self.epsilon <= 0.01) or not (
            isinstance(self.flow_seed, int) and 0 <= self.flow_seed <= 2**31 - 1
        ):
            raise ValueError(
                "Допустимы ε = 0 или 10⁻⁸…10⁻² м²/с³ и целый номер потока 0…2147483647"
            )
        if self.cloud != "dynamic" and self.epsilon:
            raise ValueError("Турбулентность доступна в режиме вращения в потоке")
        if not (0 <= self.rotation_s <= 2 and -10 <= self.shear <= 10):
            raise ValueError("Время вращения от 0 до 2 с, градиент ветра от −10 до 10 с⁻¹")
        if (
            self.cloud not in alignment.CLOUDS
            or not 0 <= self.aligned <= 1
            or not 0.05 <= self.sigma <= 5
        ):
            raise ValueError("Проверьте тип облака, долю пластинок и разброс наклона")
        if self.device not in DEVICES or not 0 <= self.channel < len(self.instrument["channels"]):
            raise ValueError("Неизвестный прибор или канал")
        if self.case not in ("verify6", "verify2") or not 0 <= self.seed <= 2**31 - 1:
            raise ValueError("Недопустимый участок")
        if not (
            5 <= self.angle <= 200
            and 300 <= self.altitude <= 800
            and 0 <= self.pointing <= 10
            and -10 <= self.scan <= 10
            and 0.5 <= self.length <= 150
            and np.hypot(self.u, self.v) <= 2
        ):
            raise ValueError("Параметры за пределами модели")

    @property
    def instrument(self):
        return DEVICES[self.device]

    @property
    def laser(self):
        return self.instrument["channels"][self.channel]

    @property
    def angle(self):
        return self.laser["urad"] if self.divergence is None else self.divergence

    @property
    def altitude(self):
        return self.instrument["orbit_km"] if self.orbit is None else self.orbit

    @property
    def pointing(self):
        return self.instrument["tilt_deg"] if self.tilt is None else self.tilt


@lru_cache(maxsize=12)
def target(case, median_um=None, gamma_k=2.0):
    return Box(10**9, seed=42, case=case, median_um=median_um, gamma_k=gamma_k)


def cloud_box(shot):
    if shot.median_um is None:
        return target(shot.case)
    return target(shot.case, shot.median_um, shot.gamma_k)


def cloud_patch(shot):
    if shot.median_um is None:
        return patch(shot.case, shot.seed)
    return patch(shot.case, shot.seed, shot.median_um, shot.gamma_k)


def beam(shot):
    pop = cloud_box(shot).pop
    inst, laser = shot.instrument, shot.laser
    spectrum = describe(pop)
    tau = spectrum["ext_m_1"] * shot.length
    rs = EARTH_M + shot.altitude * 1000
    rc = EARTH_M + pop.air.z
    # Along-track tilt followed by a signed cross-track scan in the plane
    # perpendicular to the along-track tilt axis (zero scan preserves legacy rays).
    along, scan = np.deg2rad([shot.pointing, shot.scan])
    dx, dy = np.sin(along) * np.cos(scan), np.sin(scan)
    lateral = np.hypot(dx, dy)
    alpha = np.arctan2(lateral, np.cos(along) * np.cos(scan)) if shot.scan else along
    beta = np.arcsin(rs / rc * np.sin(alpha))
    distance = rs * np.cos(alpha) - rc * np.cos(beta)
    ex, ey = (dx / lateral, dy / lateral) if lateral else (1.0, 0.0)
    axis = [ex * np.sin(beta), ey * np.sin(beta), -np.cos(beta)]
    # Signed arc distance to the orbital great circle on the cloud-height shell.
    across_m = rc * np.arcsin(ey * np.sin(beta - alpha))
    slope = np.tan(shot.angle * 0.5e-6)
    r = distance * slope
    fov = distance * np.tan(inst["fov_urad"] * 0.5e-6)
    ee = laser.get("ee", 1 - np.exp(-2))
    w = r * np.sqrt(-2 / np.log1p(-ee))
    volume = np.pi * slope**2 * shot.length * (distance**2 + shot.length**2 / 12)
    gate = inst["gate_m"] / np.cos(beta)
    energies = laser["energy_mJ_range"]
    incident = None if energies is None else [2 * e * 1e-3 / (np.pi * w * w) for e in energies]
    return {
        "axis_fluence_J_m2_range": incident,
        "spectrum": spectrum,
        "turbulence": turbulence.scales(pop.air, shot.epsilon),
        "optical_depth": tau,
        "two_way_far_transmission": np.exp(-2 * tau),
        "mean_single_transmission": -np.expm1(-2 * tau) / (2 * tau),
        "range_m": distance,
        "incidence_deg": np.rad2deg(beta),
        "radius_m": r,
        "fov_radius_m": fov,
        "wavelength_m": laser["nm"] * 1e-9,
        "divergence_urad": shot.angle,
        "orbit_km": shot.altitude,
        "tilt_deg": shot.pointing,
        "gaussian_w_m": w,
        "energy_fraction": ee,
        "detector_fraction": 1 - np.exp(-2 * (fov / w) ** 2),
        "volume_m3": volume,
        "expected": volume * pop.n,
        "expected_in_fov": volume * pop.n * min(1, (fov / r) ** 2),
        "length_m": shot.length,
        "gate_slant_m": gate,
        "fwhm_m": w * np.sqrt(2 * np.log(2)),
        "pulse_length_m": None if laser["pulse_ns"] is None else laser["pulse_ns"] * 0.299792458,
        "axis": axis,
        "beam_frame": basis(axis).tolist(),
        "scan_deg": shot.scan,
        "off_nadir_deg": np.rad2deg(alpha),
        "cross_track_m": across_m,
        "edge_phase_rad": np.pi * r * r / (laser["nm"] * 1e-9 * distance),
    }


def basis(axis):
    """Right-handed rows u,v,s in the local cloud system. +s points along the ray."""
    x, y, z = axis
    if y == 0:
        return np.array([[-z, 0, x], [0, -1.0, 0.0], axis])
    u = np.array([-z, 0, x]) / np.hypot(z, x)
    return np.array([u, np.cross(axis, u), axis])


def frame(b):
    return np.asarray(b["beam_frame"])


@lru_cache(maxsize=6)
def patch(case, seed, median_um=None, gamma_k=2.0):
    """Choose one interior subcube. Does not change the original cloud RNG stream."""
    box = target(case) if median_um is None else target(case, median_um, gamma_k)
    rng = np.random.default_rng([seed, 8192])
    tile = int(rng.integers(box.tiles))
    s, p, _ = box.tile(tile)
    w = box.width / box.side
    center = w * np.array(np.unravel_index(tile, [box.side] * 3)) + rng.uniform(
        EDGE / 2, w - EDGE / 2, 3
    )
    idx = np.flatnonzero((np.abs(p - center) <= EDGE / 2).all(axis=1))
    sh = Shapes(s.kind[idx], s.d[idx], s.r[idx], s.q[idx])
    # Isotropic body attitudes are independent of instrument settings.
    rot = Rotation.random(len(idx), random_state=rng).as_matrix()
    return tile, center, box.start[tile] + idx, sh, p[idx], rot


def illumination(b, xyz, d):
    """Beam-frame points. Relative fluence is normalized to the central axis at range R."""
    R = b["range_m"]
    axial = R + xyz[:, 2]
    rho = np.hypot(xyz[:, 0], xyz[:, 1])
    local = axial / R
    w = b["gaussian_w_m"] * local
    r = b["radius_m"] * local
    rad = d / 2
    # Bound variation from transverse displacement, widening and 1/range decay.
    wmin = w * (1 - rad / axial)
    log_bound = (
        -np.log1p(-rad / axial)
        + (2 * rho * rad + rad**2) / wmin**2
        + (rho / w) ** 2 * np.expm1(-2 * np.log1p(-rad / axial))
    )
    amplitude = np.expm1(log_bound)
    phase = np.pi * rad**2 / (b["wavelength_m"] * (np.hypot(axial, rho) - rad))
    incoming = xyz.copy()
    incoming[:, 2] = axial
    incoming = incoming @ frame(b)
    incoming /= np.linalg.norm(incoming, axis=1)[:, None]
    within_gate = abs(xyz[:, 2]) <= b["length_m"] / 2
    return {
        "radial_m": rho,
        "in_core": (rho <= r) & within_gate,
        "in_fov": (rho <= b["fov_radius_m"] * local) & within_gate,
        "relative_fluence": np.exp(-2 * (rho / w) ** 2) / local**2,
        "phase_rad": phase,
        "amplitude_bound": amplitude,
        "axial_tilt_phase_rad": 2 * np.pi * rad / b["wavelength_m"] * rho / np.hypot(axial, rho),
        "plane_ok": (phase < 0.1) & (amplitude < 0.01),
        "kx": incoming[:, 0],
        "ky": incoming[:, 1],
        "kz": incoming[:, 2],
    }


@lru_cache(maxsize=8)
def patch_attitudes(shot):
    _, center, _, shapes, positions, poses = cloud_patch(shot)
    if shot.cloud == "dynamic":
        air = cloud_box(shot).pop.air
        fields = dict(
            kind=shapes.kind,
            d_um=shapes.d * 1e6,
            r=shapes.r,
            **motion_fields(air, shapes),
        )
        return rotation.evolve(
            air,
            fields,
            poses,
            shot.rotation_s,
            shot.shear,
            history=True,
            epsilon=shot.epsilon,
            flow_seed=shot.flow_seed,
            xyz=positions - center,
        )
    rot, chosen = alignment.physical(shot, shapes.kind, shapes.d * 1e6, poses, 8211)
    return rot, {"aligned_plate": chosen}, []


def section(shot):
    b = beam(shot)
    tile, center, ids, s, p, _ = cloud_patch(shot)
    rot, orientation, _ = patch_attitudes(shot)
    aligned = orientation["aligned_plate"]
    xyz = (p - center) @ frame(b).T + b["radius_m"] * np.array([shot.u, shot.v, 0.0])
    extra = illumination(b, xyz, s.d)
    rows = dict(
        id=ids,
        kind=s.kind,
        d_um=s.d * 1e6,
        **orientation,
        axis_tilt_deg=alignment.tilt(rot),
        r=s.r,
        q=s.q,
        **motion_fields(cloud_box(shot).pop.air, s),
        x_m=p[:, 0],
        y_m=p[:, 1],
        z_m=p[:, 2],
        u_m=xyz[:, 0],
        v_m=xyz[:, 1],
        s_m=xyz[:, 2],
        **extra,
    )
    return (
        {
            "tile": tile,
            "center_m": center.tolist(),
            "edge_m": EDGE,
            "count": len(ids),
            "eligible_plates": int(
                ((s.kind == alignment.PLATE) & orientation["rotating"]).sum()
                if shot.cloud == "dynamic"
                else alignment.eligible(s.kind, s.d * 1e6).sum()
            ),
            "aligned_plates": int(aligned.sum()),
            "in_core": int(extra["in_core"].sum()),
        },
        rows,
        rot,
    )


def representatives(shot, b, *, guided=False):
    """Uniform frustum sampling, optionally tilted towards high fluence and larger ice."""
    rng = np.random.default_rng([shot.seed, 8193])
    R, L = b["range_m"], b["length_m"]
    t = rng.random(N_MACRO)
    # Invert CDF proportional to (R+s)^2 without subtracting nearly equal cubes.
    base = R - L / 2
    s = base * np.expm1(np.log1p(t * np.expm1(3 * np.log1p(L / base))) / 3) - L / 2
    area = rng.random(N_MACRO)
    if guided:
        # t=(rho/r)^2 is originally uniform on [0,1]. Density proportional to exp(-L t).
        ee = b["energy_fraction"]
        rate = -np.log1p(-ee)
        area = -np.log1p(-ee * area) / rate
        radial_weight = ee / rate * np.exp(rate * area)
    rho = np.sqrt(area) * b["radius_m"] * (1 + s / R)
    phi = 2 * np.pi * rng.random(N_MACRO)
    xyz = np.column_stack([rho * np.cos(phi), rho * np.sin(phi), s])
    pop = cloud_box(shot).pop
    correction = {}
    if guided:
        shapes, size_weight = pop.area_sample(rng, N_MACRO)
        correction = {"size_weight": size_weight, "radial_weight": radial_weight}
    else:
        shapes = pop.sample(rng, N_MACRO)
    fields = illumination(b, xyz, shapes.d)
    return dict(
        u_m=xyz[:, 0],
        v_m=xyz[:, 1],
        s_m=xyz[:, 2],
        kind=shapes.kind,
        d_um=shapes.d * 1e6,
        r=shapes.r,
        q=shapes.q,
        **motion_fields(pop.air, shapes),
        weight=np.full(N_MACRO, b["expected"] / N_MACRO),
        **correction,
        **fields,
    )


def scene(shot):
    b = beam(shot)
    meta, rows, _ = section(shot)
    return {
        "shot": asdict(shot),
        "beam": b,
        "patch": meta,
        "rotation": patch_attitudes(shot)[2],
        "particles": {key: value.tolist() for key, value in rows.items()},
    }


def trajectory(shot, i):
    _, rows, _ = section(shot)
    if not 0 <= i < len(rows["id"]):
        raise ValueError("Нет такого кристалла")
    return transient(
        cloud_box(shot).pop.air,
        rows["d_um"][i] * 1.0e-6,
        rows["mass_kg"][i],
        rows["mean_area_m2"][i],
    )


def mesh_for(shot, i):
    _, _, ids, shapes, _, _ = cloud_patch(shot)
    rot, _, _ = patch_attitudes(shot)
    if not 0 <= i < len(ids):
        raise ValueError("Частица отсутствует в этой пробе")
    return triangles(shapes.at(i)) @ rot[i].T * 1e6


def convex_facets(faces):
    """Undo wall() and fan() in mesh.py, preserving winding and external vertices."""

    def walls(block):
        for a, b in zip(block[::2], block[1::2], strict=True):
            yield (a[0], a[1], a[2], b[2])

    def cap(block):
        if len(block) == 16:  # sloping shoulder of compact and irregular crystals
            yield from walls(block[:12])
            block = block[12:]
        if len(block) != 4:
            raise ValueError("Неизвестная разбивка основания")
        yield (block[0, 0], block[0, 1], *block[:, 2])

    mid = 12 + (len(faces) - 12) // 2
    yield from walls(faces[:12])
    yield from cap(faces[12:mid])
    for face in cap(faces[mid:, ::-1]):
        yield face[::-1]


def particle_dat(mesh, kind, k, *, merge=False):
    """MBS-fast --pf. Map the local incident direction to -Z with +Y as reference."""
    z = -np.asarray(k)
    x = np.cross([0, 1, 0], z)
    x /= np.linalg.norm(x)
    change = np.array([x, np.cross(z, x), z])
    faces = mesh @ change.T
    header = f"{int(kind >= HOLLOW)}\n0\n180 360\n\n"
    if merge and kind < HOLLOW:
        faces = convex_facets(faces)
    blocks = ["\n".join(f"{x:.13g} {y:.13g} {z:.13g}" for x, y, z in f) for f in faces]
    return header + "\n\n".join(blocks) + "\n", change


def to_csv(fields):
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(fields)
    writer.writerows(zip(*fields.values(), strict=True))
    return stream.getvalue()


def bundle(shot, selected=0):
    b = beam(shot)
    meta, rows, rot = section(shot)
    if not 0 <= selected < max(1, meta["count"]):
        raise ValueError("Invalid particle index")
    info = {
        "model": "cirrus-lidar-1",
        "settings": asdict(shot),
        "instrument": shot.instrument,
        "beam": b,
        "patch": meta,
        "families": dict(enumerate(NAMES)),
        "cloud_seed": 42,
        "cloud_size": 10**9,
        "cloud_side_m": cloud_box(shot).width,
        "population_m3": cloud_box(shot).pop.n,
        "air": vars(cloud_box(shot).pop.air),
        "selected_id": int(rows["id"][selected]) if meta["count"] else None,
        "statistical_sample_size": N_MACRO,
        "wavelength_um": shot.laser["nm"] * 0.001,
    }
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED, compresslevel=3) as z:
        z.writestr("beam.json", json.dumps(info, ensure_ascii=False, indent=2))
        from .mbs import sample

        ordinary = sample(shot, "beam")
        overview = ordinary.rows.copy()
        overview.update(
            {
                f"body_to_cloud_{i // 3 + 1}{i % 3 + 1}": col
                for i, col in enumerate(ordinary.poses.reshape(N_MACRO, 9).T)
            }
        )
        z.writestr("representatives.csv", to_csv(overview))
        z.writestr("patch.csv", to_csv(rows))
        if shot.cloud == "dynamic":
            z.writestr(
                "rotation.json",
                json.dumps(
                    {
                        "ids": rows["id"][rows["rotating"]].tolist(),
                        "history": patch_attitudes(shot)[2],
                    },
                    allow_nan=False,
                ),
            )
        if meta["count"]:
            z.writestr("motion.json", json.dumps(trajectory(shot, selected), allow_nan=False))
        rotations = {}
        for i in np.flatnonzero(rows["in_core"]):
            mesh = mesh_for(shot, i)
            k = [rows[a][i] for a in ("kx", "ky", "kz")]
            text, change = particle_dat(mesh, rows["kind"][i], k)
            number = str(rows["id"][i])
            rotations[number] = {
                "body_to_cloud": rot[i].tolist(),
                "cloud_to_mbs": change.tolist(),
            }
            z.writestr("particles/" + number + ".dat", text)
        z.writestr("frames.json", json.dumps(rotations))
        z.writestr("README.md", (ROOT / "LIDAR.md").read_bytes())
        if shot.cloud == "dynamic":
            z.writestr("ROTATION.md", (ROOT / "ROTATION.md").read_bytes())
            z.writestr("TURBULENCE.md", (ROOT / "TURBULENCE.md").read_bytes())
    return buffer.getvalue()


def catalog():
    cases = {}
    for name in ("verify6", "verify2"):
        box = target(name)
        cases[name] = dict(**vars(box.pop.air), n=box.pop.n, iwc=box.pop.iwc, width=box.width)
    return {"devices": DEVICES, "cases": cases, "families": LABELS}
