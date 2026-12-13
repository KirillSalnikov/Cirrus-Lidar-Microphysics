"""Transverse rotation of settling ice prisms, SI. See ROTATION.md for limits."""

import numpy as np
from scipy.spatial.transform import Rotation

from . import alignment
from .geometry import radius
from .habits import COLUMN, PLATE
from .turbulence import Flow

# Jiang et al., arXiv:2005.05634, table I. Signed restoring
# amplitude at 45 deg, Re based on largest semiaxis, scales as sin(2 theta).
# For the missing thin-disk entry at Re=0.3 use the correction at 1/3.
RATIOS = np.array([1 / 6, 1 / 3, 0.5, 1.0, 2.0, 3.0, 6.0])
TORQUE = np.array(
    [
        [0.746 * 0.853 / 0.681, 0.853, 0.707, 0.0, -0.393, -0.340, -0.226],
        [0.746, 0.681, 0.558, 0.0, -0.291, -0.244, -0.159],
        [0.547, 0.497, 0.416, 0.0, -0.185, -0.136, -0.065],
    ]
)


def restoring(beta, re):
    values = np.array([np.interp(beta, RATIOS, row) for row in TORQUE])
    x = np.clip(np.log10(np.maximum(re, 0.3) / 0.3), 0, 2)
    return (
        values[0]
        + np.minimum(x, 1) * (values[1] - values[0])
        + np.maximum(x - 1, 0) * (values[2] - values[1])
    )


def resistance(mu, a, beta):
    """Transverse Stokes resistance of spheroid. Gustavsson et al., S5."""
    beta = np.asarray(beta)
    b = np.where(abs(beta - 1) < 1e-5, 0.99, beta)
    gamma = np.where(b < 1, np.arccos(np.minimum(1, b)), np.arccosh(np.maximum(1, b))) / (
        b * np.sqrt(abs(b * b - 1))
    )
    c = 8 * (b**4 - 1) / (9 * b * ((2 * b * b - 1) * gamma - 1))
    return 6 * np.pi * mu * a**3 * np.where(abs(beta - 1) < 1e-5, 4 / 3, c)


def torques(n, k, zeta, shape, shear):
    # Convective torque K n_z (n × ez) plus transverse Jeffery torque,
    # for the local velocity gradient du_x/dz = shear. No axial spin.
    x, y, z = n.T
    result = np.column_stack((k * z * y, -k * z * x, np.zeros_like(z)))
    if shear:
        result += (0.5 * shear * zeta)[:, None] * np.column_stack(
            (
                (shape - 1) * x * y,
                1 - y * y + shape * (z * z - x * x),
                -(1 + shape) * y * z,
            )
        )
    return result


def evolve(
    air,
    row,
    initial,
    duration,
    shear,
    *,
    history=False,
    step=0.0001,
    epsilon=0.0,
    flow_seed=0,
    xyz=None,
):
    """Drift/relax/drift on SO(3), exact viscous decay at fixed director."""
    kind = row["kind"]
    n = len(kind)
    a = radius(PLATE, row["d_um"] * 1e-6, row["r"], 0)
    longest = a * np.maximum(1.0, row["r"])
    re = longest * row["fall_m_s"] * air.density / air.viscosity
    allowed = ((kind == PLATE) | (kind == COLUMN)) & (re <= 10)
    plate = kind[allowed] == PLATE
    a, b = a[allowed], row["r"][allowed]
    shape = (b * b - 1) / (b * b + 1)
    inertia = row["mass_kg"][allowed] * a * a * (5 / 24 + b * b / 3)
    zeta = resistance(air.viscosity, a, b)
    k = (
        2
        * restoring(b, re[allowed])
        * air.density
        * longest[allowed] ** 3
        * row["fall_m_s"][allowed] ** 2
    )
    fields = {
        "rotating": allowed,
        "initial_tilt_deg": alignment.tilt(initial),
        "rotation_Re": np.where((kind == PLATE) | (kind == COLUMN), re, 0.0),
        "rotation_extrapolated": allowed & ((re < 0.3) | (row["r"] < 1 / 6) | (row["r"] > 6)),
    }
    out = initial.copy()
    poses = initial[allowed].copy()
    omega = np.zeros((len(a), 3))
    records = []
    steps = int(np.ceil(duration / step)) if len(a) else 0
    dt = duration / max(1, steps)
    gain = -np.expm1(-dt * zeta / inertia)[:, None]
    checkpoints = set(np.linspace(0, steps, min(121, steps + 1), dtype=int)) if history else set()
    flow = None
    if epsilon and len(a):
        if xyz is None:
            raise ValueError("Для турбулентности нужны координаты частиц")
        flow = Flow(
            air,
            epsilon,
            flow_seed,
            xyz[allowed],
            row["fall_m_s"][allowed],
            row["d_um"][allowed] * 1e-6,
        )

    def driving_force(t, n):
        if flow is None:
            return torques(n, k, zeta, shape, shear)
        forcing = flow.torque(t, n, k, zeta, shape)
        if shear:
            forcing += torques(n, 0.0, zeta, shape, shear)
        return forcing

    for j in range(steps + 1):
        if j in checkpoints or j == steps:
            torque = driving_force(j * dt, poses[:, :, 2]) - zeta[:, None] * omega
            if history:
                angle = alignment.tilt(poses)
                stress = flow.diagnostics(j * dt) if flow else {}
                records.append(
                    {
                        "time_s": j * dt,
                        **{name: value.tolist() for name, value in stress.items()},
                        "tilt_deg": angle.tolist(),
                        "speed_rad_s": np.linalg.norm(omega, axis=1).tolist(),
                        "torque_Nm": np.linalg.norm(torque, axis=1).tolist(),
                    }
                )
        if j == steps:
            break
        poses = Rotation.from_rotvec(0.5 * dt * omega).as_matrix() @ poses
        driving = driving_force((j + 0.5) * dt, poses[:, :, 2])
        omega += gain * (driving / zeta[:, None] - omega)
        poses = Rotation.from_rotvec(0.5 * dt * omega).as_matrix() @ poses
    out[allowed] = poses
    for name, value in [
        ("angular_speed_rad_s", np.linalg.norm(omega, axis=1)),
        ("net_torque_Nm", np.linalg.norm(torque, axis=1)),
        ("inertia_kg_m2", inertia),
        ("angular_drag_Nms", zeta),
        ("restoring_Nm", k),
    ]:
        fields[name] = np.zeros(n)
        fields[name][allowed] = value
    if flow:
        for name, value in flow.diagnostics(duration).items():
            fields[name] = np.zeros(n)
            fields[name][allowed] = value
    fields["aligned_plate"] = np.zeros(n, dtype=bool)
    fields["aligned_plate"][allowed] = plate & (alignment.tilt(poses) <= 1)
    return out, fields, records
