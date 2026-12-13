"""Reproduce the seed experiment and a section through the gas around a realisation."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from cirrus.bem import operator
from cirrus.crystal import grow_seed, save_trajectory, shape
from cirrus.facets import Kinetics, axes, fields, surface
from cirrus.habits import COLUMN, NAMES, PLATE
from cirrus.mesh import write_obj
from cirrus.sampling import Population
from scripts.gallery import BG, render

DEST = Path("results/facets")
WHITE = "#e1f1fc"
MUTED = "#a6c1d5"
ICE = "#74dcd7"
GOLD = "#ffbb77"
CASES = [
    ("lateral", "Быстрее в ширину", Kinetics(3, 1)),
    ("symmetric", "Одинаковая кинетика", Kinetics(1, 1)),
    ("axial", "Быстрее в высоту", Kinetics(1, 3)),
]


def label(fig, x, y, s, size=13, color=WHITE, align="left", **kw):
    fig.text(x, y, s, ha=align, fontsize=size, color=color, **kw)


def style(ax):
    ax.set_facecolor(BG)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=MUTED, length=0, labelsize=11, pad=7)


def seed_experiment(air):
    times = np.linspace(0, 3600, 121)
    results = {}
    runs = []
    for stem, title, law in CASES:
        a, c = grow_seed(air, 1e-5, 1e-5, times, law)
        save_trajectory(DEST / stem, air, times, a, c)
        runs.append((title, law, a, c))
        results[stem] = {
            "m_basal": law.basal,
            "m_prism": law.prism,
            "width_um": 2e6 * a[-1],
            "height_um": 2e6 * c[-1],
            "aspect": c[-1] / a[-1],
        }
    fig = plt.figure(figsize=(14, 8.4), facecolor=BG)
    label(fig, 0.055, 0.925, "Как меняется форма кристалла за час", 25, weight="bold")
    label(
        fig,
        0.055,
        0.868,
        "Три одинаковые затравки 20 × 20 мкм     /     −46,98 °C     /     289,48 гПа     /     постоянная влажность 101,78 % относительно льда",
        12,
        MUTED,
    )
    common = max(2 * np.hypot(a[-1], c[-1]) for _, _, a, c in runs)
    for i, (title, law, a, c) in enumerate(runs):
        center = 0.196 + i * 0.306
        label(fig, center, 0.797, title, 16, WHITE, "center", weight="medium")
        label(
            fig,
            center,
            0.759,
            f"Торцы  m = {law.basal}     ·     Боковые грани  m = {law.prism}",
            11,
            MUTED,
            "center",
        )
        ax = fig.add_axes([center - 0.114, 0.402, 0.228, 0.35])
        ax.imshow(render(shape(a[-1], c[-1]), (63, -18, 14), scale_m=common), origin="lower")
        ax.axis("off")
        label(
            fig,
            center,
            0.397,
            f"{2e6 * a[-1]:.1f} × {2e6 * c[-1]:.1f} мкм".replace(".", ","),
            15,
            WHITE,
            "center",
        )
        ax = fig.add_axes([center - 0.111, 0.115, 0.230, 0.220])
        style(ax)
        ax.plot(times / 60, a * 2e6, color=ICE, lw=2.7)
        ax.plot(times / 60, c * 2e6, color=GOLD, lw=2.4, ls="--")
        ax.set(xlim=(0, 60), ylim=(18, 50), xticks=[0, 15, 30, 45, 60], yticks=[20, 30, 40, 50])
        ax.grid(axis="y", color=MUTED, alpha=0.19)
    label(fig, 0.055, 0.038, "━━  Ширина, мкм", 12, ICE)
    label(fig, 0.244, 0.038, "┄┄  Высота, мкм", 12, GOLD)
    label(fig, 0.945, 0.038, "Время, мин     /     Общий масштаб", 12, MUTED, "right")
    fig.savefig(DEST / "seed_growth.png", dpi=138)
    plt.close(fig)
    return results


def section(air, a, c):
    # x is along the normal to a side. Compute one quadrant using reflection symmetry.
    x = np.arange(0.5, 100) * 0.8
    xx, zz = np.meshgrid(x, x)
    gas = (xx > np.sqrt(0.75) * a * 1e6) | (zz > c * 1e6)
    points = np.column_stack([np.zeros(gas.sum()), xx[gas], zz[gas]]) * 1e-6
    sup, heat = fields(air, a, c / a, points)

    def mirror(v):
        full = np.full_like(xx, np.nan)
        full[gas] = v
        full = np.concatenate([full[:, ::-1], full], axis=1)
        return np.concatenate([full[::-1, :], full], axis=0)

    x = np.r_[-x[::-1], x]
    s, t = mirror(sup * 100), mirror(heat * 1000)
    np.savez(DEST / "field.npz", y_um=x, z_um=x, supersaturation_percent=s, temperature_excess_mK=t)
    fig = plt.figure(figsize=(13, 7.8), facecolor=BG)
    label(fig, 0.055, 0.925, "Пар и тепло у поверхности пластинки", 24, weight="bold")
    label(
        fig,
        0.055,
        0.865,
        "Сечение через центр кристалла № 128855     /     Начальное состояние VERIFY6     /     Светлая область — лёд",
        13,
        MUTED,
    )
    for i, (data, title, cmap) in enumerate(
        [(s, "Пересыщение относительно льда, %", "viridis"), (t, "Нагрев воздуха, мК", "inferno")]
    ):
        x0 = 0.082 + 0.48 * i
        ax = fig.add_axes([x0, 0.176, 0.356, 0.593])
        label(fig, x0 + 0.178, 0.792, title, 14, WHITE, "center")
        style(ax)
        ax.set_facecolor(WHITE)
        im = ax.imshow(
            data, extent=(-80, 80, -80, 80), origin="lower", cmap=cmap, interpolation="nearest"
        )
        ax.contour(x, x, data, levels=7, colors="white", linewidths=0.65, alpha=0.55)
        ax.set(xticks=[-80, -40, 0, 40, 80], yticks=[-80, -40, 0, 40, 80])
        ax.set_ylabel("Высота от центра, мкм", color=MUTED, fontsize=11)
        ax.set_xlabel("Координата y, мкм", color=MUTED, fontsize=11)
        cb = fig.colorbar(
            im,
            cax=fig.add_axes([x0, 0.065, 0.356, 0.022]),
            orientation="horizontal",
            format=FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")),
        )
        cb.ax.tick_params(colors=MUTED, length=0, pad=6)
        cb.outline.set_visible(False)
    fig.savefig(DEST / "field.png", dpi=135)
    plt.close(fig)


def block(air):
    stats = {}
    with np.load(DEST / "block0.npz") as data:
        expected = {
            "growth": "facets",
            "first_id": 0,
            "total": 10**9,
            "case": "verify6",
            "seed": 42,
            "panels": 4,
            "duration_s": 120.0,
            "dt_s": 1.0,
            "basal": 1,
            "prism": 1,
            "initial_rhi": air.rhi,
        }
        if (
            any(data[key] != value for key, value in expected.items())
            or not np.array_equal(data["critical"], Kinetics().critical(air.t))
            or data["kind"][128855] != PLATE
            or data["kind"][4491] != COLUMN
        ):
            raise ValueError("Run the reference block command from FACETS.md first")
        for k, idx in [(PLATE, 128855), (COLUMN, 4491)]:
            use = data["kind"] == k
            a, c = axes(data["d_m"][use], data["r"][use])
            fa, fc = axes(data["final_d_m"][use], data["final_r"][use])
            info = {
                "count": int(use.sum()),
                "mean_initial_ratio": float(np.mean(c / a)),
                "mean_final_ratio": float(np.mean(fc / fa)),
                "mean_width_change_um": float(np.mean(fa - a) * 2e6),
                "mean_height_change_um": float(np.mean(fc - c) * 2e6),
            }
            final = (k, data["final_d_m"][idx], data["final_r"][idx], data["q"][idx])
            write_obj(DEST / f"{NAMES[k]}_after.obj", final)
            a, c = axes(data["d_m"][idx], data["r"][idx])
            rates = surface(air, a, c / a)
            info["sample"] = {
                "id": idx,
                "initial_width_um": 2e6 * a,
                "initial_height_um": 2e6 * c,
                "final_width_um": 2e6 * axes(final[1], final[2])[0],
                "final_height_um": 2e6 * axes(final[1], final[2])[1],
                "basal_nm_s": 1e9 * rates.mean_basal[0],
                "prism_nm_s": 1e9 * rates.mean_prism[0],
                "heating_mK": 1e3 * rates.heating_K[0],
            }
            info["sample"]["mesh_check"] = []
            for n in (4, 6, 8):
                solved = surface(air, a, c / a, panels=n)
                info["sample"]["mesh_check"].append(
                    {
                        "panels": n,
                        "C_over_a": operator(c / a, n).capacitance,
                        "basal_nm_s": solved.mean_basal[0] * 1.0e9,
                        "prism_nm_s": solved.mean_prism[0] * 1.0e9,
                    }
                )
            stats[NAMES[k]] = info
            if k == PLATE:
                section(air, a, c)
    return stats


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    air = Population().air
    summary = {
        "air": vars(air),
        "critical": Kinetics().critical(air.t).tolist(),
        "steady_bath_3600s": seed_experiment(air),
        "closed_block_120s": block(air),
    }
    (DEST / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
