"""One-page comparison of particle optics and apparent EarthCARE returns."""

import json

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from cirrus.lidar import ROOT

RESULTS = ROOT / "results/column"
FLIGHTS = (("verify2", "7 ноября 2024"), ("verify6", "14 января 2025"))
METHODS = (
    ("scice", "Таблицы ScIce"),
    ("regular", "Базовые формы"),
    ("varied", "Вариации форм"),
    ("relief", "Формы и рельеф"),
    ("angular", "Рельеф и угловая сетка"),
)
INK, SLATE, BLUE, TEAL, ORANGE = "#102f46", "#536b7d", "#3a638b", "#007669", "#ac491f"


def decimal(value, digits):
    return f"{value:.{digits}f}".replace(".", ",")


def values(shapes, angular, case):
    runs = {r["scenario"]: r for r in shapes if r["case"] == case}
    trials = angular[case]
    paths = trials["paths"]
    if not all(
        r["replicates"] == trials["batches"] == 12
        and r["count"] == 1024
        and r["path_samples"] == paths["samples"] == 1024
        and r["calibrate"]
        for r in runs.values()
    ):
        raise ValueError("The plotted comparison requires the full paired studies")
    relief = runs["relief"]
    if abs(relief["mie_Mm_inv_sr_inv"] - paths["fixed_mie"]["mean"]) > 1e-10:
        raise ValueError("Mismatched receiver or particle population")
    rows = []
    for mode, _ in METHODS:
        v = runs.get(mode, relief)
        ratio = (v["S_sr"], v["S_batch_se_sr"])
        mie = (v["mie_Mm_inv_sr_inv"], v["mie_Mm_inv_sr_inv_batch_se"])
        if mode == "angular":
            mie = paths["mie"]["mean"], paths["mie"]["batch_se"]
        rows.append((ratio, mie))
    return (
        rows,
        (relief["acm_S_sr"], trials["observed_mie"]),
        (paths["ray"], trials["observed_ray"]),
    )


def chart(shapes, angular):
    fig = Figure(figsize=(14, 9.3), facecolor="white", dpi=100)
    defaults = dict(ha="left", va="center")

    def label(x, y, text, size, color=INK, bold=False, align="left"):
        fig.text(
            x,
            y,
            text,
            color=color,
            fontsize=size,
            fontweight="bold" if bold else "regular",
            **(defaults | {"ha": align}),
        )

    def divider(y):
        fig.add_artist(
            Line2D([0.04, 0.96], [y, y], transform=fig.transFigure, lw=0.8, color="#cedae1")
        )

    label(0.04, 0.958, "CIRRUS LAB    /    EARTHCARE", 10, TEAL, True)
    label(
        0.96,
        0.958,
        "355 нм     ·     3° от надира     ·     100 м     ·     t = 0 с",
        10,
        SLATE,
        align="right",
    )
    label(0.04, 0.900, "Лидарное отношение и сигнал на высоте самолёта", 23, INK, True)
    label(
        0.04,
        0.853,
        "Для каждого пролёта использованы 12 выборок по 1024 частицы. Отрезки показывают одну стандартную ошибку по выборкам.",
        11,
        SLATE,
    )
    divider(0.814)
    for i, (case, day) in enumerate(FLIGHTS):
        rows, reference, ray = values(shapes, angular, case)
        top = 0.777 - 0.334 * i
        label(0.04, top, case.upper(), 16, INK, True)
        label(0.04, top - 0.034, day, 10, SLATE)
        for k, (title, benchmark, left) in enumerate(
            (
                ("Лидарное отношение S, ср", "ACM-CAP", 0.251),
                ("Ослабленный сигнал Ми, Мм⁻¹ ср⁻¹", "ATLID", 0.629),
            )
        ):
            digits = 2 if not k else 3
            anchor = reference[k]
            label(left, top, title, 12, INK, True)
            label(left, top - 0.034, benchmark + "   " + decimal(anchor, digits), 10, ORANGE, True)
            ax = fig.add_axes((left, top - 0.244, 0.21, 0.184))
            ax.set_ylim(4.5, -0.5)
            xmax = 40 if not k else 10 if i == 0 else 4
            ax.set_xlim(0, xmax)
            ax.set_xticks(range(0, xmax + 1, 10 if not k else 2 if i == 0 else 1))
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            ax.tick_params(axis="x", colors=SLATE, labelsize=9, length=0, pad=5)
            ax.set_axisbelow(True)
            ax.grid(axis="x", linewidth=0.75, color="#dae4ea")
            ax.axvline(anchor, color=ORANGE, lw=1.6, ls=(0, (3, 2)))
            for j, (mode, name) in enumerate(METHODS):
                mean, error = rows[j][k]
                if not 0 <= mean - error <= mean + error < xmax:
                    raise ValueError("The confidence bars exceed the panel scale")
                primary = mode == "angular"
                tone = TEAL if primary else BLUE
                ax.errorbar(
                    mean,
                    j,
                    xerr=error,
                    fmt="o",
                    markersize=6.5,
                    color=tone,
                    capsize=3,
                    capthick=1.3,
                    elinewidth=1.7,
                )
                transform = ax.get_yaxis_transform()
                if not k:
                    ax.text(
                        -1.005,
                        j,
                        name,
                        transform=transform,
                        fontsize=11,
                        color=TEAL if primary else INK,
                        fontweight="bold" if primary else "regular",
                        **defaults,
                    )
                stat = decimal(mean, digits) + " ± " + decimal(error, digits)
                ax.text(
                    1.055,
                    j,
                    stat,
                    transform=transform,
                    fontsize=10.4,
                    color=TEAL if primary else INK,
                    fontweight="bold" if primary else "regular",
                    **defaults,
                )
        label(
            0.04,
            top - 0.289,
            "Рэлеевский сигнал для последней строки    "
            + decimal(ray[0]["mean"], 4)
            + " ± "
            + decimal(ray[0]["batch_se"], 4)
            + "    ·    ATLID   "
            + decimal(ray[1], 4)
            + " Мм⁻¹ ср⁻¹",
            10,
            SLATE,
        )
        divider(top - 0.305)
    label(
        0.04,
        0.107,
        "Рельеф граней задан до 1°. В последней строке меняется сечение при многократном рассеянии. Значение S при 180° сохраняется.",
        10,
        INK,
    )
    label(
        0.04,
        0.075,
        "Размеры согласованы с ледностью ACM-CAP. При восстановлении ACM-CAP использованы данные ATLID. Это зависимые сравнения.",
        10,
        INK,
    )
    label(
        0.04,
        0.034,
        "Профили FAAM и EarthCARE    ·    Hogan и др.    ·    doi.org/10.5281/zenodo.22043988    ·    CC BY 4.0",
        9,
        SLATE,
    )
    return fig


def main():
    shapes = json.loads((RESULTS / "sensitivity.json").read_text())["summary"]
    angular = json.loads((RESULTS / "angular_series.json").read_text())["summary"]
    with mpl.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
        fig = chart(shapes, angular)
        fig.savefig(RESULTS / "comparison.png", dpi=150)
        fig.savefig(
            RESULTS / "comparison.pdf",
            metadata={
                "Title": "Лидарное отношение и сигнал на высоте самолёта",
                "Author": "Cirrus Lab",
                "CreationDate": None,
            },
        )


if __name__ == "__main__":
    main()
