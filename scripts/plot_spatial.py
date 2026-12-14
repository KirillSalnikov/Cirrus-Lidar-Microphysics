"""Recreate the one-page Russian summary of spacing and lidar controls."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from cirrus.lidar import ROOT

RESULTS = ROOT / "results/parcel"
NAVY, TEXT, LINES = "#102e47", "#49647b", "#dce6ed"
BLUE, GREEN, GOLD = "#245c9e", "#04796d", "#aa481b"
CASES = ("verify2", "verify6")


def decimal(x, k=2, sign=False):
    return (("+" if sign and x > 0 else "") + f"{x:.{k}f}").replace(".", ",").replace("-", "−")


def chart(samples, profiles):
    fig = Figure(figsize=(14, 10), dpi=100, facecolor="white")
    n = samples["samples"]
    m = len(profiles["seeds"])
    if (
        samples["baseline"]["width_m"] != 0.2
        or samples["baseline"]["duration_s"] != 1
        or samples["baseline"]["probe_mm"] != 25
    ):
        raise ValueError("This figure is for 20 cm samples over 1 s with a 25 mm beam radius.")

    def label(x, y, s, size=10, color=NAVY, bold=False, align="left"):
        fig.text(
            x,
            y,
            s,
            ha=align,
            va="center",
            fontsize=size,
            color=color,
            weight="bold" if bold else "regular",
        )

    def rule(y):
        fig.add_artist(Line2D([0.04, 0.96], [y, y], color=LINES, transform=fig.transFigure, lw=0.9))

    label(0.04, 0.963, "CIRRUS LAB    /    МИКРОФИЗИКА ЛЬДА", 10, GREEN, True)
    label(0.96, 0.963, "EARTHCARE    ·    355 нм    ·    ScIce", 10, TEXT, False, "right")
    label(0.04, 0.914, "Концентрация, ближайший сосед и сигнал лидара", 22, NAVY, True)
    label(
        0.04,
        0.873,
        f"На каждый пролёт приходится {n} статических проб, {n} наборов по три сценария движения и {m} набора по восемь сценариев колонки.",
        11,
        TEXT,
    )
    rule(0.837)

    def panel(x, y, name, unit):
        label(x, y, name, 14, NAVY, True)
        label(x, y - 0.033, unit, 10, TEXT)

    def axis(x, y, xlim, xticks, rows, labels, left=0.097, width=0.304):
        ax = fig.add_axes([x + left, y, width, 0.182])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelcolor=TEXT, labelsize=9.6)
        ax.set_xlim(xlim)
        ax.set_ylim(rows - 0.4, -0.6)
        ax.set_xticks(xticks, labels=[decimal(v, 0) for v in xticks])
        ax.set_yticks(range(rows), labels=labels)
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=0.8, color=LINES)
        for k in range(rows):
            ax.axhline(k, lw=0.6, c=LINES, zorder=-2)
        return ax

    def mark(ax, s, y, color, marker="o", scale=1.0):
        mean = scale * s["mean"]
        xerr = scale * (s["mean_ci95"][1] - s["mean"])
        ax.errorbar(
            mean,
            y,
            xerr=xerr,
            fmt=marker,
            color=color,
            ms=5.5,
            capsize=3.6,
            lw=1.5,
            mew=1.1,
            zorder=3,
        )

    def note(ax, x, y, v, col, dx, dy=0):
        ax.annotate(
            v,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            va="center",
            ha="right" if dx < 0 else "left",
            fontsize=9.8,
            color=col,
            weight="bold",
        )

    def legend(ax, ncol=2):
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(-0.25, -0.17),
            frameon=False,
            ncols=ncol,
            columnspacing=1.35,
            handletextpad=0.5,
            fontsize=9.4,
            labelcolor=TEXT,
        )

    def symbol(ax, color, marker, title, style=""):
        ax.plot([], [], marker=marker, color=color, ms=5.5, ls=style, lw=1.8, label=title)

    data = samples["cases"]
    panel(
        0.04,
        0.796,
        "Граница пробы меняет оценку",
        "Среднее расстояние до ближайшего центра, мм   ·   куб 20 см",
    )
    ax = axis(
        0.04,
        0.547,
        (14.8, 20.55),
        range(15, 21),
        2,
        ["VERIFY2", "VERIFY6"],
        left=0.078,
        width=0.345,
    )
    for k, c in enumerate(CASES):
        v = data[c]["static"]
        a, b = v["full_mm"], v["truncated_mm"]
        ax.plot([a["mean"], b["mean"]], [k, k], lw=2.3, c="#aebfca")
        for z, color, offset, shape in [(a, GREEN, -12, "o"), (b, GOLD, 12, "s")]:
            mark(ax, z, k, color, shape)
            note(ax, z["mean"], k, decimal(z["mean"]), color, offset)
    symbol(ax, GREEN, "o", "Поиск во всём облаке")
    symbol(ax, GOLD, "s", "Только внутри пробы")
    legend(ax)
    panel(
        0.535,
        0.796,
        "Как концентрация меняется с высотой",
        "Число кристаллов на литр   ·   высота относительно самолёта",
    )
    ax = axis(
        0.535,
        0.547,
        (18, 48),
        range(20, 50, 5),
        5,
        ["+200 м", "+100 м", "0 м", "−100 м", "−200 м"],
        left=0.068,
        width=0.336,
    )
    for c, col in zip(CASES, [BLUE, GREEN], strict=True):
        for mode, style, mk in [("moments", "-", "o"), ("iwc", "--", None)]:
            v = [r["n_l"] for r in data[c]["column"] if r["profile"] == mode][::-1]
            ax.plot(v, range(5), style, marker=mk, color=col, lw=2, ms=5.5)
            if mk:
                note(ax, v[2], 2, c.upper(), col, 10 if c == "verify6" else -10)
    symbol(ax, TEXT, "o", "Ледность и экстинкция", "-")
    symbol(ax, TEXT, None, "Только ледность", "--")
    legend(ax)
    rule(0.456)
    panel(
        0.04,
        0.415,
        "Группировка и разброс сигнала",
        "Коэффициент вариации по карте, %   ·   радиус 25 мм   ·   через 1 с",
    )
    ax = axis(
        0.04, 0.165, (42, 75), range(45, 76, 5), 2, ["VERIFY2", "VERIFY6"], left=0.078, width=0.345
    )
    for k, c in enumerate(CASES):
        a, b = [data[c][model]["scan_cv1"] for model in ["uniform", "clustered"]]
        ax.plot([100 * a["mean"], 100 * b["mean"]], [k, k], lw=2.3, c="#aebfca")
        for z, color, offset, shape in [(a, BLUE, -31, "o"), (b, GOLD, 31, "s")]:
            mark(ax, z, k, color, shape, 100.0)
            note(ax, z["mean"] * 100, k, decimal(z["mean"] * 100, 1), color, offset)
    symbol(ax, BLUE, "o", "Однородный старт")
    symbol(ax, GOLD, "s", "Начальная группировка 0,8")
    legend(ax)
    panel(
        0.535,
        0.415,
        "Что даёт удвоение концентрации",
        "Изменение сигнала Ми на высоте полёта, %   ·   ATLID через 120 с",
    )
    ax = axis(
        0.535,
        0.165,
        (0, 112),
        range(0, 101, 20),
        2,
        ["VERIFY2", "VERIFY6"],
        left=0.068,
        width=0.336,
    )
    for k, c in enumerate(CASES):
        for model, col, dy, shape in [
            ("double", GREEN, -0.15, "o"),
            ("raw_double", BLUE, 0.15, "s"),
        ]:
            stat = profiles["cases"][c][model]["paired_change_pct"]["mie_Mm_inv_sr_inv_120"]
            ax.plot(
                [0, stat["mean"]],
                [k + dy, k + dy],
                lw=3.2,
                c=col,
                alpha=0.43,
                solid_capstyle="round",
            )
            mark(ax, stat, k + dy, col, shape)
            note(ax, stat["mean"], k + dy, decimal(stat["mean"], 1, True), col, 9)
    symbol(ax, GREEN, "o", "Сохраняется ледность")
    symbol(ax, BLUE, "s", "Сохраняются размеры")
    legend(ax)
    rule(0.085)
    label(
        0.04,
        0.057,
        "Отрезки у точек показывают 95 %-е интервалы для средних по выборкам. В карте узкого пучка учтены 48 × 48 положений оси без ослабления.",
        9.6,
        TEXT,
    )
    label(
        0.04,
        0.028,
        "Группировка и поле скорости заданы в модели. Источник профилей FAAM и EarthCARE    ·    Hogan и др.    ·    doi.org/10.5281/zenodo.22043988    ·    CC BY 4.0",
        9.1,
        TEXT,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RESULTS)
    folder = parser.parse_args().folder
    samples = json.loads((folder / "checks.json").read_text())
    profiles = json.loads((folder / "profiles.json").read_text())
    with mpl.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
        fig = chart(samples, profiles)
        fig.savefig(folder / "comparison.png", dpi=150)
        fig.savefig(
            folder / "comparison.pdf",
            metadata={
                "Title": "Концентрация, ближайший сосед и сигнал лидара",
                "Author": "Cirrus Lab",
                "CreationDate": None,
            },
        )


if __name__ == "__main__":
    main()
