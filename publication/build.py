"""Generate GitHub-readable notes and a static companion to the Russian guide.

Run from the repository root with .venv/bin/python -m publication.build.
All plotted data come from versioned results or from the local beam model.
"""

import csv
import json
import shutil
import statistics
from html import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from cirrus.habits import LABELS, NAMES
from cirrus.lidar import DEVICES, ROOT, Shot, beam

HERE = ROOT / "publication"
DEST = ROOT / "docs"
GRAPH = DEST / "plots"
REPO = "https://github.com/KirillSalnikov/Cirrus-Lidar-Microphysics"
SRC = REPO + "/blob/main/"
COLORS = ("#047b85", "#cc5724", "#5553ae", "#817838")
chapters = []
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#b9cbce",
        "text.color": "#102b40",
        "axes.labelcolor": "#203f54",
        "xtick.color": "#3f596b",
        "ytick.color": "#3f596b",
        "font.size": 11,
        "svg.fonttype": "none",
    }
)


def read(name):
    file = ROOT / "results" / name
    if file.suffix == ".json":
        return json.loads(file.read_text())
    with file.open() as stream:
        return list(csv.DictReader(stream))


def fmt(x):
    if isinstance(x, str):
        return x
    if x == 0:
        return "0"
    if 0 < abs(x) < 0.001:
        return f"{x:.2g}".replace(".", ",")
    if float(x).is_integer():
        return f"{x:,.0f}".replace(",", " ")
    decimals = max(0, 4 - int(np.floor(np.log10(abs(x)))))
    number = f"{x:,.{decimals}f}".replace(",", " ")
    if decimals:
        number = number.rstrip("0").rstrip(".")
    return number.replace(".", ",")


def chapter(slug, title, subtitle, context, note, files, manual):
    chapters.append(
        {
            "slug": slug,
            "title": title,
            "subtitle": subtitle,
            "context": context,
            "note": note,
            "files": files,
            "manual": manual,
            "views": [],
        }
    )


def view(name, unit, heads, rows, cols, *, legend=None, kind="bar", log=False, tip="", labels=None):
    entry = chapters[-1]
    ref = entry["slug"] + str(len(entry["views"]) + 1)
    fig, ax = plt.subplots(figsize=(9.7, 4.0), layout="constrained")
    ax.grid(axis="y", color="#dce6e9", linewidth=0.75)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7)
    ax.set_ylabel(unit, labelpad=11)
    if log:
        ax.set_yscale("log")
    x = np.arange(len(rows))
    plotted = []
    for j, k in enumerate(cols):
        y = [r[k] for r in rows]
        plotted.extend(y)
        kw = {"color": COLORS[j], "label": (legend or [heads[v] for v in cols])[j]}
        if kind == "bar":
            bw = 0.72 / len(cols)
            ax.bar(x + (j - 0.5 * (len(cols) - 1)) * bw, y, width=0.94 * bw, **kw)
        else:
            ax.plot(x, y, marker="o", ms=5, lw=2.3, **kw)
    if log:
        ax.set_ylim(min(plotted) * 0.7, max(plotted) * 1.6)
    if kind == "line" and not log and min(plotted) > 0:
        ax.set_ylim(bottom=min(plotted) * 0.9)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v)))
    ax.set_xticks(x, labels if labels is not None else [fmt(r[0]) for r in rows], fontsize=10)
    if len(cols) > 1:
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.005),
            frameon=False,
            ncol=len(cols),
            fontsize=10,
        )
    fig.savefig(
        GRAPH / (ref + ".png"), dpi=170, facecolor="white", metadata={"Software": "Cirrus Lab"}
    )
    plt.close(fig)
    with (DEST / "data" / (ref + ".csv")).open("w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerows([heads, *rows])
    entry["views"].append(
        {
            "name": name,
            "heads": heads,
            "rows": rows,
            "ref": ref,
            "tip": tip + (" Вертикальная шкала логарифмическая." if log else ""),
        }
    )


def experiments():
    sizes = read("billion.json")
    shape = dict(zip(NAMES, LABELS, strict=True))
    chapter(
        "population",
        "Миллиард кристаллов",
        "Какой объём занимает облако и насколько близко соседние частицы?",
        "VERIFY6 · 14 января 2025 года. Гистограмма зонда FAAM задаёт размеры и концентрацию. Формы выбраны по условным частотам PHIPS. Масштаб подогнан по ледности EarthCARE.",
        f"Сторона куба {fmt(sizes['side_m'])} м, блоков 4096. Среднее расстояние до соседа по выборке {fmt(1000 * sizes['mean_sampled_neighbor_m'])} мм, по пуассоновской формуле {fmt(1000 * sizes['mean_poisson_neighbor_m'])} мм. Равномерный случайный старт не описывает турбулентное сгущение.",
        ["PHYSICS.md", "OBSERVATIONS.md", "results/billion.json"],
        3,
    )
    view(
        "Состав облака",
        "Доля по числу, %",
        ["Семейство", "Частиц", "Доля, %"],
        [(shape[k], v, 100 * v / sizes["count"]) for k, v in sizes["classes"].items()],
        [2],
        labels=[
            "Компакт.",
            "Неправ.",
            "Пластина",
            "Столбик",
            "Полый",
            "Розетка",
            "Сросток",
            "Агрегат",
        ],
        tip="Доли по числу и по массе различаются. Здесь показана одна реализация с номером 42.",
    )
    rows = []
    for case in ("verify2", "verify6"):
        b = beam(Shot(case=case))
        s = b["spectrum"]
        rows.append(
            [
                case.upper(),
                s["number_m3"] / 1000,
                s["median_um"],
                s["iwc_mg_m3"],
                s["ext_m_1"] * 1000,
            ]
        )
    view(
        "Два пролёта",
        "Медиана D₅₀, мкм",
        ["Пролёт", "N, л⁻¹", "D₅₀, мкм", "IWC, мг/м³", "α, км⁻¹"],
        rows,
        [2],
        tip="Размеры после калибровки по ледности. Характеристики вычислены по распределению и контрольной выборке.",
    )
    chapter(
        "growth",
        "Как растут грани",
        "Из одинаковой затравки можно получить пластинку или столбик.",
        "Начальные ширина и высота по 20 мкм. Влажность относительно льда 101,78%, температура −46,98 °C. В течение часа запас пара поддерживается постоянным.",
        "В варианте с медленными торцами ширина доходит до 41,43 мкм. При медленных боковых гранях высота достигает 47,77 мкм. Это проверка чувствительности к кинетике, параметры присоединения не измерены.",
        ["FACETS.md", "results/facets/summary.json", "results/facets/field.png"],
        11,
    )
    runs = [read("facets/" + key + ".csv") for key in ["lateral", "symmetric", "axial"]]
    for metric, title, unit, scale in [
        ("c_over_a", "Отношение высоты к ширине", "H / (2a)", 1),
        ("width_um", "Ширина", "Ширина, мкм", 1),
        ("height_um", "Высота", "Высота, мкм", 1),
        ("mass_kg", "Масса", "Масса, нг", 1e12),
    ]:
        view(
            title,
            unit,
            ["Время, мин", "Медленные торцы", "Одинаковые показатели", "Медленные боковые грани"],
            [
                [int(float(group[0]["t_s"]) / 60), *[float(t[metric]) * scale for t in group]]
                for group in list(zip(*runs, strict=True))[::10]
            ],
            [1, 2, 3],
            kind="line",
            tip="Время по горизонтали в минутах. Показатели присоединения на торцах и боковых гранях равны соответственно 3 и 1, 1 и 1, 1 и 3.",
        )
    chapter(
        "lidars",
        "Пятно и поле приёма",
        "Пять орбитальных лидаров над одним и тем же слоем.",
        "Верхняя тропосфера в условиях VERIFY6. Для каждого прибора берём первый канал каталога, штатный наклон и участок длиной 10 м. Углы расходимости и поля приёма полные.",
        "У ATLID при 36 мкрад диаметр контура около 13,82 м. Поперечное сканирование меняет наклон у облака, дальность и местоположение. Оценка числа частиц относится только к пересечению луча с заданным слоем.",
        ["LIDAR.md", "data/lidars.json", "cirrus/lidar.py"],
        14,
    )

    def footprint(label, shot):
        b = beam(shot)
        return [
            label,
            b["range_m"] / 1000,
            2 * b["radius_m"],
            2 * b["fov_radius_m"],
            b["expected"] / 1e6,
            b["incidence_deg"],
            b["cross_track_m"] / 1000,
        ]

    h = [
        "Прибор",
        "Дальность, км",
        "Пучок, м",
        "Приём, м",
        "Частиц, млн",
        "У облака, °",
        "Сдвиг, км",
    ]
    view(
        "Пять лидаров",
        "Диаметр, м",
        h,
        [footprint(v["name"], Shot(device=k)) for k, v in DEVICES.items()],
        [2, 3],
        tip="Граница пучка определяется долей энергии. Поле приёма задаётся геометрической апертурой по углу.",
    )
    for device in ["atlid", "caliop"]:
        view(
            DEVICES[device]["name"] + " · сканирование",
            "Угол у облака, °",
            ["Сканирование", *h[1:]],
            [footprint(f"{x}°", Shot(device=device, scan=x)) for x in range(-10, 11, 2)],
            [5],
            kind="line",
            tip="Угол вдоль орбиты равен 3°. Знак поперечного угла определяет сторону смещения.",
        )
    f = read("factors/factors.json")
    chapter(
        "shapes",
        "Форма, число и отражения",
        "Почему два облака с одинаковым числом частиц дают разный сигнал?",
        "VERIFY2 · ATLID · 355 нм · 35 мДж · 3° · 10 м. Сравниваем число фотонов на идеальной апертуре без ослабления. В опытах с формой все представители заменены одним семейством.",
        "Одинаковая концентрация не означает одинаковую ледность. При сравнении семейств показаны оба условия. Глубина трассировки меняет пути внутри кристалла. Число встреч между кристаллами рассмотрено отдельно.",
        ["FACTORS.md", "SCATTERING.md", "results/factors/factors.csv"],
        18,
    )
    for dep in [12, 8]:
        rows = [
            [
                shape[r["name"]],
                r["photons"],
                r["photons_fixed_iwc"],
                100 * r["delta"],
                100 * r["rse"],
            ]
            for r in f["shapes"]
            if r["depth"] == dep
        ]
        view(
            f"Форма · глубина {dep}",
            "Фотонов за импульс",
            ["Форма", "При одинаковой N", "При одинаковой IWC", "δ, %", "Ошибка при равной N, %"],
            rows,
            [1, 2],
            tip="Деполяризация δ равна отношению поперечного канала к параллельному.",
            labels=[r[0].replace("Компактный кристалл", "Компактный") for r in rows],
        )
    view(
        "Концентрация",
        "Фотонов за импульс",
        ["N, л⁻¹", "Частиц, млн", "Фотонов", "δ, %"],
        [[r["n_l"], r["expected"] / 1e6, r["photons"], 100 * r["delta"]] for r in f["density"]],
        [2],
        tip="Состав фиксирован. Без ослабления возврат линейно растёт с концентрацией.",
    )
    view(
        "Глубина трассировки",
        "Фотонов за импульс",
        ["Глубина", "Фотонов", "δ, %", "Ст. ошибка, %"],
        [[r["depth"], r["photons"], 100 * r["delta"], 100 * r["rse"]] for r in f["depth"]],
        [1],
        tip="Глубина 12 служит конечным ориентиром. Она не доказывает сходимость при дальнейшем росте глубины.",
    )
    chapter(
        "orientation",
        "Квазигоризонтальные пластинки",
        "Насколько узок зеркальный блик и как влияет наклон лидара?",
        "VERIFY2 · 355 нм · глубина 8. Меняем наклон вдоль орбиты и долю выровненных среди одиночных пластинок размером 100–3000 мкм. Остальные частицы ориентированы изотропно.",
        "Приближение к надиру усиливает вклад пластинок, нормаль которых направлена на спутник. Здесь задан разброс наклона, а в опыте с ветром ориентация получается из уравнений движения.",
        ["FACTORS.md", "cirrus/alignment.py", "results/factors/factors.csv"],
        12,
    )
    for sigma in [0.5, 0.1, 1, 2]:
        sub = [r for r in f["orientation"] if r["sigma"] == sigma and r["depth"] == 8]
        view(
            "Разброс " + fmt(sigma) + "°",
            "Фотонов за импульс",
            ["Наклон", "0%", "1%", "10%", "100%"],
            [
                [
                    fmt(angle) + "°",
                    *[
                        r["photons"]
                        for r in sorted(sub, key=lambda v: v["aligned"])
                        if r["tilt"] == angle
                    ],
                ]
                for angle in sorted({r["tilt"] for r in sub})
            ],
            [1, 2, 3, 4],
            log=True,
            tip="Проценты в легенде относятся только к подходящим пластинкам. Приведён возврат без потерь.",
        )
    chapter(
        "spectrum",
        "Ширина спектра размеров",
        "Как меняется сигнал при сохранении концентрации?",
        "VERIFY2 · 42,20 л⁻¹ · ATLID · 3° · 10 м · глубина 12. Сопоставлены калиброванная полётная гистограмма и три усечённых гамма-распределения.",
        "При одной и той же медиане уменьшение k даёт более тяжёлый хвост крупных частиц. Растут масса льда, геометрическая экстинкция и возврат. Гамма-спектр не подгонялся по ледности.",
        ["PHYSICS.md", "results/spectra/spectra.csv"],
        5,
    )
    names = ["Полёт", "124 / 2", "124 / 0,8", "180 / 0,8"]
    rows = [
        [
            label,
            *[
                float(r[k])
                for k in (
                    "d10_um",
                    "median_um",
                    "d90_um",
                    "iwc_mg_m3",
                    "photons",
                    "photons_after_segment_extinction",
                )
            ],
        ]
        for label, r in zip(names, read("spectra/spectra.csv"), strict=True)
    ]
    for title, unit, idx in [
        ("Квантили", "Размер, мкм", [1, 2, 3]),
        ("Ледность", "Ледность, мг/м³", [4]),
        ("Возврат", "Фотонов за импульс", [5, 6]),
    ]:
        view(
            title,
            unit,
            ["D₅₀ / k", "D₁₀", "D₅₀", "D₉₀", "IWC, мг/м³", "Без потерь", "С ослаблением"],
            rows,
            idx,
            tip="В подписях указаны медиана в мкм и параметр формы k. Учитывается первый порядок рассеяния.",
        )
    chapter(
        "convergence",
        "Сходимость по участкам",
        "Помогают ли новые участки при редких ярких отражениях?",
        "В изотропном облаке VERIFY2 сравниваем непересекающиеся кубы с ребром 20 см, два предела трассировки, сканирование +5° и отдельную серию пучков.",
        "Для 128 кубов при глубине 12 относительная стандартная ошибка около 9,8%. Для 32 пучков с направленной выборкой около 3,5%. Объёмы и методы выборки различаются. Редкий блик может временно увеличить ошибку.",
        ["REGIONS.md", "results/regions/convergence.csv", "results/regions/regions.json"],
        19,
    )
    raw = read("regions/convergence.csv")
    for group, title in [
        ("cubes12", "Кубы · 12"),
        ("cubes10", "Кубы · 10"),
        ("scan12", "Сканирование +5°"),
        ("beam12", "Пучки · 12"),
    ]:
        view(
            title,
            "Относительная стандартная ошибка, %",
            ["Наблюдений", "Частиц", "β, Мм⁻¹ ср⁻¹", "δ, %", "Ст. ошибка, %"],
            [
                [
                    int(r["observations"]),
                    int(r["particles"]),
                    float(r["beta"]) * 1e6,
                    100 * float(r["delta"]),
                    100 * float(r["relative_se"]),
                ]
                for r in raw
                if r["group"] == group and int(r["observations"]) in (2, 4, 8, 16, 32, 64, 128)
            ],
            [4],
            kind="line",
            tip="По горизонтали число накопленных наблюдений удваивается. Каждая следующая оценка включает предыдущие данные.",
        )
    chapter(
        "multiple",
        "Перенос между частицами",
        "Сколько света приходит после повторных встреч с кристаллами?",
        "ATLID · среда VERIFY2. Сравниваем однократное рассеяние с ослаблением и сумму порядков от 1 до 12 для разных длин слоя и ориентаций.",
        "В изотропном полётном спектре добавка растёт с 0,46% на 10 м до 6,44% на 150 м. В последнем режиме меняется и сам спектр. Учтён один разворот и малоугловые отклонения на обоих плечах пути.",
        ["ROTATION.md", "results/transfer/transfer.csv", "cirrus/multiple.py"],
        21,
    )
    a = read("transfer/transfer.csv")
    titles = [
        "Изотропно · 10 м",
        "Изотропно · 150 м",
        "Поворот · 3°",
        "Поворот · надир",
        "Сдвиг · 3 с⁻¹",
        "Гамма · 150 м",
    ]
    view(
        "Доля повторных",
        "Доля порядков 2–12, %",
        ["Сценарий", "τ", "Порядок 1", "Всего", "Повторные, %"],
        [
            [
                name,
                float(r["tau"]),
                float(r["order_1"]),
                float(r["total"]),
                100 * float(r["multiple_share"]),
            ]
            for name, r in zip(titles, a, strict=True)
        ],
        [4],
        labels=["10 м", "150 м", "Поворот 3°", "Надир", "Сдвиг", "Гамма"],
        tip="Два столбца возврата даны в фотонах за импульс. Поворот длится 0,25 с. Гамма-режим задаёт D₅₀ = 180 мкм, k = 0,8.",
    )
    view(
        "Первые пять порядков",
        "Фотонов за импульс",
        ["Порядок", titles[0], titles[1], titles[5]],
        [[i, *[float(a[j][f"order_{i}"]) for j in (0, 1, 5)]] for i in range(1, 6)],
        [1, 2, 3],
        log=True,
        tip="Первый порядок означает встречу с одним кристаллом. Второй добавляет ещё одну встречу.",
    )
    chapter(
        "wind",
        "Турбулентность и блик",
        "Сохраняется ли зеркальный возврат при случайном ветре?",
        "В каждом направлении зафиксирована выборка VERIFY2. Вращение длится 0,25 с. Для пяти ненулевых ε использовано по 12 реализаций поля. Без турбулентности выполнен один контроль для каждого угла.",
        "Для ε = 10⁻⁴ м²/с³ медианный возврат в надир около 152 фотонов против 244 885 в контроле. При 3° изменение медианы меньше одного фотона. Размах по ветру не измеряет изменчивость между облаками.",
        ["TURBULENCE.md", "results/turbulence/experiments.csv", "results/turbulence/cone.csv"],
        13,
    )
    a = read("turbulence/experiments.csv")
    eps = ["0", "10⁻⁶", "10⁻⁵", "10⁻⁴", "10⁻³", "10⁻²"]
    for tilt in (0, 3):
        data = []
        for j, e in enumerate(sorted({float(v["epsilon"]) for v in a})):
            sub = [r for r in a if float(r["epsilon"]) == e and float(r["tilt_deg"]) == tilt]
            s = [float(r["single"]) for r in sub]
            data.append(
                [
                    eps[j],
                    min(s),
                    statistics.median(s),
                    max(s),
                    100 * statistics.median(float(r["single_rse"]) for r in sub),
                ]
            )
        view(
            "Надир" if tilt == 0 else "ATLID · 3°",
            "Фотонов за импульс",
            ["ε, м²/с³", "Минимум", "Медиана", "Максимум", "Медиана ошибки, %"],
            data,
            [1, 2, 3],
            kind="line",
            log=not tilt,
            tip="Сигнал первого порядка с ослаблением в слое 10 м. Показаны дискретные уровни диссипации. Ошибка оценена по частицам.",
        )
    view(
        "Проверка M₁₁",
        "Фотонов за импульс",
        ["ε, м²/с³", "Постоянное M₁₁", "Угловая сетка", "Изменение, %"],
        [
            [eps[j], float(r["flat"]), float(r["angular"]), 100 * (float(r["ratio"]) - 1)]
            for j, r in enumerate(read("turbulence/cone.csv"))
        ],
        [1, 2],
        log=True,
        tip="Неполяризованный свет, поле № 0. Только путь с разворотом на пластинке и одной дополнительной встречей при возвращении. В основной сигнал этот тест не добавлен.",
    )
    chapter(
        "retrieval",
        "Обратная задача ScIce",
        "Точное совпадение сигнала ещё не определяет размер кристаллов.",
        "Подбираем медиану D₅₀, параметр k и доли пяти классов в ScIce-2025. Для двух пролётов заданы концентрация с самолёта и три цели ACM-CAP. Отдельно проверены синтетические трёхволновые сигналы.",
        "Для VERIFY6 совместный подбор почти точно совпал со средними целями. На отложенных участках ошибка достигла 57,1%. В примере MBS-fast с D₅₀ = 124 мкм и k = 2 подгонка дала 187,6 мкм и k = 20 при оптической ошибке 2,57%.",
        ["SCICE.md", "results/scice/fits.csv", "results/scice/fits.json"],
        23,
    )
    fits = read("scice/fits.json")
    modes = {
        "median": "Медиана",
        "size": "Медиана и k",
        "mix": "Доли",
        "median_mix": "Медиана и доли",
        "all": "Все",
        "oap": "Зонд и доли",
    }
    for key in ["verify2", "verify6"]:
        rows = [
            [title, p["median"], p["k"], p["mape"] * 100, p["test_mape"] * 100]
            for mode, title in modes.items()
            for p in [fits[key]["fits"][mode]]
        ]
        view(
            key.upper(),
            "Средняя абсолютная относительная ошибка, %",
            ["Подбор", "D₅₀, мкм", "k", "По среднему, %", "Вне подбора, %"],
            rows,
            [3, 4],
            labels=["D₅₀", "D₅₀ и k", "Доли", "D₅₀ и доли", "Все", "Зонд и доли"],
            tip="По очереди исключены пять смежных групп профилей. Для каждой группы использована известная местная концентрация. База сравнения — 100 мкм, k = 2 и равные доли.",
        )
    rows = []
    for name in [
        "mbs-gamma-124-2",
        "mbs-gamma-124-0.8",
        "mbs-gamma-180-0.8",
        "mbs-verify2",
        "mbs-verify6",
    ]:
        t = fits[name]
        a = t["truth"]
        m = t["fits"]["all"]
        label = fmt(a["median"]) + " / " + fmt(a["k"]) if a["k"] else a["case"].upper()
        rows.append([label, a["median"], m["median"], m["k"], 100 * m["mape"]])
    view(
        "Проверка на MBS-fast",
        "Медиана по числу, мкм",
        ["Опыт", "Исходная D₅₀", "Оценка ScIce", "Оценка k", "Ошибка оптики, %"],
        rows,
        [1, 2],
        tip="В трёх первых опытах указаны D₅₀ и k. В двух последних использован спектр пролёта. В оптическом критерии семь величин, включая β и δ на трёх длинах волн.",
    )


def page(title, body):
    return f'''<!doctype html><html lang="ru"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} · Cirrus Lab</title><link rel="stylesheet" href="atlas.css"><link rel="icon" href="logo.svg">
<script defer src="atlas.js"></script></head><body>
<header><nav><a class="brand" href="index.html"><img src="logo.svg" width="36" height="36" alt="">Cirrus <b>Lab</b></a>
<a href="index.html">Опыты</a><a href="cirrus-manual.pdf">Руководство · PDF</a><a href="{REPO}">GitHub ↗</a></nav></header>
<main>{body}</main>
<footer>Cirrus Lab · Численные эксперименты с перистыми облаками<span><a href="{REPO}#readme">Локальная модель ↗</a></span></footer></body></html>'''


def write_chapter(index, c):
    number = f"{index + 1:02d}"
    links = "".join(f'<a href="{SRC}{p}">{p.split("/")[-1]} ↗</a>' for p in c["files"])
    tabs = ""
    panels = ""
    note = [f"# {number} · {c['title']}", c["subtitle"], c["context"], f"**Вывод.** {c['note']}"]
    for i, v in enumerate(c["views"]):
        ref = v["ref"]
        tabs += f'<button aria-pressed="{str(not i).lower()}" data-view="{ref}">{escape(v["name"])}</button>'
        title = escape(v["name"])
        text = escape(v["tip"])
        head = "".join(f'<th scope="col">{escape(h)}</th>' for h in v["heads"])
        mdrows = [
            "| " + " | ".join(v["heads"]) + " |",
            "|---" + "|---:" * (len(v["heads"]) - 1) + "|",
        ]
        tr = ""
        for row in v["rows"]:
            values = [fmt(x) for x in row]
            mdrows.append("| " + " | ".join(values) + " |")
            tr += "<tr>" + "".join(f"<td>{escape(s)}</td>" for s in values) + "</tr>"
        panels += f'''<section id="{ref}" class="view" {"hidden" if i else ""}>
<div class="plot"><a href="plots/{ref}.png"><img src="plots/{ref}.png" alt="{title}. Открыть крупный график. Значения приведены в таблице ниже."></a></div>
<p class="hint">{text}</p>
<div class="between"><h2>{title}</h2><a href="data/{ref}.csv" download>Таблица CSV ↓</a></div>
<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{tr}</tbody></table></div></section>'''
        note.extend(
            [
                "## " + v["name"],
                f"![{v['name']}](plots/{ref}.png)",
                v["tip"],
                "\n".join(mdrows),
                f"[Таблица CSV](data/{ref}.csv)",
            ]
        )
    nxt = chapters[(index + 1) % len(chapters)]
    body = f'''<div class="kicker"><a href="index.html">Все опыты</a> / {number} из {len(chapters)}</div>
<h1>{c["title"]}</h1><p class="lead">{c["subtitle"]}</p>
<div class="layout"><article><div class="tabs">{tabs}</div>{panels}</article>
<aside><h2>Условия</h2><p>{c["context"]}</p><div class="result"><h2>Вывод</h2><p>{c["note"]}</p></div>
<h2>Методика и данные</h2><a href="cirrus-manual.pdf#page={c["manual"]}">Руководство · с. {c["manual"]} ↗</a>{links}</aside></div>
<div class="next"><a href="index.html">← Все опыты</a><a href="{nxt["slug"]}.html">{nxt["title"]} →</a></div>'''
    (DEST / (c["slug"] + ".html")).write_text(page(c["title"], body))
    note.extend(
        [
            "## Методика и данные",
            " · ".join(f"[{p.split('/')[-1]}](../{p})" for p in c["files"]),
            "[Все опыты](README.md) · [Руководство PDF](cirrus-manual.pdf)",
        ]
    )
    (DEST / (c["slug"] + ".md")).write_text("\n\n".join(note) + "\n")


def build():
    for path in (GRAPH, DEST / "data"):
        path.mkdir(exist_ok=True, parents=True)
    (DEST / ".nojekyll").touch()
    for f in ("atlas.css", "atlas.js"):
        shutil.copyfile(HERE / f, DEST / f)
    shutil.copyfile(ROOT / "web/logo.svg", DEST / "logo.svg")
    chapters.clear()
    experiments()
    cards = ""
    rows = []
    for i, c in enumerate(chapters):
        write_chapter(i, c)
        ref = c["views"][0]["ref"]
        cards += f'''<a href="{c["slug"]}.html" class="card"><small>ОПЫТ {i + 1:02d} <span>↗</span></small><h2>{c["title"]}</h2>
<p>{c["subtitle"]}</p><img src="plots/{ref}.png" alt=""></a>'''
        rows.append(f"| {i + 1:02d} | [{c['title']}]({c['slug']}.md) | {c['subtitle']} |")
    intro = """<div class="kicker">CIRRUS LAB &nbsp; / &nbsp; АТЛАС ЭКСПЕРИМЕНТОВ</div>
<h1>От кристалла к сигналу лидара</h1>
<p class="lead">Как растут кристаллы, что видит спутник и какие свойства облака удаётся восстановить по отражённому свету?</p>
<div class="actions"><a class="primary" href="cirrus-manual.pdf">Физика и формулы · PDF ↓</a><span>10 опытов · 5 лидаров · 3 длины волны ScIce</span></div>"""
    (DEST / "index.html").write_text(
        page("Атлас экспериментов", intro + '<div class="cards">' + cards + "</div>")
    )
    (DEST / "README.md").write_text(
        "# Атлас экспериментов Cirrus Lab\n\n[Руководство с уравнениями · PDF](cirrus-manual.pdf) · [Проект](../README.md)\n\nКаждая страница содержит условия, результат, графики и таблицы с исходными значениями.\n\n| № | Опыт | Что проверяем |\n|---|---|---|\n"
        + "\n".join(rows)
        + "\n"
    )


if __name__ == "__main__":
    build()
