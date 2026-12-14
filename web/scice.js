import { guideControls } from "./guidance.js";
const $ = (id) => document.getElementById(id);
const fmt = (x, n = 4) => Number(x).toLocaleString("ru-RU", { maximumSignificantDigits: n });
const pc = (x) => (Math.abs(x) < 0.00001 ? "≈0%" : fmt(100 * x, 3) + "%");
const diff = (x) => (x > 0 ? "+" : "") + fmt(100 * x, 3) + "%";
const line = (a, b) => `<div class="line"><span>${a}</span><b>${b}</b></div>`;
const options = (o) =>
  Object.entries(o)
    .map(([v, s]) => `<option value="${v}">${s}</option>`)
    .join("");
const habits = ["Дрокстали", "Пластинки", "Столбики", "Пули", "Неправильные"];
const colors = ["#62dedc", "#ffbf78", "#a89afc", "#f390a8", "#78aef4"];
const labels = {
  base: "Базовая смесь",
  median: "Медиана",
  width: "Только k",
  size: "Медиана и k",
  mix: "Только доли",
  median_mix: "Медиана и доли",
  all: "D₅₀, k и доли",
  oap: "Зонд + смесь",
  known: "Заданный D₅₀, k",
};
const names = {
  beam: "Пучок из MBS-fast",
  verify2: "EarthCARE · VERIFY2 · 07.11.2024",
  verify6: "EarthCARE · VERIFY6 · 14.01.2025",
  "mbs-verify2": "MBS-fast · VERIFY2 · полётный спектр",
  "mbs-verify6": "MBS-fast · VERIFY6 · полётный спектр",
  "mbs-gamma-124-2": "MBS-fast · 124 мкм · k = 2",
  "mbs-gamma-124-0.8": "MBS-fast · 124 мкм · k = 0,8",
  "mbs-gamma-180-0.8": "MBS-fast · 180 мкм · k = 0,8",
  control: "ScIce · известная смесь + шум",
  custom: "Свои наблюдения · 355 нм",
};
const units = { geo: "Геом. экстинкция, км⁻¹", geolr: "Лидарное отношение, ср", iwc: "Ледность, мг/м³" };
const bands = [355, 532, 1064];
for (const nm of bands) {
  units["beta" + nm] = `β · ${nm} нм, км⁻¹ ср⁻¹`;
  units["delta" + nm] = `δ · ${nm} нм`;
}
const input = (id, text, min, max) =>
  `<label>${text}<input type="number" id="${id}" min="${min}" max="${max}" required step="any"/></label>`;
const custom = ["n", "geo", "iwc", "geolr"];
let beamArgs;
let cases,
  row,
  preset,
  model,
  out,
  w,
  timer,
  generation = 0,
  chosen,
  params;
const pctText = (x) => (x < 1e-6 ? "0" : fmt(100 * x, 4));
function selectModel(p, mode = null) {
  chosen = mode;
  w = p.weights.slice();
  $("median").value = +p.median.toPrecision(10);
  $("k").value = +p.k.toPrecision(10);
  syncInputs();
  schedule(false, true);
}
function syncInputs() {
  $("dSlide").value = (1000 * Math.log(+$("median").value / 20)) / Math.log(100);
  $("kSlide").value = (1000 * Math.log(+$("k").value / 0.5)) / Math.log(40);
  w.forEach((v, j) => {
    $("f" + j).value = pctText(v);
    $("range" + j).value = 100 * v;
  });
  document
    .querySelectorAll("[data-mode]")
    .forEach((b) => b.setAttribute("aria-pressed", b.dataset.mode === chosen));
}
function changeWeight(j, p) {
  const rest = 1 - w[j];
  w = w.map((v, i) => (i === j ? p : rest < 1e-10 ? (1 - p) / 4 : (v * (1 - p)) / rest));
  syncInputs();
  schedule();
}
function drawComparison() {
  const flight = row.type === "flight";
  const fits = Object.entries(row.fits);
  const max = Math.max(1e-12, ...fits.flatMap(([, v]) => [v.mape, v.test_mape || 0]));
  $("testLabel").parentNode.innerHTML = flight
    ? '<i></i>Подбор<i></i><span id="testLabel">Вне подбора</span>'
    : '<i></i><span id="testLabel">Ошибка оптики</span>';
  $("rows").innerHTML = fits
    .map(
      ([key, m]) => `<button data-mode="${key}" class="${flight ? "" : "single"}"><span>${labels[key]}</span>
 <span class="tracks"><i style="width:${(m.mape / max) * 100}%"></i>${flight ? `<i style="width:${(m.test_mape / max) * 100}%"></i>` : ""}</span><strong>${pc(m.mape)}</strong>${flight ? `<em>${pc(m.test_mape)}</em>` : ""}</button>`,
    )
    .join("");
  for (const b of $("rows").children) b.onclick = () => selectModel(row.fits[b.dataset.mode], b.dataset.mode);
  $("validation").innerHTML = flight
    ? `По очереди исключены пять групп соседних профилей. Для каждой группы параметры найдены заново по остальным данным. Концентрация в проверочной группе известна. Ошибки усреднены с одинаковым весом по группам и трём величинам. <a href="/${preset}-folds.json" download>Проверочные расчёты ↓</a>`
    : row.type === "beam"
      ? "В подбор входят геометрическая экстинкция, β и δ для текущей длины волны. Этих трёх величин недостаточно для однозначного определения смеси."
      : "Для каждого спектра использованы геометрическая экстинкция, три коэффициента обратного рассеяния β и три отношения деполяризации δ. Ледность в подбор не входит.";
}
function stability() {
  let title, html;
  if (row.type === "flight") {
    const a = row.alternatives;
    const range = (fn) => {
      const v = a.map(fn);
      return [Math.min(...v), Math.max(...v)];
    };
    const [lo, hi] = range((x) => x.median);
    title = "Насколько однозначен подбор?";
    html = `<p>Для полной подгонки оставлены решения с отклонением RMS логарифма от лучшего значения не более 0,0001. Среди ${a.length} таких запусков D₅₀ от ${fmt(lo)} до ${fmt(hi)} мкм. Это разброс найденных решений, а не доверительный интервал.</p>`;
    html += habits
      .map((h, j) => {
        const [l, u] = range((x) => x.weights[j]);
        return line(h, pctText(l) + " – " + pctText(u) + "%");
      })
      .join("");
    if (hi - lo > 0.01) {
      html +=
        "<p>Загрузить один из вариантов в редактор</p>" +
        [lo, hi]
          .map(
            (s, i) =>
              `<button data-index="${a.findIndex((v) => v.median === s)}">${i ? "Большая" : "Малая"} медиана · ${fmt(s)} мкм</button>`,
          )
          .join("");
    }
    html += `<p>Лидарное отношение восстановлено в ACM-CAP. Средняя сумма строки ядра усреднения для обратного отношения равна ${fmt(row.check.kernel, 3)}. На результат влияют априорные предположения спутникового алгоритма.</p>`;
  } else if (row.type === "beam") {
    title = "Одноволновая проверка";
    html =
      "<p>Использовано среднее по ориентациям с учётом весов выборки, без ослабления и апертуры. Восстановление по трём величинам неоднозначно. Ледность и исходные размеры используются только для проверки. Для сопоставления с тремя длинами волн доступны пять контрольных пучков MBS-fast.</p>";
  } else if (row.type === "mbs") {
    title = "Проверка по MBS-fast";
    html =
      "<p>Для 12 000 частиц использованы одни и те же размеры, сетки и повороты на трёх длинах волн. Оценка Монте-Карло учитывает веса выборки. Ошибка ниже характеризует численный расчёт цели.</p>";
    html += bands
      .map((nm) => {
        const p = row.truth.obs[nm];
        return line(nm + " нм", `σ(β) / β = ${pc(p.beta_rse)} · σ(δ) = ${fmt(p.delta_se, 3)}`);
      })
      .join("");
    html +=
      '<p>У MBS-fast и ScIce различаются наборы геометрий и показатели преломления. Подобранная доля пуль не измеряет долю розеток в исходном облаке.</p><a href="/scice?preset=control">Проверить инверсию на известной смеси ScIce ↗</a>';
  } else {
    title = "Что меняет шум в 2%?";
    const q = row.noise;
    html =
      "<p>Заданы 124 мкм, k = 2, доли 13%, 14%, 8%, 23%, 42% в порядке редактора. Без шума восстанавливаем известную смесь в той же модели. Затем в 32 опытах независимо возмущаем логарифмы семи величин с σ = 0,02. Ниже приведены 10-й и 90-й процентили.</p>";
    html +=
      line("D₅₀", fmt(q.median[0]) + " – " + fmt(q.median[2]) + " мкм") +
      line("Форма k", fmt(q.k[0]) + " – " + fmt(q.k[2])) +
      line("Медианная доля перераспределённых частиц", pc(q.mixture_tv[1])) +
      '<p>Этот тест иллюстрирует чувствительность к шуму. Реальные ошибки каналов могут быть коррелированы.</p><a href="/noise.json" download>Все реализации ↓</a>';
  }
  $("stabilityHeading").textContent = title;
  $("uncertainty").innerHTML = html;
  for (const b of $("uncertainty").querySelectorAll("button"))
    b.onclick = () => {
      selectModel(row.alternatives[+b.dataset.index]);
      $("editor").scrollIntoView();
    };
}
function changeCase(id) {
  preset = id;
  row = cases[id];
  $("preset").value = id;
  $("comparison").hidden = $("stability").hidden = !row;
  $("custom").hidden = !!row;
  $("mode").value = "all";
  if (row) {
    $("origin").textContent =
      (row.type === "flight"
        ? `${row.records} записей · ${row.profiles} профилей`
        : row.type === "beam"
          ? fmt(row.count, 5) + " частиц · " + row.nm + " нм"
          : row.type === "mbs"
            ? "12 000 представителей"
            : "Контроль без шума") + ` · N = ${fmt(row.n / 1000)} л⁻¹`;
    drawComparison();
    stability();
    selectModel(row.fits.all, "all");
  } else {
    $("origin").textContent = "Укажите средние для одного участка";
    const c = cases.verify2;
    for (const k of custom) $(k).value = k === "n" ? c.n / 1000 : c.target[k];
    selectModel(c.fits.base);
  }
}
function schedule(fit = false, keep = false) {
  clearTimeout(timer);
  const version = ++generation;
  if (!keep) {
    chosen = null;
    document.querySelectorAll("[data-mode]").forEach((b) => b.setAttribute("aria-pressed", "false"));
  }
  $("sample").removeAttribute("href");
  $("transfer").removeAttribute("href");
  $("save").disabled = true;
  $("optimize").disabled = fit;
  $("status").textContent = fit ? "Подбираем параметры…" : "";
  const inputs = ["median", "k", ...(row ? [] : custom)];
  if (inputs.some((k) => !$(k).checkValidity())) {
    $("status").textContent = "Проверьте диапазоны параметров.";
    $("optimize").disabled = true;
    return;
  }
  timer = setTimeout(
    async () => {
      const q = new URLSearchParams({ preset, median: $("median").value, k: $("k").value });
      if (preset === "beam") for (const [k, v] of beamArgs) q.set(k, v);
      w.forEach((v, i) => q.set("w" + i, v));
      if (!row) for (const k of custom) q.set(k, k === "n" ? +$(k).value * 1000 : $(k).value);
      if (fit) q.set("fit", $("mode").value);
      try {
        const res = await fetch("/api/scice?" + q);
        if (!res.ok) throw Error("Проверьте значения параметров.");
        const result = await res.json();
        if (version !== generation) return;
        out = result;
        model = out.model;
        if (fit) {
          w = model.weights;
          $("median").value = +model.median.toPrecision(10);
          $("k").value = +model.k.toPrecision(10);
          syncInputs();
        }
        q.delete("fit");
        q.set("median", model.median);
        q.set("k", model.k);
        model.weights.forEach((v, i) => q.set("w" + i, v));
        params = q;
        $("status").textContent = "";
        render();
      } catch (e) {
        if (version === generation) $("status").textContent = e.message;
      } finally {
        if (version === generation) $("optimize").disabled = false;
      }
    },
    keep || fit ? 0 : 80,
  );
}
function chart() {
  const x = (d) => 43 + (437 * Math.log(d / 15)) / Math.log(10000 / 15),
    y = (p) => 163 - p * 149;
  const curve = (a, color) =>
    `<polyline points="${a.map((v, j) => x(out.diameters[j]) + "," + y(v)).join(" ")}" fill="none" stroke="${color}" stroke-width="2.8"/>`;
  let svg = [0, 0.25, 0.5, 0.75, 1]
    .map(
      (p) =>
        `<path d="M43 ${y(p)} H480" stroke="#29394a"/><text text-anchor="end" x="37" y="${y(p) + 5}">${100 * p}%</text>`,
    )
    .join("");
  svg += [15, 50, 150, 500, 2000, 10000]
    .map((d) => `<text x="${x(d)}" y="185" text-anchor="middle">${d}</text>`)
    .join("");
  if (out.reference) svg += curve(out.reference, "#ffbf78");
  svg +=
    curve(out.cdf, "#62dedc") +
    `<path d="M${x(model.median)} 14V163" stroke="#62dedc" stroke-dasharray="4 4"/>`;
  $("cdf").innerHTML = svg;
  $("refSwatch").hidden = !row;
  $("refName").textContent = row?.type === "flight" ? "Зонд × 1,25" : row ? "Исходный спектр" : "";
  $("quantiles").textContent =
    `D₁₀ · D₅₀ · D₉₀ = ${[model.d10, model.median, model.d90].map((x) => fmt(x)).join(" · ")} мкм`;
}
function render() {
  const m = model,
    t = out.target,
    v = m.values;
  $("report").hidden = false;
  $("save").disabled = false;
  $("metrics").innerHTML = Object.entries(t)
    .map(
      ([key, y]) =>
        `<tr><td>${units[key]}</td><td>${fmt(y, 5)}</td><td>${fmt(v[key], 5)}</td><td>${diff(m.errors[key])}</td></tr>`,
    )
    .join("");
  $("bands").innerHTML = bands
    .map(
      (nm) =>
        `<tr><td>${nm}</td>${["alpha", "beta", "lr", "delta"].map((k) => `<td>${fmt(v[k + nm] * (k === "delta" ? 100 : 1), 5)}</td>`).join("")}</tr>`,
    )
    .join("");
  $("summary").textContent =
    "MAPE " + pc(m.mape) + " · RMS log " + (m.score < 1e-6 ? "< 0,000001" : fmt(m.score));
  $("shares").innerHTML = [
    ["Число", m.weights],
    ["Масса", m.mass_share],
    ["Сигнал β, 355 нм", m.beta_share],
  ]
    .map(([label, f]) => {
      const j = f.indexOf(Math.max(...f));
      return `<div class="shareTitle">${label}<span>${habits[j]} · ${pc(f[j])}</span></div><div class="stack">${f.map((u, i) => `<i title="${habits[i]} · ${pctText(u)}%" style="width:${u * 100}%;background:${colors[i]}"></i>`).join("")}</div>`;
    })
    .join("");
  chart();
  const flight = row?.type === "flight";
  const original = row?.truth;
  const edge = m.k > 19.9999 || m.k < 0.50001 || m.median <= 20.0001 || m.median >= 1999.9999;
  $("metricTitle").textContent = chosen ? labels[chosen] : "Своя смесь";
  $("mainResult").textContent = `${fmt(m.median)} мкм · k = ${fmt(m.k)}`;
  $("interpret").textContent = edge
    ? "Решение на границе диапазона. Оценка размера или ширины может быть неустойчивой."
    : flight
      ? "Три наблюдаемые величины ограничивают шесть параметров. Доли форм неоднозначны."
      : "Сравните оценку с известным спектром исходного облака.";
  $("checks").innerHTML = line("MAPE по цели", pc(m.mape));
  if (flight) {
    if (chosen) $("checks").innerHTML += line("MAPE вне подбора", pc(row.fits[chosen].test_mape));
    $("checks").innerHTML += line("D₅₀ зонда × 1,25", fmt(1.25 * row.check.d50) + " мкм");
    $("holdout").innerHTML =
      `Дополнительные сравнения по пролёту. Экстинкция зонда <b>${fmt(row.check.oap_alpha)} км⁻¹</b>, A-EBD <b>${fmt(row.check.aebd)} км⁻¹</b>. Водность по прибору Невзорова <b>${fmt(row.check.twc)} мг/м³</b>. Водность включает все фазы.`;
  } else if (original) {
    $("checks").innerHTML +=
      line("Исходный D₅₀", fmt(original.median) + " мкм · " + diff(m.median / original.median - 1)) +
      line(
        "Исходный k",
        original.k ? fmt(original.k) + " · " + diff(m.k / original.k - 1) : "Полётный спектр",
      );
    const iwc = original.iwc ?? original.values.iwc;
    $("holdout").innerHTML =
      `Ледность вне подбора · задано <b>${fmt(iwc)}</b>, получено <b>${fmt(v.iwc)} мг/м³</b> (${diff(v.iwc / iwc - 1)}).`;
  } else
    $("holdout").textContent =
      "Свои данные не сохраняются на сервере. Три величины не определяют шесть свободных параметров однозначно.";
  const flightId = original?.case ?? (preset.includes("verify6") ? "verify6" : "verify2");
  $("transfer").href = `/?example=gamma&case=${flightId}&median_um=${m.median}&gamma_k=${m.k}`;
  $("sample").href = "/scice-particles.csv?" + params;
}
async function start() {
  const r = await fetch("/scice.json");
  cases = await r.json();
  if (new URLSearchParams(location.search).get("preset") === "beam") {
    beamArgs = new URLSearchParams(location.search);
    const result = await fetch("/api/scice?" + beamArgs + "&compare=1");
    if (!result.ok) throw Error("Некорректные данные пучка.");
    cases.beam = await result.json();
  }
  $("preset").innerHTML = options(
    Object.fromEntries(Object.entries(names).filter(([id]) => id in cases || id === "custom")),
  );
  $("preset").disabled = false;
  $("preset").onchange = (e) => changeCase(e.target.value);
  $("mode").innerHTML = options(
    Object.fromEntries(Object.entries(labels).filter(([k]) => !["base", "known", "oap"].includes(k))),
  );
  $("custom").innerHTML = custom
    .map((k) => input(k, k === "n" ? "Концентрация, л⁻¹" : units[k], k === "n" ? 0.001 : 1e-9, 999999))
    .join("");
  $("sizes").innerHTML = input("median", "D₅₀, мкм", 20, 2000) + input("k", "Форма k", 0.5, 20);
  $("mix").innerHTML = habits
    .map(
      (
        h,
        i,
      ) => `<div class="rowHead"><label for="f${i}"><i style="background:${colors[i]}"></i>${h}</label><span><input type="number" id="f${i}" min="0" max="100" step="any" required/>%</span></div>
 <input aria-label="${h}, %" type="range" min="0" max="100" step=".1" id="range${i}" style="accent-color:${colors[i]}"/>`,
    )
    .join("");
  for (const k of custom) $(k).value = k === "n" ? cases.verify2.n / 1000 : cases.verify2.target[k];
  guideControls();
  for (const k of ["median", "k", ...custom])
    $(k).oninput = () => {
      syncInputs();
      schedule();
    };
  $("dSlide").oninput = (e) => {
    $("median").value = +(20 * 100 ** (+e.target.value / 1000)).toPrecision(6);
    schedule();
  };
  $("kSlide").oninput = (e) => {
    $("k").value = +(0.5 * 40 ** (+e.target.value / 1000)).toPrecision(6);
    schedule();
  };
  habits.forEach((h, i) => {
    $("f" + i).onchange = (e) => {
      if (e.target.checkValidity()) changeWeight(i, +e.target.value / 100);
      else syncInputs();
    };
    $("range" + i).oninput = (e) => changeWeight(i, +e.target.value / 100);
  });
  $("equal").onclick = () => {
    w = Array(5).fill(0.2);
    syncInputs();
    schedule();
  };
  $("optimize").onclick = () => schedule(true);
  $("save").onclick = () => {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(
      new Blob([JSON.stringify({ preset, habits, ...out }, null, 2)], { type: "application/json" }),
    );
    link.download = "scice-result.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
  const args = new URLSearchParams(location.search);
  const key = args.get("preset");
  changeCase(Object.hasOwn(cases, key) || key === "custom" ? key : "verify2");
  const d = +args.get("median"),
    k = +args.get("k");
  if (d >= 20 && d <= 2000 && k >= 0.5 && k <= 20 && row)
    selectModel({ median: d, k, weights: row.fits.base.weights });
}
start().catch((e) => {
  $("status").textContent = e.message;
});
