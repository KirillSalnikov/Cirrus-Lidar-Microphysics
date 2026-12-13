const $ = (id) => document.getElementById(id);
const fmt = (x, n = 2) => (x == null ? "—" : x.toLocaleString("ru-RU", { maximumFractionDigits: n }));
const pct = (x, n = 1) => (x == null ? "—" : fmt(100 * x, n) + "%");
const sum = (rows, f) => rows.reduce((v, r) => v + f(r), 0);
const total = (r) => r.co + r.cross;
const line = (a, b) => `<div class="line"><span>${a}</span><b>${b}</b></div>`;
const report = await fetch("/regions.json").then((r) => r.json());
const beam = report.groups.beam12;
let metric = "beta",
  group,
  rows,
  points,
  weighted;
function summarize(data) {
  const n = data.length,
    co = sum(data, (r) => r.co),
    cross = sum(data, (r) => r.cross),
    delta = cross / co,
    beta = (co + cross) / n;
  const error = (f) => Math.sqrt((n * sum(data, (r) => f(r) ** 2)) / (n - 1));
  const beta_se = n > 1 ? error((r) => total(r) - beta) / n : null;
  return {
    observations: n,
    particles: sum(data, (r) => r.count),
    beta,
    beta_se,
    delta,
    relative_se: n > 1 ? beta_se / beta : null,
    delta_se: n > 1 ? error((r) => r.cross - delta * r.co) / co : null,
    max_region_share: Math.max(...data.map(total)) / (co + cross),
    max_particle_share: Math.max(...data.map((r) => r.largest_particle)) / (co + cross),
  };
}
function plot(k) {
  const w = 660,
    h = 247,
    l = 53,
    r = w - 18,
    t = 14,
    b = h - 30;
  const v = (s) =>
    metric === "beta"
      ? s.beta * 1e6
      : metric === "delta"
        ? 100 * s.delta
        : s.relative_se == null
          ? null
          : 100 * s.relative_se;
  const e = (s) => (metric === "beta" ? s.beta_se * 1e6 : metric === "delta" ? 100 * s.delta_se : 0);
  const upper = Math.max(...points.map((s) => v(s) + e(s)));
  const step = Math.max(0.5, Math.ceil(upper / 4));
  const x = (i) => l + ((r - l) * i) / (points.length - 1),
    y = (a) => b - ((b - t) * a) / (4 * step);
  let g = "";
  for (let i = 0; i < 5; i++) {
    const z = step * i;
    g += `<path d="M${l},${y(z)} H${r}" stroke="#2b3c50"/><text x="${l - 8}" y="${y(z) + 4}" text-anchor="end">${fmt(z)}</text>`;
  }
  for (const i of [1, points.length / 4, points.length / 2, (points.length * 3) / 4, points.length]) {
    g += `<text x="${x(i - 1)}" y="${h - 8}" text-anchor="middle">${i}</text>`;
  }
  const path = (sign, start = 1) =>
    points.map((s, i) => (i < start ? null : x(i) + "," + y(Math.max(0, v(s) + sign * e(s))))).slice(start);
  if (metric !== "rse")
    g += `<polygon points="${[...path(1), ...path(-1).reverse()].join(" ")}" fill="#42d5ed22"/>`;
  const a = points.at(-1),
    s = points[k];
  g += `<path d="M${l},${y(v(a))} H${r}" stroke="#afc7df" stroke-dasharray="5 6"/>
 <polyline points="${path(0, metric === "rse" ? 1 : 0).join(" ")}" stroke="#62e4ed" stroke-width="2.3" stroke-linejoin="round" fill="none"/>
 <path d="M${x(k)},${t} V${b}" stroke="#ffc376" opacity=".8"/>`;
  if (v(s) != null) g += `<circle cx="${x(k)}" cy="${y(v(s))}" r="5" fill="#ffc376"/>`;
  $("graph").innerHTML = `<svg viewBox="0 0 ${w} ${h}" aria-hidden="true">${g}</svg>`;
  $("unit").textContent = {
    beta: "Средний коэффициент β, Мм⁻¹ ср⁻¹",
    delta: "Деполяризация δ, %",
    rse: "Относительная стандартная ошибка среднего β, %",
  }[metric];
  $("graph").setAttribute(
    "aria-label",
    $("unit").textContent + " при " + (k + 1) + " наблюдениях " + fmt(v(s)),
  );
}
function draw() {
  const n = +$("count").value;
  const s = points[n - 1];
  $("n").textContent = n + " / " + rows.length;
  $("view").textContent = weighted
    ? "Взвешенные выборки пучка"
    : `Участки · глубина ${rows[0].depth} · сканирование ${rows[0].scan > 0 ? "+" : ""}${rows[0].scan}°`;
  $("gain").textContent = fmt(s.beta * 1e6);
  $("change").textContent = `β, Мм⁻¹ ср⁻¹ ${n > 1 ? " · ± " + fmt(s.beta_se * 1e6) : ""}`;
  $("stats").innerHTML =
    line(weighted ? "Представители" : "Частицы", fmt(s.particles)) +
    line("Ошибка среднего β", pct(s.relative_se, 2)) +
    line(
      "Деполяризация δ",
      pct(s.delta, 2) + (s.delta_se != null ? " ± " + fmt(100 * s.delta_se, 2) + " п. п." : ""),
    ) +
    line(weighted ? "Вклад одной выборки, макс." : "Самый яркий участок", pct(s.max_region_share)) +
    line(weighted ? "Вклад представителя, макс." : "Самый яркий кристалл", pct(s.max_particle_share));
  $("note").textContent =
    (metric === "rse"
      ? "Ошибка оценивается начиная с двух наблюдений. "
      : "Закрашена полоса в одну стандартную ошибку среднего или отношения каналов. ") +
    "Пунктир показывает итог всей серии. Вертикальная линия отмечает выбранное число наблюдений.";
  const top = rows.slice(0, n).reduce((a, b) => (total(a) > total(b) ? a : b));
  $("inspect").hidden = weighted;
  if (!weighted) {
    $("inspect").href =
      `/?example=region&seed=${top.seed}&i=${top.peak_idx}&depth=${top.depth}&scan=${top.scan}`;
    $("inspect").textContent = `Самый яркий участок № ${top.seed} · кристалл № ${top.peak_id} ↗`;
  }
  plot(n - 1);
}
function refresh() {
  const all = points.at(-1);
  $("table").innerHTML =
    `<table><thead><tr><th>Число</th><th>β</th><th>Ошибка β</th><th>δ</th></tr></thead><tbody>${points
      .filter((x) => [1, 2, 4, 8, 16, 32, 64, 96, 128].includes(x.observations))
      .map(
        (x) =>
          `<tr><td>${x.observations}</td><td>${fmt(x.beta * 1e6)}</td><td>${pct(x.relative_se)}</td><td>${pct(x.delta)}</td></tr>`,
      )
      .join("")}</tbody></table>`;
  $("interval").textContent =
    `По всей серии из ${rows.length} наблюдений 95%-й бутстреп-интервал для среднего β составил ${group.beta_95.map((v) => fmt(v * 1e6)).join("–")} Мм⁻¹ ср⁻¹. Для δ получено ${group.delta_95.map((v) => pct(v)).join("–")}.`;
  $("planning").innerHTML =
    `<h3>Оценка числа ${weighted ? "запусков" : "участков"}</h3>` +
    [0.1, 0.05, 0.02]
      .map((v) =>
        line("Для ошибки β около " + pct(v), fmt(Math.ceil(rows.length * (all.relative_se / v) ** 2))),
      )
      .join("");
  $("caution").textContent =
    "Ориентир по разбросу всей серии при независимых наблюдениях и законе 1/√N. Указана одна стандартная ошибка. Редкие события вне выборки могут увеличить необходимое число наблюдений.";
  draw();
}
function choose() {
  group = report.groups[$("group").value];
  weighted = group === beam;
  rows = group.points.slice();
  points = group.stats;
  $("count").max = rows.length;
  $("count").value = rows.length;
  $("shuffle").textContent = weighted ? "Перемешать выборки" : "Перемешать участки";
  refresh();
}
$("shuffle").onclick = () => {
  for (let i = rows.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [rows[i], rows[j]] = [rows[j], rows[i]];
  }
  points = rows.map((_, i) => summarize(rows.slice(0, i + 1)));
  refresh();
};
$("reset").onclick = choose;
$("group").onchange = choose;
$("count").oninput = draw;
for (const el of $("metric").children)
  el.onclick = () => {
    metric = el.dataset.metric;
    for (const b of $("metric").children) b.setAttribute("aria-pressed", b === el);
    draw();
  };
const pair = (d) =>
  (d.relative_change >= 0 ? "+" : "") +
  pct(d.relative_change, 2) +
  " ± " +
  fmt(100 * d.change_se, 2) +
  " п. п.";
$("paired").innerHTML =
  line("Изменение среднего β при переходе с глубины 10 на 12", pair(report.depth)) +
  line("Изменение среднего β при сканировании от 0° до +5°", pair(report.scan)) +
  line(
    "Угол у облака для этих направлений",
    fmt(report.beam.incidence_deg) + "° → " + fmt(report.scan_beam.incidence_deg) + "°",
  );
$("beamInfo").textContent =
  `Отдельно рассчитаны 32 независимые выборки всего пучка по 1 000 взвешенных представителей. Это численное интегрирование по одной и той же статистической модели. Для участка 10 м получено ${fmt(beam.photons)} ± ${fmt(beam.photons_se)} фотона на идеальной апертуре за импульс. Показатель β оценён до умножения на освещённость и телесный угол приёмника.`;
choose();
