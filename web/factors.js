const $ = (id) => document.getElementById(id);
const fmt = (x, n = 2) => x.toLocaleString("ru-RU", { maximumFractionDigits: n });
const pct = (x, n = 2) => fmt(100 * x, n) + "%";
const signed = (x, n = 2) => (x > 0 ? "+" : "") + pct(x, n);
const delta = (x) => pct(x.delta, 1);
const habits = { compact: "Компактные", plate: "Пластинки", column: "Столбики", hollow: "Полые столбики" };
const table = (cols, rows) =>
  `<table><thead><tr>${cols.map((c) => `<th scope="col">${c}</th>`).join("")}</tr></thead><tbody>${rows.map((a) => `<tr>${a.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
const lines = (items) =>
  items.map(([a, b]) => `<div class="line"><span>${a}</span><b>${b}</b></div>`).join("");
const data = await fetch("/factors.json").then((r) => r.json());
const angular = (sigma, angle, f, depth = 8) =>
  data.orientation.find((x) => x.depth === depth && x.sigma === sigma && x.tilt === angle && x.aligned === f);
let angle = 0;
function plot(series) {
  const w = 620,
    h = 205,
    l = 59,
    r = w - 18,
    b = h - 30,
    t = 14;
  const peak = Math.max(...series.map((x) => x.ratio));
  const step = Math.max(0.02, Math.ceil(((peak - 1) * 100) / 4) / 100);
  const low = 1 - step,
    high = 1 + 4 * step;
  const px = (a) => l + ((r - l) * a) / 3,
    py = (y) => b - ((b - t) * (y - low)) / (high - low);
  const selected = series.find((x) => x.tilt === angle);
  let g = "";
  for (let i = 0; i < 5; i++) {
    const mark = 1 + step * i;
    g += `<path d="M${l},${py(mark)} H${r}" stroke="${i === 0 ? "#99aec9" : "#28394d"}" stroke-dasharray="${i === 0 ? "5 5" : "none"}"/><text x="${l - 10}" y="${py(mark) + 4}" text-anchor="end">${fmt(mark)}×</text>`;
  }
  g += `<path d="M${px(angle)},${t} V${b}" stroke="#f0be77" opacity=".6"/>`;
  g += `<polyline points="${series.map((x) => px(x.tilt) + "," + py(x.ratio)).join(" ")}" fill="none" stroke="#69e1ef" stroke-width="2.8" stroke-linejoin="round"/>`;
  for (const x of series) {
    g += `<circle cx="${px(x.tilt)}" cy="${py(x.ratio)}" r="${x === selected ? 6 : 4}" fill="${x === selected ? "#f6c37c" : "#69e1ef"}" stroke="#101b29" stroke-width="1.5"/><text x="${px(x.tilt)}" y="${h - 6}" text-anchor="middle">${fmt(x.tilt)}°</text>`;
  }
  $("graph").innerHTML = `<svg viewBox="0 0 ${w} ${h}" aria-hidden="true">${g}</svg>`;
  $("graph").setAttribute(
    "aria-label",
    "Отношение к изотропному сигналу. " +
      series.map((x) => fmt(x.tilt) + "° " + fmt(x.ratio, 3) + "×").join(", "),
  );
}
function draw() {
  const sigma = +$("sigma").value,
    f = +$("aligned").value / 100;
  const series = data.orientation
    .filter((x) => x.depth === 8 && x.sigma === sigma && x.aligned === 1)
    .map((z) => {
      const base = angular(sigma, z.tilt, 0);
      const co = base.co + f * (z.co - base.co),
        cross = base.cross + f * (z.cross - base.cross);
      return {
        ...z,
        base,
        photons: co + cross,
        delta: cross / co,
        ratio: (co + cross) / base.photons,
        ratio_se: z.ratio_se * f,
        plate_share: (f * z.plate_photons) / (co + cross),
      };
    });
  const selected = series.find((x) => x.tilt === angle);
  $("f").textContent = pct(f);
  $("chNote").textContent = `Ориентировано ${pct(f * data.eligible_fraction, 3)} всех кристаллов. Глубина 8.`;
  $("view").textContent =
    angle === 0
      ? "Наблюдение в надир"
      : `Угол на спутнике ${fmt(angle)}° · у облака ${fmt(selected.incidence)}°`;
  $("gain").textContent = signed(selected.ratio - 1);
  $("change").textContent = `к сигналу изотропного облака · ±${fmt(100 * selected.ratio_se, 3)} п. п.`;
  $("stats").innerHTML = lines([
    ["Фотонов за импульс", fmt(selected.base.photons) + " → " + fmt(selected.photons)],
    ["Деполяризация δ", delta(selected.base) + " → " + delta(selected)],
    ["Вклад ориентированных", pct(selected.plate_share, 3)],
  ]);
  $("openCloud").href = `/?example=horizontal&tilt=${angle}&sigma=${sigma}&aligned=${f}#beam`;
  plot(series);
  for (const btn of $("angles").children) btn.setAttribute("aria-pressed", +btn.dataset.angle === angle);
}
for (const a of data.orientation.filter((x) => x.depth === 8 && x.sigma === 0.5 && x.aligned === 0)) {
  const el = document.createElement("button");
  el.textContent = fmt(a.tilt) + "°";
  el.dataset.angle = a.tilt;
  el.onclick = () => {
    angle = a.tilt;
    draw();
  };
  $("angles").append(el);
}
$("aligned").oninput = $("sigma").onchange = draw;
draw();
function shapes(equalMass) {
  $("number").setAttribute("aria-pressed", !equalMass);
  $("mass").setAttribute("aria-pressed", equalMass);
  $("shapes").innerHTML = table(
    ["Форма", equalMass ? "Частиц/л" : "Лёд, мг/м³", "Фотоны", "δ"],
    data.shapes
      .filter((x) => x.depth === 8)
      .map((x) => [
        habits[x.name],
        fmt(equalMass ? ((data.n_m3 / 1000) * data.iwc_mg_m3) / x.iwc_mg_m3 : x.iwc_mg_m3, 1),
        fmt(equalMass ? x.photons_fixed_iwc : x.photons, 1),
        delta(x),
      ]),
  );
  const [pl, c] = data.shapes
    .filter((x) => x.depth === 8)
    .map((x) => (equalMass ? x.photons_fixed_iwc : x.photons));
  $("shapeNote").textContent =
    `Столбики дают в ${fmt(c / pl)} раза больше фотонов, чем пластинки. ` +
    (equalMass
      ? "Концентрация меняется так, чтобы сохранить 26 мг льда на м³."
      : "В каждом слое по 42,2 частицы на литр. Содержание льда у слоёв различается.");
}
$("number").onclick = () => shapes(false);
$("mass").onclick = () => shapes(true);
shapes(false);
const effects = [
  ["Ориентация · надир", angular(0.5, 0, 0.1)],
  ["Замена на столбики", data.replacement.find((x) => x.name === "column")],
  ["Рост концентрации", data.density.find((x) => x.scale === 1.1)],
  ["Замена на пластинки", data.replacement.find((x) => x.name === "plate")],
  ["Ориентация · 3°", angular(0.5, 3, 0.1)],
];
$("effects").innerHTML = effects
  .map(
    ([title, x]) =>
      `<div class="effect"><div>${title}<b>${signed(x.ratio - 1)}${x.ratio_se > 1e-10 ? " ± " + fmt(100 * x.ratio_se, 2) : ""}</b></div><div class="bar"><span style="width:${Math.abs(x.ratio - 1) * 120}%;background:${x.ratio < 1 ? "#ffbf7e" : "#5cd8e9"}"></span></div></div>`,
  )
  .join("");
$("depth").innerHTML = table(
  ["Глубина", "Фотоны", "δ", "Отн. к 12"],
  data.depth.map((x) => [x.depth, fmt(x.photons), delta(x), pct(x.ratio, 1)]),
);
$("sampling").innerHTML = table(
  ["Представители", "Фотоны", "Ошибка МК"],
  data.sampling.map((x) => [fmt(x.count), fmt(x.photons), pct(x.rse, 1)]),
);
$("density").textContent =
  `В объёме пучка около ${fmt(data.expected / 1e6)} млн частиц. Удвоение концентрации даёт ${fmt(data.density.at(-1).photons)} фотона вместо ${fmt(data.density[1].photons)} при том же δ. Число представителей определяет точность интегрирования.`;
$("check").innerHTML = lines([
  [
    "Столбики / пластинки",
    fmt(data.comparisons.find((x) => x.test === "column12" && x.reference === "plate12").ratio) + "×",
  ],
  ["Ориентация 10% · надир", signed(angular(0.5, 0, 0.1, 12).ratio - 1)],
  ["Ориентация 10% · 3°", signed(angular(0.5, 3, 0.1, 12).ratio - 1)],
  ["Прирост с 10 до 12", signed(data.comparisons.find((x) => x.reference === "base10").ratio - 1)],
]);

$("paths").innerHTML = table(
  ["Глубина", "Макс. отражений", "Пластинки", "Столбики"],
  data.paths
    .filter((x) => x.name === "plate")
    .map((x) => [
      x.depth,
      x.max_internal,
      fmt(x.photons),
      fmt(data.paths.find((y) => y.depth === x.depth && y.name === "column").photons),
    ]),
);
$("concentration").innerHTML = table(
  ["Частиц/л", "Млн в пучке", "Фотоны", "δ"],
  data.density.map((x) => [fmt(x.n_l), fmt(x.expected / 1e6), fmt(x.photons), delta(x)]),
);
$("checks").innerHTML = table(
  ["Угол", "Весь пучок", "С отдельным расчётом пластинок", "Ошибка для пучка", "Модель"],
  data.direct.map((x) => [
    fmt(x.tilt) + "°",
    fmt(x.photons),
    fmt(angular(0.5, x.tilt, 0.1).photons),
    pct(x.rse),
    '<a href="/?example=horizontal&tilt=' + x.tilt + '#beam">Открыть ↗</a>',
  ]),
);
