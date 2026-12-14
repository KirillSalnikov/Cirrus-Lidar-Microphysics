import { context, line, circle, fmt, bytes, clamp, image } from "./parcel_view.js";

const $ = (id) => document.getElementById(id);
const cyan = "#66e4ee",
  amber = "#ffbd7d",
  muted = "#a7bed2";
export const pretty = (n, p = 4) =>
  !Number.isFinite(n)
    ? "—"
    : Math.abs(n) < 1e-4 && n !== 0
      ? n.toExponential(2).replace(".", ",")
      : n.toLocaleString("ru-RU", { maximumSignificantDigits: p });
export const quantities = {
  mean_distance_mm: ["Среднее до соседа", "мм", 1],
  min_distance_mm: ["Минимум до соседа", "мм", 1],
  chosenDistance: ["Сосед выбранного", "мм", 1],
  chosenDiameter: ["Диаметр выбранного", "мкм", 1],
  chosenGrowth: ["Рост выбранного", "нг/с", 1],
  concentration_l: ["Концентрация", "л⁻¹", 1],
  scan_cv: ["Разброс по карте", "%", 100],
  dispersion: ["Дисперсия числа", "", 1],
  ice_mg_m3: ["Ледность", "мг/м³", 1],
  growth_kg_s: ["Рост всей пробы", "нг/с", 1e12],
  mean_rhi_pct: ["Средняя RHᵢ", "%", 1],
  rhi_std_pct: ["Разброс RHᵢ", "п. п.", 1],
  max_correction_pct: ["Влияние соседей", "п. п.", 1],
  probe_return_m_inv_sr_inv: ["Узкий пучок", "Мм⁻¹ ср⁻¹", 1e6],
  beta_m_inv_sr_inv: ["Обратное рассеяние", "Мм⁻¹ ср⁻¹", 1e6],
  atlid_cube_photons: ["Вклад в ATLID", "фот./имп.", 1],
};
export function value(f, key, id) {
  const scale = quantities[key][2];
  if (key.startsWith("chosen")) {
    const idx = f.particles.id.indexOf(id);
    return (
      f.particles[
        { chosenDistance: "distance_mm", chosenDiameter: "diameter_um", chosenGrowth: "growth_ng_s" }[key]
      ][idx] ?? null
    );
  }
  return f.stats[key] == null ? null : f.stats[key] * scale;
}
function axes(c, w, h, top, bot, range, yfmt, xfmt) {
  c.font = "11px Arial";
  c.fillStyle = muted;
  const labels = Array.from({ length: 5 }, (_, k) => yfmt(bot + ((top - bot) * k) / 4));
  const left = Math.round(Math.max(...labels.map((t) => c.measureText(t).width))) + 9,
    right = w - 17,
    py = (y) => h - 29 - ((h - 47) * (y - bot)) / (top - bot),
    px = (x) => left + ((right - left) * x) / (range || 1);
  c.textAlign = "right";
  labels.forEach((s, k) => {
    const y = py(bot + ((top - bot) * k) / 4);
    c.fillText(s, left - 8, y);
    line(c, [left, y], [right, y], k ? "#263b4e" : "#5f788e");
  });
  const steps = w < 360 ? 3 : 4;
  c.textAlign = "center";
  for (let k = 0; k <= steps; k++) {
    const x = (range * k) / steps;
    c.fillText(xfmt(x), px(x), h - 11);
    if (!range) break;
  }
  return { px, py, left, right };
}
function historic(state) {
  const { data, t, other, id } = state,
    key = $("metric").value;
  const f = data.frames,
    series = f.map((q) => value(q, key, id));
  const ctrl = other?.frames.map((q) => value(q, key, id)) || [];
  const valid = [...series, ...ctrl].filter(Number.isFinite);
  const [c, w, h] = context($("history"));
  if (!w || !h) return;
  if (!valid.length) {
    $("timeNote").textContent = "Для этого показателя нет данных.";
    return;
  }
  const times = f.map((q) => q.stats.time_s),
    end = times.at(-1),
    start = times[0];
  const min = Math.min(...valid),
    max = Math.max(...valid);
  const span = max - min,
    pad = span > 0.00000000001 * Math.abs(max) ? 0.12 * span : Math.abs(max) * 0.05 || 0.1;
  const axis = axes(
    c,
    w,
    h,
    max + pad,
    min - pad,
    end - start,
    (x) =>
      Math.abs(x) > 1e-8
        ? pretty(x, clamp(3 + Math.ceil(Math.log10(Math.abs(x) / pad)), 3, 10))
        : pretty(x, 3),
    (x) => fmt(x + start, 4),
  );
  const { px, py } = axis;
  $("history").plot = axis;
  const x = (k) => px(times[k] - start);
  for (const [points, color, dash] of [
    [ctrl, amber, [5, 4]],
    [series, cyan, []],
  ]) {
    for (let k = 1; k < points.length; k++) {
      if (Number.isFinite(points[k - 1]) && Number.isFinite(points[k]))
        line(c, [x(k - 1), py(points[k - 1])], [x(k), py(points[k])], color, 2, dash);
    }
    for (let k = 0; k < points.length; k++)
      if (Number.isFinite(points[k]) && points.length <= 35) {
        circle(c, x(k), py(points[k]), 2, color);
      }
    if (Number.isFinite(points[t])) circle(c, x(t), py(points[t]), 4.5, color, "#102133", 1.3);
  }
  line(c, [x(t), 10], [x(t), h - 29], "#e2f5ff70", 1, [3, 4]);
  const unit = quantities[key][1];
  $("timeNote").textContent =
    "Время, с · " +
    pretty(series[t], 7) +
    " " +
    unit +
    (other ? " · Контроль (пунктир) " + pretty(ctrl[t], 7) + " " + unit : "");
}
function histogram(state) {
  const [c, w, h] = context($("histogram"));
  const f = state.data.frames[state.t],
    s = f.stats,
    n = s.count;
  $("distN").textContent = fmt(n, 0) + " центров";
  if (n < 2) {
    $("histNote").textContent = "Для поиска соседа нужны хотя бы два кристалла.";
    return;
  }
  const ref = s.poisson_realized_mm;
  const last = Math.max(ref * 2.35, ...f.particles.distance_mm) * 1.02;
  const bins = w < 340 ? 12 : 18;
  const size = last / bins;
  const count = Array(bins).fill(0);
  for (const d of f.particles.distance_mm) count[Math.min(bins - 1, Math.floor(d / size))] += 100 / n;
  const tail = (r) => Math.exp(((-4 * Math.PI) / 3) * s.concentration_l * 1e-6 * r ** 3);
  const expected = count.map((_, k) => 100 * (tail(k * size) - tail((k + 1) * size)));
  const top = Math.max(...count, ...expected) * 1.08;
  const { px, py } = axes(
    c,
    w,
    h,
    top,
    0,
    last,
    (x) => fmt(x, 1) + "%",
    (x) => fmt(x, 1),
  );
  c.fillStyle = "#49bfc7ae";
  for (let k = 0; k < bins; k++) {
    c.fillRect(px(size * k) + 1, py(count[k]), px(size) - px(0) - 2, py(0) - py(count[k]));
    if (k)
      line(c, [px((k - 0.5) * size), py(expected[k - 1])], [px((k + 0.5) * size), py(expected[k])], amber, 2);
  }
  const d = f.particles.distance_mm[f.particles.id.indexOf(state.id)];
  if (d != null) line(c, [px(d), 10], [px(d), py(0)], "#ffffffbf", 1.2, [3, 3]);
  $("histNote").textContent =
    "Расстояние, мм · столбцы по пробе, оранжевая линия по Пуассону при той же концентрации. Среднее по Пуассону " +
    fmt(ref, 3) +
    " мм, при фиксированном числе в периодическом кубе " +
    fmt(s.uniform_periodic_mm, 3) +
    " мм. Ребро объёма на частицу n⁻¹ᐟ³ равно " +
    fmt(s.volume_spacing_mm, 3) +
    " мм.";
}
const palettes = [
  [32, 53, 100],
  [39, 105, 151],
  [64, 209, 197],
  [247, 226, 142],
];
function color(x) {
  const a = clamp(x, 0, 1) * 3,
    k = Math.min(2, Math.floor(a)),
    t = a - k;
  return "rgb(" + palettes[k].map((c, i) => Math.round(c + (palettes[k + 1][i] - c) * t)).join(",") + ")";
}
function map(state, scan) {
  const { data, t, id } = state;
  const key = scan ? "scan" : $("field").value,
    canvas = $(scan ? "scan" : "plane");
  const [c, w, h] = context(canvas);
  if (!w || !h) return;
  const cfg = data.settings,
    n = scan ? data.scan_pixels : cfg.grid,
    L = cfg.width_m * 1000;
  const f = data.frames[t],
    p = f.particles;
  const z = +$("level").value;
  const all = data.frames.map((f) => f.maps[key]);
  const lo = Math.min(...all.map((x) => x[0])),
    hi = Math.max(...all.map((x) => x[1]));
  const [a, b, base] = all[t],
    u = new Uint16Array(bytes(base).buffer);
  const field = (i, j) => a + ((b - a) * u[scan ? j * n + i : (i * n + j) * n + z]) / 65535;
  const left = 34,
    top = 10,
    size = Math.min(w - left - 10, h - top - 32);
  if (size <= 0) return;
  const px = (x) => left + (x / L + 0.5) * size,
    py = (y) => top + (0.5 - y / L) * size;
  const dx = size / n;
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) {
      const val = field(i, j);
      c.fillStyle = color(hi === lo ? 0.5 : (val - lo) / (hi - lo));
      c.fillRect(left + i * dx, top + (n - 1 - j) * dx, dx + 0.5, dx + 0.5);
    }
  c.save();
  c.beginPath();
  c.rect(left, top, size, size);
  c.clip();
  if (scan) {
    const x = px(cfg.probe_x_mm),
      y = py(cfg.probe_y_mm);
    const r = (cfg.probe_mm / L) * size;
    for (const i of [-1, 0, 1])
      for (const j of [-1, 0, 1]) {
        const u = x + i * size,
          v = y + j * size;
        circle(c, u, v, r, null, "#ffffffe6", 1.3);
        line(c, [u - 6, v], [u + 6, v], "white", 1.4);
        line(c, [u, v - 6], [u, v + 6], "white", 1.4);
      }
    if (state.target) {
      const [x0, y0] = state.target;
      circle(c, px(x0), py(y0), 5, amber, "#061524", 2);
    }
  } else {
    $("height").textContent = fmt(((z + 0.5) / n - 0.5) * L, 3) + " мм";
    for (let i = 0; i < p.id.length; i++) {
      const [x, y, z0] = p.x_mm[i].map((v) => image(v, L));
      if (Math.floor((z0 / L + 0.5) * n) !== z) continue;
      const chosen = p.id[i] === id;
      circle(c, px(x), py(y), chosen ? 5 : 2.5, chosen ? amber : "#fff", "#0b2132", 1.1);
    }
  }
  c.restore();
  c.fillStyle = muted;
  c.font = "11px Arial";
  for (const s of [-1, 0, 1]) {
    c.textAlign = "center";
    c.fillText(fmt((s * L) / 2, 1), px((s * L) / 2), top + size + 13);
    c.textAlign = "right";
    c.fillText(fmt((s * L) / 2, 1), left - 5, py((s * L) / 2));
  }
  c.textAlign = "center";
  c.fillText("X, мм", px(L / 4), top + size + 13);
  c.save();
  c.translate(11, py(L / 4));
  c.rotate(-Math.PI / 2);
  c.fillText("Y, мм", 0, 0);
  c.restore();
  const units = { rhi: "%", temperature: "К", counts: "шт.", wind: "м/с", scan: "Мм⁻¹ ср⁻¹" };
  const unit = units[key],
    ramp = $(scan ? "scanRamp" : "planeRamp");
  const digits = key === "temperature" || key === "rhi" ? 9 : 4;
  ramp.replaceChildren(pretty(lo, digits), document.createElement("i"), pretty(hi, digits) + " " + unit);
  canvas.inspect = (e) => {
    const i = Math.floor((e.offsetX - left) / dx),
      j = n - 1 - Math.floor((e.offsetY - top) / dx);
    if (i < 0 || j < 0 || i >= n || j >= n) return null;
    const pos = (k) => L * ((k + 0.5) / n - 0.5);
    const value = key === "counts" ? Math.round(field(i, j)) : field(i, j);
    const msg =
      "X " + fmt(pos(i), 2) + " · Y " + fmt(pos(j), 2) + " мм · " + pretty(value, digits) + " " + unit;
    $(scan ? "scanValue" : "planeValue").textContent = msg;
    return [pos(i), pos(j)];
  };
}
export function plots(state) {
  if (!state.data) return;
  historic(state);
  histogram(state);
  map(state, false);
  map(state, true);
}
