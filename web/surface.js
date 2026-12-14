import { openSample } from "./crystal.js";
import { visibility } from "./raster.js";
// Orthographic projection with a per-pixel depth test for concave crystals.
// Keep a panel index for picking. All facets retain their physical values.
const $ = (id) => document.getElementById(id);
const ramp = [
  [71, 82, 187],
  [79, 218, 214],
  [255, 230, 144],
];
function colour(u) {
  const k = u < 0.5 ? 0 : 1,
    t = 2 * u - k;
  return ramp[k].map((v, i) => Math.round(v + (ramp[k + 1][i] - v) * t));
}
function raster(ctx, faces, palette, azimuth, elevation, ratio) {
  const { width: w, height: h } = ctx.canvas;
  const buffer = ctx.createImageData(w, h);
  const bytes = buffer.data;
  const ca = Math.cos(azimuth),
    sa = Math.sin(azimuth),
    ce = Math.cos(elevation),
    se = Math.sin(elevation);
  const scale = (0.45 * Math.min(w, h)) / Math.max(...faces.flat().map((v) => Math.hypot(...v)));
  const rotate = ([x, y, z]) => {
    const a = ca * x - sa * y,
      b = sa * x + ca * y;
    return [w / 2 + scale * a, h / 2 - scale * (ce * b - se * z), scale * (se * b + ce * z)];
  };
  const pick = visibility(
    faces.map((face) => face.map(rotate)),
    w,
    h,
  );
  for (let p = 0; p < pick.length; p++) {
    const id = pick[p];
    if (id === -1) continue;
    const edge = pick[p - 1] !== id || pick[p - w] !== id;
    const k = edge ? 0.44 : 1;
    for (let j = 0; j < 3; j++) bytes[4 * p + j] = palette[id][j] * k;
    bytes[4 * p + 3] = 255;
  }
  ctx.putImageData(buffer, 0, 0);
  ctx.save();
  ctx.scale(ratio, ratio);
  const physical = (55 * ratio) / scale;
  const unit = Math.pow(10, Math.floor(Math.log10(physical)));
  const value = unit * [5, 2, 1].find((i) => unit * i <= physical);
  const y = h / ratio - 16,
    x = 15 + (scale * value) / ratio;
  ctx.lineWidth = 1.5;
  ctx.strokeStyle = "#c7daee";
  ctx.fillStyle = "#c7daee";
  ctx.beginPath();
  ctx.moveTo(15, y - 4);
  ctx.lineTo(15, y + 4);
  ctx.moveTo(15, y);
  ctx.lineTo(x, y);
  ctx.moveTo(x, y - 4);
  ctx.lineTo(x, y + 4);
  ctx.stroke();
  ctx.font = "11px system-ui";
  ctx.fillText(value.toLocaleString("ru-RU") + " мкм", 15, y - 8);
  ctx.restore();
  return pick;
}
function download(v) {
  const columns =
    "time_s,z_m,id,kind,panel,x1_um,y1_um,z1_um,x2_um,y2_um,z2_um,x3_um,y3_um,z3_um,normal_nm_s,sigma_pct,basal_fraction";
  const values = v.vertices_um.map((face, i) =>
    [
      v.time_s,
      v.z_m,
      v.id,
      v.kind,
      i,
      ...face.flat(),
      v.normal_nm_s?.[i],
      v.sigma_pct?.[i],
      v.basal_fraction[i],
    ].join(","),
  );
  const file = new Blob([[columns, ...values, ""].join("\n")], { type: "text/csv;charset=utf-8" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(file);
  link.download = "cirrus-surface-" + v.id + "-" + v.time_s + "s.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
export function crystalInspector({ request, names, row, fmt, signed }) {
  const box = $("surfacePanel"),
    canvas = $("surfaceCanvas"),
    ctx = canvas.getContext("2d");
  const category = $("surfaceFamily"),
    choice = $("surfaceParticle"),
    quantity = $("surfaceQuantity");
  let v,
    owner,
    frame,
    layer,
    method,
    lastId,
    lastKind,
    key = "",
    serial = 0;
  let azimuth = -0.65,
    elevation = 0.98,
    drag,
    pick,
    queued;
  function reset() {
    azimuth = -0.65;
    elevation = 0.98;
    redraw();
  }
  function draw() {
    queued = false;
    if (!box.open || !v || !canvas.clientWidth) return;
    const ratio = 2;
    canvas.width = Math.round(canvas.clientWidth * ratio);
    canvas.height = Math.round(canvas.clientHeight * ratio);
    const values =
      quantity.value === "basal_fraction" ? v.basal_fraction.map((x) => 100 * x) : v[quantity.value];
    const lo = Math.min(...values),
      hi = Math.max(...values);
    const palette = values.map((x) => colour(hi === lo ? 0.5 : (x - lo) / (hi - lo)));
    pick = raster(ctx, v.vertices_um, palette, azimuth, elevation, ratio);
    const unit = quantity.value === "normal_nm_s" ? " нм/с" : " %";
    $("surfaceMin").textContent = fmt(lo, 5) + unit;
    $("surfaceMax").textContent = fmt(hi, 5) + unit;
    canvas.setAttribute(
      "aria-label",
      names[v.kind] +
        ", " +
        fmt(v.chord_um, 1) +
        " мкм. Для поворота используйте стрелки. Home возвращает исходный вид.",
    );
  }
  function redraw() {
    if (!queued) {
      queued = true;
      requestAnimationFrame(draw);
    }
  }
  function hover(e) {
    const rect = canvas.getBoundingClientRect();
    const x = Math.floor(((e.clientX - rect.left) * canvas.width) / rect.width);
    const y = Math.floor(((e.clientY - rect.top) * canvas.height) / rect.height);
    const id = pick?.[y * canvas.width + x];
    $("surfaceHover").textContent =
      id >= 0 && v
        ? "Грань " +
          id +
          " · " +
          (quantity.value === "basal_fraction"
            ? "базальная кинетика " + fmt(100 * v.basal_fraction[id], 2) + " %"
            : signed(v.normal_nm_s[id], 4) + " нм/с · " + signed(v.sigma_pct[id], 5) + " %")
        : "Перетащите для поворота. Наведите на грань для чисел.";
  }
  canvas.onpointerdown = (e) => {
    canvas.setPointerCapture(e.pointerId);
    drag = [e.clientX, e.clientY, azimuth, elevation];
    hover(e);
  };
  canvas.onpointermove = (e) => {
    if (!drag) {
      hover(e);
      return;
    }
    azimuth = drag[2] + (e.clientX - drag[0]) * 0.012;
    elevation = drag[3] + (e.clientY - drag[1]) * 0.012;
    redraw();
  };
  canvas.onlostpointercapture = () => {
    drag = null;
  };
  canvas.onkeydown = (e) => {
    if (e.key === "Home") return reset();
    if (!e.key.startsWith("Arrow")) return;
    e.preventDefault();
    azimuth += 0.15 * ((e.key === "ArrowRight") - (e.key === "ArrowLeft"));
    elevation += 0.15 * ((e.key === "ArrowDown") - (e.key === "ArrowUp"));
    redraw();
  };
  function rank() {
    if (!v) return;
    const i = +choice.value;
    $("surfaceRank").textContent = "№ " + v.ids[i] + " · " + fmt(v.diameters_um[i], 1) + " мкм";
  }
  function show() {
    for (const option of quantity.options) option.disabled = !v[option.value];
    if (!v[quantity.value]) quantity.value = "basal_fraction";
    category.replaceChildren();
    v.groups.forEach((n, i) => {
      if (n) category.add(new Option(names[i] + " (" + n + ")", i));
    });
    category.value = v.kind;
    choice.max = v.ids.length - 1;
    choice.value = v.ids.indexOf(v.id);
    choice.disabled = v.ids.length < 2;
    rank();
    $("surfaceNote").textContent =
      fmt(v.time_s, 2) +
      " с · " +
      fmt(v.z_m, 1) +
      " м · " +
      (v.flux_error ||
        (method === "mesh"
          ? "Мгновенный поток на текущей сетке до ограничения запасом пара на следующем шаге."
          : method === "off"
            ? "В опыте рост отключён. Здесь показан возможный поток на поверхности при условиях этого слоя."
            : "Отдельный расчёт потока на сетке при условиях этого слоя. Для эволюции использована быстрая схема.")) +
      (v.refined ? " Для расчёта потока сетка дополнительно разбита на треугольники." : "");
    $("surfaceMetrics").innerHTML =
      row("Число треугольников", v.vertices_um.length) +
      row("Наибольшая хорда", fmt(v.chord_um, 2) + " мкм") +
      row("Масса кристалла", fmt(v.mass_kg * 1e12, 4) + " нг") +
      row("Пересыщение воздуха", signed(v.ambient_sigma_pct, 4) + " %") +
      (v.flux_error
        ? ""
        : row(
            method === "off" ? "Возможное изменение массы" : "Изменение массы",
            signed(v.mdot_kg_s * 1e15, 4) + " пг/с",
          ) +
          row("Диффузионная ёмкость", fmt(v.capacitance_um, 2) + " мкм") +
          row("ΔT льда к воздуху", signed(v.heating_k * 1e3, 4) + " мК"));
    $("surfaceInfo").textContent =
      "Цвет показывает локальную величину на каждой грани. Вес базальной кинетики зависит от угла между нормалью и осью кристалла. Начальный выбор определяется вкладом группы частиц в ледность. Размеры указаны в системе координат кристалла." +
      (v.limited_area > 0
        ? " Ограничение знака потока действует на " + fmt(v.limited_area * 100, 3) + " % площади."
        : "");
    $("surfaceHover").textContent = "Перетащите для поворота. Наведите на грань для чисел.";
    $("surfaceBody").hidden = false;
    $("viewShape").disabled = $("surfaceExport").disabled = false;
    $("surfaceBody").removeAttribute("aria-busy");
    redraw();
  }
  async function load(kind = lastKind, id = lastId) {
    if (!box.open || !owner) return;
    const token = ++serial;
    const prefix = "/surface/" + owner + "/" + frame + "/" + layer + "/";
    const path = prefix + (kind ?? -1) + "/" + (id ?? -1);
    if (key === path && v) {
      show();
      return;
    }
    $("viewShape").disabled = $("surfaceExport").disabled = true;
    $("surfaceBody").setAttribute("aria-busy", "true");
    $("surfaceNote").textContent = "Расчёт диффузии на треугольных гранях…";
    try {
      const data = await request(path);
      if (token !== serial) return;
      if (data.empty || data.message) throw Error(data.message || "В этом слое не осталось кристаллов.");
      v = data;
      pick = null;
      lastKind = v.kind;
      lastId = v.id;
      key = prefix + v.kind + "/" + v.id;
      show();
    } catch (error) {
      if (token !== serial) return;
      key = "";
      v = null;
      $("surfaceNote").textContent = error.message;
      $("surfaceBody").hidden = true;
      $("surfaceBody").removeAttribute("aria-busy");
    }
  }
  box.ontoggle = () => {
    if (box.open) load();
    else serial++;
  };
  category.onchange = () => load(+category.value, -1);
  choice.oninput = rank;
  choice.onchange = () => {
    if (v) load(v.kind, v.ids[+choice.value]);
  };
  quantity.onchange = redraw;
  $("viewShape").onclick = () => {
    if (!v) return;
    const data = v;
    openSample({
      labels: names,
      index: 0,
      flight: $("openForms").dataset.flight,
      source: "Группа частиц · " + fmt(v.z_m, 1) + " м · " + fmt(v.time_s, 3) + " с",
      particles: {
        id: [v.id],
        kind: [v.kind],
        diameter_um: [v.diameter_um],
        aspect: [v.aspect],
        q: [v.q],
        mass_kg: [v.mass_kg],
        growth_ng_s: v.flux_error || method === "off" ? null : [v.mdot_kg_s * 1e12],
      },
      parameters: () => ({
        seed: data.seed,
        index: data.id,
        roughness_deg: data.roughness_deg,
        varied: data.varied,
        basal: data.basal,
        prism: data.prism,
        temperature_k: data.air_temperature_k,
        pressure_hpa: data.pressure_pa / 100,
        rhi_pct: data.ambient_sigma_pct + 100,
      }),
      read: () => data,
    });
  };
  $("surfaceReset").onclick = reset;
  $("surfaceExport").onclick = () => {
    if (v) download(v);
  };
  new ResizeObserver(redraw).observe(canvas);
  return (source, time, height, growth) => {
    if (owner !== source) {
      serial++;
      lastId = lastKind = undefined;
      key = "";
      v = null;
    }
    owner = source;
    frame = time;
    layer = height;
    method = growth;
    if (box.open) load();
  };
}
