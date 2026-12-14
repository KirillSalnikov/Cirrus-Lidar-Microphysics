import { guideControls } from "./guidance.js";
import { openSample } from "./crystal.js";
import { meshGap } from "./gap.js";
import { rotationPlot } from "./dynamics.js";
import { microphysics } from "./micro.js";
import { scattering } from "./scatter.js";
import { Viewer, thumbnail, parseMeshes } from "./scene.js";
const $ = (id) => document.getElementById(id);
const paths = {
  wave: "M2 12H5L8 4L12 20L16 7L19 12H22",
  book: "M12 6Q7 3 2 5V20Q7 18 12 21Q17 18 22 20V5Q17 3 12 6V21",
  download: "M12 3V15M7 10L12 15L17 10M4 15V20H20V15",
  tune: "M3 6H8M12 6H21M3 18H15M19 18H21M3 12H4M8 12H21M8 4H12V8H8ZM4 10H8V14H4ZM15 16H19V20H15Z",
  reset: "M4 10A8.5 8.5 0 1 1 6 18M4 4V10H10",
  arrow: "M6 18L18 6M6 6H18V18",
  down: "M6 9L12 15L18 9",
  sat: "M7 8L11 4L20 13L16 17ZM8 7L4 3L1 6L5 10ZM17 16L21 20L18 23L14 19ZM10 11L7 14M3 14Q4 19 10 21M3 18L2 21H5",
  cloud: "M6 19H17A5 5 0 0 0 17 9A7 7 0 0 0 4 11A4.2 4.2 0 0 0 6 19Z",
  shuffle: "M3 6H6C12 6 12 18 18 18H21M17 14L21 18L17 22M3 18H6Q9 18 10 15M14 9Q16 6 18 6H21M17 2L21 6L17 10",
  cube: "M12 2L21 7V17L12 22L3 17V7ZM3 7L12 12L21 7M12 12V22",
  slice: "M3 12A9 9 0 1 0 21 12A9 9 0 1 0 3 12M1 12H23M12 1V23",
  crystal:
    "M12 2V22M3.3 7L20.7 17M3.3 17L20.7 7M9 4L12 7L15 4M9 20L12 17L15 20M4 10L7 9L6 5M18 19L17 15L21 14M4 14L7 15L6 19M18 5L17 9L21 10",
  expand: "M3 9V3H9M15 3H21V9M21 15V21H15M9 21H3V15",
  plus: "M4 12H20M12 4V20",
  minus: "M4 12H20",
  home: "M3 12A9 9 0 1 0 21 12A9 9 0 1 0 3 12M12 1V6M12 18V23M1 12H6M18 12H23M11 12H13",
  info: "M2 12A10 10 0 1 0 22 12A10 10 0 1 0 2 12M12 11V17M12 7V7.4",
  close: "M5 5L19 19M5 19L19 5",
  width: "M2 6V18M22 6V18M5 12H19M8 9L5 12L8 15M16 9L19 12L16 15",
  count:
    "M12 2A2 2 0 1 1 11.99 2ZM20 16A2 2 0 1 1 19.99 16ZM4 16A2 2 0 1 1 3.99 16ZM12 10A2 2 0 1 1 11.99 10ZM12 6V10M5 16L10 13M19 16L14 13",
  ok: "M4 12L9 17L20 6",
  eye: "M2 12Q12 -3 22 12Q12 27 2 12ZM9 12A3 3 0 1 0 15 12A3 3 0 1 0 9 12",
};
const svg = (name) =>
  `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${paths[name]}"/></svg>`;
document.querySelectorAll("i[data-icon]").forEach((i) => (i.innerHTML = svg(i.dataset.icon)));
const fmt = (x, n = 2) => Number(x).toLocaleString("ru-RU", { maximumFractionDigits: n });
const sci = (x) => {
  if (!x) return "0";
  const [a, b] = x.toExponential(2).split("e");
  return a.replace(".", ",") + " × 10<sup>" + b.replace("-", "−") + "</sup>";
};
const compact = (x) =>
  x >= 1e9
    ? [fmt(x / 1e9), "млрд"]
    : x >= 1e6
      ? [fmt(x / 1e6), "млн"]
      : x >= 1e3
        ? [fmt(x / 1e3), "тыс."]
        : [fmt(x, 0), ""];
const stat = (icon, name, x, unit) =>
  `<div class="stat"><span>${icon ? "<i>" + svg(icon) + "</i>" : ""}${name}</span><b>${x} <small>${unit}</small></b></div>`;
const entry = (name, value) => `<div class="entry"><span>${name}</span><strong>${value}</strong></div>`;
const state = () => ({
  device: "atlid",
  channel: 0,
  case: "verify6",
  seed: 42,
  length: 10,
  u: 0.36,
  v: 0.16,
});
let params = state(),
  catalog,
  controller,
  timer,
  serial = 0,
  meshKey = "",
  meshData;
const requested = new URLSearchParams(location.search).get("example");
const example = [
  "crystal",
  "patch",
  "fast-uniform",
  "fast-orientation",
  "fast-guided",
  "full-orientation",
].includes(requested)
  ? requested
  : null;
if (example || requested === "cloud") Object.assign(params, { case: "verify2", seed: 650716 });
if (requested === "horizontal") {
  const args = new URLSearchParams(location.search);
  const get = (name, fallback, lo, hi) => {
    const x = Number(args.get(name));
    return args.has(name) && Number.isFinite(x) && x >= lo && x <= hi ? x : fallback;
  };
  Object.assign(params, {
    case: "verify2",
    seed: 650716,
    cloud: "horizontal",
    tilt: get("tilt", 0, 0, 10),
    aligned: get("aligned", 0.1, 0, 1),
    sigma: get("sigma", 0.5, 0.05, 5),
  });
  $("accuracy").value = "fast";
}
if (requested === "region") {
  const args = new URLSearchParams(location.search);
  const seed = Number(args.get("seed"));
  Object.assign(params, {
    case: "verify2",
    seed: Number.isInteger(seed) && seed > 0 && seed <= 2147483647 ? seed : 730001,
    u: 0,
    v: 0,
  });
  $("accuracy").value = "fast";
  $("bounces").value = args.get("depth") === "10" ? "10" : "12";
}
if (requested === "gamma") {
  const args = new URLSearchParams(location.search);
  const m = +args.get("median_um"),
    k = +args.get("gamma_k");
  Object.assign(params, {
    case: args.get("case") === "verify6" ? "verify6" : "verify2",
    seed: args.get("case") === "verify6" ? 42 : 650716,
    median_um: m >= 20 && m <= 2000 ? m : 124,
    gamma_k: k >= 0.5 && k <= 20 ? k : 2,
  });
  $("accuracy").value = "fast";
  $("bounces").value = "12";
}
if (["rotation", "multiple", "thick", "long"].includes(requested)) {
  const url = new URLSearchParams(location.search);
  Object.assign(params, { case: "verify2", seed: 650716 });
  if (requested === "rotation") {
    params.cloud = "dynamic";
    const eps = Number(url.get("epsilon")),
      realization = Number(url.get("flow_seed"));
    if (eps > 0 && Array.from($("epsilon").options).some((o) => +o.value === eps)) {
      params.epsilon = eps;
      params.flow_seed =
        Number.isInteger(realization) && realization >= 0 && realization <= 11 ? realization : 0;
    }
    for (const [key, lo, hi, def] of [
      ["rotation_s", 0, 2, 0.25],
      ["shear", -10, 10, 0],
      ["tilt", 0, 10, 3],
    ]) {
      const x = +url.get(key);
      if (url.has(key) && x >= lo && x <= hi) params[key] = x;
      else if (key !== "tilt") params[key] = def;
    }
  }
  if (requested === "long") params.length = 150;
  if (requested === "thick") Object.assign(params, { length: 150, median_um: 180, gamma_k: 0.8 });
  $("accuracy").value = "fast";
  $("bounces").value = "12";
}
if (!requested) {
  const values = new URLSearchParams(location.search);
  const c = values.get("case"),
    seed = Number(values.get("seed"));
  if (["verify2", "verify6"].includes(c)) params.case = c;
  if (values.has("seed") && Number.isInteger(seed) && seed >= 0 && seed <= 2147483647) params.seed = seed;
  const m = Number(values.get("median_um")),
    k = Number(values.get("gamma_k"));
  if (m >= 20 && m <= 2000) Object.assign(params, { median_um: m, gamma_k: k >= 0.5 && k <= 20 ? k : 2 });
}
const scanParam = Number(new URLSearchParams(location.search).get("scan"));
if (scanParam && Math.abs(scanParam) <= 10) params.scan = scanParam;
const instrument = () => catalog.devices[params.device],
  laser = () => instrument().channels[params.channel];
const query = () => new URLSearchParams(params);
const view = new Viewer(
  (u, v) => {
    params.u = u;
    params.v = v;
    update();
  },
  (i) => select(i),
);
const scatteringPage = scattering({
  example,
  $,
  svg,
  fmt,
  sci,
  stat,
  entry,
  dialog,
  view,
  query,
  mode,
  select,
  exportDialog,
  instrument,
  laser,
  solver: () => catalog.solver,
  family: (i) => catalog.families[i],
});
const micro = microphysics({
  $,
  dialog,
  fmt,
  sci,
  entry,
  query,
  view,
  request,
  update,
  current: () => params,
  family: (i) => catalog.families[i],
});
function sliders() {
  for (let id of ["length", "divergence"]) {
    const el = $(id),
      val = id === "length" ? params.length : (params.divergence ?? laser().urad);
    el.value = val;
    el.style.setProperty("--x", (100 * (val - el.min)) / (el.max - el.min) + "%");
    const unit = id === "length" ? " м" : " мкрад";
    $(id === "length" ? "depth" : "theta").textContent = fmt(val) + unit;
    el.setAttribute("aria-valuetext", fmt(val) + unit);
  }
  for (const [id, value, unit] of [
    ["pointing", params.tilt ?? instrument().tilt_deg, "°"],
    ["aligned", (params.aligned ?? 0.1) * 100, " %"],
    ["sigma", params.sigma ?? 0.5, "°"],
    ["rotation_s", params.rotation_s ?? 0.25, " с"],
    ["shear", params.shear ?? 0, " с⁻¹"],
  ]) {
    const el = $(id);
    el.value = value;
    el.style.setProperty("--x", (100 * (value - el.min)) / (el.max - el.min) + "%");
    $(id + "Value").textContent = fmt(value, 2) + unit;
    el.setAttribute("aria-valuetext", fmt(value, 2) + unit);
  }
  const scan = params.scan ?? 0;
  $("scan").value = scan;
  $("scan").style.setProperty("--x", 5 * (10 + scan) + "%");
  $("scan").setAttribute("aria-valuetext", fmt(scan, 3) + "°");
  $("scanNumber").value = scan;
  $("standardTilt").textContent = "Штатный · " + fmt(instrument().tilt_deg, 2) + "°";
  $("angles").textContent =
    laser().options.find((a) => a[0] === (params.divergence ?? laser().urad))?.[1] ?? "Выбрать угол";
  $("angles").innerHTML += svg("down");
}
function config() {
  $("device").value = params.device;
  $("case").value = params.case;
  $("cloud").value = params.cloud ?? "isotropic";
  micro.config();
  $("rotationPanel").hidden = params.cloud !== "dynamic";
  $("epsilon").selectedIndex = Array.from($("epsilon").options).findIndex(
    (o) => +o.value === (params.epsilon ?? 0),
  );
  $("flowOptions").hidden = !params.epsilon;
  $("flowSeed").value = params.flow_seed ?? 0;
  $("flowValue").textContent = "№ " + (params.flow_seed ?? 0);
  $("flowSeed").style.setProperty("--x", (100 * (params.flow_seed ?? 0)) / 11 + "%");
  $("alignmentPanel").hidden = params.cloud !== "horizontal";
  $("channels").innerHTML = instrument()
    .channels.map(
      ({ nm }, i) =>
        `<button aria-pressed="${i === params.channel}" data-index="${i}"><b style="--dot:${nm < 400 ? "#b394ff" : nm < 600 ? "#6ef2a2" : "#ff9193"}"></b>${fmt(nm, 3)} нм</button>`,
    )
    .join("");
  $("channels")
    .querySelectorAll("button")
    .forEach(
      (button) =>
        (button.onclick = () => {
          if (params.channel === +button.dataset.index) return;
          params.channel = +button.dataset.index;
          delete params.divergence;
          config();
          update();
        }),
    );
  const a = catalog.cases[params.case];
  $("weather").innerHTML = [
    ["Высота", fmt(a.z / 1000, 3) + " км"],
    ["Температура", fmt(a.t - 273.15) + " °C"],
    ["Давление", fmt(a.p / 100) + " гПа"],
    ["Концентрация", fmt(a.n / 1000) + " л⁻¹"],
  ]
    .map(([label, v]) => `<span>${label}<b>${v}</b></span>`)
    .join("");
  $("sample").textContent = "№ " + params.seed;
  sliders();
}
function render() {
  const { beam: b, patch } = view.data;
  micro.render();
  if (params.cloud === "dynamic") {
    const n = view.data.particles.rotating.filter(Boolean).length;
    const flow = b.turbulence;
    $("flowScales").textContent = flow
      ? `η = ${fmt(1000 * flow.eta_m, 2)} мм · τ = ${fmt(flow.tau_s, 3)} с · u = ${fmt(1000 * flow.u_m_s, 2)} мм/с`
      : "";
    $("rotationCount").textContent =
      `Проба 20 см · расчёт для ${n} частиц. Наклон ≤ 1° у ${patch.aligned_plates} из ${patch.eligible_plates} пластинок.`;
    $("rotationPlot").disabled = !n;
  }
  $("totalAngle").textContent = fmt(b.off_nadir_deg, 3) + "°";
  $("localAngle").textContent = fmt(b.incidence_deg, 3) + "°";
  $("scanOffset").textContent =
    Math.abs(b.cross_track_m) < 1000
      ? fmt(b.cross_track_m, 2) + " м"
      : fmt(b.cross_track_m / 1000, 3) + " км";
  $("plateCount").textContent =
    `Проба 20 см · ориентировано ${patch.aligned_plates} из ${patch.eligible_plates} подходящих`;
  $("inspectPlate").hidden = !patch.aligned_plates || scatteringPage.active();
  $("offset").textContent = fmt(Math.hypot(view.data.shot.u, view.data.shot.v) * b.radius_m) + " м";
  $("metrics").innerHTML = [
    stat("width", "Диаметр пучка", fmt(2 * b.radius_m), "м"),
    stat("eye", "Поле приёма", fmt(2 * b.fov_radius_m), "м"),
    stat("cube", "Объём пучка", fmt(b.volume_m3, b.volume_m3 > 100 ? 0 : 2), "м³"),
    stat("count", "Частиц в пучке", ...compact(b.expected)),
  ].join("");
  $("summary").textContent =
    "Обзор по 12 000 представителям · " + patch.count + " кристаллов в пробе из блока № " + patch.tile;
  $("gate").textContent = "Весь интервал · " + fmt(b.gate_slant_m, 1) + " м";
  view.redraw();
}
async function request(url, signal) {
  const res = await fetch(url, { signal });
  if (!res.ok) throw Error("Не удалось получить данные. Проверьте параметры.");
  return res;
}
function update(delay = 0) {
  $("toEvolution").href =
    "/evolution?" + new URLSearchParams({ case: params.case, seed: params.seed, tilt: params.tilt ?? 3 });
  const parcel = new URLSearchParams({ case: params.case, seed: params.seed, cluster: 0, calibrate: true });
  if (params.median_um != null) {
    parcel.set("median_um", params.median_um);
    parcel.set("gamma_k", params.gamma_k ?? 2);
  }
  if (params.cloud === "dynamic") {
    parcel.set("epsilon", params.epsilon ?? 0);
    parcel.set("flow_seed", params.flow_seed ?? 0);
  }
  $("toParcel").href = "/parcel?" + parcel;
  const general = new URLSearchParams(parcel);
  general.delete("cluster");
  general.delete("calibrate");
  $("open3D").href = "/parcel?" + general;
  scatteringPage.pending();
  $("rotationPlot").disabled = true;
  $("inspectPlate").hidden = true;
  clearTimeout(timer);
  controller?.abort();
  controller = new AbortController();
  const version = ++serial;
  for (const id of [
    "export",
    "gate",
    "specs",
    "probeControl",
    "sample",
    "spectrum",
    "forces",
    "attenuation",
    "motionStrip",
  ])
    $(id).disabled = true;
  const { signal } = controller;
  timer = setTimeout(async () => {
    const q = query();
    try {
      const key = [
        params.case,
        params.seed,
        params.cloud,
        params.aligned,
        params.sigma,
        params.rotation_s,
        params.shear,
        params.epsilon,
        params.flow_seed,
        params.median_um,
        params.gamma_k,
      ].join("-");
      const [data, points, meshes] = await Promise.all([
        request("/api/scene?" + q, signal).then((r) => r.json()),
        request("/api/points?" + q, signal).then((r) => r.arrayBuffer()),
        meshKey === key
          ? meshData
          : request("/api/meshes?" + q, signal)
              .then((r) => r.arrayBuffer())
              .then(parseMeshes),
      ]);
      if (version !== serial) return;
      const previous = view.data?.particles.id[view.selected];
      view.meshes = meshData = meshes;
      meshKey = key;
      view.data = data;
      view.points = new Float32Array(points);
      $("status").textContent = "";
      for (const id of [
        "export",
        "gate",
        "specs",
        "probeControl",
        "sample",
        "spectrum",
        "forces",
        "attenuation",
        "motionStrip",
      ])
        $(id).disabled = false;
      let index = data.particles.id.indexOf(previous);
      if (index === -1) {
        index = data.particles.kind.findIndex((kind, j) => kind === 2 && data.particles.in_core[j]);
        if (index < 0) index = Math.max(0, data.particles.in_core.indexOf(true));
      }
      if (
        requested === "horizontal" &&
        version === 1 &&
        !scatteringPage.active() &&
        data.patch.aligned_plates
      ) {
        index = data.particles.aligned_plate.indexOf(true);
        mode("patch");
      }
      if (requested === "rotation" && version === 1 && !scatteringPage.active()) {
        const { particles: p } = data;
        const idx = p.kind.findIndex((kind, j) => kind === 2 && p.rotating[j] && p.d_um[j] > 160);
        if (idx >= 0) index = idx;
        mode("patch");
      }
      if (requested === "region" && version === 1 && !scatteringPage.active()) {
        const i = Number(new URLSearchParams(location.search).get("i"));
        if (Number.isInteger(i) && i >= 0 && i < data.patch.count) index = i;
        mode("patch");
      }
      if (
        !requested &&
        version === 1 &&
        !scatteringPage.active() &&
        new URLSearchParams(location.search).has("particle")
      ) {
        const k = data.particles.id.indexOf(Number(new URLSearchParams(location.search).get("particle")));
        if (k >= 0) {
          index = k;
          mode("patch");
        }
      }
      render();
      select(index);
      if (version === 1) {
        micro.openFromLink();
        if (new URLSearchParams(location.search).get("show") === "rotation" && params.cloud === "dynamic")
          $("rotationPlot").click();
      }
    } catch (error) {
      if (!signal.aborted) {
        $("status").textContent = error.message;
        console.error(error);
      }
    }
  }, delay);
}
function select(i) {
  const { particles: p, patch } = view.data;
  view.selected = i;
  const nb = view.data.neighbors;
  $("pickNeighbor").hidden = !nb || !(nb.index[i] >= 0);
  $("nearestReading").textContent =
    nb && patch.count
      ? "До № " +
        nb.id[i] +
        " · " +
        fmt(nb.distance_mm[i], 3) +
        " мм" +
        (nb.index[i] < 0 ? " · за пробой" : "")
      : "Проба пуста";
  $("nearestMean").textContent =
    nb && patch.count
      ? "Среднее в пробе " + fmt(nb.mean_mm, 2) + " мм · по Пуассону " + fmt(nb.poisson_mean_mm, 2) + " мм"
      : "";
  if (nb && patch.count) {
    const j = nb.index[i];
    const vertices = (k) => view.meshes[k].flat().flatMap((v) => Array.from(v));
    const gap = j < 0 ? null : meshGap(vertices(i), vertices(j), nb.delta_mm[i], 0.001, 0.001);
    $("spacingInfo").textContent =
      "Между центрами · " +
      (gap == null
        ? "зазор пары ≥ " + fmt(Math.floor(nb.gap_lower_mm[i] * 1000) / 1000, 3)
        : "зазор между гранями " + fmt(gap, 4)) +
      " мм · в пробе " +
      fmt(nb.realized_m3 / 1000, 3) +
      " л⁻¹";
  } else $("spacingInfo").textContent = "";
  const query = new URLSearchParams({ case: view.data.shot.case, seed: view.data.shot.seed });
  for (const k of ["median_um", "gamma_k"]) if (view.data.shot[k] != null) query.set(k, view.data.shot[k]);
  $("distanceExport").href = "/api/neighbors.csv?" + query;
  $("focusCrystal").disabled = !patch.count;
  if (patch.count) $("toParcel").href = $("toParcel").href.split("&particle=")[0] + "&particle=" + p.id[i];
  view.redraw();

  $("previewCrystal").disabled = $("viewShape").disabled = $("particle").disabled = !patch.count;
  $("openForms").href = "/forms?case=" + view.data.shot.case;
  $("processLink").href = $("toParcel").href.split("#")[0] + "#growth";
  micro.select(i);
  if (!patch.count) {
    $("habit").textContent = "Проба пуста";
    $("pid").textContent = "";
    $("checks").innerHTML = "";
    $("ok").textContent = "Нет данных";
    thumbnail($("mini"), []);
    scatteringPage.changed();
    return;
  }
  $("habit").textContent = catalog.families[p.kind[i]];
  $("pid").textContent =
    "№ " + p.id[i] + (p.kind[i] === 2 || p.rotating?.[i] ? " · " + fmt(p.axis_tilt_deg[i], 2) + "°" : "");
  $("checks").innerHTML = [
    stat("", "Размер Dₘₐₓ", fmt(p.d_um[i]), "мкм"),
    stat("", "Ошибка фазы", sci(p.phase_rad[i]), "рад"),
    stat(
      "",
      "Изменение амплитуды",
      "≤ " +
        (p.amplitude_bound[i] < 1e-5 ? sci(p.amplitude_bound[i] * 100) : fmt(p.amplitude_bound[i] * 100, 5)),
      "%",
    ),
  ].join("");
  const valid = p.plane_ok[i] && p.in_core[i];
  $("ok").className = valid ? "" : "bad";
  $("ok").innerHTML = !p.in_core[i]
    ? "Вне пучка"
    : valid
      ? svg("ok") + "Применима локально"
      : "Превышен допуск";
  thumbnail($("mini"), view.meshes[i].slice());
  scatteringPage.changed();
}
function mode(name) {
  view.mode = name;
  $("distanceTools").hidden = $("distances").hidden = name !== "patch";
  view.reset();
  for (let el of document.querySelectorAll("[data-mode]"))
    el.setAttribute("aria-pressed", el.dataset.mode === name);
  $("legend").textContent = name === "patch" ? "В пучке" : "Пучок";
  $("fovText").textContent = name === "patch" ? "Вне пучка" : "Поле приёма";
  $("help").textContent = {
    volume: "Перетащите для вращения",
    slice: "Нажмите, чтобы сместить пробу",
    patch: $("naturalScale").checked ? "Метки показывают центры" : "Кристаллы увеличены для видимости",
  }[name];
}
function dialog(title, html) {
  $("modalTitle").textContent = title;
  $("content").innerHTML = html;
  guideControls($("content"));
  $("modal").showModal();
  $("modal").scrollTop = 0;
}
const close = () => $("modal").close();
$("close").onclick = close;
$("modal").onclick = (e) => {
  if (e.target !== $("modal")) return;
  const r = $("modal").getBoundingClientRect();
  if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) close();
};
function moveProbe() {
  const { beam: b } = view.data;
  dialog(
    "Положение пробы",
    "<p>Задайте смещение пробы от оси в поперечной плоскости. Радиус пучка " +
      fmt(b.radius_m, 4) +
      " м. Измените номер, чтобы выбрать другой куб из облака.</p>" +
      '<form id="offsets">' +
      entry(
        '<label for="seed">Номер участка</label>',
        `<input type="number" id="seed" min="0" max="2147483647" value="${params.seed}" required>`,
      ) +
      entry(
        '<label for="u">Смещение u, м</label>',
        `<input type="number" id="u" step="any" value="${(params.u * b.radius_m).toFixed(7)}" required>`,
      ) +
      entry(
        '<label for="v">Смещение v, м</label>',
        `<input type="number" id="v" step="any" value="${(params.v * b.radius_m).toFixed(7)}" required>`,
      ) +
      '<p id="warning">При изменении прибора сохраняется доля радиуса пучка.</p>' +
      '<button type="button" class="outline" id="axis">На оси</button><button type="button" class="outline" id="rim">На границе</button><button type="button" class="outline" id="outside">За границей</button><button class="primary">Применить</button></form>',
  );
  for (const [id, q] of [
    ["axis", 0],
    ["rim", 1],
    ["outside", 1.25],
  ])
    $(id).onclick = () => {
      $("u").value = q * b.radius_m;
      $("v").value = 0;
    };
  $("offsets").onsubmit = (e) => {
    e.preventDefault();
    let x = +$("u").value / b.radius_m,
      y = +$("v").value / b.radius_m;
    if (Math.hypot(x, y) > 2) {
      $("warning").textContent = "Выберите точку в пределах двух радиусов пучка.";
      return;
    }
    params.seed = +$("seed").value;
    params.u = x;
    params.v = y;
    close();
    config();
    update();
  };
}
function angles() {
  const a = laser();
  dialog(
    "Полный угол расходимости",
    "<p>Значения из публикаций для канала " +
      fmt(a.nm, 3) +
      " нм. Можно задать свой угол ползунком на панели параметров.</p>" +
      a.options
        .map(
          ([value, name]) =>
            `<button class="outline" data-angle="${value}">${name} · ${fmt(value)} мкрад</button>`,
        )
        .join("") +
      "<p>" +
      instrument().note +
      "</p>",
  );
  $("content")
    .querySelectorAll("[data-angle]")
    .forEach(
      (el) =>
        (el.onclick = () => {
          params.divergence = +el.dataset.angle;
          sliders();
          close();
          update();
        }),
    );
}
function fluence(b, scale = 1) {
  const pair = b.axis_fluence_J_m2_range;
  if (!pair) return "Нет энергии для канала";
  return [...new Set(pair.map((x) => fmt(x * 1e6 * scale, 3)))].join("–") + " мкДж/м²";
}
function specs() {
  if (!view.data) return;
  const d = instrument(),
    a = laser(),
    b = view.data.beam;
  const pulse = a.pulse_ns === null ? "Нет надёжной оценки" : a.qualifier + " " + fmt(a.pulse_ns) + " нс";
  const limit = a.qualifier === "<" ? "&lt; " : "≈ ";
  dialog(
    d.mission + " · " + d.name,
    "<p>" +
      d.mode +
      "</p>" +
      entry("Орбита по справочнику", d.orbit_km + " км") +
      entry("Угол от надира", fmt(d.tilt_deg) + "°") +
      entry("Линия лазера", fmt(a.nm, 3) + " нм") +
      entry("Энергия импульса", a.energy) +
      entry("Частота", fmt(d.hz) + " Гц" + (params.device === "acdl" ? " пар" : "")) +
      entry("Длительность τ", pulse) +
      entry("Расходимость в модели", fmt(b.divergence_urad) + " мкрад") +
      entry("Опорные углы", a.options.map((q) => fmt(q[0])).join(" / ") + " мкрад") +
      entry("Доля энергии в контуре", fmt(b.energy_fraction * 100) + " %" + (!a.ee ? " · допущение" : "")) +
      entry("Полное поле приёма", fmt(d.fov_urad) + " мкрад") +
      entry("Диаметр телескопа", fmt(d.aperture_m, 3) + " м") +
      entry("Поляризация", a.polar) +
      entry("Приём и спектр", a.spectral) +
      entry("Шаг по высоте", fmt(d.gate_m) + " м") +
      entry("Шаг по трассе", "≈ " + fmt(d.along_m) + " м") +
      "<p>" +
      d.note +
      "</p><h3>Геометрия на высоте облака</h3>" +
      entry("Наклонная дальность", fmt(b.range_m / 1000, 3) + " км") +
      entry("Угол к местной вертикали", fmt(b.incidence_deg, 3) + "°") +
      entry("Энергия на оси на единицу площади без потерь", fluence(b)) +
      entry("Диаметр пятна", fmt(2 * b.radius_m) + " м") +
      entry("Ширина FWHM", fmt(b.fwhm_m) + " м") +
      entry("Диаметр поля приёма", fmt(2 * b.fov_radius_m) + " м") +
      entry("Энергия внутри поля", fmt(100 * b.detector_fraction, 3) + " %") +
      entry("В пучке и в поле приёма", "≈ " + compact(b.expected_in_fov).join(" ")) +
      (b.pulse_length_m
        ? entry("Длина импульса cτ", limit + fmt(b.pulse_length_m) + " м") +
          entry("Масштаб cτ / 2", limit + fmt(b.pulse_length_m / 2) + " м")
        : "") +
      '<h3>Положение спутника в модели</h3><form id="position">' +
      entry(
        '<label for="orbit">Высота орбиты, км</label>',
        `<input type="number" id="orbit" step="any" min="300" max="800" value="${b.orbit_km}" required>`,
      ) +
      entry(
        '<label for="tilt">Наклон вдоль орбиты, °</label>',
        `<input type="number" id="tilt" min="0" max="10" step="any" value="${b.tilt_deg}" required>`,
      ) +
      entry(
        '<label for="scanEdit">Поперечное сканирование, °</label>',
        `<input type="number" id="scanEdit" min="-10" max="10" step="any" value="${b.scan_deg}" required>`,
      ) +
      '<button class="outline">Применить</button></form><h3>Источники</h3>' +
      d.sources
        .map(([label, link]) => `<a href="${link}" target="_blank" rel="noopener noreferrer">${label} ↗</a>`)
        .join(""),
  );
  $("position").onsubmit = (e) => {
    e.preventDefault();
    params.orbit = Number($("orbit").value);
    params.tilt = Number($("tilt").value);
    params.scan = Number($("scanEdit").value);
    sliders();
    close();
    update();
  };
}
function method(wave = false) {
  if (!view.data) return;
  const { beam: b, patch, particles: p } = view.data,
    i = view.selected,
    a = catalog.cases[params.case];
  const plane =
    "<h3>Локальная плоская волна</h3><p>Для отдельного кристалла вычитаем касательную плоскость фронта в его центре. Берём половину максимальной хорды a, длину волны λ и расстояние до центра R. Для параксиального поля оцениваем остаток кривизны и верхнюю границу изменения амплитуды.</p>" +
    '<div class="formula">Δφ ≤ π a² / [λ (R − a)]<br>A ∝ exp(−ρ² / w²) / R</div>' +
    "<p>Рабочие допуски модели — менее 0,1 рад по фазе и менее 1 % по амплитуде от центра к краю. Для всего пятна набег от оси до края составляет около " +
    fmt(b.edge_phase_rad, 1) +
    " рад. Единую плоскую волну на всё пятно не используем.</p>" +
    (patch.count
      ? entry("Кристалл", "№ " + p.id[i]) +
        entry("Расстояние от оси", fmt(p.radial_m[i], 4) + " м") +
        entry("Энергия на единицу площади", fmt(100 * p.relative_fluence[i], 4) + " % от осевой") +
        entry("До ослабления в атмосфере", fluence(b, p.relative_fluence[i])) +
        entry("Доп. набег от наклона при замене луча осевым", sci(p.axial_tilt_phase_rad[i]) + " рад") +
        entry("В поле приёма", p.in_fov[i] ? "Да" : "Нет") +
        entry("Масса", fmt(p.mass_kg[i] * 1e12, 4) + " нг") +
        entry("Параметр размера πD / λ", fmt((Math.PI * p.d_um[i] * 1e-6) / b.wavelength_m))
      : "") +
    "<p>Для каждой частицы берётся местное направление. Если использовать одну ось для всех кристаллов, появится линейная ошибка фазы из-за наклона. Допущение относится к падающему полю. На вкладке «Рассеяние» MBS-fast рассчитывает отклик кристаллов. Для пучка дополнительно оценивается малоугловой перенос в слое. При ε выше нуля на наклон пластинок и столбиков влияет модель турбулентного поля. Когерентность между частицами и потери вне слоя исключены.</p>";
  const main =
    "<h3>Обзор и проба</h3><p>Выберите прибор и канал. Бирюзовый цвет условный для всех длин волн. Расходимость задаётся полным углом. Откройте «Сечение» и щёлкните в круге или рядом с ним, чтобы сдвинуть пучок относительно пробы. В режиме «Кристаллы» можно выбрать частицу. «Другой участок» извлекает новую случайную пробу.</p>" +
    "<p>Фоновая дымка и точки вокруг пучка служат ориентиром. Внутри контура показана статистическая выборка из 12 000 представителей неоднородной по размерам, однородной по концентрации популяции. В пробе по умолчанию действует физический масштаб. Отдельно можно скрыть метки центров или увеличить диаметры для видимости. Расстояния измерены в трёх измерениях между центрами с поиском по всему исходному кубу. Пунктир означает соседа вне пробы. Внутри пробы зазор выбранной пары измеряется между ближайшими участками поверхностей с учётом ориентации. За границей пробы ориентация соседа неизвестна, поэтому показана нижняя оценка по описанным сферам. Ориентации соответствуют типу облака. В режиме «Вращение в потоке» ориентации пластинок и сплошных столбиков при Re по полуоси до 10 вычисляются при заданной скорости оседания. Модель меняет ориентации при фиксированных координатах. В ручном режиме у квазигоризонтальных пластинок нормаль направлена вдоль (u, v, 1). Наклоны u и v независимы, с нулевым средним и стандартным отклонением tan σ. Угол вокруг нормали равномерный. У номера пластинки указан угол её оси к вертикали. Сетки соответствуют геометрии частиц. Яркость условна. Сечение показывает проекцию вдоль оси.</p>" +
    entry("Сценарий", params.case.toUpperCase()) +
    entry("Куб с 10⁹ частицами", fmt(a.width, 3) + " м") +
    entry("Концентрация", fmt(a.n) + " м⁻³") +
    entry("Ледность", fmt(a.iwc * 1e6, 3) + " мг/м³") +
    entry("Влажность по льду", fmt(a.rhi * 100) + " %") +
    entry("Блок № " + patch.tile, patch.in_core + " из " + patch.count + " в пучке") +
    "<p>Проба — куб 20 см из исходного ансамбля. Ссылка «Движение в 3D» открывает эти же центры и новый расчёт со связанными противоположными гранями. Набор соседей на краю при этом может измениться. При выборе точки мы помещаем центр пробы в это место сечения. Внутри куба сохранены реальные координаты модели. Если пятно шире исходного куба, оценка использует ту же концентрацию за его пределами. Источник условий — совместные наблюдения FAAM и EarthCARE, включая метеополя X-MET.</p>" +
    '<h3>Пучок и приёмник</h3><div class="formula">r = R tan(θ / 2)<br>V = π tan²(θ / 2) L (R² + L² / 12)<br>⟨N⟩ = n V</div>' +
    "<p>Дальность R рассчитана для сферической Земли. L — длина выделенного отрезка вдоль луча. «Весь интервал» переводит вертикальный шаг прибора в наклонную длину. Это выборка вдоль пути импульса. Мгновенная длина импульса равна cτ.</p>" +
    "<p>Граница пучка условна. За контуром остаётся часть энергии гауссова профиля. Пунктир показывает поле приёма в конце отрезка или на центральном сечении. В «Все ТТХ» приведены источники, условия измерений и номиналы.</p>";
  dialog(
    wave ? "Проверка приближения" : "Методика расчёта",
    (wave ? "" : main) +
      plane +
      '<a href="https://www.rp-photonics.com/gaussian_beams.html" target="_blank" rel="noopener">RP Photonics · Gaussian Beams, R. Paschotta ↗</a><a href="https://doi.org/10.5281/zenodo.22043988" target="_blank" rel="noopener">EarthCARE и FAAM · данные наблюдений ↗</a>',
  );
}
function exportDialog() {
  const { patch, particles: p } = view.data;
  const outside = patch.count && !p.in_core[view.selected];
  dialog(
    "Экспорт освещения",
    entry("Проба 20 см", patch.in_core + " из " + patch.count + " внутри контура") +
      entry("Представители", "12 000 · с весами") +
      "<p>ZIP содержит параметры прибора, координаты, размеры, направление падения и относительную плотность энергии. Для каждого кристалла внутри контура из локальной пробы записывается файл геометрии MBS-fast для <code>--pf</code>, в микрометрах.</p>" +
      (outside ? "<p>Выбранный кристалл вне контура. Его данные останутся в patch.csv.</p>" : "") +
      '<p>Веса обзора и частицы пробы относятся к двум разным масштабам. Результаты рассеяния в архив не входят.</p><button class="primary" id="save">Скачать ZIP</button>',
  );
  $("save").onclick = async () => {
    $("save").disabled = true;
    $("save").textContent = "Сборка архива…";
    try {
      const response = await request("/api/export?" + query() + "&i=" + view.selected);
      const url = URL.createObjectURL(await response.blob());
      const a = document.createElement("a");
      a.href = url;
      a.download = "cirrus-" + params.device + "-" + params.seed + ".zip";
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 20000);
      close();
    } catch {
      if ($("save")) {
        $("save").disabled = false;
        $("save").textContent = "Повторить загрузку";
      }
    }
  };
}
async function start() {
  catalog = await request("/api/catalog").then((r) => r.json());
  $("device").innerHTML = Object.entries(catalog.devices)
    .map(([id, d]) => `<option value="${id}">${d.mission} · ${d.name}</option>`)
    .join("");
  $("device").onchange = (e) => {
    params.device = e.target.value;
    params.channel = 0;
    for (const k of ["divergence", "orbit", "tilt", "scan"]) delete params[k];
    config();
    update();
    view.reset();
  };
  $("rotationPlot").onclick = () =>
    rotationPlot({
      $,
      fmt,
      sci,
      view,
      dialog,
      entry,
      select,
      mode,
      family: (i) => catalog.families[i],
      scatteringPage,
    });
  $("epsilon").onchange = (e) => {
    if (+e.target.value) {
      params.epsilon = +e.target.value;
      params.flow_seed = params.flow_seed ?? 0;
    } else {
      delete params.epsilon;
      delete params.flow_seed;
    }
    $("flowScales").textContent = "";
    config();
    update();
  };
  $("flowSeed").oninput = (e) => {
    params.flow_seed = +e.target.value;
    $("flowValue").textContent = "№ " + params.flow_seed;
    $("flowSeed").style.setProperty("--x", (100 * params.flow_seed) / 11 + "%");
    update(160);
  };
  $("cloud").onchange = (e) => {
    for (const k of ["cloud", "aligned", "sigma", "rotation_s", "shear", "epsilon", "flow_seed"])
      delete params[k];
    if (e.target.value === "horizontal")
      Object.assign(params, { cloud: "horizontal", aligned: 0.1, sigma: 0.5 });
    else if (e.target.value === "dynamic")
      Object.assign(params, { cloud: "dynamic", rotation_s: 0.25, shear: 0 });
    config();
    update();
  };
  for (const id of ["aligned", "sigma", "pointing", "rotation_s", "shear"])
    $(id).oninput = (e) => {
      const value = +e.target.value;
      params[id === "pointing" ? "tilt" : id] = id === "aligned" ? value / 100 : value;
      sliders();
      update(120);
    };
  function setScan(value) {
    if (value) params.scan = value;
    else delete params.scan;
    sliders();
    update(110);
  }
  $("scan").oninput = (e) => setScan(Number(e.target.value));
  $("scanNumber").onchange = (e) => {
    const value = e.target.valueAsNumber;
    if (Number.isFinite(value) && Math.abs(value) <= 10) setScan(value);
    else sliders();
  };
  $("scanNumber").onkeydown = (e) => {
    if (e.key === "Enter") e.target.blur();
  };
  $("centerScan").onclick = () => setScan(0);
  $("nadir").onclick = () => {
    delete params.scan;
    params.tilt = 0;
    sliders();
    update();
  };
  $("standardTilt").onclick = () => {
    delete params.scan;
    delete params.tilt;
    sliders();
    update();
  };
  $("inspectPlate").onclick = () => {
    const i = view.data.particles.aligned_plate.indexOf(true);
    if (i < 0) return;
    mode("patch");
    select(i);
    $("space").scrollIntoView({ block: "center", behavior: "smooth" });
  };
  $("case").onchange = (e) => {
    params.case = e.target.value;
    config();
    update();
  };
  for (const id of ["length", "divergence"])
    $(id).oninput = (e) => {
      params[id] = +e.target.value;
      sliders();
      update(55);
    };
  $("probeControl").onclick = $("sample").onclick = moveProbe;
  $("angles").onclick = angles;
  $("gate").onclick = () => {
    if (view.data) {
      params.length = view.data.beam.gate_slant_m;
      sliders();
      update();
      view.reset();
    }
  };
  $("shuffle").onclick = () => {
    params.seed = (params.seed + 1 + (crypto.getRandomValues(new Uint32Array(1))[0] % 999999)) % 1000000;
    config();
    update();
  };
  $("reset").onclick = () => {
    params = state();
    $("fov").checked = true;
    config();
    mode("volume");
    update();
  };
  $("plus").onclick = () => view.zoom(1.25);
  $("minus").onclick = () => view.zoom(0.8);
  $("home").onclick = () => view.reset();
  $("fullscreen").onclick = async () => {
    if (document.fullscreenElement) {
      await document.exitFullscreen();
      return;
    }
    if (document.body.classList.contains("expanded")) {
      document.body.classList.remove("expanded");
      return;
    }
    try {
      await $("stage").requestFullscreen();
    } catch {
      document.body.classList.add("expanded");
    }
  };
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") document.body.classList.remove("expanded");
  });
  $("fov").onchange = () => view.redraw();
  $("markCenters").onchange = () => view.redraw();
  $("naturalScale").onchange = () => {
    $("help").textContent = $("naturalScale").checked
      ? "Метки показывают центры"
      : "Кристаллы увеличены для видимости";
    view.factor = Math.min(view.factor, 5);
    view.redraw();
  };
  $("focusCrystal").onclick = () => {
    if (!view.data?.patch.count) return;
    if (view.factor > 5) {
      view.reset();
      return;
    }
    $("naturalScale").checked = true;
    $("help").textContent = "Физический масштаб · в центре выбранный кристалл";
    const d = view.data.particles.d_um[view.selected] * 1e-6;
    view.factor = Math.min(5000, 0.085 / d);
    view.redraw();
  };
  $("pickNeighbor").onclick = () => {
    const i = view.data?.neighbors?.index[view.selected];
    if (i >= 0) select(i);
  };
  for (let el of document.querySelectorAll("[data-mode]")) el.onclick = () => mode(el.dataset.mode);
  $("particle").onclick = () => mode("patch");
  $("previewCrystal").onclick = $("viewShape").onclick = () => {
    if (!view.data?.patch.count) return;
    const { particles, shot } = view.data,
      meshes = view.meshes;
    openSample({
      labels: catalog.families,
      particles,
      index: view.selected,
      source: "Проба · " + shot.case.toUpperCase(),
      flight: shot.case,
      select: (i) => {
        if (view.data.particles === particles) {
          mode("patch");
          select(i);
        }
      },
      read: (i) => ({ vertices_um: meshes[i].map((face) => face.map((v) => Array.from(v))) }),
    });
  };
  $("specs").onclick = specs;
  $("method").onclick = () => (scatteringPage.active() ? scatteringPage.help() : method());
  $("explain").onclick = () => method(true);
  $("export").onclick = () => (scatteringPage.active() ? scatteringPage.exportData() : exportDialog());
  config();
  update();
}
start().catch((e) => {
  $("status").textContent = e.message;
});
