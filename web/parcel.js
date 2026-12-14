import { profileLink } from "./profile_link.js";
import { Volume, fmt, image, clamp } from "./parcel_view.js";
import { plots, quantities, pretty, value } from "./parcel_plots.js";

const $ = (id) => document.getElementById(id);
const input = (name) => $("field-" + name);
const params = new URLSearchParams(location.search);
const state = { data: null, other: null, t: 0, id: null, target: null };
const api = "/api/parcel";
let catalog,
  busy = false,
  running = null,
  animation = null,
  desired,
  controlName,
  stop = false;
const volume = new Volume((index) => choose(index));
const groups = {
  primary: [
    ["case", "Пролёт", { verify6: "VERIFY6  ·  14 янв 2025", verify2: "VERIFY2  ·  7 ноя 2024" }],
    ["concentration_l", "Концентрация на высоте самолёта, л⁻¹", 0.000001, 10000, "any", "Из спектра OAP"],
    ["width_m", "Ребро, м", 0.05, 0.6],
    ["duration_s", "Время, с", 0, 60],
  ],
  flow: [
    ["cluster", "Группировка", 0, 2],
    ["epsilon", "ε, м²/с³", 0, 0.1],
    ["seed", "Номер пробы", 0, 2147483647, 1],
    ["flow_seed", "Номер потока", 0, 2147483647, 1],
    [
      "coupling",
      "Обмен паром",
      { local: "Сетка и близкие соседи", grid: "Через ячейки сетки", mixed: "Общий резервуар" },
    ],
  ],
  air: [
    [
      "source",
      "Источник влажности",
      {
        xmet: "X-MET · T, p, qᵥ",
        faam_q: "FAAM + удельная влажность",
        faam_e: "FAAM + давление пара",
        legacy: "FAAM + исходная RHᵢ",
      },
    ],
    ["rhi_pct", "RHᵢ, %", 0, 180, "any", "Профиль"],
    ["rhi_rms_pct", "Разброс, п. п.", 0, 10],
    ["delta_t_k", "ΔT, К", -3, 3],
    ["wind_m_s", "Ветер ↑, м/с", -3, 3, "any", "Профиль"],
    [
      "growth",
      "Рост кристаллов",
      {
        facets: "По граням · две группы",
        mesh: "По треугольникам",
        similar: "Самоподобный",
        off: "Без роста и сублимации",
      },
    ],
    ["basal", "Торцы · m", [1, 3, 15]],
    ["prism", "Боковые · m", [1, 3, 15]],
    ["correct_self", "Вычесть собственный след", true],
    ["stick", "Слипание при контакте", true],
  ],
  profile: [
    ["offset_m", "Высота от самолёта, м", -500, 500],
    ["selection", "Отбор профилей", { all: "Все пригодные", converged: "Только сошедшиеся" }],
    [
      "vertical",
      "Профиль концентрации",
      { moments: "Ледность и экстинкция", iwc: "Только ледность", constant: "Одинаковое число" },
    ],
    ["uniform", "Условия высоты полёта", true],
    ["median_um", "D₅₀, мкм", 20, 2000, "any", "Спектр OAP"],
    ["gamma_k", "Форма γ", 0.5, 20],
    ["calibrate", "Согласовать размеры с IWC", true],
    ["mass_source", "Ледность для калибровки", { acm: "Спутник · ACM-CAP", oap: "Самолёт · OAP" }],
  ],
  probe: [
    ["probe_mm", "Радиус 1/e², мм", 1, 300],
    ["probe_x_mm", "Центр X, мм", -300, 300],
    ["probe_y_mm", "Центр Y, мм", -300, 300],
  ],
  numerics: [
    ["grid", "Ячеек по оси", 8, 64, 1],
    ["frames", "Кадры", 1, 301, 1],
    ["dt_s", "Макс. шаг, с", 0.00001, 0.2],
  ],
};
const wide = new Set(["concentration_l", "probe_mm", "dt_s", "offset_m"]);
function controls() {
  for (const [section, fields] of Object.entries(groups)) {
    for (const [key, name, type, max, step, ph] of fields) {
      const label = document.createElement("label");
      const el = document.createElement(typeof type === "object" ? "select" : "input");
      el.id = "field-" + key;
      el.name = key;
      label.htmlFor = el.id;
      label.append(name);
      if (type === true) {
        el.type = "checkbox";
        label.prepend(el);
        label.className = "check wide";
      } else if (typeof type === "object") {
        const arr = Array.isArray(type) ? type.map((v) => [v, v]) : Object.entries(type);
        for (const [v, l] of arr) el.add(new Option(l, v));
        if (!Array.isArray(type)) label.className = "wide";
        label.append(el);
      } else {
        el.type = "number";
        el.min = type;
        el.max = max;
        el.step = step || "any";
        if (ph) el.placeholder = ph;
        el.required = !ph;
        if (wide.has(key)) label.className = "wide";
        label.append(el);
      }
      $(section).append(label);
    }
  }
  for (const [key, [label]] of Object.entries(quantities)) $("metric").add(new Option(label, key));
}
function synchronize() {
  const mixed = input("coupling").value === "mixed",
    gamma = !!input("median_um").value;
  input("rhi_rms_pct").disabled = mixed;
  input("correct_self").disabled = mixed || input("growth").value === "off";
  input("vertical").disabled = input("uniform").checked;
  input("gamma_k").disabled = !gamma;
  input("calibrate").disabled = gamma;
  input("selection").disabled = gamma;
  input("mass_source").disabled = gamma || !input("calibrate").checked;
  for (const key of ["basal", "prism"])
    input(key).disabled = ["similar", "off"].includes(input("growth").value);
  const a = Number(input("width_m").value) * 500;
  input("probe_mm").max = a;
  for (const key of ["probe_x_mm", "probe_y_mm"]) {
    input(key).min = -a;
    input(key).max = a;
  }
  $("profileHint").textContent = gamma
    ? "Гамма-спектр заменяет OAP. Размеры задаёт D₅₀, используется полная выборка."
    : input("calibrate").checked
      ? "Изменение концентрации сохраняет заданную среднюю ледность за счёт изменения размеров. В отдельной пробе остаётся статистический разброс."
      : "Изменение концентрации сохраняет спектр размеров и изменяет среднюю ледность в той же пропорции.";
  $("growthHint").textContent = mixed
    ? "Пар и выделенное тепло сразу распределяются по всему кубу. Начальный разброс RHᵢ равен нулю."
    : input("coupling").value === "grid"
      ? "Поле пара и температуры меняется под действием частиц, потока и молекулярной диффузии."
      : "На расстоянии до полутора шагов сетки учтено дополнительное влияние паровоздушного и теплового следа соседей.";
  forecast(gamma, 1000 * (a / 500) ** 3);
}
let lastLevel,
  currentPreview = 0;
async function forecast(gamma, liters) {
  const turn = ++currentPreview;
  const name = input("case").value;
  const selection = gamma ? "all" : input("selection").value;
  const n = Number(input("concentration_l").value) || catalog?.flight?.[name]?.[selection];
  const offset = Number(input("offset_m").value);
  const title = "Объём " + fmt(liters, 4) + " л";
  const hint = $("densityHint");
  if (!(liters > 0 && n > 0 && Math.abs(offset) <= 500)) {
    hint.textContent = "Проверьте размер куба, высоту и концентрацию.";
    return;
  }
  let factor = 1;
  if (offset !== 0 && !input("uniform").checked) {
    const query = new URLSearchParams({
      case: name,
      selection,
      vertical: input("vertical").value,
      offset_m: offset,
    }).toString();
    if (query !== lastLevel?.query) {
      hint.textContent = title + " · расчёт профиля…";
      lastLevel = { query, data: request("/level?" + query) };
    }
    try {
      factor = (await lastLevel.data).number_factor;
    } catch {
      if (turn === currentPreview) {
        hint.textContent = "Не удалось оценить концентрацию на выбранном уровне.";
        lastLevel = null;
      }
      return;
    }
  }
  if (turn !== currentPreview) return;
  const local = n * factor;
  hint.textContent =
    title +
    (offset ? " · на выбранной высоте " : " · на высоте полёта ") +
    pretty(local, 6) +
    " л⁻¹. Ожидаемое число частиц в кубе " +
    pretty(local * liters, 5) +
    ".";
}

function setControls(values) {
  for (const [key, v] of Object.entries(values)) {
    const el = input(key);
    if (el.type === "checkbox") el.checked = v;
    else el.value = v ?? "";
  }
  synchronize();
}
function readControls() {
  const out = {};
  for (const [key, v] of Object.entries(catalog.defaults)) {
    const el = input(key);
    out[key] =
      typeof v === "boolean"
        ? el.checked
        : typeof v === "string"
          ? el.value
          : el.value === ""
            ? null
            : Number(el.value);
  }
  if (out.median_um != null) {
    out.calibrate = false;
    out.selection = "all";
  }
  if (!out.calibrate) out.mass_source = "acm";
  if (out.coupling === "mixed") out.rhi_rms_pct = 0;
  return out;
}
async function request(path = "", args) {
  const res = await fetch(
    api + path,
    args === undefined
      ? {}
      : {
          method: "POST",
          headers: { "X-Cirrus-Action": "parcel", "Content-Type": "application/json" },
          body: JSON.stringify(args),
        },
  );
  if (!res.ok) {
    let text = "Нет доступа к расчёту. Запустите пробу ещё раз.";
    try {
      text = (await res.json()).message || text;
    } catch {}
    throw Object.assign(Error(text), { status: res.status });
  }
  return res.json();
}
function status(text, error = false) {
  $("status").classList.toggle("error", error);
  $("status").textContent = text;
  $("job").classList.toggle("active", busy || error || !state.data);
}
function setBusy(on) {
  busy = on;
  $("inputs").disabled = $("reset").disabled = $("compare").disabled = $("comparison").disabled = on;
  $("run").disabled = on;
  $("run").hidden = on;
  $("cancel").hidden = $("progress").hidden = !on;
  $("move").disabled = on || !state.target;
  if (!on && (!state.data || !$("comparison").value)) $("compare").disabled = $("comparison").disabled = true;
  $("clear").disabled = on;
  $("progress").value = 0;
  $("job").classList.toggle("active", on);
}
function error(e) {
  setBusy(false);
  status(e.message || "Не удалось выполнить расчёт", true);
  if (!state.data) {
    $("loading").classList.add("fail");
    $("loading").querySelector("b").textContent = "Расчёт не выполнен";
    $("loading").querySelector("p").textContent = $("status").textContent;
    showForm(true);
  }
}
function identify(cfg) {
  const example = "example-" + cfg.case;
  if (
    catalog.examples.includes(example) &&
    Object.entries(catalog.defaults).every(([k, v]) => k === "case" || cfg[k] === v)
  )
    return example;
}
async function run(cfg, comparison = false) {
  if (busy) return;
  pause();
  running = null;
  stop = false;
  setBusy(true);
  status(comparison ? "Подготовка контроля…" : "Подготовка пробы…");
  try {
    const example = identify(cfg);
    const changed = state.data ? Object.keys(cfg).filter((k) => cfg[k] !== state.data.settings[k]) : [];
    let scanOnly =
      !comparison &&
      changed.length > 0 &&
      changed.every((k) => ["probe_mm", "probe_x_mm", "probe_y_mm"].includes(k));
    let response;
    if (scanOnly || comparison) {
      if (scanOnly) status("Пересчёт пучка по сохранённым координатам…");
      try {
        response = await request((scanOnly ? "/scan/" : "/compare/") + state.key, cfg);
      } catch (e) {
        if (e.status !== 404) throw e;
        // The small server cache can be evicted by another tab.
        scanOnly = false;
        status("Проба удалена из памяти сервера. Повторный расчёт…");
      }
    }
    if (!response) response = example ? await request("/" + example) : await request("", cfg);
    running = response.id;
    while (response.state === "running") {
      if (stop) response = await request("/cancel/" + running, {});
      status(stop ? "Остановка…" : response.message);
      $("progress").value = response.fraction;
      if (response.state !== "running") break;
      await new Promise((resolve) => setTimeout(resolve, 300));
      response = await request("/" + running);
    }
    if (response.state === "error") throw Error(response.message);
    setBusy(false);
    if (response.state === "cancelled" || stop) {
      status("Расчёт остановлен");
      if (!state.data) {
        $("loading").hidden = true;
        showForm(true);
      }
      return;
    }
    if (comparison) {
      state.other = response.result;
      controlName = $("comparison").selectedOptions[0].textContent;
      $("otherZip").href = api + "/" + response.id + ".zip";
      $("differences").hidden = false;
      status("Контрольный расчёт готов");
      paint();
    } else {
      display(response, scanOnly);
      status(
        scanOnly
          ? "Сигнал пересчитан по сохранённым траекториям"
          : (example ? "Готовая проба" : "Расчёт готов") + " · " + fmt(response.result.steps, 0) + " шагов",
      );
    }
  } catch (e) {
    error(e);
  } finally {
    running = null;
  }
}
function metric(label, v, unit, detail) {
  const block = document.createElement("div");
  const title = document.createElement("span"),
    main = document.createElement("b"),
    small = document.createElement("small");
  const u = document.createElement("em");
  u.textContent = " " + unit;
  title.textContent = label;
  main.append(v, u);
  small.textContent = detail;
  block.append(title, main, small);
  return block;
}
function list(name, rows) {
  const dl = $(name);
  dl.replaceChildren();
  for (const [key, val] of rows) {
    const l = document.createElement("dt"),
      r = document.createElement("dd");
    l.textContent = key;
    r.textContent = val;
    dl.append(l, r);
  }
}
function compareFrame() {
  if (!state.other) return;
  const f = state.data.frames[state.t],
    g = state.other.frames[state.t];
  const cells = $("comparisonRows");
  cells.replaceChildren();
  function row(...columns) {
    for (const text of columns) {
      const el = document.createElement("div");
      el.textContent = text;
      cells.append(el);
    }
  }
  row("Показатель", "Проба", "Контроль", "Разница");
  for (const k of [
    "mean_distance_mm",
    "dispersion",
    "growth_kg_s",
    "probe_return_m_inv_sr_inv",
    "scan_cv",
    "atlid_cube_photons",
  ]) {
    const a = value(f, k),
      b = value(g, k),
      [title, unit] = quantities[k];
    row(
      title + (unit ? ", " + unit : ""),
      pretty(a, 6),
      pretty(b, 6),
      a != null && b != null ? pretty(a - b, 4) : "—",
    );
  }
  $("compareNote").textContent =
    controlName +
    " · разница равна значению в пробе минус контроль. Оба расчёта на момент " +
    fmt(f.stats.time_s, 5) +
    " с.";
}
function clearControl() {
  state.other = null;
  $("differences").hidden = true;
  $("compareNote").textContent =
    "Сравнить открытый расчёт с теми же начальными размерами и номерами кристаллов. Контроль появится на графике пунктиром.";
}
function display(response, scanOnly = false) {
  clearControl();
  const data = (state.data = response.result),
    cfg = data.settings,
    m = data.meta;
  state.key = response.id;
  state.target = null;
  if (!scanOnly) state.t = 0;
  setControls(cfg);
  $("move").disabled = true;
  $("move").textContent = "Пересчитать в выбранной точке";
  $("level").max = cfg.grid - 1;
  if (!scanOnly) $("level").value = Math.floor(cfg.grid / 2);
  $("time").max = data.frames.length - 1;
  $("time").value = state.t;
  $("time").disabled = $("play").disabled = $("speed").disabled = data.frames.length === 1;
  $("duration").textContent = fmt(cfg.duration_s, 5) + " с";
  $("badge").textContent =
    cfg.case.toUpperCase() + " · " + fmt(m.altitude_m, 1) + " м · " + fmt(cfg.width_m * 100, 3) + " см";
  $("download").href = api + "/" + response.id + ".zip";
  $("download").removeAttribute("aria-disabled");
  $("column").href = profileLink(cfg, "parcel", cfg.offset_m);
  $("home").href =
    "/?" +
    new URLSearchParams({
      case: cfg.case,
      seed: cfg.seed,
      ...(cfg.median_um != null ? { median_um: cfg.median_um, gamma_k: cfg.gamma_k } : {}),
    });
  $("loading").hidden = true;
  $("report").hidden = false;
  $("planeValue").textContent =
    "Точки показывают центры в выбранном слое. Наведите на ячейку, чтобы прочитать её значение.";
  $("scanValue").textContent = "Нажмите на карту, чтобы выбрать новое положение пучка.";
  $("waist").textContent = "Радиус " + fmt(cfg.probe_mm, 3) + " мм";
  const first = data.frames[state.t].particles;
  let index = first.id.indexOf(desired);
  if (index < 0 && first.id.length) {
    // A centrally located pair gives an unobstructed view. This choice never
    // enters any of the statistics or the recorded trajectory table.
    const rank = first.x_mm.map((x, k) => Math.hypot(...x) + (first.periodic[k] ? 1000 : 0));
    index = rank.indexOf(Math.min(...rank));
  }
  state.id = first.id[index] ?? null;
  desired = null;
  const alternatives = {
    cluster: cfg.cluster !== 0,
    epsilon: cfg.epsilon !== 0,
    mixed: cfg.coupling !== "mixed" && !cfg.rhi_rms_pct && cfg.growth !== "off",
    grid: cfg.coupling !== "grid" && cfg.growth !== "off",
    correct_self: cfg.correct_self && cfg.coupling !== "mixed" && cfg.growth !== "off",
    off: cfg.growth !== "off",
  };
  for (const opt of $("comparison").options) opt.disabled = !alternatives[opt.value];
  $("comparison").value = Object.keys(alternatives).find((key) => alternatives[key]) || "";
  $("compare").disabled = $("comparison").disabled = !$("comparison").value;
  const query = new URLSearchParams();
  for (const [k, v] of Object.entries(cfg))
    if (v != null && (k === "case" || v !== catalog.defaults[k])) query.set(k, v);
  if (state.id != null) query.set("particle", state.id);
  history.replaceState(null, "", "/parcel?" + query);
  const c = catalog.checks?.cases?.[cfg.case];
  $("audit").hidden = !c?.paired_minus_uniform?.scan_cv1;
  if (!$("audit").hidden) {
    const d = c.paired_minus_uniform,
      ref = catalog.checks.baseline;
    $("auditTitle").textContent =
      "Проверка на " + catalog.checks.samples + " наборах · " + cfg.case.toUpperCase();
    $("auditText").textContent =
      "В отдельной серии с ребром " +
      fmt(ref.width_m * 100, 2) +
      " см и радиусом пучка " +
      fmt(ref.probe_mm, 2) +
      " мм меняли только начальную группировку с 0 до " +
      fmt(ref.cluster, 2) +
      ". Через " +
      fmt(ref.duration_s, 2) +
      " с среднее расстояние до соседа изменилось с " +
      fmt(c.uniform.nearest1_mm.mean, 2) +
      " до " +
      fmt(c.clustered.nearest1_mm.mean, 2) +
      " мм. Коэффициент вариации по карте вырос с " +
      fmt(c.uniform.scan_cv1.mean * 100, 1) +
      " до " +
      fmt(c.clustered.scan_cv1.mean * 100, 1) +
      " %. В каждой паре начальные размеры и число частиц одинаковы.";
    $("auditCI").textContent =
      "95 %-е интервалы для средних парных разностей составили от " +
      d.nearest1_mm.mean_ci95.map((x) => fmt(x, 2)).join(" до ") +
      " мм и от " +
      d.scan_cv1.mean_ci95.map((x) => fmt(x * 100, 1)).join(" до ") +
      " п. п. Они описывают случайный разброс модели при заданных параметрах.";
  }
  if (matchMedia("(max-width:900px)").matches) showForm(false);
  paint();
}
function choose(index) {
  if (!state.data) return;
  const p = state.data.frames[state.t].particles;
  state.id = p.id[index] ?? null;
  const q = new URL(location.href);
  if (state.id == null) q.searchParams.delete("particle");
  else q.searchParams.set("particle", state.id);
  history.replaceState(null, "", q);
  paint();
}
function selectedParticle(p, i, s, cfg) {
  const selected = $("selected");
  if (
    selected.options.length !== p.id.length ||
    p.id[0] != selected.options[0]?.value ||
    selected.dataset.run !== state.key
  ) {
    selected.dataset.run = state.key;
    selected.replaceChildren(
      ...p.id.map((id, k) => new Option("№ " + id + " · " + state.data.labels[p.kind[k]], id)),
    );
  }
  selected.value = state.id;
  const home = new URL($("home").href);
  if (i >= 0 && state.data.meta.shared_patch) home.searchParams.set("particle", state.id);
  else home.searchParams.delete("particle");
  $("home").href = home;
  const j = i < 0 ? -1 : p.next[i];
  selected.disabled = $("track").disabled = $("follow").disabled = i < 0;
  $("neighbor").hidden = j < 0;
  const block = $("separation");
  block.replaceChildren();
  if (i < 0) {
    block.textContent = "В пробе нет кристаллов";
    list("details", []);
    return;
  }
  if (j < 0) block.textContent = "Других кристаллов нет";
  else {
    const b = document.createElement("b"),
      hint = document.createElement("small");
    b.textContent = fmt(p.distance_mm[i], 4) + " мм";
    hint.textContent = "до № " + p.id[j] + (p.periodic[i] ? " · через грань" : "");
    const lower = document.createElement("small");
    lower.id = "surfaceGap";
    lower.textContent =
      "Зазор пары ≥ " +
      fmt(
        Math.max(
          0,
          Math.floor(1e4 * (p.distance_mm[i] - 0.0005 * (p.diameter_um[i] + p.diameter_um[j]))) / 1e4,
        ),
        4,
      ) +
      " мм";
    block.append(b, hint, lower);
  }
  const pos = p.x_mm[i].map((v) => image(v, cfg.width_m * 1000));
  const effect = p.effective_pct[i] - p.rhi_pct[i];
  const z = p.v_mm_s[i][2] + state.data.meta.wind_m_s * 1e3;
  list("details", [
    ["Диаметр Dₘₐₓ", fmt(p.diameter_um[i], 3) + " мкм"],
    ["Масса", pretty(p.mass_ng[i], 6) + " нг"],
    ["Рост", pretty(p.growth_ng_s[i]) + " нг/с"],
    ["Высота в кубе", fmt(pos[2], 3) + " мм"],
    ["Скорость ↑", fmt(z, 3) + " мм/с"],
    ["RHᵢ вокруг частицы", fmt(p.rhi_pct[i], 7) + " %"],
    ["Собственный след", pretty(p.rhi_pct[i] - p.sampled_pct[i]) + " п. п."],
    ["Поправка соседей", pretty(effect) + " п. п."],
    [
      "Доля сигнала",
      s.probe_return_m_inv_sr_inv
        ? pretty(p.beam_Mm_inv_sr_inv[i] / (s.probe_return_m_inv_sr_inv * 1e4), 4) + " %"
        : "—",
    ],
  ]);
  if ($("follow").getAttribute("aria-pressed") === "true") {
    $("level").value = clamp(Math.floor((0.5 + pos[2] / (cfg.width_m * 1000)) * cfg.grid), 0, cfg.grid - 1);
  }
}
function paint() {
  const data = state.data;
  if (!data) return;
  const cfg = data.settings,
    m = data.meta,
    { stats: s, particles: p } = data.frames[state.t];
  let i = p.id.indexOf(state.id);
  if (i < 0 && p.id.length) {
    const next = data.events.find((e) => e.id === state.id && e.survivor != null);
    i = Math.max(0, p.id.indexOf(next?.survivor));
    state.id = p.id[i];
  }
  $("time").value = state.t;
  $("seconds").textContent = fmt(s.time_s, 5) + " с";
  $("metrics").replaceChildren(
    metric(
      "Кристаллов в пробе",
      fmt(s.count, 0),
      "",
      "Ожидается " + fmt(m.expected_count, 2) + " в " + fmt(m.volume_l, 4) + " л",
    ),
    metric(
      "Концентрация",
      fmt(s.concentration_l, 4),
      "л⁻¹",
      "Задано " + fmt(m.expected_m3 * 0.001, 4) + " л⁻¹",
    ),
    metric(
      "В среднем до соседа",
      fmt(s.mean_distance_mm, 3),
      "мм",
      "Минимум " + fmt(s.min_distance_mm, 3) + " мм",
    ),
    metric(
      "Узкий пучок · 355 нм",
      pretty(s.probe_return_m_inv_sr_inv * 1e6, 5),
      "Мм⁻¹ ср⁻¹",
      "Весь куб " + pretty(s.flat_return_m_inv_sr_inv * 1e6, 5),
    ),
  );
  selectedParticle(p, i, s, cfg);
  volume.set(data, state.key, state.t, i);
  $("boundary").textContent =
    "Куб движется со средним ветром. Через периодические грани найдено " +
    s.periodic_links +
    " из " +
    (s.count > 1 ? s.count : 0) +
    " ближайших соседей. Линия соединяет центры. Зазор измерен между гранями этой пары при фиксированных ориентациях. Знак ≥ обозначает оценку по описанным сферам. " +
    (m.shared_patch
      ? cfg.cluster
        ? "Номера и размеры взяты из исходной пробы с учётом калибровки. Центры перераспределены."
        : "Исходные центры взяты из пробы 20 см. В сцене «Облако» соседи ищутся во всём исходном объёме."
      : "Начальное число разыграно по Пуассону.") +
    (m.redrawn ? " Повторных размещений для исключения пересечений " + m.redrawn + "." : "");
  list("optical", [
    ["Экстинкция", pretty(s.alpha_m_inv * 1e3, 6) + " км⁻¹"],
    ["β по объёму", pretty(s.beta_m_inv_sr_inv * 1e6, 6) + " Мм⁻¹ ср⁻¹"],
    ["Узкий пучок ∥", pretty(s.probe_co_m_inv_sr_inv * 1e6, 6) + " Мм⁻¹ ср⁻¹"],
    ["Узкий пучок ⊥", pretty(s.probe_cross_m_inv_sr_inv * 1e6, 6) + " Мм⁻¹ ср⁻¹"],
    ["Оптическая толщина", pretty(s.probe_tau, 5)],
    ["Разброс по карте", s.scan_cv == null ? "—" : fmt(s.scan_cv * 100, 3) + " %"],
    ["Эффективное число вкладов", fmt(s.probe_effective_count, 3)],
    ["Радиус ATLID", fmt(s.atlid_radius_m, 3) + " м"],
    ["Вклад куба в ATLID", pretty(s.atlid_cube_photons, 6) + " фот./имп."],
  ]);
  $("laserNote").textContent =
    "ScIce, изотропные ориентации. Пучок учитывает двустороннее ослабление внутри куба. Для ATLID показаны фотоны от льда этой пробы у телескопа за импульс в интервале " +
    s.atlid_gate_m +
    " м с ослаблением по профилю. Полный сигнал доступен в «Эволюции»." +
    (s.outside_table ? " За границами оптических таблиц " + s.outside_table + " кристаллов." : "") +
    (s.probe_peak_tau > 0.1
      ? " Один кристалл перекрывает заметную долю пучка. Приближение точечного рассеивателя неточно."
      : "");
  list("budget", [
    ["Ледность", pretty(s.ice_mg_m3, 6) + " мг/м³"],
    ["Изменение массы льда", pretty(s.ice_change_kg * 1e12, 5) + " нг"],
    ["Изменение массы пара", pretty(s.vapor_change_kg * 1e12, 5) + " нг"],
    ["Тепло воздуха", pretty(s.sensible_heat_j, 5) + " Дж"],
    ["Разброс RHᵢ", pretty(s.rhi_std_pct, 5) + " п. п."],
    ["Ветер ↑", pretty(m.wind_m_s, 5) + " м/с"],
    ["СКО скорости потока", fmt(m.air_rms_m_s * 1000, 3) + " мм/с"],
    ["Шаг сетки", fmt(m.cell_mm, 3) + " мм"],
    ["Слиплись / исчезли", s.stuck + " / " + s.sublimated],
    ["Невязка воды", pretty(s.water_relative, 3)],
    ["Невязка тепла", pretty(s.heat_relative, 3)],
  ]);
  $("budgetNote").textContent =
    "Синтетический поток из 24 мод. Параметр ε задаёт спектр. На разрешённых масштабах диссипация " +
    pretty(m.resolved_dissipation_m2_s3, 4) +
    " м²/с³. Невязки отнесены к начальной массе воды и соответствующей скрытой теплоте.";
  compareFrame();
  plots(state);
}
function pause() {
  clearInterval(animation);
  animation = null;
  $("play").textContent = "▶";
  $("play").setAttribute("aria-label", "Воспроизвести");
  $("play").title = "Воспроизвести";
}
function jump(t) {
  if (!state.data) return;
  state.t = clamp(t, 0, state.data.frames.length - 1);
  paint();
}
function play() {
  if (!state.data || state.data.frames.length < 2) return;
  if (state.t === state.data.frames.length - 1) jump(0);
  $("play").textContent = "Ⅱ";
  $("play").setAttribute("aria-label", "Пауза");
  $("play").title = "Пауза";
  animation = setInterval(
    () => {
      jump(state.t + 1);
      if (state.t === state.data.frames.length - 1) pause();
    },
    1000 / Number($("speed").value),
  );
}
function showForm(open) {
  $("form").classList.toggle("visible", open);
  $("showForm").setAttribute("aria-expanded", open);
  $("showForm").textContent = open ? "Свернуть" : "Изменить";
}
function track() {
  const data = state.data;
  const entries = [
    [
      "time_s",
      "id",
      "x_mm",
      "y_mm",
      "z_mm",
      "lab_z_mm",
      "vx_mm_s",
      "vy_mm_s",
      "lab_vz_mm_s",
      "diameter_um",
      "mass_ng",
      "growth_ng_s",
      "nearest_id",
      "distance_mm",
      "rhi_pct",
      "effective_pct",
      "probe_Mm_inv_sr_inv",
    ],
  ];
  for (const f of data.frames) {
    const p = f.particles,
      i = p.id.indexOf(state.id);
    if (i < 0) continue;
    const t = f.stats.time_s,
      j = p.next[i],
      wind = 1000 * data.meta.wind_m_s;
    const [x, y, z] = p.x_mm[i],
      [u, v, w] = p.v_mm_s[i];
    entries.push([
      t,
      state.id,
      x,
      y,
      z,
      z + wind * t,
      u,
      v,
      w + wind,
      p.diameter_um[i],
      p.mass_ng[i],
      p.growth_ng_s[i],
      p.id[j],
      p.distance_mm[i],
      p.rhi_pct[i],
      p.effective_pct[i],
      p.beam_Mm_inv_sr_inv[i],
    ]);
  }
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob([entries.map((row) => row.join(",")).join("\n") + "\n"], { type: "text/csv;charset=utf-8" }),
  );
  link.download = "crystal-" + state.id + ".csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
function connect() {
  $("form").oninput = () => {
    synchronize();
    if (state.data && !busy) status("Изменены параметры. Показаны результаты последнего расчёта.");
  };
  $("form").addEventListener(
    "invalid",
    (e) => {
      const panel = e.target.closest("details");
      if (panel) panel.open = true;
    },
    true,
  );
  $("form").onsubmit = (e) => {
    e.preventDefault();
    desired = state.id;
    $("importNote").hidden = true;
    run(readControls());
  };
  $("showForm").onclick = () => showForm(!$("form").classList.contains("visible"));
  $("reset").onclick = () => {
    setControls(catalog.defaults);
    desired = null;
    $("importNote").hidden = true;
    run(readControls());
  };
  $("cancel").onclick = () => {
    stop = true;
    status("Остановка…");
  };
  $("selected").onchange = () => choose($("selected").selectedIndex);
  $("neighbor").onclick = () => {
    const p = state.data.frames[state.t].particles;
    choose(p.next[p.id.indexOf(state.id)]);
  };
  $("track").onclick = track;
  $("play").onclick = () => (animation ? pause() : play());
  $("speed").onchange = () => {
    if (animation) {
      pause();
      play();
    }
  };
  $("time").oninput = () => {
    pause();
    jump(Number($("time").value));
  };
  $("metric").onchange = () => plots(state);
  $("history").onclick = (e) => {
    const axis = $("history").plot;
    if (!axis) return;
    const t = Math.round(
      ((state.data.frames.length - 1) * (e.offsetX - axis.left)) / (axis.right - axis.left),
    );
    pause();
    jump(t);
  };
  $("history").onkeydown = (e) => {
    if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
      e.preventDefault();
      pause();
      jump(state.t + (e.key === "ArrowLeft" ? -1 : 1));
    }
  };
  $("field").onchange = () => plots(state);
  function follow(active) {
    $("follow").setAttribute("aria-pressed", active);
    $("follow").textContent = active ? "Отпустить срез" : "Следить за кристаллом";
    paint();
  }
  $("follow").onclick = () => follow($("follow").getAttribute("aria-pressed") !== "true");
  $("level").oninput = () => follow(false);
  for (const name of ["scan", "plane"]) $(name).onpointermove = (e) => $(name).inspect?.(e);
  function target(xy) {
    if (!xy) return;
    state.target = xy;
    $("move").disabled = busy;
    $("move").textContent = "Пересчитать в точке " + xy.map((x) => fmt(x, 2)).join(" / ") + " мм";
    plots(state);
  }
  $("scan").onclick = (e) => target($("scan").inspect?.(e));
  $("scan").onkeydown = (e) => {
    if (!e.key.startsWith("Arrow")) return;
    e.preventDefault();
    const c = state.data.settings,
      L = c.width_m * 1000,
      h = L / state.data.scan_pixels;
    const [x, y] = state.target ?? [c.probe_x_mm, c.probe_y_mm];
    target([
      image(x + (e.key === "ArrowRight" ? h : e.key === "ArrowLeft" ? -h : 0), L),
      image(y + (e.key === "ArrowUp" ? h : e.key === "ArrowDown" ? -h : 0), L),
    ]);
  };
  $("move").onclick = () => {
    if (!state.target || busy) return;
    desired = state.id;
    run({ ...state.data.settings, probe_x_mm: state.target[0], probe_y_mm: state.target[1] });
  };
  $("compare").onclick = () => {
    if (busy || !state.data) return;
    const mode = $("comparison").value,
      cfg = { ...state.data.settings };
    if (!mode) return;
    if (mode === "mixed" || mode === "grid") cfg.coupling = mode;
    else if (mode === "off") cfg.growth = "off";
    else if (mode === "correct_self") cfg.correct_self = false;
    else cfg[mode] = 0;
    run(cfg, true);
  };
  $("clear").onclick = () => {
    clearControl();
    paint();
  };
  new ResizeObserver(() => plots(state)).observe($("history"));
  new ResizeObserver(() => plots(state)).observe($("plane"));
}
async function initialize() {
  controls();
  connect();
  try {
    catalog = await request();
    const cfg = { ...catalog.defaults };
    for (const [key, v] of Object.entries(cfg)) {
      if (!params.has(key)) continue;
      const raw = params.get(key);
      cfg[key] =
        typeof v === "boolean" ? raw === "true" || raw === "1" : typeof v === "string" ? raw : Number(raw);
    }
    desired = params.has("particle") ? Number(params.get("particle")) : null;
    const notes = [];
    if (cfg.median_um != null) {
      cfg.calibrate = false;
      cfg.selection = "all";
      cfg.mass_source = "acm";
    }
    if (params.get("from") === "column") {
      notes.push(
        "Перенесены начальные условия выбранной высоты. Проба запускается со своего нулевого момента.",
      );
      if (cfg.growth === "mesh") {
        cfg.growth = "facets";
        notes.push(
          "Для полной пробы выбран рост по двум группам граней. Рост по треугольникам доступен в параметрах малой пробы.",
        );
      }
    }
    if (notes.length) {
      $("importNote").hidden = false;
      $("importNote").textContent = notes.join(" ");
    }
    setControls(cfg);
    await run(cfg);
  } catch (e) {
    error(e);
  }
}
initialize();
