import { createPanel, profilePreview } from "./settings.js";
import { profileLink, readProbe } from "./profile_link.js";
import { crystalInspector } from "./surface.js";
const $ = (id) => document.getElementById(id);
const fmt = (v, d = 2) =>
  v == null || !Number.isFinite(v) ? "—" : v.toLocaleString("ru-RU", { maximumFractionDigits: d });
const signed = (v, d = 2) => (v > 0 ? "+" : "") + fmt(v, d);
const withError = (v, error, digits = 2) => {
  if (error == null) return fmt(v, digits);
  // Keep small, non-zero standard errors visible in the Rayleigh channel.
  const places = error > 0 ? Math.min(20, Math.max(digits, -Math.floor(Math.log10(error)))) : digits;
  return fmt(v, places) + " ± " + fmt(error, places);
};
const signalEstimate = (row, channel) =>
  withError(
    row[channel + "_Mm_inv_sr_inv"],
    row[channel + "_Mm_inv_sr_inv_batch_se"],
    channel === "ray" ? 4 : 3,
  );
const closest = (array, v) =>
  array.reduce((i, x, j) => (Math.abs(x - v) < Math.abs(array[i] - v) ? j : i), 0);
const colors = ["#66e4ee", "#ffbd7d", "#ba9efa", "#8ca3b9", "#7ae2a0"];
const names = [
  "Компактные",
  "Неправильные",
  "Пластинки",
  "Столбики",
  "Полые столбики",
  "Розетки",
  "Сростки",
  "Агрегаты",
];
const channels = ["Ми ∥", "Рэлея ∥", "Поперечный"];
const modes = {
  auto: "Шаг 0,015° · 12 азимутов",
  flat: "Постоянное при 180°",
  coarse: "Шаг 0,03° · 12 азимутов",
  half_phi: "Шаг 0,015° · 6 азимутов",
};
let catalog,
  experiment,
  active,
  sourceId,
  serial = 0;
let probe;
let panel, fields, forecast;
const groups = {
  primary: [
    ["case", "Пролёт", { verify6: "VERIFY6  ·  14 янв 2025", verify2: "VERIFY2  ·  7 ноя 2024" }],
    ["duration_s", "Время, с", 0, 3600, 1],
    ["frames", "Снимки", 1, 101, 1],
    [
      "engine",
      "Расчёт рассеяния",
      { scice: "ScIce  ·  изотропные таблицы", mbs: "MBS-fast  ·  трассировка" },
    ],
  ],
  population: [
    ["concentration_l", "Концентрация на высоте полёта, л⁻¹", 0.000001, 10000],
    ["selection", "Отбор профилей", { all: "Все пригодные", converged: "Только сошедшиеся" }],
    [
      "vertical",
      "Профиль концентрации",
      { moments: "Ледность и экстинкция", iwc: "Только ледность", constant: "Одинаковое число" },
    ],
    ["calibrate", "Согласовать размеры с IWC", true],
    ["mass_source", "Ледность для калибровки", { acm: "Спутник · ACM-CAP", oap: "Самолёт · OAP" }],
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
    ["rhi_pct", "RHᵢ, %", 0, 180],
    ["delta_t_k", "ΔT, К", -3, 3, "any"],
    ["uniform", "Однородный начальный слой", true],
  ],
  growth: [
    [
      "growth",
      "Рост кристаллов",
      {
        facets: "По граням · две группы",
        mesh: "Диффузия на сетке кристалла",
        similar: "Самоподобный",
        off: "Без роста и сублимации",
      },
    ],
    ["basal", "Торцы · m", [1, 3, 15]],
    ["prism", "Боковые · m", [1, 3, 15]],
  ],
  transport: [
    [
      "boundary",
      "Границы",
      { open: "Приток и вынос", outflow: "Только вынос льда", closed: "Замкнутый слой" },
    ],
    ["wind_m_s", "Вертикальный ветер, м/с", -3, 3],
    ["settling", "Гравитационное оседание", true],
    ["mixing_m2_s", "Смешение Kz, м²/с", 0, 30, "any"],
  ],
  formation: [
    ["nucleation_m3_s", "Новые кристаллы, м⁻³ с⁻¹", 0, 1e4, "any"],
    ["threshold_pct", "Порог RHᵢ, %", 100, 195, "any"],
  ],
  collision: [["collision_efficiency", "Эффективность слипания, 0–1", 0, 1, "any"]],
  shapes: [
    ["varied", "Варьировать форму и сборку", true],
    ["roughness_deg", "Рельеф, °", 0, 5, "any"],
    ["aligned", "Доля пластинок", 0, 1, "any"],
    ["sigma_deg", "Наклон σ, °", 0.05, 5, "any"],
    ["depth", "Глубина", [4, 6, 8, 10, 12]],
    ["workers", "Процессы MBS-fast", 1, 16, 1],
    ["angular", "Угловая сетка 178,8–180°", true],
  ],
  beam: [
    ["tilt_deg", "Отклонение, °", 0, 10, "any"],
    ["divergence_urad", "Пучок, мкрад", 5, 200, "any"],
    ["fov_urad", "Приём, мкрад", 1, 500, "any"],
    ["energy_mj", "Энергия, мДж", 0.1, 250, "any"],
    ["pulse_ns", "Импульс, нс", 0, 200, "any"],
    ["gate_m", "Интервал, м", 5, 500, "any"],
  ],
  scattering: [
    ["orders", "Порядки", 1, 64, 1],
    [
      "path_samples",
      "Высоты рассеяния",
      {
        0: "По средним моментам · быстро",
        256: "256 путей · Соболь",
        1024: "1024 пути · Соболь",
        4096: "4096 путей · Соболь",
      },
    ],
    ["cone_mode", "Сечение при развороте", modes],
    ["forward_flip", "Обмен ∥ ↔ ⊥", 0, 0.5, "any"],
  ],
  atmosphere: [
    ["halo_um", "Радиус льда сверху, мкм", 1, 2000],
    ["above_tau", "τ льда сверху", 0, 30],
    ["extra_tau", "Добавка τ", 0, 30, "any"],
    ["molecular", "Молекулярное рассеяние", true],
    ["cabannes", "Только линия Кабанна при возврате", true],
    ["ray_delta", "δ молекул", 0, 1, "any"],
  ],
  detector: [
    ["shots", "Импульсы", 1, 100000, 1],
    ["noise_seed", "Номер шума", 0, 2147483647, 1],
    ["mie_to_ray", "Ми → Рэлея", 0, 1, "any"],
    ["ray_to_mie", "Рэлея → Ми", 0, 1, "any"],
    ["background", "Фон, e⁻", 0, 1e6, "any"],
    ["dark", "Тёмный ток, e⁻", 0, 1e6, "any"],
    ["read_rms", "Чтение σ, e⁻", 0, 1e6, "any"],
  ],
  numerics: [
    ["count", "Групп на слой", 16, 32768, 1],
    ["seed", "Номер выборки", 0, 2147483647, 1],
    ["cells", "Число слоёв", 1, 41, 1],
    ["dz_m", "Толщина, м", 2, 200, "any"],
    ["dt_s", "Шаг, с", 0.05, 30, "any"],
  ],
};

function buildForm() {
  panel = createPanel("column", groups, catalog.defaults);
  fields = panel.fields;
  forecast = profilePreview(
    "column",
    fields,
    (values) => {
      const auto = fields.get("rhi_pct").auto;
      $("airHint").classList.toggle("fieldWarning", !!values.air_error);
      $("airHint").textContent =
        values.air_error ||
        (auto ? "В поле показана RHᵢ на высоте полёта до ΔT." : "Исходная RHᵢ одинакова на всех высотах.") +
          " После ΔT в колонке " +
          fmt(values.initial_min_pct, 3) +
          (values.initial_max_pct - values.initial_min_pct > 0.0005
            ? "–" + fmt(values.initial_max_pct, 3)
            : "") +
          " %.";
    },
    () => {
      $("airHint").textContent = "Проверьте сетку. Общая толщина колонки не должна превышать 900 м.";
    },
  );
}
function fill(s) {
  panel.forgetPreset();
  for (const [key, field] of fields) {
    const group = field.group;
    const data = group ? s[group] : s;
    field.write(key in data ? data[key] : catalog.defaults[group]?.[key]);
  }
  sync();
}
const input = (k) => fields.get(k).control;
function canReplay(s) {
  if (!sourceId || !experiment) return false;
  const saved = experiment.settings;
  return (
    s.frames === saved.frames &&
    ["column", "optics"].every((group) =>
      Object.keys(s[group]).every(
        (key) => s[group][key] === (key in saved[group] ? saved[group][key] : catalog.defaults[group][key]),
      ),
    )
  );
}
function sync() {
  const mbs = input("engine").value === "mbs";
  const native = catalog.native;
  const block = (k, why, forced) => fields.get(k).disable(why, forced);
  const enableMbs = "Выберите MBS-fast в поле «Расчёт рассеяния».";
  for (const name of ["varied", "roughness_deg", "aligned", "sigma_deg", "depth", "workers"])
    block(name, !mbs && enableMbs);
  block(
    "angular",
    !mbs
      ? enableMbs
      : Number(input("aligned").value) > 0 &&
          "Для угловой сетки установите долю ориентированных пластинок 0.",
  );
  block(
    "cone_mode",
    (input("angular").disabled || !input("angular").checked) &&
      "Включите угловую сетку MBS-fast со случайными ориентациями.",
  );
  block("path_samples", Number(input("orders").value) <= 1 && "Укажите не менее двух порядков рассеяния.");
  for (const k of ["cabannes", "ray_delta"])
    block(k, !input("molecular").checked && "Включите молекулярное рассеяние.");
  const mesh = input("growth").value === "mesh";
  block("mass_source", !input("calibrate").checked && "Включите согласование размеров с ледностью.", "acm");
  block("vertical", input("uniform").checked && "Снимите отметку «Однородный начальный слой».");
  $("numberHint").textContent =
    (input("calibrate").checked
      ? "При изменении концентрации сохраняется заданная начальная ледность. Удвоение концентрации уменьшает диаметры на 20,6 %."
      : "При изменении концентрации начальные размеры сохраняются. Удвоение концентрации удваивает начальную ледность.") +
    " Число групп влияет на точность расчёта.";
  for (const name of ["basal", "prism"])
    block(
      name,
      !mesh && input("growth").value !== "facets" && "Выберите рост по граням или по треугольникам.",
    );
  block(
    "threshold_pct",
    Number(input("nucleation_m3_s").value) === 0 && "Задайте ненулевую скорость появления новых кристаллов.",
  );
  block(
    "collision_efficiency",
    !input("settling").checked &&
      "Включите оседание. В колонке встречи обусловлены разностью скоростей падения.",
    0,
  );
  block(
    "wind_m_s",
    input("boundary").value === "closed" && "В замкнутом слое ветер равен нулю. Выберите открытые границы.",
    null,
  );
  panel.filter();
  const thickness = Number(input("cells").value) * Number(input("dz_m").value);
  const invalid = thickness > 900;
  input("dz_m").setCustomValidity(invalid ? "Суммарная толщина колонки должна быть не больше 900 м." : "");
  $("gridHint").textContent = invalid
    ? "Суммарная толщина больше 900 м. Уменьшите число слоёв или их толщину."
    : "Общая толщина колонки " + fmt(thickness) + " м.";
  $("gridHint").classList.toggle("fieldWarning", invalid);
  input("ray_to_mie").setCustomValidity(
    Number(input("mie_to_ray").value) + Number(input("ray_to_mie").value) >= 1
      ? "Сумма долей смешения должна быть меньше 1."
      : "",
  );
  forecast();
  $("engineNote").textContent = mbs
    ? native
      ? "Трассировка каждой изменившейся сетки. Расчёт может занять несколько минут."
      : "На этом сервере доступен просмотр готового опыта MBS-fast. Для нового расчёта выберите ScIce."
    : "Быстрый расчёт с пересчётом коэффициентов по текущей площади частиц.";
  const replay = canReplay(payload());
  if (mesh && (!mbs || native))
    $("engineNote").textContent =
      "Поток пара решается на каждом треугольнике каждой частицы. Для быстрой пробы задайте 16 частиц и 10 секунд.";
  if (replay)
    $("engineNote").textContent =
      "Облако и рассеяние уже рассчитаны. Можно менять настройки приёмника и переноса света без повторной трассировки.";
  $("run").textContent = replay ? "Пересчитать сигнал" : "Рассчитать";
  $("run").disabled = mbs && !native && !replay;
  $("example").hidden = !catalog.examples.includes(input("case").value);
  $("angularExample").hidden = !catalog.angular_examples.includes(input("case").value);
  $("meshExample").hidden = !catalog.mesh_examples.includes(input("case").value);
}
function payload() {
  const data = structuredClone(catalog.defaults);
  for (const [key, field] of fields) {
    if (field.control.disabled && key !== "vertical") continue;
    (field.group ? data[field.group] : data)[key] = field.read();
  }
  return data;
}

function status(message, error = false) {
  $("status").textContent = message;
  $("status").classList.toggle("error", error);
}
async function request(path, data) {
  const res = await fetch(
    "/api/evolution" + path,
    data === undefined
      ? {}
      : {
          method: "POST",
          headers: { "X-Cirrus-Action": "evolution", "Content-Type": "application/json" },
          body: JSON.stringify(data),
        },
  );
  const result = await res.json().catch(() => ({ message: "Сервер не вернул данные расчёта." }));
  if (!res.ok) throw Error(result.message || "Сбой сервера");
  return result;
}
function busy(value) {
  $("inputs").disabled = value;
  $("reset").disabled = value;
  $("run").hidden = value;
  $("cancel").hidden = !value;
  $("progress").hidden = !value;
  $("progress").value = 0;
}
async function compute(preset = false) {
  const token = ++serial;
  const settings = payload();
  busy(true);
  $("cancel").disabled = true;
  status(preset ? "Читаю готовый расчёт…" : "Подготовка профилей…");
  try {
    const replay = !preset && canReplay(settings);
    let job = preset
      ? await request("/example-" + settings.column.case + (typeof preset === "string" ? "-" + preset : ""))
      : await request(replay ? "/replay/" + sourceId : "", settings);
    active = job.id;
    while (job.state === "running" && token === serial) {
      $("progress").value = job.fraction;
      $("cancel").disabled = false;
      status((job.message || "Расчёт") + " · " + fmt(job.fraction * 100, 1) + " %");
      await new Promise((resolve) => setTimeout(resolve, job.message.startsWith("MBS") ? 850 : 230));
      job = await request("/" + active);
    }
    if (token !== serial) return;
    if (job.state === "cancelled") {
      status("Расчёт остановлен. Сохранён предыдущий результат.");
      return;
    }
    if (job.state !== "done") throw Error(job.message || "Ошибка расчёта");
    experiment = job.result;
    sourceId = job.id;
    if (preset) fill(experiment.settings);
    $("download").href = "/api/evolution/" + job.id + ".zip";
    $("download").removeAttribute("aria-disabled");
    const {
      frames,
      settings: { column: c, optics: o },
    } = experiment;
    $("time").max = frames.length - 1;
    $("time").value = frames.length - 1;
    $("time").disabled = frames.length < 2;
    $("axis").disabled = frames.length < 2;
    if (frames.length < 2) $("axis").value = "height";
    for (const opt of $("property").options) {
      opt.disabled = !(opt.value in frames[0] || opt.value in (frames[0].layer_budget || {}));
      if (opt.selected && opt.disabled) $("property").value = "iwc_mg_m3";
    }
    $("ticks").replaceChildren();
    frames.forEach((f, i) => {
      if (i !== frames.length - 1 && i % Math.ceil(frames.length / 5) !== 0) return;
      const btn = document.createElement("button");
      btn.textContent = fmt(f.time_s, 1) + " с";
      btn.onclick = () => {
        $("time").value = i;
        render();
      };
      $("ticks").appendChild(btn);
    });
    const z = frames[0].z_m;
    $("height").replaceChildren();
    for (let i = z.length - 1; i >= 0; i--) $("height").add(new Option(fmt(z[i], 1) + " м", i));
    const requested = experiment.observations.altitude_m + (probe?.offset ?? 0);
    const startLevel = closest(z, requested);
    $("height").value = startLevel;
    $("fromProbe").hidden = !probe;
    if (probe) {
      $("time").value = 0;
      $("property").value = "n_m3";
      if (Math.abs(z[startLevel] - requested) > 0.00001) {
        probe.messages.push(
          "Ближайший уровень колонки расположен на " +
            fmt(z[startLevel], 1) +
            " м. Высота пробы " +
            fmt(requested, 1) +
            " м.",
        );
      }
      $("fromProbe").textContent = probe.messages.join(" ");
      probe = null;
    }
    $("badge").textContent =
      c.case.toUpperCase() +
      " · " +
      (o.engine === "mbs" ? (o.angular ? "MBS-fast · углы" : "MBS-fast") : "ScIce") +
      (c.growth === "mesh" ? " · рост по сетке" : "") +
      (preset ? " · архив" : replay ? " · пересчёт" : "");
    $("report").hidden = false;
    // The following diagnostics refer to the flight or archived controls.
    // They never depend on the current time, height or plot selection.
    renderHumidity(experiment.spread);
    renderShapeStudy(c.case);
    renderNumberStudy(c.case);
    renderMassStudy(c.case, experiment.spread);
    renderProfileCheck(c.case);
    renderResolution(c.case);
    renderColumnChecks(c.case);
    render();
    status(
      (preset ? "Готовый опыт" : replay ? "Сигнал пересчитан" : "Расчёт завершён") +
        " · слоёв " +
        fmt(c.cells, 0) +
        " · групп на слой " +
        fmt(c.count, 0) +
        " · снимков " +
        frames.length,
    );
  } catch (e) {
    status(e.message, true);
  } finally {
    if (token === serial) {
      active = null;
      busy(false);
      sync();
    }
  }
}
const properties = {
  rhi_pct: ["Влажность над льдом, %", 1, 2],
  iwc_mg_m3: ["Ледность, мг/м³", 1, 3],
  phase_mg_m3: ["Фазовый переход, мг/м³", 1, 4],
  advected_ice_mg_m3: ["Перенос льда, мг/м³", 1, 4],
  phase_heating_k: ["Нагрев при фазовом переходе, К", 1, 5],
  n_m3: ["Концентрация, л⁻¹", 0.001, 2],
  poisson_neighbor_mm: ["Ближайший сосед · оценка Пуассона, мм", 1, 2],
  t_k: ["Температура, °C", 1, 2],
  d_mean_um: ["Средний размер, мкм", 1, 2],
  alpha_km_inv: ["Экстинкция, км⁻¹", 1, 3],
  beta_km_inv_sr_inv: ["Обратное рассеяние, Мм⁻¹ ср⁻¹", 1000, 3],
  s_sr: ["Лидарное отношение, ср", 1, 2],
  delta: ["Деполяризация, %", 100, 2],
};
const nameUnits = {
  photons: "Фотоны на апертуре за импульс",
  mean_e: "Ожидаемый отсчёт, e⁻",
  draw_e: "Отсчёт с шумом, e⁻",
  snr: "Отношение сигнала к шуму",
  corrected_photons: "Оценка фотонов за импульс",
  corrected_sd_photons: "Шум σ, фотонов за импульс",
  mie: "Ми, Мм⁻¹ ср⁻¹",
  ray: "Рэлея, Мм⁻¹ ср⁻¹",
};

function plot(id, levels, series, axis, at, digits, history = false) {
  const box = $(id);
  const W = 448,
    H = 281,
    L = 62,
    R = 25,
    T = 23,
    B = 49;
  const values = series.flatMap((s) => s.values).filter(Number.isFinite);
  if (!values.length) {
    box.textContent = "В выбранных слоях нет сигнала.";
    return;
  }
  let lo = Math.min(...values),
    hi = Math.max(...values);
  const pad = lo === hi ? Math.max(0.05 * Math.abs(lo), 0.1) : 0.08 * (hi - lo);
  const step = Math.max((hi - lo + 2 * pad) / 4, 1e-10);
  const precision = Math.min(7, Math.max(0, 1 - Math.floor(Math.log10(step))));
  lo -= pad;
  hi += pad;
  if (lo > 0 && lo < hi * 0.1) lo = 0;
  let z0 = levels[0],
    z1 = levels.at(-1);
  if (z0 === z1) {
    z0 -= 50;
    z1 += 50;
  }
  const x = (v) => L + (history ? (v - z0) / (z1 - z0) : (v - lo) / (hi - lo)) * (W - L - R);
  const y = (v) => H - B - (history ? (v - lo) / (hi - lo) : (v - z0) / (z1 - z0)) * (H - B - T);
  const coords = (v, i) => (history ? [x(levels[i]), y(v)] : [x(v), y(levels[i])]);
  let markup =
    '<div class="legend">' +
    series.map((s) => '<span><i style="background:' + s.color + '"></i>' + s.name + "</span>").join("") +
    "</div>";
  markup +=
    '<svg viewBox="0 0 ' +
    W +
    " " +
    H +
    '" role="img" aria-label="' +
    axis +
    (history ? " по времени" : " по высоте") +
    '">';
  markup +=
    '<text x="' +
    (history ? L : L - 12) +
    '" y="12" text-anchor="' +
    (history ? "start" : "end") +
    '">' +
    (history ? axis : "км") +
    "</text>";
  const grid = (value, label, vertical, highlight = false) => {
    if (vertical) {
      const px = x(value);
      markup +=
        '<line x1="' + px + '" x2="' + px + '" y1="' + T + '" y2="' + (H - B) + '" stroke="#233548"/>';
      markup += '<text x="' + px + '" y="' + (H - B + 19) + '" text-anchor="middle">' + label + "</text>";
    } else {
      const py = y(value);
      markup +=
        '<line x1="' +
        L +
        '" x2="' +
        (W - R) +
        '" y1="' +
        py +
        '" y2="' +
        py +
        '" stroke="' +
        (highlight ? "#558397" : "#2d4053") +
        '"/>';
      markup += '<text x="' + (L - 9) + '" y="' + (py + 4) + '" text-anchor="end">' + label + "</text>";
    }
  };
  if (history)
    markup +=
      '<rect x="' +
      (x(levels[at]) - 7) +
      '" y="' +
      T +
      '" width="14" height="' +
      (H - T - B) +
      '" rx="4" fill="#213a4d"/>';
  else
    markup +=
      '<rect x="' +
      L +
      '" y="' +
      (y(levels[at]) - 7) +
      '" width="' +
      (W - L - R) +
      '" height="14" rx="4" fill="#213a4d"/>';
  for (let i = 0; i < 5; i++) {
    const v = lo + (i * (hi - lo)) / 4;
    const label = precision > 5 ? v.toExponential(1) : fmt(v, precision);
    grid(v, label, !history);
  }
  const stride = Math.ceil((levels.length - 1) / (history ? 5 : 6)) || 1;
  for (let i = 0; i < levels.length; i++) {
    if (i % stride !== 0 && i !== levels.length - 1) continue;
    if (i !== levels.length - 1 && levels.length - 1 - i < stride * 0.6) continue;
    grid(levels[i], history ? fmt(levels[i], 2) : fmt(levels[i] / 1000, 3), history, i === at);
  }
  markup +=
    '<text x="' +
    (L + W - R) / 2 +
    '" y="' +
    (H - 2) +
    '" text-anchor="middle">' +
    (history ? "Время, с" : axis) +
    "</text>";
  for (const s of series) {
    let d = "",
      pen = false;
    s.values.forEach((v, i) => {
      if (!Number.isFinite(v)) {
        pen = false;
        return;
      }
      d += (pen ? " L" : " M") + coords(v, i).join(" ");
      pen = true;
    });
    markup +=
      '<path d="' +
      d +
      '" stroke="' +
      s.color +
      '" stroke-width="2.4" fill="none" stroke-linejoin="round"' +
      (s.dash ? ' stroke-dasharray="6 4"' : "") +
      "/>";
    s.values.forEach((v, i) => {
      if (!Number.isFinite(v)) return;
      const [cx, cy] = coords(v, i);
      markup +=
        '<circle data-index="' +
        i +
        '" cx="' +
        cx +
        '" cy="' +
        cy +
        '" r="' +
        (i === at ? 5.2 : levels.length > 40 ? 2.3 : 3.3) +
        '" fill="' +
        s.color +
        '"><title>' +
        s.name +
        " · " +
        fmt(levels[i], 2) +
        (history ? " с · " : " м · ") +
        fmt(v, digits) +
        "</title></circle>";
    });
  }
  box.innerHTML = markup + "</svg>";
  box.querySelectorAll("circle").forEach(
    (dot) =>
      (dot.onclick = () => {
        if (history) $("time").value = dot.dataset.index;
        else $("height").value = closest(experiment.frames[0].z_m, levels[+dot.dataset.index]);
        render();
      }),
  );
}

function stat(name, value, unit, start, digits = 2) {
  let change = value == null || start == null ? "—" : signed(value - start, digits);
  const cls = value == null || start == null ? "" : value > start ? "up" : value < start ? "down" : "";
  return (
    '<div class="stat"><div>' +
    name +
    '</div><div class="value"><b>' +
    fmt(value, digits) +
    "</b><small>" +
    unit +
    '</small></div><div class="diff ' +
    cls +
    '">' +
    change +
    " с начала</div></div>"
  );
}
const row = (text, value) => '<div class="line"><span>' + text + "</span><b>" + value + "</b></div>";
const inspect = crystalInspector({ request, names, row, fmt, signed });
function table(id, head, rows) {
  $(id).innerHTML =
    "<thead><tr>" +
    head.map((v) => "<th>" + v + "</th>").join("") +
    "</tr></thead><tbody>" +
    rows.map((a) => "<tr>" + a.map((v) => "<td>" + v + "</td>").join("") + "</tr>").join("") +
    "</tbody>";
}

function plotProfiles(f, start, i, j) {
  const k = $("property").value,
    [axis, scale, digits] = properties[k];
  const history = $("axis").value === "time";
  const frames = experiment.frames,
    times = frames.map((v) => v.time_s);
  const index = Number($("time").value);
  $("cloudTitle").textContent = history ? "Облако на высоте" : "Профиль облака";
  const convert = (arr) => arr.map((x) => (x == null ? null : scale * x - (k === "t_k" ? 273.15 : 0)));
  const values = (frame) => frame[k] || frame.layer_budget[k];
  const series = [];
  if (start !== f && !history)
    series.push({ name: "В начале", values: convert(values(start)), color: colors[3], dash: true });
  if (f["ref_" + k])
    series.push({
      name: "ACM-CAP",
      values: convert(history ? times.map(() => f["ref_" + k][i]) : f["ref_" + k]),
      color: colors[1],
      dash: true,
    });
  if (k === "rhi_pct")
    series.push({
      name: "Насыщение",
      values: (history ? times : f.z_m).map(() => 100),
      color: colors[1],
      dash: true,
    });
  series.push({
    name: "Модель",
    values: convert(history ? frames.map((frame) => values(frame)[i]) : values(f)),
    color: colors[0],
  });
  plot("cloudPlot", history ? times : f.z_m, series, axis, history ? index : i, digits, history);
  const s = experiment.settings.column;
  const mode = {
    xmet: "X-MET",
    faam_q: "FAAM с qᵥ X-MET",
    faam_e: "FAAM с e X-MET",
    legacy: "FAAM с RHᵢ X-MET",
  }[s.source];
  $("cloudNote").textContent =
    mode +
    " · " +
    fmt(f.t_k[i] - 273.15, 2) +
    " °C · " +
    fmt(f.p_pa[i] / 100, 1) +
    " гПа · " +
    fmt(f.n_m3[i] / 1000, 2) +
    " л⁻¹. Средняя скорость оседания " +
    fmt(f.fall_m_s[i], 3) +
    " м/с." +
    (f.poisson_neighbor_mm?.[i] != null
      ? " При случайном размещении среднее расстояние до соседа " + fmt(f.poisson_neighbor_mm[i], 2) + " мм."
      : "");
  $("openParcel").href = profileLink(s, "column", f.z_m[i] - experiment.observations.altitude_m);
  const key = $("channel").value,
    rx = f.receiver;
  const compare = ["mie", "ray"].includes(key);
  const spec = key === "mie" ? 0 : 1;
  const get = (name, idx) =>
    history ? frames.map((frame) => frame.receiver[name][j][idx]) : rx[name].map((row) => row[idx]);
  const profile = compare
    ? [
        {
          name: "Наблюдения",
          values: get("observed_mie_ray_m_inv_sr_inv", spec).map((v) => v * 1e6),
          color: colors[1],
          dash: true,
        },
        {
          name: "Модель",
          values: get("apparent_total_m_inv_sr_inv", spec).map((v) => v * 1e6),
          color: colors[0],
        },
      ]
    : channels.map((name, n) => ({ name, values: get(key, n), color: colors[n] }));
  if (compare && rx.acm_forward_mie_ray_m_inv_sr_inv)
    profile.splice(1, 0, {
      name: "ACM-CAP",
      values: get("acm_forward_mie_ray_m_inv_sr_inv", spec).map((v) => v * 1e6),
      color: colors[2],
      dash: true,
    });
  plot("signalPlot", history ? times : rx.levels_m, profile, nameUnits[key], history ? index : j, 3, history);
  $("rxNote").textContent =
    "Поле зрения охватывает " +
    fmt(100 * rx.fraction_in_fov, 2) +
    " % энергии. " +
    (experiment.settings.receiver.orders > 1
      ? "Доля многократного рассеяния в расчёте " + fmt(100 * rx.multiple_share, 2) + " %."
      : "Учтено только однократное рассеяние.") +
    (rx.path_samples
      ? " Для каждого порядка учтено " + fmt(rx.path_samples, 0) + " путей с разными высотами рассеяния."
      : experiment.settings.receiver.orders > 1
        ? " Высоты рассеяния учтены по средним моментам."
        : "") +
    (rx.max_order_tail_probability > 0.001 && experiment.settings.receiver.orders > 1
      ? " Проверьте сходимость по порядкам."
      : "") +
    (rx.cone_intervals && experiment.settings.receiver.orders > 1
      ? " Угловая сетка. " +
        modes[rx.cone_mode] +
        "." +
        (rx.max_cone_tail_probability > 0.001
          ? " Вне сетки до " + fmt(100 * rx.max_cone_tail_probability, 2) + " % путей до отбора полем зрения."
          : "")
      : experiment.settings.receiver.orders > 1
        ? " Сечение при развороте принято постоянным."
        : "");
}

function render() {
  if (!experiment) return;
  const f = experiment.frames[+$("time").value],
    start = experiment.frames[0],
    rx = f.receiver;
  const i = +$("height").value,
    j = closest(rx.levels_m, f.z_m[i]);
  $("openForms").dataset.flight = experiment.settings.column.case;
  $("openForms").href = "/forms?case=" + experiment.settings.column.case;
  inspect(sourceId, +$("time").value, i, experiment.settings.column.growth);
  const sum = (a) => a.reduce((x, y) => x + y, 0);
  $("seconds").textContent = fmt(f.time_s, 1) + " с";
  $("stats").innerHTML =
    stat("Влажность над льдом", f.rhi_pct[i], "%", start.rhi_pct[i]) +
    stat("Ледность", f.iwc_mg_m3[i], "мг/м³", start.iwc_mg_m3[i], 3) +
    stat("Лидарное отношение", f.s_sr[i], "ср", start.s_sr[i]) +
    stat("Фотоны за импульс", sum(rx.photons[j]), "шт.", sum(start.receiver.photons[j]));
  if (start.time_s !== 0) document.querySelectorAll(".diff").forEach((v) => (v.hidden = true));
  plotProfiles(f, start, i, j);
  const b = f.balance;
  const mass = (v) => fmt(v * 1e6, 3) + " мг/м²";
  const delta = (v) => signed(v * 1e6, 3) + " мг/м²";
  $("budget").innerHTML =
    row("Поступило льда", mass(b.ice_in_kg_m2)) +
    row("Ушло льда", mass(b.ice_out_kg_m2)) +
    row("Поступление пара за вычетом выноса", delta(b.vapor_net_kg_m2)) +
    row("Лёд за счёт фазового перехода", delta(b.deposited_kg_m2)) +
    row("Изменение общей массы воды", delta(b.water_kg_m2 - b.initial_water_kg_m2)) +
    row("Невязка", b.water_residual_kg_m2.toExponential(2) + " кг/м²");
  $("conservation").textContent =
    "За весь столб от начала опыта. Возникло " +
    fmt(b.activated_m2, 1) +
    " кристаллов на м², произошло " +
    fmt(b.collisions_m2, 1) +
    " столкновений на м².";
  const layer = f.layer_budget;
  $("localBudget").hidden = !layer?.phase_mg_m3;
  if (!$("localBudget").hidden) {
    const term = (name, v, change = false) =>
      "<div>" +
      name +
      '<b class="' +
      (change && v !== 0 ? (v > 0 ? "up" : "down") : "") +
      '">' +
      (change ? signed(v, 4) : fmt(v, 4)) +
      "</b></div>";
    $("budgetHeight").textContent = fmt(f.z_m[i], 1) + " м · мг/м³";
    $("iceTerms").innerHTML =
      term("В начале", layer.initial_ice_mg_m3[i]) +
      term("Рост и сублимация", layer.phase_mg_m3[i], true) +
      term("Перенос и оседание", layer.advected_ice_mg_m3[i], true) +
      term("В конце интервала", f.iwc_mg_m3[i]);
    $("budgetNote").textContent =
      "Слагаемые суммируются с начала опыта на фиксированной высоте. Вклад фазового перехода в температуру " +
      signed(layer.phase_heating_k[i], 5) +
      " К. Невязка массы льда " +
      layer.ice_residual_kg_m3[i].toExponential(2) +
      " кг/м³." +
      (b.max_limited_area_fraction != null
        ? " Наибольшая доля площади кристалла с ограничением обратного потока " +
          fmt(100 * b.max_limited_area_fraction, 3) +
          " % за весь расчёт до этого момента."
        : "");
  }
  const opticalBudget = experiment.optical_budget?.[+$("time").value];
  $("opticalBudget").hidden = !opticalBudget;
  if (opticalBudget) {
    const change = (label, key, scale) => {
      const before = start[key][i] * scale,
        after = f[key][i] * scale;
      return [
        label,
        fmt(before, 5),
        signed(opticalBudget["number_" + key][i] * scale, 5),
        signed(opticalBudget["section_" + key][i] * scale, 5),
        fmt(after, 5),
        before > 0 ? signed(100 * (after / before - 1), 2) + " %" : "—",
      ];
    };
    table(
      "opticalTerms",
      ["Параметр", "В начале", "Из-за концентрации", "Из-за сечения", "Сейчас", "Изменение"],
      [change("α, км⁻¹", "alpha_km_inv", 1), change("β, Мм⁻¹ ср⁻¹", "beta_km_inv_sr_inv", 1000)],
    );
  }
  const bars = f.beta_by_kind_km_inv_sr_inv[i]
    .map((v, n) => [names[n], (100 * v) / (f.beta_km_inv_sr_inv[i] || 1)])
    .sort((a, b) => b[1] - a[1]);
  $("habits").innerHTML = bars
    .map(
      ([name, p]) =>
        '<div class="barRow"><span>' +
        name +
        '</span><div class="track"><i style="width:' +
        p +
        '%"></i></div><b>' +
        fmt(p, 1) +
        " %</b></div>",
    )
    .join("");
  const q = f.optical.layers?.[i];
  $("sampling").textContent = q
    ? "MBS-fast · " +
      q.count +
      " сеток. Оценка относительной ошибки выборки " +
      (q.rse_estimate == null ? "—" : fmt(100 * q.rse_estimate, 1) + " %") +
      ". Максимальный вклад одной частицы " +
      (q.largest_share == null ? "—" : fmt(100 * q.largest_share, 2) + " %") +
      "."
    : "ScIce · сечения сложных форм приближены таблицами неправильных кристаллов." +
      (f.optical.outside_table_m3[i] > 0.0001
        ? " Вне сетки размеров " +
          fmt(f.optical.outside_table_m3[i], 2) +
          " м⁻³. Использованы граничные коэффициенты."
        : "");
  $("flight").textContent = experiment.observations.profiles + " профилей · " + fmt(f.z_m[i], 1) + " м";
  const spread = experiment.spread;
  const interval = (key, z, d) => {
    if (!spread) return "—";
    const h = z - experiment.observations.altitude_m;
    const levels = spread.level_m;
    const hi = levels.findIndex((v) => v >= h);
    if (hi < 0 || h < levels[0]) return "—";
    const lo = Math.max(0, hi - 1);
    const u = hi === lo ? 0 : (h - levels[lo]) / (levels[hi] - levels[lo]);
    return ["p25", "p75"]
      .map((q) => {
        const a = spread.properties[key][q];
        return fmt((1 - u) * a[lo] + u * a[hi], d);
      })
      .join(" … ");
  };
  const compare = (name, model, ref, key, d = 3, z = f.z_m[i], channel = null) => [
    name,
    fmt(model, d),
    channel === null ? fmt(ref, d) : fmt(rx.acm_forward_mie_ray_m_inv_sr_inv?.[j][channel] * 1e6, d),
    channel === null ? "—" : fmt(ref, d),
    interval(key, z, d),
    !ref || model == null ? "—" : signed(100 * (model / ref - 1), 1) + " %",
  ];
  table(
    "compare",
    ["Показатель", "Модель", "ACM-CAP", "ATLID", "25–75 % записей", "Разность"],
    [
      compare("Ледность, мг/м³", f.iwc_mg_m3[i], f.ref_iwc_mg_m3[i], "iwc_mg_m3"),
      compare("α, км⁻¹", f.alpha_km_inv[i], f.ref_alpha_km_inv[i], "alpha_km_inv", 4),
      compare(
        "β, Мм⁻¹ ср⁻¹",
        1000 * f.beta_km_inv_sr_inv[i],
        1000 * f.ref_beta_km_inv_sr_inv[i],
        "beta_Mm_inv_sr_inv",
      ),
      compare("S, ср", f.s_sr[i], f.ref_s_sr[i], "s_sr", 2),
      ...["Ми", "Рэлея"].map((k, l) =>
        compare(
          "Ослабленный сигнал " + k + ", Мм⁻¹ ср⁻¹",
          rx.apparent_total_m_inv_sr_inv[j][l] * 1e6,
          rx.observed_mie_ray_m_inv_sr_inv[j][l] * 1e6,
          (l === 0 ? "mie" : "ray") + "_Mm_inv_sr_inv",
          3,
          rx.levels_m[j],
          l,
        ),
      ),
    ],
  );
  $("check").textContent =
    "Для первых четырёх строк разность и квартили рассчитаны по восстановлению ACM-CAP. Для двух сигналов они относятся к измерениям ATLID. В этих строках ACM-CAP показывает свой расчёт ослабленного сигнала. Для S приведены отношение средних и квартили отдельных отношений. Наблюдения фиксированы во времени." +
    (spread?.assimilated_profiles
      ? " При восстановлении ACM-CAP использованы данные Ми в " +
        spread.assimilated_profiles.mie +
        " профилях, Рэлея в " +
        spread.assimilated_profiles.rayleigh +
        ". Эти сравнения зависимы."
      : "") +
    (experiment.settings.column.calibrate
      ? " Размеры согласованы с ледностью по " +
        (experiment.settings.column.mass_source === "oap" ? "самолётному зонду OAP" : "ACM-CAP") +
        "."
      : "") +
    (experiment.settings.column.vertical === "moments" && !experiment.settings.column.uniform
      ? " Для начального профиля использованы относительные изменения ледности и экстинкции ACM-CAP."
      : "") +
    (Math.abs(rx.levels_m[j] - f.z_m[i]) > 0.1
      ? " Сигналы показаны для ближайшего окна с центром на " + fmt(rx.levels_m[j], 1) + " м."
      : "") +
    (rx.gate_coverage[j] < 0.99 ? " Внимание, интервал частично выходит за границы расчётного слоя." : "");
  $("gate").textContent = fmt(rx.levels_m[j], 1) + " м · " + experiment.settings.receiver.shots + " имп.";
  table(
    "counts",
    [
      "Канал",
      "Фотоны / имп.",
      "Из них однократные",
      "Сигнал, e⁻",
      "Среднее с фоном, e⁻",
      "С шумом, e⁻",
      "Сигнал / шум",
      "После коррекции, фот. / имп.",
    ],
    channels.map((k, l) => [
      k,
      ...["photons", "single_photons", "signal_e", "mean_e", "draw_e", "snr"].map((t) => fmt(rx[t][j][l])),
      fmt(rx.corrected_photons[j][l]) + " ± " + fmt(rx.corrected_sd_photons[j][l]),
    ]),
  );
  $("rxCheck").textContent =
    "До электроники указано число фотонов на апертуре за один импульс. После оптических потерь и разделения каналов отсчёты суммируются. Последний столбец даёт оценку по шумному отсчёту после вычитания фона и исправления перетекания каналов. Знак ± показывает одно стандартное отклонение шума прибора. Оптическая толщина воздуха над колонкой " +
    fmt(rx.tau_top_air, 3) +
    ", льда " +
    fmt(rx.tau_top_ice, 3) +
    "." +
    (rx.molecular_lidar_ratio_sr != null
      ? " Молекулярное лидарное отношение " + fmt(rx.molecular_lidar_ratio_sr, 3) + " ср."
      : "") +
    (rx.upper_equivalent_radius_um != null
      ? (experiment.settings.receiver.halo_um == null
          ? " Эквивалентный радиус для углового уширения над колонкой "
          : " Постоянный радиус льда над колонкой ") +
        fmt(rx.upper_equivalent_radius_um, 1) +
        " мкм."
      : "");
}

function renderHumidity(spread) {
  $("paired").hidden = !spread;
  if (spread) {
    const source = { xmet: "X-MET", faam_q: "FAAM с qᵥ", faam_e: "FAAM с e" };
    table(
      "humiditySpread",
      ["Источник", "Среднее, %", "Медиана, %", "25–75 % записей", "Ниже насыщения"],
      Object.entries(spread.humidity_pct).map(([k, v]) => [
        source[k],
        fmt(v.mean),
        fmt(v.p50),
        fmt(v.p25) + " … " + fmt(v.p75),
        fmt(v.below_100, 0) + " из " + fmt(spread.records, 0),
      ]),
    );
    $("pairedNote").textContent =
      "Влажность посчитана для каждой пары FAAM и EarthCARE до усреднения. Несколько самолётных записей могут соответствовать одному спутниковому профилю. Основной сценарий X-MET вычисляет влажность по средним температуре, давлению и удельной влажности.";
  }
}

function renderShapeStudy(flight) {
  const rows = catalog.sensitivity.filter((s) => s.case === flight);
  $("validation").hidden = !rows.length;
  $("controlExport").hidden = !rows.length;
  $("comparisonPdf").hidden = !catalog.comparison_pdf;
  const titles = {
    regular: "Базовые формы",
    varied: "Разные формы",
    relief: "Разные формы и рельеф 1°",
    scice: "ScIce",
  };
  const views = (catalog.pointing || []).filter((row) => row.case === flight);
  $("pointingCheck").hidden = views.length < 2;
  if (views.length >= 2) {
    table(
      "pointing",
      ["Ориентация и угол", "α, км⁻¹", "β, Мм⁻¹ ср⁻¹", "β / β изотр.", "δ, %", "S, ср"],
      views.map((v) => [
        v.tilt_deg === null ? "Изотропная" : "Смесь · " + fmt(v.tilt_deg) + "°",
        fmt(v.alpha_km_inv, 4),
        fmt(v.beta_Mm_inv_sr_inv, 3),
        v.tilt_deg === null ? "1" : withError(v.beta_ratio, v.beta_ratio_se, 4),
        withError(100 * v.delta, v.delta_se == null ? null : 100 * v.delta_se),
        withError(v.S_sr, v.S_sr_se),
      ]),
    );
    $("pointingNote").textContent =
      "В смеси " +
      fmt(100 * views[1].aligned_fraction) +
      " % одиночных пластинок размером 100–3000 мкм ориентированы почти горизонтально при σ = 0,5°. Это около " +
      fmt(100 * views[1].aligned_of_all, 3) +
      " % всех частиц. Взяты те же выборки с рельефом до 1°. Показаны коэффициенты льда до ослабления. Доля и наклон пластинок заданы для проверки чувствительности.";
  }
  if (rows.length) {
    table(
      "benchmark",
      ["Сценарий", "Выборки", "α, км⁻¹", "β, Мм⁻¹ ср⁻¹", "δ, %", "S, ср", "S по ACM-CAP, ср"],
      rows.map((s) => [
        titles[s.scenario],
        s.replicates,
        fmt(s.alpha_km_inv, 4),
        fmt(s.beta_km_inv_sr_inv * 1000),
        withError(100 * s.delta, s.delta_batch_se == null ? null : 100 * s.delta_batch_se),
        withError(s.S_sr, s.S_batch_se_sr),
        fmt(s.acm_S_sr),
      ]),
    );
    const camp = rows[0];
    $("benchNote").textContent =
      "Отдельный опыт в начале расчёта на высоте самолёта. Размер выборки " +
      fmt(camp.count, 0) +
      ", глубина трассировки " +
      camp.depth +
      ". " +
      (camp.calibrate ? "Размеры согласованы с ледностью ACM-CAP. " : "") +
      "После знака ± дана стандартная ошибка по независимым выборкам. Деполяризация δ рассчитана для льда до переноса света к приёмнику.";
    table(
      "benchSignals",
      ["Сценарий", "Ми", "Ми ATLID", "Рэлея", "Рэлея ATLID"],
      rows.map((s) => [
        titles[s.scenario],
        ...["mie", "ray"].flatMap((k) => [
          signalEstimate(s, k),
          fmt(s["observed_" + k + "_Mm_inv_sr_inv"], k === "ray" ? 4 : 3),
        ]),
      ]),
    );
  }
}

function renderNumberStudy(flight) {
  const series = catalog.concentration?.[flight];
  $("numberStudy").hidden = !series;
  if (!series) return;
  $("numberSeries").textContent =
    flight.toUpperCase() +
    " · " +
    series.samples +
    " выборки ScIce по 1024 группы в каждом из пяти слоёв. Число, диаметр, ледность и пуассоновская оценка расстояния до соседа даны при 0 с. Сигнал Ми на высоте полёта показан через 120 с в Мм⁻¹ ср⁻¹.";
  const names = {
    moments: "Ледность и экстинкция",
    iwc: "Только ледность",
    constant: "Одинаковое число",
    half: "Та же ледность · ½ N",
    double: "Та же ледность · 2 N",
    raw: "Без калибровки",
    raw_half: "Те же размеры · ½ N",
    raw_double: "Те же размеры · 2 N",
  };
  table(
    "numberSignals",
    ["Сценарий", "N, л⁻¹", "D, мкм", "IWC, мг/м³", "До соседа, мм", "Ми", "Изменение Ми"],
    Object.entries(names).map(([k, label]) => {
      const row = series.rows[k];
      return [
        label,
        fmt(row.n_l_0, 2),
        fmt(row.diameter_um_0, 2),
        fmt(row.iwc_mg_m3_0, 3),
        fmt(row.neighbor_mm_0, 2),
        fmt(row.mie_Mm_inv_sr_inv_120, 3),
        row.change == null ? "База" : signed(row.change, 2) + " %",
      ];
    }),
  );
}

function renderMassStudy(flight, spread) {
  const mass = spread?.aircraft_mass_mg_m3;
  $("massCheck").hidden = !mass;
  if (mass) {
    const labels = {
      acm: "Ледность ACM-CAP",
      oap: "Ледность OAP",
      oap_ge100: "OAP от 100 мкм",
      nevzorov_twc: "Общая вода · Невзоров",
    };
    table(
      "aircraftMass",
      ["На высоте самолёта", "Среднее, мг/м³", "Медиана", "25–75 % записей"],
      Object.entries(labels).map(([k, name]) => [
        name,
        fmt(mass[k].mean, 3),
        fmt(mass[k].p50, 3),
        fmt(mass[k].p25, 3) + " … " + fmt(mass[k].p75, 3),
      ]),
    );
    const c = experiment.settings.column;
    $("massNote").textContent =
      (c.calibrate
        ? "Выбран источник " +
          (c.mass_source === "oap" ? "OAP" : "ACM-CAP") +
          ". Коэффициент масштаба диаметра " +
          fmt(experiment.diameter_scale, 4) +
          ". "
        : "Дополнительная калибровка размера отключена. ") +
      "Оптический зонд OAP даёт также исходный спектр размеров. Прибор Невзорова измеряет всю конденсированную воду." +
      (mass.nevzorov_twc.negative
        ? " Отрицательных отсчётов учтено " + mass.nevzorov_twc.negative + "."
        : "");
    const series = (catalog.mass ?? []).filter((x) => x.case === flight);
    $("massStudy").hidden = !series.length;
    if (series.length) {
      table(
        "massSignals",
        ["Калибровка", "Масштаб D", "IWC, мг/м³", "α, км⁻¹", "S, ср", "Ми", "Рэлея"],
        series.map((row) => [
          { raw: "Выключена", acm: "ACM-CAP", oap: "OAP" }[row.scenario],
          fmt(row.diameter_scale, 4),
          fmt(row.iwc_mg_m3, 3),
          fmt(row.alpha_km_inv, 4),
          withError(row.S_sr, row.S_batch_se_sr),
          signalEstimate(row, "mie"),
          signalEstimate(row, "ray"),
        ]),
      );
      const row = series.find((x) => x.scenario === "oap");
      $("massResult").textContent =
        "Отдельный опыт при 0 с по всем пригодным профилям. " +
        row.replicates +
        " выборок MBS-fast по " +
        fmt(row.count, 0) +
        " частиц, рельеф до 1°, сечение при 180°. При замене ACM-CAP на OAP сигнал Ми меняется на " +
        signed(row.difference_mie_Mm_inv_sr_inv, 3) +
        " ± " +
        fmt(row.difference_mie_Mm_inv_sr_inv_batch_se, 3) +
        " Мм⁻¹ ср⁻¹. После знака ± дана стандартная ошибка по выборкам. Здесь концентрация меняется пропорционально ледности ACM-CAP.";
    }
  }
}

function renderProfileCheck(flight) {
  const control = catalog.profiles?.[flight]?.[experiment.settings.column.selection];
  $("profileCheck").hidden = !control;
  if (control) {
    $("profileNote").textContent =
      "На высоте самолёта. Взято " +
      fmt(control.records, 0) +
      " записей, которым соответствуют " +
      fmt(control.profiles, 0) +
      " профилей. Для этого опыта задано сечение при 180°. " +
      (control.path_samples
        ? "Высоты рассеяния выбраны по " + fmt(control.path_samples, 0) + " путям. "
        : "") +
      "Настройки текущего расчёта на таблицу не влияют.";
    const upper = control.upper_molecular?.reference;
    $("molecularCheck").hidden = !upper;
    if (upper) {
      table(
        "molecularSignals",
        ["Сигнал Рэлея", "Мм⁻¹ ср⁻¹", "К измерению"],
        [
          ["Измерения ATLID", fmt(upper.observed, 3), "—"],
          [
            "Прямой расчёт ACM-CAP",
            fmt(upper.acm_forward, 3),
            signed(100 * (upper.acm_forward / upper.observed - 1), 2) + " %",
          ],
          [
            "Приближение 8π/3 ср",
            fmt(upper.ideal.mean, 3),
            signed(100 * upper.ideal.relative_bias, 2) + " %",
          ],
          [
            "Линия Кабанна",
            fmt(upper.cabannes.mean, 3),
            signed(100 * upper.cabannes.relative_bias, 2) + " %",
          ],
        ],
      );
      $("molecularNote").textContent =
        "На 3,5–4,5 км выше самолёта использовано " +
        fmt(upper.points, 0) +
        " значений без локальной экстинкции частиц по имеющимся полям. Учтено ослабление сверху. Данные об аэрозолях есть для " +
        fmt(upper.aerosol_coverage * 100, 1) +
        " %, о каплях для " +
        fmt(upper.liquid_coverage * 100, 1) +
        " % выборки.";
    }
    const show = (name, row) => [name, fmt(row.mie, 3), fmt(row.ray, 3)];
    const paths = control.path_samples ? " · " + fmt(control.path_samples, 0) + " пути" : "";
    table(
      "profileSignals",
      ["Источник или способ расчёта", "Ми", "Рэлея"],
      [
        show("Измерения ATLID", control.observed),
        show("Расчёт ACM-CAP", control.acm_forward),
        show("Средний профиль · одно рассеяние", control.mean_profile_single),
        ...(control.mean_profile_moments
          ? [
              show("Средний профиль · по моментам", control.mean_profile_moments),
              show("Отдельные записи · по моментам", control.individual_profiles_moments),
            ]
          : []),
        show("Средний профиль · до 16 порядков" + paths, control.mean_profile),
        show("Отдельные записи" + paths, control.individual_profiles),
        ...[20, 40, 80].map((r) =>
          show("Средний профиль · радиус сверху " + r + " мкм", control.sensitivity_to_halo_um[r]),
        ),
      ],
    );
  }
}

function renderResolution(flight) {
  const depths = catalog.depths[flight],
    angles = catalog.angles[flight],
    ensemble = catalog.angular_series?.[flight],
    paths = catalog.paths?.[flight],
    transfer = catalog.multiscatter?.[flight];
  $("resolution").hidden = !depths && !angles && !ensemble && !paths && !transfer;
  $("transferCheck").hidden = !transfer;
  if (transfer) {
    const ref = transfer.external.at(-1),
      model = transfer.model;
    const row = (name, values) => [name, fmt(values[2], 5)];
    $("transferNote").textContent =
      "Оптическая толщина льда до самолёта " +
      fmt(transfer.tau_to_flight, 3) +
      ". Шаг Multiscatter по высоте " +
      fmt(ref.step_m, 3) +
      " м, фактор асимметрии " +
      fmt(catalog.multiscatter.asymmetry) +
      ".";
    table(
      "transferMethods",
      ["Схема", "Ми, Мм⁻¹ ср⁻¹"],
      [
        row("Однократное · модель", model.single),
        row("Однократное · Multiscatter", ref.single),
        row("Модель · средние моменты", model.moments),
        row("Модель · 1024 пути", model.default),
        row("Модель · 4096 путей", model.paths),
        row("Интеграл Фурье — Бесселя", transfer.hankel),
        row("Multiscatter · PVC", ref.pvc),
        row("Multiscatter · PVC и TDTS", ref.tdts),
      ],
    );
  }
  $("seriesCheck").hidden = !ensemble;
  $("pathCheck").hidden = !paths;
  if (ensemble) {
    const estimate = (x, digits = 3) => withError(x.mean, x.batch_se, digits);
    const lines = [
      ["Сечение при 180° · по моментам", estimate(ensemble.fixed_mie), estimate(ensemble.ray, 4)],
      ["Угловая сетка · по моментам", estimate(ensemble.mie), estimate(ensemble.ray, 4)],
    ];
    if (ensemble.paths) {
      if (ensemble.paths.fixed_mie)
        lines.push([
          "Сечение при 180° и " + fmt(ensemble.paths.samples, 0) + " пути",
          estimate(ensemble.paths.fixed_mie),
          estimate(ensemble.paths.ray, 4),
        ]);
      lines.push([
        "Угловая сетка и " + fmt(ensemble.paths.samples, 0) + " пути",
        estimate(ensemble.paths.mie),
        estimate(ensemble.paths.ray, 4),
      ]);
    }
    lines.push(["Измерения ATLID", fmt(ensemble.observed_mie, 3), fmt(ensemble.observed_ray, 4)]);
    $("seriesNote").textContent =
      "В каждой выборке расчёты выполнены на одних и тех же кристаллах. Число выборок " +
      ensemble.batches +
      ". Шаг 0,03°, 6 азимутов. С учётом высот по средним моментам угловая зависимость меняет Ми на " +
      estimate(ensemble.difference_mie) +
      " Мм⁻¹ ср⁻¹." +
      (ensemble.paths?.angular_effect
        ? " При явном выборе высот соответствующее изменение равно " +
          estimate(ensemble.paths.angular_effect) +
          " Мм⁻¹ ср⁻¹."
        : "") +
      " После знака ± указана стандартная ошибка среднего по выборкам.";
    table("angularSeries", ["Вариант", "Ми", "Рэлея"], lines);
  }
  if (paths) {
    const direct = paths.flight_level;
    $("pathNote").textContent =
      "Для этих проверок использована выборка № " +
      paths.seed +
      ". На высоте самолёта при постоянном сечении независимый интеграл даёт изменение доли принятого света на " +
      signed(100 * direct.relative_gain, 2) +
      " % относительно приближения по средним моментам. В таблице показан результат во всём центральном окне с угловой зависимостью.";
    table(
      "pathResults",
      ["Высоты рассеяния", "Ми", "Рэлея", "Фотоны / имп.", "Из них ⊥"],
      paths.gate.map((r) => [
        r.path_samples ? fmt(r.path_samples, 0) + " · Соболь" : "Средние моменты",
        fmt(r.mie, 4),
        fmt(r.ray, 4),
        fmt(r.photons, 3),
        fmt(r.cross, 3),
      ]),
    );
  }
  $("depthCheck").hidden = !depths;
  $("angleCheck").hidden = !angles;
  if (depths)
    table(
      "depths",
      ["Глубина", "S, ср", "Ми", "Рэлея", "Δβ к глубине 12"],
      depths.map((d) => [
        d.depth,
        fmt(d.S_sr),
        fmt(d.mie_Mm_inv_sr_inv, 3),
        fmt(d.ray_Mm_inv_sr_inv, 3),
        signed(100 * d.beta_relative_to_depth_12) + " %",
      ]),
    );
  if (angles)
    table(
      "angles",
      ["Сечение", "Ми", "Рэлея", "ΔМи к полной сетке", "Фотоны / имп."],
      angles.map((a) => [
        modes[a.mode],
        fmt(a.mie_Mm_inv_sr_inv, 4),
        fmt(a.ray_Mm_inv_sr_inv, 4),
        signed(a.mie_relative_to_full * 100, 3) + " %",
        fmt(a.photons_per_shot),
      ]),
    );
}

function renderColumnChecks(flight) {
  const diagnostics = catalog.checks?.[flight];
  $("checks").hidden = !diagnostics;
  if (diagnostics) {
    const source = { xmet: "X-MET", faam_q: "FAAM с qᵥ", faam_e: "FAAM с e", legacy: "FAAM с RHᵢ" };
    const edges = { open: "Приток и вынос", outflow: "Только вынос льда", closed: "Замкнутый слой" };
    table(
      "humidityChecks",
      ["Влажность", "Начальная RHᵢ, %", "Конечная RHᵢ, %", "Изменение льда, %"],
      diagnostics.humidity_closed.map((v) => [
        source[v.source],
        fmt(v.first_rhi_pct),
        fmt(v.final_rhi_pct),
        signed(v.ice_change_pct, 3),
      ]),
    );
    const parcels = catalog.humidity?.[flight];
    $("parcelStudy").hidden = !parcels;
    if (parcels) {
      $("parcelNote").textContent =
        "Изменение массы льда за 120 с в процентах. Для " +
        fmt(parcels[0].records, 0) +
        " записей взяты отдельные температура, давление и влажность. Начальный спектр и концентрация кристаллов фиксированы. Диапазон показывает средние 50 % записей.";
      table(
        "parcelChecks",
        ["Влажность", "Средний профиль", "Среднее по записям", "25–75 % записей", "Сублимация, записей"],
        parcels.map((v) => [
          source[v.source],
          signed(v.mean_profile_change_pct, 3),
          signed(v.mean_change_pct, 3),
          signed(v.p25_p50_p75_pct[0], 3) + " … " + signed(v.p25_p50_p75_pct[2], 3),
          fmt(v.sublimation, 0),
        ]),
      );
    }
    table(
      "boundaryChecks",
      ["Границы", "Фазовый переход, %", "Перенос, %", "Итого льда, %"],
      diagnostics.boundaries.map((v) => [
        edges[v.boundary],
        signed(v.phase_change_pct, 3),
        signed(v.ice_change_pct - v.phase_change_pct, 3),
        signed(v.ice_change_pct, 3),
      ]),
    );
    $("checkNote").textContent =
      "Контрольный расчёт при t = 120 с с согласованием размера по ледности. Проценты указаны относительно начальной массы льда во всей колонке. Эти таблицы не меняются при настройке собственного опыта.";
  }
}

async function start() {
  $("method").onclick = () => $("guide").showModal();
  $("close").onclick = () => $("guide").close();
  try {
    catalog = await request("");
    buildForm();
    const d = structuredClone(catalog.defaults),
      p = new URLSearchParams(location.search);
    if (["verify2", "verify6"].includes(p.get("case"))) d.column.case = p.get("case");
    const seed = Number(p.get("seed")),
      tilt = Number(p.get("tilt"));
    if (p.has("seed") && Number.isInteger(seed) && seed >= 0 && seed <= 2147483647) d.column.seed = seed;
    if (p.has("tilt") && Number.isFinite(tilt) && tilt >= 0 && tilt <= 10) d.optics.tilt_deg = tilt;
    if (p.get("from") === "parcel") probe = readProbe(p, d.column);
    fill(d);
    $("inputs").disabled = false;
    $("showForm").onclick = () => {
      const open = $("form").classList.toggle("visible");
      $("showForm").setAttribute("aria-expanded", open);
      $("showForm").textContent = open ? "Свернуть" : "Изменить";
    };
    $("form").onsubmit = (e) => {
      e.preventDefault();
      compute();
    };
    $("inputs").oninput = () => {
      sync();
      status(
        $("run").disabled
          ? "Загрузите готовый опыт или выберите ScIce."
          : "Настройки изменились. Нажмите «" + $("run").textContent + "», чтобы обновить результат.",
      );
    };
    $("cancel").onclick = async () => {
      if (active) {
        $("cancel").disabled = true;
        try {
          await request("/cancel/" + active, {});
        } catch (e) {
          status(e.message, true);
        }
      }
    };
    $("reset").onclick = () => {
      panel.clear();
      fill(catalog.defaults);
      compute();
    };
    $("example").onclick = () => compute(true);
    $("angularExample").onclick = () => compute("cone");
    $("meshExample").onclick = () => compute("mesh");
    for (const id of ["time", "height", "axis", "property", "channel"]) $(id).oninput = render;
    const example = p.get("example");
    if (example === "mesh" && catalog.mesh_examples.includes(d.column.case)) compute("mesh");
    else if (example === "cone" && catalog.angular_examples.includes(d.column.case)) compute("cone");
    else compute(example === "mbs" && catalog.examples.includes(d.column.case));
  } catch (e) {
    status(e.message, true);
  }
}
start();
