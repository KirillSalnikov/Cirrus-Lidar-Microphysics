import { crystalStage, thumbnail } from "./crystal.js";
import { makeField } from "./settings.js";

const $ = (id) => document.getElementById(id);
const fmt = (x, n = 5) => x.toLocaleString("ru-RU", { maximumSignificantDigits: n });
const labels = [
  "Компактный",
  "Неправильный",
  "Пластинка",
  "Столбик",
  "Полый столбик",
  "Розетка",
  "Сросток",
  "Агрегат",
];
const descriptions = [
  "Шестигранное тело со скошенными плечиками и двумя плоскими торцами.",
  "Сплюснутый кристалл со скошенными краями. Вариация формы нарушает симметрию.",
  "Тонкая шестигранная пластинка с широкими базальными гранями.",
  "Вытянутая шестигранная призма. Отношение длины к ширине растёт с размером.",
  "Шестигранная призма с двумя коническими углублениями. Для просмотра полостей откройте срез сбоку.",
  "Шесть заострённых ветвей сходятся в центре тремя парами вдоль взаимно перпендикулярных осей.",
  "Две поперечные половинки одной пластинки примыкают к большой центральной пластинке.",
  "Две частично перекрывающиеся пластинки. Вариация сборки создаёт агрегат из двух–четырёх пластинок.",
];
const qLabels = [
  "Пропорция основания q",
  "Пропорция основания q",
  null,
  null,
  "Глубина полости q",
  "Размер ветвей q",
  "Размер крыльев q",
  "Смещение пластинок q",
];
const qEffects = [
  "При q = 1 основание становится правильным шестиугольником. Уменьшение q сужает его поперёк длинной оси и уменьшает объём.",
  "Меньший q вытягивает основание и меняет массу, проекцию и скорость оседания.",
  null,
  null,
  "Глубина каждой полости в долях половины длины столбика. Чем больше q, тем меньше масса при той же внешней форме.",
  "Множитель длины и толщины второй пары ветвей. Для третьей пары используется 1,4 − 0,65q. Меняются относительные размеры ветвей и общий объём.",
  "Линейный масштаб поперечной пластинки относительно центральной. Увеличение поднимает края крыльев и меняет объём сростка.",
  "Смещение центров в долях ширины пластинки. Чем больше q, тем меньше перекрытие. Для случайной сборки q влияет на относительные размеры дополнительных пластинок.",
];
const regular = {
  geometry: [["diameter_um", "Опорный диаметр D, мкм", 15, 10000]],
  air: [
    ["case", "Условия пролёта", { verify6: "VERIFY6  ·  14 янв 2025", verify2: "VERIFY2  ·  7 ноя 2024" }],
    ["rhi_pct", "Влажность RHᵢ, %", 0, 180],
    ["temperature_k", "Температура, К", 220, 235.15],
    ["pressure_hpa", "Давление, гПа", 31, 599],
    ["wind_m_s", "Вертикальный ветер, м/с", -3, 3],
  ],
  growth: [
    ["basal", "Торцы · m", [1, 3, 15]],
    ["prism", "Боковые · m", [1, 3, 15]],
  ],
  texture: [
    ["varied", "Варьировать форму и сборку", true],
    ["roughness_deg", "Рельеф, °", 0, 5],
    ["seed", "Номер выборки", 0, 2147483647, 1],
    ["index", "Индекс частицы", 0, 2147483647, 1],
  ],
};
const stage = crystalStage($("model")),
  fields = new Map();
const get = (key) => fields.get(key).read();
let catalog,
  kind,
  pendingView,
  queued,
  controller,
  serial = 0;
function slider(field, log = false) {
  const { box, control } = field,
    s = document.createElement("input");
  s.type = "range";
  s.min = 0;
  s.max = 1000;
  s.step = 1;
  s.id = "slider-" + field.key;
  s.setAttribute("aria-label", field.label.textContent + " · ползунок");
  s.setAttribute("aria-describedby", control.getAttribute("aria-describedby"));
  const [a, b] = [+control.min, +control.max].map((x) => (log ? Math.log(x) : x));
  field.adjust = () => {
    if (!control.value) return;
    const value = +control.value;
    s.value = (1000 * ((log ? Math.log(value) : value) - a)) / (b - a);
    s.setAttribute("aria-valuetext", fmt(value, 6));
  };
  s.oninput = () => {
    const x = a + ((b - a) * s.value) / 1000;
    const n = log ? Math.round(Math.exp(x)) : Number(x.toFixed(5));
    field.write(Math.max(+control.min, Math.min(+control.max, n)));
    field.adjust();
  };
  box.append(s);
  field.adjust();
}
function add(parent, spec, custom = {}) {
  const k = spec[0];
  const field = makeField("forms", $(parent), spec, catalog.defaults[k] ?? null, custom);
  fields.set(k, field);
  if (["diameter_um", "r", "q"].includes(k)) slider(field, k === "diameter_um");
  return field;
}
function setKind(k) {
  if (k === kind) return;
  kind = k;
  const f = catalog.families[k];
  for (const key of ["r", "q"]) {
    fields.get(key)?.box.remove();
    fields.delete(key);
  }
  const rosette = k === 5;
  const rName = rosette
    ? "Радиус ветви / длина r"
    : k === 3 || k === 4
      ? "Длина / ширина r"
      : "Толщина / ширина r";
  const rHelp = {
    why:
      k === 1
        ? "Взята медиана отношения осей по данным PHIPS для текущего размерного интервала."
        : "Эталонные пропорции вычислены по тому же закону, что в облаке, при среднем значении параметра разброса. При изменении диаметра они пересчитываются.",
    effect: rosette
      ? "Для ветви это радиус основания, делённый на её длину. Больший r утолщает ветви и меняет объём при том же D."
      : "Отношение осевого размера к ширине основного тела. Чем больше r, тем толще пластинка или стройнее столбик при том же D. Меняются масса и оседание.",
  };
  const r = add("geometry", ["r", rName, ...f.limits[0]], { help: rHelp });
  r.update(f.r);
  r.adjust();
  if (f.limits[1]) {
    const q = add("geometry", ["q", qLabels[k], ...f.limits[1]], {
      help: {
        why: "Взята середина диапазона параметра формы в генераторе кристаллов этого семейства.",
        effect: qEffects[k],
      },
    });
    q.update(f.q);
    q.adjust();
  }
  $("position").textContent = k + 1 + " / " + catalog.families.length;
  for (const el of $("gallery").children) el.setAttribute("aria-pressed", Number(el.dataset.kind) === k);
  $("name").textContent = f.name;
  $("description").textContent = descriptions[k];
  const varied = fields.get("varied");
  varied.disable(
    !f.varied &&
      "Для этой формы доступно изменение рельефа. Вариация сборки предусмотрена для составных и неправильных кристаллов.",
    false,
  );
}
function environment() {
  for (const [key, value] of Object.entries(catalog.air[get("case")])) fields.get(key).update(value);
  $("parcel").href = "/parcel?case=" + get("case");
  $("column").href = "/evolution?case=" + get("case");
}
function humidityShortcuts() {
  const field = fields.get("rhi_pct");
  const row = document.createElement("div");
  row.className = "rhShortcuts";
  row.setAttribute("role", "group");
  row.setAttribute("aria-label", "Проверить влажность относительно льда");
  for (const [value, name] of [
    [95, "Сублимация"],
    [100, "Равновесие"],
    [105, "Рост"],
  ]) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = value + " %";
    b.title = name;
    b.dataset.rh = value;
    b.setAttribute("aria-label", name + " · RHᵢ " + value + " %");
    b.onclick = () => {
      field.write(value);
      recalculation(true);
    };
    row.append(b);
  }
  field.box.after(row);
}
function recalculation(immediate = false) {
  const token = ++serial;
  if (controller) controller.abort();
  clearTimeout(queued);
  const anyTexture = get("roughness_deg") > 0 || get("varied");
  for (const b of document.querySelectorAll(".rhShortcuts button"))
    b.setAttribute("aria-pressed", get("rhi_pct") === +b.dataset.rh);
  for (const k of ["seed", "index"])
    fields.get(k).disable(!anyTexture && "Задайте рельеф больше 0° или включите вариацию формы.");
  $("share").disabled = true;
  $("issue").hidden = true;
  $("model").inert = true;
  $("model").setAttribute("aria-busy", "true");
  for (const f of fields.values()) {
    f.adjust?.();
    if (f.control.disabled || f.control.validity.valid) continue;
    const c = f.control;
    $("phase").textContent = "Проверьте значение";
    $("issue").textContent =
      f.label.textContent +
      " · допустимый диапазон " +
      fmt(+c.min, 9) +
      "–" +
      fmt(+c.max, 9) +
      ". Сохранён последний рассчитанный вид.";
    $("issue").hidden = false;
    return;
  }
  $("phase").textContent = "Расчёт…";
  const query = new URLSearchParams({ kind });
  for (const [k, f] of fields) {
    const val = f.read();
    if (val != null && val !== catalog.defaults[k] && !f.control.disabled) query.set(k, val);
  }
  queued = setTimeout(
    async () => {
      controller = new AbortController();
      try {
        const data = await getData("/api/form?" + query, controller.signal);
        if (token !== serial) return;
        $("share").disabled = false;
        $("share").textContent = "Скопировать ссылку";
        $("model").inert = false;
        $("model").removeAttribute("aria-busy");
        fields.get("r").update(data.reference_r);
        fields.get("r").adjust();
        fields.get("q")?.update(data.reference_q);
        fields.get("q")?.adjust();
        display(data);
        stage.writeView(query);
        history.replaceState(null, "", "/forms?" + query);
      } catch (error) {
        if (token !== serial) return;
        $("issue").textContent = error.message;
        $("issue").hidden = false;
        $("phase").textContent = "Ошибка";
      }
    },
    immediate ? 0 : 115,
  );
}
function readings(container, rows) {
  container.replaceChildren();
  for (const [label, value, unit] of rows) {
    if (value == null) continue;
    const cell = document.createElement("div"),
      name = document.createElement("span"),
      text = document.createElement("b"),
      small = document.createElement("small");
    name.textContent = label;
    text.textContent = fmt(value);
    small.textContent = unit;
    text.append(" ", small);
    cell.append(name, text);
    container.append(cell);
  }
}
function display(d) {
  const f = catalog.families[kind];
  stage.set({ ...d, name: f.name, file: "cirrus-" + f.key });
  if (pendingView) {
    stage.restoreView(pendingView);
    pendingView = null;
  }
  const flow = d.growth_pg_s;
  $("phase").textContent =
    flow == null ? "Без потока" : flow > 0 ? "Рост" : flow < 0 ? "Сублимация" : "Равновесие";
  $("phase").classList.toggle("loss", flow < 0);
  readings($("readings"), [
    ["Хорда", d.chord_um, "мкм"],
    ["Масса", d.mass_ng, "нг"],
    ["Изменение массы", flow, "пг/с"],
    ["Оседание", d.fall_mm_s, "мм/с"],
  ]);
  readings($("properties"), [
    ["Объём льда", d.volume_um3, "мкм³"],
    ["Площадь поверхности", d.surface_um2, "мкм²"],
    ["Средняя проекция основы", d.reference_area_um2, "мкм²"],
    ["Скорость относительно земли ↑", d.vertical_mm_s, "мм/с"],
    ["Диффузионная ёмкость", d.capacitance_um, "мкм"],
    ["Нагрев льда относительно воздуха", d.heating_mk, "мК"],
  ]);
  const areaNote =
    d.limited_area > 0
      ? " Для " + fmt(100 * d.limited_area, 3) + " % площади сработало ограничение знака потока."
      : "";
  $("qualifier").textContent =
    "Оседание рассчитано по средней проекции эталонной формы. Скорость относительно земли положительна вверх. Рост рассчитан на показанной сетке для одного момента." +
    (d.refined ? " Для сходимости расчёта каждый треугольник разделён на четыре." : "") +
    areaNote;
  if (d.flux_error) {
    $("issue").hidden = false;
    $("issue").textContent = "Для этой геометрии поток не рассчитан. " + d.flux_error;
  }
}

async function getData(url, signal) {
  const response = await fetch(url, { signal });
  if (!response.ok) throw Error("Проверьте параметры формы и соединение с локальным сервером.");
  return response.json();
}
function reset(query = new URLSearchParams()) {
  pendingView = query;
  const skipped = [];
  const k = Number(query.get("kind"));
  setKind(query.has("kind") && Number.isInteger(k) && catalog.families[k] ? k : catalog.defaults.kind);
  for (const [key, f] of fields) {
    const value = query.get(key),
      v = catalog.defaults[key];
    const c = f.control;
    let next = v;
    if (value != null && value !== "") {
      if (
        c.type === "number" &&
        +value >= +c.min &&
        +value <= +c.max &&
        (c.step === "any" || Number.isInteger(+value))
      )
        next = +value;
      else if (c.type === "checkbox" && ["true", "false"].includes(value))
        next = value === "true" && catalog.families[kind].varied;
      else if (c.options && Array.from(c.options).some((o) => o.value === value)) next = value;
      else skipped.push(f.label.textContent);
    }
    f.write(next);
  }
  const origin = query.get("from");
  const note = $("importNote");
  note.hidden = !origin && !skipped.length;
  note.textContent =
    (origin
      ? "Открыта копия в собственных осях кристалла. Поток пересчитан для изолированной частицы." +
        (origin === "parcel" ? " Взяты местная влажность и исходная температура куба." : "")
      : "") +
    (skipped.length
      ? " Вне диапазона редактора. Восстановлены исходные значения для полей «" + skipped.join("», «") + "»."
      : "");
  environment();
  recalculation(true);
}
function browse(k) {
  $("importNote").hidden = true;
  setKind((k + catalog.families.length) % catalog.families.length);
  recalculation(true);
}
async function start() {
  catalog = await getData("/api/forms");
  for (const f of catalog.families) {
    const b = document.createElement("button"),
      canvas = document.createElement("canvas"),
      name = document.createElement("span");
    b.type = "button";
    b.dataset.kind = f.kind;
    name.textContent = labels[f.kind];
    b.setAttribute("aria-label", f.name);
    b.append(canvas, name);
    b.onclick = () => browse(f.kind);
    $("gallery").append(b);
    thumbnail(canvas, f);
  }
  for (const [parent, specs] of Object.entries(regular))
    for (const spec of specs) add(parent, spec, { wide: parent === "air" });
  humidityShortcuts();
  $("progressNote").hidden = true;
  $("lab").hidden = false;
  reset(new URLSearchParams(location.search));
  $("reset").onclick = () => reset(new URLSearchParams({ kind }));
  $("form").onsubmit = (e) => {
    e.preventDefault();
    recalculation(true);
  };
  $("form").oninput = (e) => {
    if (e.target.name === "case") environment();
    recalculation();
  };
  $("prev").onclick = () => browse(kind - 1);
  $("next").onclick = () => browse(kind + 1);
  document.addEventListener("keydown", (e) => {
    if (
      $("guide").open ||
      e.altKey ||
      e.ctrlKey ||
      e.metaKey ||
      e.target.matches("input,select,textarea,canvas")
    )
      return;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      browse(kind + (e.key === "ArrowRight" ? 1 : -1));
      if ($("gallery").contains(e.target)) $("gallery").children[kind].focus();
    }
  });
  function syncView() {
    if ($("share").disabled) return;
    const url = new URL(location.href);
    url.hash = "";
    stage.writeView(url.searchParams);
    if (url.href !== location.href) history.replaceState(null, "", url);
    return url.href;
  }
  let deferred, confirmation;
  for (const event of ["click", "pointerup", "keydown", "wheel"])
    $("model").addEventListener(event, () => {
      clearTimeout(deferred);
      deferred = setTimeout(syncView, 180);
    });
  $("share").onclick = async () => {
    const link = syncView();
    try {
      await navigator.clipboard.writeText(link);
      $("share").textContent = "Ссылка скопирована";
      clearTimeout(confirmation);
      confirmation = setTimeout(() => ($("share").textContent = "Скопировать ссылку"), 2000);
    } catch {
      window.prompt("Скопируйте ссылку на эту форму", link);
    }
  };
}
$("method").onclick = () => $("guide").showModal();
$("close").onclick = () => $("guide").close();
start().catch((e) => {
  $("progressNote").hidden = false;
  $("progressNote").textContent = e.message;
});
