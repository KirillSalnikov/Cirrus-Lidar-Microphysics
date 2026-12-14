import { explain } from "./help.js";
import { explanation } from "./physics.js";

const $ = (id) => document.getElementById(id);
const number = (x) => Number(x.toPrecision(8));
const fmt = (x) => x.toLocaleString("ru-RU", { maximumSignificantDigits: 7 });
const element = (name, cls, value) => {
  const el = document.createElement(name);
  if (cls) el.className = cls;
  if (value != null) el.textContent = value;
  return el;
};
const button = (cls, label) => {
  const el = element("button", cls, label);
  el.type = "button";
  return el;
};

const wide = new Set([
  "concentration_l",
  "offset_m",
  "probe_mm",
  "rhi_pct",
  "wind_m_s",
  "median_um",
  "halo_um",
  "above_tau",
  "nucleation_m3_s",
  "collision_efficiency",
  "diameter_um",
  "r",
  "q",
]);

// A displayed preview never silently becomes a manual override, even when a
// previously saved run is opened, or when the underlying profile changes.
export function makeField(mode, parent, [key, title, rule, max, step = "any"], base, custom = {}) {
  const check = rule === true,
    select = typeof rule === "object",
    options = Array.isArray(rule);
  const automatic = base === null;
  const box = element("div", "setting");
  const heading = element("div", "settingLabel");
  const label = element("label", null, title);
  const entry = element("div", "settingEntry");
  const control = element(select ? "select" : "input");
  control.name = key;
  control.id = "field-" + key;
  box.dataset.key = key;
  label.htmlFor = control.id;
  heading.append(label);
  if (check) {
    control.type = "checkbox";
    box.classList.add("check");
    heading.prepend(control);
  } else {
    if (select) {
      const pairs = options ? rule.map((v) => [v, v]) : Object.entries(rule);
      for (const [v, name] of pairs) control.add(new Option(name, v));
    } else {
      control.type = "number";
      control.step = step;
      control.min = rule;
      control.max = max;
      control.required = !automatic;
    }
    entry.append(control);
  }
  if (wide.has(key) || check || (select && !options) || custom.wide) box.classList.add("wide");
  box.append(heading);
  if (!check) box.append(entry);
  parent.append(box);

  const reset = button("settingReset", "↺");
  const auto = button("settingAuto");
  if (automatic) {
    box.classList.add("hasAuto");
    entry.append(auto);
  } else {
    heading.append(reset);
  }
  let preview,
    linked = automatic,
    blocked = "",
    held,
    initial = base;
  const def = custom.help || explanation(mode, key);
  const defaultLabel = () => {
    if (automatic) return preview == null ? "Авто" : fmt(preview) + " · " + (custom.source || "авто");
    if (check) return initial ? "включено" : "выключено";
    if (select) return Array.from(control.options).find((el) => el.value === String(initial))?.text || "";
    return fmt(initial);
  };
  const refresh = explain(control, heading, {
    title: () => label.textContent,
    field: box,
    base: defaultLabel,
    ...def,
    condition: () => blocked,
  });
  const titleOf = () => label.textContent;
  function show() {
    const source = custom.source || "Авто";
    const hint = "Вернуть исходное значение · " + titleOf();
    if (automatic) {
      control.dataset.auto = String(linked);
      const action = linked ? "Задать вручную" : "Вернуть " + source;
      auto.textContent = linked ? source : "↺ " + source;
      auto.title = action;
      auto.setAttribute("aria-label", action + " · " + titleOf());
      auto.setAttribute("aria-pressed", linked);
      auto.disabled = control.disabled || preview == null;
    } else {
      reset.title = hint;
      reset.setAttribute("aria-label", hint);
      reset.hidden = !changed() || control.disabled;
    }
    box.classList.toggle("changed", changed());
    box.classList.toggle("inactive", control.disabled);
    refresh();
  }
  // Bounds constrain explicit overrides. An OAP median after a change of
  // concentration may legitimately fall outside the gamma-input interval.
  function display() {
    if (linked) {
      let value = preview == null ? "" : number(preview);
      if (value !== "" && preview >= rule && preview <= max) value = clampDefault(value);
      control.value = value;
      control.min = value === "" ? rule : Math.min(rule, value);
      control.max = value === "" ? max : Math.max(max, value);
    } else if (automatic) {
      control.min = rule;
      control.max = max;
    }
    show();
  }
  function read() {
    if (check) return control.checked;
    if (linked || control.value === "") return null;
    return options || !select || typeof base === "number" ? Number(control.value) : control.value;
  }
  function write(value) {
    held = undefined;
    linked = automatic && value == null;
    if (check) control.checked = !!value;
    else if (!linked) control.value = value ?? "";
    display();
  }
  function changed() {
    return !blocked && read() !== initial;
  }
  // A disabled dependency may have a forced value. Restore the user's
  // previous choice when the dependency is released.
  function disable(why, forced) {
    blocked = why || "";
    control.disabled = !!blocked;
    if (blocked && forced !== undefined) {
      const backup = held || { value: read() };
      write(forced);
      held = backup;
    } else if (held) {
      const v = held.value;
      held = undefined;
      write(v);
    }
    show();
  }
  function update(value) {
    preview = value;
    if (document.activeElement === control && !control.value) return;
    display();
  }
  let programmatic = false;
  function notify() {
    programmatic = true;
    control.dispatchEvent(new Event("input", { bubbles: true }));
    programmatic = false;
  }
  control.addEventListener("input", () => {
    if (!programmatic && automatic) {
      linked = control.value === "" && !control.validity.badInput;
      control.min = rule;
      control.max = max;
    }
    show();
  });
  control.addEventListener("blur", () => {
    if (automatic && control.value === "" && !control.validity.badInput) {
      linked = true;
      display();
      notify();
    }
  });
  reset.onclick = () => {
    write(initial);
    notify();
    control.focus();
  };
  auto.onclick = () => {
    if (linked) {
      linked = false;
      control.value = clampDefault(number(preview));
    } else linked = true;
    display();
    notify();
    control.focus();
    if (!linked) control.select();
  };
  function clampDefault(value) {
    return Math.max(rule, Math.min(max, value));
  }
  write(base);
  return {
    key,
    rule,
    control,
    box,
    label,
    read,
    write,
    show,
    disable,
    changed,
    update,
    setBase(value) {
      initial = value;
      show();
    },
    get auto() {
      return linked;
    },
    get condition() {
      return blocked;
    },
    get text() {
      return [key, title, def.why, def.effect, control.textContent]
        .map((v) => (typeof v === "function" ? v() : v))
        .join(" ");
    },
  };
}

const icons = {
  layers: "M2 8l10-5 10 5-10 5Z M2 12l10 5 10-5 M2 16l10 5 10-5",
  crystal:
    "M12 2v20 M3 7l18 10 M3 17 21 7 M9 4l3 3 3-3 M9 20l3-3 3 3 M4 10l3-1-1-3 M20 14l-3 1 1 3 M4 14l3 1-1 3 M20 10l-3-1 1-3",
  drop: "M12 2C10 6 5 10 5 15a7 7 0 0 0 14 0c0-5-5-9-7-13Z M8.5 15a3.5 3.5 0 0 0 3.5 3.5",
  flow: "M3 8h10a3 3 0 1 0-3-3 M2 12h17a2.5 2.5 0 1 0-2.5-2.5 M4 16h10a3 3 0 1 1-3 3",
  heat: "M8 3v12a4 4 0 1 0 5 0V3a2.5 2.5 0 0 0-5 0 M10.5 10v8 M16 6h4 M16 10h3",
  collision: "M7 5a6 6 0 1 1 0 12A6 6 0 0 1 7 5Z M17 7a6 6 0 1 1 0 12 6 6 0 1 1 0-12Z",
  beam: "M3 9h6v6H3Z M12 9l9-5 M12 15l9 5 M12 12h9",
  grid: "M3 3h18v18H3Z M3 9h18 M3 15h18 M9 3v18 M15 3v18",
  signal: "M2 12h5l3-8 4 16 3-8h5",
  search: "M16 10a6.5 6.5 0 1 1-13 0 6.5 6.5 0 0 1 13 0Z M15 15l6 6",
  size: "M2 16a3 3 0 1 0 6 0 3 3 0 1 0-6 0Z M10 10a6 6 0 1 0 12 0 6 6 0 1 0-12 0Z",
};
const svg = (key) =>
  `<svg width="18" height="18" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="${icons[key]}"/></svg>`;
const captions = {
  air: ["Влажность и температура", "drop"],
  growth: ["Рост и сублимация", "crystal"],
  profile: ["Размеры и ледность", "size"],
  population: ["Высота и концентрация", "layers"],
  flow: ["Размещение и турбулентность", "flow"],
  exchange: ["Перенос пара и тепла", "heat"],
  transport: ["Ветер и оседание", "flow"],
  formation: ["Зарождение кристаллов", "crystal"],
  motion: ["Ветер и оседание", "flow"],
  collision: ["Столкновения и слипание", "collision"],
  shapes: ["Форма и ориентация", "crystal"],
  scattering: ["Рассеяние света", "signal"],
  atmosphere: ["Лёд и молекулы на пути", "layers"],
  beam: ["Лазер и приём", "beam"],
  probe: ["Пробный пучок · 355 нм", "beam"],
  detector: ["Детектор и шум", "signal"],
  numerics: ["Сетка и шаг по времени", "grid"],
};
const normalize = (s) => s.toLowerCase().replaceAll("ё", "е").replaceAll("ᵢ", "i").replaceAll("₅₀", "50");
const keywords = {
  growth: "конденсация испарение диффузия лед пар",
  rhi_pct: "относительная влажность пересыщение",
  settling: "падение тяжесть гравитация седиментация",
  stick: "коагуляция агрегация",
  collision_efficiency: "коагуляция агрегация",
  epsilon: "турбулентность диссипация",
  nucleation_m3_s: "нуклеация образование ядра",
  roughness_deg: "шероховатость неровности",
  median_um: "размер спектр медиана диаметр",
  concentration_l: "плотность число расстояние между частицами",
};

export function createPanel(mode, groups, defaults) {
  const panel = $("inputs"),
    fields = new Map(),
    sections = [];
  const search = element("div", "settingsSearch");
  search.innerHTML =
    svg("search") +
    `<input type="search" id="findSetting" autocomplete="off" placeholder="Найти параметр" aria-label="Найти процесс или параметр"/><button type="button" class="filterEdits" aria-pressed="false"></button>`;
  const query = search.querySelector("input"),
    edits = search.querySelector("button");
  const noMatches = element("p", "hint noMatches", "Совпадений нет. Измените запрос или очистите фильтр.");
  const legend = element(
    "p",
    "settingsGuide",
    "Наведите на поле для пояснения. Кнопка «?» показывает, что изменится.",
  );
  panel.prepend(search, legend, noMatches);
  for (const [section, specs] of Object.entries(groups)) {
    const [name, glyph] = captions[section] || ["Основные параметры", null];
    const details = element(section === "primary" ? "div" : "details", "settingsSection");
    details.id = section + "Panel";
    const content = element("div", "controls");
    content.id = section;
    const entries = [];
    if (glyph) {
      const summary = element("summary");
      summary.innerHTML = svg(glyph);
      summary.append(element("span", null, name));
      details.append(summary);
      details.open = mode === "parcel" ? section === "flow" : section === "population";
    }
    details.append(content);
    panel.append(details);
    for (const spec of specs) {
      const key = spec[0];
      const group =
        mode === "column" ? ["column", "optics", "receiver"].find((k) => key in defaults[k]) : null;
      const base = group ? defaults[group][key] : defaults[key];
      const f = makeField(mode, content, spec, base, { source: key === "median_um" ? "OAP" : "Авто" });
      f.group = group;
      entries.push(f);
      fields.set(key, f);
    }
    const note = $("note-" + section);
    if (note) details.append(note);
    sections.push({ details, entries, name });
  }
  const dirty = () => [...fields.values()].filter((f) => f.changed()).length;
  const mesh = element("div", "meshPreset");
  const small =
    mode === "parcel"
      ? {
          width_m: 0.08,
          duration_s: 0.1,
          grid: 8,
          dt_s: 0.02,
          frames: 4,
          probe_mm: 25,
          probe_x_mm: 0,
          probe_y_mm: 0,
        }
      : { count: 16, cells: 3, duration_s: 4, dt_s: 2, frames: 3 };
  const preset = button("outline", "Подставить параметры");
  const message =
    mode === "parcel"
      ? "Малая проба для расчёта на треугольниках · ребро 8 см, 0,1 с, 4 кадра, сетка 8³, шаг до 0,02 с. Пучок радиусом 25 мм в центре."
      : "Короткий опыт для расчёта на треугольниках · 3 слоя по 16 групп, 4 с, шаг до 2 с, 3 снимка.";
  mesh.append(element("p", "hint", message), preset);
  $("growthPanel").append(mesh);
  let saved;
  const forgetPreset = () => {
    saved = null;
    preset.textContent = "Подставить параметры";
  };
  preset.onclick = () => {
    const values = saved || small;
    if (saved) forgetPreset();
    else {
      saved = Object.fromEntries(Object.keys(small).map((k) => [k, fields.get(k).read()]));
      preset.textContent = "↺ Вернуть прежние параметры";
    }
    for (const [k, v] of Object.entries(values)) fields.get(k).write(v);
    panel.dispatchEvent(new Event("input", { bubbles: true }));
  };
  let changedOnly = false,
    filtering = false;
  function filter() {
    mesh.hidden = fields.get("growth").read() !== "mesh" && !saved;
    const terms = normalize(query.value).trim().split(/\s+/).filter(Boolean);
    const searching = !!terms.length || changedOnly;
    const count = dirty();
    edits.textContent = "Изменено " + count;
    edits.title = changedOnly ? "Показать все параметры" : "Показать только изменённые параметры";
    edits.setAttribute("aria-pressed", changedOnly);
    edits.disabled = !count && !changedOnly;
    let visible = 0;
    for (const section of sections) {
      const { details, entries, name } = section;
      let dirtySection = false,
        hit = false;
      for (const field of entries) {
        const searchable = terms.length ? normalize([name, field.text, keywords[field.key]].join(" ")) : "";
        const match = terms.every((t) => searchable.includes(t));
        const active = field.changed();
        field.box.hidden = !match || (changedOnly && !active);
        if (active) dirtySection = true;
        if (!field.box.hidden) hit = true;
      }
      if (searching && !filtering) section.wasOpen = details.open;
      if (searching) details.open = hit;
      else if (filtering) details.open = section.wasOpen;
      details.classList.toggle("edited", dirtySection);
      details.hidden = searching && !hit;
      if (hit) visible++;
    }
    panel.classList.toggle("filtered", searching);
    noMatches.hidden = !!visible;
    filtering = searching;
  }
  function clear() {
    changedOnly = false;
    query.value = "";
    filter();
  }
  search.addEventListener("input", (e) => {
    e.stopPropagation();
    filter();
  });
  query.onkeydown = (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      panel
        .querySelector(".settingsSection:not([hidden]) .setting:not([hidden]) :is(input,select):enabled")
        ?.focus();
    }
    if (e.key === "Escape") {
      e.preventDefault();
      clear();
    }
  };
  document.addEventListener("keydown", (e) => {
    if (
      e.key === "/" &&
      !e.ctrlKey &&
      !e.metaKey &&
      !document.querySelector("dialog[open]") &&
      !e.target.matches("input,textarea,select") &&
      query.offsetWidth
    ) {
      e.preventDefault();
      query.focus();
      query.select();
    }
  });
  edits.onclick = () => {
    changedOnly = !changedOnly;
    filter();
  };
  panel.addEventListener(
    "invalid",
    (e) => {
      clear();
      const section = e.target.closest("details");
      if (section) section.open = true;
    },
    true,
  );
  return { fields, filter, clear, forgetPreset };
}

// The dependent inputs use an exact solver preview, not rounded constants.
// Discard a slow response when the user has already moved to another profile.
export function profilePreview(mode, fields, ready, fail) {
  const read = (k) => fields.get(k).read();
  let current, previous;
  return () => {
    const keys = [
      "case",
      "selection",
      "source",
      "uniform",
      "vertical",
      "rhi_pct",
      "delta_t_k",
      "wind_m_s",
      ...(mode === "parcel"
        ? [
            "offset_m",
            "calibrate",
            "mass_source",
            "concentration_l",
            "width_m",
            "duration_s",
            "grid",
            "dt_s",
            "frames",
            "growth",
          ]
        : ["cells", "dz_m", "boundary"]),
    ];
    const query = new URLSearchParams({ mode });
    for (const k of keys) {
      const field = fields.get(k);
      if (!field.control.validity.valid || (!Number.isFinite(read(k)) && typeof read(k) === "number")) {
        current = undefined;
        fail();
        return;
      }
      if (read(k) != null) query.set(k, read(k));
    }
    if (mode === "parcel" && !read("calibrate")) query.set("mass_source", "acm");
    const suffix = query.toString();
    if (suffix === current?.query) {
      if (current.values) apply(current.values);
      return;
    }
    if (suffix === previous?.query && previous.values) {
      [current, previous] = [previous, current];
      apply(current.values);
      return;
    }
    if (current?.values) previous = current;
    const pending = { query: suffix };
    current = pending;
    fetch("/api/initial?" + suffix)
      .then((r) => {
        if (!r.ok) throw Error();
        return r.json();
      })
      .then((data) => {
        if (current !== pending) return;
        pending.values = data;
        apply(data);
      })
      .catch(() => {
        if (current === pending) {
          current = undefined;
          fail();
        }
      });
  };
  function apply(data) {
    for (const [key, value] of Object.entries(data)) fields.get(key)?.update(value);
    ready(data);
  }
}
