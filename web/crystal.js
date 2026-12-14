import { panels, visibility, wavefront } from "./raster.js";

const fmt = (v, n = 4) => v.toLocaleString("ru-RU", { maximumSignificantDigits: n });
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const paths = {
  reset: "M3 4v6h6 M3.6 9a9 9 0 1 1 .8 8",
  play: "M6 4l13 8-13 8Z",
  pause: "M8 5v14M16 5v14",
  plus: "M4 12h16M12 4v16",
  minus: "M4 12h16",
  save: "M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5",
  close: "M5 5l14 14M19 5 5 19",
  left: "M15 5l-7 7 7 7",
  right: "M9 5l7 7-7 7",
};
function icon(k) {
  return `<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${paths[k]}"/></svg>`;
}
const tool = (k, label) =>
  `<button type="button" class="iceIcon" data-ice="${k}" title="${label}" aria-label="${label}">${icon(k)}</button>`;
function save(blob, name) {
  const link = document.createElement("a");
  link.download = name;
  link.href = URL.createObjectURL(blob);
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
const views = { home: [0.58, 0.48], front: [0, 0], side: [Math.PI / 2, 0], top: [0, Math.PI / 2] };
const values = {
  normal_nm_s: ["нм/с", "Скорость роста по нормали"],
  sigma_pct: ["%", "Пересыщение у поверхности"],
  basal_fraction: ["%", "Вес базальной кинетики"],
};
const modes = {
  solid: "Лёд",
  normal_nm_s: "Рост",
  sigma_pct: "σ",
  basal_fraction: "Грани",
  mesh: "Сетка",
  cut: "Срез",
};
function rotation(az, el) {
  const ca = Math.cos(az),
    sa = Math.sin(az),
    ce = Math.cos(el),
    se = Math.sin(el);
  return ([x, y, z]) => {
    const v = -sa * x + ca * y;
    return [ca * x + sa * y, se * v + ce * z, -ce * v + se * z];
  };
}
function scaleBar(ctx, w, h, ratio, scale, rotate) {
  ctx.save();
  ctx.scale(ratio, ratio);
  const x = 20,
    y = h / ratio - 22;
  const length = (Math.min((w / ratio) * 0.24, 105) * ratio) / scale;
  const unit = Math.pow(10, Math.floor(Math.log10(length)));
  const real = unit * [5, 2, 1].find((i) => unit * i <= length * (1 + 1e-10));
  const size = (real * scale) / ratio;
  ctx.font = "500 12px system-ui";
  ctx.lineWidth = 1.5;
  ctx.shadowColor = "#05111e";
  ctx.shadowBlur = 4;
  ctx.fillStyle = ctx.strokeStyle = "#cfe5f6";
  ctx.fillText(fmt(real, 3) + " мкм", x, y - 9);
  ctx.beginPath();
  ctx.moveTo(x, y - 4);
  ctx.lineTo(x, y + 4);
  ctx.moveTo(x, y);
  ctx.lineTo(x + size, y);
  ctx.moveTo(x + size, y - 4);
  ctx.lineTo(x + size, y + 4);
  ctx.stroke();
  const ox = w / ratio - 52,
    oy = h / ratio - 49;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  [0, 1, 2]
    .map((i) => ({ i, xyz: rotate([+(i === 0), +(i === 1), +(i === 2)]) }))
    .sort((a, b) => a.xyz[2] - b.xyz[2])
    .forEach(({ i, xyz: [a, b] }) => {
      ctx.fillStyle = ctx.strokeStyle = ["#ffb48e", "#7fe6bd", "#83bfff"][i];
      ctx.beginPath();
      ctx.moveTo(ox, oy);
      ctx.lineTo(ox + 26 * a, oy - 26 * b);
      ctx.stroke();
      if (Math.hypot(a, b) > 0.25) ctx.fillText("XYZ"[i], ox + 36 * a, oy - 36 * b);
    });
  ctx.restore();
}

function palette(u) {
  const colors = [
    [113, 96, 226],
    [83, 202, 227],
    [255, 213, 122],
  ];
  const i = u < 0.5 ? 0 : 1,
    t = 2 * u - i;
  return colors[i].map((x, j) => x + (colors[i + 1][j] - x) * t);
}
function faceColor([x, y, z]) {
  const diffuse = clamp(0.48 + 0.42 * y - 0.32 * x + 0.16 * z, 0, 1);
  const edge = (1 - Math.abs(z)) ** 2;
  const shine = clamp(0.34 * x + 0.54 * y + 0.77 * z, 0, 1) ** 14;
  return [
    25 + 120 * diffuse + 60 * edge + 50 * shine,
    90 + 128 * diffuse + 34 * edge + 30 * shine,
    144 + 106 * diffuse + 14 * edge + 15 * shine,
  ];
}

function render(
  canvas,
  data,
  camera,
  { ratio = 1, mode = "solid", mini = false, annotated = false, highlight = null } = {},
) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width,
    h = canvas.height;
  const { vertices_um: faces, info, radius } = data;
  const rotate = rotation(camera.az, camera.el);
  const scale = ((mini ? 0.46 : 0.414) * Math.min(w, h) * camera.zoom) / radius;
  const toScreen = (v) => {
    const [x, y, z] = rotate(v);
    return [w / 2 + x * scale, h / 2 - y * scale, z * scale];
  };
  const pick = visibility(
    faces.map((f) => f.map(toScreen)),
    w,
    h,
    mode === "cut",
  );
  const img = ctx.createImageData(w, h),
    buf = img.data;
  const metric = data[mode];
  const lo = mode === "basal_fraction" ? 0 : metric ? Math.min(...metric) : 0;
  const hi = mode === "basal_fraction" ? 1 : metric ? Math.max(...metric) : 1;
  const colors = info.map(({ normal }, i) =>
    metric ? palette(lo === hi ? 0.5 : clamp((metric[i] - lo) / (hi - lo), 0, 1)) : faceColor(rotate(normal)),
  );
  const plane = info.map((p, i) =>
    mode === "mesh" || mode === "normal_nm_s" || mode === "sigma_pct" ? i : p.plane,
  );
  for (let p = 0; p < pick.length; p++) {
    const i = pick[p];
    if (i === -1) continue;
    const x = p % w,
      y = Math.floor(p / w),
      j = 4 * p;
    if (i === -2) {
      const stripe = (x + y) % (10 * ratio) < 1.5 * ratio;
      buf[j] = 255;
      buf[j + 1] = stripe ? 213 : 174;
      buf[j + 2] = stripe ? 156 : 98;
      buf[j + 3] = 255;
      continue;
    }
    const a = pick[p - 1],
      b = pick[p - w];
    if (i === highlight && (a !== i || b !== i || pick[p + 1] !== i || pick[p + w] !== i)) {
      buf[j] = 255;
      buf[j + 1] = 247;
      buf[j + 2] = 181;
      buf[j + 3] = 255;
      continue;
    }
    const edge = plane[a] !== plane[i] || plane[b] !== plane[i];
    const rim = a === -1 || b === -1 || pick[p + 1] === -1 || pick[p + w] === -1;
    const s = metric ? 1 : 1.04 - 0.14 * (y / h - 0.5) + 0.055 * (x / w - 0.5);
    const color = colors[i];
    if ((rim || edge) && !metric) {
      const t = mode === "mesh" && !rim ? 0.26 : 0.79;
      buf[j] = color[0] * (1 - t) + 207 * t;
      buf[j + 1] = color[1] * (1 - t) + 248 * t;
      buf[j + 2] = color[2] * (1 - t) + 255 * t;
    } else {
      const f = edge ? 0.52 : s;
      buf[j] = color[0] * f;
      buf[j + 1] = color[1] * f;
      buf[j + 2] = color[2] * f;
    }
    buf[j + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  if (!mini) scaleBar(ctx, w, h, ratio, scale, rotate);
  if (annotated) {
    ctx.save();
    ctx.scale(ratio, ratio);
    ctx.fillStyle = "#e1f4ff";
    ctx.font = "600 17px system-ui";
    ctx.fillText(data.name, 20, 30);
    ctx.font = "13px system-ui";
    const mul = mode === "basal_fraction" ? 100 : 1;
    const label = metric
      ? values[mode][1] + " · " + fmt(lo * mul) + " … " + fmt(hi * mul) + " " + values[mode][0]
      : mode === "cut"
        ? "Срез через центр масс · оранжевый — лёд"
        : modes[mode];
    ctx.fillText("Хорда " + fmt(data.chord_um, 6) + " мкм · " + label, 20, 53);
    if (metric) {
      const grad = ctx.createLinearGradient(20, 0, 210, 0);
      ["#7160e2", "#53cae3", "#ffd57a"].forEach((v, i) => grad.addColorStop(i / 2, v));
      ctx.fillStyle = lo === hi ? "#53cae3" : grad;
      ctx.fillRect(20, 63, 190, 6);
    }
    ctx.restore();
  }
  if (!mini) {
    ctx.save();
    ctx.globalCompositeOperation = "destination-over";
    const gradient = ctx.createRadialGradient(w / 2, h * 0.46, 0, w / 2, h / 2, Math.max(w, h) * 0.69);
    gradient.addColorStop(0, "#172f4a");
    gradient.addColorStop(1, "#081321");
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, w, h);
    ctx.restore();
  }
  return pick;
}

function prepare(data) {
  const faces = data.vertices_um;
  return { ...data, info: panels(faces), radius: Math.max(...faces.flat().map((v) => Math.hypot(...v))) };
}
export function thumbnail(canvas, data) {
  canvas.width = 156;
  canvas.height = 132;
  render(canvas, prepare(data), { az: 0.58, el: 0.55, zoom: 1 }, { mini: true });
}

export function crystalStage(host) {
  host.classList.add("iceViewer");
  host.innerHTML = `<div class="iceBar">
    <div class="iceModes" role="group" aria-label="Режим отображения">${Object.entries(modes)
      .map(([k, v]) => `<button type="button" data-render="${k}">${v}</button>`)
      .join("")}</div>
    <div class="iceHint"></div>
    <div class="iceExports">
      <button type="button" data-ice="obj" title="Скачать полную сетку в микрометрах">${icon("save")} OBJ</button>
      <button type="button" data-ice="png" title="Сохранить текущий ракурс">${icon("save")} PNG</button>
    </div>
    </div>
    <div class="iceStage">
      <canvas tabindex="0" aria-label="Объёмная модель кристалла. Поворот мышью или стрелками, масштаб кнопками плюс и минус, сброс клавишей Home."></canvas>
      <div class="iceViews" role="group" aria-label="Ракурс">
        <button type="button" data-view="home">3D</button>
        <button type="button" data-view="front">Спереди</button>
        <button type="button" data-view="side">Сбоку</button>
        <button type="button" data-view="top">Сверху</button>
      </div>
      <div class="iceZoom">${tool("play", "Вращать автоматически")}${tool("plus", "Приблизить")}${tool("minus", "Отдалить")}${tool("reset", "Вернуть исходный ракурс")}</div>
    </div>
    <div class="iceFoot"><span class="iceLegend"></span><span class="iceReadout"></span></div>`;
  const $ = (q) => host.querySelector(q);
  const canvas = $("canvas"),
    hint = $(".iceHint"),
    readout = $(".iceReadout"),
    legend = $(".iceLegend");
  const btn = (k) => $('[data-ice="' + k + '"]');
  for (const [k, [, title]] of Object.entries(values)) {
    const button = $('[data-render="' + k + '"]');
    button.title = title;
    button.setAttribute("aria-label", button.textContent + " · " + title);
  }
  const camera = { az: views.home[0], el: views.home[1], zoom: 1 };
  const pointers = new Map();
  let data,
    frame,
    cache,
    mode = "solid",
    spin = false,
    prev,
    disposed = false,
    hover;
  function paint(time) {
    frame = null;
    if (!canvas.clientWidth || !data || disposed) return;
    const moving = spin || pointers.size;
    if (spin) {
      camera.az += Math.min(0.08, (time - (prev ?? time)) * 0.00046);
      prev = time;
    }
    const w = canvas.clientWidth,
      h = canvas.clientHeight;
    const ratio = Math.min(
      moving ? 1 : Math.max(devicePixelRatio, 1.8),
      Math.sqrt((moving ? 420000 : 1900000) / (w * h)),
    );
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
    cache = render(canvas, data, camera, { ratio, mode, highlight: moving ? null : hover });
    if (spin) request();
  }
  function request() {
    if (!frame && !disposed) frame = requestAnimationFrame(paint);
  }
  function spinMode(on) {
    spin = on;
    prev = null;
    const el = btn("play"),
      label = on ? "Остановить вращение" : "Вращать автоматически";
    el.innerHTML = icon(on ? "pause" : "play");
    el.setAttribute("aria-label", label);
    el.title = label;
    el.setAttribute("aria-pressed", on);
    if (on) {
      clearPreset();
      if (data) describe();
    }
    request();
  }
  function clearPreset() {
    for (const el of host.querySelectorAll("[data-view]")) el.setAttribute("aria-pressed", false);
  }
  function preset(k) {
    spinMode(false);
    [camera.az, camera.el] = views[k];
    camera.zoom = 1;
    for (const el of host.querySelectorAll("[data-view]"))
      el.setAttribute("aria-pressed", el.dataset.view === k);
    if (data) describe();
  }
  function describe() {
    if (hover != null && hover >= 0) request();
    hover = null;
    const metric = values[mode];
    hint.hidden = !metric && mode !== "cut";
    if (metric) {
      const x = data[mode],
        f = mode === "basal_fraction" ? 100 : 1;
      const lo = mode === "basal_fraction" ? 0 : Math.min(...x),
        hi = mode === "basal_fraction" ? 1 : Math.max(...x);
      hint.innerHTML = `<span>${fmt(f * lo, 3)}</span><i></i><span>${fmt(f * hi, 3)} ${metric[0]}</span>`;
      if (lo === hi) hint.textContent = fmt(f * lo, 3) + " " + metric[0];
      legend.textContent = metric[1];
    } else {
      hint.textContent = "Срез через центр масс";
      legend.textContent =
        mode === "cut" ? "Оранжевым выделен лёд на срезе" : data.info.length + " треугольников";
    }
    readout.textContent = "Потяните для поворота · колёсико или щипок для масштаба";
  }
  function selectMode(name) {
    mode = name;
    for (const el of host.querySelectorAll("[data-render]")) {
      const k = el.dataset.render;
      el.hidden = !!values[k] && !data?.[k];
      el.setAttribute("aria-pressed", k === name);
    }
    if (data) describe();
    request();
  }
  function inspect(e) {
    if (!cache || spin || !data) return;
    const box = canvas.getBoundingClientRect();
    const x = Math.floor(((e.clientX - box.left) * canvas.width) / box.width);
    const y = Math.floor(((e.clientY - box.top) * canvas.height) / box.height);
    const i = cache[y * canvas.width + x];
    if (hover === i) return;
    if (i === -2) readout.textContent = "Лёд внутри кристалла";
    else if (!data.info[i]) describe();
    else {
      const extras = [];
      if (data.normal_nm_s) extras.push(fmt(data.normal_nm_s[i], 4) + " нм/с");
      if (data.sigma_pct) extras.push("σ " + fmt(data.sigma_pct[i], 3) + " %");
      if (data.basal_fraction) extras.push("баз. " + fmt(100 * data.basal_fraction[i], 3) + " %");
      readout.textContent = ["№ " + (i + 1), fmt(data.info[i].area) + " мкм²", ...extras].join(" · ");
    }
    hover = i;
    request();
  }
  function zoom(factor) {
    camera.zoom = clamp(camera.zoom * factor, 0.28, 10);
    if (data) describe();
    request();
  }
  function turn(dx, dy) {
    if (hover != null) describe();
    clearPreset();
    camera.az -= dx;
    camera.el = clamp(camera.el + dy, -Math.PI / 2, Math.PI / 2);
    request();
  }
  const span = () => {
    const [a, b] = pointers.values();
    return Math.max(1, Math.hypot(b.x - a.x, b.y - a.y));
  };
  canvas.onpointerdown = (e) => {
    if (e.button !== 0) return;
    spinMode(false);
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, moved: false });
  };
  canvas.onpointermove = (e) => {
    const p = pointers.get(e.pointerId);
    if (!p) {
      if (e.pointerType !== "touch") inspect(e);
      return;
    }
    const before = pointers.size === 2 ? span() : 0,
      dx = e.clientX - p.x,
      dy = e.clientY - p.y;
    p.x = e.clientX;
    p.y = e.clientY;
    if (before) {
      zoom(span() / before);
      for (const q of pointers.values()) q.moved = true;
    } else if (dx || dy) {
      turn(dx * 0.011, dy * 0.011);
      p.moved = true;
    }
  };
  canvas.onpointerup =
    canvas.onpointercancel =
    canvas.onlostpointercapture =
      (e) => {
        const p = pointers.get(e.pointerId);
        pointers.delete(e.pointerId);
        if (p && !p.moved && e.type === "pointerup") inspect(e);
        if (p) request();
      };
  canvas.onpointerleave = (e) => {
    if (data && !pointers.size && e.pointerType !== "touch") describe();
  };
  canvas.onwheel = (e) => {
    e.preventDefault();
    zoom(Math.exp(-0.0014 * e.deltaY));
  };
  canvas.ondblclick = () => preset("home");
  canvas.onkeydown = (e) => {
    const actions = {
      ArrowLeft: () => turn(-0.15, 0),
      ArrowRight: () => turn(0.15, 0),
      ArrowUp: () => turn(0, 0.15),
      ArrowDown: () => turn(0, -0.15),
      Home: () => preset("home"),
      "+": () => zoom(1.25),
      "=": () => zoom(1.25),
      "-": () => zoom(0.8),
      " ": () => spinMode(!spin),
    };
    if (!Object.hasOwn(actions, e.key)) return;
    e.preventDefault();
    if (e.key.startsWith("Arrow")) spinMode(false);
    actions[e.key]();
  };
  for (const el of host.querySelectorAll("[data-view]")) el.onclick = () => preset(el.dataset.view);
  for (const el of host.querySelectorAll("[data-render]")) el.onclick = () => selectMode(el.dataset.render);
  btn("play").onclick = () => spinMode(!spin);
  btn("reset").onclick = () => preset("home");
  btn("plus").onclick = () => zoom(1.4);
  btn("minus").onclick = () => zoom(1 / 1.4);
  btn("obj").onclick = () => {
    if (data) save(new Blob([wavefront(data.vertices_um)], { type: "text/plain" }), data.file + ".obj");
  };
  btn("png").onclick = () => {
    if (!data) return;
    const out = document.createElement("canvas");
    out.width = 2000;
    out.height = 1500;
    const file = data.file + "-" + mode + ".png";
    render(out, data, camera, { mode, ratio: 2, annotated: true });
    out.toBlob((blob) => {
      if (blob) save(blob, file);
    });
  };
  const resize = new ResizeObserver(request);
  resize.observe(canvas);
  preset("home");
  selectMode("solid");
  return {
    set(item) {
      data = prepare(item);
      cache = null;
      selectMode(values[mode] && !item[mode] ? "solid" : mode);
    },
    restoreView(query) {
      const readNumber = (key, fallback, lo, hi) => {
        const value = Number(query.get(key));
        return query.get(key) && Number.isFinite(value) && value >= lo && value <= hi ? value : fallback;
      };
      const view = query.get("view");
      preset(Object.hasOwn(views, view) ? view : "home");
      if (query.has("az") && query.has("el")) {
        camera.az = readNumber("az", camera.az, -2 * Math.PI, 2 * Math.PI);
        camera.el = readNumber("el", camera.el, -Math.PI / 2, Math.PI / 2);
        clearPreset();
      }
      camera.zoom = readNumber("zoom", 1, 0.28, 10);
      const k = query.get("mode");
      selectMode(Object.hasOwn(modes, k) && (!values[k] || data[k]) ? k : "solid");
    },
    writeView(query) {
      for (const key of ["mode", "view", "az", "el", "zoom"]) query.delete(key);
      if (mode !== "solid") query.set("mode", mode);
      const named = Object.keys(views).find((k) => views[k][0] === camera.az && views[k][1] === camera.el);
      if (!named) {
        query.set("az", camera.az % (2 * Math.PI));
        query.set("el", camera.el);
      } else if (named !== "home") query.set("view", named);
      if (camera.zoom !== 1) query.set("zoom", camera.zoom);
    },
    dispose() {
      disposed = true;
      resize.disconnect();
      if (frame) cancelAnimationFrame(frame);
    },
  };
}

// The preview stays tied to the exact frame, pose and ID that were on screen.
// Browsing is non-destructive until the user chooses the item in the cloud.
export function openSample({
  labels,
  particles: p,
  index,
  read,
  select,
  source,
  flight,
  parameters,
  from = "sample",
}) {
  if (index < 0 || !p.id.length) return;
  const dialog = document.createElement("dialog");
  dialog.className = "iceDialog";
  dialog.setAttribute("aria-labelledby", "iceTitle");
  dialog.innerHTML = `<div class="iceHeading">
    <div><small></small><h2 id="iceTitle">Форма кристалла</h2></div>${tool("close", "Закрыть просмотрщик")}
    </div>
    <div class="icePick">
      <select aria-label="Семейство кристаллов" class="iceFamily"></select>
      <div>${tool("left", "Предыдущий кристалл")}<select aria-label="Номер и размер кристалла" class="iceMember"></select>${tool("right", "Следующий кристалл")}</div>
    </div>
    <div class="icePending" role="status"></div>
    <div class="iceHost"></div>
    <div class="iceInfo"></div>
    <div class="iceActions">
      <a target="_blank" rel="noopener">Изменить копию в «Формах» ↗</a>
      <button type="button" class="iceSelect">Выбрать в пробе</button>
    </div>`;
  document.body.append(dialog);
  const $ = (q) => dialog.querySelector(q);
  const family = $(".iceFamily"),
    member = $(".iceMember"),
    pending = $(".icePending"),
    choose = $(".iceSelect");
  const host = $(".iceHost"),
    stage = crystalStage(host),
    info = $(".iceInfo");
  const prev = $("[data-ice=left]"),
    next = $("[data-ice=right]");
  const all = p.id.map((_, i) => i),
    d = p.diameter_um || p.d_um;
  $(".iceHeading small").textContent = source;
  $(".icePick").hidden = all.length < 2;
  choose.hidden = !select;
  family.add(new Option("Все формы · " + all.length, "all"));
  labels.forEach((v, k) => {
    const count = p.kind.filter((x) => x === k).length;
    if (count) family.add(new Option(v + " · " + count, k));
  });
  let current = index,
    token = 0,
    list;
  async function show(i) {
    const serial = ++token;
    current = i;
    member.value = String(i);
    const k = p.kind[i],
      name = labels[k] + " · № " + p.id[i];
    $("#iceTitle").textContent = name;
    const search = new URLSearchParams({ kind: k, case: flight, diameter_um: d[i], from });
    const aspect = p.aspect?.[i] ?? p.r?.[i];
    if (aspect != null) search.set("r", aspect);
    if (p.q?.[i]) search.set("q", p.q[i]);
    for (const [key, value] of Object.entries(parameters?.(i) ?? {}))
      if (value != null) search.set(key, value);
    $(".iceActions a").href = "/forms?" + search;
    choose.disabled = true;
    host.inert = true;
    host.setAttribute("aria-busy", "true");
    pending.hidden = false;
    pending.textContent = "Загружаем сетку…";
    info.replaceChildren();
    try {
      const item = await read(i);
      if (serial !== token || !dialog.open) return;
      if (!item?.vertices_um?.length) throw Error();
      const chord = item.chord_um ?? d[i];
      stage.set({ ...item, chord_um: chord, name, file: "cirrus-" + p.id[i] });
      pending.hidden = true;
      host.inert = false;
      host.removeAttribute("aria-busy");
      choose.disabled = false;
      const stats = [
        ["Хорда", fmt(chord, 6) + " мкм"],
        ["Масса", fmt(p.mass_ng?.[i] ?? p.mass_kg[i] * 1e12, 5) + " нг"],
      ];
      if (p.growth_ng_s) stats.push(["Рост", fmt(p.growth_ng_s[i] * 1e3) + " пг/с"]);
      if (p.fall_m_s || p.speed_mm_s)
        stats.push(["Оседание", fmt(p.speed_mm_s?.[i] ?? p.fall_m_s[i] * 1e3) + " мм/с"]);
      stats.push([
        "Поверхность",
        fmt(
          panels(item.vertices_um).reduce((a, t) => a + t.area, 0),
          5,
        ) + " мкм²",
      ]);
      for (const [label, value] of stats) {
        const cell = document.createElement("div"),
          b = document.createElement("b");
        b.textContent = value;
        cell.append(label, b);
        info.append(cell);
      }
    } catch {
      if (serial === token) pending.textContent = "Не удалось загрузить сетку. Откройте расчёт повторно.";
    }
  }
  function filter() {
    list = family.value === "all" ? all : all.filter((i) => p.kind[i] === Number(family.value));
    member.replaceChildren(...list.map((i) => new Option("№ " + p.id[i] + " · " + fmt(d[i], 5) + " мкм", i)));
    prev.disabled = next.disabled = list.length < 2;
    show(list.includes(current) ? current : list[0]);
  }
  prev.onclick = () => show(list[(member.selectedIndex + list.length - 1) % list.length]);
  next.onclick = () => show(list[(member.selectedIndex + 1) % list.length]);
  family.onchange = filter;
  member.onchange = () => show(Number(member.value));
  choose.onclick = () => {
    dialog.close();
    select?.(current);
  };
  $("[data-ice=close]").onclick = () => dialog.close();
  dialog.onclick = (e) => {
    if (e.target === dialog) {
      const b = dialog.getBoundingClientRect();
      if (e.clientX < b.left || e.clientX > b.right || e.clientY < b.top || e.clientY > b.bottom)
        dialog.close();
    }
  };
  dialog.onclose = () => {
    token++;
    stage.dispose();
    dialog.remove();
  };
  dialog.showModal();
  filter();
}
