import { guideControls } from "./guidance.js";
export function microphysics({ $, dialog, fmt, sci, entry, query, view, request, update, current, family }) {
  const num = (x, unit = "") => (x !== 0 && Math.abs(x) < 0.001 ? sci(x) : fmt(x, 3)) + unit;
  const signed = (x, d = 3) => (x > 0 ? "+" : "") + fmt(x, d);
  const human = (n) => (n === 0 ? "0" : n < 0.001 ? "< 0,001" : fmt(n, n > 100 ? 0 : 3));
  const block = (name, value) => `<span>${name}<b>${value}</b></span>`;
  function config() {
    const p = current();
    const gamma = p.median_um != null;
    const pair = `${p.median_um}-${p.gamma_k}`;
    const known = gamma && p.case === "verify2" && ["124-2", "124-0.8", "180-0.8"].includes(pair);
    const source = known ? `mbs-gamma-${pair}` : p.case;
    const size = gamma && !known ? `&median=${p.median_um}&k=${p.gamma_k}` : "";
    $("openScice").href = `/scice?preset=${source}${size}`;
    $("scatterScice").href =
      !gamma && (!p.cloud || p.cloud === "isotropic") ? `/scice?preset=mbs-${p.case}` : $("openScice").href;
    $("sizeMode").value = p.median_um != null ? "gamma" : "flight";
    $("gammaForm").hidden = p.median_um == null;
    if (p.median_um != null) {
      $("medianUm").value = p.median_um;
      $("gammaK").value = p.gamma_k;
    }
    $("applyPsd").disabled = true;
  }
  function render() {
    const b = view.data.beam,
      p = b.spectrum;
    $("sizeSummary").innerHTML =
      block("D₅₀", fmt(p.median_um, 1) + " мкм") +
      block("D₉₀", fmt(p.d90_um, 1) + " мкм") +
      block("Лёд", fmt(p.iwc_mg_m3, 2) + " мг/м³");
    if (p.above_1500um > 0.001)
      $("sizeSummary").insertAdjacentHTML(
        "beforeend",
        "<small>Размеры свыше 1,5 мм · формы экстраполированы.</small>",
      );
    const spread = p.iwc_mg_m3 / p.observed_iwc_mg_m3;
    if (spread > 2 || spread < 0.5)
      $("sizeSummary").insertAdjacentHTML(
        "beforeend",
        `<small>Ледность составляет ${fmt(spread * 100, 1)}% от полётной оценки. Концентрация сохранена.</small>`,
      );
  }
  function select(i) {
    const { patch, particles: p, beam: b } = view.data;
    $("forces").disabled = !patch.count;
    $("motionStrip").hidden = !patch.count;
    if (!patch.count) return;
    $("motionStrip").innerHTML =
      block("Поток w", signed(b.spectrum.wind_m_s) + " м/с") +
      block("Оседание ↓", fmt(p.fall_m_s[i], 3) + " м/с") +
      block("Скорость по z", signed(p.vz_m_s[i]) + " м/с") +
      "<em>Баланс сил ↗</em>";
  }
  $("sizeMode").onchange = () => {
    const p = current();
    if ($("sizeMode").value === "gamma") {
      p.median_um = Math.round(view.data?.beam.spectrum.median_um ?? (p.case === "verify2" ? 124 : 46));
      p.gamma_k = 2;
    } else {
      delete p.median_um;
      delete p.gamma_k;
    }
    config();
    update();
  };
  $("gammaForm").oninput = () => {
    $("applyPsd").disabled = false;
  };
  $("gammaForm").onsubmit = (e) => {
    e.preventDefault();
    const p = current();
    p.median_um = +$("medianUm").value;
    p.gamma_k = +$("gammaK").value;
    config();
    update();
  };
  function histogram(p) {
    const top = Math.max(...p.prob) * 100;
    const ceiling = Math.ceil(top / 5) * 5;
    const x = (d) => 40 + (437 * Math.log(d / 15)) / Math.log(10000 / 15);
    const y = (f) => 164 - (140 * f) / ceiling;
    let svg = "";
    for (const a of [0, 0.5, 1]) {
      svg += `<path d="M40,${y(a * ceiling)} H478" stroke="#304156"/><text x="34" y="${y(a * ceiling) + 4}" text-anchor="end">${fmt(a * ceiling, 1)}%</text>`;
    }
    for (const d of [15, 50, 150, 500, 1500, 5000, 10000]) {
      svg += `<text x="${x(d)}" y="185" text-anchor="middle">${fmt(d, 0)}</text>`;
    }
    p.prob.forEach((f, i) => {
      const h = (140 * f * 100) / ceiling;
      svg += `<rect fill="${p.edges_um[i] > 1500 ? "#d99e6c" : "#54ddeb"}" x="${x(p.edges_um[i]) + 0.7}" y="${164 - h}" width="9.2" height="${h}" rx="1"><title>${fmt(p.edges_um[i], 1)}–${fmt(p.edges_um[i + 1], 1)} мкм · ${fmt(100 * f, 4)}%</title></rect>`;
    });
    svg += `<path d="M${x(p.median_um)},19 V165" stroke="#f8c575" stroke-dasharray="4 3" stroke-width="2"/><text x="${x(p.median_um) + 5}" y="14" class="sun">D₅₀</text>`;
    return `<div class="microChart"><svg viewBox="0 0 504 195" role="img" aria-label="Доли по числу частиц в логарифмических интервалах размера">${svg}</svg><small>Максимальная хорда D, мкм · логарифмическая шкала</small></div>`;
  }
  $("spectrum").onclick = () => {
    const { beam: b, shot } = view.data,
      p = b.spectrum;
    const gamma = p.source === "gamma";
    dialog(
      "Распределение по размерам",
      `<div class="microHead">${gamma ? "Гамма-распределение · k = " + fmt(p.gamma_k) : shot.case.toUpperCase() + " · полётные данные FAAM"} · по числу</div>` +
        histogram(p) +
        entry(
          "D₁₀ · D₅₀ · D₉₀",
          [p.d10_um, p.median_um, p.d90_um].map((d) => fmt(d, 1)).join(" · ") + " мкм",
        ) +
        entry("Диапазон модели", fmt(p.min_um, 1) + "–" + fmt(p.max_um, 1) + " мкм") +
        (gamma ? entry("Масштаб θ", fmt(p.theta_um, 2) + " мкм") : "") +
        entry("Крупнее 1 мм", num(100 * p.above_1mm, "%")) +
        entry("Крупнее 5 мм на миллиард", human(p.above_5mm * 1e9)) +
        entry("Крупнее 5 мм в пучке, ожидание", human(p.above_5mm * b.expected)) +
        entry("Масса льда в модели", fmt(p.iwc_mg_m3, 3) + " мг/м³") +
        entry("Оценка по данным полёта", fmt(p.observed_iwc_mg_m3, 3) + " мг/м³") +
        (gamma
          ? `<p>Плотность по числу пропорциональна Dᵏ⁻¹ exp(−D/θ). Масштаб θ найден по медиане после ограничения диапазона. Меньшее k при том же D₅₀ обычно даёт больше крупных частиц. Концентрация сохранена.</p><p>Предел 10 мм задан для эксперимента. Доли форм при D &gt; 1,5 мм перенесены из последней группы PHIPS. Эта часть спектра экстраполирована.</p>`
          : `<p>Исходные интервалы взяты из оптических зондов FAAM. Проекционный размер переводится в максимальную хорду с поправкой на ледность. Медиана делит популяцию пополам по числу частиц. Диапазон относится к выбранному полёту.</p>`) +
        "<h3>Готовые расчёты · VERIFY2, глубина 12</h3>" +
        [
          [124, 2],
          [124, 0.8],
          [180, 0.8],
        ]
          .map(
            ([m, k]) =>
              `<a href="/?example=gamma&median_um=${m}&gamma_k=${k}#beam">D₅₀ = ${m} мкм · k = ${fmt(k)} ↗</a>`,
          )
          .join("") +
        '<a href="/spectra.csv" download>Сравнение с полётным спектром · CSV ↓</a>',
    );
  };
  $("attenuation").onclick = () => {
    const b = view.data.beam,
      p = b.spectrum;
    dialog(
      "Ослабление и рассеяние",
      `<div class="microHead">Одно рассеяние на кристалле</div><p>Сейчас MBS-fast считает траектории внутри одной частицы. Для пучка на вкладке «Рассеяние» к однократному возврату добавляется отдельная оценка путей через несколько кристаллов.</p>
   <div class="formula">α ≈ 2 n ⟨A⟩ &nbsp; · &nbsp; τ = α L<br>T₂(l) = exp(−2 α l)</div>` +
        entry("Длина вдоль пучка", fmt(b.length_m, 2) + " м") +
        entry("Экстинкция α", fmt(p.ext_m_1 * 1000, 4) + " км⁻¹") +
        entry("Толщина τ в одну сторону", fmt(b.optical_depth, 6)) +
        entry("До дальнего края и обратно", num(b.two_way_far_transmission * 100, "%")) +
        entry("Среднее T₂ по отрезку", num(100 * b.mean_single_transmission, "%")) +
        `<p>Показана доля света, сохранившая прямой путь. При однородной среде l — путь от начала отрезка до кристалла. Площадь усреднена по изотропным поворотам. Для ориентированных пластинок и частиц сложной формы это приближение.</p>
   <p>В «Рассеянии» основные значения приведены без потерь. В строке «Фотоны с ослаблением в слое» каждая частица взвешена по своему T₂. Расчёт охватывает только выбранный отрезок.</p><p>Глубина трассировки меняет число взаимодействий с гранями одного тела. Отдельный расчёт пучка суммирует до 12 встреч с разными частицами с учётом поля зрения приёмника. В нём один разворот на 180° и малоугловые отклонения на обоих участках пути.</p><a href="/?example=multiple#beam">Посмотреть порядки рассеяния · 10 м ↗</a><a href="/?example=thick#beam">Пример с более плотным слоем · 150 м ↗</a>`,
    );
  };
  async function motion(pick = "selected", wind = null) {
    const { particles: p, beam: b } = view.data;
    const sizes = p.d_um.map((_, j) => j).sort((a, b) => p.d_um[a] - p.d_um[b]);
    const choices = [
      ["selected", "Выбранный", view.selected],
      ["min", "Минимум", sizes[0]],
      ["median", "Медиана", sizes[Math.floor(sizes.length / 2)]],
      ["max", "Максимум", sizes.at(-1)],
    ];
    const i = (choices.find((c) => c[0] === pick) ?? choices[0])[2];
    if (!p.id.length) return;
    const url = "/api/dynamics?" + query() + "&i=" + i;
    dialog("Гравитация и аэродинамика", '<div id="dynamics">Рассчитываем разгон…</div>');
    const el = $("dynamics");
    try {
      const r = await (await request(url)).json();
      if (!el.isConnected) return;
      const psd = b.spectrum;
      const speed = r.relative_down_m_s,
        t = r.time_s,
        n = t.length;
      const force = (x) => num(x * 1e9, " нН");
      const px = (j) => 39 + (429 * j) / (n - 1),
        py = (v) => 139 - 107 * v;
      const path = (values, scale, color) =>
        `<polyline points="${values.map((v, j) => px(j) + "," + py(v / scale)).join(" ")}" fill="none" stroke="${color}" stroke-width="2.4"/>`;
      el.innerHTML =
        `<div class="pickSize" role="group" aria-label="Размер в пробе">${choices.map(([key, label, idx]) => `<button data-pick="${key}" aria-pressed="${i === idx}">${label}</button>`).join("")}</div>
    <div class="microHead">${family(p.kind[i])} № ${p.id[i]} · ${fmt(p.d_um[i], 1)} мкм</div>
    ${p.d_um[i] > 1500 ? '<p class="sun">Крупная частица. Пропорции и площадь экстраполированы за пределы данных PHIPS.</p>' : ""}
    <div class="microChart">
    <svg viewBox="0 0 500 169" role="img" aria-label="Разгон и рост сопротивления до установившегося значения">
    ${[0, 0.5, 1].map((f) => `<path d="M39,${py(f)} H469" stroke="#324356"/><text x="34" text-anchor="end" y="${py(f) + 4}">${f * 100}%</text>`).join("")}
    ${path(speed, r.fall_m_s, "#64e2ed")}${path(r.drag_N, p.terminal_drag_N[i], "#f6bf7d")}
    <path id="cursor" stroke="#cfddeb" stroke-dasharray="4 3"/>
    <text x="39" y="157">0</text><text x="253" y="157" text-anchor="middle">${fmt(r.time95_s * 1000)} мс</text><text x="470" y="157" text-anchor="end">${fmt(1000 * t.at(-1))} мс</text></svg>
    <small><b>● Скорость оседания</b> &nbsp; <b class="sun">● Сила сопротивления</b> · доля предела</small></div>
    <div class="row"><label for="flightTime">Время от начала разгона</label><output id="releaseTime"></output></div><input id="flightTime" type="range" min="0" max="120" value="60"/>
    <div id="forcesNow"></div>
    <div class="row"><label for="draft">Поток воздуха w</label><output id="draftValue"></output></div>
    <input id="draft" type="range" min="-2" max="2" step="0.00001" value="${r.w_m_s}"/>
    <div class="ticks"><span>−2 м/с</span><button class="link" id="resetDraft">По данным полёта</button><span>+2 м/с</span></div>
    <div id="motionNow"></div>
    <h3>Весь слой · при исходном потоке</h3>` +
        entry("Средняя скорость оседания", fmt(psd.mean_fall_m_s, 3) + " м/с") +
        entry("Доля поднимающихся", fmt(100 * psd.fraction_rising, 1) + "%") +
        `<p>Ось z направлена вверх. В начале кристалл движется с воздухом. Сопротивление растёт до равновесия с тяжестью за вычетом выталкивающей силы. Через ${fmt(r.time95_s * 1000, 2)} мс достигнуто 95% предельной скорости относительно воздуха.</p>
    <div class="formula">m dvᶻ/dt = −mg + ρₐ Vg + Fᴅ<br>vᶻ → w − vₜ</div>
    <p>Диагностика для неизменной формы и средней площади проекции. Изменение потока здесь показывает движение кристалла. Оптическая сцена и MBS-fast используют исходные координаты. Чтобы рассчитать повороты кристаллов, выберите тип облака «Вращение в потоке». Столкновения исключены.</p>`;
      const draw = () => {
        const j = +$("flightTime").value,
          w = +$("draft").value;
        $("cursor").setAttribute("d", `M${px(j)},24 V141`);
        $("releaseTime").textContent = fmt(t[j] * 1000, 3) + " мс";
        $("draftValue").textContent = signed(w, 4) + " м/с";
        $("forcesNow").innerHTML =
          entry("Тяжесть ↓", force(p.gravity_N[i])) +
          entry("Выталкивающая сила ↑", force(p.buoyancy_N[i])) +
          entry("Сопротивление ↑", force(r.drag_N[j])) +
          entry("Ускорение по z", signed(r.az_m_s2[j], 4) + " м/с²") +
          entry("Скорость по z сейчас", signed(w - speed[j], 4) + " м/с");
        $("motionNow").innerHTML =
          entry("Предельное оседание vₜ", fmt(r.fall_m_s, 4) + " м/с") +
          entry("Установившаяся скорость по z", signed(w - r.fall_m_s, 4) + " м/с") +
          entry("Смещение за 60 с", signed(60 * w - r.fall_60_m, 2) + " м");
      };
      guideControls(el);
      if (wind !== null) $("draft").value = wind;
      for (const button of el.querySelectorAll("[data-pick]"))
        button.onclick = () => motion(button.dataset.pick, +$("draft").value);
      $("draft").oninput = $("flightTime").oninput = draw;
      $("resetDraft").onclick = () => {
        $("draft").value = r.w_m_s;
        draw();
      };
      draw();
    } catch (e) {
      el.textContent = e.message;
    }
  }
  $("forces").onclick = $("motionStrip").onclick = () => motion();
  function openFromLink() {
    const target = new URLSearchParams(location.search).get("show");
    if (target === "forces") motion(new URLSearchParams(location.search).get("pick") || "selected");
    else if (["spectrum", "attenuation"].includes(target)) $(target).click();
  }
  return { config, render, select, openFromLink };
}
