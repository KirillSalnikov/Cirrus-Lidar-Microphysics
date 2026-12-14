import { guideControls } from "./guidance.js";
export function rotationPlot({ $, fmt, sci, view, dialog, entry, select, mode, family, scatteringPage }) {
  const { rotation: series, particles: p, shot, patch } = view.data;
  const ids = p.id.map((_, i) => i).filter((i) => p.rotating[i]);
  if (!ids.length) return;
  const width = 486,
    last = series.at(-1),
    max = last.time_s || 1;
  const px = (t) => 38 + (434 * t) / max,
    py = (x) => 175 - 1.7 * x;
  const lines = [0, 30, 60, 90]
    .map(
      (t) =>
        `<path d="M38 ${py(t)}H472" stroke="#30455b"/><text x="29" y="${py(t) + 4}" text-anchor="end">${t}°</text>`,
    )
    .join("");
  const curves = ids
    .map(
      (i, j) =>
        `<polyline data-path="${j}" points="${series.map((r) => px(r.time_s) + "," + py(r.tilt_deg[j])).join(" ")}"/>`,
    )
    .join("");
  const choices = ids
    .map(
      (i, j) =>
        `<option value="${j}">${family(p.kind[i])} · ${fmt(p.d_um[i], 1)} мкм · № ${p.id[i]}</option>`,
    )
    .join("");
  dialog(
    "Вращение в потоке",
    `
   <div class="microHead">Наклон оси к вертикали · ${fmt(shot.rotation_s, 3)} с · сдвиг ${fmt(shot.shear, 2)} с⁻¹</div>
   ${shot.epsilon ? `<div class="pathMeta">Турбулентность ε = ${sci(shot.epsilon)} м²/с³ · поле № ${shot.flow_seed}</div>` : ""}
   <div class="select"><select id="trackParticle" aria-label="Кристалл для графика">${choices}</select></div>
   <svg id="rotationChart" role="img" aria-label="Изменение наклона всех вращающихся кристаллов с течением времени" viewBox="0 0 ${width} 204">
    ${lines}<g fill="none">${curves}</g>
    <text x="38" y="195">0 с</text><text x="472" y="195" text-anchor="end">${fmt(last.time_s, 3)} с</text>
    <path id="rotMark" stroke="#efbe7c" stroke-dasharray="3,3"/><circle r="4" fill="#efbe7c" id="rotPoint"/>
   </svg>
   <div class="row"><label for="rotFrame">Момент на графике</label><output id="rotTime"></output></div>
   <input id="rotFrame" type="range" min="0" max="${series.length - 1}" value="${series.length - 1}" step="1"/>
   <div id="rotDetails"></div>
   ${scatteringPage.active() ? "" : '<button id="findRotator" class="outline">Показать кристалл в пробе</button>'}
   <p>Пластинка лежит горизонтально при 0°, ось столбика горизонтальна при 90°. В конце опыта наклон ≤ 1° у ${patch.aligned_plates} из ${patch.eligible_plates} рассчитанных пластинок. Для сохранения ориентации в MBS-fast установите время вращения в панели облака.</p>
   <div class="formula">I⊥ dω/dt = Mпотока − ζω<br>dn/dt = ω × n</div>
   <p>Тяжесть поддерживает оседание. Обтекание льда создаёт вращающий момент, вязкость тормозит вращение. Сдвиг задаёт изменение горизонтальной скорости ветра с высотой. Начальная угловая скорость равна нулю.</p>
   <p>Меняются ориентации одиночных пластинок и сплошных столбиков при Re по полуоси ≤ 10. Момент оценён для сфероида. Скорость оседания задана по средней проекции. Размеры и центры частиц фиксированы. При ε > 0 локальные пульсации скорости и градиент ветра задаёт синтетическое поле из 32 волн. Учтена инерция при изменении скорости относительно воздуха. Координаты оптической пробы фиксированы. Столкновения и вращение вокруг оси симметрии опущены.</p>
   <a href="/turbulence">Влияние турбулентности и форма блика ↗</a>
   <a href="/?example=rotation#beam">Возврат после 0,25 с · ATLID 3° ↗</a>
   <a href="/?example=rotation&tilt=0#beam">Те же условия в надир ↗</a>
   <a href="/?example=rotation&shear=3#beam">Сдвиг 3 с⁻¹ · ATLID 3° ↗</a>
   <a href="https://arxiv.org/abs/2005.05634" target="_blank" rel="noopener">Jiang и др. · Момент сил ↗</a>
   <a href="https://arxiv.org/abs/2007.11530" target="_blank" rel="noopener">Gustavsson и др. · Ориентация кристаллов ↗</a>`,
  );
  const picker = $("trackParticle");
  picker.value = Math.max(0, ids.indexOf(view.selected));
  function draw() {
    const j = +picker.value,
      i = ids[j],
      r = series[+$("rotFrame").value];
    $("rotTime").textContent = fmt(r.time_s * 1000, 2) + " мс";
    $("rotMark").setAttribute("d", `M${px(r.time_s)},17 V175`);
    $("rotPoint").setAttribute("cx", px(r.time_s));
    $("rotPoint").setAttribute("cy", py(r.tilt_deg[j]));
    document
      .querySelectorAll("[data-path]")
      .forEach((el) => el.classList.toggle("chosen", +el.dataset.path === j));
    $("rotDetails").innerHTML =
      entry("Наклон в начале", fmt(series[0].tilt_deg[j], 3) + "°") +
      entry("Текущий наклон", fmt(r.tilt_deg[j], 5) + "°") +
      entry("Угловая скорость", fmt(r.speed_rad_s[j], 4) + " рад/с") +
      (r.slip_m_s
        ? entry("Пульсация воздуха |u′|", fmt(1000 * r.air_fluctuation_m_s[j], 3) + " мм/с") +
          entry("Скорость относительно воздуха", fmt(r.slip_m_s[j], 5) + " м/с") +
          entry("Наклон скорости к вертикали", fmt(r.slip_tilt_deg[j], 4) + "°") +
          entry("Норма градиента", fmt(r.gradient_norm_s_1[j], 3) + " с⁻¹")
        : "") +
      entry("Суммарный момент", sci(r.torque_Nm[j]) + " Н·м") +
      entry("Момент инерции", sci(p.inertia_kg_m2[i]) + " кг·м²") +
      entry("Re по полуоси", fmt(p.rotation_Re[i], 4)) +
      (p.rotation_extrapolated[i]
        ? '<div class="modelNote">Форма или число Рейнольдса вне таблицы. Использовано крайнее значение коэффициента.</div>'
        : "");
  }
  $("rotFrame").oninput = picker.onchange = draw;
  $("rotationChart").onclick = (e) => {
    const rect = $("rotationChart").getBoundingClientRect();
    const t = (((e.clientX - rect.x) * width) / rect.width - 38) / 434;
    $("rotFrame").value = Math.round(t * (series.length - 1));
    draw();
  };
  if ($("findRotator"))
    $("findRotator").onclick = () => {
      $("modal").close();
      mode("patch");
      select(ids[+picker.value]);
    };
  draw();
}

export function transferPanel({ $, r, fmt, val, dialog, entry }) {
  const panel = $("transferPanel"),
    m = r.multiple_scattering;
  panel.hidden = !m;
  if (!m) return;
  const number = (x) =>
    x == null
      ? "—"
      : x === 0
        ? "0"
        : Math.abs(x) < 0.001
          ? val(x)
          : x.toLocaleString("ru-RU", { maximumSignificantDigits: 5 });
  const hasEnergy = m.photons_range != null;
  const unit = hasEnergy ? "фотонов за импульс" : "доля энергии";
  const measure = (value, photons) =>
    hasEnergy
      ? photons[0] === photons[1]
        ? number(photons[0])
        : photons.map(number).join(" – ")
      : number(value);
  const show = (x) => measure(x.received_fraction, x.photons_range);
  const pct = (x) => (x == null ? "—" : number(100 * x) + " %");
  const warnings = [];
  if (r.meta.shot?.cloud && r.meta.shot.cloud !== "isotropic")
    warnings.push(
      "При узком блике замена матрицы её значением при 180° может как завысить, так и занизить повторное рассеяние.",
    );
  if (r.beam.optical_depth > 0.5)
    warnings.push("Для плотного слоя возрастает роль широкоугольных путей. Они здесь исключены.");
  if (m.tail_fraction_bound > 0.001 * m.received_fraction)
    warnings.push("Остаток после 12-го порядка может быть существенным.");
  panel.innerHTML = `<div class="sectionLine"><h2>Возврат с ослаблением</h2><button class="link" id="openOrders">Все порядки ↗</button></div>
 <div class="pathMeta">Пучок · ${fmt(r.beam.length_m, 2)} м · τ = ${fmt(r.beam.optical_depth, 5)} · ${unit}</div>
 <div class="orderValues" aria-live="polite">
 <div>Однократный<b>${show(m.orders[0])}</b></div>
 <div>Дополнительно<b id="pathExtra"></b></div>
 <div>Всего<b id="pathSum"></b></div>
 <div>Доля повторных<b id="pathShare"></b></div></div>
 <div class="orderBar"><div id="directBar"></div></div>
 <div class="row"><label for="maxOrder">Число кристаллов на пути до приёмника</label><output id="orderText"></output></div>
 <input id="maxOrder" type="range" min="1" max="${m.max_order}" step="1" value="${m.max_order}"/>
 <div class="pathMeta">Один разворот по MBS-fast и малоугловые отклонения на обоих участках пути. Верхние показатели и график дальности даны без потерь.</div>
 ${warnings.map((w) => `<div class="modelNote">${w}</div>`).join("")}`;
  if (r.plate_cone)
    panel.insertAdjacentHTML(
      "beforeend",
      `<div id="plateCone" class="pathMeta">Пластинка → второй кристалл → апертура. При постоянном M₁₁ получаем ${number(r.plate_cone.flat)}, по угловой сетке — ${number(r.plate_cone.angular)} фотонов за импульс. Это отдельная проверка без поляризации. В сумму для +Q она не входит.</div>`,
    );
  if (r.meta.shot?.cloud === "dynamic")
    panel.insertAdjacentHTML(
      "beforeend",
      `<a class="link" href="/turbulence?epsilon=${r.meta.shot.epsilon ?? 0}#cone">Угловая зависимость M₁₁ в надир ↗</a>`,
    );
  const update = () => {
    const k = +$("maxOrder").value;
    const sum = (i) => m.orders.slice(i, k).reduce((a, v) => a + v.received_fraction, 0);
    const showSum = (i) =>
      measure(
        sum(i),
        hasEnergy
          ? [0, 1].map((j) => m.orders.slice(i, k).reduce((a, v) => a + v.photons_range[j], 0))
          : null,
      );
    const total = sum(0),
      part = total ? sum(1) / total : null;
    $("orderText").textContent = k === 1 ? "1" : "1–" + k;
    $("pathSum").innerHTML = showSum(0);
    $("pathExtra").innerHTML = showSum(1);
    $("pathShare").innerHTML = pct(part);
    $("directBar").style.width = (1 - (part ?? 0)) * 100 + "%";
  };
  guideControls(panel);
  $("maxOrder").oninput = update;
  update();
  $("openOrders").onclick = () =>
    dialog(
      "Порядки рассеяния",
      `
    <div class="microHead">${unit} · отрезок ${fmt(r.beam.length_m)} м</div>
    <div class="ordersTable"><b>Порядок</b><b>Вклад</b><b>Доля</b>${m.orders.map((v) => `<span>${v.order}</span><span>${show(v)}</span><span>${pct(v.share)}</span>`).join("")}</div>
    ${entry("Всего, 1–12", show(m))}${entry("Оценка сверху для 13+", measure(m.tail_fraction_bound, m.tail_photons_bound))}
    <p>Первый порядок — отражение на одном кристалле с потерями на прямом пути. Во втором добавлено одно отклонение до или после отражения. Каждый следующий порядок добавляет ещё одну встречу с частицей.</p>
    <p>На каждую дальность приходится ${fmt(m.sobol_paths)} вариантов малоуглового пути для каждого дополнительного порядка. Модель учитывает размеры частиц, длину волны и попадание в поле зрения. Граница остатка относится только к этой модели.</p>
    <p>Обратное рассеяние берётся из матрицы MBS-fast при 180°. Прямое рассеяние приближено гауссовым пиком без изменения поляризации. Не учитываются широкоугольные цепочки, уширение импульса и неоднородность среды. Глубина трассировки задаёт взаимодействия с гранями одного тела.</p>
    <a href="/?example=multiple#beam">Полётный спектр · 10 м ↗</a>
    <a href="/?example=long#beam">Полётный спектр · 150 м ↗</a>
    <a href="/?example=thick#beam">Широкий гамма-спектр · 150 м ↗</a>
    <a href="/transfer.csv" download>Шесть готовых расчётов · CSV ↓</a>
    <a href="https://doi.org/10.1175/2008JAS2642.1" target="_blank" rel="noopener">Hogan (2008) · Малоугловое рассеяние ↗</a>`,
    );
}
