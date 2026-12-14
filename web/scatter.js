import { transferPanel } from "./dynamics.js";
import { openStudy } from "./depth.js";
// Results of the external solver. Plot only values returned by MBS-fast.
const cyan = "#65e6ed",
  gold = "#edb572";
const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const glyphs = "⁰¹²³⁴⁵⁶⁷⁸⁹";
const pow = (n) =>
  "10" +
  String(n)
    .split("")
    .map((v) => (v === "-" ? "⁻" : glyphs[+v]))
    .join("");
const compact = (x) => x.toLocaleString("ru-RU", { maximumSignificantDigits: 3 });
export function scattering({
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
  solver,
  family,
}) {
  let scope = location.hash === "#beam" ? "beam" : "patch",
    showStudy = false,
    sampler = "guided",
    rev = 0,
    jobId = null,
    result = null,
    busy = false,
    ready = false,
    loading = false;
  let point = 180,
    norm = true,
    slot = 0,
    chart = null;
  const page = $("scattering"),
    run = $("runScatter"),
    canvas = $("curve");
  const active = () => !page.hidden;
  const depth = () => Number($("bounces").value);
  const accuracy = () => $("accuracy").value;
  const count = () => Number($("sampleSize").value);
  const seconds = (x) =>
    x < 60 ? Math.max(1, Math.round(x)) + " с" : Math.floor(x / 60) + " мин " + Math.floor(x % 60) + " с";
  const modeName = () =>
    scope === "crystal" ? "Кристалл" : scope === "patch" ? "Куб 20 см" : "Весь отрезок";
  const val = (x) =>
    x == null ? "—" : x === 0 ? "0" : Math.abs(x) < 0.01 || Math.abs(x) >= 1e5 ? sci(x) : compact(x);
  const range = (x) => (!x ? "нет данных" : x[0] === x[1] ? val(x[0]) : val(x[0]) + " – " + val(x[1]));
  const fraction = (x) => (x === null ? "—" : fmt(100 * x, 2) + " %");
  function blank(title, text) {
    $("blank").hidden = false;
    $("measured").hidden = true;
    $("blankTitle").textContent = title;
    $("blankInfo").textContent = text;
  }
  function changed() {
    ready = true;
    if (active()) refresh();
    else if (scope === "crystal") reset();
  }
  function pending() {
    ready = false;
    reset();
    if (active()) {
      run.disabled = true;
      blank("Обновление пробы", "Получаем геометрию кристаллов…");
    }
  }
  function reset() {
    if ($("depthStudy") && $("modal").open) $("modal").close();
    $("openStudy").disabled = true;
    ++rev;
    if (jobId && busy) post("/api/cancel/" + jobId).catch(() => {});
    result = null;
    jobId = null;
    busy = false;
    loading = false;
    run.classList.remove("stop");
    $("origin").textContent = "";
    $("scatterProgress").hidden = true;
  }
  function target() {
    const { patch, particles: p } = view.data;
    const source =
      scope === "crystal"
        ? patch.count
          ? "№ " + p.id[view.selected] + " · " + family(p.kind[view.selected])
          : "Проба пуста"
        : scope === "patch"
          ? patch.in_core + " из " + patch.count + " в пучке"
          : fmt(count()) + " представителей · " + fmt(view.data.beam.length_m) + " м";
    $("sizeControl").hidden = scope !== "beam";
    $("samplingRow").hidden = scope !== "beam";
    $("sampleDetails").textContent = {
      uniform: "Ориентации облака, равные веса",
      orientation: "Те же частицы, чаще у рёбер и нормалей",
      guided: "Ориентации, размер и освещение",
    }[sampler];
    const info = solver();
    $("engineName").textContent =
      info.engine === "worker"
        ? "MBS-fast · CPU × " + info.workers
        : info.engine === "cli"
          ? "MBS-fast · CLI"
          : "MBS-fast · архив";
    const hints = [];
    const psd = view.data.beam.spectrum;
    if (psd.source === "gamma")
      hints.push(
        `Гамма-распределение · D₅₀ = ${fmt(psd.median_um)} мкм · k = ${fmt(psd.gamma_k)}. Ледность ${fmt(psd.iwc_mg_m3)} мг/м³.`,
      );
    if (view.data.beam.optical_depth > 0.1)
      hints.push(
        "Заметное ослабление на этом отрезке. В режиме «Пучок» доступна оценка малоуглового переноса.",
      );
    if (view.data.shot.scan)
      hints.push(
        "Сканирование " +
          fmt(view.data.shot.scan, 3) +
          "° поперёк орбиты. Полный угол от надира " +
          fmt(view.data.beam.off_nadir_deg, 3) +
          "°.",
      );
    if (view.data.shot.cloud === "dynamic")
      hints.push(
        "Углы после " +
          fmt(view.data.shot.rotation_s, 3) +
          " с вращения при сдвиге " +
          fmt(view.data.shot.shear) +
          " с⁻¹. Центры кристаллов фиксированы.",
      );
    if (view.data.shot.epsilon)
      hints.push(
        `Турбулентность ε = ${view.data.shot.epsilon.toExponential(0)} м²/с³ · поле № ${view.data.shot.flow_seed}.`,
      );
    if (view.data.shot.cloud === "horizontal")
      hints.push(
        "Угол у облака " +
          fmt(view.data.beam.incidence_deg, 2) +
          "°. " +
          (scope === "beam"
            ? "Доля пластинок в выборке может отличаться от физической. Вклад учитывает веса."
            : "В пробе ориентировано " +
              patch.aligned_plates +
              " из " +
              patch.eligible_plates +
              " подходящих пластинок."),
      );
    if (accuracy() === "fast")
      hints.push("У выпуклых кристаллов объединены плоские грани. Порог отсечения слабых лучей 10⁻⁷.");
    if (scope === "beam" && count() < 12000)
      hints.push(
        "Малая выборка может пропустить сильные отражения. При увеличении выборки готовые матрицы сохраняются.",
      );
    $("speedHint").hidden = !hints.length;
    $("speedHint").textContent = hints.join(" ");
    $("target").textContent = instrument().name + " · " + fmt(laser().nm, 3) + " нм  /  " + source;
    $("probeControl").disabled = scope === "beam";
    $("probeControl").title =
      scope === "beam" ? "Смещение локальной пробы не меняет статистику пучка" : "Выбрать положение пробы";
  }
  function refresh() {
    reset();
    if (!ready || !view.data) return;
    target();
    run.disabled = false;
    run.textContent = "Рассчитать";
    $("footnote").textContent = "MBS-fast · идеальная апертура";
    if (scope === "patch" && !view.data.patch.in_core) {
      blank("В контуре нет кристаллов", "Сместите пробу ближе к оси или выберите весь пучок.");
      run.disabled = true;
      return;
    }
    if (scope === "crystal" && !view.data.patch.count) {
      blank("Нет кристаллов", "Выберите другой участок.");
      run.disabled = true;
      return;
    }
    blank(
      modeName(),
      scope === "beam"
        ? "MBS-fast рассчитает " +
            fmt(count()) +
            " ориентаций на 0° и 180°. Число представителей можно менять без повторной трассировки уже рассчитанных частиц."
        : scope === "patch"
          ? "Для кристаллов внутри контура будет рассчитана матрица на 181 угле. Ориентации и координаты сохраняются."
          : "Выберите частицу на вкладке «Облако» или запустите расчёт для выбранной ориентации.",
    );
    calculate(true);
  }
  async function post(url) {
    const response = await fetch(url, { method: "POST", headers: { "X-Cirrus-Action": "scatter" } });
    const data = await response.json();
    if (!response.ok) throw new Error(data.message || "Не удалось запустить MBS-fast.");
    return data;
  }
  async function calculate(saved) {
    if (busy || loading || !ready) return;
    const version = ++rev;
    loading = true;
    run.disabled = true;
    const q = query();
    q.set("scope", scope);
    q.set("depth", depth());
    q.set("mode", accuracy());
    if (scope === "beam") {
      q.set("count", count());
      q.set("sampling", sampler);
    }
    q.set("i", view.selected);
    q.set("saved", saved ? 1 : 0);
    try {
      let job = await post("/api/scatter?" + q);
      if (version !== rev) {
        if (!saved && job.state === "running") post("/api/cancel/" + job.id).catch(() => {});
        return;
      }
      jobId = job.id;
      if (job.saved_only === false) saved = false;
      busy = job.state === "running";
      loading = false;
      while (job.state === "running") {
        if (!saved) {
          run.disabled = false;
          run.textContent = "Отменить";
          run.classList.add("stop");
          $("scatterProgress").hidden = false;
          $("scatterProgress").max = Math.max(1, job.count);
          $("scatterProgress").value = job.completed;
          const eta = job.eta_seconds > 0 ? " · ещё ≈ " + seconds(job.eta_seconds) : "";
          $("origin").textContent = job.count
            ? fmt(job.completed) + " / " + fmt(job.count) + eta
            : "Подготовка";
          blank(
            "Расчёт в MBS-fast",
            (job.reused ? "Повторно использовано матриц — " + fmt(job.reused) + ". " : "") +
              "При отмене готовые матрицы останутся в локальном кэше. Расчёт можно продолжить с теми же настройками.",
          );
        }
        await pause(saved ? 115 : 420);
        if (version !== rev) return;
        const resp = await fetch("/api/scatter/" + jobId);
        if (!resp.ok) throw Error("Расчёт недоступен. Запустите ещё раз.");
        job = await resp.json();
        if (version !== rev) return;
      }
      if (job.state === "error") throw Error(job.message);
      if (job.state === "idle" && job.reused)
        $("origin").textContent = "В кэше " + fmt(job.reused) + " из " + fmt(job.count);
      if (job.state === "done") {
        result = job.result;
        point = 180;
        slot = 0;
        const stats = result.meta.execution;
        $("origin").textContent =
          job.source === "reference"
            ? "✓ Контрольный расчёт"
            : job.source === "cache"
              ? "✓ Из кэша · " + fmt(stats.reused)
              : "✓ " +
                fmt(stats.seconds, 2) +
                " с" +
                (stats.reused ? " · из кэша " + fmt(stats.reused) : " · рассчитано " + fmt(stats.computed));
        render();
        return;
      }
      if (job.state === "cancelled") {
        $("origin").textContent = "";
        blank(
          "Расчёт остановлен",
          "Готовые матрицы сохранены для продолжения. Нажмите «Рассчитать» с теми же настройками.",
        );
      }
    } catch (error) {
      if (version !== rev) return;
      $("origin").textContent = "";
      if (!saved) blank("Расчёт не завершён", error.message);
    } finally {
      if (version === rev) {
        loading = false;
        busy = false;
        $("openStudy").disabled = false;
        run.disabled = false;
        run.classList.remove("stop");
        $("scatterProgress").hidden = true;
        run.innerHTML = result ? svg("download") + "Результаты ZIP" : "Рассчитать";
        if (showStudy && active() && scope === "beam") {
          showStudy = false;
          $("openStudy").click();
        }
      }
    }
  }
  function render() {
    const r = result;
    if (!r.count) {
      blank("Проба пуста", "Смените участок.");
      return;
    }
    $("blank").hidden = true;
    $("measured").hidden = false;
    const optics = r.scice_optics;
    $("currentScice").hidden = !optics;
    if (optics) {
      const p = r.beam.spectrum;
      const query = new URLSearchParams({
        preset: "beam",
        case: r.meta.shot.case,
        nm: r.source_nm,
        count: r.count,
        n: p.number_m3,
        d0: p.median_um,
        k0: p.gamma_k ?? 0,
        geo: 1000 * p.ext_m_1,
        beta: optics.m11 * p.number_m3 * 1e-9,
        delta: optics.delta,
        iwc: p.iwc_mg_m3,
      });
      $("currentScice").href = "/scice?" + query;
    }
    transferPanel({ $, r, fmt, val, dialog, entry });
    $("receiving").innerHTML = [
      stat("", "M₁₁ на 180°", val(r.angular_mean_um2_sr.at(-1)[0][0]), "мкм²/ср"),
      stat("", "Деполяризация", r.depolarization === null ? "—" : val(100 * r.depolarization), "%"),
      stat(
        "",
        r.photons_range ? (scope === "beam" ? "Фотонов от ядра пучка" : "Фотонов на апертуре") : "Доля энергии",
        r.photons_range ? range(r.photons_range) : val(r.received_fraction),
        "",
      ),
      scope === "beam"
        ? stat("", "Ошибка выборки", r.relative_mc_error === null ? "—" : val(100 * r.relative_mc_error), "%")
        : stat("", "В поле приёма", fmt(r.accepted), "из " + fmt(r.count)),
    ].join("");
    $("curveTitle").textContent = scope === "beam" ? "Возврат по дальности" : "Рассеяние в сечении φ = 0°";
    $("back").hidden = scope === "beam";
    $("rankNote").textContent =
      scope === "patch" ? "Нажмите для выбора" : scope === "beam" ? "Представители" : "";
    const peak = r.top[0]?.share || 1;
    let ranking;
    if (scope === "crystal") {
      ranking =
        entry("Частица", "№ " + r.selected_id) +
        entry("Контур", r.selected_in_core ? "Внутри" : "Вне ядра · хвост пучка") +
        entry("Dₘₐₓ", fmt(view.data.particles.d_um[view.selected]) + " мкм") +
        entry(
          "Относительная плотность энергии",
          fraction(view.data.particles.relative_fluence[view.selected]),
        ) +
        '<button class="link" id="locate">Выбрать на сцене ↗</button>';
    } else {
      let tag = scope === "patch" ? "button" : "div";
      ranking = r.top
        .slice(0, 5)
        .map(
          (v) =>
            `<${tag} class="rankRow" data-i="${v.index}"><span>${family(v.kind)}</span><small>№ ${v.id}</small><b><i style="width:${(v.share / peak) * 100}%"></i></b><strong>${fraction(v.share)}</strong></${tag}>`,
        )
        .join("");
      if (!ranking) ranking = "<p>Вклад в приём равен нулю. Проверьте положение пробы и поле зрения.</p>";
    }
    $("ranking").innerHTML = ranking;
    if ($("locate"))
      $("locate").onclick = () => {
        show(false);
        mode("patch");
      };
    document.querySelectorAll("button.rankRow").forEach(
      (button) =>
        (button.onclick = () => {
          scope = "crystal";
          pressed();
          select(+button.dataset.i);
        }),
    );
    $("signals").innerHTML =
      entry("Параллельная доля", val(r.co_fraction)) +
      entry("Поперечная доля", val(r.cross_fraction)) +
      (r.aligned_plates ? entry("Вклад ориентированных", fraction(r.aligned_plates.share)) : "") +
      entry("Энергия, Дж", range(r.received_J_range)) +
      entry(scope === "beam" ? "Ядро с ослаблением, фотонов" : "Фотоны с ослаблением в слое", range(r.segment_single_scattering.photons_range)) +
      (r.uniform_full_fov?.photons_range
        ? entry("Всё поле зрения, фотонов", range(r.uniform_full_fov.photons_range)) +
          entry("С ослаблением в слое, фотонов", range(r.uniform_full_fov.segment_photons_range)) +
          entry("Всё поле / ядро · интеграл", fmt(r.uniform_full_fov.ratio_to_core, 4))
        : "") +
      entry("Оптическая толщина τ", val(r.beam.optical_depth)) +
      (r.beta_linear_m_sr != null ? entry("β (+Q), Мм⁻¹ ср⁻¹", fmt(r.beta_linear_m_sr * 1e6, 3)) : "") +
      (r.beta_unpolarized_m_sr !== null
        ? entry("β₁₁, м⁻¹ ср⁻¹", val(r.beta_unpolarized_m_sr))
        : entry("Доля импульса", val(r.received_fraction))) +
      entry("n + iκ", fmt(r.meta.refractive_index[0], 7) + " + i·" + sci(r.meta.refractive_index[1]));
    $("precision").hidden = scope !== "beam";
    if (scope === "beam") {
      $("samplingStats").innerHTML =
        entry("Эффективное число вкладов", val(r.effective_contributors)) +
        entry("Крупнейший вклад", fraction(r.top[0]?.share ?? null)) +
        entry(
          "Ст. ошибка деполяризации",
          r.depolarization_se == null ? "—" : fmt(100 * r.depolarization_se, 2) + " п. п.",
        ) +
        entry("Сумма весов / nV", fmt(r.weight_ratio, 4)) +
        entry("Оценка числа частиц", val(r.represented_count)) +
        entry("В поле приёма", fmt(r.accepted) + " из " + fmt(r.count));
      prefix = r.convergence.length - 1;
      convergence();
      slot = r.range_fractions
        .map(([a, b]) => a + b)
        .reduce((best, x, i, arr) => (x > arr[best] ? i : best), 0);
    }
    showMatrix();
    draw();
  }
  function showMatrix() {
    const m = scope === "beam" ? result.angular_mean_um2_sr.at(-1) : result.angular_mean_um2_sr[point];
    $("angle").textContent = "θ = " + point + "°";
    $("mueller").className = norm ? "" : "raw";
    $("mueller").innerHTML = m
      .flat()
      .map((x, i) => {
        const rel = m[0][0] ? x / m[0][0] : 0;
        const tint = x >= 0 ? "37,178,201" : "222,138,76";
        const text = norm
          ? m[0][0]
            ? fmt(rel, 3)
            : "—"
          : Math.abs(x) >= 1e4 || Math.abs(x) < 0.01
            ? x.toExponential(1).replace(".", ",")
            : fmt(x, 2);
        const ij = Math.floor(i / 4) + 1 + "" + ((i % 4) + 1);
        return `<div title="M${ij} = ${x.toPrecision(6)} мкм²/ср" style="background:rgba(${tint},${0.07 + 0.66 * Math.sqrt(Math.abs(rel))})"><small>${ij}</small>${text}</div>`;
      })
      .join("");
    $("units").textContent = norm ? "M / M₁₁ ⇄" : "мкм²/ср ⇄";
  }
  function draw() {
    if (!active() || !result || !result.count) return;
    const w = canvas.clientWidth,
      h = canvas.clientHeight;
    if (!w || !h) return;
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
    const c = canvas.getContext("2d");
    c.scale(ratio, ratio);
    const left = 43,
      top = 12,
      W = w - left - 19,
      H = h - top - 26;
    if (W <= 0 || H <= 0) return;
    c.font = "11px Arial";
    c.textBaseline = "middle";
    const isBeam = scope === "beam",
      idx = isBeam ? slot : point;
    const values = isBeam
      ? result.range_fractions.map(([a, b]) => a + b)
      : result.angular_mean_um2_sr.map((m) => m[0][0]);
    const high = Math.ceil(Math.log10(Math.max(...values, 1e-40))),
      low = isBeam ? high - 5 : Math.floor(Math.log10(Math.min(...values.filter((v) => v > 0))));
    const y = (v) => top + H * (1 - (Math.log10(Math.max(v, 10 ** low)) - low) / Math.max(1, high - low));
    const x = (i) => left + (W * (i + (isBeam ? 0.5 : 0))) / (isBeam ? 40 : 180);
    const edge = result.range_edges_m;
    chart = { left, W };
    function line(a, b, d, e, color, lw = 1) {
      c.strokeStyle = color;
      c.lineWidth = lw;
      c.beginPath();
      c.moveTo(a, b);
      c.lineTo(d, e);
      c.stroke();
    }
    c.textAlign = "right";
    c.fillStyle = "#9bb2c9";
    for (let j = high; j >= low; j -= Math.max(1, Math.ceil((high - low) / 6))) {
      const k = y(10 ** j);
      line(left, k, left + W, k, "#27394b");
      c.fillText(pow(j), left - 8, k);
    }
    c.textAlign = "center";
    const ticks = isBeam ? 4 : w < 370 ? 3 : 6;
    for (let i = 0; i <= ticks; i++) {
      const a = left + (W * i) / ticks;
      line(a, top, a, top + H, "#27394b");
      c.fillText(isBeam ? fmt(edge[(i * 40) / ticks], 1) : (180 * i) / ticks + "°", a, top + H + 15);
    }
    if (isBeam) {
      result.range_fractions.forEach(([a, b], i) => {
        for (let [v, k, tint] of [
          [a, 0, cyan],
          [b, 1, gold],
        ]) {
          let height = top + H - y(v);
          c.fillStyle = tint;
          c.globalAlpha = i === idx ? 1 : 0.72;
          c.fillRect(x(i) + (W * (k - 0.98)) / 100, y(v), Math.max(W / 121, 1), height);
        }
      });
      c.globalAlpha = 1;
      $("cursorValue").textContent =
        fmt((edge[idx] + edge[idx + 1]) / 2, 2) +
        " м · " +
        compact((values[idx] / result.received_fraction) * 100 || 0) +
        " %";
      $("chartNote").innerHTML =
        "<span><b><em></em>∥</b><b><em></em>⊥</b></span>Доля импульса по 40 интервалам, м";
    } else {
      c.lineWidth = 1.6;
      c.strokeStyle = cyan;
      c.lineJoin = "round";
      c.beginPath();
      values.forEach((v, i) => c.lineTo(x(i), y(v)));
      c.stroke();
      c.lineTo(left + W, top + H);
      c.lineTo(left, top + H);
      c.closePath();
      let g = c.createLinearGradient(0, top, 0, H + top);
      g.addColorStop(0, "#2fdbe44a");
      g.addColorStop(1, "#2fdbe406");
      c.fillStyle = g;
      c.fill();
      $("cursorValue").innerHTML = val(values[idx]) + " мкм²/ср";
      $("chartNote").innerHTML =
        "<b><em></em> M₁₁ · логарифмическая шкала</b><span>Выберите угол на графике</span>";
    }
    const X = x(idx),
      Y = y(values[idx]);
    c.setLineDash([3, 3]);
    line(X, top, X, top + H, "#bdedff99");
    c.setLineDash([]);
    c.beginPath();
    c.arc(X, Y, 4, 0, Math.PI * 2);
    c.fillStyle = "#0a1a2a";
    c.fill();
    c.strokeStyle = cyan;
    c.lineWidth = 2;
    c.stroke();
  }
  function pick(e) {
    if (!result || !chart) return;
    const a = Math.min(1, Math.max(0, (e.offsetX - chart.left) / chart.W));
    if (scope === "beam") slot = Math.min(39, Math.floor(a * 40));
    else {
      point = Math.round(a * 180);
      showMatrix();
    }
    draw();
  }
  canvas.onpointermove = (e) => {
    if (e.buttons === 1) pick(e);
  };
  canvas.onpointerdown = pick;
  canvas.onkeydown = (e) => {
    if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
    e.preventDefault();
    const delta = e.key === "ArrowRight" ? 1 : -1;
    if (scope === "beam") slot = Math.max(0, Math.min(39, slot + delta));
    else {
      point = Math.max(0, Math.min(180, point + delta));
      showMatrix();
    }
    draw();
  };
  new ResizeObserver(draw).observe(canvas);
  let prefix = 0,
    pickPosition = null;
  const samples = $("samplePlot");
  function convergence() {
    const data = result?.convergence;
    if (!active() || scope !== "beam" || !data?.length || !samples.clientWidth) return;
    const w = samples.clientWidth,
      h = samples.clientHeight;
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    samples.width = Math.round(w * ratio);
    samples.height = Math.round(h * ratio);
    const ctx = samples.getContext("2d");
    ctx.scale(ratio, ratio);
    const left = 38,
      right = w - 17,
      bottom = h - 23,
      top = 16;
    const high = Math.max(1e-40, ...data.map((p) => p.received_fraction + p.standard_error));
    const exp = Math.floor(Math.log10(high)),
      unit = 10 ** exp;
    const ceil = (Math.ceil((high / unit) * 2) * unit) / 2;
    const X = (p) => left + ((right - left) * p.count) / result.count,
      Y = (value) => bottom - ((bottom - top) * Math.max(0, value)) / ceil;
    ctx.font = "11px Arial";
    ctx.fillStyle = "#a5bbd1";
    ctx.strokeStyle = "#263b4f";
    ctx.textAlign = "right";
    ctx.fillText("× " + pow(exp), left + 16, 10);
    for (let i = 0; i <= 4; i++) {
      const y = Y((ceil * i) / 4);
      ctx.beginPath();
      ctx.moveTo(left, y);
      ctx.lineTo(right, y);
      ctx.stroke();
      ctx.fillText(fmt((ceil * i) / 4 / unit, 2), left - 6, y + 4);
    }
    ctx.textAlign = "center";
    for (let i = 0; i <= 4; i++) {
      ctx.fillText(fmt(Math.round((result.count * i) / 4)), left + ((right - left) * i) / 4, bottom + 17);
    }
    const band = (p, sign) => ctx.lineTo(X(p), Y(p.received_fraction + sign * p.standard_error));
    ctx.beginPath();
    data.forEach((p) => band(p, 1));
    data
      .slice()
      .reverse()
      .forEach((p) => band(p, -1));
    ctx.closePath();
    ctx.fillStyle = "#5ddce22b";
    ctx.fill();
    ctx.strokeStyle = cyan;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    data.forEach((p) => band(p, 0));
    ctx.stroke();
    const p = data[prefix];
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(X(p), top);
    ctx.lineTo(X(p), bottom);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.arc(X(p), Y(p.received_fraction), 4, 0, Math.PI * 2);
    ctx.fillStyle = "#0a1421";
    ctx.fill();
    ctx.stroke();
    const se =
      p.received_fraction > 0 && p.standard_error != null
        ? fraction(p.standard_error / p.received_fraction)
        : "—";
    $("sampleReadout").innerHTML = "N = " + fmt(p.count) + " · " + val(p.received_fraction) + " ± " + se;
    pickPosition = (x) => {
      const count = (result.count * (x - left)) / (right - left);
      prefix = data.reduce(
        (best, p, i) => (Math.abs(p.count - count) < Math.abs(data[best].count - count) ? i : best),
        0,
      );
      convergence();
    };
  }
  samples.onpointerdown = (e) => pickPosition?.(e.offsetX);
  samples.onpointermove = (e) => {
    if (e.pointerType === "mouse" || e.buttons === 1) pickPosition?.(e.offsetX);
  };
  samples.onkeydown = (e) => {
    if (!result || !["ArrowLeft", "ArrowRight"].includes(e.key)) return;
    e.preventDefault();
    prefix = Math.min(result.convergence.length - 1, Math.max(0, prefix + (e.key === "ArrowLeft" ? -1 : 1)));
    convergence();
  };
  new ResizeObserver(convergence).observe(samples);
  function help() {
    dialog(
      "Рассеяние и перенос",
      `<p>Расчёт MBS-fast выполняется при фиксированной ориентации. Модель пучка сочетает матрицу обратного рассеяния кристалла и до 11 дополнительных отклонений на других кристаллах на пути туда и обратно. Число кристаллов задаётся в блоке «Возврат с ослаблением». Для одиночного кристалла и локальной пробы вычисляется первый порядок. Основные показатели даны без потерь. Отдельная строка показывает вклад однократного рассеяния с ослаблением на пути туда и обратно только в выбранном отрезке. Глубина 0–12 ограничивает трассировку внутри кристалла. Для вышедшего сквозь выпуклую призму пути глубина d ≥ 1 допускает до d − 1 внутренних отражений. У сложных форм возможны повторные попадания на другие грани. Амплитуды внутри частицы складываются когерентно. Между частицами суммируются интенсивности.</p>
   <h3>Выборка пучка</h3><p>Обычная выборка воспроизводит выбранное распределение ориентаций. Метод «Ориентации» сохраняет размеры и координаты, но чаще проверяет падение поперёк рёбер и вдоль нормалей к граням. Комбинированная выборка дополнительно чаще выбирает крупные кристаллы и ярко освещённые участки. Статистические веса возвращают расчёт к заданному облаку. Для ориентированных пластинок дополнительно проверяются нормали вблизи направления на спутник. Отдельные веса корректируют долю ориентированных пластинок и распределение наклонов.</p>
   <p>Вкладка «Облако» и архив исходного освещения показывают обычную выборку. Координаты, ориентации и веса именно этого расчёта находятся в backscatter.csv внутри архива результатов.</p>
   <p>На графике сходимости каждая точка оценивает сигнал всего отрезка по первым N частицам. Полоса показывает одну стандартную ошибку, рассчитанную по взвешенным вкладам. Оценки используют пересекающиеся выборки. Редкие сильные отражения могут быть пропущены. Сравните несколько участков при одних и тех же настройках.</p>
   <p>Эффективное число вкладов равно квадрату суммы сигналов, делённому на сумму их квадратов. Чем сильнее сигнал сосредоточен на нескольких частицах, тем меньше это число. Сумма весов в среднем равна концентрации n, умноженной на объём V. Ошибка деполяризации оценена по совместным колебаниям обоих каналов.</p>
   <h3>Скорость и точность</h3><p>В полном режиме сохраняется исходная триангуляция. В быстром режиме MBS-fast получает плоские многоугольники для выпуклых тел и останавливает внутренние ветви при относительном весе |J|²A ниже 10⁻⁷. Обе схемы сохраняют поглощение льда. Для проверки отдельного кристалла выбирайте полный режим. Пакетный вычислитель на CPU проверен сравнением с программой mbs_po.</p>
   <h3>Два масштаба</h3><p>Кристалл и проба рассчитываются в сечении φ = 0° через 1°. В пробу входят центры в контуре пучка. Пучок моделируют от 1 000 до 12 000 взвешенных представителей. При расширении выборки программа сохраняет уже выбранные частицы и пересчитывает их веса. Для пучка вычисляются 0° и 180°, а на графике показаны вклады по дальности до свёртки с импульсом. Оценка выборочной ошибки относится к сумме сигнала и чувствительна к редким сильным отражениям.</p>
   <h3>Матрица и приём</h3><p>Показана средняя матрица дифференциального сечения, взвешенная освещением до отбора приёмником. Кнопка под ней переключает нормировку. Бирюзовые элементы положительны, оранжевые отрицательны. Для β₁₁ взята сумма M₁₁ на единицу объёма без весов освещения.</p>
   <div class="formula">Sᵢₙ = (1, 1, 0, 0)ᵀ<br>Sₒᵤₜ = M(180°) Sᵢₙ<br>I∥ = (I + Q) / 2 · I⊥ = (I − Q) / 2</div>
   <p>Линейная поляризация +Q условна. В долях энергии учтены освещение, попадание в поле зрения и телесный угол апертуры. Деполяризация — отношение сумм поперечного и параллельного каналов. Число фотонов — математическое ожидание до потерь в атмосфере и детекторе. Продольный профиль относится к центрам частиц. Значение для ИК или УФ канала с неизвестной энергией выводится только в относительных единицах.</p>
   <p>Показатель льда взят при −7 °C. Температурная поправка для облака, двулучепреломление и широкоугольная составляющая многократного рассеяния не учтены. Для пробы № 42 при исходных настройках ATLID переход от глубины 8 к 12 увеличивает долю возврата на 12,8 %.</p>
   <a href="https://atmos.washington.edu/ice_optical_constants/" target="_blank" rel="noopener">Warren и Brandt · оптические константы ↗</a>
   <a href="https://amt.copernicus.org/articles/11/1639/2018/" target="_blank" rel="noopener">Уравнение лидара · Lolli et al. ↗</a>`,
    );
  }
  function download() {
    if (!jobId || !result) return;
    const a = document.createElement("a");
    a.href = "/api/scatter/" + jobId + ".zip";
    a.download = "cirrus-scatter.zip";
    a.click();
  }
  function exportData() {
    dialog(
      "Результаты расчёта",
      "<p>Архив MBS-fast содержит все 16 элементов матрицы по частицам, углы, веса, ориентации, параметры решателя и оценку возврата. Для пучка orders.csv содержит вклады всех 12 порядков, независимо от положения ползунка.</p>" +
        (result
          ? '<button id="saveResult" class="primary">Скачать результаты ZIP</button>'
          : "<p>Запустите расчёт для выбранных настроек.</p>") +
        '<button class="outline" id="illumination">Экспортировать исходное освещение</button>',
    );
    if ($("saveResult"))
      $("saveResult").onclick = () => {
        $("modal").close();
        download();
      };
    $("illumination").onclick = () => {
      $("modal").close();
      exportDialog();
    };
  }
  function show(scatter) {
    if (active() === scatter) return;
    history.replaceState(
      null,
      "",
      location.pathname + location.search + (scatter ? (scope === "beam" ? "#beam" : "#scatter") : ""),
    );
    page.hidden = !scatter;
    $("inspectPlate").hidden = scatter || !view.data?.patch.aligned_plates;
    document.querySelector("article").hidden = scatter;
    $("toCloud").setAttribute("aria-pressed", !scatter);
    $("toScatter").setAttribute("aria-pressed", scatter);
    if (scatter) {
      if (!result && !busy && !loading) refresh();
      else {
        target();
        draw();
      }
      $("footnote").textContent = "MBS-fast · идеальная апертура";
    } else {
      $("footnote").textContent = "Освещение до первого рассеяния";
      $("probeControl").disabled = !ready;
      view.redraw();
    }
    window.scrollTo(0, 0);
  }
  function pressed() {
    document
      .querySelectorAll("[data-scope]")
      .forEach((el) => el.setAttribute("aria-pressed", scope === el.dataset.scope));
    if (active())
      history.replaceState(
        null,
        "",
        location.pathname + location.search + (scope === "beam" ? "#beam" : "#scatter"),
      );
  }
  run.onclick = async () => {
    if (result) {
      download();
      return;
    }
    if (busy && jobId) {
      run.disabled = true;
      $("origin").textContent = "Остановка…";
      await post("/api/cancel/" + jobId).catch(() => {});
      return;
    }
    calculate(false);
  };
  $("scatterHelp").onclick = $("readSignal").onclick = $("samplingHelp").onclick = help;
  $("units").onclick = () => {
    norm = !norm;
    showMatrix();
  };
  $("back").onclick = () => {
    point = 180;
    showMatrix();
    draw();
  };
  $("toCloud").onclick = () => show(false);
  $("toScatter").onclick = () => show(true);
  document.querySelectorAll("[data-scope]").forEach(
    (el) =>
      (el.onclick = () => {
        if (el.dataset.scope === scope) return;
        scope = el.dataset.scope;
        pressed();
        refresh();
      }),
  );
  $("bounces").onchange = refresh;
  $("accuracy").onchange = refresh;
  $("sampleSize").onchange = refresh;
  const methods = document.querySelectorAll("[data-sampler]");
  $("openStudy").onclick = () => {
    openStudy({
      $,
      dialog,
      query,
      post,
      fmt,
      sci,
      sampler,
      instrument: instrument().name,
      nm: laser().nm,
      mode: accuracy(),
      online: solver().engine !== "offline",
      apply: (plan) => {
        $("bounces").value = plan.depth;
        $("sampleSize").value = plan.count;
        refresh();
      },
    });
  };
  $("compareSamples").onclick = async () => {
    dialog("Сравнение методов выборки", '<div id="validation">Загружаем результаты…</div>');
    const pane = $("validation");
    try {
      const report = await (await fetch("/validation.json")).json();
      const rows = [...methods].map((button) => {
        const stats = report.metrics[button.dataset.sampler];
        const percent = fmt(100 * stats.empirical_cv, 1) + " %";
        const width = (100 * stats.empirical_cv) / report.metrics.uniform.empirical_cv;
        return `<div class="comparison">
          <div><strong>${button.textContent}</strong><b>${percent}</b></div>
          <div class="spread"><div style="width:${Math.min(100, width)}%"></div></div>
          <span>Фотонов за импульс · ${fmt(stats.mean_photons)} ± ${fmt(stats.sd_photons)}</span>
        </div>`;
      });
      pane.innerHTML = `<p>Контрольная серия ATLID · 355 нм · 35 мДж · VERIFY6 · 10 м. Для каждого метода выполнено ${fmt(report.seeds.length)} расчёта по ${fmt(report.N)} представителей. Режим быстрый, глубина ${fmt(report.depth)}.</p>
        <h3>Относительный разброс сигнала</h3>
        ${rows.join("")}
        <p>Процент показывает стандартное отклонение между участками, делённое на среднее. Под полосами указано среднее число фотонов на входной апертуре и стандартное отклонение.</p>
        <p>Это независимые реализации одного модельного слоя. График сходимости на основной странице оценивает ошибку внутри одного расчёта. Редкие сильные отражения могут увеличить разброс между расчётами.</p>
        <a href="/validation.csv" download="cirrus-validation.csv">Скачать все расчёты · CSV ↓</a>`;
    } catch {
      pane.textContent = "Контрольная серия недоступна.";
    }
  };
  methods.forEach(
    (button) =>
      (button.onclick = () => {
        if (sampler === button.dataset.sampler) return;
        sampler = button.dataset.sampler;
        methods.forEach((el) => el.setAttribute("aria-pressed", el.dataset.sampler === sampler));
        refresh();
      }),
  );
  function navigate() {
    if (example) {
      const beam = example.includes("-");
      scope = beam ? "beam" : example;
      const [optics, method] = beam ? example.split("-") : ["full", "guided"];
      $("accuracy").value = optics;
      sampler = method;
      methods.forEach((el) => el.setAttribute("aria-pressed", el.dataset.sampler === sampler));
      example = null;
      pressed();
      show(true);
      return;
    }
    showStudy = location.hash === "#depth";
    if (!showStudy && location.hash !== "#beam" && location.hash !== "#scatter") return show(false);
    scope = location.hash === "#scatter" ? "patch" : "beam";
    if (showStudy) {
      $("accuracy").value = "fast";
      $("sampleSize").value = "12000";
      $("bounces").value = "10";
      sampler = "guided";
      methods.forEach((el) => el.setAttribute("aria-pressed", el.dataset.sampler === sampler));
      if (!active()) reset();
    }
    pressed();
    if (active()) refresh();
    else show(true);
  }
  navigate();
  window.addEventListener("hashchange", navigate);
  return { changed, pending, help, active, exportData };
}
