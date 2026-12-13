// The server computes paired differences and candidate metrics from aligned MBS runs.
// Changing a tolerance filters saved options without retracing a crystal.
export function openStudy({
  $,
  dialog,
  query,
  post,
  fmt,
  sci,
  sampler,
  instrument,
  nm,
  mode,
  online,
  apply,
}) {
  const params = query();
  params.set("mode", mode);
  params.set("sampling", sampler);
  params.set("scope", "study");
  const method = document.querySelector('[data-sampler="' + sampler + '"]').textContent;
  dialog(
    "Глубина и число представителей",
    `
 <section id="depthStudy">
  <div class="studyContext">${instrument} · ${fmt(nm, 3)} нм · № ${params.get("seed")} · ${mode === "full" ? "Полный" : "Быстрый"} · ${method}</div>
  <div class="studyLine">
   <label>На каждую глубину
    <select id="pilotSize">${$("sampleSize").innerHTML}</select>
   </label>
   <button id="runStudy" class="outline">Проверить 5 глубин</button>
  </div>
  <progress id="pilotProgress" hidden></progress>
  <div id="pilotState" role="status"></div>
  <div id="pilotResult" hidden>
   <div id="pilotTable"></div>
   <div class="studyCaption">Разница с глубиной 12 показана в процентах ± одна стандартная ошибка по тем же кристаллам. Погрешность самой глубины 12 неизвестна.</div>
   <h3>Подбор по суммарному сигналу</h3>
   <div class="tolerances">
    <label>Допуск по глубине
     <select id="shiftLimit"><option value="1">1 %</option><option value="2">2 %</option><option value="5" selected>5 %</option><option value="10">10 %</option><option value="15">15 %</option></select>
    </label>
    <label>Ошибка выборки
     <select id="mcLimit"><option value="3">3 %</option><option value="5">5 %</option><option value="7.5">7,5 %</option><option value="10" selected>10 %</option><option value="15">15 %</option><option value="20">20 %</option></select>
    </label>
    <label>Время с нуля
     <select id="timeLimit"><option value="0">Любое</option><option value="5">до 5 с</option><option value="15">до 15 с</option><option value="30">до 30 с</option><option value="60">до 1 мин</option><option value="120">до 2 мин</option><option value="300">до 5 мин</option></select>
    </label>
   </div>
   <div id="seriesCheck" hidden>
    <label><input id="includeSeries" type="checkbox" checked/> <span id="seriesLabel"></span></label>
    <span id="seriesStats"></span>
   </div>
   <div id="bestPlan" aria-live="polite"></div>
   <div class="studyLine">
    <button id="applyPlan" class="primary">Применить</button>
    <a id="studyFile" download="cirrus-depth.zip">Пары вкладов и таблицы · ZIP ↓</a>
   </div>
   <details>
    <summary>Как выбираются параметры</summary>
    <p>Проверяем модуль разницы с глубиной 12 плюс одну стандартную ошибку. В допуск должны попасть выбранная глубина и все следующие. Глубина 12 задаёт предел сравнения. При наличии контрольной серии можно дополнительно потребовать совпадения средних в пределах того же допуска. Это отдельная проверка, она не меняет вычисленный сигнал.</p>
    <p>Для нового размера N прогнозируем относительную ошибку выборки по закону 1/√N. На меньших выборках дополнительно проверяем фактические ошибки и разницу по первым N частицам. Берём более осторожную оценку. Редкие пики могут изменить результат. Проверьте несколько участков.</p>
    <p>Среди подходящих вариантов выбирается наименьшее ожидаемое время одного расчёта без кэша. Время оценено по скорости трассировки в проверочной серии и зависит от оборудования и нагрузки. Если замеры неполны, приоритет получает меньшая выборка. Время самой проверки пяти глубин в лимит не входит.</p>
   </details>
  </div>
 </section>`,
  );
  const modal = $("modal"),
    panel = $("depthStudy"),
    size = $("pilotSize"),
    run = $("runStudy"),
    state = $("pilotState"),
    progress = $("pilotProgress"),
    output = $("pilotResult");
  const alive = () => modal.open && panel.isConnected;
  const pct = (v) => (v == null ? "—" : fmt(100 * v, 2) + " %");
  const time = (v) => (v == null ? "—" : fmt(v, 1) + " с");
  let activeId = null,
    pending = false,
    aborted = false;
  const cancel = () => {
    aborted = true;
    if (activeId) post("/api/cancel/" + activeId).catch(() => {});
  };
  modal.addEventListener(
    "close",
    () => {
      if (pending) cancel();
    },
    { once: true },
  );
  function render(job) {
    const data = job.result;
    $("studyFile").href = "/api/scatter/" + job.id + ".zip";
    const known = data.rows[0].photons_min != null;
    const amount = (r) =>
      !known
        ? sci(r.received_fraction)
        : r.photons_min === r.photons_max
          ? fmt(r.photons_min, 3)
          : fmt(r.photons_min) + "–" + fmt(r.photons_max);
    $("pilotTable").innerHTML =
      `<table><thead><tr><th>Глубина</th><th>${known ? "Фотонов" : "Доля энергии"}</th><th>Разница с 12</th><th>Ошибка<br>выборки</th><th>Деполяризация</th><th>Время</th></tr></thead><tbody>${data.rows.map((r) => `<tr data-level="${r.depth}"><th>${r.depth}</th><td>${amount(r)}</td><td>${r.depth === 12 ? "Опора" : r.relative_change == null ? "—" : fmt(100 * r.relative_change) + " ± " + fmt(100 * r.change_se) + " %"}</td><td>${pct(r.relative_mc_error)}</td><td>${pct(r.depolarization)}</td><td>${time(r.seconds)}</td></tr>`).join("")}</tbody></table>`;
    const series = data.validation;
    $("seriesCheck").hidden = !series;
    if (series) {
      $("seriesLabel").textContent =
        "Учитывать контрольную серию · " + fmt(series.seeds.length) + " участков по " + fmt(series.count);
      $("seriesStats").textContent =
        "Относительно среднего на глубине 12 · " +
        [8, 10]
          .map((d) => {
            const row = series.depths[d];
            return "Глубина " + d + " · " + pct(row.ratio_of_means_minus_one);
          })
          .join("  /  ");
    }
    const labels = [
      "Глубина",
      known ? "Фотонов" : "Доля энергии",
      "Разница с 12",
      "Ошибка МК",
      "Деполяризация",
      "Время",
    ];
    panel
      .querySelectorAll("tbody tr")
      .forEach((tr) => Array.from(tr.cells, (cell, i) => (cell.dataset.label = labels[i])));
    function selectPlan() {
      const mc = Number($("mcLimit").value) / 100,
        tol = Number($("shiftLimit").value) / 100,
        limit = Number($("timeLimit").value);
      const depthCheck = (p) => (series && $("includeSeries").checked ? p.combined_depth_gate : p.depth_gate);
      const possible = data.plans.filter((p) => p.mc_gate <= mc && depthCheck(p) <= tol);
      const choice = possible.find((p) => !limit || (p.seconds != null && p.seconds <= limit));
      const box = $("bestPlan"),
        button = $("applyPlan");
      panel
        .querySelectorAll("tr[data-level]")
        .forEach((r) => r.classList.toggle("recommended", Number(r.dataset.level) === choice?.depth));
      button.hidden = !choice;
      if (!choice) {
        box.textContent = !data.plans.length
          ? "Слишком мало сигнала для оценки ошибки. Проверьте поле приёма и число частиц."
          : possible.length
            ? "Нет подходящего варианта с подтверждённым замером скорости в пределах этого времени. Увеличьте лимит или выберите «Любое»."
            : "При заданных допусках не подходит ни один вариант до 12 000 представителей. Проверьте другой участок или измените допуск.";
        return;
      }
      box.innerHTML = `<strong>Глубина ${choice.depth} · ${fmt(choice.count)} представителей${choice.seconds == null ? "" : " · ≈ " + time(choice.seconds)}</strong>
       <div>${choice.projected ? "Прогноз" : "Оценка"} ошибки выборки ${pct(choice.mc_gate)} · ${choice.depth === 12 ? "выбрана предельная глубина, сходимость не установлена" : "проверка по глубине " + pct(depthCheck(choice))}</div>
       ${choice.projected ? "<div>Дополнительные частицы будут рассчитаны после нажатия «Рассчитать».</div>" : ""}`;
      button.onclick = () => {
        modal.close();
        apply(choice);
      };
    }
    for (const name of ["shiftLimit", "mcLimit", "timeLimit", "includeSeries"]) $(name).onchange = selectPlan;
    output.hidden = false;
    selectPlan();
  }
  function idle() {
    state.textContent = online
      ? "Проверка использует одни и те же частицы на глубинах 4, 6, 8, 10 и 12. До " +
        fmt(Number(size.value) * 5) +
        " трассировок. При закрытии окна расчёт остановится, готовые матрицы останутся в кэше."
      : "В архиве доступны обе серии для исходного участка ATLID № 42 с комбинированной выборкой. Для нового расчёта нужен mbs_po.";
  }
  async function start(saved) {
    if (pending) return;
    pending = true;
    aborted = false;
    size.disabled = run.disabled = true;
    output.hidden = true;
    params.set("saved", saved ? "1" : "0");
    params.set("count", size.value);
    state.textContent = saved ? "Проверяем архив…" : "Готовим общую выборку…";
    try {
      let job = await post("/api/scatter?" + params);
      while (job.state === "running") {
        activeId = job.id;
        if (!alive() || aborted) {
          cancel();
          if (!alive()) return;
        }
        if (!saved) {
          progress.hidden = false;
          progress.max = Math.max(1, job.count);
          progress.value = job.completed;
          run.textContent = "Остановить";
          run.disabled = aborted;
          state.textContent = aborted
            ? "Останавливаем…"
            : (job.current_depth ? "Глубина " + job.current_depth + " · " : "") +
              fmt(job.completed) +
              " / " +
              fmt(job.count) +
              " · повторно " +
              fmt(job.reused);
        }
        await new Promise((resolve) => setTimeout(resolve, saved ? 110 : 360));
        if (!alive()) return;
        const resp = await fetch("/api/scatter/" + activeId);
        if (!resp.ok) throw Error("Проверка недоступна. Запустите ещё раз.");
        job = await resp.json();
      }
      if (!alive()) return;
      if (job.state === "error") throw Error(job.message);
      if (job.state === "done") {
        state.textContent =
          (job.saved_only ? "Контрольная серия" : "Проверка завершена") +
          " · " +
          fmt(job.result.count) +
          " представителей на глубину";
        render(job);
      } else if (job.state === "idle") {
        size.value = "1000";
        idle();
      } else state.textContent = "Проверка остановлена. Готовые матрицы сохранены.";
    } catch (error) {
      if (alive()) state.textContent = error.message;
    } finally {
      pending = false;
      activeId = null;
      progress.hidden = true;
      run.disabled = !online;
      size.disabled = !online;
      run.textContent = "Проверить 5 глубин";
    }
  }
  run.onclick = () => (pending ? cancel() : start(false));
  size.onchange = () => {
    output.hidden = true;
    idle();
  };
  size.value = "12000";
  start(true);
}
