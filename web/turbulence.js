const $ = (id) => document.getElementById(id);
const fmt = (x, n = 4) => x.toLocaleString("ru-RU", { maximumSignificantDigits: n });
const pct = (x) => fmt(100 * x, 3) + " %";
const summary = (name, value) => `<div class="line"><span>${name}</span><b>${value}</b></div>`;
const labels = ["0", "10⁻⁶", "10⁻⁵", "10⁻⁴", "10⁻³", "10⁻²"];
const eps = [0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2];
const url = (angle, i, seed) => `/?example=rotation&tilt=${angle}&epsilon=${eps[i]}&flow_seed=${seed}`;
const median = (a) => (a[Math.floor((a.length - 1) / 2)] + a[Math.floor(a.length / 2)]) / 2;
const narrow = () => window.matchMedia("(max-width:620px)").matches;
const line = (x, y, b, d, color = "#2a3d50", size = 1) =>
  `<line x1="${x}" y1="${y}" x2="${b}" y2="${d}" stroke="${color}" stroke-width="${size}"/>`;
const label = (x, y, txt, anchor = "end") => `<text x="${x}" y="${y}" text-anchor="${anchor}">${txt}</text>`;
const rect = (x, y, w, h, fill) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="7" fill="${fill}"/>`;
const point = (x, y, r, c) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${c}"/>`;

function levels(id, callback) {
  $(id).innerHTML = labels
    .map((v, j) => `<button data-index="${j}" aria-label="Диссипация ${v} м²/с³">${v}</button>`)
    .join("");
  for (const button of $(id).children) button.onclick = () => callback(+button.dataset.index);
}
function active(id, idx) {
  for (const button of $(id).children) button.setAttribute("aria-pressed", +button.dataset.index === idx);
}

function report({ trials, cone }) {
  let angle = 0,
    focus = 3,
    seed = 0,
    selected = 0;
  const index = new URLSearchParams(location.search);
  const requested = eps.indexOf(+index.get("epsilon"));
  if (index.has("epsilon") && requested >= 0) focus = selected = requested;
  if (index.get("tilt") === "3") angle = 3;
  const groups = () => {
    const runs = trials.filter((t) => t.tilt_deg === angle);
    return eps.map((e) => {
      const cases = runs.filter((t) => t.epsilon === e);
      const values = cases.map((t) => t.single).sort((a, b) => a - b);
      return {
        cases,
        mid: median(values),
        lo: values[0],
        hi: values.at(-1),
        avg: values.reduce((s, x) => s + x, 0) / values.length,
      };
    });
  };
  function render() {
    const data = groups(),
      group = data[focus],
      t = group.cases[focus ? seed : 0];
    const graph = $("response"),
      mobile = narrow(),
      w = mobile ? 350 : 620,
      h = mobile ? 252 : 266;
    const left = mobile ? 49 : 62,
      step = (w - left) / data.length;
    graph.setAttribute("viewBox", `0 0 ${w} ${h}`);
    const ticks = angle === 0 ? [70, 200, 1000, 5000, 20000, 100000, 250000] : [66, 67, 68, 69, 70, 71, 72];
    const low = angle === 0 ? 54 : 65.7,
      high = angle === 0 ? 350000 : 72.6;
    const y = (v) => 9 + ((h - 18) * Math.log(high / v)) / Math.log(high / low);
    let g = rect(left + focus * step + 1, 0, step - 2, h, "#153144");
    g += ticks.map((v) => line(left, y(v), w, y(v)) + label(left - 6, y(v) + 4, fmt(v, 6))).join("");
    const xs = [];
    data.forEach((v, i) => {
      const x = left + (i + 0.5) * step;
      g += line(x, y(v.lo), x, y(v.hi), "#5599aa", 1.5);
      v.cases.forEach((r, j) => {
        const dx = v.cases.length > 1 ? ((j % 6) - 2.5 + 0.45 * Math.floor(j / 6)) * step * 0.115 : 0;
        const cx = x + dx,
          cy = y(r.single);
        xs.push({ cx, cy, i, j });
        g += point(cx, cy, mobile ? 2.45 : 3.2, "#70ddea");
      });
      g += line(x - step * 0.36, y(v.mid), x + step * 0.36, y(v.mid), "#ffbf70", 3);
    });
    const marked = xs.find((x) => x.i === focus && x.j === (focus ? seed : 0));
    g += point(marked.cx, marked.cy, 5.6, "#fff") + point(marked.cx, marked.cy, 3.8, "#198ca4");
    graph.innerHTML = g;
    graph.onclick = (e) => {
      const r = graph.getBoundingClientRect(),
        x = ((e.clientX - r.left) * w) / r.width,
        v = ((e.clientY - r.top) * h) / r.height;
      focus = Math.min(5, Math.max(0, Math.floor((x - left) / step)));
      const dist = (p) => Math.hypot(p.cx - x, p.cy - v);
      const best = xs.filter((p) => p.i === focus).sort((a, b) => dist(a) - dist(b))[0];
      if (focus && dist(best) < 16) seed = best.j;
      render();
    };
    active("pick", focus);
    for (const b of document.querySelectorAll("[data-angle]"))
      b.setAttribute("aria-pressed", +b.dataset.angle === angle);
    $("case").textContent = `${angle === 0 ? "НАДИР" : "ATLID · 3°"} · ε = ${labels[focus]} м²/с³`;
    $("gain").textContent = fmt(group.mid, 5);
    $("change").textContent = focus ? "Медиана по 12 реализациям ветра" : "Контроль без турбулентности";
    $("spread").innerHTML =
      summary("Минимум — максимум", fmt(group.lo) + " – " + fmt(group.hi)) +
      summary("Среднее", fmt(group.avg, 5));
    $("run").textContent = "№ " + t.flow_seed;
    $("realization").value = t.flow_seed;
    $("realization").disabled = !focus;
    $("oneTrial").innerHTML =
      summary("Фотонов в этом поле", fmt(t.single, 5)) +
      summary("Ошибка выборки", pct(t.single_rse)) +
      summary("Наибольший вклад", pct(t.largest_share)) +
      summary("Пластинки в пределах 1°", pct(t.aligned_plate_fraction));
    $("openBeam").href = url(angle, focus, t.flow_seed) + "#beam";
    $("openPatch").href = url(angle, focus, t.flow_seed) + "&show=rotation";
    $("interpret").textContent =
      angle === 0
        ? "При ε = 10⁻⁵ м²/с³ самая яркая частица в ряде реализаций определяет больше половины возврата. Среднее чувствительно к таким бликам."
        : "При 3° медианы меняются менее чем на один фотон. По этой серии уверенно отделить малое изменение от ошибки выборки нельзя.";
    $("summary").innerHTML = data
      .map(
        (v, i) =>
          `<tr><td>${labels[i]}</td><td>${fmt(v.lo, 5)}</td><td>${fmt(v.mid, 5)}</td><td>${fmt(v.hi, 5)}</td><td>${fmt(v.avg, 5)}</td><td>${v.cases.length}</td></tr>`,
      )
      .join("");
  }
  function renderCone() {
    active("conePick", selected);
    const c = cone.cases[selected],
      profile = c.profile.map((v) => v / c.profile[0]);
    const svg = $("profile"),
      mobile = narrow(),
      w = mobile ? 350 : 620,
      h = mobile ? 206 : 224,
      left = mobile ? 50 : 60;
    const min = Math.floor(Math.log10(Math.min(...profile))),
      max = Math.max(1, Math.ceil(Math.log10(Math.max(...profile))));
    const toY = (v) => 10 + ((h - 40) * (max - Math.log10(v))) / (max - min);
    const toX = (i) => left + ((w - left - 12) * i) / (profile.length - 1);
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    let g = "";
    const order = Math.max(1, Math.ceil((max - min) / 6));
    for (let i = 0; i <= max; i += order)
      g += label(left - 6, toY(10 ** i) + 4, fmt(10 ** i)) + line(left, toY(10 ** i), w - 12, toY(10 ** i));
    for (let i = -order; i >= min; i -= order)
      g +=
        label(left - 6, toY(10 ** i) + 4, i < -3 ? "1e" + i : fmt(10 ** i)) +
        line(left, toY(10 ** i), w - 12, toY(10 ** i));
    for (let i = 0; i <= 500; i += 125) g += label(toX(i), h - 7, fmt(cone.angle_deg[i]) + "°", "middle");
    g += `<path d="M${left} ${toY(1)}H${w - 12}" fill="none" stroke="#efbc7c" stroke-width="1.7" stroke-dasharray="6 4"/>`;
    g += `<polyline stroke="#66e5ef" stroke-width="1.9" fill="none" points="${profile.map((v, i) => toX(i) + "," + toY(v)).join(" ")}"/>`;
    const j = +$("delta").value;
    g += line(toX(j), 10, toX(j), h - 30, "#dfebfc") + point(toX(j), toY(profile[j]), 4.5, "white");
    svg.innerHTML = g;
    svg.onclick = (e) => {
      const rect = svg.getBoundingClientRect();
      $("delta").value = Math.round(
        (500 * (((e.clientX - rect.x) * w) / rect.width - left)) / (w - left - 12),
      );
      renderCone();
    };
    $("angle").textContent = fmt(cone.angle_deg[j]) + "°";
    $("contribution").innerHTML =
      summary("Постоянное M₁₁", fmt(c.flat, 5)) + summary("По сетке MBS-fast", fmt(c.angular, 5));
    $("difference").textContent =
      "При учёте углового распределения вклад " +
      (c.ratio < 1 ? "меньше на " : "больше на ") +
      pct(Math.abs(1 - c.ratio)) +
      ".";
    $("check").innerHTML =
      summary("Отношение к значению при 180°", fmt(profile[j]) + " ×") +
      summary("Изменение при шаге 0,008°", pct(Math.abs(c.coarse / c.angular - 1))) +
      summary("Изменение при 18 азимутах", pct(Math.abs(c.half_phi / c.angular - 1)));
    $("coneTrial").href = url(0, selected, 0) + "#beam";
  }
  levels("pick", (i) => {
    focus = i;
    render();
  });
  levels("conePick", (i) => {
    selected = i;
    renderCone();
  });
  $("realization").oninput = (e) => {
    seed = +e.target.value;
    render();
  };
  $("delta").oninput = renderCone;
  document.querySelectorAll("[data-angle]").forEach(
    (b) =>
      (b.onclick = () => {
        angle = +b.dataset.angle;
        render();
      }),
  );
  $("report").hidden = false;
  render();
  renderCone();
  $("status").hidden = true;
  if (location.hash === "#cone") $("cone").scrollIntoView();
  window.addEventListener("resize", () => {
    render();
    renderCone();
  });
}
fetch("/turbulence.json")
  .then((r) => r.json())
  .then(report)
  .catch((e) => {
    $("status").textContent = "Не удалось загрузить результаты. Обновите страницу.";
    console.error(e);
  });
