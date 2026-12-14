import { meshGap } from "./gap.js";
// Orthographic camera. All lengths in this file are physical millimetres.
const $ = (id) => document.getElementById(id);
const TAU = 2 * Math.PI;
const color = { ice: "#c5e1fa", cyan: "#68f5f2", amber: "#ffbb77", probe: "#c0a2ff" };
export const clamp = (v, a, b) => Math.max(a, Math.min(v, b));
export const fmt = (v, k = 2) =>
  Number.isFinite(v) ? v.toLocaleString("ru-RU", { maximumFractionDigits: k }) : "—";
export const image = (x, L) => x - L * Math.floor(x / L + 0.5);
const add = (a, b) => a.map((v, i) => v + b[i]);
const sub = (a, b) => a.map((v, i) => v - b[i]);
const mul = (a, k) => a.map((v) => v * k);
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const center = (p, L) => p.map((v) => image(v, L));
export function context(canvas) {
  const k = Math.min(devicePixelRatio || 1, 2),
    w = canvas.clientWidth,
    h = canvas.clientHeight;
  const a = Math.round(w * k),
    b = Math.round(h * k);
  if (canvas.width !== a || canvas.height !== b) {
    canvas.width = a;
    canvas.height = b;
  }
  const c = canvas.getContext("2d");
  c.setTransform(k, 0, 0, k, 0, 0);
  c.clearRect(0, 0, w, h);
  c.textBaseline = "middle";
  return [c, w, h];
}
export function line(c, a, b, stroke, width = 1, dash = []) {
  c.strokeStyle = stroke;
  c.lineWidth = width;
  c.setLineDash(dash);
  c.beginPath();
  c.moveTo(a[0], a[1]);
  c.lineTo(b[0], b[1]);
  c.stroke();
  c.setLineDash([]);
}
export function circle(c, x, y, r, fill, stroke, width = 1) {
  c.beginPath();
  c.arc(x, y, r, 0, TAU);
  if (fill) {
    c.fillStyle = fill;
    c.fill();
  }
  if (stroke) {
    c.lineWidth = width;
    c.strokeStyle = stroke;
    c.stroke();
  }
}
function badge(c, x, y, text, fg, w, h) {
  c.save();
  c.font = "600 12px Arial,sans-serif";
  const length = c.measureText(text).width + 18;
  x = clamp(x, length / 2 + 8, w - length / 2 - 8);
  y = clamp(y, 21, h - 40);
  c.beginPath();
  c.roundRect(x - length / 2, y - 12, length, 24, 6);
  c.fillStyle = "#091827ee";
  c.fill();
  c.strokeStyle = fg + "75";
  c.lineWidth = 1;
  c.stroke();
  c.fillStyle = fg;
  c.textAlign = "center";
  c.fillText(text, x, y + 0.5);
  c.restore();
}
export function bytes(base64) {
  return Uint8Array.from(atob(base64), (s) => s.charCodeAt(0));
}
// Clip paths precisely at periodic faces. Each segment between two crossings
// belongs to a single image, including a displacement longer than one cube.
function segments(a, b, L, draw) {
  const delta = sub(b, a),
    whole = [0, 1];
  for (let k = 0; k < 3; k++) {
    const lo = Math.min(a[k], b[k]),
      hi = Math.max(a[k], b[k]);
    for (let edge = L * (Math.floor(lo / L + 0.5) + 0.5); edge < hi; edge += L) {
      whole.push((edge - a[k]) / delta[k]);
    }
  }
  whole.sort((a, b) => a - b);
  for (let j = 1; j < whole.length; j++) {
    const t0 = whole[j - 1],
      t1 = whole[j];
    if (t1 - t0 < 1e-10) continue;
    const midpoint = add(a, mul(delta, (t0 + t1) / 2)),
      offset = sub(center(midpoint, L), midpoint);
    draw(add(add(a, mul(delta, t0)), offset), add(add(a, mul(delta, t1)), offset));
  }
}
function mesh(c, points, d, position, project) {
  const faces = [];
  for (let i = 0; i < points.length; i += 9) {
    const tri = [];
    for (let j = 0; j < 3; j++) {
      const point = position.map((v, k) => v + d * points[i + 3 * j + k]);
      tri.push(project(point));
    }
    const a = sub(tri[1], tri[0]),
      b = sub(tri[2], tri[0]);
    const n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    if (n[2] >= 0) continue;
    const scale = Math.hypot(...n);
    const q = clamp((-0.25 * n[0] + 0.59 * n[1] - 0.7 * n[2]) / scale, 0, 1);
    faces.push({ tri, z: tri[0][2] + tri[1][2] + tri[2][2], q });
  }
  faces.sort((a, b) => a.z - b.z);
  c.lineJoin = "round";
  for (const { tri, q } of faces) {
    c.fillStyle = "hsl(192 62% " + (31 + 56 * q) + "%)";
    c.strokeStyle = "#b7f5ff88";
    c.lineWidth = 0.7;
    c.beginPath();
    for (const p of tri) c.lineTo(p[0], p[1]);
    c.closePath();
    c.fill();
    c.stroke();
  }
}
export class Volume {
  constructor(select) {
    this.canvas = $("cube");
    this.select = select;
    const cv = this.canvas;
    this.cache = new Map();
    this.targets = [];
    this.reset();
    new ResizeObserver(() => this.request()).observe(cv);
    let drag;
    cv.onpointerdown = (e) => {
      cv.setPointerCapture(e.pointerId);
      drag = { x: e.clientX, y: e.clientY, a: this.az, p: this.pitch };
    };
    cv.onpointermove = (e) => {
      if (!drag) return;
      this.az = drag.a + 0.008 * (e.clientX - drag.x);
      this.pitch = clamp(drag.p + 0.008 * (e.clientY - drag.y), -1.54, 1.54);
      this.request();
    };
    cv.onpointerup = (e) => {
      if (drag && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) < 5) {
        let best = 14,
          hit;
        for (const [x, y, i] of this.targets) {
          const d = Math.hypot(e.offsetX - x, e.offsetY - y);
          if (d <= best) {
            best = d;
            hit = i;
          }
        }
        if (hit !== undefined) this.select(hit);
      }
      drag = null;
    };
    cv.onpointercancel = () => (drag = null);
    cv.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        this.zoom(Math.exp(-0.0014 * e.deltaY));
      },
      { passive: false },
    );
    cv.onkeydown = (e) => {
      if (!e.key.startsWith("Arrow")) return;
      e.preventDefault();
      this.az += e.key === "ArrowLeft" ? -0.12 : e.key === "ArrowRight" ? 0.12 : 0;
      this.pitch = clamp(
        this.pitch + (e.key === "ArrowUp" ? -0.12 : e.key === "ArrowDown" ? 0.12 : 0),
        -1.54,
        1.54,
      );
      this.request();
    };
    $("plus").onclick = () => this.zoom(1.5);
    $("minus").onclick = () => this.zoom(1 / 1.5);
    $("resetView").onclick = () => this.reset();
    for (const key of ["overview", "pair", "crystal"]) $(key).onclick = () => this.mode(key);
    for (const key of ["markers", "trails", "beam"]) $(key).onchange = () => this.request();
  }
  zoom(f) {
    this.factor = clamp(this.factor * f, 0.3, this.modeName === "crystal" ? 3 : 1e4);
    this.request();
  }
  reset() {
    this.az = -0.52;
    this.pitch = 0.39;
    this.mode("overview");
  }
  mode(name) {
    this.modeName = name;
    this.factor = 1;
    for (const key of ["overview", "pair", "crystal"]) $(key).setAttribute("aria-pressed", key === name);
    this.request();
  }
  set(data, key, t, i) {
    if (key !== this.key) {
      this.reset();
      this.cache.clear();
      this.lastGap = null;
      this.key = key;
      this.index = data.frames.map((f) => new Map(f.particles.id.map((v, i) => [v, i])));
    }
    this.data = data;
    this.t = t;
    this.i = i;
    const ok = i >= 0;
    $("pair").disabled = !ok || data.frames[t].particles.next[i] < 0;
    $("crystal").disabled = !ok;
    if ($(this.modeName).disabled) this.mode("overview");
    this.request();
  }
  load(id) {
    if (this.cache.has(id)) return this.cache.get(id);
    if (this.cache.size >= 8) this.cache.delete(this.cache.keys().next().value);
    const key = this.key;
    const pending = fetch("/api/parcel/shape/" + key + "/" + id)
      .then((response) => {
        if (!response.ok) throw Error();
        return response.json();
      })
      .then((mesh) => mesh.triangles.map((a) => (a ? new Float32Array(bytes(a).buffer) : null)))
      .catch(() => false);
    this.cache.set(id, pending);
    pending.then((frames) => {
      if (this.cache.get(id) !== pending) return;
      this.cache.set(id, frames);
      this.request();
    });
    return pending;
  }
  async faces(id, t, d) {
    if (this.cache.get(id) === false) this.cache.delete(id);
    const frames = await this.load(id);
    const raw = frames?.[t];
    if (!raw) throw Error();
    const triangles = [];
    for (let i = 0; i < raw.length; i += 9) {
      triangles.push([0, 3, 6].map((j) => Array.from(raw.subarray(i + j, i + j + 3), (x) => x * d)));
    }
    return triangles;
  }
  request() {
    if (!this.frame)
      this.frame = requestAnimationFrame(() => {
        this.frame = null;
        this.draw();
      });
  }
  draw() {
    if (!this.data) return;
    const [c, w, h] = context(this.canvas);
    if (!w || !h) return;
    const { settings: cfg, frames } = this.data,
      p = frames[this.t].particles,
      L = cfg.width_m * 1000,
      R = L / 2;
    const i = this.i,
      j = i < 0 ? -1 : p.next[i],
      mode = this.modeName;
    const points = p.x_mm.map((q) => center(q, L));
    const a = points[i],
      b = points[j];
    const delta = j >= 0 ? center(sub(b, a), L) : null;
    if (delta && $("surfaceGap")) {
      const gapKey = [this.t, p.id[i], p.id[j]].join("/");
      const da = p.diameter_um[i] * 0.001,
        db = p.diameter_um[j] * 0.001;
      if (p.distance_mm[i] > (da + db) / 2) {
        this.load(p.id[i]);
        this.load(p.id[j]);
        const left = this.cache.get(p.id[i])?.[this.t],
          right = this.cache.get(p.id[j])?.[this.t];
        if (left && right && this.lastGap?.key !== gapKey) {
          this.lastGap = { key: gapKey, value: meshGap(left, right, delta, da, db) };
        }
        if (this.lastGap?.key === gapKey && this.lastGap.value != null) {
          $("surfaceGap").textContent = "Между гранями " + fmt(this.lastGap.value, 4) + " мм";
        }
      } else {
        $("surfaceGap").textContent = "Описанные сферы пересекаются";
      }
    }
    let scale = Math.min((w - 55) / (1.46 * L), (h - 62) / (1.58 * L)),
      pivot = [0, 0, 0];
    if (mode === "pair") {
      pivot = add(a, mul(delta, 0.5));
      scale =
        (0.55 * Math.min(w, h)) /
        Math.max(p.distance_mm[i], 0.001 * (p.diameter_um[i] + p.diameter_um[j]), 1e-6);
    } else if (mode === "crystal") {
      pivot = a;
      scale = (0.62 * Math.min(w, h) * 1000) / Math.max(0.001, p.diameter_um[i]);
    }
    scale *= this.factor;
    const az = this.az,
      sa = Math.sin(az),
      ca = Math.cos(az),
      s = Math.sin(this.pitch),
      cp = Math.cos(this.pitch);
    const ex = [ca, -sa, 0],
      ey = [-sa * s, -ca * s, -cp],
      ez = [-sa * cp, -ca * cp, s];
    const project = (q) => {
      const v = sub(q, pivot);
      return [w / 2 + scale * dot(ex, v), h / 2 + scale * dot(ey, v), scale * dot(ez, v)];
    };
    const relative = (q) => (mode === "overview" ? q : add(pivot, center(sub(q, pivot), L)));
    const visible = (q, r = 0) => q[0] > -r && q[0] < w + r && q[1] > -r && q[1] < h + r;
    const link = (u, v, col, l, dash) => line(c, project(u), project(v), col, l, dash);
    this.targets = [];
    // Coordinate box, grid on the lower face and the three physical axes.
    if (mode === "overview" && this.factor <= 6) {
      const vertices = Array.from({ length: 8 }, (_, k) => [0, 1, 2].map((j) => (k & (1 << j) ? R : -R)));
      for (let k = 0; k <= 8; k++) {
        const d = ((k - 4) * L) / 8;
        link([d, -R, -R], [d, R, -R], "#78b3dd22");
        link([-R, d, -R], [R, d, -R], "#78b3dd22");
      }
      for (let k = 0; k < 8; k++)
        for (let axis = 0; axis < 3; axis++)
          if (!(k & (1 << axis))) {
            const start = vertices[k],
              end = vertices[k | (1 << axis)];
            const back = dot(ez, add(start, end)) < 0;
            link(start, end, back ? "#83b1d64f" : "#97c6eb8a", 1, back ? [4, 4] : []);
          }
      c.fillStyle = "#9fbed5";
      c.font = "11px Arial";
      c.textAlign = "center";
      ["X", "Y", "Z"].forEach((label, k) => {
        const q = project(vertices[1 << k]);
        c.fillText(label, q[0] + (q[0] > w / 2 ? 9 : -9), q[1] + (k === 2 ? -10 : 11));
      });
    }
    if ($("beam").checked && mode === "overview" && this.factor < 6) {
      const beam = (u, v) => {
        const m = project([u, v, 0]);
        if (!visible(m, cfg.probe_mm * scale + L * scale)) return;
        const rings = [R, -R].map((z) =>
          Array.from({ length: 81 }, (_, k) => {
            const phi = (TAU * k) / 80 - az;
            return project([u + cfg.probe_mm * Math.cos(phi), v + cfg.probe_mm * Math.sin(phi), z]);
          }),
        );
        const top = rings[0],
          bottom = rings[1];
        const grad = c.createLinearGradient(top[40][0], 0, top[0][0], 0);
        grad.addColorStop(0, "#a580f60b");
        grad.addColorStop(0.5, "#a580f630");
        grad.addColorStop(1, "#a580f60b");
        c.fillStyle = grad;
        c.beginPath();
        for (const q of [...top.slice(0, 41), ...bottom.slice(40)]) c.lineTo(q[0], q[1]);
        c.closePath();
        c.fill();
        for (const ring of rings) {
          c.strokeStyle = "#bc9ef59e";
          c.lineWidth = 1;
          c.beginPath();
          for (const q of ring) c.lineTo(q[0], q[1]);
          c.stroke();
        }
        for (const k of [0, 40]) line(c, top[k], bottom[k], "#ac8cf676");
        link([u, v, R], [u, v, -R], "#c4a2ff99", 1, [4, 5]);
      };
      beam(cfg.probe_x_mm, cfg.probe_y_mm);
    }
    if ($("trails").checked && mode !== "crystal") {
      const first = Math.max(0, this.t - 5);
      for (let k = 0; k < p.id.length; k++) {
        if (mode === "pair" && k !== i && k !== j) continue;
        const id = p.id[k];
        const chosen = k === i || k === j;
        if (!chosen && p.id.length > 1200 && k % Math.ceil(p.id.length / 1200) !== 0) continue;
        const begin = chosen ? Math.max(0, this.t - 25) : first;
        for (let l = begin; l < this.t; l++) {
          const start = frames[l].particles.x_mm[this.index[l].get(id)];
          const end = frames[l + 1].particles.x_mm[this.index[l + 1].get(id)];
          if (!start || !end) continue;
          c.globalAlpha = ((chosen ? 0.8 : 0.32) * (l - begin + 1)) / (this.t - begin);
          // Display only the selected periodic image for a zoomed pair.
          const q = mode === "pair" ? pivot : [0, 0, 0];
          segments(sub(start, q), sub(end, q), L, (a, b) =>
            link(
              add(q, a),
              add(q, b),
              k === i ? color.cyan : k === j ? color.amber : "#86c3e6",
              chosen ? 1.6 : 0.85,
            ),
          );
        }
      }
      c.globalAlpha = 1;
    }
    const selected = i >= 0 ? project(relative(a)) : null,
      other = j >= 0 ? project(relative(b)) : null;
    if (j >= 0 && mode !== "crystal") {
      if (mode === "overview")
        segments(a, add(a, delta), L, (s, e) => link(s, e, color.amber, 1.8, p.periodic[i] ? [4, 3] : []));
      else line(c, selected, other, color.amber, 1.8, p.periodic[i] ? [4, 3] : []);
    }
    const markers = $("markers").checked;
    const projected = points
      .map((q, k) => ({ k, q: relative(q), px: project(relative(q)), d: p.diameter_um[k] * 0.001 * scale }))
      .filter((o) => visible(o.px, o.d * 0.5 + 14))
      .sort((a, b) => a.px[2] - b.px[2]);
    for (const { k, q, px, d } of projected) {
      const chosen = k === i,
        neighbor = k === j,
        fg = chosen ? color.cyan : neighbor ? color.amber : color.ice;
      this.targets.push([px[0], px[1], k]);
      const depth = clamp(0.65 + (0.58 * px[2]) / (L * scale), 0.25, 1);
      const [x, y] = px;
      const shape = (chosen || neighbor) && d > 3;
      if (shape) this.load(p.id[k]);
      const body = shape && this.cache.get(p.id[k])?.[this.t];
      if (body) {
        mesh(c, body, d / scale, q, project);
        if (markers) circle(c, x, y, 2, fg, "#052338");
      } else {
        c.globalAlpha = chosen || neighbor ? 1 : depth;
        if (d > 0) circle(c, x, y, d / 2, fg);
        if (markers && d < 5) {
          const radius = chosen || neighbor ? 3.5 : 1.75;
          circle(c, x, y, radius + 2.2, fg + "24");
          circle(c, x, y, radius, fg);
        }
        c.globalAlpha = 1;
      }
    }
    for (const [pt, fg, k] of [
      [selected, color.cyan, i],
      [other, color.amber, j],
    ]) {
      if (!pt || !visible(pt) || (mode === "crystal" && k === j)) continue;
      const radius = Math.max(8, scale * p.diameter_um[k] * 0.0005 + 5);
      circle(c, pt[0], pt[1], radius, null, fg, 1.5);
      if (radius < 13) circle(c, pt[0], pt[1], radius + 4, null, fg + "42");
    }
    if (j >= 0 && mode !== "crystal" && visible(selected)) {
      const at = p.periodic[i] && mode === "overview" ? selected : mul(add(selected, other), 0.5);
      if (visible(at))
        badge(
          c,
          at[0],
          at[1] - 26,
          fmt(p.distance_mm[i], 3) + " мм" + (p.periodic[i] ? " ↔" : ""),
          color.amber,
          w,
          h,
        );
    } else if (mode === "crystal") {
      badge(
        c,
        w / 2,
        24,
        fmt(p.diameter_um[i], 3) + " мкм · " + this.data.labels[p.kind[i]],
        color.cyan,
        w,
        h,
      );
    }
    const goal = Math.min(w * 0.24, 112) / scale;
    const magnitude = 10 ** Math.floor(Math.log10(goal));
    const length = [5, 2, 1].find((x) => x * magnitude <= goal) * magnitude;
    const label = length >= 1 ? fmt(length, 2) + " мм" : fmt(1000 * length, 4) + " мкм";
    const x0 = 15,
      x1 = x0 + scale * length,
      y0 = h - 17;
    c.font = "12px Arial";
    c.fillStyle = "#d2e7fa";
    c.textAlign = "left";
    c.fillText(label, x0, y0 - 13);
    line(c, [x0, y0], [x1, y0], "#d2e7fa", 1.3);
    for (const x of [x0, x1]) line(c, [x, y0 - 4], [x, y0 + 4], "#d2e7fa", 1.3);
    $("scaleNote").textContent =
      mode === "crystal"
        ? this.cache.get(p.id[i])?.[this.t]
          ? "Форма в масштабе"
          : "Окружность Dₘₐₓ"
        : mode === "pair" && p.periodic[i]
          ? "Ближайшая копия"
          : markers
            ? "С метками центров"
            : "Физический диаметр";
    this.canvas.setAttribute(
      "aria-label",
      p.id.length
        ? "Кристалл № " +
            p.id[i] +
            (j >= 0 ? ", расстояние до соседа " + fmt(p.distance_mm[i], 4) + " мм" : " без соседа")
        : "Пустая проба",
    );
  }
}
