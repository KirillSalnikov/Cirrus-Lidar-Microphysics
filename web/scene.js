// Orthographic view of the same coordinates used by the numerical model.
const PI = Math.PI,
  TAU = 2 * PI,
  $ = (id) => document.getElementById(id);
const clamp = (v, l, h) => Math.max(l, Math.min(v, h));
const fmt = (x) => x.toLocaleString("ru-RU", { maximumFractionDigits: 2 });
const color = "#82f6ff";
function random(seed) {
  let x = seed + 13579;
  return () => {
    x = (Math.imul(x, 1664525) + 1013904223) | 0;
    return (x >>> 0) / 4294967296;
  };
}
function resize(canvas, w, h) {
  const k = Math.min(devicePixelRatio, 2);
  if (canvas.width !== Math.round(w * k) || canvas.height !== Math.round(h * k)) {
    canvas.width = w * k;
    canvas.height = h * k;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(k, 0, 0, k, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return ctx;
}

// Visual context only. A multi-octave texture for the cirrus outside the sample.
// It never enters the number density, optical weights or coordinates.
function veil(canvas, w, h, seed) {
  const rng = random(seed),
    table = Float32Array.from({ length: 65536 }, rng);
  function n(x, y) {
    x += 1000;
    y += 1000;
    let a = x | 0,
      b = y | 0,
      c = x - a,
      d = y - b;
    c = c * c * (3 - 2 * c);
    d = d * d * (3 - 2 * d);
    const i = a + 256 * b;
    return (
      (1 - d) * ((1 - c) * table[i & 65535] + c * table[(i + 1) & 65535]) +
      d * ((1 - c) * table[(i + 256) & 65535] + c * table[(i + 257) & 65535])
    );
  }
  const width = (canvas.width = Math.min(1450, Math.floor(w * 1.25))),
    height = (canvas.height = Math.min(880, Math.floor(h * 1.25)));
  const ctx = canvas.getContext("2d"),
    im = ctx.createImageData(width, height);
  for (let j = 0; j < height; j++)
    for (let i = 0; i < width; i++) {
      const u = i / width,
        v = j / height,
        x = (u - 0.5) * 3.1,
        y = (v - 0.52) * 2;
      const curve = y + 0.12 * x + 0.09 * Math.sin(x * 3 + 0.4) + 0.09 * (n(x * 2, y * 4) - 0.5);
      const warp = curve + 0.14 * (n(x * 1.7, curve * 3) - 0.5) + 0.05 * (n(x * 3, curve * 7) - 0.5);
      let sum = 0,
        p = x * 1.05,
        q = warp * 5.4,
        weight = 0.43;
      for (let k = 0; k < 8; k++) {
        sum += weight * n(p, q);
        const old = p;
        p = p * 2.08 + q * 0.17 + 27;
        q = q * 2.03 - old * 0.23 + 13;
        weight *= 0.6;
      }
      const mid = Math.exp(-Math.pow((warp + 0.035) / 0.39, 2));
      const streak = 0.22 + n(x * 4.5, warp * 45) * 0.34 + n(x * 11, warp * 90) * 0.14;
      const density =
        Math.pow(Math.max(0, sum - 0.32), 1.6) * mid * (1.9 + streak) * (0.72 + 0.6 * n(x * 2 + 10, y * 3));
      const haze = Math.exp(-2 * y * y - 0.6 * x * x);
      const f = (Math.pow(density, 0.79) * 0.85 + 0.22 * mid * streak) * (0.83 + rng() * 0.3);
      const grain = (rng() - 0.5) * 5;
      const index = 4 * (i + j * width);
      im.data[index] = 5 + grain + 7 * haze + 119 * f;
      im.data[index + 1] = 13 + grain + 19 * haze + 162 * f;
      im.data[index + 2] = 25 + grain + 37 * haze + 202 * f;
      im.data[index + 3] = 255;
    }
  ctx.putImageData(im, 0, 0);
}
function glow(ctx, x, y, r, g) {
  let a = ctx.createRadialGradient(x, y, 0, x, y, r);
  a.addColorStop(0, g);
  a.addColorStop(1, "rgba(24,184,233,0)");
  ctx.fillStyle = a;
  ctx.fillRect(x - r, y - r, 2 * r, 2 * r);
}
function line(ctx, p, q, stroke, width = 1, dash = []) {
  ctx.strokeStyle = stroke;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.beginPath();
  ctx.moveTo(p[0], p[1]);
  ctx.lineTo(q[0], q[1]);
  ctx.stroke();
  ctx.setLineDash([]);
}
function badge(c, x, y, text, bright = false) {
  c.font = "500 12px Arial,sans-serif";
  let w = c.measureText(text).width + 18;
  c.fillStyle = "#091926e8";
  c.beginPath();
  c.roundRect(x - w / 2, y - 13, w, 26, 6);
  c.fill();
  c.strokeStyle = bright ? "#46c7da9c" : "#7390aa73";
  c.stroke();
  c.fillStyle = bright ? color : "#dcecff";
  c.textAlign = "center";
  c.textBaseline = "middle";
  c.fillText(text, x, y + 0.5);
}
function grid(c, project, size, depth, step) {
  const s = Math.floor(size / step) * step;
  c.save();
  for (let i = -s; i <= s + step / 3; i += step) {
    const stroke = Math.abs(i) < 0.001 ? "#8fbad140" : "#9cb6d520";
    line(c, project(i, -s, depth), project(i, s, depth), stroke, 0.8);
    line(c, project(-s, i, depth), project(s, i, depth), stroke, 0.8);
  }
  c.restore();
}
export class Viewer {
  constructor(onProbe, onSelect) {
    this.canvas = $("space");
    this.sky = $("sky");
    this.onProbe = onProbe;
    this.onSelect = onSelect;
    this.mode = "volume";
    this.reset();
    new ResizeObserver(() => this.redraw()).observe($("stage"));
    let drag;
    const cv = this.canvas;
    cv.onpointerdown = (e) => {
      cv.setPointerCapture(e.pointerId);
      drag = { x: e.clientX, y: e.clientY, a: this.azimuth, p: this.pitch };
    };
    cv.onpointermove = (e) => {
      if (!drag || this.mode === "slice") return;
      this.azimuth = drag.a + (e.clientX - drag.x) * 0.008;
      this.pitch = clamp(drag.p + (e.clientY - drag.y) * 0.007, -1.37, 1.37);
      this.redraw();
    };
    cv.onpointerup = (e) => {
      if (drag && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) < 5) this.pick(e.offsetX, e.offsetY);
      drag = null;
    };
    cv.onpointercancel = () => {
      drag = null;
    };
    cv.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        this.zoom(Math.exp(-0.001 * e.deltaY));
      },
      { passive: false },
    );
    cv.onkeydown = (e) => {
      if (!e.key.startsWith("Arrow")) return;
      e.preventDefault();
      if (this.mode === "slice") {
        const { u, v } = this.data.shot;
        const x = u + (e.key === "ArrowRight" ? 0.05 : e.key === "ArrowLeft" ? -0.05 : 0);
        const y = v + (e.key === "ArrowDown" ? 0.05 : e.key === "ArrowUp" ? -0.05 : 0);
        if (Math.hypot(x, y) <= 2) this.onProbe(x, y);
      } else {
        this.azimuth += e.key === "ArrowLeft" ? -0.1 : e.key === "ArrowRight" ? 0.1 : 0;
        this.pitch = clamp(
          this.pitch + (e.key === "ArrowDown" ? 0.1 : e.key === "ArrowUp" ? -0.1 : 0),
          -1.37,
          1.37,
        );
        this.redraw();
      }
    };
  }
  zoom(f) {
    this.factor = clamp(this.factor * f, 0.32, this.mode === "patch" && $("naturalScale").checked ? 5000 : 5);
    this.redraw();
  }
  reset() {
    this.azimuth = -0.53;
    this.pitch = 0.37;
    this.factor = 1;
    this.redraw();
  }
  redraw() {
    if (!this.frame)
      this.frame = requestAnimationFrame(() => {
        this.frame = null;
        this.draw();
      });
  }
  draw() {
    if (!this.data || !this.points) return;
    const { clientWidth: w, clientHeight: h } = this.canvas;
    if (!w || !h) return;
    const c = resize(this.canvas, w, h);
    const { shot, beam: b } = this.data;
    let key = [w, h, shot.seed, shot.case].join("_");
    if (this.last !== key) {
      veil(this.sky, w, h, shot.seed + (shot.case === "verify2" ? 729 : 0));
      this.last = key;
    }
    this.sky.style.opacity = this.mode === "volume" ? 1 : 0.27;
    this.canvas.style.cursor = this.mode === "slice" ? "crosshair" : "grab";
    this.targets = [];
    if (this.mode === "patch") {
      this.local(c, w, h);
      return;
    }
    const u = shot.u,
      v = shot.v,
      r = b.radius_m,
      l = b.length_m,
      slice = this.mode === "slice";
    const ratio = b.fov_radius_m / r,
      ph = slice ? PI / 2 : this.pitch;
    const cs = Math.cos(ph),
      sn = Math.sin(ph),
      ca = Math.cos(slice ? 0 : this.azimuth),
      sa = Math.sin(slice ? 0 : this.azimuth);
    const ty = slice ? 0 : Math.sin((b.incidence_deg * PI) / 180);
    const [eu, ev, es] = b.beam_frame;
    const scale =
      this.factor *
      (slice
        ? Math.min(w * 0.37, h * 0.33) / r / Math.max(1, Math.min(1.75, ratio) * 0.83)
        : Math.min((w * 0.215) / r, (h - 145) / (l * cs + 2 * r * Math.abs(sn) + l * ty)));
    const ox = w / 2,
      oy = h * 0.505;
    // Beam plane axes. Spin about local vertical and tilt camera toward nadir.
    const project = (x, y, z) => {
      if (slice) return [ox + scale * x, oy + scale * y];
      const a = x * eu[0] + y * ev[0] + z * es[0],
        v = -(x * eu[1] + y * ev[1] + z * es[1]),
        down = -(x * eu[2] + y * ev[2] + z * es[2]);
      return [ox + scale * (a * ca - v * sa), oy + scale * (down * cs + (a * sa + v * ca) * sn)];
    };
    this.proj = { project, ox, oy, pixels: scale * r };
    const R = r * scale;
    const ell = (z, f, stroke, fill, dash = [], lw = 1, span = TAU) => {
      const rr = r * f * (1 + z / b.range_m);
      c.beginPath();
      for (let i = 0; i <= 144; i++) {
        const a = (i / 144) * span - this.azimuth;
        const p = project(rr * Math.cos(a), rr * Math.sin(a), z);
        if (i === 0) c.moveTo(...p);
        else c.lineTo(...p);
      }
      if (fill) {
        c.fillStyle = fill;
        c.fill();
      }
      if (stroke) {
        c.lineWidth = lw;
        c.strokeStyle = stroke;
        c.setLineDash(dash);
        c.stroke();
        c.setLineDash([]);
      }
    };
    const nd = project(0, 0, l / 2);
    const step = Math.pow(10, Math.floor(Math.log10(r * 0.8)));
    const pitch = r / step > 4 ? step * 2 : step;
    grid(c, project, r * 3.1, l / 2, pitch);
    if ($("fov").checked) {
      ell(slice ? 0 : l / 2, ratio, "#bbd7eca0", "#659ee509", [6, 6], 1.2);
    }
    if (!slice) {
      const U = project(0, 0, -l / 2),
        D = nd;
      // The unselected path fades outside the axial interval.
      c.save();
      c.globalCompositeOperation = "lighter";
      const dx = D[0] - U[0],
        dy = D[1] - U[1],
        phi = -Math.atan2(dx, dy);
      const L = Math.hypot(dx, dy);
      c.translate(ox, oy);
      c.rotate(phi);
      let g = c.createLinearGradient(-R, 0, R, 0);
      for (const q of [-1, -0.99, -0.92, -0.75, -0.4, 0, 0.4, 0.75, 0.92, 0.99, 1]) {
        g.addColorStop(
          (q + 1) / 2,
          "rgba(0,173,239," + (0.033 + 0.31 * Math.exp(-2.2 * q * q) + (Math.abs(q) > 0.98 ? 0.12 : 0)) + ")",
        );
      }
      c.fillStyle = g;
      c.globalAlpha = 0.46;
      c.fillRect(-R, -h, 2 * R, h);
      c.globalAlpha = 0.1;
      c.fillRect(-R, 0, 2 * R, h);
      const rng = random(12);
      for (let i = 0; i < 320; i++) {
        let q = (rng() - 0.5) * 2;
        line(
          c,
          [q * R, -h],
          [q * R, L / 2 + R * (rng() - 0.5) * sn],
          "rgba(76,228,255," + 0.04 * rng() + ")",
          rng() * 1.7 + 0.3,
        );
      }
      c.globalAlpha = 1;
      for (let i = 0; i < 12; i++) {
        const q = i / 12;
        let y = R * Math.abs(sn) * Math.sqrt(1 - q * q);
        c.beginPath();
        c.roundRect(-R * q, -L / 2 - y, 2 * R * q, L + 2 * y, Math.min(y, R * q));
        c.fillStyle = "rgba(0,180,216,.022)";
        c.fill();
      }
      c.fillStyle = g;
      c.globalAlpha = 0.26;
      c.fillRect(-R, -L / 2, 2 * R, L);
      c.globalAlpha = 1;
      for (let dir of [-1, 1]) {
        line(c, [dir * R, -L / 2], [dir * R, L / 2], "#5deafa97", 1.25);
        line(c, [dir * R, -h], [dir * R, -L / 2], "#81deff40");
      }
      c.restore();
      ell(-l / 2, 1, "#93f5ffaf", "#19dbfa10", [], 1.05);
      line(c, U, nd, "#b3faff88", 1, [4, 6]);
    }
    if (slice) {
      let g = c.createRadialGradient(ox, oy, 0, ox, oy, ((R * b.gaussian_w_m) / r) * 2);
      for (let i = 0; i <= 20; i++)
        g.addColorStop(i / 20, "rgba(26,218,238," + 0.86 * Math.exp(-2 * (i / 10) ** 2) + ")");
      c.fillStyle = g;
      c.fillRect(0, 0, w, h);
      for (let a of [0.25, 0.5, 0.75]) ell(0, a, "#9bfcff55", null, [2, 4]);
      line(c, [ox, 0], [ox, h], "#d0f7ff66", 1, [4, 6]);
      line(c, [0, oy], [w, oy], "#d0f7ff66", 1, [4, 6]);
    } else {
      ell(l / 2, 1, "#62e3ed91", "#19dcf322", [], 1);
      glow(c, nd[0], nd[1], R * 1.3, "rgba(14,230,252,.17)");
    }
    const rng = random(shot.seed + 6);
    // Faint surrounding markers give depth context only.
    if (!slice) {
      for (let i = 0; i < 13500; i++) {
        let x = (rng() - 0.5) * 7,
          y = (rng() - 0.5) * 7,
          z = (rng() + rng() - 1) * 0.86;
        if (x * x + y * y < 1) continue;
        let p = project(x * r, y * r, z * r);
        let a = rng(),
          sz = 0.43 + 1.6 * a ** 7;
        c.fillStyle = "rgba(187,221,255," + (0.16 + 0.58 * rng()) * Math.exp(-4 * z * z) + ")";
        c.fillRect(...p, sz, sz);
      }
    }
    // Same 12 000 statistical representatives as in the export.
    const p = this.points;
    c.save();
    c.globalCompositeOperation = "lighter";
    for (let i = 0; i < p.length; i += 6) {
      let [x, y] = project(p[i], p[i + 1], slice ? 0 : p[i + 2]),
        a = p[i + 3];
      const size =
        clamp(0.65 + 0.008 * p[i + 4], 0.65, 2.4) *
        (slice ? 0.7 : 1) *
        Math.min(1.5, Math.sqrt(Math.max(R / 90, 0.1)));
      const opacity =
        (slice ? 0.45 : 1) *
        (0.18 + 0.55 * rng()) *
        (0.42 + 0.58 * a) *
        Math.min(1, (R * (R + scale * l)) / 49000);
      c.fillStyle = "rgba(157,243,255," + opacity + ")";
      c.fillRect(x, y, size, size);
      if (!slice && i % 270 === 0) glow(c, x, y, 4, "rgba(89,235,255,.3)");
    }
    c.restore();
    ell(slice ? 0 : l / 2, 1, "#85f6ff", null, [], 1.5);
    if (slice && $("fov").checked) ell(0, ratio, "#b3cbe3", null, [6, 6], 1.3);
    if (slice) {
      const rel = 100 * Math.exp(-2 * (u * u + v * v) * (r / b.gaussian_w_m) ** 2);
      badge(c, w / 2, 80, "В центре пробы  " + fmt(rel) + " % от оси", true);
    }
    const dimY = clamp(nd[1] + Math.abs(sn) * R + 23, 86, h - 65);
    const half = R;
    line(c, [nd[0] - half, dimY], [nd[0] + half, dimY], color);
    for (let d of [-1, 1]) line(c, [nd[0] + half * d, dimY - 5], [nd[0] + half * d, dimY + 5], color);
    badge(c, nd[0], dimY, "Ø " + fmt(2 * r) + " м", true);
    const [sx, sy] = project(u * r, v * r, 0);
    this.probe = [sx, sy];
    c.beginPath();
    c.arc(sx, sy, 7, 0, TAU);
    c.strokeStyle = "#fff";
    c.lineWidth = 1.3;
    c.stroke();
    c.beginPath();
    c.arc(sx, sy, 2.7, 0, TAU);
    c.fillStyle = "white";
    c.fill();
    let bx = clamp(sx + R * 0.66 + 78, 69, w - (Math.abs(sy - h * 0.5) < 92 ? 110 : 74)),
      by = clamp(sy - 49, 95, h - 95);
    if (Math.abs(bx - sx) < 60) bx = clamp(sx - 115, 65, w - 110);
    line(c, [sx + Math.sign(bx - sx) * 7, sy], [bx, by], "#d0f2ffba");
    this.probeLabel = [bx, by];
    badge(c, bx, by, "Проба 20 см  ↗");
    if (slice) {
      const sc = clamp(R * 0.53, 12, 105);
      line(c, [25, h - 78], [25 + sc, h - 78], "#d9ebff", 2);
      c.fillStyle = "#d9ebff";
      c.textAlign = "left";
      c.fillText(fmt(sc / scale) + " м", 25, h - 92);
    }
  }
  pick(x, y) {
    const near = ([a, b], d) => Math.hypot(x - a, y - b) < d;
    if (this.mode === "patch") {
      let best = 16,
        id = -1;
      for (const [a, b, i] of this.targets) {
        const d = Math.hypot(x - a, y - b);
        if (d < best) {
          best = d;
          id = i;
        }
      }
      if (id >= 0) this.onSelect(id);
      return;
    }
    if (!this.probe) return;
    if (
      near(this.probe, 12) ||
      (Math.abs(this.probeLabel[0] - x) < 56 && Math.abs(this.probeLabel[1] - y) < 14)
    ) {
      document.querySelector("[data-mode=patch]").click();
      return;
    }
    if (this.mode === "slice") {
      const { ox, oy, pixels } = this.proj;
      const u = (x - ox) / pixels,
        v = (y - oy) / pixels;
      if (Math.hypot(u, v) <= 2) this.onProbe(u, v);
    }
  }
  local(c, w, h) {
    const p = this.data.particles,
      b = this.data.beam,
      meta = this.data.patch;
    const cs = Math.cos(this.pitch),
      sn = Math.sin(this.pitch),
      ca = Math.cos(this.azimuth),
      sa = Math.sin(this.azimuth);
    const natural = $("naturalScale").checked;
    const centers = $("markCenters").checked;
    const scale = (this.factor * Math.min(h - 166, w - 52)) / 0.325;
    const [cx, cy, cz] = meta.center_m;
    const focus = natural && meta.count ? clamp((this.factor - 1) / 1.2, 0, 1) : 0;
    const origin = focus
      ? [
          (p.x_m[this.selected] - cx) * focus,
          (p.y_m[this.selected] - cy) * focus,
          (p.z_m[this.selected] - cz) * focus,
        ]
      : [0, 0, 0];
    $("focusCrystal").textContent = this.factor > 5 ? "Весь куб" : "Приблизить";
    const proj = (x, y, z) => {
      x -= origin[0];
      y -= origin[1];
      z -= origin[2];
      return [w / 2 + scale * (x * ca - y * sa), h / 2 + 19 + scale * ((x * sa + y * ca) * sn - z * cs)];
    };
    grid(c, proj, 0.1, -0.1, 0.02);
    for (let dir of [-0.1, 0.1])
      for (let sign of [-0.1, 0.1]) {
        for (let i = 0; i < 3; i++) {
          let a = [dir, sign],
            d = [dir, sign];
          a.splice(i, 0, -0.1);
          d.splice(i, 0, 0.1);
          line(c, proj(...a), proj(...d), "#97c2dd88");
        }
      }
    const points = [];
    for (let i = 0; i < p.id.length; i++) {
      const x = p.x_m[i] - cx,
        y = p.y_m[i] - cy,
        z = p.z_m[i] - cz;
      const [a, d] = proj(x, y, z);
      points.push([a, d, i, -(x * sa + y * ca) * cs - z * sn]);
    }
    points.sort((a, b) => a[3] - b[3]);
    const light = ([a, b, d]) => {
      // Facing surfaces have negative oriented area in screen coordinates.
      const e = b[0] - a[0],
        f = b[1] - a[1],
        g = b[2] - a[2];
      const i = d[0] - a[0],
        j = d[1] - a[1],
        k = d[2] - a[2];
      const x = f * k - g * j,
        y = g * i - e * k,
        z = e * j - f * i;
      if (z >= 0) return;
      const t = (-0.55 * x - 0.58 * y - 0.6 * z) / Math.hypot(x, y, z);
      c.fillStyle = `hsl(${200 - 8 * t} 77% ${54 + t * 30}%)`;
      c.beginPath();
      c.moveTo(a[0], a[1]);
      c.lineTo(b[0], b[1]);
      c.lineTo(d[0], d[1]);
      c.closePath();
      c.fill();
    };
    for (let [x, y, i] of points) {
      let active = i === this.selected;
      if (!active && !p.in_core[i] && !$("fov").checked) continue;
      this.targets.push([x, y, i]);
      const size = natural
        ? scale * p.d_um[i] * 0.5e-6
        : clamp(Math.cbrt(p.d_um[i] / 45) * 6.8, 3, 14) * clamp(this.factor, 0.7, 2.2);
      if (x + size < 0 || x - size > w || y + size < 0 || y - size > h) continue;
      let bright = p.in_core[i];
      if (bright && !natural) glow(c, x, y, size * 2.15, "rgba(45,204,247,.31)");
      if (centers && size < 1.6) {
        c.fillStyle = bright ? "#7af5ff" : "#80a3c2";
        c.beginPath();
        c.arc(x, y, 1.35, 0, TAU);
        c.fill();
      }
      c.save();
      c.translate(x, y);
      c.globalAlpha = bright ? 0.65 + 0.35 * Math.sqrt(p.relative_fluence[i]) : 0.38;
      const k = natural ? scale * 1e-6 : (2 * size) / p.d_um[i];
      const projected = this.meshes[i].map((triangle) =>
        triangle.map(([u, v, z]) => {
          const f = u * sa + v * ca;
          return [k * (u * ca - v * sa), k * (f * sn - z * cs), -f * cs - z * sn];
        }),
      );
      projected.sort((a, b) => a[0][2] + a[1][2] + a[2][2] - b[0][2] - b[1][2] - b[2][2]);
      projected.forEach(light);
      c.restore();
    }
    if (points.length) {
      const [x, y, i] = points.find((p) => p[2] === this.selected) || points[0];
      const nb = this.data.neighbors;
      if (nb && this.factor <= 12 && centers) {
        const [u, v, s] = nb.delta_mm[i];
        const q = proj(p.x_m[i] - cx + u / 1000, p.y_m[i] - cy + v / 1000, p.z_m[i] - cz + s / 1000);
        line(c, [x, y], q, "#ffbd78", 1.5, nb.index[i] < 0 ? [4, 3] : []);
        c.strokeStyle = "#ffbd78";
        c.beginPath();
        c.arc(q[0], q[1], 5, 0, TAU);
        c.stroke();
      }
      c.strokeStyle = "#fff";
      c.beginPath();
      const radius = natural ? Math.max(7, scale * p.d_um[i] * 0.5e-6 + 5) : 13;
      c.arc(x, y, radius, 0, TAU);
      c.stroke();
      badge(c, clamp(x + radius + 60, 66, w - 75), clamp(y - 27, 115, h - 83), fmt(p.d_um[i]) + " мкм", true);
    }
    const factor = (w < 475 ? 64 : 92) / scale;
    const step = 10 ** Math.floor(Math.log10(factor));
    const length = [5, 2, 1].find((v) => v * step <= factor) * step;
    line(c, [19, h - 60], [19 + length * scale, h - 60], "#cce8f9", 2);
    c.textAlign = "left";
    c.fillStyle = "#d9ebff";
    c.font = "12px system-ui";
    c.fillText(length >= 0.001 ? fmt(1000 * length) + " мм" : fmt(1e6 * length) + " мкм", 19, h - 69);
    if (w > 465) badge(c, w / 2, h - 68, meta.in_core + " из " + meta.count + " в пучке · куб 20 см");
  }
}

// Painter's algorithm for the actual oriented mesh of the selected crystal.
export function thumbnail(canvas, mesh) {
  const c = canvas.getContext("2d"),
    w = canvas.width,
    h = canvas.height;
  c.clearRect(0, 0, w, h);
  if (!mesh.length) return;
  const extent = Math.max(...mesh.flat().map((p) => Math.hypot(...p)));
  const scale = (h * 0.45) / extent;
  for (let t of mesh.sort((a, b) => a.reduce((s, p) => s + p[2], 0) - b.reduce((s, p) => s + p[2], 0))) {
    let [a, b, d] = t;
    let u = b.map((v, i) => v - a[i]),
      v = d.map((x, i) => x - a[i]);
    let x = u[1] * v[2] - u[2] * v[1],
      y = u[2] * v[0] - u[0] * v[2],
      z = u[0] * v[1] - u[1] * v[0];
    if (z <= 0) continue;
    let f = (0.4 * x + 0.6 * y + 0.65 * z) / Math.hypot(x, y, z);
    c.beginPath();
    for (let p of t) c.lineTo(w / 2 + p[0] * scale, h / 2 - p[1] * scale);
    c.closePath();
    c.fillStyle = `hsl(${200 - 10 * f} 74% ${48 + 35 * f}%)`;
    c.fill();
    c.strokeStyle = "#c2fbffab";
    c.lineWidth = 1;
    c.stroke();
  }
}

export function parseMeshes(buffer) {
  const vertices = new Float32Array(buffer),
    out = [];
  for (let i = 0; i < vertices.length;) {
    const n = vertices[i++],
      mesh = [];
    for (let j = 0; j < n; j++) {
      const tri = [];
      for (let v = 0; v < 3; v++, i += 3) tri.push(vertices.subarray(i, i + 3));
      mesh.push(tri);
    }
    out.push(mesh);
  }
  return out;
}
