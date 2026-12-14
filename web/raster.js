// Orthographic visibility for both the mesh inspector and the diffusion map.
// Projected z increases towards the observer. For a section, count signed
// intersections in the removed half of the closed, outward-oriented mesh.
// A nonzero winding means that the cutting plane passes through solid ice.
export function visibility(projected, w, h, section = false) {
  const depth = new Float32Array(w * h).fill(-Infinity);
  const pick = new Int16Array(w * h).fill(-1);
  const winding = section ? new Int16Array(w * h) : null;
  projected.forEach((face, id) => {
    const [[ax, ay, az], [bx, by, bz], [cx, cy, cz]] = face;
    const det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
    if (Math.abs(det) < 1e-8) return;
    const minX = Math.max(0, Math.floor(Math.min(ax, bx, cx))),
      maxX = Math.min(w - 1, Math.ceil(Math.max(ax, bx, cx))),
      minY = Math.max(0, Math.floor(Math.min(ay, by, cy))),
      maxY = Math.min(h - 1, Math.ceil(Math.max(ay, by, cy)));
    // Include a shared edge once even for a view exactly along a symmetry axis.
    const top = (x, y) => (y !== 0 ? y * det < 0 : x * det > 0);
    const edgeA = top(cx - bx, cy - by),
      edgeB = top(ax - cx, ay - cy),
      edgeC = top(bx - ax, by - ay);
    for (let y = minY; y <= maxY; y++) {
      for (let x = minX; x <= maxX; x++) {
        const a = ((by - cy) * (x + 0.5 - cx) + (cx - bx) * (y + 0.5 - cy)) / det;
        const b = ((cy - ay) * (x + 0.5 - cx) + (ax - cx) * (y + 0.5 - cy)) / det;
        const c = 1 - a - b;
        if (a < -1e-10 || b < -1e-10 || c < -1e-10) continue;
        if (section && ((a <= 1e-10 && !edgeA) || (b <= 1e-10 && !edgeB) || (c <= 1e-10 && !edgeC))) continue;
        const z = az * a + bz * b + cz * c,
          p = y * w + x;
        if (section && z >= 0) {
          winding[p] += det < 0 ? 1 : -1;
        } else if (z > depth[p]) {
          depth[p] = z;
          pick[p] = id;
        }
      }
    }
  });
  if (section) for (let p = 0; p < pick.length; p++) if (winding[p]) pick[p] = -2;
  return pick;
}

const minus = (a, b) => a.map((v, i) => v - b[i]);
export function panels(faces) {
  const plane = new Map();
  return faces.map(([a, b, c]) => {
    const [x, y, z] = minus(b, a),
      [u, v, w] = minus(c, a);
    const cross = [y * w - z * v, z * u - x * w, x * v - y * u];
    const length = Math.hypot(...cross);
    const normal = cross.map((n) => n / (length || 1));
    const key = normal.map((n) => Math.round(n * 1e5)).join();
    if (!plane.has(key)) plane.set(key, plane.size);
    return { normal, area: length / 2, plane: plane.get(key) };
  });
}

// Share vertex indices only inside edge-connected parts. Opposing branches
// of a rosette touch at one point and must remain distinct OBJ objects.
export function wavefront(faces) {
  const edges = new Map(),
    neighbors = faces.map(() => new Set());
  const keys = faces.map((f) => f.map((a) => a.map((x) => Number(x.toPrecision(12))).join(" ")));
  keys.forEach((f, i) => {
    f.forEach((v, j) => {
      const edge = [v, f[(j + 1) % 3]].sort().join("/");
      if (edges.has(edge)) {
        const k = edges.get(edge);
        neighbors[i].add(k);
        neighbors[k].add(i);
      } else edges.set(edge, i);
    });
  });
  const seen = new Set(),
    lines = ["# Cirrus Lab · units: micrometres"];
  let offset = 1,
    part = 0;
  keys.forEach((_, i) => {
    if (seen.has(i)) return;
    const todo = [i],
      vertices = new Map(),
      polygons = [];
    lines.push("o ice_" + ++part);
    while (todo.length) {
      const j = todo.pop();
      if (seen.has(j)) continue;
      seen.add(j);
      const ids = keys[j].map((v) => {
        if (!vertices.has(v)) {
          vertices.set(v, offset++);
          lines.push("v " + v);
        }
        return vertices.get(v);
      });
      polygons.push("f " + ids.join(" "));
      todo.push(...neighbors[j]);
    }
    lines.push(...polygons);
  });
  return lines.join("\n") + "\n";
}
