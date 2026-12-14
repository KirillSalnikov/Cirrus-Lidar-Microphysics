// Minimum Euclidean separation of two disjoint triangulated surfaces.
// Meshes are flat XYZ triples, centred on their respective crystal origins.
// The caller first checks that the circumscribed spheres do not intersect.
// This also excludes containment and segment/triangle crossings. No convexity
// is assumed, so the same calculation applies to a hollow crystal or a rosette.
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const shift = (p, u, s) => [p[0] + s * u[0], p[1] + s * u[1], p[2] + s * u[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm2 = (d) => dot(d, d);

function surface(mesh, scale, origin, axis) {
  const vertices = [],
    faces = [],
    seen = new Map();
  let tip,
    outer = -Infinity;
  for (let k = 0; k < mesh.length; k += 3) {
    const p = [0, 1, 2].map((a) => origin[a] + scale * mesh[k + a]);
    const key = p.join();
    if (!seen.has(key)) {
      const projection = dot(p, axis);
      const point = { p, projection, id: vertices.length };
      vertices.push(point);
      seen.set(key, point);
      if (projection > outer) {
        tip = p;
        outer = projection;
      }
    }
    if (k % 9 === 0) faces.push([]);
    faces.at(-1).push(seen.get(key));
  }
  return { vertices, faces, tip, outer };
}

function candidates(mesh, cutoff) {
  // If a point cannot improve the current bound along the line of centres,
  // it cannot improve the full 3-D gap. Keep entire faces crossing the cut.
  const inside = (v) => v.projection >= cutoff;
  const vertices = mesh.vertices.filter(inside).map((v) => v.p);
  const edges = [],
    faces = [],
    seen = new Set();
  for (const tri of mesh.faces) {
    if (!tri.some(inside)) continue;
    const [a, b, c] = tri.map((v) => v.p);
    const u = sub(b, a),
      v = sub(c, a),
      n = cross(u, v),
      n2 = norm2(n);
    if (n2 > 0) faces.push({ a, u, v, n, n2 });
    for (let i = 0; i < 3; i++) {
      const left = tri[i],
        right = tri[(i + 1) % 3];
      if (!inside(left) && !inside(right)) continue;
      const key = Math.min(left.id, right.id) * mesh.vertices.length + Math.max(left.id, right.id);
      if (seen.has(key)) continue;
      seen.add(key);
      const d = sub(right.p, left.p),
        l2 = norm2(d);
      if (l2 > 0) edges.push({ a: left.p, d, l2 });
    }
  }
  return { vertices, edges, faces };
}

function pointDistances(points, mesh, best) {
  for (const p of points) {
    for (const { a, d, l2 } of mesh.edges) {
      const v = sub(p, a);
      const f = Math.min(1, Math.max(0, dot(v, d) / l2));
      best = Math.min(best, norm2(shift(v, d, -f)));
    }
    for (const { a, u, v, n, n2 } of mesh.faces) {
      const r = sub(p, a);
      const x = dot(cross(r, v), n),
        y = dot(cross(u, r), n);
      if (x >= 0 && y >= 0 && x + y <= n2) best = Math.min(best, dot(r, n) ** 2 / n2);
    }
  }
  return best;
}

export function meshGap(left, right, delta, leftScale = 1, rightScale = 1) {
  const distance = Math.hypot(...delta);
  if (!left.length || !right.length || !distance) return null;
  const axis = delta.map((v) => v / distance);
  const a = surface(left, leftScale, [0, 0, 0], axis);
  const b = surface(
    right,
    rightScale,
    delta,
    axis.map((v) => -v),
  );
  let best = norm2(sub(a.tip, b.tip));
  const tolerance = Math.sqrt(best) + Number.EPSILON * distance * 32;
  const x = candidates(a, -b.outer - tolerance),
    y = candidates(b, -a.outer - tolerance);
  best = pointDistances(x.vertices, y, best);
  best = pointDistances(y.vertices, x, best);
  // Only interior edge/edge minima remain. Parallel edges attain their
  // minimum at an endpoint as well and are already covered above.
  for (const e of x.edges)
    for (const f of y.edges) {
      const n = cross(e.d, f.d),
        n2 = norm2(n);
      if (n2 <= 1e-26 * e.l2 * f.l2) continue;
      const r = sub(f.a, e.a);
      const s = dot(cross(r, f.d), n),
        t = dot(cross(r, e.d), n);
      if (s > 0 && s < n2 && t > 0 && t < n2) best = Math.min(best, dot(n, r) ** 2 / n2);
    }
  return Math.sqrt(best);
}
