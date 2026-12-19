"use strict";

// Sampling distance of the initial particle lattice. Particle display radii
// vary across experiments even when the underlying spacing is identical.
function waterSpacing({ xyz, radius }) {
  let step = Infinity;
  for (let i = 3; i < xyz.length; i += 3) {
    const d = Math.hypot(xyz[i] - xyz[0], xyz[i + 1] - xyz[1], xyz[i + 2] - xyz[2]);
    if (d > 0) step = Math.min(step, d);
  }
  return Number.isFinite(step) ? step : radius;
}

// Surface nets on a compact, smooth particle density field. No state is
// carried between samples, so scrubbing backward gives the same surface.
function waterSurface(xyz, spacing) {
  if (!xyz.length) return new Float32Array();
  const lo = [Infinity, Infinity, Infinity],
    hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < xyz.length; i++) {
    lo[i % 3] = Math.min(lo[i % 3], xyz[i]);
    hi[i % 3] = Math.max(hi[i % 3], xyz[i]);
  }
  // Bound allocation even for a spray spanning the entire volume.
  let step = spacing * 0.78;
  const size = () => hi.map((v, i) => Math.ceil((v - lo[i]) / step) + 9);
  while (size().reduce((a, b) => a * b) > 320000) step *= 1.2;
  const [nx, ny, nz] = size(),
    plane = nx * ny,
    total = plane * nz;
  // Fixed lattice in world space prevents a single droplet from shifting
  // the sampling pattern across the whole tank.
  const origin = lo.map((v) => (Math.floor(v / step) - 4) * step);
  const density = new Float32Array(total);
  const radius = Math.max(1.55, (1.72 * spacing) / step);
  for (let i = 0; i < xyz.length; i += 3) {
    const a = (xyz[i] - origin[0]) / step,
      b = (xyz[i + 1] - origin[1]) / step,
      c = (xyz[i + 2] - origin[2]) / step;
    for (let z = Math.ceil(c - radius); z < c + radius; z++)
      for (let y = Math.ceil(b - radius); y < b + radius; y++) {
        const yz = (z - c) ** 2 + (y - b) ** 2;
        for (let x = Math.ceil(a - radius); x < a + radius; x++) {
          const w = 1 - ((x - a) ** 2 + yz) / (radius * radius);
          if (w > 0) density[plane * z + nx * y + x] += w * w * w;
        }
      }
  }
  const iso = 0.47,
    stride = [1, nx, plane];
  const offsets = [0, 1, nx, nx + 1, plane, plane + 1, plane + nx, plane + nx + 1];
  const ids = new Int32Array(total);
  const vertices = [],
    triangles = [];
  function emit(id) {
    const start = ids[id];
    for (let i = 0; i < 6; i++) triangles.push(vertices[start + i]);
  }
  const p = [0, 0, 0],
    normal = [0, 0, 0];
  for (let z = 1; z < nz - 1; z++)
    for (let y = 1; y < ny - 1; y++)
      for (let x = 1; x < nx - 1; x++) {
        const base = plane * z + nx * y + x;
        let mask = 0;
        for (let i = 0; i < 8; i++) if (density[base + offsets[i]] >= iso) mask |= 1 << i;
        if (mask === 0 || mask === 255) continue;
        p.fill(0);
        normal.fill(0);
        let cuts = 0;
        for (let axis = 0; axis < 3; axis++) {
          const bit = 1 << axis;
          for (let i = 0; i < 8; i++) {
            if (i & bit) continue;
            const a = density[base + offsets[i]],
              b = density[base + offsets[i] + stride[axis]];
            normal[axis] += a - b;
            if (a < iso === b < iso) continue;
            cuts++;
            p[0] += i & 1;
            p[1] += (i >> 1) & 1;
            p[2] += i >> 2;
            p[axis] += (iso - a) / (b - a);
          }
        }
        ids[base] = vertices.length;
        const len = Math.hypot(...normal) || 1;
        vertices.push(
          origin[0] + step * (x + p[0] / cuts),
          origin[1] + step * (y + p[1] / cuts),
          origin[2] + step * (z + p[2] / cuts),
          normal[0] / len,
          normal[1] / len,
          normal[2] / len,
        );
        // All four cells sharing a crossed edge have now been visited.
        for (let i = 0; i < 3; i++) {
          if (density[base] < iso === density[base + stride[i]] < iso) continue;
          const u = stride[(i + 1) % 3],
            v = stride[(i + 2) % 3];
          emit(base);
          emit(base - u);
          emit(base - u - v);
          emit(base);
          emit(base - u - v);
          emit(base - v);
        }
      }
  return new Float32Array(triangles);
}
