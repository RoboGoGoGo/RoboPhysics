"use strict";

const assert = require("node:assert/strict");
const localStorage = { getItem: () => null };
const document = {
  getElementById: () => ({ textContent: input }),
  querySelectorAll: () => [],
};
/* VIEWER */

const view = new Studio.View({ getContext: () => null });
assert.equal(waterSurface([], 0.01).length, 0);
for (const run of Studio.data) {
  const original = JSON.stringify(run);
  view.model(run);
  assert.ok(view.parts.length > run.mesh.length, run.example);
  assert.ok(view.vertices.every(Number.isFinite), run.example);
  assert.equal(
    view.parts.some((p) => p.spacing),
    run.mesh.some((m) => m.name === "Water"),
  );
  if (run.example === "servo") {
    for (const name of ["Payload", "Drive index", "Link", "Command", "Angle plate"]) {
      const id = run.mesh.findIndex(m => m.name === name);
      assert.ok(view.parts.filter(p => p.id === id).length >= 2, name);
    }
  }
  assert.equal(view.parts.some(p => p.material === 6), ["jets", "relay", "wetbeam"].includes(run.example));
  for (const part of view.parts) {
    assert.ok(run.mesh[part.id], run.example);
    if (!part.spacing) continue;
    const [first, last] = run.frames.map((frame) => frame.vertices[part.id]);
    const surface = waterSurface(last, part.spacing);
    assert.ok(surface.length > 0 && surface.length % 18 === 0);
    assert.ok(surface.every(Number.isFinite));
    assert.notDeepEqual(surface, waterSurface(first, part.spacing));
    assert.deepEqual(surface, waterSurface(last, part.spacing));
  }
  for (const mode of ["collision", "field"]) {
    view.model(run, mode);
    assert.equal(view.parts.length, run.mesh.length);
    for (const [i, mesh] of run.mesh.entries()) {
      const part = view.parts[i];
      assert.equal(part.id, i);
      assert.equal(part.spacing, undefined);
      assert.equal(part.count, mesh.radius ? mesh.xyz.length / 3 : mesh.faces.length);
    }
  }
  assert.equal(JSON.stringify(run), original);
}
