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
  assert.equal(view.parts.some(p => p.material === 6), ["jets", "relay", "wetbeam", "stir", "plunge"].includes(run.example));
  if (["stir", "plunge"].includes(run.example)) {
    const moving = view.parts.filter(p => p.motion);
    assert.equal(moving.length, run.example === "stir" ? 3 : 1);
    for (const frame of run.frames) {
      const pose = hardwarePose(moving[0].motion, frame.poses[moving[0].id]);
      // The end of the rod meets the guide and the crank rotates around the drive.
      if (run.example === "stir") {
        assert.ok(Math.abs(pose[0] - .058 * pose[3] - .112) < 1e-6);
        assert.ok(Math.abs(pose[1] - .058 * pose[6] - .112) < 1e-6);
      } else {
        assert.ok(Math.abs(pose[2] + .1 * pose[11] - .256) < 1e-6);
      }
    }
  }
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
