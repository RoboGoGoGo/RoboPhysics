"""Cross-check every RoboAssets model against the independently recorded geometry."""

import json
import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from robophysics._assets import _library
from robophysics.tasks import EXAMPLES, example

ROOT = Path(__file__).resolve().parents[1]


class AssetTests(unittest.TestCase):
    def test_standalone_tasks(self):
        self.assertEqual(set(EXAMPLES), set(_library()["models"]))
        for name in EXAMPLES:
            with self.subTest(name=name):
                path = ROOT / "robophysics" / "tasks_data" / (name + ".json")
                self.assertEqual(example(name), json.loads(path.read_bytes()))

    def test_sensor_meshes(self):
        from robophysics import make

        for name in EXAMPLES:
            if "parts" not in _library()["models"][name]:
                continue
            with self.subTest(name=name):
                batch = make(name).batch
                original = batch.solver(name, batch.control_hz)
                for source, part in zip(original.parts, batch.lanes[0].parts, strict=True):
                    self.assertEqual(source.color, part.color)
                    np.testing.assert_array_equal(source.xyz, part.xyz)
                    np.testing.assert_array_equal(source.faces, part.faces)

    @unittest.skipUnless(shutil.which("node"), "JavaScript geometry checks need Node")
    def test_all_studio_models(self):
        scripts = ROOT / "robophysics" / "viewer_data"
        code = "\n".join(
            (scripts / f).read_text() for f in ("models.js", "water.js", "graphics.js")
        )
        rows = []
        with ZipFile(ROOT / "docs" / "replays.zip") as archive:
            for name in EXAMPLES:
                html = archive.read(name + ".html")
                data = html.split(b'type="application/json">')[1].split(b"</script>")[0]
                run = json.loads(data)["run"]
                run["frames"] = [run["frames"][0], run["frames"][-1]]
                rows.append(run)
        # The bundled hardware exceeds the OS limit for a single node -e argument.
        program = """
const assert = require("node:assert/strict");
const input = require("node:fs").readFileSync(0, "utf8");
const document = {getElementById:()=>({textContent:input}),querySelectorAll:()=>[]};
const localStorage = {getItem:()=>null};
""" + code + """
const view = new Studio.View({getContext:()=>null, width:1200, height:800});
for (const run of Studio.data) {
  assert.ok(Object.hasOwn(Studio.featured,run.example),run.example);
  view.model(run);
  assert.ok(view.vertices.length && view.vertices.every(Number.isFinite),run.example);
  for (const frame of run.frames) {
    let triangles=0;
    view.draw(frame,{exportPart:({part,vertices})=>{
      assert.ok(vertices.every(Number.isFinite),run.example);
      assert.ok(part.metal>=0 && part.metal<=1 && part.roughness>0,run.example);
      if (!part.radius) triangles+=vertices.length/18;
    }});
    assert.ok(triangles>0 && Number.isInteger(triangles),run.example);
  }
  view.model(run, "collision");
  assert.equal(view.parts.length,run.mesh.length);
}
"""
        with TemporaryDirectory() as folder:
            script = Path(folder) / "check.cjs"
            script.write_text(program, encoding="utf-8")
            subprocess.run(
                ["node", str(script)],
                input=json.dumps(rows),
                text=True,
                check=True,
                timeout=120,
            )

    @unittest.skipUnless(shutil.which("node"), "Gallery check requires Node.js")
    def test_scene_gallery(self):
        subprocess.run(["node", ROOT / "scripts/scene_gallery.cjs", "--check"], check=True)
