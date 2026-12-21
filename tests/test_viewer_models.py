"""Check the browser's display geometry against actual offline recordings."""

import json
import shutil
import subprocess
import unittest
from pathlib import Path
from zipfile import ZipFile


class DisplayGeometryTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "JavaScript checks require Node.js")
    def test_display_parts_and_water_preserve_recorded_meshes(self):
        root = Path(__file__).resolve().parents[1]
        scripts = root / "robophysics" / "viewer_data"
        runs = []
        with ZipFile(root / "docs" / "replays.zip") as archive:
            for scene in (
                "servo", "pinch", "motor", "squeeze", "heatprobe", "relay",
                "jets", "wetbeam", "stir", "plunge", "hammock", "vacuum",
            ):
                page = archive.read(scene + ".html")
                payload = page.split(b'type="application/json">')[1].split(b"</script>")[0]
                run = json.loads(payload)["run"]
                run["frames"] = [run["frames"][0], run["frames"][-1]]
                runs.append(run)

        # Exercise the same plain scripts used for live and offline viewing.
        source = "\n".join(
            (scripts / name).read_text() for name in ("models.js", "water.js", "graphics.js")
        )
        test = Path(__file__).with_name("viewer_models.js").read_text()
        subprocess.run(
            ["node", "-"],
            input=f"const input = {json.dumps(json.dumps(runs))};\n"
            + test.replace("/* VIEWER */", source),
            text=True,
            check=True,
            cwd=root,
            timeout=60,
        )
