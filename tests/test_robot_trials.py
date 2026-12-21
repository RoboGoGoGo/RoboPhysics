"""Check all three robot examples against live physics and packaged recordings."""

import json
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from robophysics import make
from robophysics.tasks import EXAMPLES
from robophysics.viewer import _comparison, record

DOCS = Path(__file__).resolve().parents[1] / "docs"


class RobotTrials(unittest.TestCase):
    def test_robots(self):
        with ZipFile(DOCS / "replays.zip") as archive:
            self.assertEqual(set(archive.namelist()), {k + ".html" for k in EXAMPLES})
            for name in ("team_push", "scara_transfer", "panda_reach"):
                with self.subTest(name=name):
                    payload = archive.read(name + ".html").split(b'type="application/json">')[1]
                    saved = json.loads(payload.split(b"</script>")[0])
                    original = record(name, seed=42)
                    other = _comparison(original, offline=True)["run"]
                    self.assertEqual(original["frames"][0], other["frames"][0])
                    for trial, stored, passed in (
                        (original, saved["run"], True),
                        (other, saved["comparison"]["run"], False),
                    ):
                        self.assertEqual(trial["frames"][-1]["success"], passed)
                        np.testing.assert_allclose(
                            trial["frames"][-1]["state"], stored["frames"][-1]["state"], atol=0.02
                        )
                    if name == "team_push":
                        study = json.loads((DOCS / "team-push.json").read_text())
                        for trial, row in zip((original, other), study[:2], strict=True):
                            end = trial["frames"][-1]["state"]
                            self.assertAlmostEqual(end[0] / 1000, row["forward_m"], places=4)
                            self.assertAlmostEqual(np.deg2rad(end[1]), row["yaw_rad"], places=4)
                            np.testing.assert_allclose(
                                np.array(end[4:6]) / 1000, row["impulse_Ns"], atol=0.001
                            )

    def test_robot_cameras(self):
        for name in ("team_push", "scara_transfer", "panda_reach"):
            env = make(name)
            initial, _ = env.reset()
            before = env.render()
            self.assertTrue(before.instance.any())
            self.assertTrue(np.isfinite(before.depth).all())
            env.step(env.batch.high)
            np.testing.assert_array_equal(env.reset()[0], initial)
            np.testing.assert_array_equal(before.instance, env.render().instance)
