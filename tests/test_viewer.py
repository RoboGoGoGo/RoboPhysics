import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from robophysics import make
from robophysics.tasks import example
from robophysics.viewer import _DEMOS, _comparison, export, record


class ViewerTests(unittest.TestCase):
    def test_paired_replay_is_a_simulation_from_the_same_reset(self):
        with tempfile.TemporaryDirectory() as folder:
            replay = Path(folder) / "pair.html"
            with self.assertRaises(ValueError):
                export(replay, "push", [[0.1]], compare=True)
            with self.assertRaises(ValueError):
                export(replay, example("push"), compare=True)
            export(replay, "push", seed=73, compare=True)
            data = json.loads(
                replay.read_text().split('type="application/json">')[1].split("</script>")[0]
            )
        original = data["run"]
        trial = data["comparison"]["run"]
        self.assertEqual(trial["frames"][0], original["frames"][0])
        self.assertFalse(original["frames"][-1]["success"])
        self.assertTrue(trial["frames"][-1]["success"])
        controls = _comparison(original)["actions"]
        self.assertEqual(controls, [[0.28]] * 25)
        self.assertEqual(trial, json.loads(json.dumps(record("push", controls, seed=73))))

    def test_packaged_pairs_change_one_input_and_the_outcome(self):
        bundle = Path(__file__).resolve().parents[1] / "docs" / "replays.zip"
        with ZipFile(bundle) as archive:
            for name in _DEMOS:
                with self.subTest(scene=name):
                    page = archive.read(name + ".html")
                    data = json.loads(
                        page.split(b'type="application/json">')[1].split(b"</script>")[0]
                    )
                    a, b = data["run"], data["comparison"]["run"]
                    for field in ("example", "seed", "goal", "hz", "actions", "names", "mesh"):
                        self.assertEqual(a[field], b[field], field)
                    self.assertEqual(a["example"], name)
                    self.assertEqual(a["seed"], 42)
                    self.assertEqual(a["frames"][0], b["frames"][0])
                    self.assertEqual(
                        [f["time"] for f in a["frames"]], [f["time"] for f in b["frames"]]
                    )
                    expected = _comparison(a)
                    self.assertEqual(data["comparison"]["label"], expected["label"])
                    first = np.asarray([f["action"] for f in a["frames"][1:]])
                    second = np.asarray([f["action"] for f in b["frames"][1:]])
                    np.testing.assert_array_equal(second, expected["actions"])
                    self.assertEqual(np.any(first != second, axis=0).sum(), 1)
                    self.assertNotEqual(a["frames"][-1]["success"], b["frames"][-1]["success"])

    def test_controls_match_camera_and_contacts(self):
        actions = [[4.0]] * 3
        run = record("gripper", actions)
        self.assertEqual(len(run["frames"]), 4)
        self.assertEqual(run["frames"][0]["contacts"], [])
        env = make("gripper")
        for action, frame in zip(actions, run["frames"][1:], strict=True):
            obs, reward, _, _, info = env.step(action)
            self.assertEqual(frame["action"], action)
            self.assertEqual(frame["state"], obs.tolist())
            self.assertEqual(frame["time"], info["time"])
            self.assertEqual(frame["reward"], reward)
        self.assertTrue(frame["success"])
        left = next(c for c in frame["contacts"] if run["aliases"].get(c["b"]) == "jaws.left")
        self.assertAlmostEqual(left["force"][0], obs[-2])
        for mesh, pose in zip(run["mesh"], frame["poses"], strict=True):
            self.assertLess(max(mesh["faces"]), len(mesh["xyz"]) / 3)
            self.assertEqual(len(pose), 12)
            if mesh["name"] == "body.0":
                np.testing.assert_array_equal(pose[:3], obs[2:5])
        self.assertFalse(record("gripper", [[0.0]] * 3)["frames"][-1]["success"])

    def test_custom_task_offline_export(self):
        config = example("push")
        config["instruction"] = "</script><script>alert('unsafe')</script>"
        config["cameras"] = []
        config["max_steps"] = 2
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.html"
            export(path, config)
            with self.assertRaises(FileExistsError):
                export(path, config)
            page = path.read_text(encoding="utf-8")
        self.assertNotIn(config["instruction"], page)
        payload = json.loads(page.split('type="application/json">')[1].split("</script>")[0])
        self.assertEqual(payload["scenes"], [])
        self.assertNotIn("comparison", payload)
        self.assertEqual(payload["run"]["instruction"], config["instruction"])
        self.assertEqual(len(payload["run"]["frames"]), 3)
        self.assertNotIn("/* VIEWER */", page)
        self.assertIn("webgl2", page)
        self.assertNotIn("<script src=", page)

    def test_button_displacement_contact_and_switch_are_distinct(self):
        run = record("button")
        self.assertEqual(run["names"][-3:], ("travel_mm", "pressed", "contact_N"))
        self.assertTrue(run["frames"][-1]["success"])
        np.testing.assert_allclose(run["frames"][-1]["state"][-3:], [12, 1, 1.2], atol=1e-4)
        for effort, travel, pressed in ((0.4, 4, 0), (2.3, 18, 1)):
            last = record("button", [[effort]] * 40)["frames"][-1]
            self.assertFalse(last["success"])
            np.testing.assert_allclose(last["state"][-3:], [travel, pressed, effort], atol=1e-4)
        released = record("button", [[1.2]] * 24 + [[-1]] * 16)["frames"][-1]
        np.testing.assert_allclose(released["state"][-3:], 0, atol=1e-8)

    def test_invalid_trajectory(self):
        for bad in ([], [1], [[-5]], [[True]], [[float("nan")]], [[0]] * 26):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                record("push", bad)

    def test_new_experiments_respond_to_control_changes(self):
        # Check both inputs from the same reset. A held grip should leave
        # the scale unloaded. Advancing without aligning should miss the key.
        for name, alternative, expected in [
            ("release", [5.0], 0.0),
            ("gantry", [0.0, 1.4], 0.0),
            ("press", [0.0], 0.05 * 9.81),
            ("pendulum", [0.0], 0.0),
            ("conveyor", [0.0], 0.0),
            ("impact", [0.0], 0.17),
        ]:
            with self.subTest(scene=name):
                run = record(name, seed=42)
                frames = run["frames"]
                self.assertTrue(frames[-1]["success"])
                self.assertEqual(len(frames), run["steps"] + 1)
                other = record(name, [alternative] * run["steps"], seed=42)
                self.assertEqual(frames[0], other["frames"][0])
                last = other["frames"][-1]
                self.assertFalse(last["success"])
                index = run["names"].index(run["goal"]["field"])
                self.assertAlmostEqual(
                    last["state"][index], expected, delta=0.1 if name == "pendulum" else 1e-4
                )
                if name == "release":
                    self.assertGreater(frames[10]["state"][2], 0.24)
                    self.assertLess(frames[-1]["state"][2], 0.1)
                    self.assertGreater(last["state"][2], 0.24)
                if name == "impact":
                    self.assertTrue(
                        any(
                            {hit["a"], hit["b"]} == {"body.0", "body.1"}
                            for frame in frames
                            for hit in frame["contacts"]
                        )
                    )
