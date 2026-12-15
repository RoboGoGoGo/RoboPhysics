import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

spec = importlib.util.spec_from_file_location(
    "panda_room", Path(__file__).resolve().parents[1] / "scripts/panda_room.py"
)
room = importlib.util.module_from_spec(spec)
spec.loader.exec_module(room)


class TransferTests(unittest.TestCase):
    def test_release_checks_include_each_predicted_drop(self):
        cam = Mock()
        depth = np.zeros((2, 2))
        action = np.zeros((4, 4))
        self.assertEqual(room._guard(cam, depth, action, 0.36), "no_grasp")
        action[:, 3] = [5, -1, 5, 5]
        self.assertEqual(room._guard(cam, depth, action, 0.36), "missing_release")
        cam.check_support.assert_not_called()
        action[3] = [0.32, -0.1, 0.386, -1.0]
        cam.check_support.side_effect = ["clear", "unknown"]
        self.assertEqual(room._guard(cam, depth, action, 0.36), "unknown")
        cam.check_support.assert_called_with(depth, [0.32, -0.1, 0.36], [0.016, 0.022])

    def test_replay_rejects_replaced_array_even_with_fresh_archive_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            path = output / "layout-1-blue-rgb.npz"
            trace = {"action": np.ones((4, 4)), "rgb": np.zeros((1, 2, 2, 3), np.uint8)}
            row = {
                "case": "layout-1",
                "goal": "blue",
                "policy": "rgb",
                "trace_sha256": room._trace_digest(trace),
            }
            np.savez(path, **trace)
            previous = {**row, "sha256": room._digest(path)}
            room._verify_trial(output, previous, row)
            with self.assertRaisesRegex(ValueError, "Replay mismatch"):
                room._verify_trial(output, previous, {**row, "status": "success"})
            trace["action"][2, 0] = -1.0
            np.savez(path, **trace)
            with self.assertRaisesRegex(ValueError, "Archive digest"):
                room._verify_trial(output, previous, row)
            previous["sha256"] = room._digest(path)
            with self.assertRaisesRegex(ValueError, "Archived channels"):
                room._verify_trial(output, previous, row)
