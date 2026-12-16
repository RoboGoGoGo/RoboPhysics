import json
import unittest

from robophysics.task_config import TaskConfig, host
from robophysics.tasks import example


class TaskConfigTests(unittest.TestCase):
    def test_installed_task_contract(self):
        for key in ("push", "station"):
            config = TaskConfig.from_dict(example(key))
            batch, spec = config.build(2, seed=3)
            restored = TaskConfig.from_dict(json.loads(json.dumps(spec))["config"])
            self.assertEqual(restored, config)
            self.assertEqual(spec["task_metadata"]["scene_sha256"], batch.scene_id)
            self.assertEqual(spec["action_names"], batch.action_names)
            self.assertEqual(host(batch.observe()).shape, (2, len(spec["state_names"])))
            self.assertEqual(spec["camera_shapes"][config.cameras[0]], (*config.camera_size, 3))

    def test_invalid_envelope(self):
        original = example("station")
        for changed in (
            {"cameras": "front"},
            {"cameras": ["other"]},
            {"robots": ["other"]},
            {"max_steps": True},
            {"backend": "other"},
            {"kwargs": {}},
            {"kwargs": {**original["kwargs"], "device": "typo"}},
        ):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                TaskConfig.from_dict({**original, **changed})
