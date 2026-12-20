import unittest

import numpy as np

from robophysics.task_config import TaskConfig, host
from robophysics.tasks import example
from robophysics.viewer import _ALTERNATIVES, _demo


def run_trials(case, device):
    for name in (
        "vacuum_pick",
        "motor_lift",
        "jaw_center",
        "soft_landing",
        "tripod_pick",
        "snap_strip",
        "coil_lift",
        "curved_pick",
    ):
        with case.subTest(name=name):
            task = example(name)
            task["kwargs"]["device"] = device
            config = TaskConfig.from_dict(task)
            batch, spec = config.build(2)
            _, channel, alt = _ALTERNATIVES[name]
            for action in _demo(name, batch, config.max_steps):
                inputs = np.tile(np.asarray(action, float), (2, 1))
                inputs[1, channel] = alt
                state, _, success = batch.step(inputs)
            np.testing.assert_array_equal(host(success), [True, False])
            assert np.isfinite(host(state)).all()
            rgb = batch.camera("side", 48, 64).render(lane=0).rgb
            assert rgb.shape == (48, 64, 3)
            assert len(spec["action_names"]) == len(action)


class ManipulationTasks(unittest.TestCase):
    def test_episodes(self):
        run_trials(self, "cpu")

    def test_cuda(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        run_trials(self, "cuda")
