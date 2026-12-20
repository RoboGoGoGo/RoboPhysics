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


def test_fused_cuda():
    try:
        import torch
        import triton
    except ImportError:
        raise unittest.SkipTest("requires torch and triton") from None
    if not torch.cuda.is_available() or not triton:
        raise unittest.SkipTest("requires CUDA")
    for name in ("tripod_pick", "curved_pick", "soft_landing", "snap_strip"):
        spec = example(name)
        cpu, _ = TaskConfig.from_dict(spec).build(2)
        spec["kwargs"]["device"] = "cuda"
        config = TaskConfig.from_dict(spec)
        gpu, _ = config.build(2, fused=True)
        _, channel, alt = _ALTERNATIVES[name]
        for a in _demo(name, cpu, config.max_steps):
            u = np.tile(np.array(a, float), (2, 1))
            u[1, channel] = alt
            x, _, goal = cpu.step(u)
            y, _, result = gpu.step(u)
            np.testing.assert_allclose(host(y), x, atol=1e-7, rtol=1e-7, err_msg=name)
            np.testing.assert_array_equal(host(result), goal)
