"""Check material and multi-body controls, physical signals and replay geometry."""

import unittest

import numpy as np

from robophysics import make
from robophysics.material_trials import Cloth, Rubber, Water
from robophysics.rigid_trials import Rigid
from robophysics.task_config import TaskConfig
from robophysics.tasks import EXAMPLES, example
from robophysics.viewer import record


class MaterialExperiments(unittest.TestCase):
    def test_matched_lanes_and_replay(self):
        names = [name for cls in (Water, Cloth, Rubber, Rigid) for name in cls.controls]
        self.assertEqual(len(set(names)), 24)
        self.assertTrue(set(names).issubset(EXAMPLES))
        for name in names:
            with self.subTest(name=name):
                config = TaskConfig.from_dict(example(name))
                batch, spec = config.build(size=2, seed=42)
                frames = record(name, seed=42)["frames"]
                self.assertEqual(len(frames), config.max_steps + 1)
                start = batch.reset()
                np.testing.assert_array_equal(start[0], start[1])
                np.testing.assert_allclose(start[0], frames[0]["state"])
                self.assertEqual(spec["state_names"], batch.state_names)
                camera = batch.camera("front", *config.camera_size)
                initial = camera.render(lane=0)
                self.assertTrue(initial.instance.any())
                for frame in frames[1:]:
                    state, reward, success = batch.step([frame["action"], [0]])
                    np.testing.assert_allclose(state[0], frame["state"])
                    self.assertAlmostEqual(reward[0], frame["reward"])
                    self.assertEqual(success[0], frame["success"])
                np.testing.assert_array_equal(success, [True, False])
                self.assertNotEqual(
                    frames[-1]["vertices"] or frames[-1]["poses"],
                    frames[0]["vertices"] or frames[0]["poses"],
                )
                lane = batch.lanes[0]
                if isinstance(lane, Rubber):
                    self.assertTrue((np.linalg.det(lane.body.gradients()) > 0).all())
                if isinstance(lane, Cloth):
                    sheet = lane.cloth
                    np.testing.assert_allclose(sheet.x[sheet.pinned], sheet.targets[sheet.pinned])
                if isinstance(lane, Rigid) and name != "tumble":
                    self.assertTrue(any(frame["contacts"] for frame in frames))
                np.testing.assert_array_equal(batch.reset(), start)
                np.testing.assert_array_equal(camera.render(lane=0).instance, initial.instance)

    def test_closed_tank_and_inlet_inventory(self):
        for name, speed in [("dam", 9.81), ("fountain", 1.65), ("jets", 0.2), ("cascade", 0.001)]:
            with self.subTest(name=name):
                env = make(name)
                state, _ = env.reset()
                volume = env.batch.state_names.index("water_ml")
                amount = state[volume]
                for _ in range(env.config.max_steps):
                    state, *_ = env.step([speed])
                    if name != "dam":
                        amount += (
                            state[env.batch.state_names.index("flow_ml_s")] / env.config.control_hz
                        )
                    self.assertAlmostEqual(state[volume], amount)
                self.assertGreaterEqual(env.batch.lanes[0].water.x.min(), 0)
                if name == "fountain":
                    self.assertAlmostEqual(amount, (40 * 12 + 32 * 9) * 0.008**3 * 1e6)

    def test_validation_and_reset(self):
        config = example("curtain")
        config["kwargs"]["device"] = "cuda"
        with self.assertRaises(ValueError):
            make(config)
        env = make("curtain")
        initial = env.render()
        for action in ([], [6], [np.nan], [True], [1, 2]):
            with self.assertRaises(ValueError):
                env.step(action)
        self.assertEqual(env.batch.sample, 0)
        with self.assertRaises(ValueError):
            env.batch.camera("front", 24, 24).render(lane=-1)
        for _ in range(8):
            env.step([-4])
        self.assertFalse(np.array_equal(env.render().rgb, initial.rgb))
        env.reset()
        np.testing.assert_array_equal(env.render().rgb, initial.rgb)
