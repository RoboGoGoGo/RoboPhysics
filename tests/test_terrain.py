import unittest

import numpy as np
from test_contact import slider

from robophysics.rigid import Body
from robophysics.scene import StaticScene
from robophysics.task_config import TaskConfig
from robophysics.tasks import example
from robophysics.terrain import heightfield, rough_ground, stairs
from robophysics.world import World
from robophysics.world_batch import WorldBatch


class GroundTests(unittest.TestCase):
    def test_scan(self):
        mesh = heightfield([[0, 0.1], [0, 0.1]], (0.5, 0.8), origin=(-0.25, 0, 0.05))
        scene = StaticScene([mesh, *stairs(2, 0.1, 0.3, 1, origin=(1, 0, 0))])
        d, idx = scene.raycast([[0, 0.4, 1], [1.15, 0, 1], [1.45, 0, 1]], [0, 0, -1])
        np.testing.assert_allclose(d, [0.9, 0.9, 0.8])
        np.testing.assert_array_equal(idx, [0, 1, 2])

        def sample(seed):
            return rough_ground((5, 8), 0.1, seed=seed, amplitude=0.008).vertices

        np.testing.assert_array_equal(sample(23), sample(23))
        self.assertFalse(np.array_equal(sample(23), sample(24)))
        with self.assertRaises(ValueError):
            heightfield([[0, 0]], 0.1)

    def test_step(self):
        mesh = heightfield([[0, 0.025], [0, 0.025]], 1.0)
        n = np.array([-0.025, 0, 1])
        n /= np.linalg.norm(n)
        w = World(
            dt=0.001,
            bodies=[Body(0.1, [0.4, 0.2, 0.01] + 0.05 * n, radius=0.05)],
            scene=StaticScene([mesh]),
        )
        b = WorldBatch(w, 2)
        solo = w.step()
        result = b.step()
        self.assertLess(solo["body.0.velocity"][0], 0)
        np.testing.assert_allclose(result["body.0.velocity"][0], solo["body.0.velocity"], atol=1e-9)
        spec = example("push")
        spec["kwargs"]["scene"]["model"]["terrain"] = [
            {
                "name": "ramp",
                "type": "heightfield",
                "params": {"heights": [[0, 0], [0, 0.02]], "spacing": 0.5, "origin": [1, 1, 0]},
            }
        ]
        TaskConfig.from_dict(spec).build()

    def test_impulse(self):
        w = World(dt=0.001, arm=slider(), speed_limits=[2])
        after = w.apply_impulse(1, [0, 0, 0], [4, 0, 0.1])
        np.testing.assert_allclose(after["arm.v"], [1.0])
        with self.assertRaises(ValueError):
            w.apply_impulse(1, [0, 0, 0], [0, 0, 5])
        np.testing.assert_array_equal(w.observe()["arm.v"], after["arm.v"])
