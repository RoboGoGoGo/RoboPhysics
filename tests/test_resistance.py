import unittest

import numpy as np

from robophysics.calibration import fit_resistance
from robophysics.rigid import Body
from robophysics.sensors import contact_events
from robophysics.surfaces import ContactPair
from robophysics.world import World
from robophysics.world_batch import WorldBatch


def coast(dt=0.001, pair=None):
    b = Body(0.2, [0, 0, 0.05], radius=0.05)
    b.velocity[0] = 1.0
    b.angular_momentum[:] = b.inertia * [0, 20, -4]
    return World(
        dt=dt,
        bodies=[b],
        floor=0,
        iterations=6,
        surfaces={"body.0|floor": pair or ContactPair(0.46, rolling=0.014, spinning=0.009)},
    )


class ResistanceTests(unittest.TestCase):
    def test_coast(self):
        time = np.linspace(0, 0.2, 51)
        rule, rms = fit_resistance(
            time,
            0.75 - time * 0.014 * 9.81 / 1.4,
            10 - time * 0.009 * 9.81 / (0.4 * 0.05),
            radius=0.05,
            friction=0.46,
        )
        np.testing.assert_allclose(rms, 0, atol=1e-12)
        for dt in (0.002, 0.001, 0.0005):
            s = coast(dt, rule).step(steps=round(0.2 / dt))
            error = abs(s["body.0.velocity"][0] - (1 - 0.2 * 0.014 * 9.81 / 1.4))
            self.assertLess(error, 0.1 * dt)
            self.assertAlmostEqual(
                s["body.0.angular_momentum"][2] / 0.0002, -4 + 0.2 * 0.009 * 9.81 / 0.02
            )
        with self.assertRaises(ValueError):
            fit_resistance([0, 1, 2], [1, 0.5, 0], [3, 2, 1], radius=0.1, friction=0.3)

    def exercise(self, device):
        w = coast()
        batch = WorldBatch(w, 2, device=device, body_density=[1.0, 1.25], fused=device == "cuda")
        if device == "cuda":
            batch.capture()
        batch.step()
        state = w.step()
        a = contact_events(w)[0]
        b = contact_events(batch, lane=0)[0]
        for k in ("spin_impulse_Nms", "rolling_impulse_Nms"):
            np.testing.assert_allclose(a[k], b[k], atol=1e-12)
        np.testing.assert_allclose(
            batch.state_dict()[0]["state"]["body.0.angular_momentum"],
            state["body.0.angular_momentum"],
            atol=1e-12,
        )
        self.assertGreater(a["spin_impulse_Nms"], 0)
        self.assertLess(a["rolling_impulse_Nms"][1], 0)
        batch.reset([0])
        self.assertEqual(contact_events(batch, lane=0), [])

    def test_batch(self):
        self.exercise("cpu")

    def test_gpu(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Requires torch")
        if not torch.cuda.is_available():
            self.skipTest("Requires CUDA")
        self.exercise("cuda")

    def test_stop(self):
        pair = ContactPair(0.0, rolling=200, spinning=200)
        np.testing.assert_allclose(
            coast(pair=pair).step()["body.0.angular_momentum"], 0, atol=1e-12
        )
        with self.assertRaises(ValueError):
            World(
                dt=0.001,
                bodies=[Body(0.1, [0, 0, 0.1], half_extents=[0.1] * 3)],
                floor=0,
                surfaces={"body.0|floor": pair},
            )
