"""Recheck water reaction, momentum and clearance throughout each trial."""

import unittest

import numpy as np

from robophysics.task_config import TaskConfig
from robophysics.tasks import example
from robophysics.viewer import record
from robophysics.wet_trials import BasinTest, JetTest


class WetTests(unittest.TestCase):
    def test_water_exchange_and_control(self):
        for name in (*JetTest.controls, *BasinTest.controls):
            with self.subTest(name=name):
                config = TaskConfig.from_dict(example(name))
                batch, _ = config.build(size=2)
                before = batch.observe()
                first = batch.lanes[0]
                water = first.water
                mass = water.mass
                frames = record(name)["frames"]
                for i, frame in enumerate(frames[1:], 1):
                    state, _, success = batch.step([frame["action"], [0]])
                    np.testing.assert_allclose(state[0], frame["state"])
                    self.assertEqual(water.mass, mass)
                    self.assertLess(abs(water.ratio.mean() - 1), 0.02)
                    self.assertIn(water.x.round(6).ravel().tolist(), frame["vertices"].values())
                    u = frame["action"][0]
                    elapsed = i / config.control_hz
                    if isinstance(first, JetTest):
                        # These short impacts stay clear of the tank walls.
                        self.assertGreater(
                            min(water.x.min(), (water.extent - water.x).min()), water.dx
                        )
                        drive = mass * elapsed * np.asarray(first.gravity)
                        if name in ("liftfilm", "shield"):
                            drive[first.axis] += u * mass
                        np.testing.assert_allclose(
                            water.v.mean(0) * mass + first.exchange, drive, atol=1e-13
                        )
                    if name == "waterbrake":
                        self.assertAlmostEqual(
                            first.body.mass * first.body.velocity[0] - first.exchange[0],
                            u * min(elapsed, 0.01),
                            places=12,
                        )
                    elif name == "jetspin":
                        self.assertAlmostEqual(
                            first.spin_impulse, first.body.angular_momentum[2], places=13
                        )
                    elif name == "liftfilm":
                        np.testing.assert_allclose(
                            first.sheet.mass @ first.sheet.v, first.exchange, atol=1e-12
                        )
                    elif name == "shield":
                        sheet = first.sheet
                        np.testing.assert_array_equal(
                            sheet.x[sheet.pinned], sheet.targets[sheet.pinned]
                        )
                    elif name in ("entry", "raft"):
                        body = first.body
                        load = u * min(elapsed, 0.02 if name == "entry" else 0.04)
                        self.assertAlmostEqual(
                            body.mass * (body.velocity[2] + 9.81 * elapsed) + load,
                            first.exchange[2],
                            places=11,
                        )
                    else:
                        duration = min(elapsed, 0.05) if name == "relay" else elapsed
                        self.assertAlmostEqual(
                            first.arm.mass[1] * first.v[0], duration * u + first.driver, places=12
                        )
                        if name == "relay":
                            self.assertAlmostEqual(
                                first.arm.mass[2] * first.v[1], first.receiver, places=12
                            )
                            left, right = first.tools
                            self.assertGreater(
                                right[0].position[0] - left[0].position[0],
                                2 * first.spheres[0].radius,
                            )
                np.testing.assert_array_equal(success, [True, False])
                self.assertTrue(
                    batch.camera("front", *config.camera_size).render(lane=0).instance.any()
                )
                np.testing.assert_array_equal(batch.reset(), before)
