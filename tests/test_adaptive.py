import unittest

import numpy as np
from test_contact import sheet, slider
from test_liquid import block

from robophysics.actuation import JointMotor
from robophysics.contact import Sphere
from robophysics.rigid import Body
from robophysics.world import World


class AdaptiveTests(unittest.TestCase):
    def test_flow_retries_match_short_steps(self):
        water = block()
        water.v[:, 0] = 1.0
        dt = 0.4 * water.dx / water.sound_speed
        w = World(dt=dt, liquid=water)
        ref = World(dt=dt / 2, liquid=water)
        state, n = w.step_adaptive()
        self.assertEqual(n, 2)
        self.assertEqual(w.time, dt)
        for key, value in ref.step(steps=2).items():
            np.testing.assert_array_equal(value, state[key])

    def test_failed_travel_restores_everything(self):
        b = Body(0.1, [0, 0, 0.02], radius=0.02)
        b.velocity[0] = 2
        w = World(dt=0.001, bodies=[b], floor=0)
        saved = w.state_dict()
        with self.assertRaises(FloatingPointError):
            w.step_adaptive({"forces": [[1, 0, 0]]}, max_substeps=3, max_travel=0.0006)
        self.assertEqual(saved, w.state_dict())
        _, count = w.step_adaptive(max_travel=0.0006)
        self.assertEqual(count, 4)
        self.assertEqual(w.time, 0.001)

    def test_pins_interpolate_and_motor_delay_counts_control_ticks(self):
        film = sheet()
        film.pinned[:] = True
        w = World(
            dt=0.001,
            arm=slider(),
            spheres=[Sphere(1, (0, 0, 1), 0.01)],
            materials={"s": film},
            motor=JointMotor(delay=1),
            effort_limits=[5],
        )
        target = film.x + [0.002, 0, 0]
        state, n = w.step_adaptive(
            {"material.s.targets": target, "arm.command": [1.0]}, max_travel=0.0006
        )
        self.assertEqual(n, 4)
        np.testing.assert_array_equal(state["material.s.position"], target)
        np.testing.assert_allclose(state["material.s.velocity"][:, 0], 2)
        np.testing.assert_array_equal(state["arm.v"], 0)
        self.assertGreater(w.step()["arm.v"][0], 0)
