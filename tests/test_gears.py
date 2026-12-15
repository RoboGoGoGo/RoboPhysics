import unittest

import numpy as np
from test_fixture import slide

from robophysics.fixture import Fixture, Gear
from robophysics.rigid import Body, step_bodies
from robophysics.scene import Fixed


def rotor(x, **options):
    return Fixture(
        [Fixed([x, 1, 0], radius=0.1)], [1.0], [0, 0, 1], [-10, 10], pivot=[x, 1, 0], **options
    )


class GearTests(unittest.TestCase):
    def test_reflected_inertia_reverse_drive_and_loss(self):
        a, b, c = rotor(0), rotor(1, damping=0.2), slide(q=0.01, frictionloss=0.1)
        gears = [Gear(0, 1, -2), Gear(1, 2, 0.05, 0.01)]
        c.effort = 2
        dt = 0.001
        step_bodies([], dt, fixtures=[a, b, c], gears=gears)
        speed = -0.1 * (2 - 0.1) * dt / (a.inertia + 4 * (b.inertia + 0.2 * dt) + 0.01 * c.inertia)
        np.testing.assert_allclose([a.v, b.v, c.v], [speed, -2 * speed, -0.1 * speed])
        c.effort = 0
        a.effort = -5
        for _ in range(250):
            step_bodies([], dt, fixtures=[a, b, c], gears=gears)
        self.assertAlmostEqual(c.q, 0.12)
        np.testing.assert_allclose([a.v, b.v, c.v], 0, atol=1e-10)
        self.assertAlmostEqual(b.q, -2 * a.q)
        self.assertAlmostEqual(c.q, 0.01 + 0.05 * b.q)

    def test_collision_backdrives_rotor(self):
        a, b = rotor(0), slide()
        ball = Body(0.1, [-0.03, 0, 0], radius=0.02)
        ball.velocity[0] = 1
        hits = step_bodies([ball], 0.001, gravity=[0] * 3, fixtures=[a, b], gears=[Gear(0, 1, 0.1)])
        self.assertEqual(len(hits), 1)
        self.assertAlmostEqual(b.v, 0.1 / (ball.mass + b.mass + a.inertia / 0.1**2))
        self.assertAlmostEqual(b.v, 0.1 * a.v)
        self.assertAlmostEqual(ball.velocity[0], b.v)

    def test_mesh_engagement_and_invalid_trains(self):
        a, b, c = rotor(0, v=3), rotor(1), rotor(2)
        for gears in (
            [Gear(0, 3, 2)],
            [Gear(0, 1, 1, 0.02)],
            [Gear(0, 1, 2), Gear(1, 2, 1), Gear(2, 0, 1)],
        ):
            with self.assertRaises(ValueError):
                step_bodies([], 0.01, fixtures=[a, b, c], gears=gears)
            self.assertEqual((a.q, a.v), (0, 3))
        step_bodies([], 0.01, fixtures=[a, b, c], gears=[Gear(0, 1, -1), Gear(1, 2, -1)])
        np.testing.assert_allclose([a.v, b.v, c.v], [1, -1, 1])
        with self.assertRaises(ValueError):
            Gear(0, 1, 0)
