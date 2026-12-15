import unittest

import numpy as np
from test_liquid import block
from test_rigid import jaws

from robophysics.contact import Sphere
from robophysics.rigid import Body, step_bodies, step_scene


def advance(water, bodies, *, pads=(), origin=(0.0, 0.0, 0.0), dt=0.0002):
    return step_scene(
        jaws()._replace(gravity=np.zeros(3)),
        np.zeros(2),
        np.zeros(2),
        np.zeros(2),
        dt,
        bodies,
        pads,
        liquid=water,
        tank_origin=origin,
    )


class WetContact(unittest.TestCase):
    def test_arm_without_payload_commits_water_only_after_contact_success(self):
        from robophysics.scene import Fixed, StaticScene

        water = block()
        water.v[:, 0] = 0.1
        before = [a.copy() for a in water._state()]
        pad = Sphere(1, (0.063, 0.026, 0.045), 0.018)
        scene = StaticScene([Fixed(pad.center, radius=0.01)])
        with self.assertRaisesRegex(ValueError, "Coincident"):
            step_scene(
                jaws(),
                np.zeros(2),
                np.zeros(2),
                np.zeros(2),
                0.0002,
                [],
                [pad],
                scene=scene,
                liquid=water,
            )
        for state, expected in zip(water._state(), before, strict=True):
            np.testing.assert_array_equal(state, expected)
        _, v, _ = advance(water, [], pads=[pad])
        self.assertGreater(v[0], 0.0)
        self.assertAlmostEqual(
            0.08 * v[0] + water.mass * water.v[:, 0].mean(), 0.1 * water.mass, places=13
        )
        self.assertEqual(water.body_impulses.shape, (0, 6))

    def test_no_robot_matches_decoupled_arm(self):
        a, b = block(), block()
        x, y = [Body(0.004, [0.02, 0.045, 0.045], radius=0.025) for _ in range(2)]
        x.velocity[0] = y.velocity[0] = 0.2
        for _ in range(10):
            advance(a, [x])
            step_bodies([y], 0.0002, gravity=(0.0, 0.0, 0.0), liquid=b)
        np.testing.assert_array_equal(x.position, y.position)
        np.testing.assert_array_equal(a.x, b.x)
        np.testing.assert_array_equal(a.body_impulses, b.body_impulses)

    def test_sphere_displaces_liquid_without_spin(self):
        water = block()
        b = Body(0.004, [0.02, 0.045, 0.045], radius=0.025)
        b.velocity[0] = 0.2
        before = b.mass * b.velocity.copy()
        advance(water, [b])
        self.assertTrue(0 < b.velocity[0] < 0.2)
        np.testing.assert_allclose(b.angular_momentum, 0.0, atol=1e-17)
        np.testing.assert_allclose(
            water.mass * water.v.mean(axis=0) + b.mass * b.velocity, before, atol=1e-14
        )
        np.testing.assert_allclose(
            water.body_impulses[0, :3], b.mass * b.velocity - before, atol=1e-14
        )

    def test_angular_response_and_offset_tank(self):
        shift = np.array([0.5, -0.2, 0.1])
        water = block()
        b = Body(0.01, shift + [0.015, 0.03, 0.045], half_extents=[0.03, 0.04, 0.04])
        b.velocity[0] = 0.3
        neighbor = Body(0.01, shift + [0.10, 0.10, 0.10], radius=0.01)
        initial = b.mass * b.velocity.copy()
        advance(water, [neighbor, b], origin=shift)
        self.assertLess(b.velocity[0], 0.3)
        self.assertGreater(b.angular_momentum[2], 0.0)
        np.testing.assert_allclose(b.angular_momentum, water.body_impulses[1, 3:], atol=1e-15)
        np.testing.assert_allclose(water.body_impulses[0], 0.0)
        np.testing.assert_allclose(
            water.mass * water.v.mean(axis=0) + b.mass * b.velocity, initial, atol=1e-14
        )
        # APIC stores part of the angular momentum in each particle's affine field.
        C = water.gradient
        spin = (
            np.stack(
                (C[:, 2, 1] - C[:, 1, 2], C[:, 0, 2] - C[:, 2, 0], C[:, 1, 0] - C[:, 0, 1]), axis=1
            )
            * water.dx**2
            / 4
        )
        liquid_L = water.mass * (np.cross(water.x, water.v) + spin).mean(axis=0)
        rigid_L = b.angular_momentum + np.cross(b.position - shift, b.mass * b.velocity)
        np.testing.assert_allclose(
            liquid_L + rigid_L, np.cross([0.015, 0.03, 0.045], initial), atol=1e-14
        )

    def test_same_step_arm_and_free_body_reactions(self):
        water = block()
        water.v[:, 0] = 0.1
        b = Body(0.01, [0.07, 0.045, 0.045], radius=0.018)
        # Separate the pad from the solid across the width of the flow.
        b.position[1] = 0.063
        pad = Sphere(1, (0.063, 0.026, 0.045), 0.018)
        _, v, contacts = advance(water, [b], pads=[pad])
        self.assertEqual(contacts, [])
        self.assertGreater(v[0], 0.0)
        self.assertGreater(b.velocity[0], 0.0)
        self.assertAlmostEqual(0.08 * v[0], water.boundary_impulses[0, 0], places=13)
        self.assertAlmostEqual(
            0.08 * v[0] + b.mass * b.velocity[0] + water.mass * water.v[:, 0].mean(),
            water.mass * 0.1,
            places=13,
        )

    def test_rotated_box_uses_world_face_normal(self):
        water = block()
        b = Body(0.01, [0.015, 0.045, 0.045], half_extents=[0.04, 0.03, 0.04])
        b.rotation[:] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        b.velocity[0] = 0.3
        advance(water, [b])
        self.assertLess(b.velocity[0], 0.3)
        np.testing.assert_allclose(b.velocity[1:], 0.0, atol=1e-14)

    def test_failed_contact_does_not_publish_predicted_water_state(self):
        water = block()
        water.v[:, 0] = 0.2
        state = [a.copy() for a in water._state()]
        objects = [Body(0.01, [0.02, 0.045, 0.045], radius=0.025) for _ in range(2)]
        with self.assertRaisesRegex(ValueError, "Coincident"):
            advance(water, objects)
        for a, b in zip(state, water._state(), strict=True):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(len(water.body_impulses), 0)
        for obj in objects:
            np.testing.assert_array_equal(obj.velocity, 0.0)
