import unittest

import numpy as np

from robophysics.arm import Arm
from robophysics.contact import Sphere
from robophysics.rigid import Body, PadCompliance, step


def jaws():
    return Arm(
        np.array([0, 0, 0]),
        np.array([-1, 0, 1]),
        np.zeros((3, 3)),
        np.array([np.eye(3)] * 3),
        np.array([[1.0, 0.0, 0.0]] * 2),
        np.zeros((3, 3)),
        np.zeros((3, 3, 3)),
        np.array([0.0, 0.08, 0.08]),
        np.zeros(2),
        np.zeros(2),
        np.array([0.0, 0.0, -9.81]),
        np.array([True, True]),
    )


class RigidTests(unittest.TestCase):
    def test_spin_shares_slide_limit_and_conserves_angular_momentum(self):
        # A rotating disk on a coaxial shaft touches a free sphere. The
        # normal load has no moment about the shaft axis.
        arm = jaws()._replace(
            gravity=np.zeros(3), slide=np.array([False, True]), armature=np.array([0.002, 0.0])
        )
        pad = Sphere(1, (-0.0249, 0.0, 0.0), 0.005, 0.5)
        for speed in (0.0, 0.1):
            obj = Body(0.2, [0.0, 0.0, 0.0], radius=0.02)
            obj.velocity[1] = speed
            _, v, hits = step(
                arm,
                [0.0, 0.0],
                [10.0, 0.0],
                [0.0, 0.0],
                0.001,
                obj,
                [pad],
                pad_compliance=PadCompliance(40000.0, 20.0, 0.003),
            )
            self.assertEqual(len(hits), 1)
            hit = hits[0]
            normal = hit.normal @ hit.impulse
            shear = hit.impulse - normal * hit.normal
            self.assertGreater(hit.spin_impulse, 0)
            self.assertAlmostEqual(
                np.hypot(np.linalg.norm(shear), hit.spin_impulse / 0.002), 0.5 * normal, places=10
            )
            self.assertAlmostEqual(obj.angular_momentum[0], hit.spin_impulse, places=12)
            self.assertAlmostEqual(0.002 * v[0] + obj.angular_momentum[0], 0.02, places=12)
            self.assertLess(v[0], 10.0)
            if speed:
                self.assertLess(obj.velocity[1], speed)
                self.assertLess(hit.spin_impulse, 0.002 * 0.5 * normal)
            else:
                self.assertAlmostEqual(hit.spin_impulse, 0.002 * 0.5 * normal, places=12)

    def test_finite_patch_is_dissipative_in_sparse_scene(self):
        from robophysics.rigid import step_scene

        arm = jaws()._replace(gravity=np.zeros(3))
        for extra in (0, 1, 4):
            bodies = [Body(0.1, [1.0 + i, 0.0, 0.0], radius=0.02) for i in range(extra)]
            obj = Body(0.2, [0.0, 0.0, 0.0], radius=0.02)
            bodies.append(obj)
            obj.angular_momentum[0] = 0.001
            q, v = [-0.025, 0.025], [0.0, 0.0]
            pads = [Sphere(i, (0.0, 0.0, 0.0), 0.005) for i in (1, 2)]
            options = {"pad_compliance": PadCompliance(40000.0, 20.0, 0.003)}
            for _ in range(100):
                initial = obj.angular_momentum[0]
                q, v, hits = step_scene(arm, q, v, [10.0, -10.0], 0.001, bodies, pads, **options)
                self.assertTrue(all(h.body == extra for h in hits))
                self.assertLessEqual(abs(obj.angular_momentum[0]), abs(initial) + 1e-14)
            self.assertAlmostEqual(obj.angular_momentum[0], 0.0, places=12)
            self.assertAlmostEqual(obj.position[0], 0.0, places=10)
        for radius in (-0.001, np.nan, np.inf):
            with self.assertRaises(ValueError):
                PadCompliance(40000.0, 20.0, radius)

    def test_pad_spring_load_and_release(self):
        obj = Body(0.2, [0.0, 0.0, 0.0], half_extents=[0.02] * 3)
        arm = jaws()._replace(gravity=np.zeros(3))
        pads = [Sphere(i, (0.0, 0.0, 0.0), 0.005) for i in (1, 2)]
        q, v = np.array([-0.025, 0.025]), np.zeros(2)
        material = PadCompliance(40000.0, 20.0)
        for _ in range(120):
            q, v, hits = step(arm, q, v, [10.0, -10.0], 0.001, obj, pads, pad_compliance=material)
        # Each normal spring supports 10 N at a compression of 0.25 mm.
        np.testing.assert_allclose(q, [-0.02475, 0.02475], atol=1e-9, rtol=0.0)
        np.testing.assert_allclose([h.normal @ h.impulse / 0.001 for h in hits], 10.0, atol=1e-6)
        _, _, hits = step(
            arm, q, [-1.0, 1.0], [0.0, 0.0], 0.001, obj, pads, pad_compliance=material
        )
        self.assertEqual(hits, [])
        for invalid in ((-1.0, 0.0), (0.0, 0.0), (10.0, -1.0), (1.0, np.nan)):
            with self.assertRaises(ValueError):
                PadCompliance(*invalid)

    def test_feedback_uses_current_joint_state_and_validates_effort(self):
        obj = Body(0.1, [0.4, 0.0, 0.0], radius=0.02)

        def controller(mass, bias, origins, rotations):
            np.testing.assert_allclose(origins[1], [0.05, 0.0, 0.0])
            np.testing.assert_allclose(rotations[2], np.eye(3))
            return bias + mass @ np.array([1.0, 2.0])

        _, v, _ = step(jaws(), [0.05, 0.08], [0.0, 0.0], controller, 0.001, obj, [])
        np.testing.assert_allclose(v, [0.001, 0.002])
        before = obj.position.copy()
        for value in ([1.0], [0.0, np.inf]):
            with self.assertRaises(ValueError):
                step(jaws(), [0.0, 0.0], [0.0, 0.0], lambda *args, out=value: out, 0.001, obj, [])
        np.testing.assert_array_equal(obj.position, before)

    def test_swept_pad_against_moving_sphere(self):
        # Neither motion alone covers the initial gap.
        obj = Body(0.2, [0.0, 0.0, 0.0], radius=0.02)
        obj.velocity[0] = -1.0
        pad = Sphere(1, (0.0, 0.0, 0.0), 0.005)
        q, _, hits = step(jaws(), [-0.0265, 0.2], [1.0, 0.0], [0.0, 0.0], 0.001, obj, [pad])
        self.assertEqual(len(hits), 1)
        self.assertAlmostEqual(obj.position[0] - q[0], 0.025)

    def test_symmetric_pinch_threshold(self):
        # Two force-driven sliders supporting a 200 g block against gravity.
        # Maximum static upward force is twice mu times the force on each pad.
        arm = jaws()
        pads = [Sphere(i, (0.0, 0.0, 0.0), 0.005) for i in (1, 2)]
        for load in (0.0, 1.0, 1.9, 2.1, 4.0):
            obj = Body(0.2, [0.0, 0.0, 0.0], half_extents=[0.02, 0.02, 0.04])
            q, v = [-0.025, 0.025], [0.0, 0.0]
            for _ in range(25):
                q, v, contacts = step(arm, q, v, [load, -load], 0.001, obj, pads, iterations=48)
            expected = min(0.0, 2 * 0.5 * load / obj.mass - 9.81) * 0.025
            self.assertAlmostEqual(obj.velocity[2], expected, places=6)
            if load:
                self.assertEqual(len(contacts), 2)
                for impact in contacts:
                    self.assertAlmostEqual(impact.normal @ impact.impulse, load * 0.001, places=7)

    def test_rest_and_friction(self):
        obj = Body(0.2, [0.0, 0.0, 0.02], half_extents=[0.04, 0.04, 0.02])
        obj.velocity[0] = 1.0
        arm = jaws()
        for _ in range(20):
            _, _, contacts = step(
                arm, [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], 0.001, obj, [], floor=0.0
            )
        self.assertAlmostEqual(obj.velocity[0], 1 - 9.81 * 0.5 * 0.02, places=5)
        self.assertAlmostEqual(obj.position[2], 0.02, places=6)
        self.assertEqual(len(contacts), 4)

    def test_no_support_across_gap(self):
        obj = Body(0.2, [0.0, 0.0, 0.0], radius=0.02)
        _, _, hits = step(
            jaws(),
            [-0.04, 0.04],
            [0.0, 0.0],
            [4.0, -4.0],
            0.001,
            obj,
            [Sphere(i, (0.0, 0.0, 0.0), 0.005) for i in (1, 2)],
        )
        self.assertEqual(hits, [])
        self.assertAlmostEqual(obj.velocity[2], -0.00981)

    def test_free_rotation(self):
        obj = Body(0.25, [0.0, 0.0, 0.0], half_extents=[0.01, 0.03, 0.04])
        obj.angular_momentum[:] = [1e-4, 2e-4, -3e-4]
        initial = obj.angular_momentum.copy()
        for _ in range(15):
            step(jaws(), [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], 0.001, obj, [])
        np.testing.assert_allclose(obj.angular_momentum, initial, atol=1e-14)
        np.testing.assert_allclose(obj.rotation.T @ obj.rotation, np.eye(3), atol=1e-12)

    def test_joint_friction_regularization(self):
        obj = Body(0.25, [0.0, 0.0, 0.0], radius=0.01)
        _, v, _ = step(
            jaws(),
            [0.0, 0.0],
            [0.0, 0.0],
            [0.5, 0.5],
            0.001,
            obj,
            [],
            frictionloss=[1.0, 1.0],
            slip_speed=[0.0, 0.01],
        )
        self.assertAlmostEqual(v[0], 0.0)
        # At low speeds the second joint sees 100 N s/m implicit damping.
        self.assertAlmostEqual(v[1], 0.5 * 0.001 / (0.08 + 0.001 * 100))

    def test_impact_conserves_horizontal_momentum(self):
        obj = Body(0.2, [0.0, 0.0, 0.0], radius=0.02, friction=0.0)
        _, v, hits = step(
            jaws(),
            [-0.025, 0.05],
            [1.0, 0.0],
            [0.0, 0.0],
            0.001,
            obj,
            [Sphere(1, (0.0, 0.0, 0.0), 0.005)],
        )
        self.assertEqual(len(hits), 1)
        self.assertAlmostEqual(v[0], obj.velocity[0])
        self.assertAlmostEqual(0.08 * v[0] + 0.2 * obj.velocity[0], 0.08)


def test_sweep_matches_stable_contact_order_for_anisotropic_scenes():
    from robophysics._collision import overlapping_pairs

    rng = np.random.default_rng(381)
    for axis in (0, 1, 2, None):
        centers = rng.integers(-3, 4, size=(160, 3)) * 0.01
        if axis is not None:
            centers[:, axis] *= 10
        bodies = [Body(1, p, radius=0.025) for p in centers]
        motion = rng.integers(-1, 2, size=centers.shape) * 0.01
        low = np.minimum(centers, centers + motion) - 0.025 - 1e-7
        high = np.maximum(centers, centers + motion) + 0.025 + 1e-7
        overlap = (low[:, None] <= high[None, :]).all(-1)
        order = np.argsort(low[:, 0], kind="stable")
        expected = [
            (min(i, j), max(i, j))
            for k, i in enumerate(order)
            for j in order[:k]
            if overlap[i, j] and overlap[j, i]
        ]
        actual = list(overlapping_pairs(bodies, motion, np.zeros(len(bodies))))
        assert actual == expected
