"""Independent cable equilibrium, impulse and refinement checks."""

import unittest

import numpy as np

from robophysics.cable import Cable
from robophysics.scene import Fixed

ZERO = (0, 0, 0)


class CableTests(unittest.TestCase):
    def test_hanging_load_includes_distributed_mass(self):
        line = Cable(np.linspace([0, 0, 0.5], [0, 0, 0.3], 16), 0.06, 30)
        self.assertAlmostEqual(line.mass.sum(), 0.012)
        line.pinned[0] = True
        line.mass[-1] += 0.05
        for _ in range(800):
            pins = line.step(0.001, forces=-30 * line.mass[:, None] * line.v, iterations=40)
        # Average tension includes half the cable weight and all the payload.
        self.assertAlmostEqual(line.strain().mean(), (0.05 + 0.012 / 2) * 9.81 / 30, delta=2e-6)
        self.assertAlmostEqual(-pins[0, 2] / 0.001, (0.05 + 0.012) * 9.81, delta=2e-6)
        np.testing.assert_allclose(line.tension, 30 * line.strain(), atol=1e-5)

    def test_guide_transfer_and_refinement(self):
        support = Fixed((0, 0, 0.116), radius=0.048)
        ends = []
        for dt in (0.002, 0.001, 0.0005):
            line = Cable(
                np.linspace([-0.12, 0, 0.2], [0.12, 0, 0.2], 16), 0.1, 30, bending=0.000004
            )
            line.mass[[0, -1]] += [0.02, 0.03]
            impulse = np.zeros(3)
            for _ in range(round(0.14 / dt)):
                line.step(dt, guides=[support], iterations=24)
                impulse += line.guide_impulses[0]
            self.assertLess(impulse[2], 0)
            np.testing.assert_allclose(
                line.mass @ line.v + impulse, [0, 0, -0.14 * 9.81 * line.mass.sum()], atol=1.0e-12
            )
            ends.append(line.x[[0, -1]])
        self.assertLess(np.max(np.abs(ends[-1] - ends[0])), 0.0008)

    def test_interior_contact(self):
        # Neither endpoint touches. Only the middle of the link hits the guide.
        line = Cable([[-0.1, 0, 0.054], [0.1, 0, 0.054]], 0.1, 10, radius=0.005)
        line.step(0.001, guides=[Fixed(ZERO, radius=0.05)], gravity=ZERO)
        np.testing.assert_allclose(line.x[:, 2], 0.055)
        np.testing.assert_allclose(line.mass @ line.v, -line.guide_impulses[0])

    def test_bending_and_pin_motion(self):
        line = Cable([[-0.1, 0, 0], [0, 0.04, 0], [0.1, 0, 0]], 0.1, 20, bending=0.0001)
        line.pinned[0] = True
        line.targets[0, 0] -= 0.0001
        before = line.energy()
        self.assertGreater(before, 0)
        impulse = line.step(0.001, gravity=ZERO)
        np.testing.assert_array_equal(line.x[0], line.targets[0])
        self.assertLess(line.v[1, 1], 0)
        np.testing.assert_allclose(line.mass @ line.v, -impulse[0], atol=1.0e-14)
        np.testing.assert_array_equal(impulse[1:], 0)

    def test_floor_drag(self):
        line = Cable([[0, 0, 0.003], [0.1, 0, 0.003]], 0.1, 20)
        line.v[:, 0] = 1
        p = line.mass @ line.v
        line.step(0.001, floor=0, friction=0.3)
        np.testing.assert_allclose(line.v[:, 0], 1 - 0.3 * 9.81 * 0.001)
        np.testing.assert_allclose(
            line.mass @ line.v + line.floor_impulse,
            p + [0, 0, -0.001 * 9.81 * line.mass.sum()],
            atol=1e-14,
        )

    def test_rejected_state(self):
        with self.assertRaises(ValueError):
            Cable([ZERO, ZERO], 0.1, 50)
        line = Cable([[-0.1, 0, 0], [0.1, 0, 0]], 0.1, 50)
        initial = line.x.copy()
        with self.assertRaises(FloatingPointError):
            line.step(0.001, guides=[Fixed(ZERO, radius=0.04)], gravity=ZERO)
        for kw in ({"iterations": 0}, {"forces": [ZERO]}, {"friction": np.nan}):
            with self.assertRaises(ValueError):
                line.step(0.001, **kw)
        np.testing.assert_array_equal(line.x, initial)
        np.testing.assert_array_equal(line.v, 0)
