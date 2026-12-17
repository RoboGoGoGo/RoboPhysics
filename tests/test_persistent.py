import unittest

import numpy as np

from robophysics.rigid import Body, step_bodies


def stack(warm):
    bodies = [
        Body(0.2, [0, 0, 0.025 + 0.05 * i], half_extents=[0.04, 0.04, 0.025]) for i in range(4)
    ]
    history = []
    hits = []
    for _ in range(180):
        hits = step_bodies(
            bodies, 0.002, floor=0, iterations=6, previous_contacts=hits if warm else ()
        )
        history.append(
            [abs(0.175 - bodies[-1].position[2]), sum(np.linalg.norm(b.velocity) for b in bodies)]
        )
    return np.mean(history[80:], axis=0)


class PersistentTests(unittest.TestCase):
    def test_resting_stack(self):
        cold = stack(False)
        warm = stack(True)
        self.assertLess(warm[0], 0.65 * cold[0])
        self.assertLess(warm[1], cold[1])

    def test_separated_and_sliding(self):
        b = Body(1, [0, 0, 0.1], radius=0.1)
        b.velocity[0] = 1
        hits = step_bodies([b], 0.005, floor=0)
        self.assertTrue(hits)
        for _ in range(10):
            hits = step_bodies([b], 0.005, floor=0, previous_contacts=hits)
            for hit in hits:
                load = hit.impulse @ hit.normal
                self.assertLessEqual(
                    np.linalg.norm(hit.impulse - load * hit.normal), 0.5 * load + 1e-10
                )
        b.position[2] = 0.5
        before = b.velocity.copy()
        self.assertFalse(step_bodies([b], 0.005, floor=0, previous_contacts=hits))
        np.testing.assert_allclose(b.velocity, before + [0, 0, -0.04905], atol=1e-10)
