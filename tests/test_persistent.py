import json
import unittest

import numpy as np

from robophysics import World
from robophysics.rigid import Body, step_bodies
from robophysics.world_batch import WorldBatch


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

    def test_world_replay_and_failed_retries(self):
        blocks = [
            Body(0.2, [0, 0, 0.025 + 0.05 * i], half_extents=[0.04, 0.04, 0.025]) for i in range(4)
        ]
        w = World(dt=0.002, bodies=blocks, floor=0, iterations=4, warm_start=True)
        w.step(steps=2)
        self.assertGreater(w.diagnostics().warm_starts, 0)
        saved = json.loads(json.dumps(w.state_dict(), allow_nan=False))
        w.contacts[0].impulse[:] = np.nan
        self.assertEqual(saved, w.state_dict())
        with self.assertRaises(FloatingPointError):
            w.step_adaptive(max_contact_error=1e-12, max_iterations=8, max_substeps=2)
        self.assertEqual(saved, w.state_dict())
        w.step()
        expected = w.state_dict()
        w.restore(saved)
        saved["warm_start"]["contacts"][0]["normal"] = [0, 0, 0]
        with self.assertRaises(ValueError):
            w.restore(saved)
        w.step()
        self.assertEqual(w.state_dict(), expected)
        w.reset()
        w.step()
        self.assertEqual(w.diagnostics().warm_starts, 0)

    def test_retry_discards_mismatched_timestep_and_impacts(self):
        ball = Body(1, [0, 0, 0.1], radius=0.1)
        w = World(dt=0.002, bodies=[ball], floor=0, warm_start=True)
        w.step()
        _, count = w.step_adaptive({"forces": [[1, 0, 0]]}, max_travel=2e-6)
        self.assertEqual(count, 2)
        self.assertEqual(w.diagnostics().warm_starts, 1)
        w.step()
        self.assertEqual(w.diagnostics().warm_starts, 0)
        ball.velocity[2] = -1
        w = World(dt=0.002, bodies=[ball], floor=0, warm_start=True)
        w.step()
        self.assertTrue(w.contacts)
        self.assertEqual(w.state_dict()["warm_start"]["contacts"], [])
        batch = WorldBatch(w, 2)
        self.assertEqual(batch.state_dict(), [w.state_dict()] * 2)
        with self.assertRaises(ValueError):
            World(dt=0.002, bodies=[ball], max_impacts=2, warm_start=True)

    def test_islands_match_independent_worlds(self):
        # Interleave the body indices. Consecutive slots belong to different islands.
        blocks = [
            Body(0.2, [0, 0, 0.025 + 0.05 * i], half_extents=[0.04, 0.04, 0.025]) for i in range(4)
        ]
        balls = [Body(1, [0, 1 + i, 0.1], radius=0.1) for i in range(4)]

        def scene(bodies):
            return World(dt=0.002, bodies=bodies, floor=0, iterations=4, warm_start=True)

        together = scene([b for pair in zip(blocks, balls, strict=True) for b in pair])
        stack_world = scene(blocks)
        ball_world = scene(balls)
        options = {"max_contact_error": 1e-4, "max_iterations": 512, "max_substeps": 1}
        for _ in range(4):
            combined, _ = together.step_adaptive(**options)
            report = together.diagnostics()
            self.assertEqual(report.contact_islands, 5)
            for offset, world in enumerate((stack_world, ball_world)):
                reference, _ = world.step_adaptive(**options)
                for i in range(4):
                    for field in ("position", "rotation", "velocity", "angular_momentum"):
                        np.testing.assert_array_equal(
                            combined[f"body.{2 * i + offset}.{field}"],
                            reference[f"body.{i}.{field}"],
                        )
            self.assertEqual(
                report.contact_row_updates,
                sum(w.diagnostics().contact_row_updates for w in (stack_world, ball_world)),
            )
            self.assertEqual(report.solver_iterations, stack_world.diagnostics().solver_iterations)
        saved = together.state_dict()
        with self.assertRaises(FloatingPointError):
            together.step_adaptive(max_contact_error=1e-12, max_iterations=4, max_substeps=1)
        self.assertEqual(together.state_dict(), saved)
