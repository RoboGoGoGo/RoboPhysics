import unittest
from importlib.util import find_spec

import numpy as np

from robophysics.elastic import Elastic, SoftBody
from robophysics.linear_elastic import LinearSolid, stiffness


class ElasticAnalysis(unittest.TestCase):
    def test_conforming_alternating_mesh(self):
        for shape in ((1, 1, 1), (3, 4, 2), (2, 2, 2)):
            a, b, c = shape
            body = SoftBody.block(
                (0.2, 0.1, 0.05), shape, Elastic(600, 600, 2100), split="alternating"
            )
            self.assertEqual(len(body.cells), 5 * a * b * c)
            self.assertAlmostEqual(body.volume.sum(), 0.001)
            self.assertAlmostEqual(body.mass.sum(), 0.6)
            faces, owners = body.surface
            self.assertEqual(len(faces), 4 * (a * b + b * c + c * a))
            x, y, z = body.rest[faces].transpose(1, 0, 2)
            center = body.rest[body.cells[owners]].mean(1)
            n = np.cross(y - x, z - x)
            self.assertTrue(((n * (center - x)).sum(1) < 0).all())
            self.assertAlmostEqual(np.linalg.norm(n, axis=1).sum() / 2, 0.07)
        with self.assertRaises(ValueError):
            SoftBody.block((1, 1, 1), shape, body.material, split="other")

    def test_stress_under_dilation_and_shear(self):
        body = SoftBody.block([0.03] * 3, [2] * 3, Elastic(1000, 3000, 15000))
        body.x[:] = body.rest * 1.1
        fields = body.fields()
        np.testing.assert_allclose(fields.volume_ratio, 1.1**3)
        np.testing.assert_allclose(fields.von_mises, 0, atol=1e-9)
        np.testing.assert_allclose(fields.cauchy[:, 0, 0], 15000 * (1.1**3 - 1))
        body.x[:] = body.rest
        body.x[:, 0] += 0.3 * body.rest[:, 1]
        fields = body.fields()
        np.testing.assert_allclose(fields.cauchy[:, 0, 1], 900)
        np.testing.assert_allclose(fields.cauchy, fields.cauchy.swapaxes(1, 2), atol=1.0e-10)
        self.assertAlmostEqual(fields.energy_density @ body.volume, body.energy())
        # A change of observer rotates the stress but leaves its invariants intact.
        body.x[:] = body.x[:, [2, 0, 1]]
        np.testing.assert_allclose(body.fields().von_mises, fields.von_mises)


@unittest.skipUnless(find_spec("scipy"), "requires the fast extra")
class LinearAnalysis(unittest.TestCase):
    def test_stiffness_is_force_derivative(self):
        for material in (
            Elastic(600, 1500, 4200),
            Elastic(600, 1500, 4200, 3),
            Elastic.blatz_ko(400, 2000),
        ):
            for split in ("diagonal", "alternating"):
                body = SoftBody.block((0.1, 0.1, 0.1), (2, 2, 2), material, split=split)
                K = stiffness(body)
                u = np.random.default_rng(0).normal(size=body.x.shape) * 1e-7
                body.x[:] = body.rest + u
                plus = body.internal_forces()
                body.x[:] = body.rest - u
                minus = body.internal_forces()
                np.testing.assert_allclose(
                    (minus - plus).ravel() / 2, K @ u.ravel(), rtol=1e-7, atol=1e-12
                )
                np.testing.assert_allclose(K.toarray(), K.toarray().T, atol=1e-12)
                np.testing.assert_allclose(K @ np.ones(K.shape[0]), 0, atol=1.0e-10)

    def test_free_sides_and_support_force(self):
        # Axial displacement, left/right faces free to contract transversely.
        for m in (Elastic(800, 2400, 6800), Elastic.blatz_ko(120, 1200)):
            body = SoftBody.block((0.12, 0.03, 0.04), (6, 2, 2), m, split="alternating")
            fixed = body.rest == 0
            fixed[:, 0] |= body.rest[:, 0] == 0.12
            strain = 0.002
            drive = np.zeros_like(body.x)
            drive[:, 0] = body.rest[:, 0] * strain
            u, r = LinearSolid(body, fixed).solve(np.zeros_like(body.x), prescribed=drive)
            np.testing.assert_allclose(
                u, body.rest * [1, -m.poisson, -m.poisson] * strain, atol=1e-13
            )
            self.assertAlmostEqual(r[body.x[:, 0] == 0.12, 0].sum(), m.young * strain * 0.03 * 0.04)
            np.testing.assert_allclose(r.sum(0), 0, atol=1e-13)
            np.testing.assert_array_equal(body.x, body.rest)

    def test_bending_symmetry_and_modes(self):
        b = SoftBody.block(
            [0.24, 0.03, 0.03], [16, 2, 2], Elastic(750, 16000, 45000), split="alternating"
        )
        with self.assertRaises(ValueError):
            LinearSolid(b)
        b.pinned[:] = b.rest[:, 0] == 0
        model = LinearSolid(b)
        tip = b.rest[:, 0] == 0.24
        f = np.zeros_like(b.x)
        f[tip, 2] = -0.001 / tip.sum()
        u, r = model.solve(f)
        np.testing.assert_allclose(r.sum(0), [0, 0, 0.001], atol=1e-11)
        self.assertLess(abs(u[tip, 1].mean()), 1e-11)
        frequencies, modes = model.modes(2)
        self.assertAlmostEqual(frequencies[0], frequencies[1], places=8)
        for hz, mode in zip(frequencies, modes, strict=True):
            residual = (model.K @ mode.ravel()).reshape(mode.shape) - (
                2 * np.pi * hz
            ) ** 2 * b.mass[:, None] * mode
            np.testing.assert_allclose(residual[~b.pinned], 0, atol=1.0e-9)
            self.assertAlmostEqual(b.mass @ (mode * mode).sum(1), 1.0)
        with self.assertRaises(ValueError):
            model.modes(0)


@unittest.skipUnless(find_spec("scipy"), "requires the fast extra")
class ElasticStudy(unittest.TestCase):
    def test_study_reference_and_condition_controls(self):
        from benchmarks.elastic_bodies import beam, compression

        diagonal = beam(2, "diagonal")
        coarse = beam(2, "alternating")
        fine = beam(4, "alternating")
        self.assertGreater(abs(diagonal["side_mm"]), 0.1)
        self.assertLess(abs(fine["side_mm"]), 1.0e-8)
        self.assertLess(diagonal["down_mm"], coarse["down_mm"])
        self.assertLess(coarse["down_mm"], fine["down_mm"])
        self.assertLess(abs(1 - fine["down_mm"] / fine["beam_theory_mm"]), 0.12)
        self.assertLess(abs(1 - fine["modes_Hz"][0] / fine["beam_theory_Hz"]), 0.06)
        sliding = compression(4, "foam", False)
        bonded = compression(4, "foam", True)
        self.assertGreater(bonded["force_N"], sliding["force_N"])
        self.assertAlmostEqual(sliding["force_N"], 5.21934, places=4)
        self.assertAlmostEqual(sliding["volume_ratio"], np.sqrt(0.85), places=6)
