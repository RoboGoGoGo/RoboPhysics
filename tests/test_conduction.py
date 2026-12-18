"""Independent spatial, temporal and mechanical checks on layered heat flow."""

import unittest

import numpy as np

from robophysics.conduction import Layer, Slab, strip_section


class ConductionTests(unittest.TestCase):
    def test_cell_energy_and_dense_reference(self):
        slab = Slab(
            [Layer(0.003, 4, 0.4, 1.2e6, 340), Layer(0.006, 3, 12, 3.6e6, 290)],
            0.0002,
            resistance=0.0003,
        )
        rng = np.random.default_rng(77)
        dt = 0.013
        for _ in range(10):
            before = slab.temperature.copy()
            power = rng.uniform(-1, 2, 7)
            h = rng.uniform(0, 0.5, 7)
            bath = rng.uniform(300, 310, 7)
            q = slab.step(dt, power=power, loss=h, ambient=bath, right=305)
            after = slab.temperature
            np.testing.assert_allclose(
                slab.capacity * (after - before) / dt,
                q[:-1] - q[1:] + power + h * (bath - after),
                atol=1e-11,
            )
            # Assemble an independent implicit conduction matrix.
            edges = np.diff(np.eye(7), axis=0)
            system = np.diag(slab.capacity / dt + h) + edges.T @ np.diag(slab.link) @ edges
            rhs = slab.capacity / dt * before + power + h * bath
            system[-1, -1] += 2 * 12 * slab.area / 0.002
            rhs[-1] += 305 * 2 * 12 * slab.area / 0.002
            np.testing.assert_allclose(after, np.linalg.solve(system, rhs), atol=1e-11, rtol=0)

    def test_steady_interface_jump(self):
        slab = Slab(
            [Layer(0.005, 5, 2, 1.2e6), Layer(0.012, 6, 20, 3.6e6)],
            0.0004,
            resistance=0.001,
        )
        density = (350 - 290) / (0.005 / 2 + 0.001 + 0.012 / 20)
        distance = np.where(slab.x < 0.005, slab.x / 2, 0.005 / 2 + 0.001 + (slab.x - 0.005) / 20)
        initial = 350 - density * distance
        slab.temperature[:] = initial
        np.testing.assert_allclose(slab.step(3, left=350, right=290), density * slab.area)
        np.testing.assert_allclose(slab.temperature, initial, rtol=0, atol=1e-11)

    def test_insulated_cosine_mode_refines(self):
        errors = []
        for n in [10, 20, 40]:
            slab = Slab([Layer(0.01, n, 10, 1e6)], 0.02)
            # Average the continuous Neumann eigenfunction over each cell.
            shape = 20 * np.cos(np.pi * slab.x / 0.01) * np.sinc(0.5 / n)
            slab.temperature[:] = 300 + shape
            steps = n * n // 5
            for _ in range(steps):
                slab.step(1 / steps)
            expected = 300 + shape * np.exp(-1e-5 * (np.pi / 0.01) ** 2)
            errors.append(np.max(abs(slab.temperature - expected)))
            self.assertAlmostEqual(slab.temperature.mean(), 300, places=10)
            self.assertLess(abs(slab.temperature - 300).max(), 20)
        self.assertTrue(np.all(np.array(errors[:-1]) > 3.6 * np.array(errors[1:])))
        self.assertLess(errors[-1], 0.02)

    def test_one_cell_boundaries_and_stiff_transfer(self):
        one = Slab([Layer(0.01, 1, 1, 1000, 300)], 0.01)
        # Each face conducts 2 W/K, and storage adds 1 W/K at this dt.
        q = one.step(0.1, left=350, right=280, power=5)
        self.assertAlmostEqual(one.temperature[0], 313)
        np.testing.assert_allclose(q, [74, 66])
        pair = Slab([Layer(1, 1, 1e20, 2, 300), Layer(1, 1, 1e20, 1, 330)], 1)
        q = pair.step(0.1)
        np.testing.assert_allclose(pair.temperature, 310)
        self.assertAlmostEqual(q[1], -200)

    def test_invalid_or_unphysical_advance_is_atomic(self):
        for k in [0, np.nan, -1]:
            with self.assertRaises(ValueError):
                Layer(0.01, 1, k, 1)
        layer = Layer(0.01, 3, 1, 1e3)
        with self.assertRaises(ValueError):
            Slab([layer, layer], 0.1, resistance=-0.1)
        a = Slab([layer], 0.01)
        q = a.step(0.2, power=[0, 0, 1])
        before = a.temperature.copy()
        for kwargs in ({"loss": -1}, {"right": np.nan}, {"ambient": -20}, {"power": [1, 2]}):
            with self.assertRaises(ValueError):
                a.step(1, **kwargs)
        with self.assertRaises(FloatingPointError):
            a.step(1, power=-1000)
        np.testing.assert_array_equal(a.temperature, before)
        np.testing.assert_array_equal(a.power, q)

    def test_bonded_strip_and_tip_compliance(self):
        thickness, e = 0.001, 2e9
        layer = Layer(thickness / 2, 3, 1, 1e6, 333.15)
        slab = Slab([layer, layer], 1)
        free = strip_section(slab, e, 100e-6)
        self.assertAlmostEqual(free.neutral, thickness / 2)
        self.assertAlmostEqual(free.strain, 0.004)
        self.assertAlmostEqual(free.curvature, 0)
        self.assertAlmostEqual(free.rigidity, e * thickness**3 / 12)
        bent = strip_section(slab, e, [100e-6, 0])
        self.assertAlmostEqual(bent.strain, 0.002)
        self.assertAlmostEqual(bent.curvature, 1.5 * 0.004 / thickness)
        length, width = 0.03, 0.008
        tip = 0.5 * bent.curvature * length**2
        load = -3 * e * width * thickness**3 / 12 / length**3 * tip
        self.assertAlmostEqual(bent.cantilever(length, length, width), tip)
        self.assertAlmostEqual(bent.cantilever(length, length, width, load), 0)
        self.assertAlmostEqual(strip_section(slab, e, [0, 100e-6]).curvature, -bent.curvature)

    def test_section_resultants_vanish_for_unequal_layers(self):
        slab = Slab([Layer(0.002, 4, 1, 1e6), Layer(0.001, 3, 3, 2e6)], 1)
        slab.temperature[:] += np.arange(7) * 4
        section = strip_section(slab, [2e9, 12e9], [90e-6, 40e-6])
        stress = []
        moments = []
        # Independent two-point quadrature through each cell.
        for dz in [-1, 1]:
            z = slab.x + dz * slab.width / np.sqrt(12) - section.neutral
            free = np.where(slab.x < 0.002, 90e-6, 40e-6) * (slab.temperature - 293.15)
            e = np.where(slab.x < 0.002, 2e9, 12e9)
            force = e * (section.strain - z * section.curvature - free) * slab.width / 2
            stress.append(force.sum())
            moments.append(force @ z)
        self.assertAlmostEqual(sum(stress), 0, places=9)
        self.assertAlmostEqual(sum(moments), 0, places=11)
