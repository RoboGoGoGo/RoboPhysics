"""Material estimates from paired thermal measurements."""

import math
import unittest
from importlib.util import find_spec

import numpy as np

from benchmarks.thermal_touch import PROBES, SAMPLES, START, match, response, touch
from robophysics.sensors import thermal_fraction


class ThermalTouchTests(unittest.TestCase):
    def test_unknown_common_temperature_cancels(self):
        start = np.array(START)
        kwargs = {"elapsed": 0.5, "diffusivity": 2.5e-7, "depth": 0.00015}
        scale = math.erfc(0.00015 / (2 * math.sqrt(2.5e-7 * 0.5)))
        objects = np.array([280, 310, 320])
        readings = start + (objects[:, None] - start) * 0.75 * scale
        np.testing.assert_allclose(thermal_fraction(start, readings, **kwargs), 0.75)
        self.assertAlmostEqual(thermal_fraction(start[::-1], readings[2, ::-1], **kwargs), 0.75)

    def test_contrast_and_validity(self):
        def estimate(start, t, depth=0.00025):
            return thermal_fraction(start, [300, 295], t, depth=depth, diffusivity=3.6e-7)

        self.assertIsNone(estimate(START, 0))
        self.assertIsNone(estimate(START, 1e-7))
        self.assertIsNone(estimate([300, 300], 0.5))
        for start in [[1], [0, np.nan], [-1, 300]]:
            with self.assertRaises(ValueError):
                estimate(start, 0.5)
        with self.assertRaises(ValueError):
            estimate(START, 1, -1)

    def test_ambiguous_hot_probe(self):
        pairs = []
        for index, value, expected in [(0, 286, 1 / 3), (2, 300, 0.8)]:
            reads = [touch(SAMPLES[index], value, PROBES[0], p)[-1] for p in START]
            b = thermal_fraction(START, reads, 0.5, depth=0.00015, diffusivity=2.5e-7)
            self.assertAlmostEqual(b, expected, delta=0.002)
            pairs.append(reads)
        self.assertLess(abs(pairs[0][0] - pairs[1][0]), 0.01)
        self.assertGreater(abs(pairs[0][1] - pairs[1][1]), 4.2)

    @unittest.skipUnless(find_spec("scipy"), "Analytical contact comparison needs SciPy")
    def test_resistance_fit_across_probes(self):
        eff = np.sqrt(np.prod(SAMPLES, axis=1))
        for probe in PROBES:
            template = response(probe, eff, np.arange(0, 8.1e-4, 1.3e-5))
            exact = response(probe, eff, np.array([5e-4]))[:, 0]
            pairs = np.array(
                [
                    np.stack([touch(s, 296, probe, p, 5e-4, refine=2) for p in START], axis=1)
                    for s in SAMPLES
                ]
            )
            np.testing.assert_allclose(pairs[..., 0], 310 - 14 * exact, atol=0.02, rtol=0)
            np.testing.assert_array_equal(match(template, pairs), [0, 1, 2])
            self.assertFalse(np.array_equal(match(template[:, :1], pairs), [0, 1, 2]))
