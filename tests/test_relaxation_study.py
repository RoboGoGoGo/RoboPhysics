"""Reproducible separation of calibration samples and held-out observations."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.relaxation import START, TAU, TEST, fit, measurements, predict


class RelaxationStudy(unittest.TestCase):
    def test_pinned_archive_only(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "other.zip"
            p.write_bytes(b"unknown")
            with self.assertRaisesRegex(ValueError, "Zenodo"):
                list(measurements(p))

    def test_held_point_matches_scalar_forecast_including_no_loss(self):
        for weights in (np.zeros(4), np.array([0.04, 0.07, 0, 0.28])):
            stress = predict(weights, 150000)
            expected = 1 - weights.sum() + np.exp(-(TEST[:, None] - START) / TAU) @ weights
            np.testing.assert_allclose(stress, expected, atol=1e-14, rtol=0)

    @unittest.skipUnless(find_spec("scipy"), "requires the fast extra")
    def test_fit_does_not_interpolate_across_cutoff(self):
        training = np.geomspace(START, 3600, 161)
        weights = np.array([0.13, 0.02, 0.15, 0.1])
        y = 1 - weights.sum() + np.exp(-(training[:, None] - START) / TAU) @ weights
        estimate, _ = fit(training, y, 3600)
        np.testing.assert_allclose(estimate, weights)
        # Place the cutoff just between two measurements. Tampering with
        # the first future sample must leave the entire fitted curve intact.
        a, last = fit(training, y, 3599)
        y[-1] = 99
        b, other = fit(training, y, 3599)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(last, other)
