"""Tests of numerical regression checks and fail-closed reporting."""

import json
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks.validation import GROUPS, engines, evaluate, mechanics, run, systems
from benchmarks.validation.__main__ import main


class ValidationTests(unittest.TestCase):
    def test_known_references(self):
        for case in (mechanics.impact, engines.joint_dynamics, systems.pressure, systems.circuit):
            with self.subTest(case=case.__name__):
                row = evaluate("core", case, quick=True)
                self.assertEqual(row["status"], "pass", row)
                self.assertTrue(row["metrics"])

    def test_manipulation_holds_releases_and_recovers(self):
        report = run(["manipulation"], quick=True)
        self.assertTrue(report["accepted"], report["cases"])
        tripod, lift = report["cases"]
        self.assertEqual(tripod["details"]["open_finger_worlds"], 1)
        self.assertGreater(tripod["metrics"]["open_finger_lift_m"]["peak"], 0)
        self.assertEqual(lift["details"]["misses_by_phase"], [1, 0, 0, 0, 0])
        self.assertEqual(lift["details"]["hold_intervals"], 10)
        self.assertEqual(lift["details"]["placements"], 2)
        self.assertGreater(lift["details"]["peak_pad_force_N"], 1)
        json.dumps(report, allow_nan=False)

    def test_step_reliability(self):
        report = run(["reliability"], quick=True)
        self.assertTrue(report["accepted"], report["cases"])
        rebounds, stack, transmission = report["cases"]
        self.assertEqual(rebounds["details"]["impacts"], 40)
        self.assertGreater(stack["details"]["mean_iterations"], 4)
        self.assertGreater(transmission["details"]["substeps"], transmission["details"]["ticks"])

    def test_mixed_physics(self):
        report = run(["mixed"], quick=True)
        self.assertTrue(report["accepted"], report["cases"])
        self.assertEqual(report["counts"]["pass"], 6)
        json.dumps(report, allow_nan=False)

    def test_missing_and_invalid_data_are_failures(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "column.txt").write_bytes(b"unrecognized data")
            report = run(["measurements"], data_dir=folder)
        self.assertFalse(report["accepted"])
        self.assertEqual(report["counts"]["fail"], 3)
        self.assertIn("pinned", report["cases"][-1]["error"])
        self.assertNotIn("measurements", report["not_run"])
        json.dumps(report, allow_nan=False)

    def test_no_empty_or_nonfinite_pass(self):
        for value in ([], np.nan, np.inf):

            def bad(check, data=value):
                check.error("velocity", data, 1.0)

            self.assertEqual(evaluate("core", bad)["status"], "fail")
        self.assertEqual(evaluate("core", lambda check: None)["status"], "fail")

    def test_thresholds_exceptions_and_exit_codes(self):
        def exceeds(check):
            check.error("delta", [-2.0, 1.0], 1.0)

        def at_limit(check):
            check.error("delta", [-1.0, 1.0], 1.0)

        def diagnostic(check):
            check.error("coarse", 0.2, 0.1, diagnostic=True)

        def unavailable(check):
            raise ImportError("unavailable")

        with patch.dict(GROUPS, {"trial": (exceeds, unavailable, diagnostic, at_limit)}):
            report = run(["trial"])
            self.assertFalse(report["accepted"])
            self.assertEqual(report["counts"], {"fail": 2, "warning": 1, "pass": 1})
            self.assertEqual(report["cases"][0]["metrics"]["delta"]["peak"], 2.0)
        with (
            patch.dict(GROUPS, {"trial": (diagnostic, at_limit)}),
            tempfile.TemporaryDirectory() as tmp,
            redirect_stderr(StringIO()),
        ):
            path = Path(tmp, "out", "report.json")
            args = ["--groups", "trial", "--output", str(path)]
            self.assertEqual(main(args), 0)
            self.assertTrue(json.loads(path.read_text())["accepted"])
            self.assertEqual(main([*args, "--strict"]), 1)
            result = json.loads(path.read_text())
            self.assertFalse(result["accepted"])
            self.assertIn("cuda", result["not_run"])

    def test_engine_comparison_does_not_broadcast_truncated_trace(self):
        with patch.object(engines, "_reference", return_value=np.zeros((1000, 2, 2))):
            with self.assertRaisesRegex(ValueError, "trajectories"):
                engines._joint_errors(None, np.zeros((1, 2, 2)))
