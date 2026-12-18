import json
import unittest
from importlib.util import find_spec

import numpy as np

from robophysics import objects
from robophysics.fill import make_station
from robophysics.sensors import (
    LoadCell,
    Pressure,
    Sensor,
    SensorSuite,
    Touch,
    Wrench,
    mass_from_motion,
)
from robophysics.world_batch import WorldBatch


class DynamicMassTests(unittest.TestCase):
    def test_moving_tare_and_payload(self):
        # A piecewise constant acceleration profile has an exact integral.
        dt, gravity = 0.02, 4.0
        v = h = platform_v = platform_h = 0.0
        readings = []
        for g, a in [(-4, 0), (-4, 0), (22, -7), (-1, 6), (-4, 1)]:
            h += dt * (v + 0.5 * g * dt)
            v += dt * g
            platform_h += dt * (platform_v + 0.5 * a * dt)
            platform_v += dt * a
            readings.append(0.15 * (gravity + g) + 0.025 * a)
            result = mass_from_motion(
                readings, dt, h, tare_mass=0.025, tare_rise=platform_h, gravity=gravity
            )
            if len(readings) <= 2:
                self.assertIsNone(result)
            else:
                self.assertAlmostEqual(result, 0.15, places=12)

    def test_static_load_and_bad_measurements(self):
        self.assertAlmostEqual(mass_from_motion([0.981] * 10, 0.01, 0), 0.1)
        self.assertIsNone(mass_from_motion([0.0] * 10, 0.01, -0.04905))
        for f in ([], [[1]], [np.nan]):
            with self.assertRaises(ValueError):
                mass_from_motion(f, 0.01, 0)
        for keyword in (
            {"gravity": 0},
            {"tare_mass": -1},
            {"tare_rise": np.inf},
            {"min_travel": 0},
        ):
            with self.assertRaises(ValueError):
                mass_from_motion([1], 0.01, 0, **keyword)


def host(a):
    return a.cpu().numpy() if hasattr(a, "cpu") else a


def readings(env):
    return SensorSuite(
        env,
        {
            "finger": Wrench("probe.0", origin=(0, 0, 0.4)),
            "valve": Wrench("tap.handle", origin=(0, 0, 0.4)),
            "touch": Touch("probe.0"),
            "pressure": Touch("tap.handle", area=0.0004),
            "enc": "arm.q",
            "voltage": "drive.cell.terminal_voltage",
            "current": "drive.coil.current",
            "winding": "drive.winding.temperature",
            "cup": Pressure("cup.tank"),
            "force": LoadCell("platform.spring"),
            "delayed": Sensor("arm.q", delay=2, noise=0.0001),
        },
        stride=5,
        seed=123,
    )


def compare(case, device):
    ref = readings(make_station())
    env = WorldBatch(make_station(), 2, device=device)
    if device != "cpu":
        env.capture()
    measured = readings(env)
    for i in range(15):
        actual = measured.step({"arm.effort": [[0.2], [0.0]]})
        expected = ref.step({"arm.effort": [0.2]})
        for key, value in expected.items():
            np.testing.assert_allclose(
                host(actual[key])[0], value, atol=1e-9, rtol=1e-9, err_msg=key
            )
        if i == 1:
            force = expected["finger"]
            case.assertGreater(expected["touch"], 0)
            np.testing.assert_allclose(expected["valve"], -force)
            case.assertAlmostEqual(force[5], -0.085 * expected["valve"][1], delta=0.005)
            case.assertAlmostEqual(expected["pressure"] * 0.0004, expected["touch"])
            case.assertEqual(host(actual["touch"])[1], 0)
    case.assertGreater(expected["current"], 0)
    case.assertLess(expected["voltage"], 6)
    case.assertGreater(expected["winding"], 293)
    case.assertGreater(expected["cup"], 0)
    case.assertGreater(expected["force"], 0)
    saved = json.loads(json.dumps(measured.state_dict(), allow_nan=False))
    next_frame = measured.step()
    restored = measured.restore(saved)
    for key in actual:
        np.testing.assert_array_equal(host(restored[key]), host(actual[key]))
    again = measured.step()
    for key in again:
        np.testing.assert_array_equal(host(again[key]), host(next_frame[key]))


class SensorTests(unittest.TestCase):
    def test_feedback(self):
        compare(self, "cpu")

    @unittest.skipUnless(find_spec("torch"), "requires CUDA extra")
    def test_feedback_cuda(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("no CUDA device")
        compare(self, "cuda")

    def test_delay_calibration_reset_and_snapshot(self):
        w = objects.reservoir(volume=0.001).world(dt=0.01)
        settings = {
            "gauge": Sensor(
                Pressure("tank"), gain=2, bias=1, resolution=10, limits=(0, 2300), delay=2
            ),
            "noisy": Sensor("tank.pressure", noise=1),
        }
        suite = SensorSuite(w, settings, stride=3, seed=4)
        self.assertEqual(suite.period, 0.03)
        zero = suite.observe()
        self.assertEqual(zero["gauge"], 1960)
        zero["gauge"][...] = 0
        first = suite.step({"tank.0.pressure": 500})
        self.assertEqual(first["gauge"], 1960)
        self.assertEqual(suite.step()["gauge"], 1960)
        saved = json.loads(json.dumps(suite.state_dict()))
        self.assertEqual(suite.step()["gauge"], 2300)
        reference = suite.step()
        twin = SensorSuite(
            objects.reservoir(volume=0.001).world(dt=0.01), settings, stride=3, seed=4
        )
        twin.restore(saved)
        self.assertEqual(twin.step()["gauge"], 2300)
        self.assertEqual(twin.step()["noisy"], reference["noisy"])
        self.assertEqual(suite.reset()["noisy"], zero["noisy"])
        self.assertEqual(suite.sample, 0)
        self.assertEqual(suite.step({"tank.0.pressure": 500})["noisy"], first["noisy"])

    def test_rejected_sensor_or_checkpoint(self):
        w = make_station()
        for source in (
            Touch("tap.opened"),
            LoadCell("tap.handle"),
            Pressure("tap.valve"),
            "tap.handle.invalid",
        ):
            with self.assertRaises((ValueError, KeyError)):
                SensorSuite(w, {"reading": source})
        with self.assertRaises(ValueError):
            Sensor("arm.q", delay=-1)
        suite = readings(w)
        suite.step()
        snapshot = suite.state_dict()
        for bad in (np.nan, [1, 2], True):
            broken = suite.state_dict()
            broken["history"]["current"][0] = bad
            with self.assertRaises(ValueError):
                suite.restore(broken)
            self.assertEqual(snapshot, suite.state_dict())
        with self.assertRaises(ValueError):
            suite.step({"arm.effort": [np.nan]})
        self.assertEqual(snapshot, suite.state_dict())

    def test_floor_and_sphere_reaction(self):
        w = objects.ball([0, 0, 0.02], mass=0.2).world(dt=0.001, floor=0)
        s = SensorSuite(w, {"ball": Wrench("body"), "floor": Wrench("floor"), "pad": Touch("body")})
        out = s.step()
        np.testing.assert_allclose(out["floor"], -out["ball"])
        self.assertAlmostEqual(out["pad"], 0.2 * 9.81)
