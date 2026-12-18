"""Air inventory, calorimetry, compressible flow and piston contact checks."""

import unittest
from importlib.util import find_spec

import numpy as np

from robophysics.pneumatic import (
    AIR,
    CP,
    CRITICAL,
    CV,
    GAMMA,
    Chamber,
    Cylinder,
    Pneumatic,
    R,
    Reservoir,
    Valve,
    mass_flow,
)


class PneumaticTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("scipy"), "requires the fast extra")
    def test_coupled_motion_compared_with_continuous_reference(self):
        from benchmarks.pneumatic import compare

        rows = compare()
        for key, tol in (("position_mm", 0.001), ("temperature_K", 0.002), ("pressure_Pa", 2)):
            errors = np.array([r["max_abs"][key] for r in rows])
            np.testing.assert_allclose(errors[:-1] / errors[1:], 4, rtol=0.06)
            self.assertLess(errors[-1], tol)

    def test_sonic_limit_and_direction(self):
        a, b = Reservoir(300000, 300), Reservoir(50000, 400)
        throat = Reservoir(CRITICAL * a.pressure, 300)
        temperature = 2 * a.temperature / (GAMMA + 1)
        density = throat.pressure / (R * temperature)
        speed = np.sqrt(GAMMA * R * temperature)
        expected = 2e-6 * density * speed
        self.assertAlmostEqual(CRITICAL, 0.528281788)
        self.assertAlmostEqual(mass_flow(a, b, 2e-6), expected, places=14)
        self.assertAlmostEqual(mass_flow(a, throat, 2e-6), expected, places=14)
        self.assertAlmostEqual(mass_flow(b, a, 2e-6), -expected, places=14)
        self.assertLess(mass_flow(a, Reservoir(240000), 2e-6), expected)
        self.assertEqual(mass_flow(a, a, 2e-6), 0)

    def test_choked_rigid_tank_blowdown_converges(self):
        errors = []
        for count in (10, 20, 40):
            p = Pneumatic([Chamber(0.0005, 500000, 300)], valves=[Valve(0, AIR, 2e-6)])
            m0 = p.state.mass[0]
            flux = mass_flow(Reservoir(500000, 300), AIR, 2e-6)
            exponent = (GAMMA - 1) / 2
            duration = 0.27
            exact = (1 + duration * flux * exponent / m0) ** (-1 / exponent)
            for _ in range(count):
                s = p.step(duration / count)
                self.assertLess(AIR.pressure / s.pressure[0], CRITICAL)
            ratio = s.mass[0] / m0
            errors.append(abs(ratio - exact))
            self.assertAlmostEqual(s.temperature[0], 300 * ratio ** (GAMMA - 1), places=10)
            self.assertAlmostEqual(s.pressure[0] / 500000, ratio**GAMMA, places=12)
            self.assertAlmostEqual(p.balance(), 0, places=10)
            self.assertAlmostEqual(s.mass[0] - m0, s.exchanged, places=15)
        np.testing.assert_allclose(np.divide(errors[:-1], errors[1:]), 4, rtol=0.035)
        self.assertLess(errors[-1], 1e-6)

    def test_fill_enthalpy_and_closed_check_valve(self):
        p = Pneumatic(
            [Chamber(1e-3, 50000, 300)],
            valves=[
                Valve(Reservoir(300000, 300), 0, 1e-6),
                Valve(0, Reservoir(600000), 1e-6, check=True),
            ],
        )
        initial = p.state
        s = p.step(0.25, [0.5, 1])
        added = mass_flow(Reservoir(300000, 300), AIR, 0.5e-6) * 0.25
        self.assertAlmostEqual(s.exchanged, added, places=15)
        self.assertEqual(s.flow[1], 0)
        self.assertAlmostEqual(s.enthalpy, added * CP * 300)
        self.assertAlmostEqual(s.internal[0], initial.internal[0] + s.enthalpy)
        self.assertGreater(s.temperature[0], initial.temperature[0])
        self.assertAlmostEqual(p.balance(), 0, places=12)
        self.assertEqual(p.step(1, [0, 1]).exchanged, s.exchanged)

    def test_no_pressure_overshoot_and_internal_conservation(self):
        p = Pneumatic(
            [Chamber(1e-3, 80000, 320), Chamber(2e-3, 350000, 300)], valves=[Valve(0, 1, 1e-5)]
        )
        initial = p.state
        s = p.step(100)
        equilibrium = (80000 + 2 * 350000) / 3
        np.testing.assert_allclose(s.pressure, equilibrium, rtol=1e-14)
        self.assertLess(s.flow[0], 0)
        self.assertEqual(s.exchanged, 0.0)
        self.assertAlmostEqual(s.mass.sum(), initial.mass.sum(), places=15)
        self.assertAlmostEqual(s.internal.sum(), initial.internal.sum(), places=11)
        self.assertGreater(s.temperature[0], initial.temperature[0])
        self.assertLess(s.temperature[1], initial.temperature[1])
        self.assertEqual(s.enthalpy, 0)
        np.testing.assert_allclose(p.step(100).mass, s.mass, atol=1e-15)

    def test_heater_wall_and_rejection(self):
        p = Pneumatic([Chamber(1e-3, 1e5, 295, conductance=2, wall=310)])
        capacity = p.state.mass[0] * CV
        s = p.step(0.5, heaters=[30])
        exact = 325 + (295 - 325) * np.exp(-1 / capacity)
        self.assertAlmostEqual(s.temperature[0], exact)
        self.assertAlmostEqual(s.heat, capacity * (exact - 295))
        self.assertAlmostEqual(p.balance(), 0, places=12)
        with self.assertRaises(FloatingPointError):
            p.step(1.0, heaters=[-1e6])
        self.assertIs(p.state, s)

    def test_reversible_piston_and_double_acting_work(self):
        p = Pneumatic(
            [Chamber(5e-5), Chamber(5e-5)],
            cylinders=[
                Cylinder(
                    0, 7e-4, 0.1, 0.6, b=1, position=0.05, velocity=0.4, stiffness=20, neutral=0.05
                )
            ],
        )
        invariant = p.state.pressure * p.state.volume**GAMMA
        for _ in range(600):
            s = p.step(0.001)
            np.testing.assert_allclose(s.pressure * s.volume**GAMMA, invariant, rtol=5e-14)
        self.assertEqual(s.impact, 0.0)
        self.assertEqual(s.boundary, 0.0)
        self.assertAlmostEqual(p.balance(), 0, places=11)
        self.assertGreater(abs(s.v[0]), 0.02)

    def test_event_inside_step_and_boundary_work(self):
        p = Pneumatic(
            [Chamber(2e-5, 300000)],
            cylinders=[Cylinder(0, 3e-4, 0.02, 0.25, velocity=0.4, damping=4)],
        )
        s = p.step(0.03, loads=[3.5])
        self.assertAlmostEqual(s.q[0], 0.02)
        self.assertEqual(s.v[0], 0.0)
        self.assertLess(s.stops[0], 0.0)
        self.assertGreater(s.impact, 0)
        self.assertGreater(s.friction, 0)
        self.assertAlmostEqual(s.work, 0.07)
        self.assertAlmostEqual(s.boundary, -AIR.pressure * 0.02 * 3e-4)
        self.assertAlmostEqual(p.balance(), 0, places=12)
        s = p.step(0.01)
        self.assertAlmostEqual(s.stops[0], -0.01 * (s.pressure[0] - AIR.pressure) * 3e-4)
        s = p.step(0.001, loads=[-120])
        self.assertLess(s.v[0], 0)
        self.assertEqual(s.stops[0], 0)
        self.assertAlmostEqual(p.balance(), 0, places=12)

    def test_network_balance_with_changing_directions(self):
        p = Pneumatic(
            [Chamber(35e-6), Chamber(50e-6, conductance=0.6), Chamber(0.0002, 270000)],
            cylinders=[Cylinder(0, 4e-4, 0.07, 0.3, b=1, damping=5, position=0.036)],
            valves=[Valve(2, 0, 1.5e-6), Valve(0, 1, 5e-6), Valve(1, AIR, 2.5e-6)],
        )
        mass = p.state.mass.sum()
        signs = set()
        for i in range(1000):
            s = p.step(
                0.0005, [i < 300, 1.0, i > 500], loads=[30 * np.sin(i / 25)], heaters=[1, 0, 0]
            )
            signs.add(np.sign(s.flow[1]))
            self.assertGreaterEqual(s.q[0], 0)
            self.assertLessEqual(s.q[0], 0.07)
        self.assertIn(-1, signs)
        self.assertIn(1, signs)
        self.assertAlmostEqual(p.balance(), 0, places=10)
        self.assertAlmostEqual(s.mass.sum() - mass, s.exchanged, places=14)

    def test_invalid_graph_and_controls(self):
        for bad in [
            lambda: Chamber(0),
            lambda: Reservoir(-1),
            lambda: Valve(0, 1, 0),
            lambda: Cylinder(0, 0.1, 0.2, 1, position=0.3),
        ]:
            with self.assertRaises(ValueError):
                bad()
        for a, b in [(0, 0), (-1, 0), (0, 1), (AIR, Reservoir(300000))]:
            with self.assertRaises(ValueError):
                Pneumatic([Chamber(1)], valves=[Valve(a, b, 0.01)])
        with self.assertRaises(ValueError):
            Pneumatic([Chamber(1)], cylinders=[Cylinder(0, 0.1, 0.2, 1)] * 2)
        p = Pneumatic([Chamber(1)], valves=[Valve(0, AIR, 1e-6)])
        before = p.state
        for u in [[], [1.01], [-1], [True], [np.nan]]:
            with self.assertRaises(ValueError):
                p.step(0.01, u)
            self.assertIs(before, p.state)
