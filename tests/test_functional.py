import unittest

import numpy as np
from test_rigid import jaws

from robophysics.contact import Sphere
from robophysics.fixture import Fixture
from robophysics.functional import (
    Battery,
    Circuit,
    Conductor,
    Latch,
    Machine,
    Motor,
    Pump,
    Resistor,
    Spring,
    Switch,
    Tank,
    ThermalMass,
    Trigger,
    Valve,
    lead_screw,
)
from robophysics.rigid import Body
from robophysics.scene import Fixed


def slider(**kw):
    return Fixture(
        [Fixed([0, 0, 0], half_extents=[0.01, 0.1, 0.1])], [0.5], [1, 0, 0], [0, 0.12], **kw
    )


def rotor(**kw):
    return Fixture([Fixed([0, 0, 1], radius=0.1)], [1], [0, 0, 1], [-50, 50], pivot=[0, 0, 1], **kw)


class MechanicalTests(unittest.TestCase):
    def test_spring_implicit_and_no_persistent_load(self):
        joint = slider(q=0.1, damping=0.4)
        joint.effort = 1
        spring = Spring(joint, 100, damping=2)
        m = Machine(spring, fixtures=[joint])
        m.step(0.01)
        self.assertAlmostEqual(joint.v, -0.09 / (0.5 + 0.01 * 3.4))
        self.assertEqual((joint.effort, joint.damping), (1, 0.4))
        joint.effort = 0
        energy = spring.energy + 0.25 * joint.v**2
        m.step(0.5)
        self.assertLess(spring.energy + 0.25 * joint.v**2, energy)

    def test_latch_contact_lock_and_return(self):
        handle = rotor()
        door = slider()
        latch = Latch(door, Trigger(handle, 0.6, 0.2))
        m = Machine(latch, fixtures=[door, handle])
        for q, locked, expected in [(0, False, 0), (0.7, True, 0), (0.4, False, 0.2)]:
            handle.q, latch.locked = q, locked
            body = Body(0.125, [-0.03, 0, 0], radius=0.02)
            body.velocity[0] = 1
            hits = m.step(0.001, bodies=[body], gravity=[0, 0, 0])
            self.assertEqual(hits[0].fixture, 0)
            self.assertAlmostEqual(door.v, expected)
            self.assertAlmostEqual(body.velocity[0], expected)
        handle.q, door.effort = 0, -100
        m.step(0.01)
        self.assertFalse(latch.engaged)
        door.effort = 2
        m.step(0.01)
        self.assertTrue(latch.engaged)
        self.assertEqual(door.q, 0)
        np.testing.assert_equal(door.limits, [0, 0.12])

    def test_robot_contact_operates_switch_on_next_sample(self):
        key = slider()
        sw = Switch("+", "-", 1, Trigger(key, 5e-5, 1e-5))
        m = Machine(Circuit(Battery(3, 1, 0.5), sw), fixtures=[key])
        sphere = Sphere(1, [0, 0, 0], 0.02)
        q, v, hits = m.step_scene(jaws(), [-0.03, 0.2], [0.5, 0], [0, 0], 0.001, [], [sphere])
        self.assertEqual(hits[0].fixture, 0)
        self.assertFalse(sw.closed)
        self.assertGreater(key.q, 5e-5)
        m.step_scene(jaws(), q, v, [0, 0], 0.001, [], [sphere])
        self.assertTrue(sw.closed)
        self.assertAlmostEqual(sw.current, 2)

    def test_screw_reflects_inertia(self):
        shaft, slide = rotor(), slider()
        shaft.effort = 0.3
        ratio = 0.01 / (2 * np.pi)
        m = Machine(fixtures=[shaft, slide], gears=[lead_screw(0, 1, 0.01)])
        m.step(0.01)
        self.assertAlmostEqual(shaft.v, 0.003 / (shaft.inertia + slide.mass * ratio**2))
        self.assertAlmostEqual(slide.q, shaft.q * ratio)

    def test_failed_rigid_step_does_not_consume_resources(self):
        mass, source = ThermalMass(1), Battery(6, 20, 1)
        a, b = Tank(1, 1, 1), Tank(1, 1)
        valve = Valve(a, b, 0.2)
        joint = slider(q=0.1)
        m = Machine(
            Spring(joint, 10),
            Circuit(source, Resistor("+", "-", 2, thermal=mass)),
            valve,
            fixtures=[joint],
        )
        with self.assertRaises(ValueError):
            m.step(0.01, gravity=[0, 0])
        self.assertEqual((a.volume, b.volume, valve.flow), (1, 0, 0))
        self.assertEqual((source.charge, mass.temperature, joint.q, m.time), (20, 293.15, 0.1, 0))


class ElectricalTests(unittest.TestCase):
    def test_parallel_branches_power_and_charging_bounds(self):
        heat = ThermalMass(10, 300)
        source = Battery(12, 10, 1, thermal=heat)
        left = Resistor("+", "-", 4, thermal=heat)
        right = Resistor("-", "+", 4, thermal=heat)
        m = Machine(Circuit(source, left, right))
        m.step(0.1)
        self.assertAlmostEqual(source.current, 4)
        self.assertAlmostEqual(source.terminal_voltage, 8)
        self.assertAlmostEqual(left.current, 2)
        self.assertAlmostEqual(right.current, -2)
        self.assertAlmostEqual(heat.temperature, 300.48)
        source.charge = 0.01
        energy, temp = source.energy, heat.temperature
        m.step(0.1)
        self.assertAlmostEqual(source.current, 0.1)
        self.assertAlmostEqual(source.charge, 0)
        self.assertAlmostEqual(energy, (heat.temperature - temp) * heat.capacity)
        m.step(0.1)
        self.assertAlmostEqual(left.current, 0)

    def test_motor_power_regeneration_and_disconnected_shaft(self):
        shaft = rotor(v=10)
        drive = Motor("mid", "-", 2, shaft, 0.2)
        switch = Switch("+", "mid", 1)
        cell = Battery(6, 20, 1)
        m = Machine(Circuit(cell, switch, drive), fixtures=[shaft])
        m.step(0.001)
        self.assertAlmostEqual(shaft.v, 10)
        self.assertAlmostEqual(cell.current, 0)
        switch.closed = True
        m.step(0.001)
        self.assertAlmostEqual(drive.current, 1)
        self.assertAlmostEqual(drive.effort, 0.2)
        self.assertAlmostEqual(shaft.v, 10 + 0.0002 / shaft.inertia)
        self.assertAlmostEqual(drive.voltage * drive.current, drive.heat_w + drive.effort * 10)
        shaft.v = 50
        m.step(0.001)
        self.assertAlmostEqual(cell.current, -1)
        self.assertAlmostEqual(cell.charge, cell.capacity)
        self.assertLess(shaft.v, 50)
        m.step(0.001)
        self.assertAlmostEqual(cell.current, 0)
        self.assertAlmostEqual(drive.effort, 0)

    def test_invalid_network_rejected_before_motion(self):
        f = rotor()
        cell = Battery(6, 10, 1)
        coil = Motor("+", "-", 1, f, 1)
        for m in (
            Machine(Circuit(cell, coil)),
            Machine(Circuit(cell, coil, coil), fixtures=[f]),
            Machine(Circuit(cell, coil), fixtures=[f]),
            Machine(Circuit(cell, Resistor("+", "-", 0))),
        ):
            with self.assertRaises(ValueError):
                m.step(0.1)
        self.assertEqual(cell.charge, 10)

    def test_conduction_and_bath(self):
        hot, cold = ThermalMass(2, 400), ThermalMass(3, 300)
        link = Conductor(hot, cold, 10)
        Machine(link).step(1)
        self.assertAlmostEqual((400 - hot.temperature) * 2, link.watts)
        self.assertAlmostEqual((cold.temperature - 300) * 3, link.watts)
        self.assertGreater(hot.temperature, cold.temperature)
        t = cold.temperature
        Machine(Conductor(cold, 290, 3)).step(1)
        self.assertAlmostEqual(cold.temperature, (t + 290) / 2)
        cold.power = -1e6
        with self.assertRaises(FloatingPointError):
            Machine(cold).step(1)
        self.assertAlmostEqual(cold.temperature, (t + 290) / 2)

    def test_thermostat(self):
        mass = ThermalMass(1, 300)
        switch = Switch("+", "a", 0.1, Trigger(mass, 304, 301), inverted=True)
        load = Resistor("a", "-", 1, thermal=mass)
        m = Machine(Circuit(Battery(4, 100, 0.1), switch, load), Conductor(mass, 300, 1))
        states = []
        for _ in range(60):
            m.step(0.1)
            states.append(switch.closed)
            self.assertLess(mass.temperature, 305)
        self.assertGreater(sum(a != b for a, b in zip(states, states[1:], strict=False)), 3)


class HydraulicTests(unittest.TestCase):
    def test_equalize_reverse_and_check_valve(self):
        a, b = Tank(1, 1), Tank(1, 1, 1)
        v = Valve(a, b, 1, one_way=True)
        m = Machine(v)
        m.step(1)
        self.assertEqual(v.flow, 0)
        v.one_way = False
        m.step(1)
        self.assertAlmostEqual(v.flow, -0.5)
        self.assertAlmostEqual(a.level, b.level)
        m.step(1)
        self.assertEqual(v.flow, 0)

    def test_finite_supply_and_mixing_independent_of_order(self):
        for reverse in (False, True):
            a, b, c = (
                Tank(1, 1, 0.1, elevation=2, temperature=350),
                Tank(1, 1, 0.05, temperature=300),
                Tank(1, 1, 0.05),
            )
            valves = [Valve(a, b, 1), Valve(a, c, 1)]
            m = Machine(*(reversed(valves) if reverse else valves))
            m.step(1)
            self.assertAlmostEqual(a.volume, 0)
            self.assertAlmostEqual(b.temperature, 325)
            self.assertAlmostEqual(c.temperature, 325 + 0.5 * (293.15 - 300))
            self.assertAlmostEqual(a.mass + b.mass + c.mass, 200)
            m.step(1)
            self.assertAlmostEqual(valves[0].flow, 0)

    def test_capacity_spill_and_handle(self):
        a, b = Tank(1, 1, 0.5, elevation=5), Tank(1, 0.1, 0.05)
        f = slider()
        valve = Valve(a, b, 1, handle=f)
        m = Machine(valve, fixtures=[f])
        m.step(1)
        self.assertEqual(valve.flow, 0)
        f.q = 0.06
        m.step(1)
        self.assertAlmostEqual(a.volume, 0.45)
        self.assertAlmostEqual(b.spilled, 0)
        b.overflow = True
        m.step(1)
        self.assertAlmostEqual(b.spilled, 0.45)
        self.assertAlmostEqual(b.volume, 0.1)

    def test_scale_load_is_applied_once(self):
        f = Fixture([Fixed([0, 0, 0], radius=0.1)], [0.5], [0, 0, -1], [0, 1], q=0.1)
        a, b = Tank(0.1, 1, 0.001, mount=f), Tank(0.1, 1)
        m = Machine(a, Spring(f, 100), Valve(a, b, 0.1, opening=0), fixtures=[f])
        m.step(0.01)
        self.assertAlmostEqual(f.v, 0.01 * (1.5 * 9.81 - 10) / (1.5 + 0.01))
        self.assertAlmostEqual(a.center_height, -f.q + 0.005)
        self.assertEqual(f.mass, 0.5)
        self.assertEqual(f.inertia, 0.5)

    def test_shaft_work_and_pressure(self):
        f = rotor(v=20)
        pump = Pump(f, 10, 0.8)
        a, b = Tank(1, 1, 0.1), Tank(1, 1, 0.1, pressure=2000)
        v = Valve(a, b, 1e-4, pump=pump)
        m = Machine(v, fixtures=[f])
        m.step(0.001)
        self.assertAlmostEqual(v.flow, 1e-4 * 0.62 * 2)
        self.assertAlmostEqual(-pump.torque * 20 * 0.8, v.flow * 4000)
        self.assertAlmostEqual(f.v, 20 + 0.001 * pump.torque / f.inertia)
        b.pressure = 5000
        m.step(0.001)
        self.assertEqual((v.flow, pump.torque), (0, 0))

    def test_excessive_pump_load_rejected_before_transfer(self):
        f = rotor(v=10)
        v = Valve(Tank(1, 1, 1), Tank(1, 1), 1, pump=Pump(f, 1000))
        with self.assertRaisesRegex(ValueError, "timestep"):
            Machine(v, fixtures=[f]).step(0.1)
        self.assertEqual((v.source.volume, v.destination.volume, f.v), (1, 0, 10))


class ExtremeParameters(unittest.TestCase):
    def test_stiff_thermal_limit(self):
        a, b = ThermalMass(1, 300), ThermalMass(3, 400)
        link = Conductor(a, b, 1e18)
        Machine(link).step(1)
        self.assertAlmostEqual(link.watts, -75)
        self.assertAlmostEqual(a.temperature, 375)
        self.assertAlmostEqual(b.temperature, 375)
        bath = Conductor(a, 300, 1e20)
        Machine(bath).step(0.5)
        self.assertAlmostEqual(a.temperature, 300)
        self.assertAlmostEqual(bath.watts, 150)

    def test_stiff_spring_does_not_add_energy(self):
        for stiffness in (1e-12, 1e4, 1e16):
            f = slider(q=0.1)
            spring = Spring(f, stiffness)
            start = spring.energy
            m = Machine(spring, fixtures=[f])
            for _ in range(100):
                m.step(0.05)
                self.assertLessEqual(0.5 * f.mass * f.v**2 + spring.energy, start * (1 + 1e-12))

    def test_parallel_paths_cannot_overdraw(self):
        a, b = Tank(1, 1, 0.01, pressure=1e9), Tank(1, 1)
        valves = [Valve(a, b, 1) for _ in range(100)]
        Machine(*valves).step(1)
        self.assertAlmostEqual(a.volume, 0)
        self.assertAlmostEqual(b.volume, 0.01)
        self.assertAlmostEqual(sum(x.flow for x in valves), 0.01)
