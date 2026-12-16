"""End-to-end checks for the example machines in the package."""

import unittest

from robophysics.functional_examples import dispenser, door, faucet, heater


class MachineTests(unittest.TestCase):
    def test_door(self):
        opened = door(1)
        self.assertGreater(opened["open_rad"], 0.7)
        self.assertEqual(opened["returned_rad"], 0)
        self.assertTrue(opened["latched"])
        self.assertEqual(door(0.2)["open_rad"], 0)
        self.assertEqual(door(1, locked=True)["open_rad"], 0)

    def test_dispenser(self):
        working = dispenser(1)
        blocked = dispenser(1, opening=0)
        self.assertGreater(working["delivered_ml"], 80)
        self.assertLess(working["speed_rad_s"], blocked["speed_rad_s"])
        self.assertGreater(working["charge_used_c"], blocked["charge_used_c"])
        for case in (blocked, dispenser(0.2), dispenser(1, charge=0)):
            self.assertEqual(case["delivered_ml"], 0)

    def test_faucet(self):
        weak, filled, empty = faucet(0.005), faucet(0.02), faucet(0.02, 0)
        self.assertEqual(weak["filled_ml"], 0)
        self.assertEqual(empty["filled_ml"], 0)
        self.assertGreater(filled["filled_ml"], 200)
        # 1 mL of water weighs 0.00981 N on a 100 N/m spring.
        self.assertAlmostEqual(
            filled["scale_mm"] - empty["scale_mm"], filled["filled_ml"] * 0.0981, delta=0.01
        )

    def test_heater(self):
        powered, limited = heater(100), heater(5)
        self.assertGreaterEqual(powered["cutoffs"], 2)
        self.assertLess(powered["peak_k"], 311)
        self.assertEqual(limited["charge_c"], 0)
        self.assertEqual(limited["cutoffs"], 0)
        self.assertLess(limited["final_k"], limited["peak_k"])
