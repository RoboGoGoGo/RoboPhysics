import json
import unittest
from importlib.util import find_spec

import numpy as np
from test_rigid import jaws

from robophysics.arm import Arm
from robophysics.contact import Sphere
from robophysics.fill import dispense, make_station, scale_ml
from robophysics.fixture import Fixture
from robophysics.functional import Battery, Circuit, Machine, Spring, Switch, Trigger
from robophysics.rigid import Body, LinkPairs
from robophysics.scene import Fixed, StaticScene
from robophysics.world import JointDrive, World
from robophysics.world_batch import WorldBatch


def pushed_key():
    key = Fixture([Fixed([0, 0, 0], half_extents=[0.01, 0.04, 0.04])], [0.1], [1, 0, 0], [0, 0.01])
    sw = Switch("+", "-", 3, Trigger(key, 0.0005, 0.0002))
    machine = Machine(Spring(key, 100, damping=2), Circuit(Battery(6, 10, 0.1), sw), fixtures=[key])
    return World(
        machine,
        dt=0.001,
        bodies=[Body(0.1, [-0.03, 0, 0], radius=0.02)],
        arm=jaws()._replace(gravity=np.zeros(3)),
        q=[-0.07, 0],
        spheres=[Sphere(1, [0, 0, 0], 0.02)],
        iterations=12,
    )


def tree():
    # Off-axis centers of mass, welded link, hinge and prismatic descendants.
    arm = Arm(
        np.array([0, 0, 1, 2, 3]),
        np.array([-1, 0, -1, 1, 2]),
        np.array([[0.0, 0, 0], [0, 0, 1], [0.3, 0, 0], [0.2, 0, 0], [0.1, 0.2, 0]]),
        np.array([np.eye(3)] * 5),
        np.array([[0.0, 1, 0], [0, 0, 1], [1, 0, 0]]),
        np.array([[0.1, 0.08, 0]] * 5),
        np.array([np.eye(3) * 0.01] * 5),
        np.array([0.0, 1, 0.2, 0.4, 0.5]),
        np.full(3, 0.01),
        np.full(3, 0.2),
        np.array([0.0, 0.0, -9.81]),
        np.array([False, False, True]),
    )
    return World(
        dt=0.001,
        arm=arm,
        q=[0.8, 0.1, 0.5],
        v=[0.2, -0.3, 0.8],
        limits=[[-3, 3]] * 3,
        frictionloss=[0.05, 0, 0.01],
        iterations=8,
    )


def paired_jaws(*, reverse=False, joint_drive=None):
    probes = [Sphere(i, (0, 0, 0), 0.01) for i in (1, 2)]
    return World(
        dt=0.001,
        arm=jaws()._replace(gravity=np.zeros(3)),
        q=[-0.01, 0.01],
        spheres=probes[::-1] if reverse else probes,
        link_pairs=LinkPairs(probes, [(1, 0), (0, 1)]),
        effort_limits=[2, 2],
        joint_drive=joint_drive,
        iterations=8,
    )


def driven_jaws():
    return paired_jaws(joint_drive=JointDrive(kp=[400, 400], kd=[6, 6]))


def rolling():
    a = Body(0.3, [0, 0, 0.03], radius=0.03)
    a.velocity[:] = [1, 0.3, -0.1]
    b = Body(0.2, [0.06, 0, 0.03], radius=0.03)
    return World(
        dt=0.001,
        bodies=[a, b],
        floor=0,
        iterations=10,
        scene=StaticScene([Fixed([0.112, 0, 0.04], half_extents=[0.02, 0.2, 0.1])]),
    )


def verify(case, device):
    for factory, commands in (
        (tree, {"arm.effort": [[0.5, 0.2, 0.05], [-0.2, 0.4, 0.3]]}),
        (pushed_key, {"arm.effort": [[2, 0], [-2, 0]]}),
        (paired_jaws, {"arm.effort": [[2, -1], [-1, 2]]}),
        (driven_jaws, {"arm.target_q": [[0, 0], [-0.02, 0.02]]}),
        (rolling, {"torques": np.full((2, 2, 3), 0.001), "forces": np.zeros((2, 2, 3))}),
    ):
        with case.subTest(device=device, model=factory.__name__):
            worlds = [factory(), factory()]
            batch = WorldBatch(worlds[0], 2, device=device)
            if device == "cuda":
                batch.capture()
            case.assertEqual(batch.contacts, ())
            for n in (1, 4, 15):
                batch.step(commands, steps=n)
                snap = batch.state_dict()
                for i, w in enumerate(worlds):
                    expected = w.step({k: v[i] for k, v in commands.items()}, steps=n)
                    for k, value in expected.items():
                        np.testing.assert_allclose(
                            snap[i]["state"][k], value, atol=2e-9, rtol=1e-8, err_msg=k
                        )
                commands = {}
            if factory == pushed_key:
                case.assertTrue(snap[0]["state"]["switch.0.closed"])
                case.assertFalse(snap[1]["state"]["switch.0.closed"])
                active = [r for r in batch.contacts if r.impulse[0, 0] != 0]
                case.assertEqual(len(active), 2)
                for record in active:
                    case.assertEqual(record.impulse[1, 0], 0)
            saved = json.loads(json.dumps(snap))
            batch.step(steps=4)
            after = batch.state_dict()
            batch.reset([0])
            case.assertEqual(batch.state_dict()[1], after[1])
            batch.restore(saved)
            batch.step(steps=4)
            case.assertEqual(batch.state_dict(), after)


def fill_check(case, device):
    batch = WorldBatch(make_station(), 4, device=device)
    target = np.array([40.0, 80.0, 120.0, 80.0])
    if device == "cuda":
        import torch

        batch.capture()
        target = torch.as_tensor(target, device=device)
    batch.step({"valve.0.opening": [1, 1, 1, 0.65]})
    final = dispense(batch, target)
    actual = np.array(final["tank.1.volume"].tolist()) * 1e6
    np.testing.assert_allclose(actual, [40, 80, 120, 80], atol=2.0)
    np.testing.assert_allclose(scale_ml(final).tolist(), actual, atol=0.01)
    np.testing.assert_allclose(final["fixture.0.q"].tolist(), 0, atol=1e-10)
    np.testing.assert_allclose(final["battery.0.current"].tolist(), 0, atol=1e-10)
    case.assertGreater(final["thermalmass.0.temperature"][0], 293)
    case.assertLess(final["battery.0.charge"][3], final["battery.0.charge"][1])


class BatchContactTests(unittest.TestCase):
    def test_drive_stalls_at_contact_and_reports_applied_effort(self):
        world = driven_jaws()
        self.assertNotIn("arm.effort", world.action_keys)
        state = world.step({"arm.target_q": [0, 0]}, steps=5)
        np.testing.assert_allclose(state["arm.q"], [-0.01, 0.01])
        np.testing.assert_allclose(state["arm.effort"], [2, -2])
        np.testing.assert_allclose(world.contacts[0].impulse, [-0.002, 0, 0])
        state = world.step({"arm.target_q": [-0.01, 0.01], "arm.target_v": [-0.1, 0.1]})
        np.testing.assert_allclose(state["arm.effort"], [-0.6, 0.6])
        self.assertLess(state["arm.v"][0], 0)
        with self.assertRaises(ValueError):
            world.step({"arm.feedforward": [3, 0]})

    def test_link_impulse_and_momentum_per_lane(self):
        world = paired_jaws()
        batch = WorldBatch(world, 2)
        lanes = batch.state_dict()
        lanes[0]["state"]["arm.v"] = [2, -1]
        lanes[1]["state"]["arm.v"] = [-1, 2]
        batch.restore(lanes)
        world.restore(lanes[0])
        world.step()
        state = batch.step()
        np.testing.assert_allclose(state["arm.v"], [[0.5, 0.5], [-1, 2]], atol=1e-12)
        (hit,) = batch.contacts
        self.assertEqual((hit.receiver, hit.other), ("probe.0", "probe.1"))
        np.testing.assert_allclose(hit.impulse[0], world.contacts[0].impulse)
        np.testing.assert_allclose(hit.impulse, [[-0.12, 0, 0], [0, 0, 0]], atol=1e-12)
        with self.assertRaisesRegex(ValueError, "match"):
            WorldBatch(paired_jaws(reverse=True), 2)

    def test_contact_and_dynamics(self):
        verify(self, "cpu")

    def test_scale_feedback(self):
        fill_check(self, "cpu")

    def test_no_contact_or_no_power(self):
        for kwargs in ({"probes": False}, {"charge": 0.0}, {"supply": 0.0}):
            state = dispense(make_station(**kwargs), 80.0, duration=1.2)
            self.assertEqual(state["tank.1.volume"], 0)
            self.assertAlmostEqual(state["fixture.0.q"], 0, places=5)
            self.assertAlmostEqual(state["battery.0.current"], 0)
            if not kwargs.get("probes", True):
                self.assertEqual(state["battery.0.charge"], 40.0)

    def test_invalid_lanes_and_input_shapes(self):
        w = World(dt=0.01, bodies=[Body(1, [0, 0, 0], radius=0.1), Body(1, [1, 0, 0], radius=0.1)])
        batch = WorldBatch(w, 2)
        with self.assertRaises(ValueError):
            batch.step({"forces": [1, 2, 3]})
        saved = batch.state_dict()
        saved[1]["state"]["body.1.position"] = [0.0, 0.0, 0.0]
        batch.restore(saved)
        with self.assertRaises(FloatingPointError):
            batch.step({"forces": [[5, 0, 0], [0, 0, 0]]})
        self.assertEqual(saved, batch.state_dict())
        self.assertEqual(batch.contacts, ())

    @unittest.skipUnless(find_spec("torch"), "requires CUDA extra")
    def test_cuda_contact(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("no CUDA device")
        verify(self, "cuda")
        fill_check(self, "cuda")
