import unittest

import numpy as np
from test_rigid import jaws

from robophysics.contact import Sphere
from robophysics.rigid import Body
from robophysics.surfaces import SuctionCup, Surface
from robophysics.world import World
from robophysics.world_batch import WorldBatch


def suction():
    return World(
        arm=jaws(),
        dt=0.001,
        iterations=6,
        spheres=[Sphere(0, (0, 0, 0.11), 0.01)],
        bodies=[Body(0.2, [0, 0, 0.075], half_extents=[0.025, 0.025, 0.025])],
        cups=[SuctionCup(0, (0, 0, -1), 0.008)],
    )


def grasp(device):
    w = suction()
    batch = WorldBatch(w, 3, device=device)
    if device == "cuda":
        batch.capture()
    initial = batch.state_dict()
    initial[-1]["state"]["body.0.position"][0] = 0.022
    batch.restore(initial)
    batch.step({"arm.vacuum": [[30000], [1000], [30000]]}, steps=4)
    held, weak, edge = [x["state"]["body.0.position"][2] for x in batch.state_dict()]
    np.testing.assert_allclose(held, 0.075)
    assert edge < weak < held
    state = w.step({"arm.vacuum": [30000]}, steps=4)
    np.testing.assert_allclose(w.contacts[0].impulse, [0, 0, 0.001962], atol=1e-12)
    np.testing.assert_allclose(held, state["body.0.position"][2])
    assert w.step({"arm.vacuum": [0]})["body.0.velocity"][2] < 0
    batch.step({"arm.vacuum": [0]})
    assert batch.state_dict()[0]["state"]["body.0.velocity"][2] < 0


class SurfaceTests(unittest.TestCase):
    def test_suction(self):
        grasp("cpu")
        with self.assertRaises(ValueError):
            suction().step({"arm.vacuum": [85000]})

    def test_cuda(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        grasp("cuda")
        curved("cuda")
        spin_check("cuda")
        spin_check("cuda", fused=True)

    def test_compression(self):
        w = World(
            dt=0.002,
            iterations=3,
            floor=0,
            bodies=[Body(0.1, [0, 0, 0.01], radius=0.01)],
            surfaces={"body.0": Surface(0.8, 1000, 20)},
        )
        batch = WorldBatch(w, 2)
        x = w.step(steps=80)
        y = batch.step(steps=80)
        np.testing.assert_allclose(x["body.0.position"], y["body.0.position"][0], atol=1e-11)
        self.assertAlmostEqual(0.01 - x["body.0.position"][2], 0.981 / 1000, places=7)


def curved(device):
    w = World(
        arm=jaws(),
        dt=0.001,
        iterations=6,
        spheres=[Sphere(0, (0, 0, 0.11), 0.01)],
        bodies=[Body(0.1, [0, 0, 0.05], radius=0.05)],
        cups=[SuctionCup(0, (0, 0, -1), 0.004)],
        surfaces={"body.0": Surface(1.0, kinetic=0.2)},
    )
    batch = WorldBatch(w, 2, device=device)
    if device == "cuda":
        batch.capture()
    states = batch.state_dict()
    states[1]["state"]["body.0.position"][0] = 0.01
    batch.restore(states)
    action = {"arm.vacuum": [50000]}
    batch.step(action, steps=5)
    x = w.step(action, steps=5)
    assert abs(x["body.0.position"][2] - 0.05) < 1.0e-9
    a, b = batch.state_dict()
    np.testing.assert_allclose(a["state"]["body.0.position"], x["body.0.position"])
    assert b["state"]["body.0.position"][2] < 0.05


def test_curved_and_sliding():
    curved("cpu")
    b = Body(1, [0, 0, 0.1], radius=0.1, friction=1.0)
    b.velocity[0] = 1.0
    w = World(dt=0.001, bodies=[b], floor=0, surfaces={"floor": Surface(1, kinetic=0.04)})
    x = w.step()
    np.testing.assert_allclose(x["body.0.velocity"][0], 1 - 0.2 * 0.00981)


def spin_check(device, *, fused=False):
    from robophysics.rigid import PadCompliance
    from robophysics.sensors import SensorSuite, Wrench, contact_events

    arm = jaws()._replace(
        gravity=np.zeros(3), slide=np.array([False, True]), armature=np.array([0.002, 0.0])
    )
    pad = Sphere(1, (-0.0249, 0.0, 0.0), 0.005, 0.5)
    obj = Body(0.2, [0.0, 0.0, 0.0], radius=0.02)
    obj.velocity[1] = 0.1
    world = World(
        dt=0.001,
        arm=arm,
        bodies=[obj],
        spheres=[pad],
        v=[10.0, 0.0],
        iterations=4,
        pad_compliance=PadCompliance(40000.0, 20.0, 0.003),
    )
    batch = WorldBatch(world, 2, device=device, fused=fused)
    if device == "cuda":
        batch.capture()
    channels = {"finger": Wrench("probe.0")}
    reference = SensorSuite(world, channels).step()
    measured = SensorSuite(batch, channels).step()
    np.testing.assert_allclose(
        batch._host(measured["finger"][0]), reference["finger"], atol=1.0e-10
    )
    a = contact_events(batch, lane=0)[0]
    assert a["spin_impulse_Nms"] > 0
    np.testing.assert_allclose(a["spin_impulse_Nms"], world.contacts[0].spin_impulse, atol=1.0e-12)


def test_batch_spin():
    spin_check("cpu")
