import unittest

import numpy as np
from test_rigid import jaws

from robophysics.actuation import JointMotor
from robophysics.world import JointDrive, World
from robophysics.world_batch import WorldBatch


def motor_check(device):
    model = JointMotor(
        time_constant=[0.01, 0.02], efficiency=0.8, no_load_speed=2.0, delay=2, backlash=0.002
    )
    world = World(
        dt=0.001,
        arm=jaws(),
        joint_drive=JointDrive([100, 100], [3, 3]),
        effort_limits=[2, 2],
        motor=model,
    )
    batch = WorldBatch(world, 2, device=device)
    if device == "cuda":
        batch.capture()
    cmd = {"arm.target_q": [0.011, -0.011]}
    for n in (2, 1, 5):
        batch.step(cmd, steps=n)
        x = world.step(cmd, steps=n)
        for k, v in batch.state_dict()[0]["state"].items():
            np.testing.assert_allclose(v, x[k], atol=1.0e-12)
        if n == 2:
            saved = world.state_dict()
            np.testing.assert_array_equal(x["arm.v"], 0)
        elif n == 1:
            np.testing.assert_allclose(
                x["arm.effort"], 0.8 * np.array([1 - np.exp(-0.1), np.exp(-0.05) - 1])
            )
        cmd = {}
    expected = world.state_dict()
    world.restore(saved)
    world.step(steps=6)
    assert world.state_dict() == expected


class Actuation(unittest.TestCase):
    def test_motor(self):
        motor_check("cpu")
        world = World(
            dt=0.001,
            arm=jaws(),
            v=[0.5, -1],
            effort_limits=[2, 2],
            motor=JointMotor(no_load_speed=1),
        )
        state = world.step({"arm.command": [2, 2]})
        np.testing.assert_allclose(state["arm.effort"], [1, 2])

    def test_cuda(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        motor_check("cuda")
        series_check("cuda")


def series_check(device):
    from robophysics.actuation import SeriesMotor

    model = SeriesMotor(12, [1, 2], 0.01, 0.04, 0.0001, 10, 100, 0.4, 3, 0.1)
    world = World(dt=0.001, arm=jaws(), effort_limits=[2, 2], motor=model)
    batch = WorldBatch(world, 2, device=device)
    if device == "cuda":
        batch.capture()
    for voltage in ([12, -12], [0, 0], [-6, 6]):
        action = {"arm.voltage": voltage}
        x = world.step(action, steps=40)
        batch.step(action, steps=40)
        for k, v in batch.state_dict()[0]["state"].items():
            np.testing.assert_allclose(v, x[k], atol=1.0e-11)
        assert (x["arm.winding_temperature"] > 293.15).all()
        assert (np.abs(x["arm.effort"]) <= 2).all()
        assert np.any(x["arm.rotor_q"] / 10 != x["arm.q"])
    for env in (world, batch):
        with unittest.TestCase().assertRaises(ValueError):
            env.step({"arm.voltage": [13, 0]})


def test_series():
    series_check("cpu")
