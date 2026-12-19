import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from test_rigid import jaws

from robophysics.mechanisms import JointCoupling, PointClosure
from robophysics.urdf import load_urdf
from robophysics.world import World
from robophysics.world_batch import WorldBatch

ARM = Path(__file__).parents[1] / "benchmarks/validation/two_link.urdf"


def mechanisms(device):
    root = ET.parse(ARM).getroot()
    ET.SubElement(root.findall("joint")[1], "mimic", joint="shoulder", multiplier="-1")
    robot = load_urdf(root, base_speed=(5.0, 10.0))
    w = World(dt=0.001, **robot.world_options())
    batch = WorldBatch(w, 2, device=device)
    if device == "cuda":
        batch.capture()
    cmd = {"arm.effort": [0] * 6 + [0.1, 0.0]}
    batch.step(cmd, steps=3)
    expected = w.step(cmd, steps=3)
    for key in ("arm.q", "arm.v"):
        np.testing.assert_allclose(batch.state_dict()[0]["state"][key], expected[key], atol=1e-9)
    assert expected["arm.q"][2] < 0
    assert expected["arm.v"][6] > 0
    np.testing.assert_allclose(expected["arm.v"][6], -expected["arm.v"][7], atol=1e-9)
    for c in [PointClosure(1, 2, (0, 0, 0), (0, 0, 0)), JointCoupling(0, 1)]:
        w = World(arm=jaws(), dt=0.001, constraints=[c])
        b = WorldBatch(w, 2, device=device)
        cmd = {"arm.effort": [1.0, 0.0]}
        expected = w.step(cmd, steps=2)
        b.step(cmd, steps=2)
        for v in (expected["arm.v"], b.state_dict()[0]["state"]["arm.v"]):
            np.testing.assert_allclose(v, [0.0125, 0.0125], atol=1e-10)


class Mechanisms(unittest.TestCase):
    def test_cpu(self):
        mechanisms("cpu")

    def test_cuda(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        mechanisms("cuda")
