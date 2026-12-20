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
        root_check("cuda")


def root_check(device):
    from robophysics.mechanisms import DistanceClosure

    root = ET.fromstring("""<robot name="free"><link name="base"><inertial>
      <mass value="1"/><inertia ixx=".1" iyy=".1" izz=".1" ixy="0" ixz="0" iyz="0"/>
    </inertial></link></robot>""")
    robot = load_urdf(root, base_speed=(50, 50), gravity=(0, 0, 0))
    w = World(dt=0.01, v=[0, 0, 0, 1, 10, 2], iterations=2, **robot.world_options(free_root=True))
    batch = WorldBatch(w, 2, device=device)
    if device == "cuda":
        batch.capture()
    state = w.step(steps=32)
    batch.step(steps=32)
    np.testing.assert_allclose(state["arm.v"], [0, 0, 0, 1, 10, 2], atol=1.0e-10)
    assert state["arm.base_rotation"][2, 2] < -0.9
    for key in ("arm.base_rotation", "arm.q", "arm.v"):
        np.testing.assert_allclose(batch.state_dict()[0]["state"][key], state[key], atol=1e-9)
    w.restore(w.state_dict())
    closure = DistanceClosure(1, 2, (0, 0, 0), (0, 0, 0), length=0.1)
    w = World(dt=0.001, arm=jaws(), q=[0, 0.1], constraints=[closure, closure])
    batch = WorldBatch(w, 2, device=device)
    cmd = {"arm.effort": [1, 0]}
    batch.step(cmd)
    expected = w.step(cmd)
    np.testing.assert_allclose(expected["arm.v"], [0.00625, 0.00625])
    np.testing.assert_allclose(batch.state_dict()[0]["state"]["arm.v"], expected["arm.v"])


def test_root():
    root_check("cpu")


def test_portable_free_root():
    from robophysics.tasks import FORMAT, TaskBatch

    rotation = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    robot = {
        "urdf": ARM.read_text(),
        "base_speed": [5, 10],
        "base_rotation": rotation,
        "closures": [{"first": "base", "second": "upper", "a": [0, 0, 0], "b": [0, 0, 0]}],
    }
    scene = {
        "format": FORMAT,
        "model": {"type": "assembly", "robot": robot},
        "sensors": [{"name": "frame", "source": "arm.base_rotation"}],
    }
    b = TaskBatch(scene, 2, control_hz=100)
    np.testing.assert_allclose(b.observe()[0].reshape(3, 3), rotation)
    assert len(b.action_names) == 2
    b.step(np.zeros((2, 2)))
