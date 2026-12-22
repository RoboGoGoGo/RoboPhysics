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


def _coupled_stops(device):
    # A reversing 5:1 transmission reaches the follower speed limit,
    # then its travel stop. Reversing the drive must release the stop.
    w = World(
        arm=jaws(),
        dt=0.01,
        constraints=[JointCoupling(0, 1, -5)],
        speed_limits=[1.0, 0.2],
        limits=[[-1.0, 1.0], [-0.003, 0.003]],
        iterations=1,
    )
    batch = WorldBatch(w, 2, device=device)
    if device == "cuda":
        batch.capture()
    for effort, position, speed in [
        (40, 0.0004, 0.04),
        (40, 0.0006, 0.02),
        (40, 0.0006, 0),
        (-40, 0.0002, -0.04),
    ]:
        cmd = {"arm.effort": [effort, 0]}
        state = w.step(cmd)
        batch.step(cmd)
        for key, value in (("arm.q", position), ("arm.v", speed)):
            expected = [value, -5 * value]
            np.testing.assert_allclose(state[key], expected, atol=1e-12)
            for lane in batch.state_dict():
                np.testing.assert_allclose(lane["state"][key], expected, atol=1e-12)

    # A ball striking the driver must see both sliders' reflected mass.
    from robophysics.contact import Sphere
    from robophysics.rigid import Body

    ball = Body(0.1, [-0.03, 0, 0], radius=0.02, friction=0)
    ball.velocity[0] = 1
    arm = jaws()._replace(gravity=np.zeros(3))
    w = World(
        arm=arm,
        spheres=[Sphere(1, (0, 0, 0), 0.01, 0)],
        bodies=[ball],
        constraints=[JointCoupling(0, 1, -2)],
        dt=0.001,
        iterations=1,
    )
    batch = WorldBatch(w, 2, device=device)
    if device == "cuda":
        batch.capture()
    batch.step()
    expected = ball.mass / (ball.mass + 0.08 * (1 + 2**2))
    for state in (w.step(), batch.state_dict()[0]["state"]):
        np.testing.assert_allclose(state["arm.v"], [expected, -2 * expected], atol=1e-12)
        np.testing.assert_allclose(state["body.0.velocity"], [expected, 0, 0], atol=1e-12)


def test_coupled_stops():
    _coupled_stops("cpu")


def test_coupled_stops_cuda():
    import pytest

    if not pytest.importorskip("torch").cuda.is_available():
        pytest.skip("requires CUDA")
    _coupled_stops("cuda")


def test_impulse_through_closed_loop_and_speed_rejection():
    from robophysics.mechanisms import DistanceClosure

    for closure, q in (
        (PointClosure(1, 2, (0, 0, 0), (0, 0, 0)), [0, 0]),
        (DistanceClosure(1, 2, (0, 0, 0), (0, 0, 0), length=0.1), [0, 0.1]),
    ):
        world = World(arm=jaws(), dt=0.001, constraints=[closure], q=q, speed_limits=[1, 1])
        initial = world.state_dict()
        state = world.apply_impulse(1, [0, 0, 0], [0.08, 0, 0])
        np.testing.assert_allclose(state["arm.v"], [0.5, 0.5], atol=1e-12)
        np.testing.assert_array_equal(state["arm.q"], q)
        saved = world.state_dict()
        assert saved["tick"] == initial["tick"]
        with np.testing.assert_raises(ValueError):
            world.apply_impulse(2, [0, 0, 0], [1, 0, 0])
        assert world.state_dict() == saved
        state = world.apply_impulse(2, [0, 0, 0], [-0.08, 0, 0])
        np.testing.assert_allclose(state["arm.v"], 0, atol=1e-12)


def _insert(device):
    from robophysics.contact import LinkBox
    from robophysics.experiments import sliders
    from robophysics.scene import Fixed, StaticScene

    # A square 10 mm peg enters a 10.2 mm opening. The second stage
    # travels in reverse at twice the speed of the peg.
    z = [0, 0, 1]
    arm = sliders([0, 0], [z, z], [0.1, 0.05], 0)
    socket = StaticScene(
        [Fixed([sign * 0.0151, 0, -0.005], half_extents=[0.01, 0.0251, 0.005]) for sign in (-1, 1)]
        + [
            Fixed([0, sign * 0.0151, -0.005], half_extents=[0.0051, 0.01, 0.005])
            for sign in (-1, 1)
        ]
    )
    for offset, blocked in [(0.00005, False), (0.00015, True)]:
        peg = LinkBox(1, (offset, 0, 0.011), (0.005, 0.005, 0.01), friction=0)
        world = World(
            arm=arm,
            dt=0.001,
            constraints=[JointCoupling(0, 1, -2)],
            spheres=[peg],
            scene=socket,
            iterations=2,
        )
        started = world.apply_impulse(2, [0, 0, 0], [0, 0, 0.075])
        np.testing.assert_allclose(started["arm.v"], [-0.5, 1], atol=1e-12)
        batch = WorldBatch(world, 2, device=device)
        if device == "cuda":
            batch.capture()
        batch.step(steps=12)
        position = -0.001 if blocked else -0.006
        speed = 0 if blocked else -0.5
        for state in (world.step(steps=12), batch.state_dict()[0]["state"]):
            np.testing.assert_allclose(state["arm.q"], [position, -2 * position], atol=1e-11)
            np.testing.assert_allclose(state["arm.v"], [speed, -2 * speed], atol=1e-11)


def test_peg_clearance():
    _insert("cpu")


def test_peg_clearance_cuda():
    import pytest

    if not pytest.importorskip("torch").cuda.is_available():
        pytest.skip("requires CUDA")
    _insert("cuda")
