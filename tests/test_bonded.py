import unittest

import numpy as np
from test_rigid import jaws

from robophysics.bonded import BondedMaterial
from robophysics.contact import Sphere
from robophysics.world import World
from robophysics.world_batch import WorldBatch


def bonded(device):
    m = BondedMaterial(
        [[0, 0, 0], [0.02, 0, 0]],
        [[0, 1]],
        0.02,
        0.005,
        100,
        0.2,
        500,
        1.0,
        yield_strain=0.05,
        break_strain=0.35,
    )
    world = World(
        arm=jaws()._replace(gravity=np.zeros(3)),
        dt=0.001,
        material=m,
        spheres=[Sphere(1, (-0.014, 0, 0), 0.01)],
    )
    batch = WorldBatch(world, 2, device=device)
    if device == "cuda":
        batch.capture()
    action = {"material.force": [[0, 0, 0], [1, 0, 0]]}
    batch.step({"material.force": [action["material.force"], np.zeros((2, 3)).tolist()]})
    x = world.step(action)
    assert x["material.pad_force"][0, 0] < 0
    total = 0.08 * x["arm.v"][0] + 0.02 * x["material.velocity"][:, 0].sum()
    np.testing.assert_allclose(total, 0.001)
    saved = world.state_dict()
    x = world.step(steps=25)
    batch.step(steps=25)
    a, b = batch.state_dict()
    for k, v in a["state"].items():
        np.testing.assert_allclose(v, x[k], atol=1e-11)
    assert x["material.rest_length"][0] > 0.02
    assert x["material.intact"][0] == 0 and b["state"]["material.intact"][0] == 1
    assert x["material.loss"][0] > 0
    world.restore(saved)
    for key, value in world.step(steps=25).items():
        np.testing.assert_array_equal(x[key], value)


def test_cpu():
    bonded("cpu")


def test_cuda():
    try:
        import torch
    except ImportError:
        raise unittest.SkipTest("requires torch") from None
    if not torch.cuda.is_available():
        raise unittest.SkipTest("requires CUDA")
    bonded("cuda")


def test_contact_interval():
    from robophysics.task_config import TaskConfig
    from robophysics.tasks import example

    batch, _ = TaskConfig.from_dict(example("snap_strip")).build(2)
    log = []
    for _ in range(8):
        batch.step([[0.07], [0.01]], contact_log=log)
    assert len(log) == 80
    assert all(len(tick) == 2 for tick in log)
    assert any(e["other"] == "probe.0" for tick in log for e in tick[0])
    for i, tick in enumerate(log, 1):
        for lane in tick:
            for e in lane:
                assert e["time_s"] == i * batch.world.dt
