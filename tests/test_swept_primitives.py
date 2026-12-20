import numpy as np

from robophysics.rigid import Body
from robophysics.scene import Fixed, StaticScene
from robophysics.world import World


def test_sweep():
    scene = StaticScene(
        [Fixed([2, 0, 0], radius=0.1), Fixed([0, 0, 0], half_extents=[0.01, 0.2, 0.2])]
    )
    assert scene.sweep_sphere([-0.5, 0.28, 0.28], 0.1, [1.0, 0, 0]) is None
    t, i, n = scene.sweep_sphere([-0.5, 0.26, 0], 0.1, [1.0, 0, 0])
    assert i == 1
    np.testing.assert_allclose([t, *n], [0.41, -0.8, 0.6, 0], atol=1e-10)
    t, i, n = scene.sweep_sphere([1, 0, 0], 0.1, [2, 0, 0])
    assert i == 0
    np.testing.assert_allclose(t, 0.4)
    b = Body(1, [-0.5, 0.28, 0.28], radius=0.1, friction=0)
    b.velocity[0] = 100
    w = World(dt=0.01, bodies=[b], gravity=[0, 0, 0], scene=scene, continuous=True)
    x = w.step()
    np.testing.assert_allclose(x["body.0.position"], [0.5, 0.28, 0.28])


def batch_check(device):
    from robophysics.world_batch import WorldBatch

    b = Body(1, [-0.5, 0.26, 0], radius=0.1, friction=0)
    b.velocity[0] = 100
    for shape in [Fixed([0, 0, 0], half_extents=[0.01, 0.2, 0.2]), Fixed([0, 0.2, 0], radius=0.01)]:
        world = World(
            dt=0.01,
            bodies=[b],
            gravity=[0, 0, 0],
            scene=StaticScene([shape]),
            continuous=True,
            iterations=2,
        )
        batch = WorldBatch(world, 2, device=device)
        if device == "cuda":
            batch.capture()
        batch.step()
        state = world.step()
        assert state["body.0.velocity"][1] > 0
        np.testing.assert_allclose(
            batch.state_dict()[0]["state"]["body.0.velocity"], state["body.0.velocity"], atol=1e-10
        )


def test_batch():
    batch_check("cpu")


def test_cuda():
    import unittest

    try:
        import torch
    except ImportError:
        raise unittest.SkipTest("requires torch") from None
    if not torch.cuda.is_available():
        raise unittest.SkipTest("requires CUDA")
    batch_check("cuda")
