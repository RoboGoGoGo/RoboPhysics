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
    w = World(dt=0.01, bodies=[b], gravity=[0, 0, 0], scene=scene)
    x = w.step()
    np.testing.assert_allclose(x["body.0.position"], [0.5, 0.28, 0.28])
