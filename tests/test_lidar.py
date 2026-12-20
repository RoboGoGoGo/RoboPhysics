import numpy as np
import pytest

from robophysics.lidar import scan
from robophysics.scene import Fixed, StaticScene


def test_ranges_rotation_and_near_occlusion():
    scene = StaticScene(
        [Fixed([3, 0, 1], half_extents=[0.5, 0.5, 0.5]), Fixed([0, 2, 1], radius=0.25)]
    )
    t = np.eye(4)
    t[2, 3] = 1
    ranges, ids = scan(scene, t, beams=4)
    np.testing.assert_allclose(ranges, [2.5, 1.75, np.inf, np.inf])
    np.testing.assert_array_equal(ids, [0, 1, -1, -1])
    t[:2, :2] = [[0, -1], [1, 0]]
    t[1, 3] = 0.25
    assert scan(scene, t, beams=4)[0][0] == pytest.approx(1.5)
    assert np.isinf(scan(scene, t, beams=4, max_range_m=1)[0]).all()
    t[1, 3] = 1.72
    blocked = StaticScene([*scene.shapes, Fixed([0, 4, 1], radius=0.5)])
    assert scan(blocked, t, beams=4)[1][0] == -1
    for bad in (np.diag([1, 1, -1, 1]), np.zeros((4, 4)), np.eye(3)):
        with pytest.raises(ValueError):
            scan(scene, bad)


def test_vertical_channels():
    scene = StaticScene([Fixed([2, 0, 2], radius=0.25), Fixed([0, 3, 0], radius=0.5)])
    r, i = scan(scene, np.eye(4), beams=4, elevations_deg=(-45, 0, 45))
    assert i.shape == (3, 4) and (i >= 0).sum() == 2
    assert r[2, 0] == pytest.approx(np.sqrt(8) - 0.25)
    assert r[1, 1] == pytest.approx(2.5)
    with pytest.raises(ValueError):
        scan(scene, np.eye(4), elevations_deg=(90, 15))
