import numpy as np
import pytest

from robophysics.camera import Pinhole, camera_ticks


def test_transform_projection_and_invalid_parent():
    lens = Pinhole(320, 200, (1, 0, 1), (1, 1, 0))
    parent = np.array([[0, -1, 0, 3], [1, 0, 0, 2], [0, 0, 1, 1], [0, 0, 0, 1.0]])
    cal = lens.calibration(parent)
    pose = np.array(cal["camera_to_world_cv"])
    np.testing.assert_allclose(pose[:3, 3], [3, 3, 2])
    point = [1.1, 1.3, 0.2]
    xyz = np.linalg.inv(pose) @ parent @ np.r_[point, 1]
    uv = np.array(cal["K"]) @ xyz[:3]
    np.testing.assert_allclose(uv[:2] / uv[2], lens.project(point)[:2])
    for bad in (np.diag([-1, 1, 1, 1]), np.diag([1, 2, 1, 1]), np.zeros((3, 3))):
        with pytest.raises(ValueError):
            lens.calibration(bad)


def test_non_integral_capture_and_partial_endpoint():
    assert camera_ticks(430, 100, 10) == list(range(0, 431, 10))
    assert camera_ticks(26, 250, 30) == [0, 8, 17, 25, 26]
    assert camera_ticks(1, 250, 1) == [0, 1]
    assert camera_ticks(4, 5, 4) == [0, 1, 3, 4]
    for rate in (True, 1.5, -1, 0, 251):
        with pytest.raises(ValueError):
            camera_ticks(5, 250, rate)
