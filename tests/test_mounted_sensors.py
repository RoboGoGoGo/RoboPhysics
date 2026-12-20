from types import SimpleNamespace

import numpy as np
import pytest

from robophysics.mounted_sensors import MountedFrames, inertial_sample, probe_loads


def test_inertial():
    p = np.eye(4)
    m = p.copy()
    m[:2, :2] = [[0, -1], [1, 0]]
    m[0, 3] = 0.02
    acc, gyro = inertial_sample(m, p, p, 0.1)
    np.testing.assert_allclose(acc, [0, -2, 9.81])
    np.testing.assert_allclose(gyro, [0, 0, 5 * np.pi])
    with pytest.raises(ValueError):
        inertial_sample(p, p, p, 0)


def test_fixture_motion():
    def slide(q):
        m = np.eye(4)
        m[1, 3] = q
        return m

    joint = SimpleNamespace(name="door", transform=slide)
    part = SimpleNamespace(name="handle", link="door")
    asset = SimpleNamespace(parts=[part], joints=[joint], sites=[])
    cam = SimpleNamespace(name="lens", part="handle", site_frame=lambda *a, **k: slide(0.1))
    frames = MountedFrames(asset, [cam])
    np.testing.assert_allclose(frames.poses(slide(1), {"door": 0.4})["lens"], slide(1.5))


def test_contact_sign_and_probe_order(monkeypatch):
    from robophysics import sensors

    def impacts(world):
        for a, b in (("body.0", "probe.1"), ("probe.0", "fixed.0")):
            yield a, b, None, np.array([0, 0, 1]), np.array([1, 0, 2]), 0

    monkeypatch.setattr(sensors, "_impacts", impacts)
    loads = probe_loads(SimpleNamespace(dt=0.5, _spheres=(1, 2)))
    np.testing.assert_array_equal(loads, [[2, 0, 4, 4], [-2, 0, -4, 4]])
