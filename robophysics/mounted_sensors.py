"""Kinematics, specific force, angular velocity and per-probe loads at solver ticks."""

import numpy as np


def _pose(t):
    m = np.asarray(t, dtype=float)
    if (
        m.shape != (4, 4)
        or not np.isfinite(m).all()
        or not np.allclose(m[3], (0, 0, 0, 1), atol=1e-9, rtol=0)
        or not np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-7, rtol=0)
        or np.linalg.det(m[:3, :3]) < 0
    ):
        raise ValueError("Expected a rigid sensor transform")
    return m


class MountedFrames:
    """Bind once to neutral site frames and follow measured link displacements.

    Uses the asset/robot protocols without importing an asset library. A robot
    tree returns displacements in assembly coordinates. Independent fixtures
    expose a transform per joint in the same convention.
    """

    def __init__(self, asset, mounts, *, robot=None):
        self.robot = robot
        self.joints = {j.name: j for j in asset.joints}
        owners = (
            {p.name: p.link for p in asset.parts}
            if robot is None
            else {part: j.name for j in robot.joints for part in j.members}
        )
        sites = {s.name: s.part for s in asset.sites}
        self.bindings = {}
        for m in mounts:
            neutral = _pose(m.site_frame(asset, robot=robot))
            if getattr(m, "on_link", False):
                link = getattr(m, "part", None) or m.site
            else:
                part = getattr(m, "part", None)
                if part is None:
                    part = m.site if m.on_part else sites[m.site]
                link = owners.get(part)
            if m.name in self.bindings:
                raise ValueError("Duplicate mounted frame")
            self.bindings[m.name] = (link, neutral)

    def poses(self, root, positions=None):
        root = _pose(root)
        if self.robot is not None:
            displacements = self.robot.transforms(positions)
        else:
            q = {} if positions is None else positions
            if q.keys() - self.joints.keys():
                raise ValueError("Unknown fixture joint")
            displacements = {k: j.transform(q.get(k, 0)) for k, j in self.joints.items()}
        identity = np.eye(4)
        return {
            name: root @ displacements.get(link, identity) @ local
            for name, (link, local) in self.bindings.items()
        }


def inertial_sample(current, previous, earlier, dt, *, gravity=(0, 0, -9.81)):
    """Causal IMU in current axes. Supply three successive native poses.

    Assumes less than half a turn per tick. Repeat the reset pose for
    unavailable history when the episode starts from rest.
    """
    t, p, b = map(_pose, (current, previous, earlier))
    g = np.asarray(gravity, dtype=float)
    if g.shape != (3,) or not np.isfinite(g).all() or not 0 < dt < np.inf:
        raise ValueError("Expected finite gravity and positive dt")
    acceleration = ((t[:3, 3] - p[:3, 3]) - (p[:3, 3] - b[:3, 3])) / dt**2
    r = t[:3, :3]
    delta = p[:3, :3].T @ r
    v = (delta - delta.T)[[2, 0, 1], [1, 2, 0]] / 2
    sine = np.linalg.norm(v)
    cosine = (np.trace(delta) - 1) / 2
    if sine < 1e-10 and cosine < 0:
        raise ValueError("Ambiguous IMU half turn")
    angle = np.arctan2(sine, cosine)
    omega = v * (angle / sine if sine else 1) / dt
    return r.T @ (acceleration - g), omega


def probe_loads(world):
    """Return world-frame force and compressive normal load per probe in N."""
    from .sensors import _impacts

    result = np.zeros((len(world._spheres), 4))
    for a, b, _, normal, impulse, _ in _impacts(world):
        for endpoint, sign in ((a, 1), (b, -1)):
            if endpoint.startswith("probe."):
                cell = result[int(endpoint.split(".")[1])]
                cell[:3] += sign * impulse
                cell[3] += max(0, impulse @ normal)
    return result / world.dt
