"""Multiple URDF articulations in a single constrained dynamics solve."""

from dataclasses import dataclass, replace

import numpy as np

from .arm import Arm, _array, _validate
from .rigid import LinkPairs
from .scene import Fixed
from .urdf import Robot


@dataclass(frozen=True)
class Mount:
    """Pose of a robot's local world and initial joint coordinates, including mobile bases."""

    robot: Robot
    position: tuple = (0, 0, 0)
    rotation: tuple = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    q: tuple | None = None
    v: tuple | None = None
    self_pairs: tuple = ()


class Team:
    """Disjoint tree branches sharing contact impulses, free objects and a clock.

    Use URDF base_speed for six unactuated mobile coordinates per member.
    Positions, velocities and efforts are in the member's mounted frame.
    """

    def __init__(self, members, *, collide=True):
        if not members or type(collide) is not bool:
            raise ValueError("Expected named robot mounts and a boolean collision mode")
        self.joints = {}
        self.probes = {}
        fields = {key: [] for key in Arm._fields}
        body_names = ["world"]
        joint_names = []
        probes = []
        labels = []
        pairs = []
        couplings = []
        states = {k: [] for k in ("q", "v", "limits", "speed", "effort", "frictionloss")}
        for name, mount in members.items():
            if (
                not isinstance(name, str)
                or not name.isidentifier()
                or not isinstance(mount, Mount)
                or not isinstance(mount.robot, Robot)
            ):
                raise ValueError("Expected identifier names mapped to robot mounts")
            r = mount.robot
            pose = Fixed(mount.position, rotation=mount.rotation, radius=1)
            a = r.arm
            _validate(a)
            nb, nj, np0 = len(body_names) - 1, len(joint_names), len(probes)
            if fields["gravity"] and not np.array_equal(fields["gravity"][0], a.gravity):
                raise ValueError("All robots must use the same world gravity")
            fields["gravity"].append(a.gravity)
            for key in ("parent", "joint", "offset", "rotation", "com", "inertia", "mass"):
                data = getattr(a, key)[0 if not self.joints else 1 :].copy()
                if key == "parent":
                    data[data > 0] += nb
                elif key == "joint":
                    data[data >= 0] += nj
                elif key in ("rotation", "offset"):
                    roots = np.flatnonzero(a.parent[1:] == 0) + (0 if self.joints else 1)
                    if key == "offset":
                        data[roots] = pose.position + data[roots] @ pose.rotation.T
                    else:
                        data[roots] = pose.rotation @ data[roots]
                fields[key].append(data)
            for key in ("axis", "slide", "armature", "damping"):
                fields[key].append(getattr(a, key))
            for key in ("q", "v"):
                initial = getattr(mount, key)
                states[key].append(
                    np.zeros(len(a.axis)) if initial is None else _array(initial, (len(a.axis),))
                )
            for key in ("limits", "speed", "effort", "frictionloss"):
                states[key].append(getattr(r, key))
            joint_names.extend(f"{name}.{k}" for k in r.joint_names)
            body_names.extend(f"{name}.{k}" for k in r.body_names[1:])
            self.joints[name] = slice(nj, len(joint_names))
            for c in r.couplings:
                couplings.append(replace(c, driver=c.driver + nj, follower=c.follower + nj))
            for i, p in enumerate(r.spheres):
                if not 0 < p.body < len(a.mass):
                    raise ValueError("Robot probes must be bound to a member link")
                probes.append(replace(p, body=p.body + nb))
                label = r.sphere_names[i] if r.sphere_names else None
                labels.append(f"{name}.{label or i}")
            self.probes[name] = range(np0, len(probes))

            for i, j in LinkPairs(r.spheres, mount.self_pairs).indices.tolist():
                pairs.append((i + np0, j + np0))
        arm = Arm(
            **{k: np.concatenate(v) if k != "gravity" else v[0].copy() for k, v in fields.items()}
        )
        _validate(arm)
        self.q = np.concatenate(states.pop("q"))
        self.v = np.concatenate(states.pop("v"))
        self.robot = Robot(
            arm,
            tuple(body_names),
            tuple(joint_names),
            spheres=tuple(probes),
            sphere_names=tuple(labels),
            couplings=tuple(couplings),
            **{k: np.concatenate(v) for k, v in states.items()},
        )
        groups = (
            np.repeat(np.arange(len(members)), [len(r) for r in self.probes.values()])
            if collide
            else None
        )
        self.pairs = LinkPairs(probes, pairs, groups=groups)

    def world_options(self):
        return dict(self.robot.world_options(), link_pairs=self.pairs, q=self.q, v=self.v)

    def split(self, values):
        """Split a NumPy array or device tensor along its final coordinate axis."""
        if values.shape[-1] != len(self.q):
            raise ValueError("Expected the team's full coordinate width")
        return {k: values[..., idx] for k, idx in self.joints.items()}

    def pack(self, **values):
        """Combine full local controls in model order. Omitted members are an error."""
        if values.keys() != self.joints.keys():
            raise ValueError("Supply one command per robot")
        parts = []
        for k, idx in self.joints.items():
            part = values[k]
            if not hasattr(part, "shape"):
                part = np.asarray(part)
            if not part.shape or part.shape[-1] != idx.stop - idx.start:
                raise ValueError(f"Wrong joint count for {k}")
            parts.append(part)
        if hasattr(parts[0], "device") and not isinstance(parts[0], np.ndarray):
            import torch

            return torch.cat(parts, dim=-1)
        return np.concatenate(parts, axis=-1)
