"""Direct import of explicit, fixed-base, limited-joint MJCF trees."""

from dataclasses import dataclass
from xml.etree import ElementTree as ET

import numpy as np

from .arm import Arm, _quat_matrix, _validate


def _numbers(node, key, count, default=None):
    text = node.get(key, default)
    if text is None:
        raise ValueError(f"Missing {node.tag} {key}")
    values = np.array([float(token) for token in text.split()])
    if values.size != count or not np.isfinite(values).all():
        raise ValueError(f"Invalid {node.tag} {key}")
    return values


def _rotation(node):
    quat = _numbers(node, "quat", 4, "1 0 0 0")
    length = np.linalg.norm(quat)
    if not np.isfinite(length) or length < 1e-14:
        raise ValueError("Invalid quaternion")
    return _quat_matrix(quat / length)


def _allow(node, attrs, children=()):
    unknown = set(node.attrib).difference(attrs.split()) | {
        c.tag for c in node if c.tag not in children
    }
    if unknown:
        raise ValueError(f"Unsupported {node.tag} settings: {sorted(unknown)}")


def _name(node, names):
    name = node.get("name")
    if not name or name in names:
        raise ValueError(f"Expected distinct named {node.tag} elements")
    names.append(name)


@dataclass(frozen=True)
class Articulation:
    """Dynamics and joint constraints in tree traversal order, with world at index zero."""

    arm: Arm
    body_names: tuple[str, ...]
    joint_names: tuple[str, ...]
    limits: np.ndarray
    frictionloss: np.ndarray

    @classmethod
    def from_mjcf(cls, source):
        """Read a path or an Element. Geometry, sites and cameras are excluded."""
        root = source if isinstance(source, ET.Element) else ET.parse(source).getroot()
        if (
            root.tag != "mujoco"
            or len(root.findall("worldbody")) != 1
            or len(root.findall("compiler")) != 1
            or len(root.findall("option")) > 1
        ):
            raise ValueError("Expected MJCF with one worldbody and a radian compiler")
        _allow(root, "model", ("compiler", "option", "asset", "worldbody"))
        compiler = root.find("compiler")
        _allow(compiler, "angle")
        if compiler.get("angle") != "radian":
            raise ValueError("Explicit radian angles required")
        gravity = np.array([0.0, 0.0, -9.81])
        option = root.find("option")
        if option is not None:
            _allow(option, "gravity timestep")
            gravity = _numbers(option, "gravity", 3, "0 0 -9.81")
        world = root.find("worldbody")
        children = ("body", "geom", "site", "camera", "light")
        _allow(world, "", children)
        names, joints = ["world"], []
        parents, indices = [0], [-1]
        offsets, rotations = [np.zeros(3)], [np.eye(3)]
        com, inertia, mass = [np.zeros(3)], [np.zeros((3, 3))], [0.0]
        axes, slides, limits = [], [], []
        damping, armature, friction = [], [], []

        def visit(node, parent):
            _allow(node, "name pos quat", (*children, "joint", "inertial"))
            if len(node.findall("joint")) > 1 or len(node.findall("inertial")) > 1:
                raise ValueError("At most one joint and one inertial per body")
            index = len(names)
            _name(node, names)
            parents.append(parent)
            offsets.append(_numbers(node, "pos", 3, "0 0 0"))
            rotations.append(_rotation(node))
            joint = node.find("joint")
            m = node.find("inertial")
            if m is None:
                if joint is not None or node.find("geom") is not None:
                    raise ValueError("Explicit inertia required on moving or geometric links")
                mass.append(0.0)
                # Keep the compiler's placeholder for welded massless frames.
                com.append(offsets[-1].copy())
                inertia.append(np.zeros((3, 3)))
            else:
                _allow(m, "pos quat mass diaginertia")
                value = _numbers(m, "mass", 1)[0]
                diag = _numbers(m, "diaginertia", 3)
                if (
                    value < 0
                    or np.min(diag) < 0
                    or 2 * max(diag) > diag.sum() + 1e-14
                    or (joint is not None and (value <= 0 or min(diag) <= 0))
                ):
                    raise ValueError("Invalid link mass or diagonal inertia")
                mass.append(value)
                com.append(_numbers(m, "pos", 3))
                r = _rotation(m)
                inertia.append((r * diag) @ r.T)
            indices.append(-1 if joint is None else len(joints))
            if joint is not None:
                _allow(joint, "name pos axis type limited range damping armature frictionloss")
                _name(joint, joints)
                kind = joint.get("type", "hinge")
                if (
                    kind not in ("slide", "hinge")
                    or joint.get("limited", "true") != "true"
                    or np.any(_numbers(joint, "pos", 3, "0 0 0"))
                ):
                    raise ValueError("Expected bounded hinges or slides at body origins")
                axis = _numbers(joint, "axis", 3, "0 0 1")
                length = np.linalg.norm(axis)
                bounds = _numbers(joint, "range", 2)
                if length < 1e-14 or not np.isfinite(length) or bounds[0] >= bounds[1]:
                    raise ValueError("Invalid joint axis or bounds")
                axes.append(axis / length)
                slides.append(kind == "slide")
                limits.append(bounds)
                for key, values in (
                    ("damping", damping),
                    ("armature", armature),
                    ("frictionloss", friction),
                ):
                    v = _numbers(joint, key, 1, "0")[0]
                    if v < 0:
                        raise ValueError(f"Negative {key}")
                    values.append(v)
            for child in node.findall("body"):
                visit(child, index)

        for body in world.findall("body"):
            visit(body, 0)
        if not joints:
            raise ValueError("Expected at least one moving joint")
        arm = Arm(
            np.array(parents, dtype=np.int32),
            np.array(indices, dtype=np.int32),
            np.array(offsets),
            np.array(rotations),
            np.array(axes),
            np.array(com),
            np.array(inertia),
            np.array(mass),
            np.array(armature),
            np.array(damping),
            gravity,
            np.array(slides),
        )
        _validate(arm)
        return cls(arm, tuple(names), tuple(joints), np.array(limits), np.array(friction))
