"""Read standalone fixed-axis compound fixtures from explicit XML geometry."""

from xml.etree import ElementTree as ET

import numpy as np

from .arm import _array
from .articulation import _numbers, _rotation
from .fixture import Fixture
from .scene import Fixed


def _pose(element):
    if any(k in element.attrib for k in ("euler", "axisangle", "xyaxes", "zaxis", "fromto")):
        raise ValueError("Use explicit quaternion poses")
    return _numbers(element, "pos", 3, "0 0 0"), _rotation(element)


def _world(source, yaw):
    root = source if isinstance(source, ET.Element) else ET.parse(source).getroot()
    if root.tag != "mujoco" or not np.isfinite(yaw):
        raise ValueError("Expected a fixture XML and finite yaw")
    world = root.find("worldbody")
    if world is None:
        raise ValueError("Missing world body")
    parents = {child: parent for parent in world.iter() for child in parent}
    return world, parents


def _frame(world, parents, body, origin, yaw, *, moving):
    chain = []
    node = body
    while node is not world:
        if (
            node.tag != "body"
            or node.find("freejoint") is not None
            or ((not moving or node is not body) and node.find("joint") is not None)
            or node.get("childclass") is not None
        ):
            raise ValueError("Unsupported fixture hierarchy")
        chain.append(node)
        node = parents[node]
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    p = _array(origin, (3,))
    for node in reversed(chain):
        t, r = _pose(node)
        p, R = p + R @ t, R @ r
    return p, R


def _colliders(body, p, R):
    for g in body.findall("geom"):
        if g.get("contype") == g.get("conaffinity") == "0":
            continue
        if g.get("class") is not None or g.get("type") not in ("sphere", "box"):
            raise ValueError("Expected explicit sphere or box geometry")
        t, r = _pose(g)
        sphere = g.get("type") == "sphere"
        size = _numbers(g, "size", 1 if sphere else 3)
        yield (
            g,
            Fixed(
                p + R @ t,
                rotation=R @ r,
                half_extents=None if sphere else size,
                radius=size[0] if sphere else None,
                friction=float(g.get("friction", "0.5").split()[0]),
                name=g.get("name", ""),
            ),
        )


def load_fixed_body(source, body_name, *, origin=(0.0, 0.0, 0.0), yaw=0.0):
    """Return the named body's own box and sphere colliders for a StaticScene.

    Use the same origin and yaw as load_fixture. The body and its ancestors
    must be fixed. Child bodies, including moving drawers, are excluded.
    """
    world, parents = _world(source, yaw)
    bodies = [node for node in world.iter("body") if node.get("name") == body_name]
    if not body_name or len(bodies) != 1:
        raise ValueError("Expected a unique named fixed body")
    body = bodies[0]
    p, R = _frame(world, parents, body, origin, yaw, moving=False)
    parts = tuple(part for _, part in _colliders(body, p, R))
    if not parts:
        raise ValueError("Missing fixed body collision geometry")
    return parts


def load_fixture(source, joint_name, *, origin=(0.0, 0.0, 0.0), yaw=0.0, q=0.0, v=0.0):
    """Read one bounded slide or hinge and its local box and sphere colliders.

    Ancestor transforms must be fixed. Units are m, kg and radians. Visual
    geometry with both collision masks disabled is ignored. Other joints
    and the fixed cabinet structure are not part of the returned fixture.
    """
    world, parents = _world(source, yaw)
    joints = [j for j in world.iter("joint") if j.get("name") == joint_name]
    if len(joints) != 1 or not joint_name:
        raise ValueError("Expected a unique named joint")
    joint = joints[0]
    kind = joint.get("type", "hinge")
    if kind not in ("slide", "hinge") or joint.get("limited") == "false":
        raise ValueError("Only bounded slides and hinges are supported")
    if any(
        joint.get(k) is not None for k in ("class", "ref", "stiffness", "armature", "springref")
    ):
        raise ValueError("Unsupported passive joint settings")
    body = parents[joint]
    if (
        len(body.findall("joint")) != 1
        or body.find("body") is not None
        or len(body.findall("inertial")) > 1
    ):
        raise ValueError("Expected one standalone moving body")
    inertial = body.find("inertial")
    p, R = _frame(world, parents, body, origin, yaw, moving=True)
    parts, masses = [], []
    for g, part in _colliders(body, p, R):
        volume = (
            4 * np.pi * part.radius**3 / 3 if part.radius is not None else 8 * np.prod(part.half)
        )
        if inertial is not None:
            mass = volume
        elif "mass" in g.attrib:
            mass = float(g.get("mass"))
        elif "density" in g.attrib:
            mass = float(g.get("density")) * volume
        else:
            raise ValueError("Missing collision mass or density")
        parts.append(part)
        masses.append(mass)
    pivot = p + R @ _numbers(joint, "pos", 3, "0 0 0") if kind == "hinge" else None
    result = Fixture(
        parts,
        masses,
        R @ _numbers(joint, "axis", 3),
        _numbers(joint, "range", 2),
        pivot=pivot,
        damping=float(joint.get("damping", "0")),
        frictionloss=float(joint.get("frictionloss", "0")),
        q=q,
        v=v,
        name=joint_name,
    )
    if inertial is not None:
        t, r = _pose(inertial)
        diag = _numbers(inertial, "diaginertia", 3)
        result.mass = _numbers(inertial, "mass", 1)[0]
        if result.mass <= 0 or np.min(diag) <= 0:
            raise ValueError("Invalid fixture inertia")
        result.com = p + R @ t
        result.inertia = result.mass
        if pivot is not None:
            u = (R @ r).T @ result.axis
            lever = np.cross(result.axis, result.com - pivot)
            result.inertia = (u * u) @ diag + result.mass * (lever @ lever)
    return result
