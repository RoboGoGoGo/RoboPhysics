"""Native URDF tree import and joint-effort integration."""

from dataclasses import dataclass
from xml.etree import ElementTree as ET

import numpy as np

from .arm import Arm, _array, _validate
from .articulation import Articulation, _allow, _numbers
from .contact import LinkBox, Sphere
from .link_geometry import LinkCapsule, LinkMesh, round_link
from .mechanisms import JointCoupling, validate
from .mesh import TriangleMesh
from .rigid import step_scene


def _one(node, tag, *, optional=False):
    items = node.findall(tag)
    if not items and optional:
        return None
    if len(items) != 1:
        raise ValueError(f"Expected one {tag} in {node.tag}")
    return items[0]


def _scalar(node, key, default=None):
    return float(_numbers(node, key, 1, default)[0])


def _origin(node):
    frame = _one(node, "origin", optional=True)
    if frame is None:
        return np.zeros(3), np.eye(3)
    _allow(frame, "xyz rpy")
    rpy = _numbers(frame, "rpy", 3, "0 0 0")
    cr, cp, cy = np.cos(rpy)
    sr, sp, sy = np.sin(rpy)
    rotation = np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )
    return _numbers(frame, "xyz", 3, "0 0 0"), rotation


def _inertial(link, moving):
    item = _one(link, "inertial", optional=True)
    if item is None:
        if moving:
            raise ValueError(f"Missing inertia for {link.get('name')}")
        return 0.0, np.zeros(3), np.zeros((3, 3))
    _allow(item, "", ("origin", "mass", "inertia"))
    center, R = _origin(item)
    mass = _scalar(_one(item, "mass"), "value")
    tensor = _one(item, "inertia")
    xx, yy, zz, xy, xz, yz = (
        _scalar(tensor, k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
    )
    raw = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    principal = np.linalg.eigvalsh(raw)
    if (
        mass < 0
        or principal[0] < -1e-14
        or principal[2] > principal[:2].sum() + 1e-12
        or (moving and (mass == 0 or principal[0] <= 0))
    ):
        raise ValueError(f"Invalid inertia for {link.get('name')}")
    return mass, center, R @ raw @ R.T


def _probes(link, body, geometry, approximate, exact_boxes, meshes, round_sides):
    if geometry == "none":
        return
    for shape in link.findall(geometry):
        name = shape.get("name")
        offset, R = _origin(shape)
        geom = _one(shape, "geometry")
        if len(geom) != 1:
            raise ValueError("Expected one geometry primitive")
        part = geom[0]
        if part.tag == "sphere":
            yield name, Sphere(body, tuple(offset), _scalar(part, "radius"))
            continue
        if part.tag == "mesh" and meshes is not None:
            mesh = meshes.get(part.get("filename"))
            if not isinstance(mesh, TriangleMesh):
                raise ValueError(f"Missing mesh for {link.get('name')}")
            scale = _numbers(part, "scale", 3, "1 1 1")
            if min(scale) <= 0:
                raise ValueError("Mesh scale must be positive")
            yield (
                name,
                LinkMesh(
                    body, TriangleMesh(mesh.vertices * scale, mesh.faces), offset, R, mesh.friction
                ),
            )
            continue
        if part.tag == "capsule":
            yield (
                name,
                LinkCapsule(
                    body,
                    origin=offset,
                    orientation=R,
                    cap_radius=_scalar(part, "radius"),
                    length=_scalar(part, "length"),
                    sides=16 if round_sides is None else round_sides,
                ),
            )
            continue
        if part.tag == "cylinder" and round_sides is not None:
            mesh = round_link(
                _scalar(part, "radius"),
                _scalar(part, "length"),
                capsule=False,
                sides=round_sides,
            )
            yield name, LinkMesh(body, mesh, offset, R)
            continue
        if part.tag == "box" and exact_boxes:
            yield name, LinkBox(body, offset, _numbers(part, "size", 3) / 2, R)
            continue
        if not approximate or part.tag not in ("box", "cylinder"):
            raise ValueError(f"Unsupported exact {part.tag} collision on {link.get('name')}")
        # Circumscribe axial slices. Long links use several smaller
        # spheres, so their swept bounds stay close to the true profile.
        if part.tag == "box":
            half = _numbers(part, "size", 3) * 0.5
            if min(half) <= 0:
                raise ValueError("Invalid box dimensions")
            axis = int(np.argmax(half))
            length = 2 * half[axis]
            radius = np.linalg.norm(np.delete(half, axis))
        else:
            length = _scalar(part, "length")
            radius = _scalar(part, "radius")
            axis = 2
        if min(length, radius) <= 0:
            raise ValueError("Invalid primitive dimensions")
        n = int(np.ceil(np.clip(length / radius, 1, 64)))
        for k in range(n):
            point = offset + R[:, axis] * (length * ((k + 0.5) / n - 0.5))
            yield (
                name,
                Sphere(body, tuple(point), np.hypot(radius, 0.5 * length / n), compliant=False),
            )


@dataclass(frozen=True)
class Robot(Articulation):
    effort: np.ndarray
    speed: np.ndarray
    spheres: tuple[Sphere | LinkBox | LinkMesh, ...]
    sphere_names: tuple[str | None, ...] = ()
    couplings: tuple[JointCoupling, ...] = ()

    def world_options(self, *, free_root=False):
        """Supply the imported dynamics, contacts and actuator ratings to World."""
        options = {
            "arm": self.arm,
            "spheres": self.spheres,
            "limits": self.limits,
            "speed_limits": self.speed,
            "effort_limits": self.effort,
            "frictionloss": self.frictionloss,
        }
        if free_root:
            if tuple(self.joint_names[:6]) != (
                "base_x",
                "base_y",
                "base_z",
                "base_yaw",
                "base_pitch",
                "base_roll",
            ):
                raise ValueError("Free root requires a mobile URDF")
            options["free_root"] = True
            options["limits"] = self.limits.copy()
            options["limits"][3:6] = [-np.inf, np.inf]
        if self.couplings:
            options["constraints"] = self.couplings
        return options

    def _inputs(self, q, effort, dt):
        q = _array(q, (len(self.effort),))
        effort = _array(effort, q.shape)
        if not 0 < dt < np.inf or np.any(abs(effort) > self.effort):
            raise ValueError("Invalid step or joint effort limit exceeded")
        lower = np.maximum(self.limits[:, 0], q - dt * self.speed)
        upper = np.minimum(self.limits[:, 1], q + dt * self.speed)
        if np.any(lower > upper):
            raise ValueError("State exceeds position and velocity bounds")
        return q, effort, np.column_stack((lower, upper))

    def step_materials(self, q, v, effort, dt, materials, **options):
        """Advance a named set of deformables with this robot in a shared solve."""
        from .contact import step_materials

        if self.couplings or any(s.radius is None for s in self.spheres):
            raise ValueError("Material coupling requires independent joints and spherical probes")
        q, effort, limits = self._inputs(q, effort, dt)
        return step_materials(
            self.arm,
            q,
            v,
            effort,
            dt,
            materials,
            self.spheres,
            limits=limits,
            frictionloss=self.frictionloss,
            **options,
        )

    def step_material(self, q, v, effort, dt, material, **options):
        """Step a sheet, elastic body or liquid in place using the imported robot."""
        from .contact import step, step_elastic, step_liquid
        from .elastic import SoftBody
        from .liquid import Liquid
        from .sheet import Sheet

        if self.couplings or any(s.radius is None for s in self.spheres):
            raise ValueError("Material coupling requires independent joints and spherical probes")
        if isinstance(material, SoftBody):
            solve = step_elastic
        elif isinstance(material, Sheet):
            solve = step
        elif isinstance(material, Liquid):
            solve = step_liquid
        else:
            raise ValueError("Expected a sheet, elastic body or liquid")
        q, effort, limits = self._inputs(q, effort, dt)
        return solve(
            self.arm,
            q,
            v,
            effort,
            dt,
            material,
            self.spheres,
            limits=limits,
            frictionloss=self.frictionloss,
            **options,
        )

    def step(self, q, v, effort, dt, *, bodies=(), scene=None, **options):
        """Step with effort checks and speed and position constraints in the solver."""
        q, effort, limits = self._inputs(q, effort, dt)
        constraints = self.couplings + tuple(options.pop("constraints", ()))
        return step_scene(
            self.arm,
            q,
            v,
            effort,
            dt,
            bodies,
            self.spheres,
            scene=scene,
            constraints=constraints,
            limits=limits,
            frictionloss=self.frictionloss,
            **options,
        )


def load_urdf(
    source,
    *,
    gravity=(0.0, 0.0, -9.81),
    geometry="collision",
    approximate=False,
    exact_boxes=False,
    base_speed=None,
    meshes=None,
    round_sides=None,
):
    """Load a URDF path or XML element. The default root is fixed. Supply base_speed=(m/s, rad/s) for a moving base.

    Accepts fixed, revolute, continuous and prismatic joints. Bounded
    joints and effort and velocity limits must be explicit. No CAD files
    are resolved. Select geometry='none' for a dynamics-only model.
    """
    root = source if isinstance(source, ET.Element) else ET.parse(source).getroot()
    if root.tag != "robot" or geometry not in ("collision", "visual", "none"):
        raise ValueError("Expected URDF robot and a valid geometry selection")
    _allow(root, "name version", ("link", "joint", "material"))
    links = {}
    for link in root.findall("link"):
        name = link.get("name")
        if not name or name in links:
            raise ValueError("Expected distinct link names")
        _allow(link, "name", ("inertial", "visual", "collision"))
        links[name] = link
    children = {key: [] for key in links}
    incoming = {}
    labels = set()
    for joint in root.findall("joint"):
        _allow(
            joint, "name type", ("origin", "parent", "child", "axis", "limit", "dynamics", "mimic")
        )
        label = joint.get("name")
        parent = _one(joint, "parent").get("link")
        child = _one(joint, "child").get("link")
        if (
            not label
            or label in labels
            or parent not in links
            or child not in links
            or child in incoming
            or child == parent
        ):
            raise ValueError("Invalid joint name or tree edge")
        labels.add(label)
        incoming[child] = joint
        children[parent].append(child)
    roots = links.keys() - incoming.keys()
    if len(roots) != 1:
        raise ValueError("Expected one URDF root")
    names = ["" if "world" in links else "world"]
    parents, indices = [0], [-1]
    offsets, rotations = [np.zeros(3)], [np.eye(3)]
    masses, com, inertias = [0.0], [np.zeros(3)], [np.zeros((3, 3))]
    axes, slides, damping, friction, limits, effort, speed, joints, probes = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    if base_speed is not None:
        rates = _array(base_speed, (2,))
        if np.any(rates <= 0):
            raise ValueError("Base speed caps must be positive")
        for i, key in enumerate(
            ("base_x", "base_y", "base_z", "base_yaw", "base_pitch", "base_roll")
        ):
            if key in labels or key in links:
                raise ValueError("Floating base name already in use")
            names.append(key)
            joints.append(key)
            parents.append(i)
            indices.append(i)
            offsets.append(np.zeros(3))
            rotations.append(np.eye(3))
            masses.append(0.0)
            com.append(np.zeros(3))
            inertias.append(np.zeros((3, 3)))
            axes.append(np.eye(3)[i if i < 3 else 5 - i])
            slides.append(i < 3)
            damping.append(0.0)
            friction.append(0.0)
            effort.append(0.0)
            speed.append(rates[int(i >= 3)])
            # Exclude the Euler-coordinate singularity at vertical pitch.
            limits.append((-1.56, 1.56) if i == 4 else (-np.inf, np.inf))
    pending = [(next(iter(roots)), len(names) - 1)]
    mimics = []
    while pending:
        name, parent = pending.pop()
        index = len(names)
        names.append(name)
        parents.append(parent)
        pending.extend((c, index) for c in reversed(children[name]))
        joint = incoming.get(name)
        kind = "fixed" if joint is None else joint.get("type")
        if kind not in ("fixed", "continuous", "prismatic", "revolute"):
            raise ValueError(f"Unsupported joint type {kind}")
        p, R = _origin(joint) if joint is not None else (np.zeros(3), np.eye(3))
        offsets.append(p)
        rotations.append(R)
        moving = kind != "fixed"
        mass, center, tensor = _inertial(
            links[name], moving or (joint is None and base_speed is not None)
        )
        mimic = None if joint is None else _one(joint, "mimic", optional=True)
        if mimic is not None:
            _allow(mimic, "joint multiplier offset")
            if not moving or mimic.get("joint") not in labels:
                raise ValueError("Invalid mimic joint")
            mimics.append((len(joints), mimic))
        masses.append(mass)
        com.append(center)
        inertias.append(tensor)
        probes.extend(
            _probes(links[name], index, geometry, approximate, exact_boxes, meshes, round_sides)
        )
        indices.append(len(joints) if moving else -1)
        if not moving:
            continue
        joints.append(joint.get("name"))
        node = _one(joint, "axis", optional=True)
        axis = np.array([1.0, 0.0, 0.0]) if node is None else _numbers(node, "xyz", 3)
        norm = np.linalg.norm(axis)
        if not np.isfinite(norm) or norm < 1e-14:
            raise ValueError("Invalid joint axis")
        axes.append(axis / norm)
        slides.append(kind == "prismatic")
        limit = _one(joint, "limit")
        bounds = (
            (-np.inf, np.inf)
            if kind == "continuous"
            else (_scalar(limit, "lower"), _scalar(limit, "upper"))
        )
        limits.append(bounds)
        effort.append(_scalar(limit, "effort"))
        speed.append(_scalar(limit, "velocity"))
        dyn = _one(joint, "dynamics", optional=True)
        damping.append(0.0 if dyn is None else _scalar(dyn, "damping", "0"))
        friction.append(0.0 if dyn is None else _scalar(dyn, "friction", "0"))
        if (
            bounds[0] >= bounds[1]
            or effort[-1] < 0
            or speed[-1] <= 0
            or min(damping[-1], friction[-1]) < 0
        ):
            raise ValueError("Invalid joint limits or passive dynamics")
    if not joints or len(names) != len(links) + 1 + (6 if base_speed is not None else 0):
        raise ValueError("Expected a connected tree with moving joints")
    arm = Arm(
        np.array(parents, np.int32),
        np.array(indices, np.int32),
        np.array(offsets),
        np.array(rotations),
        np.array(axes),
        np.array(com),
        np.array(inertias),
        np.array(masses),
        np.zeros(len(axes)),
        np.array(damping),
        _array(gravity, (3,)),
        np.array(slides),
    )
    _validate(arm)
    couplings = tuple(
        JointCoupling(
            joints.index(m.get("joint")),
            i,
            _scalar(m, "multiplier", "1"),
            _scalar(m, "offset", "0"),
        )
        for i, m in mimics
    )
    validate(arm, couplings)
    return Robot(
        arm,
        tuple(names),
        tuple(joints),
        np.array(limits),
        np.array(friction),
        np.array(effort),
        np.array(speed),
        tuple(probe for _, probe in probes),
        tuple(name for name, _ in probes),
        couplings,
    )
