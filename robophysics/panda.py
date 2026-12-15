"""Torque-controlled Panda manipulation with explicit, restorable state."""

import copy
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from ._panda_model import panda_model
from .arm import dynamics
from .articulation import Articulation
from .contact import Sphere, _jacobian
from .rigid import Body, LinkPairs, step_scene

HOME = (0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4, 0.038, -0.038)
EFFORT = np.array([80.0] * 4 + [12.0] * 3 + [20.0] * 2)


def panda_xml(assets, *, visual=False):
    """Assemble arm and gripper trees from an explicit local asset directory."""
    root = ET.Element("mujoco", model="Panda")
    ET.SubElement(root, "compiler", angle="radian")
    library = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    for rel in ("robots/panda/robot.xml", "grippers/panda_gripper.xml"):
        file = Path(assets) / rel
        source = ET.parse(file)
        if visual:
            for asset in source.find("asset"):
                if "file" in asset.attrib:
                    asset.set("file", str((file.parent / asset.get("file")).resolve()))
                library.append(asset)
        body = source.find("worldbody/body")
        for node in body.iter("body"):
            for geom in node.findall("geom"):
                if not visual or geom.get("group") != "1":
                    node.remove(geom)
        if rel.startswith("robots"):
            world.append(body)
        else:
            world.find('.//body[@name="right_hand"]').append(body)
    return root


def _link_proxies(model, pads):
    """Sphere chains for nonadjacent link, fixture and payload contacts."""
    names = model.body_names
    probes = list(pads)
    groups = [6] * len(probes)

    def place(group, link, xyz, r):
        probes.append(Sphere(link, tuple(xyz), r, 0.5, compliant=False, floor_contact=group >= 4))
        groups.append(group)

    # Segment offsets live in the parent link frame. Adjacent joint
    # housings overlap by construction and must never constrain each other.
    for group, name, r in [
        (0, "link1", 0.054),
        (1, "link3", 0.048),
        (2, "link4", 0.047),
        (3, "link5", 0.044),
        (4, "link7", 0.042),
        (5, "right_hand", 0.04),
    ]:
        link = names.index(name)
        delta = model.arm.offset[link]
        count = max(1, int(np.ceil(np.linalg.norm(delta) / (r * 0.9))))
        for j in range(1, count + 1):
            place(group, int(model.arm.parent[link]), delta * (j / count), r)
    for x in np.linspace(-0.052, 0.052, 6):
        place(6, names.index("right_gripper"), (x, 0, 0.026), 0.023)
    # The grasping face lies on the slider origin plane. Keep the
    # structural finger behind that face even under pad compression.
    for finger, sign in (("leftfinger", 1), ("rightfinger", -1)):
        for z in (0.009, 0.018, 0.027):
            place(6, names.index(finger), (0, sign * 0.009, z), 0.007)
    pairs = ((i, j) for i, g in enumerate(groups) for j in range(i) if abs(g - groups[j]) >= 3)
    return LinkPairs(probes, pairs)


class Panda:
    """Nine actuated joints, a table and free bodies. All lengths in metres."""

    def __init__(
        self,
        assets=None,
        *,
        dt=0.002,
        substeps=20,
        iterations=24,
        floor=0.36,
        pad_compliance=None,
        scene=None,
        ground_plane=True,
        link_collisions=False,
        rotation_method="midpoint",
        fixtures=(),
    ):
        if not (np.isfinite(dt) and 0 < dt <= 0.002 and np.isfinite(floor)):
            raise ValueError("Choose a positive timestep up to 2 ms and a finite table height")
        if not all(isinstance(n, int) and n > 0 for n in (substeps, iterations)):
            raise ValueError("Invalid integration counts")
        self.assets = assets
        self.articulation = (
            panda_model() if assets is None else Articulation.from_mjcf(panda_xml(assets))
        )
        self.arm = self.articulation.arm
        expected = tuple(f"joint{i}" for i in range(1, 8)) + ("finger_joint1", "finger_joint2")
        if (
            self.articulation.joint_names != expected
            or self.arm.slide.tolist() != [False] * 7 + [True] * 2
        ):
            raise ValueError("Expected the Panda joint and finger order")
        self.dt, self.substeps, self.iterations = dt, substeps, iterations
        self.floor = floor
        self.pad_compliance = pad_compliance
        self.scene = scene
        self.ground_plane = ground_plane
        self.rotation_method = rotation_method
        self._fixture_template = copy.deepcopy(tuple(fixtures))
        names = self.articulation.body_names
        self.fingers = tuple(names.index(name) for name in ("leftfinger", "rightfinger"))
        self.wrist = names.index("right_hand")
        # Multiple points per finger resist twisting caused by off-axis loads.
        self.pads = tuple(
            Sphere(link, (x, sign * 0.004, 0.041 + z), 0.004, 0.8)
            for link, sign in zip(self.fingers, (1, -1), strict=True)
            for x, z in ((-0.004, -0.004), (0.004, -0.004), (0.0, 0.004))
        )
        self.link_pairs = _link_proxies(self.articulation, self.pads) if link_collisions else None
        self.probes = self.pads if self.link_pairs is None else self.link_pairs.spheres
        self.home_rotation = dynamics(self.arm, HOME, np.zeros(9))[3][self.wrist]
        self.reset()

    def reset(
        self,
        *,
        xy=(0.31, 0.0),
        half_extents=None,
        solid=None,
        mass=0.12,
        friction=0.65,
        q=HOME,
        extra_bodies=(),
    ):
        """Place the primary payload with its center of mass over xy."""
        if solid is None and half_extents is None:
            half_extents = (0.016, 0.02, 0.025)
        primary = Body(
            mass,
            [*xy, self.floor],
            half_extents=half_extents,
            solid=solid,
            friction=friction,
            rotation_method=self.rotation_method,
        )
        primary.position[2] += (
            primary.half[2] if solid is None else -np.min(solid.vertices @ primary.rotation[2])
        )
        extras = tuple(extra_bodies)
        if not all(isinstance(b, Body) for b in extras) or len(set(map(id, extras))) != len(extras):
            raise ValueError("Expected distinct Body instances")
        q = np.array(q, dtype=float)
        bounds = self.articulation.limits
        if (
            q.shape != (9,)
            or not np.isfinite(q).all()
            or np.any(q < bounds[:, 0])
            or np.any(q > bounds[:, 1])
        ):
            raise ValueError("Initial joints outside limits")
        self.bodies = (primary, *copy.deepcopy(extras))
        self.fixtures = copy.deepcopy(self._fixture_template)
        self.q, self.v = q, np.zeros(9)
        self.ticks = 0
        self.last_forces = np.zeros(4)
        self.body_forces = np.zeros((len(self.bodies), 4))
        self.link_loads = np.zeros((len(self.arm.parent), 4))
        return self.observe()

    @property
    def payload(self):
        return self.bodies[0]

    def snapshot(self):
        """All mutable physical state for branching rollouts on this model."""
        data = (self.q, self.v, self.bodies, self.ticks, self.last_forces, self.body_forces)
        if self.link_pairs is not None:
            data += (self.link_loads,)
        if self.fixtures:
            data += (self.fixtures,)
        return copy.deepcopy(data)

    def restore(self, state):
        if len(state) != 6 + int(self.link_pairs is not None) + bool(self.fixtures):
            raise ValueError("Snapshot collision settings differ")
        restored = copy.deepcopy(state)
        self.q, self.v, self.bodies, self.ticks, self.last_forces, self.body_forces = restored[:6]
        if self.link_pairs is not None:
            self.link_loads = restored[6]
        if self.fixtures:
            self.fixtures = restored[-1]
        return self.observe()

    def _center(self, pos, rot):
        return np.mean([pos[i] + 0.041 * rot[i, :, 2] for i in self.fingers], axis=0)

    def observe(self):
        _, _, pos, rot = dynamics(self.arm, self.q, self.v)
        obs = {
            "time": self.ticks * self.dt,
            "q": self.q.copy(),
            "v": self.v.copy(),
            "tcp": self._center(pos, rot),
            "forces": self.last_forces.copy(),
            "object": self.payload.position.copy(),
            "rotation": self.payload.rotation.copy(),
            "velocity": self.payload.velocity.copy(),
            "angular_momentum": self.payload.angular_momentum.copy(),
        }
        if self.link_pairs is not None:
            obs["link_loads"] = self.link_loads.copy()
        if self.fixtures:
            for key in ("q", "v", "effort"):
                obs["fixture_" + key] = np.array([getattr(f, key) for f in self.fixtures])
        if len(self.bodies) > 1:
            for name in ("position", "rotation", "velocity", "angular_momentum"):
                obs["body_" + name] = np.stack([getattr(b, name) for b in self.bodies])
            obs["body_forces"] = self.body_forces.copy()
        return obs

    def control(self, xyz, grip):
        """Cartesian setpoint plus signed closing force per finger. No payload access."""
        return self._control(xyz, grip, *dynamics(self.arm, self.q, self.v))

    def _control(self, xyz, grip, M, bias, pos, rot):
        center = self._center(pos, rot)
        linear = _jacobian(self.arm, pos, rot, self.wrist, center)[:, :7]
        angular = np.stack(
            [rot[i] @ self.arm.axis[j] for i, j in enumerate(self.arm.joint) if 0 <= j < 7], axis=1
        )
        error = 0.5 * np.cross(rot[self.wrist].T, self.home_rotation.T).sum(axis=0)
        speed = 16 * (xyz - center)
        speed /= max(1.0, np.linalg.norm(speed) / 0.32)
        jac = np.vstack((linear, angular))
        desired = jac.T @ np.linalg.solve(
            jac @ jac.T + np.eye(6) * 0.0001, np.r_[speed, 18 * error]
        )
        effort = bias.copy()
        effort[:7] += M[:7, :7] @ (70 * (desired - self.v[:7]))
        effort[7:] = [-grip, grip]
        return np.clip(effort, -EFFORT, EFFORT)

    def advance(self, action, *, mode="cartesian"):
        """Run one control interval and return the observation and actual effort trace."""
        a = np.asarray(action, dtype=float)
        if mode not in ("cartesian", "effort") or a.shape != (
            (4,) if mode == "cartesian" else (9,)
        ):
            raise ValueError("Expected xyz and grip or nine joint efforts")
        if not np.isfinite(a).all():
            raise ValueError("Non-finite action")
        if mode == "cartesian" and abs(a[3]) > 20 or mode == "effort" and np.any(abs(a) > EFFORT):
            raise ValueError("Actuator limit exceeded")
        impulses = np.zeros_like(self.body_forces)
        link_impulses = np.zeros_like(self.link_loads)
        table = 0.0
        trace = np.empty((self.substeps, 9))

        def feedback(*terms):
            trace[k] = self._control(a[:3], a[3], *terms)
            return trace[k]

        if mode == "effort":
            trace[:] = a
        for k in range(self.substeps):
            self.q, self.v, hits = step_scene(
                self.arm,
                self.q,
                self.v,
                feedback if mode == "cartesian" else trace[k],
                self.dt,
                self.bodies,
                self.probes,
                link_pairs=self.link_pairs,
                fixtures=self.fixtures,
                floor=self.floor if self.ground_plane else -np.inf,
                pad_compliance=self.pad_compliance,
                scene=self.scene,
                limits=self.articulation.limits,
                frictionloss=self.articulation.frictionloss,
                iterations=self.iterations,
            )
            for h in hits:
                normal = h.impulse @ h.normal
                if h.sphere is not None and self.link_pairs is not None:
                    link = self.probes[h.sphere].body
                    if h.other_sphere is not None:
                        link_impulses[link, 3] += normal
                        link_impulses[self.probes[h.other_sphere].body, 3] += normal
                        continue
                    category = (
                        2
                        if h.pad_table
                        else (1 if h.fixed is not None or h.fixture is not None else 0)
                    )
                    link_impulses[link, category] += normal
                    if h.sphere >= len(self.pads):
                        continue
                if h.body is None:
                    table += normal
                elif h.other is not None:
                    impulses[h.body, 3] += normal
                    impulses[h.other, 3] += normal
                else:
                    channel = 2 if h.sphere is None else h.sphere // 3
                    impulses[h.body, channel] += normal
            self.ticks += 1
        self.body_forces = impulses / (self.dt * self.substeps)
        self.link_loads = link_impulses / (self.dt * self.substeps)
        self.last_forces[:3] = self.body_forces[0, :3]
        self.last_forces[3] = table / (self.dt * self.substeps)
        return self.observe(), trace
