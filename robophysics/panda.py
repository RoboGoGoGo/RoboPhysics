"""Torque-controlled Panda manipulation with explicit, restorable state."""

import copy
from importlib.util import find_spec
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from ._panda_model import panda_model
from .arm import dynamics
from .articulation import Articulation
from .contact import Sphere, _jacobian
from .rigid import Body, step_scene

HOME = (0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4, 0.038, -0.038)
EFFORT = np.array([80.0] * 4 + [12.0] * 3 + [20.0] * 2)


def panda_xml(assets=None, *, visual=False):
    """Assemble the two local robosuite MJCF trees. No model downloads."""
    if assets is None:
        spec = find_spec("robosuite")
        if spec is None:
            raise ImportError("Install robosuite or pass the path to models/assets")
        assets = Path(spec.origin).parent / "models/assets"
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


class Panda:
    """Nine actuated joints, a table and free bodies. All lengths in metres."""

    def __init__(
        self, assets=None, *, dt=0.002, substeps=20, iterations=24, floor=0.36, pad_compliance=None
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
        names = self.articulation.body_names
        self.fingers = tuple(names.index(name) for name in ("leftfinger", "rightfinger"))
        self.wrist = names.index("right_hand")
        # Multiple points per finger resist twisting caused by off-axis loads.
        self.pads = tuple(
            Sphere(link, (x, sign * 0.004, 0.041 + z), 0.004, 0.8)
            for link, sign in zip(self.fingers, (1, -1), strict=True)
            for x, z in ((-0.004, -0.004), (0.004, -0.004), (0.0, 0.004))
        )
        self.home_rotation = dynamics(self.arm, HOME, np.zeros(9))[3][self.wrist]
        self.reset()

    def reset(
        self,
        *,
        xy=(0.31, 0.0),
        half_extents=(0.016, 0.02, 0.025),
        mass=0.12,
        friction=0.65,
        q=HOME,
        extra_bodies=(),
    ):
        primary = Body(
            mass, [*xy, self.floor + half_extents[2]], half_extents=half_extents, friction=friction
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
        self.q, self.v = q, np.zeros(9)
        self.ticks = 0
        self.last_forces = np.zeros(4)
        self.body_forces = np.zeros((len(self.bodies), 4))
        return self.observe()

    @property
    def payload(self):
        return self.bodies[0]

    def snapshot(self):
        """All mutable physical state for branching rollouts on this model."""
        return copy.deepcopy(
            (self.q, self.v, self.bodies, self.ticks, self.last_forces, self.body_forces)
        )

    def restore(self, state):
        self.q, self.v, self.bodies, self.ticks, self.last_forces, self.body_forces = copy.deepcopy(
            state
        )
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
                self.pads,
                floor=self.floor,
                pad_compliance=self.pad_compliance,
                limits=self.articulation.limits,
                frictionloss=self.articulation.frictionloss,
                iterations=self.iterations,
            )
            for h in hits:
                normal = h.impulse @ h.normal
                if h.pad_table:
                    table += normal
                elif h.other is not None:
                    impulses[h.body, 3] += normal
                    impulses[h.other, 3] += normal
                else:
                    channel = 2 if h.sphere is None else h.sphere // 3
                    impulses[h.body, channel] += normal
            self.ticks += 1
        self.body_forces = impulses / (self.dt * self.substeps)
        self.last_forces[:3] = self.body_forces[0, :3]
        self.last_forces[3] = table / (self.dt * self.substeps)
        return self.observe(), trace
