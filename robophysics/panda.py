"""Torque-controlled Panda manipulation with explicit, restorable state."""

import copy
from importlib.util import find_spec
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from .arm import Arm, dynamics
from .contact import Sphere, point_jacobian
from .rigid import Body, step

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
    """Nine actuated joints, a table and a free payload. All lengths in metres."""

    def __init__(self, assets=None, *, dt=0.002, substeps=20, iterations=24, floor=0.36):
        import mujoco as mj

        if not (np.isfinite(dt) and 0 < dt <= 0.002 and np.isfinite(floor)):
            raise ValueError("Choose a positive timestep up to 2 ms and a finite table height")
        if not all(isinstance(n, int) and n > 0 for n in (substeps, iterations)):
            raise ValueError("Invalid integration counts")
        self.assets = assets
        self.model = mj.MjModel.from_xml_string(ET.tostring(panda_xml(assets), encoding="unicode"))
        self.arm = Arm.from_mujoco(self.model, ignore_frictionloss=True)
        self.dt, self.substeps, self.iterations = dt, substeps, iterations
        self.floor = floor
        self.fingers = tuple(self.model.body(name).id for name in ("leftfinger", "rightfinger"))
        self.wrist = self.model.body("right_hand").id
        # Multiple points per finger resist twisting caused by off-axis loads.
        self.pads = tuple(
            Sphere(link, (x, sign * 0.004, 0.041 + z), 0.004, 0.8)
            for link, sign in zip(self.fingers, (1, -1), strict=True)
            for x, z in ((-0.004, -0.004), (0.004, -0.004), (0.0, 0.004))
        )
        self.home_rotation = dynamics(self.arm, HOME, np.zeros(9))[3][self.wrist]
        self.reset()

    def reset(
        self, *, xy=(0.31, 0.0), half_extents=(0.016, 0.02, 0.025), mass=0.12, friction=0.65, q=HOME
    ):
        self.payload = Body(
            mass, [*xy, self.floor + half_extents[2]], half_extents=half_extents, friction=friction
        )
        self.q = np.array(q, dtype=float)
        self.v = np.zeros(9)
        bounds = self.model.jnt_range
        if (
            self.q.shape != (9,)
            or not np.isfinite(self.q).all()
            or np.any(self.q < bounds[:, 0])
            or np.any(self.q > bounds[:, 1])
        ):
            raise ValueError("Initial joints outside limits")
        self.ticks = 0
        self.last_forces = np.zeros(4)
        return self.observe()

    def snapshot(self):
        """All mutable physical state for branching rollouts on this model."""
        return copy.deepcopy((self.q, self.v, self.payload, self.ticks, self.last_forces))

    def restore(self, state):
        self.q, self.v, self.payload, self.ticks, self.last_forces = copy.deepcopy(state)
        return self.observe()

    def _center(self, pos, rot):
        return np.mean([pos[i] + 0.041 * rot[i, :, 2] for i in self.fingers], axis=0)

    def observe(self):
        _, _, pos, rot = dynamics(self.arm, self.q, self.v)
        return {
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

    def control(self, xyz, grip):
        """Cartesian setpoint plus signed closing force per finger. No payload access."""
        M, bias, pos, rot = dynamics(self.arm, self.q, self.v)
        center = self._center(pos, rot)
        linear = point_jacobian(self.arm, pos, rot, self.wrist, center)[:, :7]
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
        impulses = np.zeros(4)
        trace = np.empty((self.substeps, 9))
        for k in range(self.substeps):
            trace[k] = self.control(a[:3], a[3]) if mode == "cartesian" else a
            self.q, self.v, hits = step(
                self.arm,
                self.q,
                self.v,
                trace[k],
                self.dt,
                self.payload,
                self.pads,
                floor=self.floor,
                limits=self.model.jnt_range,
                frictionloss=self.model.dof_frictionloss,
                iterations=self.iterations,
            )
            for h in hits:
                channel = 3 if h.pad_table else 2 if h.sphere is None else h.sphere // 3
                impulses[channel] += h.impulse @ h.normal
            self.ticks += 1
        self.last_forces = impulses / (self.dt * self.substeps)
        return self.observe(), trace
