"""Closed-loop CPU trials using the packaged RoboAssets robots."""

from dataclasses import replace
from functools import lru_cache
from xml.etree import ElementTree as ET

import numpy as np

from ._assets import _library, _mesh
from .arm import dynamics
from .experiments import Experiment, Part
from .gait import goal
from .rigid import Body
from .team import Mount, Team
from .urdf import load_urdf
from .world import World


@lru_cache
def _robot(name):
    xml = ET.fromstring(_library()["models"][name]["urdf"])
    if name != "team_push":
        return load_urdf(xml)
    r = load_urdf(xml, base_speed=(4.0, 10.0))
    # Preserve the contact iteration order of the original team benchmark.
    order = sorted(range(len(r.spheres)), key=lambda i: r.sphere_names[i].startswith("bumper_"))
    return replace(
        r,
        spheres=tuple(r.spheres[i] for i in order),
        sphere_names=tuple(r.sphere_names[i] for i in order),
    )


class RobotTrial(Experiment):
    hz = 25
    dt = 0.001

    def __init__(self, name, hz):
        super().__init__(name, hz)
        self.asset = _library()["models"][name]
        self.robot = _robot(name)
        for p in self.asset["parts"]:
            self.parts.append(Part(p["name"], p["color"], *_mesh(p["mesh"])))
        self.tick = 0

    def update(self, robot):
        q, v = self.state["arm.q"], self.state["arm.v"]
        _, _, origins, rotations = dynamics(robot.arm, q, v)
        frames = dict(zip(robot.body_names, zip(origins, rotations, strict=True), strict=True))
        if "body.0.position" in self.state:
            frames["crate"] = self.state["body.0.position"], self.state["body.0.rotation"]
        for part, spec in zip(self.parts, self.asset["parts"], strict=True):
            part.position, part.rotation = frames[spec["link"]]


class ArmMotion(RobotTrial):
    controls = dict.fromkeys(("scara_transfer", "panda_reach"), ("reach fraction", 0, 1, ""))

    def __init__(self, name, hz):
        super().__init__(name, hz)
        r = self.robot
        self.start, self.target = [
            np.array([self.asset[pose].get(key, 0.0) for key in r.joint_names])
            for pose in ("start", "target")
        ]
        self.world = World(dt=self.dt, q=self.start, **r.world_options())
        self.state = self.world.observe()
        self.update(r)

    def advance(self, fraction):
        r = self.robot
        for _ in range(round(1 / (self.dt * self.hz))):
            self.tick += 1
            u = min(1.0, self.tick * self.dt)
            # Raise the SCARA quill before swinging the horizontal links.
            if self.name == "scara_transfer":
                u = np.where(r.arm.slide, min(1.0, u * 3), max(0.0, (u * 3 - 1) / 2))
            ref = self.start + fraction * (u * u * (3 - 2 * u)) * (self.target - self.start)
            q, v = self.state["arm.q"], self.state["arm.v"]
            mass, bias, _, _ = dynamics(r.arm, q, v)
            tau = bias + mass @ (400 * (ref - q) - 40 * v)
            self.state = self.world.step({"arm.effort": np.clip(tau, -r.effort, r.effort)})
        self.update(r)

    def measure(self):
        r = self.robot
        q = self.state["arm.q"]
        error = abs(q - self.target) / (r.limits[:, 1] - r.limits[:, 0])
        return {
            "joint_error_pct": 100 * error.max(),
            **{
                key + ("_m" if slide else "_rad"): value
                for key, slide, value in zip(r.joint_names, r.arm.slide, q, strict=True)
            },
        }


def frame(q):
    yaw, pitch, roll = q[3:6]
    a, b, c = np.cos([yaw, pitch, roll])
    x, y, z = np.sin([yaw, pitch, roll])
    return (
        np.array([[a, -x, 0], [x, a, 0], [0, 0, 1]])
        @ np.array([[b, 0, y], [0, 1, 0], [-y, 0, b]])
        @ np.array([[1, 0, 0], [0, c, -z], [0, z, c]])
    )


def push_world(count=2, robot=None):
    """Use the same geometry and contact parameters in Studio and the scalable benchmark."""
    config = _library()["models"]["team_push"]["equipment"]
    positions = config["mounts"]
    r = _robot("team_push") if robot is None else robot
    size = np.array(config["size"])
    if count > 2:
        spacing = positions["right"][0] - positions["left"][0]
        positions = {f"dog{i}": ((i - (count - 1) / 2) * spacing, 0, 0) for i in range(count)}
        size[0] += (count - 2) * spacing
    mounts = {key: Mount(r, tuple(pos)) for key, pos in positions.items()}
    team = Team(mounts)
    box = Body(
        config["mass"] * count / 2,
        config["center"],
        half_extents=size / 2,
        friction=config["friction"],
    )
    world = World(
        dt=RobotTrial.dt,
        iterations=12,
        bodies=[box],
        floor=0.0,
        floor_friction=1.0,
        **team.world_options(),
    )
    return world, team, box, mounts


def gait_effort(q, v, t, dt, limit, last, correction):
    """Update one dog's foot placement filter and torque reference in place."""
    obs = {"arm.q": q, "arm.base_rotation": frame(q), "arm.v": v}
    target = goal(t, obs, False)
    correction += (goal(t, obs, True) - target - correction) * dt / 0.045
    target += correction
    tau = 180 * (target - q[6:]) + 1.4 * ((target - last) / dt - v[6:])
    last[:] = target
    return np.r_[np.zeros(6), np.clip(tau, -limit, limit)]


class SharedPush(RobotTrial):
    controls = {"team_push": (("left gait", 0, 1, ""), ("right gait", 0, 1, ""))}

    def __init__(self, name, hz):
        super().__init__(name, hz)
        self.world, self.team, self.box, _ = push_world()
        self.state = self.world.observe()
        self.last = np.zeros((2, 12))
        self.correction = np.zeros_like(self.last)
        self.load = np.zeros(2)
        self.impulse = np.zeros(2)
        self.update(self.team.robot)

    def advance(self, left, right):
        dt = self.dt
        self.load.fill(0)
        steps = round(1 / (dt * self.hz))
        for _ in range(steps):
            commands = {}
            for j, (key, idx) in enumerate(self.team.joints.items()):
                q = self.state["arm.q"][idx]
                v = self.state["arm.v"][idx]
                t = self.tick * dt * (left, right)[j]
                commands[key] = gait_effort(
                    q, v, t, dt, self.robot.effort[6:], self.last[j], self.correction[j]
                )
            self.state = self.world.step({"arm.effort": self.team.pack(**commands)})
            for hit in self.world.contacts:
                if hit.body == 0 and hit.sphere is not None:
                    self.load[hit.sphere // len(self.robot.spheres)] -= hit.impulse[1]
            self.tick += 1
        self.impulse += self.load
        self.load /= steps * dt
        self.update(self.team.robot)

    def measure(self):
        advance = self.box.position[1] - self.state["body.0.position"][1]
        rotation = self.state["body.0.rotation"]
        yaw = np.rad2deg(np.arctan2(rotation[1, 0], rotation[0, 0]))
        return {
            "forward_mm": advance * 1000,
            "yaw_deg": yaw,
            "left_N": self.load[0],
            "right_N": self.load[1],
            "left_mNs": self.impulse[0] * 1000,
            "right_mNs": self.impulse[1] * 1000,
            "on_course": float(advance >= 0.30 and abs(yaw) <= 10),
        }
