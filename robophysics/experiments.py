"""CPU experiments with independently stepped lanes and deforming camera geometry."""

import hashlib
import json
from dataclasses import dataclass, field
from functools import lru_cache
from importlib.resources import files

import numpy as np

from ._assets import bind_parts
from ._geometry import _Geometry
from .arm import Arm
from .camera import Pinhole

BLUE = "#2975c9"
NAVY = "#25405a"
STEEL = "#95afc3"
TEAL = "#1c9e99"
GOLD = "#ffb43d"
RED = "#e5614e"


def sliders(parent, axes, masses, gravity):
    """A prismatic tree with Cartesian joint axes, point masses and vertical gravity."""
    count = len(axes) + 1
    return Arm(
        np.array([0, *parent]),
        np.arange(-1, count - 1),
        np.zeros((count, 3)),
        np.tile(np.eye(3), (count, 1, 1)),
        np.array(axes, dtype=float),
        np.zeros((count, 3)),
        np.zeros((count, 3, 3)),
        np.array([0.0, *masses]),
        np.zeros(count - 1),
        np.zeros(count - 1),
        np.array([0.0, 0.0, gravity]),
        np.ones(count - 1, dtype=bool),
    )


@dataclass
class Part:
    """Local surface, optionally with moving vertices or a cloud of particles."""

    name: str
    color: str
    xyz: np.ndarray
    faces: np.ndarray
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    dynamic: bool = False
    radius: float = 0

    def mesh(self):
        return {
            "name": self.name,
            "color": self.color,
            "xyz": self.xyz.round(7).ravel().tolist(),
            "faces": self.faces.ravel().tolist(),
            "radius": self.radius,
        }

    def pose(self):
        return np.concatenate((self.position, self.rotation.ravel())).tolist()

    def triangles(self):
        if self.radius:
            # Octahedral proxies for the calibrated RGB, depth and ID rasterizer.
            unit = np.vstack([np.eye(3), -np.eye(3)])
            xyz = self.xyz[:, None, :] + self.radius * unit
            faces = np.array([[i, j, k] for i in (0, 3) for j in (1, 4) for k in (2, 5)])
            faces = faces + 6 * np.arange(len(self.xyz))[:, None, None]
            return xyz.reshape(-1, 3), faces.reshape(-1, 3)
        return self.xyz @ self.rotation.T + self.position, self.faces


class Experiment:
    floor = 0

    def __init__(self, name, hz):
        self.name = name
        self.hz = hz
        self.parts = []
        self.contacts = []

    def primitive(self, name, color, center, *, half=None, radius=None):
        geometry = _Geometry()
        if radius is not None:
            geometry.sphere(1, (0, 0, 0), radius, (0, 0, 0))
        else:
            geometry.box(1, (0, 0, 0), half, (0, 0, 0))
        xyz, _, faces, _, _ = geometry.pack()
        part = Part(name, color, xyz, faces, np.array(center, dtype=float))
        self.parts.append(part)
        return part

    def geometry(self):
        return {
            "poses": [p.pose() for p in self.parts],
            "vertices": {
                str(i): p.xyz.round(6).ravel().tolist()
                for i, p in enumerate(self.parts)
                if p.dynamic
            },
            "contacts": self.contacts,
        }


class ExperimentCamera:
    def __init__(self, batch, lens):
        self.batch, self.lens = batch, lens

    def render(self, *, lane):
        if type(lane) is not int or not 0 <= lane < self.batch.size:
            raise ValueError("Select a valid camera lane")
        geo = _Geometry()
        for i, part in enumerate(self.batch.lanes[lane].parts, 1):
            color = tuple(bytes.fromhex(part.color[1:]))
            geo.add(i, *part.triangles(), color)
        xyz, _, faces, colors, labels = geo.pack()
        return self.lens.render(xyz, faces, colors, labels)


@lru_cache
def _model_id(solver, name):
    # Geometry, initial conditions and controls live in the solver module.
    module = solver.__module__.split(".")[-1]
    digest = hashlib.sha256(files("robophysics").joinpath(module + ".py").read_bytes())
    digest.update(name.encode())
    return digest.hexdigest()


class ExperimentBatch:
    """Independent native CPU solves using the same physical actions as Studio."""

    device = "cpu"

    def __init__(self, scene, size, *, control_hz, device="cpu", seed=0):
        from .air_trials import AirBench
        from .cable_trials import CableTrial
        from .drive_trials import Drive
        from .elastic_trials import PressTest, ToolTest
        from .grain_trials import GrainTrial
        from .material_trials import Cloth, Rubber, Water
        from .oscillator_trials import Vibration
        from .rigid_trials import Rigid
        from .robot_trials import ArmMotion, SharedPush
        from .thermal_trials import Brake, HeatFlow, HeatStrip, TouchBench
        from .visco_trials import DrivenPad, ForceGrip, FreePad, Probe
        from .wet_elastic_trials import WetDrive, WetImpact
        from .wet_trials import BasinTest, JetTest

        if device != "cpu" or type(size) is not int or size < 1:
            raise ValueError("Experiments require CPU and a positive batch size")
        if set(scene) != {"format", "experiment", "goal", "cameras"}:
            raise ValueError("Expected an experiment, goal and cameras")
        name = scene["experiment"]
        if not isinstance(name, str) or type(seed) is not int or seed < 0:
            raise ValueError("Expected an experiment name and nonnegative integer seed")
        self.solver = next(
            (
                cls
                for cls in (
                    SharedPush,
                    ArmMotion,
                    Water,
                    Cloth,
                    Rubber,
                    Rigid,
                    GrainTrial,
                    PressTest,
                    ToolTest,
                    CableTrial,
                    BasinTest,
                    JetTest,
                    WetDrive,
                    WetImpact,
                    Vibration,
                    AirBench,
                    Brake,
                    HeatFlow,
                    HeatStrip,
                    TouchBench,
                    Drive,
                    DrivenPad,
                    ForceGrip,
                    FreePad,
                    Probe,
                )
                if name in cls.controls
            ),
            None,
        )
        if self.solver is None:
            raise ValueError("Unknown experiment")
        if control_hz != self.solver.hz:
            raise ValueError("Use the control frequency of the packaged experiment")
        self.size, self.control_hz, self.name = size, control_hz, name
        self.scene_id = hashlib.sha256(
            json.dumps(scene, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        self.model_id = _model_id(self.solver, name)
        self._cameras = scene["cameras"]
        controls = self.solver.controls[name]
        if isinstance(controls[0], str):
            controls = (controls,)
        self.action_names, self.low, self.high, self.units = zip(*controls, strict=True)
        self.reset()
        self.state_names = tuple(self.lanes[0].measure())
        self.goal = scene["goal"]
        if (
            not isinstance(self.goal, dict)
            or set(self.goal) != {"field", "target", "tolerance"}
            or self.goal["field"] not in self.state_names
            or any(type(self.goal[k]) not in (int, float) for k in ("target", "tolerance"))
            or self.goal["tolerance"] <= 0
            or not np.isfinite([self.goal["target"], self.goal["tolerance"]]).all()
        ):
            raise ValueError("Invalid experiment goal")
        self.index = self.state_names.index(self.goal["field"])

    def camera(self, name, height, width, *, lighting="flat"):
        return ExperimentCamera(
            self, Pinhole(width, height, lighting=lighting, **self._cameras[name])
        )

    def reset(self):
        self.lanes = [self.solver(self.name, self.control_hz) for _ in range(self.size)]
        for lane in self.lanes:
            bind_parts(self.name, lane.parts)
        self.sample = 0
        return self.observe()

    def observe(self):
        return np.array([list(lane.measure().values()) for lane in self.lanes], dtype=float)

    def step(self, actions):
        a = np.asarray(actions)
        if (
            a.shape != (self.size, len(self.action_names))
            or a.dtype.kind not in "iuf"
            or not (np.isfinite(a) & (a >= self.low) & (a <= self.high)).all()
        ):
            raise ValueError("Invalid experiment controls")
        for lane, values in zip(self.lanes, a, strict=True):
            lane.advance(*values.tolist())
        self.sample += 1
        state = self.observe()
        error = abs(state[:, self.index] - self.goal["target"])
        return state, -error, error <= self.goal["tolerance"]
