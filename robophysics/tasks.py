"""Data-only task scenes shared by the workbench and batched scenario generation."""

import hashlib
import json
from importlib.resources import files
from xml.etree import ElementTree

import numpy as np

from . import assemblies, objects
from .camera import Pinhole
from .fill import make_station
from .sensors import LoadCell, Pressure, Sensor, SensorSuite, Touch, Wrench
from .urdf import load_urdf
from .world_batch import WorldBatch
from .world_camera import WorldCamera

FORMAT = "robophysics.scene/1"
_BUILDERS = {
    f.__name__: f
    for f in (
        objects.door,
        objects.drawer,
        objects.button,
        objects.parallel_gripper,
        objects.motor,
        objects.screw_press,
        objects.heater,
        objects.scale,
        objects.ball,
        objects.roller_conveyor,
        assemblies.latched_drawer,
        assemblies.gear_pair,
        assemblies.balance_beam,
        assemblies.cooling_fan,
        assemblies.metered_burner,
        assemblies.cold_box,
        assemblies.water_transfer,
    )
}
_SOURCES = {"load": LoadCell, "pressure": Pressure, "touch": Touch, "wrench": Wrench}


def _fields(data, required, optional=()):
    if not isinstance(data, dict) or not set(required) <= data.keys() <= set(required) | set(
        optional
    ):
        raise ValueError(f"Expected fields {required}, optional {optional}")


def _named(rows):
    if not isinstance(rows, list):
        raise ValueError("Expected a list of named entries")
    seen = set()
    for row in rows:
        name = row.get("name") if isinstance(row, dict) else None
        if not isinstance(name, str) or not name.isidentifier() or name in seen:
            raise ValueError("Expected distinct identifier names")
        seen.add(name)
        yield name, row


def _model(model, dt):
    if not isinstance(model, dict):
        raise ValueError("Expected a model object")
    if model.get("type") == "station":
        _fields(model, ["type"], ["supply", "aperture", "charge", "probes"])
        world = make_station(dt=dt, **{k: v for k, v in model.items() if k != "type"})
        return world, ("arm.effort",), (0.6,), ("N m",)
    _fields(
        model, ["type"], ["objects", "robot", "materials", "floor", "floor_friction", "iterations"]
    )
    if model["type"] != "assembly":
        raise ValueError("Expected station or assembly model")
    materials = model.get("materials", {})
    if not isinstance(materials, dict):
        raise ValueError("Expected named materials")
    for name, material in materials.items():
        _fields(material, ["friction"])
        if not name.isidentifier() or material["friction"] < 0:
            raise ValueError("Invalid contact material")
    parts = {}
    for name, entry in _named(model.get("objects", [])):
        _fields(entry, ["name", "type"], ["params", "material"])
        build = _BUILDERS.get(entry["type"])
        if build is None:
            raise ValueError(f"Unknown object type for {name}")
        if not isinstance(entry.get("params", {}), dict):
            raise ValueError(f"Expected object parameters for {name}")
        params = entry.get("params", {}).copy()
        if "material" in entry:
            if (
                build not in (objects.ball, objects.parallel_gripper, objects.roller_conveyor)
                or "friction" in params
            ):
                raise ValueError(
                    "Expected a single contact material on a ball, gripper or conveyor"
                )
            if entry["material"] not in materials:
                raise ValueError("Unknown contact material")
            params.update(materials[entry["material"]])
        parts[name] = build(**params)
    opts = {k: model[k] for k in ("floor", "floor_friction", "iterations") if k in model}
    names, limits, units = (), (), ()
    if "robot" in model:
        spec = model["robot"]
        _fields(spec, ["urdf"], ["q", "v"])
        xml = spec["urdf"]
        if not isinstance(xml, str) or "<!" in xml:
            raise ValueError("Expected inline URDF without XML declarations or entities")
        try:
            robot = load_urdf(ElementTree.fromstring(xml))
        except ElementTree.ParseError as exc:
            raise ValueError("Expected inline URDF XML") from exc
        if not np.isfinite(robot.limits).all() or (robot.effort <= 0).any():
            raise ValueError("Provide bounded moving joints with positive effort limits")
        opts.update(
            arm=robot.arm,
            spheres=robot.spheres,
            limits=robot.limits,
            speed_limits=robot.speed,
            frictionloss=robot.frictionloss,
            q=spec.get("q"),
            v=spec.get("v"),
        )
        names = tuple(f"arm.{j}.effort" for j in robot.joint_names)
        limits = tuple(map(float, robot.effort))
        units = tuple("N" if slide else "N m" for slide in robot.arm.slide)
    world = objects.join(**parts).world(dt=dt, **opts)
    return world, names, limits, units


def _channels(entries):
    channels = {}
    for name, row in _named(entries):
        _fields(
            row,
            ["name", "source"],
            ["kind", "gain", "bias", "noise", "resolution", "limits", "delay"],
        )
        options = row.copy()
        options.pop("name")
        kind = options.pop("kind", "field")
        source = options.pop("source")
        if not isinstance(source, str) or kind not in ("field", *_SOURCES):
            raise ValueError("Invalid sensor source")
        if kind != "field":
            source = _SOURCES[kind](source)
        channels[name] = Sensor(source, **options)
    return channels


class TaskBatch:
    """A vector environment. Actions, states and scores keep a leading lane dimension."""

    def __init__(self, scene, size, *, control_hz, device="cpu", seed=0, capture=True):
        _fields(scene, ["format", "model", "sensors"], ["actions", "goal", "cameras", "physics_hz"])
        if scene["format"] != FORMAT or device not in ("cpu", "cuda"):
            raise ValueError(f"Expected {FORMAT} on cpu or cuda")
        raw = json.dumps(scene, allow_nan=False, sort_keys=True)
        self.scene_id = hashlib.sha256(raw.encode()).hexdigest()
        scene = json.loads(raw)
        hz = scene.get("physics_hz", 500)
        if any(type(n) is not int or n <= 0 for n in (hz, control_hz)) or hz % control_hz:
            raise ValueError("Physics frequency must be a positive multiple of the control rate")
        self.size = size
        self.control_hz = control_hz
        self.device = device
        model, names, limits, units = _model(scene["model"], 1 / hz)
        self._joints = len(names)
        low = [-x for x in limits]
        high = list(limits)
        state = model.observe()
        self._keys = []
        for row in scene.get("actions", []):
            _fields(row, ["field", "low", "high", "unit"])
            field = row["field"]
            if not isinstance(field, str) or "." not in field:
                raise ValueError("Expected a dotted control name")
            key = model.key(*field.rsplit(".", 1))
            if key in self._keys or key not in model.action_keys or type(state[key]) is not float:
                raise ValueError("Expected unique continuous scalar controls")
            if (
                type(row["low"]) not in (float, int)
                or type(row["high"]) not in (float, int)
                or not row["low"] < row["high"]
                or not isinstance(row["unit"], str)
                or not row["unit"].strip()
            ):
                raise ValueError("Expected increasing bounds and a unit")
            if key.endswith(".opening") and not 0 <= row["low"] < row["high"] <= 1:
                raise ValueError("Invalid valve range")
            self._keys.append(key)
            names += (field,)
            low.append(float(row["low"]))
            high.append(float(row["high"]))
            units += (row["unit"],)
        if not names or not np.isfinite([low, high]).all():
            raise ValueError("Expected at least one bounded action")
        self.action_names, self.units = names, units
        self.low, self.high = tuple(low), tuple(high)
        self.world = WorldBatch(model, size, device=device)
        self.suite = SensorSuite(
            self.world, _channels(scene["sensors"]), stride=hz // control_hz, seed=seed
        )
        self._xp = self.world._xp
        self._low = self.world._array(np.array(low))
        self._high = self.world._array(np.array(high))
        fields = []
        for name, value in self.suite.observe().items():
            width = int(np.prod(value.shape[1:]))
            fields.extend([name] if width == 1 else [f"{name}.{i}" for i in range(width)])
        self.state_names = tuple(fields)
        self.goal = scene.get("goal")
        if "goal" in scene:
            _fields(self.goal, ["field", "target", "tolerance"])
            self._goal_index = self.state_names.index(self.goal["field"])
            if (
                self.goal["tolerance"] <= 0
                or not np.isfinite([self.goal["target"], self.goal["tolerance"]]).all()
            ):
                raise ValueError("Expected a finite target and positive tolerance")
        self._cameras = scene.get("cameras", {})
        if not isinstance(self._cameras, dict):
            raise ValueError("Expected named cameras")
        if device == "cuda" and capture:
            self.world.capture()

    @property
    def sample(self):
        return self.suite.sample

    @property
    def model_id(self):
        return self.world.model_id

    def camera(self, name, height, width, *, lighting="flat"):
        """Create a renderer. Call render(lane=index) between steps for synchronized frames."""
        return WorldCamera(
            self.world, Pinhole(width, height, lighting=lighting, **self._cameras[name])
        )

    def _state(self, values):
        return self._xp.concatenate([v.reshape(self.size, -1) for v in values.values()], 1)

    def observe(self):
        return self._state(self.suite.observe())

    def reset(self):
        return self._state(self.suite.reset())

    def step(self, actions):
        """Advance one control interval. Return sensor state, reward and optional success."""
        xp = self._xp
        if xp is not np and isinstance(actions, xp.Tensor):
            if actions.dtype == xp.bool or actions.is_complex():
                raise ValueError("Expected real numeric actions")
            a = actions.detach().to(device=self.world.device, dtype=xp.float64)
        else:
            a = np.asarray(actions)
            if a.dtype.kind not in "iuf":
                raise ValueError("Expected real numeric actions")
            a = self.world._array(a.astype(float, copy=False))
        if (
            tuple(a.shape) != (self.size, len(self.action_names))
            or not (xp.isfinite(a) & (a >= self._low) & (a <= self._high)).all()
        ):
            raise ValueError("Invalid action shape or values outside bounds")
        controls = {k: a[:, i] for i, k in enumerate(self._keys, self._joints)}
        if self._joints:
            controls["arm.effort"] = a[:, : self._joints]
        state = self._state(self.suite.step(controls))
        if self.goal is None:
            return state, xp.zeros_like(state[:, 0]), None
        error = abs(state[:, self._goal_index] - self.goal["target"])
        return state, -error, error <= self.goal["tolerance"]


_TASKS = files("robophysics").joinpath("tasks_data")
EXAMPLES = tuple(
    sorted(
        path.name[:-5]
        for path in _TASKS.iterdir()
        if path.is_file()
        and path.name.endswith(".json")
        and path.name.isascii()
        and path.name[:-5].isidentifier()
    )
)


def example(name):
    """Return an independent workbench task configuration shipped in the wheel."""
    if name not in EXAMPLES:
        raise ValueError("Expected one of " + ", ".join(EXAMPLES))
    return json.loads(_TASKS.joinpath(name + ".json").read_text(encoding="utf-8"))
