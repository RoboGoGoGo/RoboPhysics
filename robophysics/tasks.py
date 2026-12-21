"""Data-only task scenes shared by the workbench and batched scenario generation."""

import hashlib
import json
from importlib.resources import files
from xml.etree import ElementTree

import numpy as np

from . import assemblies, objects
from ._assets import world_model
from .actuation import JointMotor, SeriesMotor
from .bonded import BondedMaterial
from .camera import Pinhole
from .fill import make_station
from .mechanisms import DistanceClosure, PointClosure
from .mesh import TriangleMesh
from .rigid import LinkPairs, PadCompliance
from .scene import StaticScene
from .sensors import LoadCell, Pressure, Sensor, SensorSuite, Touch, Wrench
from .surfaces import ContactPair, SuctionCup, Surface, pair_key
from .urdf import load_urdf
from .world import JointDrive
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
        objects.mesh_body,
        objects.box,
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


def _import_robot(spec):
    if any(type(spec.get(k, False)) is not bool for k in ("exact_boxes", "approximate")):
        raise ValueError("Expected boolean collision options")
    xml = spec["urdf"]
    if not isinstance(xml, str) or "<!" in xml:
        raise ValueError("Expected inline URDF without XML declarations or entities")
    meshes = {}
    for name, entry in spec.get("meshes", {}).items():
        _fields(entry, ["vertices", "faces"], ["friction"])
        meshes[name] = TriangleMesh(**entry)
    try:
        robot = load_urdf(
            ElementTree.fromstring(xml),
            exact_boxes=spec.get("exact_boxes", False),
            approximate=spec.get("approximate", False),
            meshes=meshes,
            round_sides=spec.get("round_sides"),
            base_speed=spec.get("base_speed"),
        )
    except ElementTree.ParseError as exc:
        raise ValueError("Expected inline URDF XML") from exc
    return robot


def _model(model, dt):
    if not isinstance(model, dict):
        raise ValueError("Expected a model object")
    if model.get("type") == "station":
        _fields(model, ["type"], ["supply", "aperture", "charge", "probes"])
        world = make_station(dt=dt, **{k: v for k, v in model.items() if k != "type"})
        return world, ("arm.effort",), (0.6,), ("N m",)
    _fields(
        model,
        ["type"],
        [
            "objects",
            "robot",
            "team",
            "materials",
            "floor",
            "floor_friction",
            "iterations",
            "surfaces",
            "contact_pairs",
            "network",
            "continuous",
            "static_meshes",
            "terrain",
        ],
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
                build
                not in (
                    objects.ball,
                    objects.mesh_body,
                    objects.box,
                    objects.parallel_gripper,
                    objects.roller_conveyor,
                )
                or "friction" in params
            ):
                raise ValueError(
                    "Expected a single contact material on a ball, box, gripper or conveyor"
                )
            if entry["material"] not in materials:
                raise ValueError("Unknown contact material")
            params.update(materials[entry["material"]])
        parts[name] = build(**params)
    opts = {
        k: model[k] for k in ("floor", "floor_friction", "iterations", "continuous") if k in model
    }
    if "static_meshes" in model or "terrain" in model:
        from .terrain import heightfield, rough_ground, stairs

        shapes = []
        for _name, entry in _named(model.get("static_meshes", [])):
            _fields(entry, ["name", "vertices", "faces"], ["friction"])
            shapes.append(TriangleMesh(**entry))
        for name, entry in _named(model.get("terrain", [])):
            _fields(entry, ["name", "type", "params"])
            factory = {
                "heightfield": heightfield,
                "rough_ground": rough_ground,
                "stairs": stairs,
            }.get(entry["type"])
            if factory is None or not isinstance(entry["params"], dict):
                raise ValueError("Expected a terrain type and parameters")
            try:
                result = factory(name=name, **entry["params"])
            except TypeError as e:
                raise ValueError("Invalid terrain parameters") from e
            shapes.extend(result if factory is stairs else (result,))
        opts["scene"] = StaticScene(shapes)
    if "network" in model:
        _fields(
            model["network"],
            [
                "points",
                "bonds",
                "mass",
                "radius",
                "stiffness",
                "damping",
                "contact_stiffness",
                "contact_damping",
            ],
            ["friction", "yield_strain", "break_strain", "pinned", "particle_contacts"],
        )
        opts["material"] = BondedMaterial(**model["network"])
    if "surfaces" in model:
        if not isinstance(model["surfaces"], dict):
            raise ValueError("Expected contact sites mapped to surface properties")
        opts["surfaces"] = {}
        for target, entry in model["surfaces"].items():
            _fields(entry, ["friction"], ["stiffness", "damping", "kinetic", "transition"])
            opts["surfaces"][target] = Surface(**entry)
    if "contact_pairs" in model:
        if not isinstance(model["contact_pairs"], list):
            raise ValueError("Expected a list of contact pairs")
        table = opts.setdefault("surfaces", {})
        for entry in model["contact_pairs"]:
            _fields(
                entry,
                ["sites", "friction"],
                ["kinetic", "transition", "restitution", "threshold", "rolling", "spinning"],
            )
            sites = entry["sites"]
            if not isinstance(sites, list) or len(sites) != 2:
                raise ValueError("Expected a two-site list")
            key = pair_key(*sites)
            if key in table:
                raise ValueError("Duplicate contact pair")
            table[key] = ContactPair(**{k: v for k, v in entry.items() if k != "sites"})
    names, limits, units = (), (), ()
    if "team" in model:
        from .team import Mount, Team

        if "robot" in model:
            raise ValueError("Choose a robot or a team")
        spec = model["team"]
        _fields(spec, ["members"], ["drive", "collide", "closures", "pad_compliance", "cups"])
        members = {}
        for name, row in _named(spec["members"]):
            _fields(
                row,
                ["name", "urdf"],
                [
                    "q",
                    "v",
                    "position",
                    "rotation",
                    "self_pairs",
                    "exact_boxes",
                    "approximate",
                    "round_sides",
                    "meshes",
                    "base_speed",
                ],
            )
            members[name] = Mount(
                _import_robot(row),
                **{k: row[k] for k in ("position", "rotation", "q", "v", "self_pairs") if k in row},
            )
        team = Team(members, collide=spec.get("collide", True))
        robot = team.robot
        opts.update(team.world_options())
    elif "robot" in model:
        spec = model["robot"]
        _fields(
            spec,
            ["urdf"],
            [
                "q",
                "v",
                "exact_boxes",
                "approximate",
                "motor",
                "drive",
                "cups",
                "link_pairs",
                "round_sides",
                "meshes",
                "series_motor",
                "pad_compliance",
                "slip_speed",
                "base_speed",
                "base_rotation",
                "closures",
            ],
        )
        robot = _import_robot(spec)
    if "robot" in model or "team" in model:
        mobile = spec.get("base_speed") is not None
        active = np.flatnonzero(robot.effort > 0)
        if "drive" in spec and not np.isfinite(robot.limits[active]).all():
            raise ValueError("Position control requires bounded active joints")
        if "robot" in model:
            opts.update(robot.world_options(free_root=mobile), q=spec.get("q"), v=spec.get("v"))
        if "base_rotation" in spec:
            opts["base_rotation"] = spec["base_rotation"]
        if "pad_compliance" in spec:
            _fields(spec["pad_compliance"], ["stiffness", "damping"], ["patch_radius"])
            opts["pad_compliance"] = PadCompliance(**spec["pad_compliance"])
        if "slip_speed" in spec:
            opts["slip_speed"] = spec["slip_speed"]
        if "closures" in spec:
            constraints = list(robot.couplings)
            for link in spec["closures"]:
                _fields(link, ["first", "second", "a", "b"], ["length", "stabilization"])
                params = link.copy()
                for key in ("first", "second"):
                    if isinstance(params[key], str):
                        params[key] = robot.body_names.index(params[key])
                kind = DistanceClosure if "length" in link else PointClosure
                constraints.append(kind(**params))
            opts["constraints"] = constraints
        if "motor" in spec:
            _fields(
                spec["motor"],
                [],
                ["time_constant", "delay", "efficiency", "no_load_speed", "backlash"],
            )
            opts["motor"] = JointMotor(**spec["motor"])
        if "link_pairs" in spec:
            opts["link_pairs"] = LinkPairs(robot.spheres, spec["link_pairs"])
        if "series_motor" in spec:
            if "motor" in spec or "drive" in spec:
                raise ValueError("Choose one motor control mode")
            _fields(
                spec["series_motor"],
                [
                    "voltage_limit",
                    "resistance",
                    "inductance",
                    "constant",
                    "rotor_inertia",
                    "ratio",
                    "stiffness",
                    "damping",
                    "heat_capacity",
                    "cooling",
                ],
                ["ambient", "alpha", "rotor_drag", "current_limit", "derate_start", "shutdown"],
            )
            motor = SeriesMotor(**spec["series_motor"])
            opts["motor"] = motor
            ratings = motor.bind(dt, robot.effort.shape, None).voltage_limit
            names = tuple(f"arm.{robot.joint_names[i]}.voltage" for i in active)
            limits = tuple(float(ratings[i]) for i in active)
            units = ("V",) * len(active)
        elif "drive" in spec:
            _fields(spec["drive"], ["kp", "kd"])
            opts["joint_drive"] = JointDrive(**spec["drive"])
            names = tuple(f"arm.{robot.joint_names[i]}.target_q" for i in active)
            limits = tuple(float(robot.limits[i, 1]) for i in active)
            units = tuple("m" if robot.arm.slide[i] else "rad" for i in active)
        else:
            control = "command" if "motor" in spec else "effort"
            names = tuple(f"arm.{robot.joint_names[i]}.{control}" for i in active)
            limits = tuple(float(robot.effort[i]) for i in active)
            units = tuple("N" if robot.arm.slide[i] else "N m" for i in active)
        if "cups" in spec:
            cups = []
            for i, cup in enumerate(spec["cups"]):
                _fields(cup, ["probe", "axis", "radius"], ["tolerance", "max_pressure"])
                cups.append(SuctionCup(**cup))
                names += (f"arm.cup.{i}.vacuum",)
                limits += (cups[-1].max_pressure,)
                units += ("Pa",)
            opts["cups"] = cups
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

    def __init__(
        self,
        scene,
        size,
        *,
        control_hz,
        device="cpu",
        seed=0,
        capture=True,
        fused=False,
        dynamics=None,
    ):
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
        self._cups = len(model._cups)
        self._joints = len(names) - self._cups
        self._control = "arm.effort"
        low = [-x for x in limits]
        high = list(limits)
        if self._cups:
            low[self._joints :] = [0.0] * self._cups
        self._active = None
        if model._effort_limits is not None:
            active = np.flatnonzero(model._effort_limits > 0)
            if len(active) < len(model._effort_limits):
                self._active = active
            if model._drive is not None:
                self._control = "arm.target_q"
                low[: self._joints] = np.asarray(model._options["limits"])[active, 0].tolist()
            elif model._motor is not None:
                self._control = (
                    "arm.voltage" if "arm.voltage" in model.action_keys else "arm.command"
                )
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
        if dynamics is None:
            dynamics = {}
        _fields(dynamics, [], ["body_density", "link_density", "friction_scale", "stop_passes"])
        self.world = WorldBatch(model, size, device=device, fused=fused, **dynamics)
        if self._active is not None:
            self._active = self.world._array(self._active)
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

    def step(self, actions, *, contact_log=None):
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
        end = self._joints + self._cups
        controls = {k: a[:, i] for i, k in enumerate(self._keys, end)}
        if self._cups:
            controls["arm.vacuum"] = a[:, self._joints : end]
        if self._joints:
            command = a[:, : self._joints]
            if self._active is not None:
                full = xp.zeros_like(self.world._state[None, self._control])
                full[:, self._active] = command
                command = full
            controls[self._control] = command
        state = self._state(self.suite.step(controls, contact_log=contact_log))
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
    task = json.loads(_TASKS.joinpath(name + ".json").read_text(encoding="utf-8"))
    scene = task["kwargs"]["scene"]
    if scene["format"] == FORMAT:
        scene["model"] = world_model(name)
    return task
