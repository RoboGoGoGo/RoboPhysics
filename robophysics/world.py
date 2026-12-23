"""Fixed-step environments and portable, model-bound simulation checkpoints."""

import hashlib
import json
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import partial

import numpy as np

from .actuation import JointMotor, SeriesMotor
from .arm import _array
from .bonded import BondedMaterial, scalar_probes
from .fixture import Fixture
from .functional import (
    Battery,
    Burner,
    Circuit,
    Conductor,
    Fan,
    HeatPump,
    Latch,
    Machine,
    Motor,
    Pump,
    Resistor,
    Rheostat,
    Rotor,
    Spring,
    Switch,
    Tank,
    ThermalMass,
    Trigger,
    Valve,
    Vent,
)
from .mechanisms import JointCoupling, advance_root, mounted_arm, validate
from .rigid import Body, Impact
from .surfaces import ContactPair, SuctionCup, Surface, pair_key

# Exact types keep new stateful component classes from silently losing state.
_BRANCH = "current voltage heat_w"
_FIELDS = {
    Fixture: "q v effort",
    Body: "position rotation velocity angular_momentum",
    Trigger: "active",
    Spring: "rest",
    Latch: "locked engaged",
    Circuit: "",
    Battery: "charge current terminal_voltage heat_w",
    Resistor: _BRANCH,
    Fan: "flow",
    Rotor: "",
    Burner: "fuel watts",
    Rheostat: _BRANCH + " ohms",
    Motor: _BRANCH + " effort",
    Switch: _BRANCH + " closed",
    ThermalMass: "temperature power",
    Conductor: "watts",
    HeatPump: "watts",
    Vent: "",
    Tank: "volume temperature pressure spilled",
    Valve: "opening flow",
    Pump: "pressure power torque",
}
_CONTROLS = {
    Fixture: "effort",
    Spring: "rest",
    Latch: "locked",
    ThermalMass: "power",
    Tank: "pressure",
    Valve: "opening",
}
_FLAGS = {"closed", "locked", "engaged", "active"}
_VERSION = "robophysics.world/1"


def _encode(value):
    if isinstance(value, np.ndarray):
        return [value.dtype.str, value.shape, hashlib.sha256(value.tobytes()).hexdigest()]
    if isinstance(value, np.generic):
        return _encode(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return {"float": str(value)}
    if isinstance(value, (tuple, list)):
        return [_encode(x) for x in value]
    if isinstance(value, dict):
        return {k: _encode(v) for k, v in value.items()}
    if hasattr(value, "__dict__"):
        return [type(value).__name__, _encode(vars(value))]
    return value


def _check(key, value, shape=(), flag=False):
    x = np.asarray(value)
    if x.shape != shape or x.dtype.kind not in ("b" if flag else "fiu") or not np.isfinite(x).all():
        raise ValueError(f"Invalid shape, type or nonfinite value for {key}")
    if shape:
        return x.astype(float, copy=True)
    return bool(x) if flag else float(x)


@dataclass(frozen=True)
class JointDrive:
    """Per-joint proportional and derivative gains in joint order."""

    kp: np.ndarray
    kd: np.ndarray

    def _bind(self, shape):
        kp = _check("kp", self.kp, shape)
        kd = _check("kd", self.kd, shape)
        if (kp < 0).any() or (kd < 0).any():
            raise ValueError("Expected nonnegative joint gains")
        return JointDrive(kp, kd)

    def _effort(self, xp, cap, q, v, target_q, target_v, feedforward):
        command = feedforward + self.kp * (target_q - q) + self.kd * (target_v - v)
        return xp.maximum(-cap, xp.minimum(cap, command))


class World:
    """Advance a machine, rigid bodies, an arm and deformable materials together.

    Supply named Sheet and SoftBody objects in materials, optional Stitch
    attachments in stitches, and one particle Liquid in liquid. A World
    copies its inputs. The mesh and liquid paths run on the CPU.

    Observations use stable type.index.field names. Actions persist until
    changed. Use state_dict/restore for JSON-compatible exact continuation
    in a separately constructed world with the same physical model.
    """

    def __init__(
        self,
        machine=None,
        *,
        dt,
        bodies=(),
        arm=None,
        q=None,
        v=None,
        spheres=(),
        effort_limits=None,
        joint_drive=None,
        motor=None,
        free_root=False,
        base_rotation=None,
        material=None,
        materials=None,
        stitches=(),
        material_contacts=(),
        surface_tools=(),
        liquid=None,
        tank_origin=None,
        cups=(),
        aliases=None,
        warm_start=False,
        **options,
    ):
        if not 0 < dt < np.inf:
            raise ValueError("Expected positive finite timestep")
        machine = Machine() if machine is None else machine
        bodies, spheres = tuple(bodies), tuple(spheres)
        if not isinstance(machine, Machine) or not all(type(b) is Body for b in bodies):
            raise ValueError("Expected a machine and rigid bodies")
        if machine.time or len(set(bodies)) != len(bodies):
            raise ValueError("Use a fresh machine and distinct rigid bodies")
        allowed = {"floor", "floor_friction", "iterations", "scene", "fixture_contacts"}
        allowed.update(("surfaces", "continuous", "max_impacts"))
        if type(options.get("continuous", False)) is not bool:
            raise ValueError("Expected boolean continuous option")
        if "surfaces" in options:
            scene = options.get("scene")
            sites = {"floor"}
            for kind, group in (
                ("probe", spheres),
                ("body", bodies),
                ("fixture", machine.fixtures),
                ("fixed", () if scene is None else scene.shapes),
            ):
                sites.update(f"{kind}.{i}" for i in range(len(group)))
            if not isinstance(options["surfaces"], dict):
                raise ValueError("Expected a surface table")
            for key, value in options["surfaces"].items():
                if key in sites and isinstance(value, Surface):
                    continue
                pair = key.split("|") if isinstance(key, str) else []
                if (
                    len(pair) != 2
                    or not set(pair) <= sites
                    or key != pair_key(*pair)
                    or not isinstance(value, ContactPair)
                ):
                    raise ValueError("Expected Surface entries or ContactPair for known sites")
                if value.resistance and not (
                    pair[0].startswith("body.")
                    and (pair[1] == "floor" or pair[1].startswith("fixed."))
                    and bodies[int(pair[0].split(".")[1])].radius is not None
                ):
                    raise ValueError("Rolling and spinning require a sphere on a fixed surface")
        self._cups = tuple(cups)
        if any(
            not isinstance(c, SuctionCup)
            or c.probe >= len(spheres)
            or spheres[c.probe].radius is None
            for c in self._cups
        ) or len({c.probe for c in self._cups}) != len(self._cups):
            raise ValueError("Each cup requires a distinct spherical probe")
        self._pressure_limits = np.array([c.max_pressure for c in self._cups], float)
        if motor is not None and (
            not isinstance(motor, (JointMotor, SeriesMotor)) or effort_limits is None
        ):
            raise ValueError("A motor requires joint effort limits")
        if joint_drive is not None and (
            not isinstance(joint_drive, JointDrive) or effort_limits is None
        ):
            raise ValueError("A JointDrive requires joint effort limits")
        if arm is None:
            if q is not None or v is not None or spheres or effort_limits is not None:
                raise ValueError("Robot state, effort limits and probes require an arm")
            allowed.add("gravity")
        else:
            allowed.update(
                (
                    "speed_limits",
                    "limits",
                    "frictionloss",
                    "slip_speed",
                    "pad_compliance",
                    "link_pairs",
                    "constraints",
                )
            )
        if arm is not None and "constraints" in options:
            options["constraints"] = tuple(options["constraints"])
            validate(arm, options["constraints"])
        if options.keys() - allowed:
            raise ValueError(f"Unsupported world options: {options.keys() - allowed}")
        if materials is None:
            materials = {}
        if not isinstance(materials, dict):
            raise ValueError("Expected a mapping of named materials")
        self._surface_tools = deepcopy(tuple(surface_tools))
        if self._surface_tools:
            from .mesh import TriangleMesh

            if (
                arm is None
                or not materials
                or any(
                    not isinstance(pair, (tuple, list))
                    or len(pair) != 2
                    or not isinstance(pair[0], (int, np.integer))
                    or not 0 <= pair[0] < len(arm.mass)
                    or not isinstance(pair[1], TriangleMesh)
                    for pair in self._surface_tools
                )
            ):
                raise ValueError(
                    "Surface tools require (link index, TriangleMesh) pairs, an arm and deformable surfaces"
                )
        stitches = tuple(stitches)
        material_contacts = tuple(material_contacts)
        continuum = bool(materials) or liquid is not None
        if type(warm_start) is not bool or (
            warm_start
            and (
                "max_impacts" in options
                or continuum
                or material is not None
                or not (bodies or spheres or machine.fixtures)
            )
        ):
            raise ValueError("warm_start requires iterative rigid contact")
        self._warm_start = warm_start
        self._cache = (1, ())
        if "max_impacts" in options:
            from . import _impact_events

            if arm is not None or machine.fixtures or continuum or material is not None:
                raise ValueError(
                    "Impact events require free spheres without coupled mechanisms or materials"
                )
            _impact_events.validate(
                bodies, options.get("scene"), options.get("surfaces", {}), options["max_impacts"]
            )
        if options and not (arm is not None or bodies or machine.fixtures or continuum):
            raise ValueError("Rigid options require a rigid system")
        if type(free_root) is not bool or (base_rotation is not None and not free_root):
            raise ValueError("A base rotation requires a free root")
        self._free_root = free_root
        if free_root:
            if (
                arm is None
                or len(arm.mass) < 7
                or not np.array_equal(arm.joint[1:7], np.arange(6))
                or not np.array_equal(arm.parent[1:7], np.arange(6))
                or not np.array_equal(arm.slide[:6], [True] * 3 + [False] * 3)
                or not np.array_equal(arm.axis[:6], np.vstack((np.eye(3), np.eye(3)[::-1])))
                or np.any(arm.offset[1:7])
                or np.any(arm.rotation[1:7] != np.eye(3))
                or np.any(arm.mass[1:7])
                or np.any(arm.armature[:6])
                or any(
                    isinstance(c, JointCoupling) and min(c.driver, c.follower) < 6
                    for c in options.get("constraints", ())
                )
            ):
                raise ValueError("Expected mobile URDF root coordinates")
        self._dt = float(dt)
        self._machine, self._bodies, self._arm, self._spheres, self._options, names = deepcopy(
            (machine, bodies, arm, spheres, options, {} if aliases is None else aliases)
        )
        self._names = {}
        self._objects = {}
        self._fields = {}
        self._extra = {}
        self._effort_limits = None
        self._drive = None
        self._motor = None
        self._actions = set()
        self._counts = Counter()
        self._config = {}
        roots = [
            self._register(p)
            for p in (*self._machine.fixtures, *self._bodies, *self._machine.parts)
        ]
        if arm is not None:
            shape = (len(arm.armature),)
            if effort_limits is not None:
                cap = _check("effort_limits", effort_limits, shape)
                if not np.isfinite(cap).all() or (cap < 0).any():
                    raise ValueError("Expected finite nonnegative joint effort limits")
                self._effort_limits = cap
            if "speed_limits" in options:
                speed = _array(options["speed_limits"], shape)
                if (speed <= 0).any():
                    raise ValueError("Expected positive joint speed limits")
                self._options["speed_limits"] = speed.copy()
            self._extra["arm.q"] = np.zeros(shape) if q is None else _array(q, shape).copy()
            self._extra["arm.v"] = np.zeros(shape) if v is None else _array(v, shape).copy()
            self._extra["arm.effort"] = np.zeros(shape)
            if joint_drive is None:
                if motor is None:
                    self._actions.add("arm.effort")
                elif isinstance(motor, SeriesMotor):
                    self._actions.add("arm.voltage")
                    self._extra["arm.voltage"] = np.zeros(shape)
                else:
                    self._actions.add("arm.command")
                    self._extra["arm.command"] = np.zeros(shape)
            else:
                self._drive = joint_drive._bind(shape)
                self._extra["arm.target_q"] = self._extra["arm.q"].copy()
                self._extra["arm.target_v"] = np.zeros(shape)
                self._extra["arm.feedforward"] = np.zeros(shape)
                self._actions.update(("arm.target_q", "arm.target_v", "arm.feedforward"))
            if motor is not None:
                self._motor = motor.bind(self.dt, shape, self._drive)
                if isinstance(motor, SeriesMotor):
                    self._extra["arm.current"] = np.zeros(shape)
                    if self._motor.current_limit is not None:
                        self._extra["arm.available_current"] = self._motor.current_limit.copy()
                        self._extra["arm.copper_energy"] = np.zeros(shape)
                    self._extra["arm.rotor_q"] = self._motor.ratio * self._extra["arm.q"]
                    self._extra["arm.rotor_v"] = self._motor.ratio * self._extra["arm.v"]
                    self._extra["arm.winding_temperature"] = self._motor.ambient.copy()
                else:
                    self._extra["arm.motor_effort"] = np.zeros(shape)
                if self._drive is not None:
                    self._extra["arm.gear_q"] = self._extra["arm.q"].copy()
                if isinstance(motor, JointMotor) and motor.delay:
                    self._extra["arm.pending"] = np.zeros((motor.delay, *shape))
        if bodies:
            for key in ("forces", "torques"):
                self._extra[key] = np.zeros((len(bodies), 3))
                self._actions.add(key)
        model = (_VERSION, self.dt, roots, self._config, self._machine.gears, arm, spheres, options)
        self._continuum = None
        if continuum or stitches or material_contacts or tank_origin is not None:
            from ._continuum import Continuum

            self._continuum = Continuum(
                self, materials, liquid, tank_origin, stitches, material_contacts
            )
            model = (*model, "continuum", self._continuum.config)
        self._network = None
        if material is not None:
            if (
                not isinstance(material, BondedMaterial)
                or (not spheres and not continuum)
                or any(s.radius is None for s in spheres)
                or bodies
                or machine.fixtures
                or options.get("scene") is not None
            ):
                raise ValueError(
                    "Use a bonded network with spherical probes or continuum materials and optional floor"
                )
            self._network, initial = deepcopy(material).bind(self.dt, self._spheres)
            if not spheres:
                for key in (
                    "material.pad_force",
                    "material.contact_normal",
                    "material.contact_impulse",
                ):
                    del initial[key]
            self._extra.update(initial)
            if self._continuum is not None:
                self._continuum.bind_nodes(self)
            self._actions.add("material.force")
            model = (*model, self._network)
        if self._free_root:
            model = (*model, "free_root")
            self._extra["arm.base_rotation"] = (
                np.eye(3) if base_rotation is None else _array(base_rotation, (3, 3)).copy()
            )
        if self._motor is not None:
            model = (*model, self._motor)
        if self._cups:
            model = (*model, self._cups)
            self._extra["arm.vacuum"] = np.zeros(len(self._cups))
            self._actions.add("arm.vacuum")
        if self._effort_limits is not None:
            model = (*model, {"effort_limits": self._effort_limits})
        if self._drive is not None:
            model = (*model, self._drive)
        self._aliases = {}
        for alias, obj in names.items():
            if (
                not isinstance(alias, str)
                or not all(s.isidentifier() for s in alias.split("."))
                or alias == "arm"
                or obj not in self._names
            ):
                raise ValueError(f"Expected a named component in the world: {alias!r}")
            self._aliases[alias] = self._names[obj]
        if self._aliases:
            model = (*model, self._aliases)
        if warm_start:
            model = (*model, "warm_start")
        blob = json.dumps(_encode(model), sort_keys=True, allow_nan=False)
        self._model = hashlib.sha256(blob.encode()).hexdigest()
        self._tick = 0
        self.contacts = ()
        self._last_advance = (None, 0, None)
        self._initial = self.state_dict()
        self._validate(self._initial["state"], geometry=True)
        self._machine._prepare(self.dt)

    def _register(self, obj):
        if type(obj) not in _FIELDS:
            raise ValueError(f"Unsupported world component {type(obj).__name__}")
        if obj in self._names:
            return self._names[obj]
        kind = type(obj).__name__.lower()
        name = f"{kind}.{self._counts[kind]}"
        self._counts[kind] += 1
        self._names[obj] = name
        self._objects[name] = obj
        dynamic = _FIELDS[type(obj)].split()
        for field in dynamic:
            key = f"{name}.{field}"
            self._fields[key] = (obj, field)
            if field == _CONTROLS.get(type(obj)) or (
                isinstance(obj, Switch) and field == "closed" and obj.trigger is None
            ):
                self._actions.add(key)

        def reference(value):
            if type(value) in _FIELDS:
                return {"ref": self._register(value)}
            if isinstance(value, tuple):
                return [reference(x) for x in value]
            return value

        self._config[name] = {k: reference(v) for k, v in vars(obj).items() if k not in dynamic}
        return name

    @property
    def dt(self):
        return self._dt

    @property
    def time(self):
        return self._tick * self.dt

    @property
    def model_id(self):
        return self._model

    @property
    def action_keys(self):
        return tuple(sorted(self._actions))

    @property
    def aliases(self):
        """Object paths mapped to the underlying component identifiers."""
        return self._aliases.copy()

    def key(self, name, field):
        """Resolve a named component and field to an observation or action key."""
        key = f"{self._aliases.get(name, name)}.{field}"
        if key not in self._fields and key not in self._extra:
            raise KeyError(key)
        return key

    def observe(self):
        """Return detached arrays and scalars, including persistent controls."""
        state = {key: value.copy() for key, value in self._extra.items()}
        for key, (obj, field) in self._fields.items():
            value = getattr(obj, field)
            if isinstance(value, np.ndarray):
                value = value.copy()
            else:
                value = bool(value) if field in _FLAGS else float(value)
            state[key] = value
        return state

    def state_dict(self):
        state = {
            k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in self.observe().items()
        }
        checkpoint = {
            "format": _VERSION,
            "model": self.model_id,
            "tick": self._tick,
            "state": state,
        }
        if self._warm_start:
            count, hits = self._cache
            sites = self._site_counts()
            checkpoint["warm_start"] = {
                "substeps": count,
                "contacts": [
                    {
                        **{k: None if getattr(h, k) is None else int(getattr(h, k)) for k in sites},
                        **{k: getattr(h, k).tolist() for k in ("point", "normal", "impulse")},
                    }
                    for h in hits
                ],
            }
        return checkpoint

    def _site_counts(self):
        scene = self._options.get("scene")
        return {
            "sphere": len(self._spheres),
            "other_sphere": len(self._spheres),
            "body": len(self._bodies),
            "other": len(self._bodies),
            "fixed": len(scene.shapes) if scene is not None else 0,
            "fixture": len(self._machine.fixtures),
            "other_fixture": len(self._machine.fixtures),
        }

    def _read_cache(self, data):
        if (
            not isinstance(data, dict)
            or data.keys() != {"substeps", "contacts"}
            or type(data["substeps"]) is not int
            or data["substeps"] < 1
            or not isinstance(data["contacts"], list)
        ):
            raise ValueError("Invalid warm start checkpoint")
        hits = []
        counts = self._site_counts()
        vectors = ("point", "normal", "impulse")
        for item in data["contacts"]:
            if not isinstance(item, dict) or item.keys() != counts.keys() | set(vectors):
                raise ValueError("Invalid cached contact")
            sites = {k: item[k] for k in counts}
            for key, index in sites.items():
                if index is not None and (type(index) is not int or not 0 <= index < counts[key]):
                    raise ValueError("Invalid cached contact site")
            h = Impact(**sites, **{k: _check(k, item[k], (3,)) for k in vectors})
            if abs(h.normal @ h.normal - 1) > 1e-8 or not h.normal @ h.impulse > 0:
                raise ValueError("Invalid cached contact normal or impulse")
            hits.append(h)
        return data["substeps"], tuple(hits)

    def _validated_field(self, key, value):
        if key in self._extra:
            value = _check(key, value, self._extra[key].shape)
            if key == "arm.copper_energy" and (value < 0).any():
                raise ValueError("Negative accumulated winding loss")
            if (
                key == "arm.available_current"
                and ((value < 0) | (value > self._motor.current_limit)).any()
            ):
                raise ValueError("Invalid current budget")
            if (
                key == "arm.current"
                and self._motor.current_limit is not None
                and (abs(value) > self._motor.current_limit).any()
            ):
                raise ValueError("Current limit exceeded")
            if key == "arm.voltage" and (abs(value) > self._motor.voltage_limit).any():
                raise ValueError("Motor voltage limit exceeded")
            if key == "arm.winding_temperature" and (value < self._motor.ambient).any():
                raise ValueError("Winding temperature below ambient")
            if key == "arm.vacuum" and ((value < 0) | (value > self._pressure_limits)).any():
                raise ValueError("Vacuum pressure outside rating")
            if (
                key
                in (
                    "arm.effort",
                    "arm.command",
                    "arm.motor_effort",
                    "arm.pending",
                    "arm.feedforward",
                )
                and self._effort_limits is not None
            ):
                if (abs(value) > self._effort_limits).any():
                    raise ValueError("Joint effort limit exceeded")
            return value
        obj, field = self._fields[key]
        shape = np.shape(getattr(obj, field))
        value = _check(key, value, shape, field in _FLAGS)
        if field == "rotation" and (
            not np.allclose(value.T @ value, np.eye(3), atol=1e-8, rtol=0)
            or np.linalg.det(value) < 0
        ):
            raise ValueError("Invalid orientation")
        if (
            field == "q"
            and not obj.limits[0] <= value <= obj.limits[1]
            or field in ("charge", "volume", "fuel")
            and not 0 <= value <= obj.capacity
            or field in ("spilled", "temperature", "heat_w", "ohms")
            and value < 0
            or field == "opening"
            and not 0 <= value <= 1
        ):
            raise ValueError(f"Out of range: {key}")
        return value

    def _advance_nodes(self, gravity, dt, probes):
        state = {k: v[None] for k, v in self._extra.items() if k.startswith("material.")}
        reaction, fields = self._network.advance(
            np,
            state,
            np.asarray(gravity),
            dt,
            self._options.get("floor", -np.inf) if self._continuum is None else -np.inf,
            probes,
        )
        self._extra.update({k: v[0] for k, v in fields.items()})
        return reaction

    def _coupled_effort(self, mass, bias, origins, rotations, *, dt):
        reaction = self._advance_nodes(
            self._arm.gravity, dt, scalar_probes(self, origins, rotations)
        )
        base = (
            self._root_effort(mass, bias, origins, rotations)
            if self._free_root
            else self._extra["arm.effort"]
        )
        return base + reaction[0]

    def _root_effort(self, mass, bias, origins, rotations):
        # Cancel the moving Euler axes' acceleration at the chart origin.
        # Rates now integrate body angular velocity throughout the step.
        z, y, x = self._extra["arm.v"][3:6]
        return self._extra["arm.effort"] + mass[:, 3:6] @ np.array([-y * x, z * x, -z * y])

    def _validate(self, state, *, geometry=False):
        if not isinstance(state, dict) or state.keys() != self._fields.keys() | self._extra.keys():
            raise ValueError("Unexpected state fields")
        values = {key: self._validated_field(key, value) for key, value in state.items()}
        if self._continuum is not None:
            self._continuum.validate(values, geometry=geometry)
        if self._network is not None:
            if (
                np.any(values["material.rest_length"] <= 0)
                or np.any(values["material.loss"] < 0)
                or np.any(~np.isin(values["material.intact"], [0, 1]))
            ):
                raise ValueError("Invalid bond history")
        if self._free_root:
            frame = values["arm.base_rotation"]
            if (
                np.any(values["arm.q"][3:6])
                or not np.allclose(frame.T @ frame, np.eye(3), atol=1e-8, rtol=0)
                or np.linalg.det(frame) < 0
            ):
                raise ValueError("Invalid free root frame or nonzero tangent angles")
        speed = self._options.get("speed_limits")
        if speed is not None and np.any(abs(values["arm.v"]) > speed + 1e-9):
            raise ValueError("Arm state outside joint speed limits")
        if self._options.get("limits") is not None:
            q = values["arm.q"]
            bounds = np.asarray(self._options["limits"])
            if (
                bounds.shape != (len(q), 2)
                or not np.all(bounds[:, 0] <= q + 1e-9)
                or not np.all(bounds[:, 1] >= q - 1e-9)
            ):
                raise ValueError("Arm state outside joint limits")
        for constraint in self._options.get("constraints", ()):
            if isinstance(constraint, JointCoupling):
                q = values["arm.q"]
                row = constraint.row(len(q))
                if abs(row @ q - constraint.offset) > 1e-8 or abs(row @ values["arm.v"]) > 2e-6:
                    raise ValueError("Robot joint coupling out of phase")
        for gear in self._machine.gears:
            if max(gear.driver, gear.driven) >= len(self._machine.fixtures):
                raise ValueError("Unknown gear endpoint")
            a = values[f"fixture.{gear.driver}.q"]
            b = values[f"fixture.{gear.driven}.q"]
            if abs(b - gear.ratio * a - gear.offset) > 1e-9:
                raise ValueError("Invalid gear phase")
        return values

    def _apply(self, values):
        for key, value in values.items():
            if key in self._extra:
                self._extra[key] = value
            else:
                obj, field = self._fields[key]
                setattr(obj, field, value)

    def _rewind(self, values, tick, contacts=()):
        self._apply(values)
        self._tick = tick
        self._machine.time = self.time
        self.contacts = contacts

    def _check_checkpoint(self, checkpoint):
        if (
            not isinstance(checkpoint, dict)
            or checkpoint.keys() != self._initial.keys()
            or checkpoint["format"] != _VERSION
            or checkpoint["model"] != self.model_id
            or type(checkpoint["tick"]) is not int
            or not 0 <= checkpoint["tick"] < 2**53
        ):
            raise ValueError("Invalid checkpoint format, model or tick")
        return self._validate(checkpoint["state"], geometry=True)

    def restore(self, checkpoint):
        """Validate the entire snapshot before replacing live simulation state."""
        state = self._check_checkpoint(checkpoint)
        if self._warm_start:
            self._cache = self._read_cache(checkpoint["warm_start"])
        self._rewind(state, checkpoint["tick"])
        self._last_advance = (None, 0, None)
        return self.observe()

    def reset(self):
        return self.restore(self._initial)

    def apply_impulse(self, link, point, impulse):
        """Apply a world-space point impulse (N s) to a robot link between ticks.

        Uses the full mass matrix. Contacts and stops react on the next step.
        The point is local to the link. The instantaneous velocity change
        respects joint couplings and the current linearized loop closures.
        """
        from .arm import dynamics
        from .contact import point_jacobian

        arm = self._arm
        if arm is None or type(link) is not int or not 0 < link < len(arm.mass):
            raise ValueError("Expected a movable robot link")
        if self._free_root:
            arm = mounted_arm(arm, self._extra["arm.base_rotation"])
        v = self._extra["arm.v"]
        mass, _, origins, rotations = dynamics(arm, self._extra["arm.q"], v)
        pos = origins[link] + rotations[link] @ _array(point, (3,))
        J = point_jacobian(arm, origins, rotations, link, pos)
        if not np.any(J):
            raise ValueError("Cannot push a fixed link")
        load = J.T @ _array(impulse, (3,))
        constraints = self._options.get("constraints")
        if constraints:
            from types import SimpleNamespace

            from .mechanisms import equations, project_constraints

            tree = SimpleNamespace(origins=origins, rotations=rotations)
            rows, _ = equations(arm, constraints, tree, self._extra["arm.q"], self.dt)
            inverse = np.linalg.inv(mass)
            delta = inverse @ load
            # Position stabilization belongs to the next integration step.
            # A point impulse changes only the allowed velocity components.
            project_constraints(np, inverse, delta, ((row, 0.0) for row in rows))
            if np.any(abs(rows @ delta) > 1e-6):
                raise FloatingPointError("Unresolved impulse on a constrained robot")
            new = v + delta
        else:
            new = v + np.linalg.solve(mass, load)
        self._validate({**self.observe(), "arm.v": new})
        self._extra["arm.v"] = new
        self._last_advance = (None, 0, None)
        self.contacts = ()
        self._cache = (1, ())
        return self.observe()

    def step(self, actions=None, *, steps=1):
        """Apply controls and advance atomically. Contacts describe the final step."""
        return self._advance(actions, steps, 1, None)

    def diagnostics(
        self,
        *,
        max_penetration=1e-4,
        max_constraint_error=1e-6,
        max_energy_error=None,
        max_contact_error=None,
    ):
        """Measure current geometry and energy change over the last accepted call.

        Set a limit to None to omit that check. Stability is unknown when a
        requested quantity is unavailable. External work contributes to drift.
        """
        from .diagnostics import limits, measure

        bounds = limits(max_penetration, max_constraint_error, max_energy_error, max_contact_error)
        return measure(self, self.observe(), *self._last_advance, bounds)

    def step_adaptive(
        self,
        actions=None,
        *,
        max_substeps=64,
        max_travel=None,
        max_penetration=None,
        max_constraint_error=None,
        max_energy_error=None,
        max_contact_error=None,
        max_iterations=None,
    ):
        """Advance one control tick. Return the observation and accepted subdivision count."""
        from .diagnostics import limits
        from .liquid import TimestepError

        if (
            type(max_substeps) is not int
            or max_substeps < 1
            or (max_travel is not None and not 0 < max_travel < np.inf)
        ):
            raise ValueError("Expected positive step budget and travel limit")
        bounds = limits(max_penetration, max_constraint_error, max_energy_error, max_contact_error)
        if max_iterations is not None:
            minimum = self._options.get("iterations", 32 if self._arm is not None else 64)
            if (
                type(max_iterations) is not int
                or max_iterations < minimum
                or max_contact_error is None
            ):
                raise ValueError(
                    "Provide max_contact_error and an iteration budget at least as large as iterations"
                )
            if self._continuum is not None:
                raise ValueError("Coupled continuum steps require a fixed iteration count")
        count = 1
        while True:
            try:
                return self._advance(actions, 1, count, max_travel, bounds, max_iterations), count
            except (TimestepError, FloatingPointError):
                if count >= max_substeps:
                    raise
                count = min(2 * count, max_substeps)

    def _tracked_points(self):
        from .arm import dynamics

        points = []
        if self._continuum is not None:
            points.extend(s.model.x for s in self._continuum.surfaces.values())
            if self._continuum.liquid is not None:
                points.append(self._continuum.liquid.x + self._continuum.origin)
        if self._network is not None:
            points.append(self._extra["material.position"])

        def track(center, rotation, shape):
            points.append(center)
            if shape.radius is None:
                # Track all corners, including motion due to rotation.
                from .rigid import _CORNERS

                points.append(center + (_CORNERS * shape.half) @ rotation.T)

        for b in self._bodies:
            track(b.position, b.rotation, b)
        for f in self._machine.fixtures:
            for part in f.shapes():
                track(part.position, part.rotation, part)
        if self._spheres or self._surface_tools:
            arm = (
                mounted_arm(self._arm, self._extra["arm.base_rotation"])
                if self._free_root
                else self._arm
            )
            _, _, origins, rotations = dynamics(arm, self._extra["arm.q"], self._extra["arm.v"])
            for link, mesh in self._surface_tools:
                points.append(origins[link] + mesh.vertices @ rotations[link].T)
            for s in self._spheres:
                r = rotations[s.body]
                track(
                    origins[s.body] + r @ s.center, r if s.radius is not None else r @ s.rotation, s
                )
        return np.vstack(points) if points else np.empty((0, 3))

    def _advance(
        self, actions, steps, substeps, max_travel, bounds_check=None, max_iterations=None
    ):
        from .diagnostics import _SolverStats, has_energy, measure

        dt = self.dt / substeps
        actions = {} if actions is None else actions
        if (
            type(steps) is not int
            or steps < 1
            or not isinstance(actions, dict)
            or actions.keys() - self._actions
            or self._tick + steps >= 2**53
        ):
            raise ValueError("Invalid step count or action keys")
        changes = {k: self._validated_field(k, v) for k, v in actions.items()}
        before = self.observe()
        tick, contacts = self._tick, self.contacts
        try:
            self._apply(changes)
            opts = self._options.copy()
            if self._continuum is not None:
                opts.update(
                    _continuum=self._continuum,
                    liquid=self._continuum.liquid,
                    tank_origin=self._continuum.origin,
                )
            stats = None
            if "max_impacts" not in opts and (
                self._arm is not None
                or self._bodies
                or self._machine.fixtures
                or self._continuum is not None
            ):
                stats = _SolverStats((bounds_check or {}).get("contact_error"), max_iterations)
                if self._warm_start:
                    count, history = self._cache
                    stats.history = history if count == substeps else ()
                opts["_solver_stats"] = stats
            events = None
            if "max_impacts" in opts:
                opts["_travel_limit"] = max_travel
                events = []
            speed = opts.pop("speed_limits", None)
            if self._cups:
                opts["suction"] = tuple(zip(self._cups, self._extra["arm.vacuum"], strict=True))
            if self._bodies:
                opts.update(forces=self._extra["forces"], torques=self._extra["torques"])
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                tracked = self._tracked_points() if max_travel is not None else None
                pins = []
                if substeps > 1 and self._continuum is not None:
                    for surface in self._continuum.surfaces.values():
                        m = surface.model
                        if m.pinned.any():
                            pins.append((m, m.x.copy(), m.targets.copy()))
                for i in range(steps * substeps):
                    for m, start, goal in pins:
                        m.targets[:] = (
                            goal
                            if i + 1 == substeps
                            else start + (goal - start) * ((i + 1) / substeps)
                        )
                    if self._arm is None:
                        if self._network is not None:
                            self._advance_nodes(opts.get("gravity", (0, 0, -9.81)), dt, ())
                        hits = self._machine.step(dt, bodies=self._bodies, **opts)
                    else:
                        if self._motor is not None and i % substeps == 0:
                            self._motor.advance(np, self._extra, self._drive, self._effort_limits)
                        elif self._drive is not None and self._motor is None:
                            self._extra["arm.effort"] = self._drive._effort(
                                np,
                                self._effort_limits,
                                self._extra["arm.q"],
                                self._extra["arm.v"],
                                self._extra["arm.target_q"],
                                self._extra["arm.target_v"],
                                self._extra["arm.feedforward"],
                            )
                        if speed is not None:
                            pos = self._extra["arm.q"]
                            lo, hi = pos - speed * dt, pos + speed * dt
                            if self._options.get("limits") is not None:
                                bounds = np.asarray(self._options["limits"])
                                lo = np.maximum(lo, bounds[:, 0])
                                hi = np.minimum(hi, bounds[:, 1])
                            opts["limits"] = np.column_stack((lo, hi))
                        arm = self._arm
                        effort = self._extra["arm.effort"]
                        if self._free_root:
                            arm = mounted_arm(arm, self._extra["arm.base_rotation"])
                            effort = self._root_effort
                        if self._network is not None and not self._spheres:
                            self._advance_nodes(arm.gravity, dt, ())
                        elif self._network is not None:
                            effort = partial(self._coupled_effort, dt=dt)
                        q, v, hits = self._machine.step_scene(
                            arm,
                            self._extra["arm.q"],
                            self._extra["arm.v"],
                            effort,
                            dt,
                            self._bodies,
                            self._spheres,
                            **opts,
                        )
                        if self._free_root:
                            q[3:6] = 0
                            self._extra["arm.base_rotation"] = advance_root(
                                np, np.eye(3), self._extra["arm.base_rotation"], v, dt
                            )
                        self._extra.update({"arm.q": q, "arm.v": v})
                    if events is not None:
                        if i % substeps == 0:
                            events.clear()
                        events.extend(
                            replace(h, time_offset=h.time_offset + (i % substeps) * dt)
                            for h in hits
                        )
                    if tracked is not None:
                        end = self._tracked_points()
                        if (np.linalg.norm(end - tracked, axis=1) > max_travel).any():
                            raise FloatingPointError("Motion exceeds max_travel")
                        tracked = end
                    if (i + 1) % substeps == 0:
                        self._tick += 1
            self.contacts = tuple(hits if events is None else events)
            result = self.observe()
            self._validate(result)
            count = steps * substeps
            if bounds_check:
                report = measure(self, result, before, count, stats, bounds_check)
                for key in bounds_check:
                    if getattr(report, key) is None:
                        raise ValueError(f"Diagnostic unavailable for this world: {key}")
                if report.violations:
                    raise FloatingPointError(
                        "Adaptive limits exceeded: " + ", ".join(report.violations)
                    )
            if self._warm_start:
                # Publish only an accepted attempt. Public Impact arrays are mutable.
                history = tuple(
                    replace(
                        h, point=h.point.copy(), normal=h.normal.copy(), impulse=h.impulse.copy()
                    )
                    for h in stats.history
                )
                self._cache = substeps, history
            self._last_advance = (before if has_energy(self) else None, count, stats)
            return result
        except Exception:
            self._rewind(before, tick, contacts)
            raise
