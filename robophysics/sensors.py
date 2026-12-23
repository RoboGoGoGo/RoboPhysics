"""Timestamped sensor samples for single worlds and vectorized environments."""

import hashlib
import json
from dataclasses import asdict, dataclass
from math import erfc, sqrt

import numpy as np

from .fixture import Fixture
from .functional import Spring, Tank
from .hydraulic import _SPECIFIC_WEIGHT
from .rigid import Body
from .world import World, _encode
from .world_batch import WorldBatch


@dataclass(frozen=True)
class Wrench:
    """Contact force and moment about a fixed world point, in N and N m."""

    target: str
    origin: tuple = (0.0, 0.0, 0.0)

    def __post_init__(self):
        p = np.asarray(self.origin, dtype=float)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError("Expected finite three-vector origin")
        object.__setattr__(self, "origin", tuple(p))


@dataclass(frozen=True)
class Touch:
    """Total compressive normal force in N, or mean pressure over area in m²."""

    target: str
    area: float | None = None

    def __post_init__(self):
        if self.area is not None and not 0 < self.area < np.inf:
            raise ValueError("Expected positive contact area")


@dataclass(frozen=True)
class Pressure:
    """Bottom gauge pressure in Pa, including applied pressure and water head."""

    tank: str


@dataclass(frozen=True)
class LoadCell:
    """Tared spring displacement on a downward slide, expressed as load in N."""

    spring: str


def thermal_fraction(initial, readings, elapsed, *, depth, diffusivity, min_signal=0.1):
    """Estimate object effusivity as a fraction of combined probe and object effusivity.

    Two identical probes with different initial temperatures (K) touch
    separate patches of the same initially uniform object. Supply a pair
    of readings or an array ending in pairs, measured after elapsed seconds
    at the same depth (m). Diffusivity is the probe's in m²/s. Assume ideal
    contact and semi-infinite bodies. Return None for too little contrast.
    """
    start = np.asarray(initial, dtype=float)
    measured = np.asarray(readings, dtype=float)
    if (
        start.shape != (2,)
        or measured.shape[-1:] != (2,)
        or not np.all((start >= 0) & (start < np.inf))
        or not np.all((measured >= 0) & (measured < np.inf))
        or not 0 <= depth < np.inf
        or not 0 < diffusivity < np.inf
        or not 0 <= elapsed < np.inf
        or not 0 < min_signal < np.inf
    ):
        raise ValueError("Expected paired absolute temperatures and valid probe parameters")
    if not elapsed:
        return None
    contrast = start[0] - start[1]
    factor = contrast * erfc(depth / (2 * sqrt(diffusivity) * sqrt(elapsed)))
    if abs(factor) < min_signal:
        return None
    # Subtracting the drops eliminates the unknown initial object temperature.
    return (contrast - (measured[..., 0] - measured[..., 1])) / factor


def mass_from_motion(
    forces, dt, rise, *, tare_mass=0.0, tare_rise=0.0, gravity=9.81, min_travel=0.005
):
    """Estimate kg from interval mean support forces (N) and vertical motion (m).

    Start at rest. Subtract the weight of the empty platform from each
    reading. Both rises are signed changes of center-of-mass height since
    reset. The payload mass must stay constant. Gravity and the measured
    support must account for all vertical external forces. Return None
    until the payload departs sufficiently from free fall.
    """
    f = np.asarray(forces, dtype=float)
    if (
        f.ndim != 1
        or not len(f)
        or not np.isfinite(f).all()
        or not np.isfinite([dt, rise, tare_mass, tare_rise, gravity, min_travel]).all()
        or min(dt, gravity, min_travel) <= 0
        or tare_mass < 0
    ):
        raise ValueError("Expected finite measurements and positive time, gravity and threshold")
    duration = dt * len(f)
    travel = rise + 0.5 * gravity * duration * duration
    if travel < min_travel:
        return None
    # Integrate the vertical momentum balance twice. Each interval's
    # force impulse acts for the remaining time from its midpoint.
    weights = np.arange(len(f), 0, -1) - 0.5
    moment = (weights @ f) * dt * dt
    estimate = (moment - tare_mass * tare_rise) / travel
    if not np.isfinite(estimate) or not np.isfinite(travel):
        raise FloatingPointError("Non-finite mass estimate")
    return float(estimate)


@dataclass(frozen=True)
class Sensor:
    """Linear calibration, white noise, quantization, saturation and sample delay."""

    source: str | Wrench | Touch | Pressure | LoadCell
    gain: float = 1.0
    bias: float = 0.0
    noise: float = 0.0
    resolution: float = 0.0
    limits: tuple | None = None
    delay: int = 0

    def __post_init__(self):
        if not (
            np.isfinite([self.gain, self.bias]).all()
            and 0 <= self.noise < np.inf
            and 0 <= self.resolution < np.inf
            and type(self.delay) is int
            and self.delay >= 0
        ):
            raise ValueError("Invalid sensor calibration or delay")
        if self.limits is not None:
            lo, hi = self.limits
            if not -np.inf < lo < hi < np.inf:
                raise ValueError("Invalid output range")
            object.__setattr__(self, "limits", (lo, hi))


def _impacts(env):
    for row in _wrench_impacts(env):
        yield row[:-1]


def _wrench_impacts(env):
    """Normalize signs so each record reports the impulse on the first site."""
    batch = isinstance(env, WorldBatch)
    model = env._world if batch else env
    if model._network is not None:

        def field(key):
            return env._state[None, key] if batch else model._extra[key]

        p = field("material.contact_point")
        n = field("material.contact_normal")
        impulses = field("material.contact_impulse")
        ground = field("material.floor_impulse")
        up = ground[..., 0, :] * 0
        up[..., 2] = 1.0
        for j in range(p.shape[-2]):
            for i in range(len(model._spheres)):
                impulse = impulses[..., i, j, :]
                if batch or np.any(impulse):
                    yield (
                        f"node.{j}",
                        f"probe.{i}",
                        p[..., j, :],
                        n[..., i, j, :],
                        impulse,
                        0.0,
                        None,
                    )
            if np.isfinite(model._options.get("floor", -np.inf)) and (batch or np.any(ground[j])):
                yield f"node.{j}", "floor", p[..., j, :], up, ground[..., j, :], 0.0, None
    for hit in env.contacts:
        if isinstance(env, WorldBatch):
            a, b = hit.receiver, hit.other
            if b.startswith("fixture."):
                b = b.rsplit(".", 1)[0]
            spin = 0.0 if hit.spin_impulse is None else hit.spin_impulse
        elif hit.other_fixture is not None:
            # Moving-pair rows use J_other - J_fixture.
            a, b = f"fixture.{hit.other_fixture}", f"fixture.{hit.fixture}"
            spin = hit.spin_impulse
        else:
            a = f"body.{hit.body}" if hit.body is not None else f"probe.{hit.sphere}"
            if hit.fixture is not None:
                b = f"fixture.{hit.fixture}"
            elif hit.fixed is not None:
                b = f"fixed.{hit.fixed}"
            elif hit.other is not None:
                b = f"body.{hit.other}"
            elif hit.other_sphere is not None:
                b = f"probe.{hit.other_sphere}"
            elif hit.sphere is not None and hit.body is not None:
                b = f"probe.{hit.sphere}"
            else:
                b = "floor"
            spin = hit.spin_impulse
        yield a, b, hit.point, hit.normal, hit.impulse, spin, hit.rolling_impulse


def contact_events(env, *, probe_names=None, lane=None):
    """Return JSON-ready impacts from the last tick, with impulse on the receiver."""
    batch = isinstance(env, WorldBatch)
    if batch:
        if type(lane) is not int or not 0 <= lane < env.size:
            raise ValueError("Select one valid batch lane")
        model = env._world
        time = float(env.time[lane])
    elif isinstance(env, World) and lane is None:
        model, time = env, env.time
    else:
        raise ValueError("Expected a World or one WorldBatch lane")
    labels = {key: name for name, key in model.aliases.items()}
    scene = model._options.get("scene")
    if scene is not None:
        for i, part in enumerate(scene.shapes):
            if getattr(part, "name", ""):
                labels[f"fixed.{i}"] = part.name
    if probe_names is not None:
        if len(probe_names) != len(model._spheres):
            raise ValueError("Expected one name per robot probe")
        for i, name in enumerate(probe_names):
            if name is not None:
                labels[f"probe.{i}"] = str(name)
    events = []
    for index, (a, b, point, normal, impulse, spin, roll) in enumerate(_wrench_impacts(env)):
        if batch:
            if not np.isscalar(spin):
                spin = env._host(spin[lane])
            if roll is not None:
                roll = env._host(roll[lane])
            impulse = env._host(impulse[lane])
            if not impulse.any():
                continue
            point, normal = env._host(point[lane]), env._host(normal[lane])
        event_time = time
        if "max_impacts" in model._options:
            offset = (
                float(env._host(env._contact.records[index].time_offset[lane]))
                if batch
                else model.contacts[index].time_offset
            )
            event_time = time - model.dt + offset
        events.append(
            {
                "time_s": event_time,
                "receiver": a,
                "receiver_name": labels.get(a, a),
                "other": b,
                "other_name": labels.get(b, b),
                "point_m": point.tolist(),
                "normal": normal.tolist(),
                "impulse_Ns": impulse.tolist(),
                "spin_impulse_Nms": float(spin),
                **({"rolling_impulse_Nms": roll.tolist()} if roll is not None else {}),
            }
        )
    return events


def _contact_reader(env, model, source):
    target = model.aliases.get(source.target, source.target)
    scene = model._options.get("scene")
    allowed = {name for name, part in model._objects.items() if isinstance(part, (Fixture, Body))}
    if model._network is not None:
        allowed.update(f"node.{i}" for i in range(len(model._network.spec.points)))
    allowed.update(f"probe.{i}" for i in range(len(model._spheres)))
    if scene is not None:
        allowed.update(f"fixed.{i}" for i in range(len(scene.shapes)))
    if np.isfinite(model._options.get("floor", -np.inf)):
        allowed.add("floor")
    if target not in allowed:
        raise ValueError(f"Unknown contact target {target}")
    batched = isinstance(env, WorldBatch)
    xp = env._xp if batched else np
    shape = (env.size,) if batched else ()
    if isinstance(source, Wrench):
        origin = np.asarray(source.origin)
        if batched:
            origin = env._array(origin)
        shape = (*shape, 6)
    zero = np.zeros(shape)
    if batched:
        zero = env._array(zero)

    def read(state, contacts):
        value = zero
        for a, b, p, n, impulse, spin, roll in contacts:
            if target not in (a, b):
                continue
            if isinstance(source, Touch):
                value = value + xp.maximum((impulse * n).sum(-1), zero) / (source.area or 1.0)
            else:
                moment = (
                    xp.linalg.cross(p - origin, impulse)
                    if xp is not np
                    else np.cross(p - origin, impulse)
                )
                if not np.isscalar(spin):
                    moment = moment + n * spin[..., None]
                elif spin:
                    moment = moment + n * spin
                if roll is not None:
                    moment = moment + roll
                wrench = xp.concatenate((impulse, moment), -1)
                value = value + wrench if target == a else value - wrench
        return value / env.dt

    return read


def _reader(env, model, source):
    if isinstance(source, str):
        name, _, field = source.rpartition(".")
        key = model.key(name, field) if name else source
        if key not in model._fields and key not in model._extra:
            raise KeyError(key)
        return lambda state, contacts: state[key]
    if isinstance(source, (Wrench, Touch)):
        return _contact_reader(env, model, source)
    if isinstance(source, Pressure):
        name = model.aliases.get(source.tank, source.tank)
        tank = model._objects.get(name)
        if not isinstance(tank, Tank):
            raise ValueError("Pressure needs a tank")
        return lambda state, contacts: (
            state[name + ".pressure"] + _SPECIFIC_WEIGHT * state[name + ".volume"] / tank.area
        )
    if isinstance(source, LoadCell):
        name = model.aliases.get(source.spring, source.spring)
        spring = model._objects.get(name)
        if (
            not isinstance(spring, Spring)
            or spring.joint.pivot is not None
            or spring.stiffness <= 0
        ):
            raise ValueError("Load cell needs a sliding spring")
        gravity = (
            model._arm.gravity
            if model._arm is not None
            else model._options.get("gravity", (0, 0, -9.81))
        )
        projected = float(spring.joint.axis @ gravity)
        if projected <= 0:
            raise ValueError("Expected a slide along gravity")
        position = model._names[spring.joint] + ".q"
        tare = projected * spring.joint.mass
        return lambda state, contacts: (
            spring.stiffness * (state[position] - state[name + ".rest"]) - tare
        )
    raise ValueError("Unsupported sensor source")


def _copy(value):
    return value.clone() if hasattr(value, "clone") else value.copy()


class SensorSuite:
    """Step one environment at a fixed sample interval. Readings are held between samples."""

    def __init__(self, env, channels, *, stride=1, seed=0):
        if (
            not isinstance(env, (World, WorldBatch))
            or not channels
            or type(stride) is not int
            or stride < 1
            or type(seed) is not int
            or seed < 0
        ):
            raise ValueError(
                "Expected an environment, channels, positive stride and nonnegative seed"
            )
        self.env = env
        self._stride = stride
        self._seed = seed
        self._xp = env._xp if isinstance(env, WorldBatch) else np
        model = env._world if isinstance(env, WorldBatch) else env
        self._sensors = {}
        self._read = {}
        self._streams = {}
        for name, channel in channels.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Expected a nonempty sensor name")
            sensor = channel if isinstance(channel, Sensor) else Sensor(channel)
            self._sensors[name] = sensor
            self._read[name] = _reader(env, model, sensor.source)
            self._streams[name] = int.from_bytes(
                hashlib.sha256(name.encode()).digest()[:8], "little"
            )
        self._contact = any(isinstance(s.source, (Wrench, Touch)) for s in self._sensors.values())
        config = {k: (type(s.source).__name__, asdict(s)) for k, s in self._sensors.items()}
        spec = _encode((env.model_id, stride, seed, config, getattr(env, "size", None)))
        self._id = hashlib.sha256(
            json.dumps(spec, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        self._start(env.observe())

    @property
    def period(self):
        return self.env.dt * self._stride

    @property
    def sample(self):
        return self._sample

    def _measure(self, state, index):
        xp = self._xp
        contacts = list(_wrench_impacts(self.env)) if self._contact else ()
        values = {}
        for name, s in self._sensors.items():
            raw = self._read[name](state, contacts)
            value = np.asarray(raw, dtype=float) if xp is np else raw.double()
            value = value * float(s.gain) + float(s.bias)
            if s.noise:
                # A counter per named stream keeps existing channels unchanged
                # when another sensor is added, reordered or omitted.
                rng = np.random.default_rng([self._seed, self._streams[name], index])
                noise = rng.normal(0, s.noise, tuple(value.shape))
                if xp is not np:
                    noise = self.env._array(noise)
                value = value + noise
            if s.resolution:
                value = xp.round(value / s.resolution) * s.resolution
            if s.limits is not None:
                value = value.clip(*s.limits)
            values[name] = np.asarray(value) if xp is np else value
        return values

    def _start(self, state):
        self._sample = 0
        first = self._measure(state, 0)
        self._queues = {k: [value] * (1 + self._sensors[k].delay) for k, value in first.items()}

    def observe(self):
        """Read detached arrays without advancing the simulation or the noise stream."""
        return {name: _copy(queue[0]) for name, queue in self._queues.items()}

    def reset(self):
        self._start(self.env.reset())
        return self.observe()

    def step(self, actions=None, *, contact_log=None):
        if contact_log is None:
            state = self.env.step(actions, steps=self._stride)
        elif isinstance(self.env, WorldBatch):
            state = self.env.step(actions, steps=self._stride, contact_log=contact_log)
        else:
            raise ValueError("Interval contact logs require a WorldBatch")
        values = self._measure(state, self._sample + 1)
        for name, value in values.items():
            queue = self._queues[name]
            queue.pop(0)
            queue.append(value)
        self._sample += 1
        return self.observe()

    def state_dict(self):
        return {
            "format": "robophysics.sensors/1",
            "id": self._id,
            "sample": self._sample,
            "world": self.env.state_dict(),
            "history": {name: [v.tolist() for v in queue] for name, queue in self._queues.items()},
        }

    def restore(self, snapshot):
        """Restore delayed readings and physical state, including contact samples."""
        if (
            not isinstance(snapshot, dict)
            or snapshot.keys() != {"format", "id", "sample", "world", "history"}
            or snapshot["format"] != "robophysics.sensors/1"
            or snapshot["id"] != self._id
            or type(snapshot["sample"]) is not int
            or snapshot["sample"] < 0
            or not isinstance(snapshot["history"], dict)
            or snapshot["history"].keys() != self._queues.keys()
        ):
            raise ValueError("Incompatible sensor checkpoint")
        queues = {}
        for name, queue in self._queues.items():
            raw = np.asarray(snapshot["history"][name])
            if (
                raw.shape != (len(queue), *queue[0].shape)
                or raw.dtype.kind not in "fiu"
                or not np.isfinite(raw).all()
            ):
                raise ValueError(f"Invalid sensor history for {name}")
            data = raw.astype(float)
            if self._xp is not np:
                data = self.env._array(data)
            queues[name] = [data[i] for i in range(len(queue))]
        self.env.restore(snapshot["world"])
        self._sample = snapshot["sample"]
        self._queues = queues
        return self.observe()
