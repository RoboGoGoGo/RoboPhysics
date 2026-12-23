"""Independent vectorized functional worlds on NumPy or CUDA tensors."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from ._batch_contact import Contact, ContactBudget, Contacts
from .fixture import Fixture, _gear_groups
from .functional import (
    Burner,
    Circuit,
    Conductor,
    Fan,
    HeatPump,
    Latch,
    Motor,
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
from .hydraulic import _DENSITY, _SPECIFIC_WEIGHT
from .world import _VERSION, JointDrive, World


def _paths(circuit):
    """Split independent series strings in parallel across a common battery."""
    paths = []
    left = list(circuit.branches)
    used = set()
    while left:
        first = next((b for b in left if "+" in (b.a, b.b)), None)
        if first is None:
            raise ValueError("Batch circuits require independent series paths across the supply")
        path = []
        branch = first
        node = "+"
        while True:
            sign = 1 if node == branch.a else -1
            path.append((branch, sign))
            left.remove(branch)
            node = branch.b if sign == 1 else branch.a
            if node == "-":
                break
            successors = [b for b in left if node in (b.a, b.b)]
            if node == "+" or node in used or len(successors) != 1:
                raise ValueError("Batch circuits require disjoint series paths")
            used.add(node)
            branch = successors[0]
        if sum(isinstance(b, Switch) for b, _ in path) > 1:
            raise ValueError("Batch circuits support one switch per series path")
        paths.append((path, sum(b.resistance for b, _ in path)))
    return paths


def _heat_matrix(nodes, links, dt):
    """Precompute the implicit thermal response for constant conductances."""
    ids = {m: i for i, m in enumerate(nodes)}
    rates = np.array([m.capacity / dt for m in nodes])
    system = np.diag(rates)
    bath = np.zeros(len(nodes))
    for link in links:
        i, k = ids[link.a], link.conductance
        system[i, i] += k
        if isinstance(link.b, ThermalMass):
            j = ids[link.b]
            system[j, j] += k
            system[i, j] -= k
            system[j, i] -= k
        else:
            bath[i] += k * link.b
    if np.any(system.diagonal() > 1e4 * rates):
        raise ValueError("Use scalar World for stiff thermal links")
    return np.linalg.inv(system), rates, bath


@dataclass(frozen=True)
class BatchDiagnostics:
    """Shared pass count and per-world projected contact errors in m/s."""

    solver_iterations: int
    contact_error: object
    warm_starts: object = None
    contact_islands: object = None
    contact_count: object = None
    contact_row_updates: object = None


class BatchFailure(FloatingPointError):
    """Rejected transaction with all invalid lane indices, including those omitted in the message."""

    def __init__(self, message, lanes):
        super().__init__(message)
        self.lanes = tuple(map(int, lanes))


class WorldBatch:
    """Batch of worlds sharing topology with independent controls and state.

    Arrays and tensors have a leading world dimension. CUDA state stays on device.
    A failed multi-step call rolls back the entire batch.
    """

    def __init__(
        self,
        world,
        size,
        *,
        device="cpu",
        fused=False,
        body_density=None,
        link_density=None,
        friction_scale=None,
        stop_passes=0,
        contact_capacity=None,
    ):
        if type(stop_passes) is not int or stop_passes < 0:
            raise ValueError("Expected nonnegative extra stop passes")
        self._stop_passes = stop_passes
        if type(fused) is not bool or (fused and str(device) == "cpu"):
            raise ValueError("Fused contact requires CUDA")
        self._fused = fused
        if not isinstance(world, World) or type(size) is not int or size < 1:
            raise ValueError("Expected World and positive batch size")
        if contact_capacity is not None and (
            type(contact_capacity) is not int
            or contact_capacity < 1
            or world._arm is None
            or str(device) == "cpu"
        ):
            raise ValueError(
                "contact_capacity requires CUDA, an articulated robot and a positive integer"
            )
        self._contact_capacity = contact_capacity
        if world._warm_start and not (world._bodies or world._arm is not None):
            raise ValueError("Batch contact history requires bodies or a robot")
        if world._continuum is not None:
            raise ValueError("Sheets, soft solids and particle liquids require scalar World")
        if world._options.keys() - {
            "gravity",
            "floor",
            "floor_friction",
            "iterations",
            "limits",
            "speed_limits",
            "link_pairs",
            "constraints",
            "surfaces",
            "continuous",
            "max_impacts",
            "pad_compliance",
            "frictionloss",
            "slip_speed",
            "scene",
        }:
            raise ValueError("Unsupported contact options for WorldBatch")
        self._world = world
        self.size = size
        self.dt = world.dt
        self.action_keys = world.action_keys
        self.model_id = world.model_id
        self._graph = None
        self._xp = np
        self.device = "cpu"
        if str(device) != "cpu":
            import torch

            if torch.device(device).type != "cuda" or not torch.cuda.is_available():
                raise ValueError("Expected cpu or an available CUDA device")
            self._xp = torch
            self.device = torch.empty(0, device=device).device
        # Bind checkpoints to the actual physical model, independently of lane order.
        tables = []

        def scales(name, data, width):
            if data is None:
                tables.append(np.broadcast_to(1.0, (size, width)))
                return None
            a = np.asarray(data, dtype=np.float64)
            if a.shape == (size,):
                a = np.broadcast_to(a[:, None], (size, width))
            if (
                not width
                or a.shape != (size, width)
                or not np.isfinite(a).all()
                or (a < 0).any()
                or (name != "friction_scale" and (a == 0).any())
            ):
                raise ValueError(
                    f"Invalid {name}, expected one scale per lane or a ({size}, {width}) table"
                )
            tables.append(a)
            return self._array(a.copy())

        self._body_density = scales("body_density", body_density, len(world._bodies))
        self._link_density = scales(
            "link_density", link_density, 0 if world._arm is None else len(world._arm.mass) - 1
        )
        self._friction_scale = scales("friction_scale", friction_scale, 1)
        self.lane_ids = (world.model_id,) * size
        if any(v is not None for v in (body_density, link_density, friction_scale)):
            packed = np.concatenate(tables, axis=1).astype("<f8")
            base = world.model_id.encode()
            self.lane_ids = tuple(
                world.model_id if np.all(row == 1) else sha256(base + row.tobytes()).hexdigest()
                for row in packed
            )
            self.model_id = sha256(base + packed.tobytes()).hexdigest()
        initial = world.state_dict()
        self._effort_limits = (
            None if world._effort_limits is None else self._array(world._effort_limits)
        )
        self._pressure_limits = self._array(world._pressure_limits)
        self._motor = None if world._motor is None else world._motor.on_device(self._array)
        self._drive = None
        if world._drive is not None:
            self._drive = JointDrive(self._array(world._drive.kp), self._array(world._drive.kd))
        self._initial = initial
        self._ticks = np.full(size, initial["tick"], dtype=np.int64)
        self._keys = world._fields.copy()
        self._keys.update({key: (None, key) for key in world._extra})
        if not self._keys:
            raise ValueError("Expected at least one functional component")
        self._state = {
            slot: self._array(
                np.broadcast_to(initial["state"][k], (size, *np.shape(initial["state"][k]))).copy()
            )
            for k, slot in self._keys.items()
        }
        self._arm_state = {
            key: self._state[None, key] for key in world._extra if key.startswith("arm.")
        }
        self._zero = self._array(np.zeros(size))
        self._pose_identity = self._array(np.eye(4))
        self._bad = self._array(np.zeros(size, dtype=bool))
        self._by_type = {}
        for obj in world._objects.values():
            self._by_type.setdefault(type(obj), []).append(obj)
        self._vents = {}
        for vent in (*self._parts(Vent), *self._parts(Fan)):
            if any(
                isinstance(link.b, ThermalMass) and vent.node in (link.a, link.b)
                for link in self._parts(Conductor)
            ):
                raise ValueError("Use scalar World for interconnected vented thermal nodes")
            self._vents.setdefault(vent.node, []).append(vent)
        self._circuits = [(c.battery, _paths(c)) for c in self._parts(Circuit)]
        self._thermal = _heat_matrix(self._parts(ThermalMass), self._parts(Conductor), self.dt)
        gravity = np.asarray(world._options.get("gravity", (0, 0, -9.81)), dtype=float)
        if world._arm is not None:
            gravity = world._arm.gravity
        if gravity.shape != (3,) or not np.isfinite(gravity).all():
            raise ValueError("Expected finite gravity vector")
        fixtures = world._machine.fixtures
        self._groups = [
            [(fixtures[i], float(r)) for i, r in zip(ids, ratios, strict=True)]
            for ids, ratios in _gear_groups(fixtures, world._machine.gears)
        ]
        connected = {f for group in self._groups for f, _ in group}
        self._groups.extend([(f, 1.0)] for f in fixtures if f not in connected)
        self._gravity = {}
        for f in self._parts(Fixture):
            if f.pivot is None:
                self._gravity[f] = float(f.axis @ gravity)
            else:
                lever = f.com - f.pivot
                cross = np.cross(f.axis, lever)
                self._gravity[f] = (
                    float(cross @ gravity),
                    float(np.cross(f.axis, cross) @ gravity),
                )

        self._has_contacts = False
        self._contact = (
            Contacts(self, gravity) if (world._arm is not None or world._bodies) else None
        )

    @property
    def contacts(self):
        """Detached candidate records. Nonzero impulses identify active lanes."""
        if self._contact is None or not self._has_contacts:
            return ()
        return tuple(
            Contact(
                r.receiver,
                r.other,
                self._copy(r.point),
                self._copy(r.normal),
                self._copy(r.impulse),
                None if r.spin_impulse is None else self._copy(r.spin_impulse),
                None if r.rolling_impulse is None else self._copy(r.rolling_impulse),
                None if r.time_offset is None else self._copy(r.time_offset),
            )
            for r in self._contact.records
        )

    def _clear_contacts(self, selection):
        if isinstance(selection, slice):
            self._has_contacts = False
        if self._contact_capacity is not None:
            self._contact.packed.fields[selection] = 0.0
        elif self._contact is not None:
            for record in self._contact.records:
                if record.time_offset is not None:
                    record.time_offset[selection] = 0.0
                if record.spin_impulse is not None:
                    record.spin_impulse[selection] = 0.0
                if record.rolling_impulse is not None:
                    record.rolling_impulse[selection] = 0.0
                for field in (record.point, record.normal, record.impulse):
                    field[selection] = 0.0

    def _parts(self, cls):
        return self._by_type.get(cls, ())

    def _array(self, value):
        if self._xp is np:
            return value.copy()
        return self._xp.as_tensor(value, device=self.device).clone()

    def _copy(self, x):
        return x.copy() if self._xp is np else x.clone()

    def _host(self, x):
        return x if self._xp is np else x.cpu().numpy()

    @property
    def time(self):
        return self._ticks * self.dt

    @property
    def aliases(self):
        return self._world.aliases

    def key(self, name, field):
        return self._world.key(name, field)

    def observe(self):
        return {k: self._copy(self._state[slot]) for k, slot in self._keys.items()}

    def poses(self, *, links=False):
        """World transforms [lanes,4,4] in collision-site frames, on the simulation device.

        Free bodies and probes use their collision centres and principal axes.
        Spheres inherit the parent link orientation. Optional link.N keys use
        body indices in the arm (including link.0, the reference frame).
        """
        from ._batch_arm import mv, rotation

        s = self._contact
        result = {}
        if s is None:
            return result

        def emit(name, pos, rot):
            mat = self._zero[:, None, None] + self._pose_identity
            mat[:, :3, :3] = rot
            mat[:, :3, 3] = pos
            mat[:, 3, 3] = 1.0
            result[name] = mat

        for i, b in enumerate(self._world._bodies):
            emit(f"body.{i}", self._state[b, "position"], self._state[b, "rotation"])
        if s.arm is None:
            return result
        q = self._arm_state["arm.q"]
        origins = [s.zero3]
        frames = [s.identity + self._zero[:, None, None]]
        a = s.arm
        for i in range(1, len(a.mass)):
            p, j = a.parent[i], a.joint[i]
            parent = frames[p]
            pos = origins[p] + mv(parent, s.offset[i])
            rot = parent @ (
                self._arm_state["arm.base_rotation"]
                if i == 4 and self._world._free_root
                else s.rot[i]
            )
            if j >= 0:
                if a.slide[j]:
                    pos = pos + mv(rot, s.axis[j]) * q[:, j : j + 1]
                else:
                    rot = rot @ rotation(self._xp, s.identity, s.axis[j], q[:, j])
            origins.append(pos)
            frames.append(rot)
        if links:
            for i, (pos, rot) in enumerate(zip(origins, frames, strict=True)):
                emit(f"link.{i}", pos, rot)
        for i, (probe, offset, _, local) in enumerate(s.probes):
            rot = frames[probe.body]
            emit(
                f"probe.{i}",
                origins[probe.body] + mv(rot, offset),
                rot if local is None else rot @ local,
            )
        return result

    def state_dict(self):
        """Return one portable World checkpoint per lane, in input order."""
        fields = {k: self._host(self._state[slot]).tolist() for k, slot in self._keys.items()}
        snapshots = [
            {
                "format": _VERSION,
                "model": self.lane_ids[i],
                "tick": int(tick),
                "state": {k: values[i] for k, values in fields.items()},
            }
            for i, tick in enumerate(self._ticks)
        ]

        if self._world._warm_start:
            self._contact.history.encode(snapshots)
        return snapshots

    def restore(self, snapshots):
        if not isinstance(snapshots, (list, tuple)) or len(snapshots) != self.size:
            raise ValueError("Expected one checkpoint per world")
        checked = []
        for snapshot, expected in zip(snapshots, self.lane_ids, strict=True):
            if not isinstance(snapshot, dict) or snapshot.get("model") != expected:
                raise ValueError("Checkpoint model does not match lane dynamics")
            checked.append(
                self._world._check_checkpoint({**snapshot, "model": self._world.model_id})
            )
        changes = {
            slot: self._array(np.array([state[k] for state in checked]))
            for k, slot in self._keys.items()
        }
        if self._world._warm_start:
            changes[None, "_contact_history"] = self._contact.history.decode(snapshots)
        for slot, value in changes.items():
            self._state[slot][:] = value
        self._ticks[:] = [s["tick"] for s in snapshots]
        self._clear_contacts(slice(None))
        return self.observe()

    def reset(self, indices=None):
        selection = slice(None)
        if indices is not None:
            index = np.asarray(indices)
            if (
                index.ndim != 1
                or index.dtype.kind not in "iu"
                or (index < 0).any()
                or (index >= self.size).any()
            ):
                raise ValueError("Expected valid world indices")
            selection = index.astype(np.int64)
        if self._world._warm_start:
            history = self._contact.history
            history.values[selection] = history.initial[0]
        self._ticks[selection] = self._initial["tick"]
        for k, slot in self._keys.items():
            value = self._initial["state"][k]
            if isinstance(value, list):
                value = self._array(np.asarray(value, dtype=float))
            self._state[slot][selection] = value
        self._clear_contacts(selection)
        return self.observe()

    def _action(self, key, value, *, sequence=False):
        xp = self._xp
        flag = isinstance(self._initial["state"][key], bool)
        if xp is not np and isinstance(value, xp.Tensor):
            if (value.dtype == xp.bool) != flag or value.is_complex():
                raise ValueError(f"Invalid action type for {key}")
            x = value.detach().to(device=self.device, dtype=xp.bool if flag else xp.float64)
        else:
            v = np.asarray(value)
            if v.dtype.kind not in ("b" if flag else "iuf"):
                raise ValueError(f"Invalid action type for {key}")
            x = self._array(v.astype(bool if flag else float))
        shape = tuple(self._state[self._keys[key]].shape)
        valid = (
            (x.ndim > 0 and len(x) > 0 and tuple(x.shape[1:]) == shape)
            if sequence
            else tuple(x.shape) in (shape[1:], shape)
        )
        if not valid or not xp.isfinite(x).all():
            raise ValueError(f"Invalid action shape or value for {key}")
        if key.endswith(".opening") and ((x < 0) | (x > 1)).any():
            raise ValueError("Expected valve opening in [0,1]")
        if key == "arm.voltage" and (abs(x) > self._motor.voltage_limit).any():
            raise ValueError("Motor voltage limit exceeded")
        if key == "arm.vacuum" and ((x < 0) | (x > self._pressure_limits)).any():
            raise ValueError("Vacuum pressure outside rating")
        if (
            key in ("arm.effort", "arm.command", "arm.feedforward")
            and self._effort_limits is not None
        ):
            if (abs(x) > self._effort_limits).any():
                raise ValueError("Joint effort limit exceeded")
        return x

    def capture(self):
        """Record one CUDA step for repeated replay without advancing state."""
        xp = self._xp
        if xp is np:
            raise ValueError("CUDA capture requires a CUDA batch")
        with xp.cuda.device(self.device):
            stream = xp.cuda.Stream()
            stream.wait_stream(xp.cuda.current_stream())
            with xp.cuda.stream(stream):
                backup = [x.clone() for x in self._state.values()]
                previous = self._save_contacts()
                self._advance()
                self._restore_contacts(previous)
                for x, old in zip(self._state.values(), backup, strict=True):
                    x.copy_(old)
                self._bad.zero_()
            xp.cuda.current_stream().wait_stream(stream)
            graph = xp.cuda.CUDAGraph()
            with xp.cuda.graph(graph, stream=stream):
                self._advance()
            self._graph = graph

    def _save_contacts(self):
        if self._contact_capacity is not None:
            return self._has_contacts, self._contact.packed.fields.clone()
        return self.contacts

    def _restore_contacts(self, previous):
        if self._contact_capacity is not None:
            self._has_contacts, fields = previous
            self._contact.packed.fields.copy_(fields)
            return
        if self._contact is not None:
            if not previous:
                self._clear_contacts(slice(None))
            else:
                for r, old in zip(self._contact.records, previous, strict=True):
                    r.point[:], r.normal[:], r.impulse[:] = old.point, old.normal, old.impulse
                    if old.time_offset is not None:
                        r.time_offset[:] = old.time_offset
                    if old.spin_impulse is not None:
                        r.spin_impulse[:] = old.spin_impulse
                    if old.rolling_impulse is not None:
                        r.rolling_impulse[:] = old.rolling_impulse

    def step_forces(self, sites, actions=None, *, steps=1):
        """Step and return (observations, mean contact force by requested site).

        Forces are in world axes, N. Includes every substep of the interval.
        Rigid contacts only. Select probe.N, body.N or floor.
        """
        if (
            not isinstance(sites, (list, tuple))
            or not sites
            or any(not isinstance(k, str) for k in sites)
        ):
            raise ValueError("Expected a sequence of contact sites")
        allowed = (
            {"floor"}
            | {f"body.{i}" for i in range(len(self._world._bodies))}
            | {f"probe.{i}" for i in range(len(self._world._spheres))}
        )
        if self._contact is None or len(set(sites)) != len(sites) or set(sites) - allowed:
            raise ValueError("Unknown or repeated contact site")
        totals = {k: self._copy(self._contact.zero3) for k in sites}
        obs = self._step(actions, steps, None, totals)
        return obs, {k: v / (steps * self.dt) for k, v in totals.items()}

    def step(self, actions=None, *, steps=1, contact_log=None):
        """Optionally append a list of per-lane contact events for each physics tick."""
        return self._step(actions, steps, contact_log, None)

    def step_adaptive(self, actions=None, *, max_contact_error, max_iterations):
        """Advance one fixed tick, increasing contact passes until every lane converges."""
        from .diagnostics import limits

        contact = self._contact
        limits(None, None, None, max_contact_error)
        if (
            contact is None
            or contact.max_impacts is not None
            or max_contact_error is None
            or type(max_iterations) is not int
            or max_iterations < contact.iterations
        ):
            raise ValueError(
                "Expected a rigid batch, contact error limit and sufficient iterations"
            )
        budget = ContactBudget(max_contact_error, max_iterations, contact.iterations)
        contact.budget = budget
        try:
            state = self.step(actions)
            return state, BatchDiagnostics(
                budget.iterations,
                self._copy(budget.error),
                budget.warm_starts,
                budget.contact_islands,
                budget.contact_count,
                budget.contact_row_updates,
            )
        finally:
            contact.budget = None

    def _step(self, actions, steps, contact_log, totals):
        if contact_log is not None and type(contact_log) is not list:
            raise ValueError("Expected a list for contact_log")
        actions = {} if actions is None else actions
        if (
            not isinstance(actions, dict)
            or actions.keys() - set(self.action_keys)
            or type(steps) is not int
            or not 0 < steps < 2**53 - int(self._ticks.max())
        ):
            raise ValueError("Invalid controls or step count")
        inputs = {self._keys[k]: self._action(k, v) for k, v in actions.items()}
        return self._run(inputs, steps, contact_log, totals=totals)

    def rollout(self, actions, *, stride=1, fields=None):
        """Apply time-major controls [time, lane, ...] and retain selected state.

        Each action is held for stride physics ticks. Output includes the
        starting observation. A failed trajectory rolls back all lanes.
        """
        if (
            not isinstance(actions, dict)
            or not actions
            or actions.keys() - set(self.action_keys)
            or type(stride) is not int
            or stride < 1
        ):
            raise ValueError("Expected action sequences and a positive integer stride")
        inputs = {self._keys[k]: self._action(k, v, sequence=True) for k, v in actions.items()}
        length = len(next(iter(inputs.values())))
        if any(len(x) != length for x in inputs.values()) or length * stride >= 2**53 - int(
            self._ticks.max()
        ):
            raise ValueError("Invalid or inconsistent rollout lengths")
        fields = tuple(self._keys if fields is None else fields)
        if not fields or set(fields) - self._keys.keys():
            raise ValueError("Expected known observation fields")
        trace = {}
        for key in fields:
            value = self._state[self._keys[key]]
            shape = (length + 1, *value.shape)
            trace[key] = (
                np.empty(shape, dtype=value.dtype) if self._xp is np else value.new_empty(shape)
            )
            trace[key][0] = value
        return self._run(inputs, length * stride, None, trace, stride)

    def _run(self, inputs, steps, contact_log, trace=None, stride=1, totals=None):
        pending = []
        before = {slot: self._copy(x) for slot, x in self._state.items()}
        previous = self._save_contacts()
        try:
            if trace is None:
                for slot, value in inputs.items():
                    self._state[slot][:] = value
            self._bad[:] = False
            if self._contact is not None:
                if self._contact.max_impacts is not None:
                    self._contact.overflow[:] = False
                if self._contact_capacity is not None:
                    self._contact.packed.peak.zero_()
                for residual in self._contact.residuals.values():
                    residual[:] = 0
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                for tick in range(1, steps + 1):
                    if trace is not None and (tick - 1) % stride == 0:
                        for slot, value in inputs.items():
                            self._state[slot][:] = value[(tick - 1) // stride]
                    if self._graph is None or (
                        self._contact is not None and self._contact.budget is not None
                    ):
                        self._advance()
                    else:
                        self._graph.replay()
                    if totals is not None:
                        for hit in self._contact.records:
                            if hit.receiver in totals:
                                totals[hit.receiver] += hit.impulse
                            if hit.other in totals:
                                totals[hit.other] -= hit.impulse
                    if trace is not None and tick % stride == 0:
                        for key, dest in trace.items():
                            dest[tick // stride] = self._state[self._keys[key]]
                    if contact_log is not None:
                        from .sensors import contact_events

                        self._has_contacts = self._contact is not None
                        frame = []
                        for lane in range(self.size):
                            events = contact_events(self, lane=lane)
                            time = float((self._ticks[lane] + tick) * self.dt)
                            for event in events:
                                if (
                                    self._contact is not None
                                    and self._contact.max_impacts is not None
                                ):
                                    event["time_s"] += tick * self.dt
                                else:
                                    event["time_s"] = time
                            frame.append(events)
                        pending.append(frame)
            if self._bad.any():
                bad = np.flatnonzero(self._host(self._bad))
                detail = []
                if self._contact is not None:
                    if self._contact_capacity is not None:
                        peak = self._host(self._contact.packed.peak)
                        for lane in bad[:10]:
                            if peak[lane] > self._contact_capacity:
                                detail.append(
                                    f"lane {lane} needs {peak[lane]} rows, contact_capacity={self._contact_capacity}"
                                )
                    budget = self._contact.budget
                    if budget is not None:
                        for lane in bad[:10]:
                            error = float(self._host(budget.error[lane]))
                            if not np.isfinite(error) or error > budget.tolerance:
                                detail.append(
                                    f"lane {lane} contact_error {error:.6g} m/s after {budget.iterations} passes"
                                )
                    if self._contact.max_impacts is not None:
                        overflow = self._host(self._contact.overflow)
                        for lane in bad[:10]:
                            if overflow[lane]:
                                detail.append(
                                    f"lane {lane} exceeded max_impacts={self._contact.max_impacts}"
                                )
                    for kind, values in self._contact.residuals.items():
                        for lane in bad[:10]:
                            errors = self._host(values[lane])
                            joint = int(np.argmax(errors))
                            if errors[joint] > 1e-9:
                                detail.append(
                                    f"lane {lane} joint {joint} {kind} limit exceeded by {errors[joint]:.6g}"
                                )
                message = f"Invalid batch response in lanes {bad[:10].tolist()}"
                if detail:
                    message += " (" + ", ".join(detail) + ")"
                raise BatchFailure(message, bad)
        except Exception:
            self._restore_contacts(previous)
            for slot, old in before.items():
                self._state[slot][:] = old
            raise
        self._has_contacts = self._contact is not None
        self._ticks += steps
        if contact_log is not None:
            contact_log.extend(pending)
        return self.observe() if trace is None else trace

    def _advance(self):
        xp = self._xp
        x = self._state
        if self._motor is not None:
            self._motor.advance(xp, self._arm_state, self._drive, self._effort_limits)
            for value in self._arm_state.values():
                self._bad |= ~xp.isfinite(value.reshape(self.size, -1)).all(1)
        elif self._drive is not None:
            x[None, "arm.effort"][:] = self._drive._effort(
                xp,
                self._effort_limits,
                x[None, "arm.q"],
                x[None, "arm.v"],
                x[None, "arm.target_q"],
                x[None, "arm.target_v"],
                x[None, "arm.feedforward"],
            )
        y = x.copy()
        for t in self._parts(Trigger):
            sensor = x[t.sensor, "q" if isinstance(t.sensor, Fixture) else "temperature"]
            y[t, "active"] = xp.where(x[t, "active"], sensor > t.off, sensor >= t.on)
        loads = {f: x[f, "effort"] for f in self._parts(Fixture)}
        feedback = dict.fromkeys(loads, self._zero)
        heat = {m: x[m, "power"] for m in self._parts(ThermalMass)}
        self._electric(x, y, heat, loads, feedback)
        for pump in self._parts(HeatPump):
            power = y[pump.load, "heat_w"]
            removed = power * pump.cop
            y[pump, "watts"] = removed
            heat[pump.cold] = heat[pump.cold] - removed
            if isinstance(pump.hot, ThermalMass):
                heat[pump.hot] = heat[pump.hot] + removed + power
        for burner in self._parts(Burner):
            lo, hi = map(float, burner.handle.limits)
            fraction = (x[burner.handle, "q"] - lo) / (hi - lo)
            used = xp.minimum(x[burner, "fuel"], burner.rating * self.dt * fraction)
            used = xp.where(y[burner.enable, "heat_w"] > 0, used, self._zero)
            y[burner, "fuel"] = x[burner, "fuel"] - used
            y[burner, "watts"] = burner.efficiency * used / self.dt
            heat[burner.node] = heat[burner.node] + y[burner, "watts"]
        self._water(x, y, loads, feedback)
        self._mechanics(x, y, loads, feedback)
        for rotor in self._parts(Rotor):
            slot = (rotor.joint, "q")
            y[slot] = y[slot] % (2 * np.pi)
        self._heat(x, y, heat)
        values = [
            v
            for slot, v in y.items()
            if v is not x[slot] and slot[1] not in ("closed", "engaged", "active")
        ]
        if values:
            flat = [v for v in values if v.ndim == 1]
            if flat:
                self._bad |= ~xp.isfinite(xp.stack(flat)).all(0)
            for v in values:
                if v.ndim > 1:
                    self._bad |= ~xp.isfinite(v.reshape(self.size, -1)).all(1)
        for slot, next_value in y.items():
            if x[slot] is not next_value:
                x[slot][:] = next_value

    def _electric(self, x, y, heat, loads, feedback):
        xp = self._xp
        z = self._zero
        for cell, paths in self._circuits:
            conductance = offset = z
            strings = []
            for path, r in paths:
                emf = z
                closed = None
                for branch, sign in path:
                    if isinstance(branch, Rheostat):
                        extra = branch.extra(x[branch.handle, "q"])
                        r = r + extra
                        y[branch, "ohms"] = branch.resistance + extra
                    if isinstance(branch, Switch):
                        closed = (
                            x[branch, "closed"]
                            if branch.trigger is None
                            else (y[branch.trigger, "active"] != branch.inverted)
                        )
                        y[branch, "closed"] = closed
                    if isinstance(branch, Motor):
                        emf = emf + sign * branch.constant * x[branch.joint, "v"]
                        feedback[branch.joint] = (
                            feedback[branch.joint] + branch.constant**2 / branch.resistance
                        )
                g = (z + 1 / r) if closed is None else closed * (z + 1 / r)
                conductance = conductance + g
                offset = offset + g * emf
                strings.append((path, g, emf))
            charge = x[cell, "charge"]
            demand = (cell.voltage * conductance - offset) / (1 + cell.resistance * conductance)
            upper = charge / self.dt
            lower = (charge - cell.capacity) / self.dt
            current = xp.minimum(upper, xp.maximum(lower, demand))
            voltage = xp.where(
                current == demand,
                cell.voltage - cell.resistance * current,
                (current + offset) / xp.where(conductance > 0, conductance, 1.0),
            )
            y[cell, "charge"] = xp.where(
                current == upper,
                z,
                xp.where(current == lower, z + cell.capacity, charge - self.dt * current),
            )
            y[cell, "current"] = current
            y[cell, "terminal_voltage"] = voltage
            y[cell, "heat_w"] = xp.maximum(z, (cell.voltage - voltage) * current)
            if cell.thermal is not None:
                heat[cell.thermal] = heat[cell.thermal] + y[cell, "heat_w"]
            for path, g, emf in strings:
                amps = (voltage - emf) * g
                for b, sign in path:
                    i = sign * amps
                    resistance = y[b, "ohms"] if isinstance(b, Rheostat) else b.resistance
                    drop = i * resistance
                    if isinstance(b, Motor):
                        drop = drop + b.constant * x[b.joint, "v"]
                        y[b, "effort"] = b.constant * i
                        loads[b.joint] = loads[b.joint] + y[b, "effort"]
                    if isinstance(b, Switch):
                        drop = xp.where(y[b, "closed"], drop, sign * (voltage - emf))
                    y[b, "current"] = i
                    y[b, "voltage"] = drop
                    y[b, "heat_w"] = i * i * resistance
                    if b.thermal is not None:
                        heat[b.thermal] = heat[b.thermal] + y[b, "heat_w"]

    def _heat(self, x, y, heat):
        inv, rates, bath = self._thermal
        nodes = self._parts(ThermalMass)
        rhs = [rates[i] * x[m, "temperature"] + heat[m] + bath[i] for i, m in enumerate(nodes)]
        for i, (m, row) in enumerate(zip(nodes, inv, strict=True)):
            value = sum(c * r for c, r in zip(row, rhs, strict=True) if c)
            if m in self._vents:
                # Independent vented nodes require just a diagonal update per lane.
                denom = 1.0
                for vent in self._vents[m]:
                    if isinstance(vent, Fan):
                        flow = self._xp.abs(x[vent.joint, "v"]) * vent.gain
                        y[vent, "flow"] = flow
                        weight = row[i] * vent.exchange * flow
                    else:
                        lo, hi = vent.joint.limits
                        fraction = (x[vent.joint, "q"] - lo) / (hi - lo)
                        weight = row[i] * (vent.closed * (1 - fraction) + vent.opened * fraction)
                    value = value + weight * vent.ambient
                    denom = denom + weight
                value = value / denom
            self._bad |= value < 0
            y[m, "temperature"] = value
        for link in self._parts(Conductor):
            b = y[link.b, "temperature"] if isinstance(link.b, ThermalMass) else link.b
            y[link, "watts"] = link.conductance * (y[link.a, "temperature"] - b)

    def _water(self, x, y, loads, feedback):
        xp = self._xp
        z = self._zero
        if not self._parts(Valve):
            return
        heads = {}
        volumes = {}
        for t in self._parts(Tank):
            volumes[t] = x[t, "volume"]
            height = t.elevation + volumes[t] / t.area
            if t.mount is not None:
                height = height + t.mount.axis[2] * x[t.mount, "q"]
            heads[t] = x[t, "pressure"] + _SPECIFIC_WEIGHT * height
        incoming = dict.fromkeys(volumes, z)
        outgoing = incoming.copy()
        received = incoming.copy()
        energy = incoming.copy()
        edges = []
        for valve in self._parts(Valve):
            a, b = valve.source, valve.destination
            aperture = valve.area * x[valve, "opening"]
            if valve.handle is not None:
                lo, hi = valve.handle.limits
                aperture = aperture * ((x[valve.handle, "q"] - lo) / (hi - lo))
            boost = z
            if valve.pump is not None:
                p = valve.pump
                boost = p.coefficient * xp.maximum(z, x[p.shaft, "v"]) ** 2
                y[p, "pressure"] = boost
            dp = heads[a] - heads[b] + boost
            if valve.one_way or valve.pump is not None:
                dp = xp.maximum(z, dp)
            delta = xp.abs(dp)
            volume = self.dt * valve.discharge * aperture * xp.sqrt(2 * delta / _DENSITY)
            balance = delta / (_SPECIFIC_WEIGHT * (1 / a.area + 1 / b.area))
            y[valve, "flow"] = z
            for src, dst, sign in ((a, b, 1), (b, a, -1)):
                if sign == -1 and (valve.one_way or valve.pump is not None):
                    continue
                amount = xp.where(dp * sign > 0, volume, z)
                outgoing[src] = outgoing[src] + amount
                incoming[dst] = incoming[dst] + amount
                edges.append((valve, src, dst, sign, amount, balance))
        left = volumes.copy()
        for valve, a, b, sign, amount, balance in edges:
            out = xp.where(outgoing[a] > 0, outgoing[a], 1.0)
            total = xp.maximum(outgoing[a], incoming[b])
            scale = xp.minimum(z + 1, volumes[a] / out)
            scale = xp.minimum(scale, balance / xp.where(total > 0, total, 1.0))
            if not b.overflow:
                scale = xp.minimum(
                    scale, (b.capacity - volumes[b]) / xp.where(incoming[b] > 0, incoming[b], 1.0)
                )
            amount = amount * scale
            left[a] = left[a] - amount
            received[b] = received[b] + amount
            energy[b] = energy[b] + amount * x[a, "temperature"]
            flow = amount / self.dt
            y[valve, "flow"] = y[valve, "flow"] + sign * flow
            p = valve.pump
            if p is not None:
                speed = x[p.shaft, "v"]
                power = y[p, "pressure"] * flow / p.efficiency
                torque = -power / xp.where(speed > 0, speed, 1.0)
                loads[p.shaft] = loads[p.shaft] + torque
                feedback[p.shaft] = feedback[p.shaft] + p.coefficient * flow / p.efficiency
                y[p, "power"], y[p, "torque"] = power, torque
        for t in volumes:
            old = xp.maximum(z, left[t])
            total = old + received[t]
            temp = x[t, "temperature"]
            y[t, "temperature"] = xp.where(
                received[t] > 0, (old * temp + energy[t]) / xp.where(total > 0, total, 1.0), temp
            )
            y[t, "volume"] = xp.minimum(total, z + t.capacity)
            y[t, "spilled"] = x[t, "spilled"] + xp.maximum(z, total - t.capacity)

    def _mechanics(self, x, y, loads, feedback):
        xp = self._xp
        z = self._zero
        inertia = {f: z + f.inertia for f in loads}
        damping = {f: f.damping for f in loads}
        for fan in self._parts(Fan):
            damping[fan.joint] = damping[fan.joint] + fan.drag * xp.abs(x[fan.joint, "v"])
        locked = {}
        for t in self._parts(Tank):
            if t.mount is not None:
                inertia[t.mount] = inertia[t.mount] + _DENSITY * x[t, "volume"]
        for s in self._parts(Spring):
            f = s.joint
            loads[f] = loads[f] + s.stiffness * (x[s, "rest"] - x[f, "q"])
            damping[f] = damping[f] + s.damping + self.dt * s.stiffness
        for latch in self._parts(Latch):
            f = latch.joint
            engaged = (x[f, "q"] <= f.limits[0] + 1e-10) & (
                x[latch, "locked"] | ~y[latch.release, "active"]
            )
            y[latch, "engaged"] = engaged
            locked[f] = engaged if f not in locked else locked[f] | engaged
        # Reduce each gear train to a common speed. Travel and friction
        # constraints must also be reflected to that coordinate.
        parameters = []
        for group in self._groups:
            momentum = effective = z
            lower = upper = None
            friction = 0.0
            for f, ratio in group:
                q, v = x[f, "q"], x[f, "v"]
                mass = inertia[f]
                self._bad |= self.dt * feedback[f] > mass
                load = loads[f]
                if f.pivot is None:
                    load = load + mass * self._gravity[f]
                else:
                    a, b = self._gravity[f]
                    if a or b:
                        load = load + f.mass * (a * xp.cos(q) + b * xp.sin(q))
                impulse = mass * v + self.dt * load
                denominator = mass + self.dt * damping[f]
                if len(group) == 1:
                    momentum, effective = impulse, denominator
                else:
                    momentum = momentum + ratio * impulse
                    effective = effective + ratio**2 * denominator
                friction += abs(ratio) * f.frictionloss
                lo, hi = map(float, f.limits)
                stop = xp.where(locked[f], z + lo, z + hi) if f in locked else z + hi
                low, high = (lo - q) / (self.dt * ratio), (stop - q) / (self.dt * ratio)
                if ratio < 0:
                    low, high = high, low
                lower = low if lower is None else xp.maximum(lower, low)
                upper = high if upper is None else xp.minimum(upper, high)
            parameters.append((momentum, effective, lower, upper, self.dt * friction))
        solved = self._contact.advance(x, y, parameters) if self._contact is not None else None
        for i, group in enumerate(self._groups):
            if solved is not None:
                speed = solved[:, i]
            else:
                momentum, effective, lower, upper, cap = parameters[i]
                if cap:
                    momentum = xp.sign(momentum) * xp.maximum(z, xp.abs(momentum) - cap)
                speed = xp.minimum(upper, xp.maximum(lower, momentum / effective))
            for f, ratio in group:
                v = speed if ratio == 1 else speed * ratio
                lo, hi = map(float, f.limits)
                y[f, "v"] = v
                y[f, "q"] = xp.minimum(z + hi, xp.maximum(z + lo, x[f, "q"] + self.dt * v))
