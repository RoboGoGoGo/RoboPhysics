"""Time-dependent solid experiments, including a force-regulated grasp."""

import numpy as np

from .contact import Sphere, step_elastic
from .elastic import Elastic, Maxwell, Plane, SoftBody
from .elastic_trials import ElasticExperiment
from .experiments import BLUE, GOLD, NAVY, RED, STEEL, TEAL, sliders

PAD = Elastic(850, 5000, 14000)
MEMORY = (Maxwell(0.045, 10000, 21000),)
ZERO = (0, 0, 0)


def _ramp(t):
    return 0.5 - 0.5 * np.cos(np.pi * min(1, max(t, 0)))


def _weights(body, select):
    """Sum one third of each loaded triangle area onto its three nodes."""
    faces = body.surface[0]
    faces = faces[select[faces].all(axis=1)]
    a, b, c = body.rest[faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    values = np.zeros(len(body.x))
    np.add.at(values, faces, area[:, None] / 3)
    return values / values.sum()


class ForceGrip(ElasticExperiment):
    """Two translating jaws with a shared sampled force controller."""

    hz = 100
    controls = {"forcehold": (("gap feedback", 0, 24, "mm/(N s)"), ("load per jaw", 0, 4, "N"))}
    support = 0.065
    size = 0.05

    def __init__(self, name, hz, *, material=PAD, branches=MEMORY, friction=0.38, n=4):
        super().__init__(name, hz)
        self.friction = friction
        self.body = SoftBody.block(
            (self.size,) * 3,
            (n,) * 3,
            material,
            origin=(-0.025, -0.025, self.support),
            split="alternating",
            branches=branches,
        )
        self.time = self.lift = self.closing = self.load = self.upward = 0.0
        self.substeps = int(np.ceil(1 / hz / self.body.max_dt))
        self.primitive(
            "Pedestal", NAVY, (0, 0, self.support / 2), half=(0.021, 0.031, self.support / 2)
        )
        self.solid("Pad", GOLD, self.body)
        self.jaws = [
            self.primitive(name, TEAL, (sign * 0.029, 0, 0.08), half=(0.004, 0.031, 0.068))
            for name, sign in (("Left jaw", -1), ("Right jaw", 1))
        ]
        self.rail = self.primitive("Carriage", STEEL, (0, 0, 0.154), half=(0.045, 0.012, 0.006))

    def advance(self, gain, target=2.5):
        dt = 1 / self.hz / self.substeps
        normal = upward = 0.0
        # Feed back the previous interval's force once per control sample.
        rate = np.clip(gain * 0.001 * (target - self.load), -0.04, 0.04)
        for _ in range(self.substeps):
            t = self.time + dt
            lift = 0.04 * _ramp((t - 0.12) / 0.22)
            if self.time < 0.04 - 1e-10:
                closing = 0.0011 * _ramp(t / 0.04)
            else:
                closing = np.clip(self.closing + rate * dt, 0, 0.005)
            gap = self.size - self.closing
            speed = (closing - self.closing) / (2 * dt)
            vz = (lift - self.lift) / dt
            left = Plane((-gap / 2, 0, 0), (1, 0, 0), (speed, 0, vz), self.friction)
            right = Plane((gap / 2, 0, 0), (-1, 0, 0), (-speed, 0, vz), self.friction)
            self.body.step(dt, planes=(left, right), floor=self.support, friction=0, iterations=3)
            a, b, _ = self.body.plane_impulses
            normal += 0.5 * (b[0] - a[0])
            upward -= a[2] + b[2]
            self.time, self.lift, self.closing = t, lift, closing
        self.load, self.upward = normal * self.hz, upward * self.hz
        self.contacts = []
        for i, (jaw, sign) in enumerate(zip(self.jaws, (-1, 1), strict=True)):
            jaw.position[0] = sign * (0.029 - self.closing / 2)
            jaw.position[2] = 0.08 + self.lift
            # Floor friction is zero. Only the jaws can supply an X impulse.
            weights = np.maximum(-sign * self.body.reaction[:, 0], 0)
            force = -self.body.plane_impulses[i] / dt
            if weights.sum() > 0 and abs(force[0]) > 1e-8:
                self.contacts.append(
                    {
                        "a": "Pad",
                        "b": jaw.name,
                        "force": force.tolist(),
                        "point": np.average(self.body.x, axis=0, weights=weights).tolist(),
                    }
                )
        self.rail.position[2] = 0.154 + self.lift

    def measure(self):
        return {
            "clearance_mm": 1000 * (self.body.x[:, 2].min() - self.support),
            "carriage_mm": self.lift * 1000,
            "gap_mm": 1000 * (self.size - self.closing),
            "grip_N": self.load,
            "support_N": self.upward,
            "weight_N": 9.81 * self.body.mass.sum(),
            "stress_kPa": self.stress(),
            "loss_mJ": self.body.dissipated * 1000,
        }


class DrivenPad(ElasticExperiment):
    """Bonded faces under normal loading, cyclic shear or paired torsion."""

    hz = 100
    controls = {
        "relax": ("shortening", 0, 16, "%"),
        "hysteresis": ("shear amplitude", 0, 20, "%"),
        "twistrate": ("twist angle", 0, 50, "°"),
    }

    def __init__(self, name, hz):
        super().__init__(name, hz)
        self.time = 0.0
        self.twisting = name == "twistrate"
        if self.twisting:
            width, self.height, centers = 0.03, 0.09, (-0.036, 0.036)
            mesh = (2, 2, 6)
        else:
            width, self.height, centers = 0.048, 0.03, (0.0,)
            mesh = (4, 4, 2)
        self.caps, self.tops = [], []
        for i, x in enumerate(centers):
            body = SoftBody.block(
                (width, width, self.height),
                mesh,
                PAD,
                branches=MEMORY,
                origin=(x - width / 2, -width / 2, 0),
                split="alternating",
            )
            top = body.rest[:, 2] == self.height
            self.tops.append(top)
            body.pinned[:] = (body.rest[:, 2] == 0) | top
            self.solid(f"Pad {i + 1}", [GOLD, BLUE][i], body)
            span = 0.65 * width
            self.primitive(f"Base {i + 1}", NAVY, (x, 0, -0.003), half=(span, span, 0.003))
            self.caps.append(
                self.primitive(
                    f"Platen {i + 1}", STEEL, (x, 0, self.height + 0.003), half=(span, span, 0.003)
                )
            )
        self.travel = np.zeros(len(centers))
        self.load = np.zeros(len(centers))
        self.peak = np.zeros(len(centers))
        self.substeps = int(np.ceil(1 / hz / body.max_dt))

    def advance(self, u):
        dt = 1 / self.hz / self.substeps
        for _ in range(self.substeps):
            t = self.time + dt
            for i, body in enumerate(self.solids.values()):
                cap, top = self.caps[i], self.tops[i]
                if self.twisting:
                    duration = (0.05, 0.2)[i]
                    self.travel[i] += np.deg2rad(u) * (
                        _ramp(t / duration) - _ramp(self.time / duration)
                    )
                    c, s = np.cos(self.travel[i]), np.sin(self.travel[i])
                    cap.rotation[:] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
                    body.targets[top] = (
                        body.rest[top] - cap.position
                    ) @ cap.rotation.T + cap.position
                else:
                    if self.name == "relax":
                        axis, factor = 2, -_ramp(t / 0.04)
                    else:
                        axis, factor = 0, np.sin(2 * np.pi * 5 * t)
                    target = self.height * 0.01 * u * factor
                    self.travel[i] += np.clip(target - self.travel[i], -0.24 * dt, 0.24 * dt)
                    body.targets[top, axis] = body.rest[top, axis] + self.travel[i]
                    cap.position[axis] = (self.height + 0.003 if axis == 2 else 0) + self.travel[i]
                body.step(dt, gravity=ZERO)
            self.time = t
        # Read the force required to oppose the internal stress at the
        # sample time, excluding the inertia of the driven surface.
        for i, body in enumerate(self.solids.values()):
            top = self.tops[i]
            force = -body.internal_forces()[top]
            if self.twisting:
                lever = body.x[top] - self.caps[i].position
                self.load[i] = np.cross(lever, force)[:, 2].sum()
            elif self.name == "relax":
                self.load[i] = -force[:, 2].sum()
            else:
                self.load[i] = force[:, 0].sum()
        self.peak = np.maximum(self.peak, abs(self.load))

    def measure(self):
        result = {
            "stress_kPa": self.stress(),
            "loss_mJ": sum(b.dissipated for b in self.solids.values()) * 1000,
        }
        if self.twisting:
            result.update(
                fast_deg=np.rad2deg(self.travel[0]),
                slow_deg=np.rad2deg(self.travel[1]),
                fast_mNm=self.load[0] * 1000,
                slow_mNm=self.load[1] * 1000,
                excess_mNm=(self.peak[0] - self.peak[1]) * 1000,
            )
        elif self.name == "relax":
            result.update(
                compression_pct=-self.travel[0] / self.height * 100,
                reaction_N=self.load[0],
                peak_N=self.peak[0],
                fade_N=self.peak[0] - self.load[0],
            )
        else:
            result.update(
                top_shift_mm=1000 * self.travel[0],
                shear_N=self.load[0],
                peak_N=self.peak[0],
                energy_mJ=1000 * next(iter(self.solids.values())).energy(),
            )
        return result


class FreePad(ElasticExperiment):
    """Creep, vibration and impact with unconstrained surface motion."""

    hz = 100
    controls = {
        "creep": ("hanging load", 0, 5, "N"),
        "ringdown": ("tip pulse", 0, 0.36, "N"),
        "rebound": ("entry speed", 0, 0.72, "m/s"),
    }

    def __init__(self, name, hz):
        super().__init__(name, hz)
        self.time = 0
        self.samples = [0.0, 0.0]
        self.peaks = [0.0, 0.0]
        if name == "creep":
            self.body = SoftBody.block(
                (0.04, 0.03, 0.105),
                (2, 2, 8),
                PAD,
                branches=MEMORY,
                origin=(-0.02, -0.015, 0.055),
                split="alternating",
            )
            self.body.pinned[:] = np.isclose(self.body.x[:, 2], 0.16)
            self.weights = _weights(self.body, np.isclose(self.body.x[:, 2], 0.055))
            self.primitive("Clamp", NAVY, (0, 0, 0.165), half=(0.045, 0.025, 0.005))
            self.solid("Strap", TEAL, self.body)
            self.markers = [
                (i, self.primitive(f"Load point {i}", GOLD, self.body.x[i], radius=0.003))
                for i in np.flatnonzero(self.weights)
            ]
        else:
            # Same density and high-rate tangent. The blue control is
            # purely elastic. Only the gold specimen can dissipate internally.
            for i, (material, branches) in enumerate(
                ((Elastic(850, 15000, 35000), ()), (PAD, MEMORY))
            ):
                if name == "ringdown":
                    y = (i - 0.5) * 0.067
                    b = SoftBody.block(
                        (0.12, 0.03, 0.03),
                        (8, 2, 2),
                        material,
                        branches=branches,
                        origin=(-0.06, y - 0.015, 0.06),
                        split="alternating",
                    )
                    b.pinned[:] = b.rest[:, 0] == -0.06
                    self.weights = _weights(b, b.rest[:, 0] == 0.06)
                    self.primitive(
                        f"Clamp {i + 1}", NAVY, (-0.067, y, 0.05), half=(0.007, 0.023, 0.05)
                    )
                else:
                    b = SoftBody.block(
                        (0.04,) * 3,
                        (4,) * 3,
                        material,
                        branches=branches,
                        origin=(-0.057 + 0.074 * i, -0.02, 0.016),
                        split="alternating",
                    )
                self.solid(("Elastic", "Relaxing")[i], (BLUE, GOLD)[i], b)
            if name == "rebound":
                self.primitive("Landing plate", NAVY, (0, 0, -0.003), half=(0.085, 0.037, 0.003))
                self.touched = [False, False]
                self.samples = [16.0, 16.0]
        self.substeps = int(np.ceil(1 / hz / min(b.max_dt for b in self.solids.values())))

    def advance(self, u):
        dt = 1 / self.hz / self.substeps
        if self.name != "rebound":
            force = np.zeros_like(next(iter(self.solids.values())).x)
            force[:, 2] = -u * self.weights
        for _ in range(self.substeps):
            for i, b in enumerate(self.solids.values()):
                if self.name == "rebound":
                    if self.time == 0:
                        b.v[:, 2] = -u
                    b.step(dt, floor=0, friction=0)
                    self.samples[i] = 1000 * b.x[:, 2].min()
                    self.touched[i] |= b.plane_impulses[0, 2] < 0
                    if self.touched[i]:
                        self.peaks[i] = max(self.peaks[i], self.samples[i])
                else:
                    applied = self.name == "creep" or self.time < 0.03 - 1e-10
                    b.step(dt, gravity=ZERO, forces=force if applied else None)
            self.time += dt
        if self.name == "creep":
            for i, marker in self.markers:
                marker.position[:] = self.body.x[i]
        if self.name != "rebound":
            for i, b in enumerate(self.solids.values()):
                self.samples[i] = 1000 * (self.weights @ (b.rest[:, 2] - b.x[:, 2]))
                self.peaks[i] = max(self.peaks[i], abs(self.samples[i]))

    def measure(self):
        result = {
            "stress_kPa": self.stress(),
            "loss_mJ": 1000 * sum(b.dissipated for b in self.solids.values()),
        }
        if self.name == "creep":
            result.update(
                extension_mm=self.samples[0],
                peak_motion_mm=self.peaks[0],
                energy_mJ=self.body.energy() * 1000,
            )
        else:
            result.update(elastic_mm=self.samples[0], relaxing_mm=self.samples[1])
            if self.name == "rebound":
                result.update(
                    elastic_peak_mm=self.peaks[0],
                    relaxing_peak_mm=self.peaks[1],
                    difference_mm=self.peaks[0] - self.peaks[1],
                )
            else:
                a, b = self.solids.values()
                result.update(elastic_mJ=1000 * a.energy(), energy_mJ=1000 * b.energy())
        return result


class Probe(ElasticExperiment):
    """An inertial probe presses a pad, then retracts on a return spring."""

    hz = 100
    controls = {"recovery": ("press force", 0, 5.0, "N")}

    def __init__(self, name, hz):
        super().__init__(name, hz)
        self.body = SoftBody.block(
            (0.08, 0.08, 0.04),
            (4, 4, 2),
            PAD,
            branches=MEMORY,
            origin=(-0.04, -0.04, 0),
            split="alternating",
        )
        self.body.pinned[:] = self.body.x[:, 2] == 0
        self.center = np.linalg.norm(self.body.rest - [0, 0, 0.04], axis=1).argmin()
        self.solid("Pad", GOLD, self.body)
        self.primitive("Base", NAVY, (0, 0, -0.004), half=(0.05, 0.05, 0.004))
        self.arm = sliders([0], [[0, 0, 1]], [0.05], 0)
        self.pad = Sphere(1, ZERO, 0.03, 0.2)
        self.q, self.v = np.array([0.073]), np.zeros(1)
        self.probe = self.primitive("Probe", RED, (0, 0, 0.073), radius=self.pad.radius)
        self.shaft = self.primitive("Slide", STEEL, (0, 0, 0.11), half=(0.009, 0.009, 0.022))
        self.load = self.time = self.peak = 0.0
        self.substeps = int(np.ceil(1 / hz / self.body.max_dt))

    def advance(self, u):
        dt = 1 / self.hz / self.substeps
        impulse = 0.0
        for _ in range(self.substeps):
            drive = u if self.time < 0.12 - 1e-10 else 0
            effort = 220 * (0.073 - self.q[0]) - 6 * self.v[0] - drive
            self.q, self.v, hits = step_elastic(
                self.arm, self.q, self.v, [effort], dt, self.body, [self.pad], iterations=5
            )
            impulse -= sum(h.impulse[2] for h in hits)
            self.time += dt
        self.load = impulse * self.hz
        self.probe.position[2] = self.q[0]
        self.shaft.position[2] = self.q[0] + 0.037
        self.peak = max(self.peak, self.depth)
        self.contacts = []
        if hits:
            force = sum(h.impulse for h in hits) / dt
            normal = np.average(
                [h.normal for h in hits], axis=0, weights=[np.linalg.norm(h.impulse) for h in hits]
            )
            self.contacts.append(
                {
                    "a": "Pad",
                    "b": "Probe",
                    "force": force.tolist(),
                    "point": (self.probe.position + self.pad.radius * normal).tolist(),
                }
            )

    @property
    def depth(self):
        return (0.04 - self.body.x[self.center, 2]) * 1000

    def measure(self):
        return {
            "dent_mm": self.depth,
            "peak_dent_mm": self.peak,
            "reaction_N": self.load,
            "probe_mm": 1000 * (0.073 - self.q[0]),
            "stress_kPa": self.stress(),
            "loss_mJ": self.body.dissipated * 1000,
        }
