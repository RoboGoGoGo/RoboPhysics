"""Matched squeezes, driven elastic tests and force-controlled robot pads."""

import numpy as np

from .arm import Arm
from .contact import Sphere, step_elastic
from .elastic import Elastic, Plane, SoftBody
from .experiments import BLUE, GOLD, NAVY, RED, STEEL, TEAL, Experiment, Part

RUBBER = Elastic(750, 16000, 45000)
FOAM = Elastic.blatz_ko(450, 6000)


class ElasticExperiment(Experiment):
    """Associate physical surface triangles with their volume element stress."""

    def __init__(self, name, hz):
        super().__init__(name, hz)
        self.solids = {}

    def solid(self, name, color, body):
        self.solids[len(self.parts)] = body
        self.parts.append(Part(name, color, body.x, body.surface[0], dynamic=True))

    def geometry(self):
        return {
            **super().geometry(),
            "stress": {
                str(i): (b.fields().von_mises[b.surface[1]] * 0.001).round(5).tolist()
                for i, b in self.solids.items()
            },
        }

    def stress(self):
        return max(b.fields().von_mises.max() for b in self.solids.values()) * 0.001


class PressTest(ElasticExperiment):
    hz = 100
    controls = {
        "squeeze": ("shortening", 0, 25, "%"),
        "stiffening": ("shortening", 0, 30, "%"),
        "shear": ("slide speed", 0, 0.18, "m/s"),
        "buckle": ("closing speed", 0, 0.24, "m/s"),
    }

    def __init__(self, name, hz):
        super().__init__(name, hz)
        self.time = self.position = self.shift = 0.0
        self.pads = []
        if name in ("stiffening", "squeeze"):
            self.size = 0.04
            setup = (
                (("Smooth", BLUE, RUBBER), ("Bonded", GOLD, RUBBER))
                if name == "squeeze"
                else (("Rubber", BLUE, Elastic(450, 6000, 10000)), ("Foam", GOLD, FOAM))
            )
            for x, (label, color, material) in zip((-0.033, 0.033), setup, strict=True):
                b = SoftBody.block(
                    (self.size,) * 3,
                    (4,) * 3,
                    material,
                    origin=(x - 0.02, -0.02, 0),
                    split="alternating",
                )
                if label == "Bonded":
                    b.pinned[:] = (b.x[:, 2] == 0) | (b.x[:, 2] == self.size)
                self.solid(label, color, b)
                self.plates(x, 0.027)
        elif name == "shear":
            self.size = 0.035
            b = SoftBody.block(
                (0.07, 0.06, self.size),
                (6, 4, 4),
                RUBBER,
                origin=(-0.035, -0.03, 0),
                split="alternating",
            )
            b.pinned[:] = b.x[:, 2] == 0
            self.solid("Rubber", TEAL, b)
            self.plates(0, 0.052)
        else:
            self.size = 0.2
            b = SoftBody.block(
                (0.032, 0.032, 0.2),
                (2, 2, 12),
                RUBBER,
                origin=(-0.016, -0.016, 0),
                split="alternating",
            )
            b.pinned[:] = (b.x[:, 2] == 0) | (b.x[:, 2] == self.size)
            # A small initial bow selects a bending direction.
            b.x[:, 0] += 0.0015 * np.sin(np.pi * b.x[:, 2] / self.size)
            self.solid("Column", BLUE, b)
            self.plates(0, 0.05)
        self.loads = np.zeros((len(self.pads), 3))
        self.top = [b.rest[:, 2] == self.size for b in self.solids.values()]
        self.b = b

    def plates(self, x, half):
        self.primitive(f"Base {len(self.pads) + 1}", NAVY, (x, 0, -0.003), half=(half, half, 0.003))
        jaw = self.primitive(
            f"Platen {len(self.pads) + 1}",
            STEEL,
            (x, 0, self.size + 0.003),
            half=(half, half, 0.003),
        )
        self.pads.append(jaw)

    def advance(self, u):
        n = int(np.ceil(1 / self.hz / min(b.max_dt for b in self.solids.values())))
        dt = 1 / self.hz / n
        self.loads.fill(0)
        for _ in range(n):
            self.time += dt
            if self.name == "buckle":
                closing = min(u, max(0.0, (0.04 - self.position) / dt))
            else:
                goal = self.size * (0.15 if self.name == "shear" else u * 0.01)
                closing = np.clip((goal - self.position) / dt, -0.14, 0.14)
            slide = u if self.name == "shear" and self.time > 0.05 else 0.0
            z = self.size - self.position
            self.position += closing * dt
            self.shift += slide * dt
            for i, b in enumerate(self.solids.values()):
                drag = -b.mass[:, None] * b.v * (15 if self.name == "buckle" else 95)
                if b.pinned[self.top[i]].all():
                    b.targets[self.top[i], 2] = self.size - self.position
                    impulse = b.step(dt, gravity=(0, 0, 0), forces=drag)
                    self.loads[i] -= impulse[self.top[i]].sum(0)
                else:
                    platen = Plane(
                        (0, 0, z),
                        (0, 0, -1),
                        (slide, 0, -closing),
                        0.8 if self.name == "shear" else 0.0,
                    )
                    b.step(
                        dt,
                        planes=(platen,),
                        gravity=(0, 0, 0),
                        floor=0,
                        friction=0,
                        forces=drag,
                        iterations=1,
                    )
                    self.loads[i] += b.plane_impulses[0]
        self.loads *= self.hz
        for jaw in self.pads:
            jaw.position[2] = self.size - self.position + 0.003
            if self.name == "shear":
                jaw.position[0] = self.shift

    def measure(self):
        result = {"compression_pct": 100 * self.position / self.size, "stress_kPa": self.stress()}
        if self.name == "buckle":
            center = np.isclose(self.b.rest[:, 2], 0.1)
            result.update(
                bow_mm=abs(self.b.x[center, 0].mean()) * 1000, reaction_N=self.loads[0, 2]
            )
        elif self.name == "shear":
            shift = self.b.x[self.top[0], 0].mean()
            result.update(
                shear_N=-self.loads[0, 0],
                top_shift_mm=shift * 1000,
                slip_mm=(self.shift - shift) * 1000,
                reaction_N=self.loads[0, 2],
            )
        else:
            names = ("sliding_N", "bonded_N") if self.name == "squeeze" else ("rubber_N", "foam_N")
            result.update(zip(names, self.loads[:, 2], strict=True))
            result["difference_N"] = self.loads[1, 2] - self.loads[0, 2]
        return result


def _sliders(parent, axes, masses, gravity):
    """A prismatic tree for pad load and lift tests."""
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


class ToolTest(ElasticExperiment):
    hz = 100
    controls = {
        "indent": ("probe force", 0, 4, "N"),
        "flexure": ("bending force", 0, 1.4, "N"),
        "strike": ("drive pulse", 0, 3, "N"),
        "pinch": (("finger force", 0, 2.5, "N"), ("lift speed", 0, 0.42, "m/s")),
    }

    def __init__(self, name, hz):
        super().__init__(name, hz)
        self.time = self.force = self.peak = self.lift = 0.0
        self.spheres = []
        self.tools = []
        self.contact_floor = -np.inf
        if name == "pinch":
            self.arm = _sliders(
                [0, 1, 1], [[0, 0, 1], [1, 0, 0], [-1, 0, 0]], [0.08, 0.04, 0.04], -9.81
            )
            self.q = np.array([0.025, 0.0, 0.0])
            self.limits = [[-0.01, 0.15], [-0.015, 0.012], [-0.015, 0.012]]
            self.b = SoftBody.block(
                (0.05, 0.044, 0.05),
                (4, 4, 4),
                FOAM,
                origin=(-0.025, -0.022, 0),
                split="alternating",
            )
            self.contact_floor = 0.0
            self.primitive("Table", NAVY, (0, 0, -0.005), half=(0.092, 0.057, 0.005))
            for j, sign in enumerate((-1, 1)):
                self.spheres.append(Sphere(j + 2, (sign * 0.046, 0.0, 0.0), 0.019, 1.15))
                self.tools.append(
                    self.primitive(
                        ("Left", "Right")[j] + " pad", TEAL, (sign * 0.046, 0, 0.025), radius=0.019
                    )
                )
            self.fingers = [
                self.primitive(
                    f"Finger {i + 1}", STEEL, (sign * 0.05, 0, 0.059), half=(0.008, 0.013, 0.033)
                )
                for i, sign in enumerate((-1, 1))
            ]
            self.rail = self.primitive(
                "Lift carriage", NAVY, (0, 0, 0.097), half=(0.069, 0.016, 0.007)
            )
        else:
            self.arm = _sliders([0], [[0, 0, 1]], [0.09 if name != "strike" else 0.05], 0.0)
            if name == "flexure":
                self.b = SoftBody.block(
                    (0.18, 0.044, 0.032),
                    (12, 4, 2),
                    RUBBER,
                    origin=(-0.09, -0.022, 0.05),
                    split="alternating",
                )
                for i, x in enumerate((-0.068, 0.068)):
                    center = (x, 0, 0.025)
                    self.spheres.append(Sphere(0, center, 0.025))
                    self.tools.append(
                        self.primitive(f"Support {i + 1}", NAVY, center, radius=0.025)
                    )
                top = 0.082
                radius = 0.024
            else:
                self.b = SoftBody.block(
                    (0.09, 0.09, 0.05),
                    (6, 6, 4),
                    FOAM if name == "indent" else RUBBER,
                    origin=(-0.045, -0.045, 0),
                    split="alternating",
                )
                self.b.pinned[:] = self.b.x[:, 2] == 0.0
                self.primitive("Base", NAVY, (0, 0, -0.005), half=(0.061, 0.061, 0.005))
                top = 0.05
                radius = 0.025
            self.q = np.array([top + radius + (0.012 if name == "strike" else 0)])
            self.limits = [[top + radius - 0.025, top + radius + 0.12]]
            self.spheres.append(Sphere(1, (0.0, 0.0, 0.0), radius))
            self.tools.append(self.primitive("Probe", RED, (0, 0, self.q[0]), radius=radius))
            self.rod = self.primitive(
                "Slide", STEEL, (0, 0, self.q[0] + 0.03), half=(0.008, 0.008, 0.025)
            )
        self.initial = self.q.copy()
        self.v = np.zeros_like(self.q)
        self.solid("Specimen", GOLD if name in ("pinch", "indent") else TEAL, self.b)

    def update_tools(self):
        if self.name == "pinch":
            self.rail.position[2] = self.q[0] + 0.072
            for i, sign in enumerate((-1, 1)):
                self.tools[i].position[:] = [sign * (0.046 - self.q[i + 1]), 0, self.q[0]]
                self.fingers[i].position[:] = [sign * (0.05 - self.q[i + 1]), 0, self.q[0] + 0.034]
        else:
            self.tools[-1].position[2] = self.q[0]
            self.rod.position[2] = self.q[0] + 0.03

    def advance(self, u, lift=0.0):
        b = self.b
        n = int(np.ceil(1 / self.hz / b.max_dt))
        dt = 1 / self.hz / n
        impulse = 0.0
        for _ in range(n):
            self.time += dt
            if self.name == "pinch":
                if self.time > 0.08 + 1e-12:
                    self.lift = min(0.075, self.lift + dt * lift)
                target = self.initial[0] + self.lift
                effort = [
                    9.81 * self.arm.mass.sum() + 1250 * (target - self.q[0]) - 25 * self.v[0],
                    u - 10 * self.v[1],
                    u - 10 * self.v[2],
                ]
            elif self.name == "strike":
                effort = [-u if self.time < 0.015 else 0.0]
            else:
                effort = [-u - 8 * self.v[0]]
            drag = -b.mass[:, None] * b.v * (3 if self.name == "pinch" else 15)
            self.q, self.v, hits = step_elastic(
                self.arm,
                self.q,
                self.v,
                effort,
                dt,
                b,
                self.spheres,
                floor=self.contact_floor,
                iterations=6,
                forces=drag,
                limits=self.limits,
            )
            impulse += sum(h.impulse @ h.normal for h in hits if h.sphere == len(self.tools) - 1)
        self.force = impulse * self.hz
        self.peak = max(self.peak, self.force)
        self.update_tools()
        self.contacts = []
        # Combine simultaneous triangle contacts on a pad into one resultant.
        for i, tool in enumerate(self.tools):
            active = [hit for hit in hits if hit.sphere == i]
            if not active:
                continue
            force = np.sum([hit.impulse for hit in active], axis=0) / dt
            if np.linalg.norm(force) < 1e-9:
                continue
            normal = np.average(
                [hit.normal for hit in active],
                axis=0,
                weights=[np.linalg.norm(hit.impulse) for hit in active],
            )
            self.contacts.append(
                {
                    "a": "Specimen",
                    "b": tool.name,
                    "point": (tool.position + normal * self.spheres[i].radius).tolist(),
                    "force": force.tolist(),
                }
            )

    def measure(self):
        result = {
            "stress_kPa": self.stress(),
            "reaction_N": self.force,
            "peak_N": self.peak,
            "vertical_m_s": self.v[0],
        }
        if self.name == "pinch":
            result.update(
                clearance_mm=self.b.x[:, 2].min() * 1000,
                gap_mm=(0.054 - self.q[1:].sum()) * 1000,
                carriage_mm=1000 * (self.q[0] - self.initial[0]),
            )
        else:
            result.update(probe_mm=1000 * (self.initial[0] - self.q[0]), height_mm=self.q[0] * 1000)
        return result
