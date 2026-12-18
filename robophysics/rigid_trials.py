"""Controllable multi-body contact experiments and torque-driven free rotation."""

import numpy as np

from .experiments import BLUE, GOLD, NAVY, RED, STEEL, TEAL, Experiment
from .rigid import Body, step_bodies
from .scene import Fixed, StaticScene


class Rigid(Experiment):
    controls = {
        "dominoes": ("first tile torque", 0, 0.09, "N m"),
        "friction": ("push per sled", 0, 4, "N"),
        "bowling": ("ball drive", 0, 6, "N"),
        "stack": ("base pull", 0, 9, "N"),
        "tumble": ("roll torque", -0.004, 0.004, "N m"),
        "ramp": ("uphill brake", 0, 0.45, "N"),
    }

    hz = 25

    def __init__(self, name, hz):
        super().__init__(name, hz)
        self.bodies = []
        self.moving = []
        self.scene = None
        self.mu = 0.8
        self.floor = 0

        def body(label, color, mass, pos, half=None, radius=None, mu=0.8):
            self.bodies.append(Body(mass, pos, half_extents=half, radius=radius, friction=mu))
            self.moving.append(self.primitive(label, color, pos, half=half, radius=radius))

        if name == "dominoes":
            for i in range(9):
                body(
                    f"Tile {i + 1}",
                    [TEAL, BLUE, GOLD][i % 3],
                    0.1,
                    (0.048 * i, 0, 0.06),
                    (0.009, 0.035, 0.06),
                )
            self.primitive("Track", NAVY, (0.23, 0, -0.009), half=(0.31, 0.085, 0.009))
        elif name == "friction":
            self.mu = 1
            for i, mu in enumerate((0.2, 0.35, 0.65)):
                body(
                    f"Sled μ={mu}",
                    [TEAL, GOLD, RED][i],
                    0.2,
                    (0, 0.09 * (1 - i), 0.024),
                    (0.041, 0.035, 0.024),
                    mu=mu**2,
                )
            self.primitive("Track", NAVY, (0.24, 0, -0.009), half=(0.31, 0.15, 0.009))
            for i in range(6):
                self.primitive(f"Mark {i}", STEEL, (0.1 * i, -0.14, 0), half=(0.001, 0.009, 0.001))
        elif name == "bowling":
            body("Ball", RED, 0.35, (0, 0, 0.044), radius=0.044)
            for row in range(3):
                for j in range(row + 1):
                    body(
                        f"Pin {len(self.bodies)}",
                        GOLD if row % 2 else TEAL,
                        0.05,
                        (0.195 + 0.068 * row, (j - row / 2) * 0.07, 0.06),
                        (0.016, 0.016, 0.06),
                    )
            self.primitive("Lane", NAVY, (0.245, 0, -0.008), half=(0.35, 0.18, 0.008))
        elif name == "stack":
            self.mu = 0.12
            for i in range(5):
                body(
                    f"Block {i + 1}",
                    [BLUE, GOLD, TEAL, RED, BLUE][i],
                    0.1,
                    (0, 0, 0.03 + 0.06 * i),
                    (0.043, 0.043, 0.03),
                )
            self.primitive("Table", NAVY, (0.07, 0, -0.009), half=(0.26, 0.14, 0.009))
        elif name == "tumble":
            body("Free block", TEAL, 0.24, (0, 0, 0.18), (0.135, 0.049, 0.026))
            b = self.bodies[0]
            b.angular_momentum[1] = 10 * b.inertia[1]
            self.mark = self.primitive(
                "End marker", GOLD, (0.11, 0, 0.18), half=(0.01, 0.0495, 0.0265)
            )
        else:
            a = 0.32
            self.R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
            center = np.array([0.2, 0, 0.105])
            half = (0.3, 0.08, 0.01)
            self.scene = StaticScene([Fixed(center, half_extents=half, rotation=self.R)])
            self.primitive("Incline", TEAL, center, half=half).rotation = self.R
            body("Ball", GOLD, 0.12, center + self.R @ [-0.225, 0, 0.042], radius=0.032)
            self.primitive("Support", NAVY, (-0.045, 0, 0.08), half=(0.025, 0.074, 0.08))

    def advance(self, u):
        dt = 0.002
        loads = np.zeros((len(self.bodies), 3))
        torques = np.zeros_like(loads)
        gravity = (0, 0, -9.81)
        if self.name == "dominoes":
            torques[0, 1] = u
        elif self.name == "friction":
            loads[:, 0] = u
        elif self.name == "tumble":
            torques[0, 0] = u
            gravity = (0, 0, 0)
        elif self.name == "ramp":
            loads[0] = -u * self.R[:, 0]
        else:
            loads[0, 0] = u
        for _ in range(20):
            hits = step_bodies(
                self.bodies,
                dt,
                forces=loads,
                torques=torques,
                gravity=gravity,
                scene=self.scene,
                floor=0,
                floor_friction=self.mu,
                iterations=28,
            )
        self.contacts = [
            {
                "a": self.moving[h.body].name,
                "b": self.moving[h.other].name
                if h.other is not None
                else ("Incline" if h.fixed is not None else "Floor"),
                "point": h.point.tolist(),
                "force": (h.impulse / dt).tolist(),
            }
            for h in hits
        ]
        for p, b in zip(self.moving, self.bodies, strict=True):
            p.position = b.position
            p.rotation = b.rotation
        if self.name == "tumble":
            self.mark.position = b.position + b.rotation[:, 0] * 0.11
            self.mark.rotation = b.rotation

    def measure(self):
        b = self.bodies[0]
        if self.name == "friction":
            return dict(
                zip(
                    ("smooth_mm", "medium_mm", "rough_mm"),
                    [v.position[0] * 1000 for v in self.bodies],
                    strict=True,
                )
            )
        if self.name == "stack":
            return {"base_mm": b.position[0] * 1000, "top_mm": self.bodies[-1].position[2] * 1000}
        if self.name == "tumble":
            return {
                "axis_z": b.rotation[2, 1],
                "spin_rad_s": np.linalg.norm(b._inverse_inertia() @ b.angular_momentum),
            }
        if self.name == "ramp":
            return {
                "position_mm": b.position[0] * 1000,
                "height_mm": b.position[2] * 1000,
                "speed_m_s": np.linalg.norm(b.velocity),
            }
        objects = self.bodies[1:] if self.name == "bowling" else self.bodies
        return {
            "fallen": sum(o.rotation[2, 2] < 0.8660254 for o in objects),
            "position_mm": b.position[0] * 1000,
        }
