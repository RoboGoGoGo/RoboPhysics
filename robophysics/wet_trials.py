"""Water transfers momentum to free solids, cloth and jointed tools."""

import numpy as np

from .contact import Sphere, step_liquid
from .experiments import GOLD, NAVY, RED, STEEL, TEAL, Part, sliders
from .liquid import Liquid
from .material_trials import Tank, _grid
from .rigid import Body, step_bodies
from .sheet import Material, Sheet


class WetExperiment(Tank):
    """Record water reaction and inventory in a closed tank."""

    def __init__(self, name, hz):
        super().__init__(name, hz)
        self.sample = 0
        self.exchange = np.zeros(3)
        self.force = np.zeros(3)
        self.peak = 0.0

    def advance(self, u):
        impulse = np.zeros(3)
        dt = 1 / (self.hz * self.substeps)
        for i in range(self.substeps):
            impulse += self._step(u, dt, self.sample == i == 0)
        self.force = impulse * self.hz
        self.exchange += impulse
        self.peak = max(self.peak, np.linalg.norm(self.force))
        self.sample += 1
        if hasattr(self, "body"):
            self.target.position[:] = self.body.position
            self.target.rotation[:] = self.body.rotation

    def measure(self):
        w = self.water
        return {
            "wet_N": np.linalg.norm(self.force),
            "peak_wet_N": self.peak,
            "transfer_mNs": 1e3 * np.linalg.norm(self.exchange),
            "water_ml": w.mass * 1e6 / w.density,
            "dilation_pct": 100 * (w.ratio.mean() - 1),
            "speed_m_s": np.linalg.norm(w.v, axis=1).max(),
        }

    def solid(self, name, mass, center, *, half=None, radius=None):
        self.body = Body(mass, center, half_extents=half, radius=radius)
        self.target = self.primitive(name, GOLD, center, half=half, radius=radius)


class JetTest(WetExperiment):
    hz = 500
    substeps = 8
    controls = {
        "waterbrake": ("drive force", 0, 10, "N"),
        "jetspin": ("launch speed", 0, 1.2, "m/s"),
        "liftfilm": ("launch speed", 0, 1.1, "m/s"),
        "shield": ("launch speed", 0, 1.25, "m/s"),
    }

    def __init__(self, name, hz):
        super().__init__(name, hz)
        self.gravity = (0.0, 0.0, 0.0)
        self.spin_impulse = 0.0
        spacing = 0.005
        cells = (22, 20, 20)
        if name == "waterbrake":
            water = _grid((8, 8, 8), (0.08, 0.08, 0.08), spacing)
            self.solid("Striker", 0.064, (0.05, 0.10, 0.10), half=(0.02, 0.03, 0.03))
        elif name == "jetspin":
            water = np.vstack(
                [
                    _grid((6, 6, 6), (0.055, 0.05, 0.085), spacing),
                    _grid((6, 6, 6), (0.135, 0.12, 0.085), spacing),
                ]
            )
            self.solid("Paddle", 0.05, (0.11, 0.10, 0.10), half=(0.012, 0.06, 0.025))
        else:
            i, j = np.indices((9, 9)).reshape(2, -1)
            k = (9 * i + j)[(i < 8) & (j < 8)]
            faces = (k[:, None, None] + np.array([[0, 9, 1], [1, 9, 10]])).reshape(-1, 3)
            if name == "liftfilm":
                water = _grid((8, 8, 8), (0.09, 0.08, 0.04), spacing)
                x = np.column_stack((0.05 + 0.015 * i, 0.04 + 0.015 * j, np.full(len(i), 0.09)))
                self.axis = 2
            else:
                self.gravity = (0.0, 0.0, -9.81)
                water = _grid((8, 8, 8), (0.045, 0.08, 0.085), spacing)
                x = np.column_stack((np.full(len(i), 0.105), 0.04 + 0.015 * i, 0.04 + 0.015 * j))
                self.axis = 0
                self.primitive("Clamp", NAVY, (0.105, 0.10, 0.165), half=(0.007, 0.068, 0.005))
            self.sheet = Sheet(x, faces, Material(0.55, 0.0006, 1500.0, 0.0003))
            if name == "shield":
                self.sheet.pinned[:] = j == 8
            self.home = x[:, self.axis].copy()
            self.parts.append(Part("Membrane", GOLD, self.sheet.x, faces, dynamic=True))
        self.water = Liquid(water, spacing**3, cells, 0.01, tensile_limit=1000)
        self.tank()

    def _step(self, u, dt, first):
        if first:
            if self.name == "jetspin":
                self.water.v[:, 0] = np.where(self.water.x[:, 0] < 0.11, u, -u)
            elif self.name in ("liftfilm", "shield"):
                self.water.v[:, self.axis] = u
        if self.name in ("liftfilm", "shield"):
            self.sheet.step(dt, liquid=self.water, gravity=self.gravity)
            return self.sheet.liquid_impulses.sum(0)
        drive = u if self.name == "waterbrake" and self.sample < 5 else 0.0
        step_bodies(
            [self.body], dt, gravity=self.gravity, forces=[[drive, 0, 0]], liquid=self.water
        )
        impulse = self.water.body_impulses[0]
        self.spin_impulse += impulse[5]
        return impulse[:3]

    def measure(self):
        result = super().measure()
        if self.name == "waterbrake":
            result.update(striker_m_s=self.body.velocity[0], water_m_s=self.water.v[:, 0].mean())
        elif self.name == "jetspin":
            rotation = self.body.rotation
            result.update(
                yaw_deg=np.rad2deg(np.arctan2(rotation[1, 0], rotation[0, 0])),
                angular_uNms=self.spin_impulse * 1e6,
                turn_rad_s=(self.body._inverse_inertia() @ self.body.angular_momentum)[2],
            )
        else:
            delta = self.sheet.x[:, self.axis] - self.home
            result.update(
                film_mm=1000 * delta[len(delta) // 2],
                edge_mm=1000 * delta[::9].mean(),
                film_m_s=self.sheet.v[len(delta) // 2, self.axis],
            )
        return result


class BasinTest(WetExperiment):
    hz = 100
    substeps = 25
    controls = {
        "entry": ("launch force", 0, 2.6, "N"),
        "raft": ("edge force", 0, 0.9, "N"),
        "oar": ("drive force", 0, 1.5, "N"),
        "relay": ("launch force", 0, 2.2, "N"),
    }

    def __init__(self, name, hz):
        super().__init__(name, hz)
        cells = (20, 6, 11)
        depth = 7
        if name in ("entry", "raft"):
            cells = (16, 10, 14)
            depth = 8
        points = _grid((2 * cells[0], 2 * cells[1], depth))
        if name == "entry":
            self.solid("Ball", 0.055, (0.128, 0.08, 0.16), radius=0.034)
            self.low = self.body.position[2]
        elif name == "raft":
            self.solid("Float", 0.08, (0.128, 0.08, 0.083), half=(0.045, 0.035, 0.018))
            self.marker = self.primitive(
                "Load point", RED, (0.163, 0.08, 0.103), half=(0.006, 0.012, 0.002)
            )
            self.tilt = 0.0
        else:
            count = 1 if name == "oar" else 2
            self.arm = sliders([0] * count, [[1, 0, 0]] * count, [0.08, 0.018][:count], -9.81)
            self.q = np.zeros(count)
            self.v = np.zeros(count)
            self.limits = [[-0.01, 0.23]] if count == 1 else [[-0.01, 0.083], [-0.01, 0.066]]
            self.receiver = 0.0
            self.driver = 0.0
            self.spheres = []
            self.tools = []
            self.primitive("Rail", NAVY, (0.16, 0.048, 0.163), half=(0.15, 0.007, 0.006))
            for i, x in enumerate((0.05, 0.206)[:count]):
                center = (x, 0.048, 0.056)
                points = points[np.linalg.norm(points - center, axis=1) >= 0.029]
                self.spheres.append(Sphere(1 + i, center, 0.029))
                name_tag = "Driver" if i == 0 else "Receiver"
                self.tools.append(
                    (
                        self.primitive(name_tag, GOLD if i == 0 else TEAL, center, radius=0.029),
                        self.primitive(
                            name_tag + " rod", STEEL, (x, 0.048, 0.119), half=(0.004, 0.004, 0.039)
                        ),
                        self.primitive(
                            name_tag + " carriage",
                            RED if i == 0 else TEAL,
                            (x, 0.048, 0.163),
                            half=(0.015, 0.012, 0.011),
                        ),
                    )
                )
        self.water = Liquid(
            points, 0.008**3, cells, 0.016, bed_drag=0.08, tensile_limit=1000, residual_time=0.002
        )
        self.tank()

    def _step(self, u, dt, first):
        if self.name in ("oar", "relay"):
            effort = np.zeros_like(self.q)
            if self.name == "oar" or self.sample < 5:
                effort[0] = u
            self.q, self.v, hits = step_liquid(
                self.arm,
                self.q,
                self.v,
                effort,
                dt,
                self.water,
                self.spheres,
                limits=self.limits,
                iterations=1,
            )
            self.driver += hits[0, 0]
            if self.name == "relay":
                self.receiver += hits[1, 0]
            return hits.sum(0)
        drive = u if self.sample < (2 if self.name == "entry" else 4) else 0.0
        forces = np.array([[0.0, 0.0, -drive]])
        torque = np.zeros_like(forces)
        if self.name == "raft":
            torque[0] = np.cross(self.body.rotation @ [0.035, 0, 0.018], forces[0])
        step_bodies([self.body], dt, floor=0.0, forces=forces, torques=torque, liquid=self.water)
        if self.name == "entry":
            self.low = min(self.low, self.body.position[2])
        else:
            self.tilt = max(self.tilt, abs(self.pitch()))
        return self.water.body_impulses[0, :3]

    def pitch(self):
        z = self.body.rotation[:, 2]
        return np.rad2deg(np.arctan2(z[0], z[2]))

    def advance(self, u):
        super().advance(u)
        if self.name == "raft":
            self.marker.position[:] = self.body.position + self.body.rotation @ [0.035, 0, 0.02]
            self.marker.rotation[:] = self.body.rotation
        if self.name in ("oar", "relay"):
            for q, sphere, tools in zip(self.q, self.spheres, self.tools, strict=True):
                for tool in tools:
                    tool.position[0] = sphere.center[0] + q

    def measure(self):
        result = super().measure()
        result.update(crest_mm=self.water.x[:, 2].max() * 1e3)
        if self.name in ("entry", "raft"):
            result.update(
                solid_mm=self.body.position[2] * 1e3,
                vertical_m_s=self.body.velocity[2],
                upward_N=self.force[2],
            )
            if self.name == "raft":
                result.update(pitch_deg=self.pitch(), max_pitch_deg=self.tilt)
            else:
                result.update(low_mm=self.low * 1e3)
        else:
            result.update(
                driver_mm=self.q[0] * 1e3, driver_m_s=self.v[0], drag_mNs=-self.driver * 1000
            )
            if self.name == "relay":
                result.update(receiver_mm=self.q[1] * 1e3, received_mNs=self.receiver * 1000)
        return result
