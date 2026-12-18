"""Water, elastic structures and robot load paths in a shared timestep."""

import numpy as np

from .contact import Sphere, step_elastic
from .elastic import Elastic, Maxwell, SoftBody
from .elastic_trials import ElasticExperiment
from .experiments import GOLD, NAVY, RED, STEEL, TEAL, sliders
from .liquid import Liquid
from .material_trials import Tank, _grid
from .sensors import mass_from_motion
from .visco_trials import ZERO, _ramp, _weights

G = (0, 0, -9.81)


def _rubber(size, counts, origin):
    return SoftBody.block(
        size,
        counts,
        Elastic(850, 5500, 16500),
        origin=origin,
        split="alternating",
        branches=[Maxwell(0.004, 3600, 8200)],
    )


class WetRubber(ElasticExperiment, Tank):
    hz = 250

    def _water(self, points, cells, dx=0.01):
        self.water = Liquid(
            points, (dx / 2) ** 3, cells, dx, tensile_limit=1000, residual_time=0.002
        )
        self.tank()
        self.cloud.radius = dx * 0.275
        self.sample = 0
        self.time = self.peak = self.force = self.load = 0.0
        self.transfer = np.zeros(3)
        self.substeps = int(np.ceil(1 / self.hz / min(dx * 0.025, self.pad.max_dt)))

    def advance(self, u):
        dt = 1 / self.hz / self.substeps
        impulse = np.zeros(3)
        reaction = 0.0
        for step in range(self.substeps):
            reaction += self._step(u, dt, self.sample == step == 0)
            impulse += self.pad.liquid_impulses.sum(0)
            self.time += dt
        self.force = np.linalg.norm(impulse) * self.hz
        self.load = reaction * self.hz
        self.transfer += impulse
        self.peak = max(self.peak, self.force)
        self.sample += 1
        self._finish()

    def measure(self):
        w = self.water
        return {
            "wet_N": self.force,
            "peak_wet_N": self.peak,
            "transfer_mNs": np.linalg.norm(self.transfer) * 1000,
            "stress_kPa": self.stress(),
            "loss_mJ": self.pad.dissipated * 1000,
            "water_ml": w.mass / w.density * 1e6,
            "dilation_pct": 100 * (w.ratio.mean() - 1),
        }


class WetImpact(WetRubber):
    controls = {
        "touchjet": ("water speed", 0, 1.1, "m/s"),
        "twistflow": ("jet speed", 0, 1.1, "m/s"),
        "deflector": ("drop speed", 0, 1.0, "m/s"),
        "hammer": ("slug speed", 0, 1.0, "m/s"),
    }

    def __init__(self, name, hz):
        super().__init__(name, hz)
        self.moment = self.peak_load = self.turn = 0.0
        if name == "touchjet":
            cells = (24, 20, 20)
            points = _grid((8, 8, 8), (0.034, 0.08, 0.08), 0.005)
            self.pad = _rubber((0.02, 0.07, 0.07), (2, 4, 4), (0.094, 0.065, 0.065))
            self.arm = sliders([0], [[1, 0, 0]], [0.055], 0)
            self.q, self.v = np.zeros(1), np.zeros(1)
            self.probe = Sphere(1, (0.127, 0.10, 0.10), 0.013, 0.0)
            self.ball = self.primitive("Probe", RED, self.probe.center, radius=self.probe.radius)
            self.stem = self.primitive(
                "Shaft", STEEL, (0.173, 0.10, 0.10), half=(0.038, 0.004, 0.004)
            )
            self.primitive("Guide", NAVY, (0.187, 0.10, 0.056), half=(0.012, 0.014, 0.056))
        elif name == "twistflow":
            cells = (22, 22, 18)
            points = np.vstack(
                [
                    _grid((8, 5, 6), (0.041, 0.068, 0.086), 0.005),
                    _grid((8, 5, 6), (0.139, 0.127, 0.086), 0.005),
                ]
            )
            self.pad = _rubber((0.02, 0.1, 0.10), (2, 6, 6), (0.1, 0.06, 0.025))
            self.pad.pinned[:] = self.pad.x[:, 2] == 0.025
            self.primitive("Root", NAVY, (0.11, 0.11, 0.0125), half=(0.017, 0.055, 0.0125))
            top = np.isclose(self.pad.x[:, 2], 0.125)
            self.near = top & np.isclose(self.pad.x[:, 1], 0.06)
            self.far = top & np.isclose(self.pad.x[:, 1], 0.16)
        elif name == "deflector":
            cells = (26, 24, 22)
            points = _grid((8, 8, 8), (0.088, 0.10, 0.14), 0.005)
            angle = np.deg2rad(32)
            c, s = np.cos(angle), np.sin(angle)
            R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
            center = np.array([0.108, 0.12, 0.10])
            local = _rubber((0.14, 0.10, 0.02), (8, 6, 2), (-0.07, -0.05, -0.02))
            self.pad = SoftBody(
                local.x @ R.T + center, local.cells, local.material, branches=local.branches
            )
            self.pad.pinned[:] = local.x[:, 2] == -0.02
            plate = self.primitive(
                "Backing", NAVY, center - 0.024 * R[:, 2], half=(0.074, 0.054, 0.004)
            )
            plate.rotation[:] = R
            self.primitive(
                "Pedestal", STEEL, (plate.position[0], 0.12, 0.0375), half=(0.006, 0.04, 0.0375)
            )
        else:
            cells = (17, 4, 4)
            points = _grid((16, 8, 8), (0.02, 0, 0), 0.005)
            self.pad = _rubber((0.02, 0.05, 0.05), (2, 4, 4), (0.115, -0.005, -0.005))
            self.pad.pinned[:] = np.isclose(self.pad.x[:, 0], 0.135)
            self.front = np.isclose(self.pad.x[:, 0], 0.115)
            self.primitive("Stop", NAVY, (0.141, 0.02, 0.02), half=(0.006, 0.03, 0.03))
        self.solid("Rubber", GOLD, self.pad)
        self._water(points, cells)

    def _step(self, u, dt, first):
        b, w = self.pad, self.water
        if first:
            if self.name == "twistflow":
                w.v[:, 0] = np.where(w.x[:, 0] < 0.11, u, -u)
            elif self.name == "deflector":
                w.v[:, 2] = -u
            else:
                w.v[:, 0] = u
        if self.name == "touchjet":
            self.q, self.v, hits = step_elastic(
                self.arm, self.q, self.v, [0.0], dt, b, [self.probe], iterations=5, liquid=w
            )
            self.ball.position[0] = 0.127 + self.q[0]
            self.contacts = []
            if hits:
                impulse = sum(h.impulse for h in hits)
                normal = np.average(
                    [h.normal for h in hits],
                    axis=0,
                    weights=[np.linalg.norm(h.impulse) for h in hits],
                )
                self.contacts.append(
                    {
                        "a": "Rubber",
                        "b": "Probe",
                        "force": (impulse / dt).tolist(),
                        "point": (self.ball.position + self.probe.radius * normal).tolist(),
                    }
                )
                return -impulse[0]
            return 0.0
        support = b.step(dt, liquid=w, gravity=G if self.name == "deflector" else ZERO)
        if self.name == "twistflow":
            self.moment += np.cross(b.rest - [0.11, 0.11, 0.025], support)[:, 2].sum()
        return -support[:, 0].sum()

    def _finish(self):
        self.peak_load = max(self.peak_load, self.load)
        if self.name == "touchjet":
            self.stem.position[0] = 0.173 + self.q[0]
        elif self.name == "twistflow":
            delta = self.pad.x[self.far].mean(0) - self.pad.x[self.near].mean(0)
            self.turn = np.rad2deg(np.arctan2(-delta[0], delta[1]))

    def measure(self):
        v = super().measure()
        v.update(water_m_s=self.water.v[:, 0].mean())
        if self.name == "touchjet":
            v.update(
                probe_mm=1000 * self.q[0],
                probe_m_s=self.v[0],
                reaction_N=self.load,
                peak_N=self.peak_load,
            )
        elif self.name == "twistflow":
            v.update(twist_deg=self.turn, root_uNms=-1e6 * self.moment)
        elif self.name == "deflector":
            v.update(diverted_mm=(self.water.x[:, 0].mean() - 0.108) * 1000)
        else:
            v.update(
                compression_mm=1000 * (self.pad.x[self.front, 0].mean() - 0.115),
                reaction_N=self.load,
                peak_N=self.peak_load,
            )
        return v


class WetDrive(WetRubber):
    controls = {
        "softscale": ("extra 8 mL doses", 0, 10, "doses"),
        "splashpad": ("peak plate speed", 0, 0.9, "m/s"),
        "wetbeam": ("force per tip", 0, 1.35, "N"),
        "wetpaddle": ("carriage speed", 0, 0.42, "m/s"),
    }

    def __init__(self, name, hz):
        super().__init__(name, hz)
        self.stroke = self.rise = self.peak_lift = 0.0
        dx = 0.01
        if name == "softscale":
            cells = (4, 4, 17)
            points = _grid((8, 8, 1), (0, 0, 0.070), 0.005)
            self.pad = _rubber((0.05, 0.05, 0.02), (4, 4, 2), (-0.005, -0.005, 0.02))
            self.pad.pinned[:] = self.pad.x[:, 2] == 0.02
            self.primitive("Scale", NAVY, (0.02, 0.02, 0.01), half=(0.031, 0.031, 0.01))
            self.readings = []
            self.initial_height = points[:, 2].mean()
        elif name == "splashpad":
            cells = (27, 27, 20)
            points = _grid((8, 8, 8), (0.115, 0.115, 0.06), 0.005)
            self.pad = _rubber((0.09, 0.09, 0.03), (6, 6, 2), (0.09, 0.09, 0.03))
            self.pad.pinned[:] = self.pad.x[:, 2] == 0.03
            self.plate = self.primitive(
                "Piston", NAVY, (0.135, 0.135, 0.026), half=(0.048, 0.048, 0.004)
            )
            self.ram = self.primitive("Ram", STEEL, (0.135, 0.135, 0.007), half=(0.01, 0.01, 0.015))
        elif name == "wetbeam":
            cells = (23, 25, 21)
            points = _grid((6, 6, 6), (0.122, 0.061, 0.08), 0.005)
            for i, y in enumerate((0.076, 0.184)):
                part = _rubber((0.12, 0.05, 0.02), (8, 4, 2), (0.04, y - 0.025, 0.06))
                part.pinned[:] = part.x[:, 0] == 0.04
                self.primitive(f"Clamp {i + 1}", NAVY, (0.031, y, 0.045), half=(0.009, 0.03, 0.045))
                if i == 0:
                    self.pad = part
                else:
                    self.dry = part
                    self.solid("Dry beam", TEAL, part)
            self.tip = np.isclose(self.pad.x[:, 0], 0.16)
            self.weights = _weights(self.pad, self.tip)
            self.forces = np.zeros_like(self.pad.x)
        else:
            dx = 0.015
            cells = (12, 6, 10)
            points = _grid((24, 12, 6), spacing=dx / 2)
            lo = np.array([0.03, 0.0225, 0.03])
            size = np.array([0.03, 0.045, 0.075])
            points = points[~((points > lo) & (points < lo + size)).all(1)]
            self.pad = _rubber(size, (2, 4, 6), lo)
            self.pad.pinned[:] = np.isclose(self.pad.x[:, 2], 0.105)
            self.tip = np.isclose(self.pad.x[:, 2], 0.03)
            self.primitive("Track", NAVY, (0.09, 0.045, 0.126), half=(0.09, 0.006, 0.006))
            self.plate = self.primitive(
                "Carriage", TEAL, (0.045, 0.045, 0.116), half=(0.018, 0.026, 0.011)
            )
        self.solid("Rubber", GOLD, self.pad)
        self._water(points, cells, dx)

    def _step(self, u, dt, first):
        b, w = self.pad, self.water
        if self.name == "softscale":
            if first and round(u):
                w.emit(_grid((8, 8, round(u)), (0, 0, 0.075), 0.005))
                self.cloud.xyz = w.x
                self.initial_height = w.x[:, 2].mean()
            reaction = b.step(dt, liquid=w)
            return reaction[:, 2].sum() - dt * 9.81 * b.mass.sum()
        if self.name == "wetbeam":
            self.forces[:, 2] = self.weights * (u if self.sample < 5 else 0.0)
            self.dry.step(dt, gravity=ZERO, forces=self.forces)
            return b.step(dt, gravity=ZERO, forces=self.forces, liquid=w)[:, 2].sum()
        if self.name == "splashpad":
            phase = (self.time + dt / 2) / 0.032
            if phase < 1:
                self.stroke += u * dt * np.sin(np.pi * phase) ** 2
            b.targets[b.pinned, 2] = 0.03 + self.stroke
            return b.step(dt, liquid=w)[:, 2].sum()
        self.stroke += u * dt * _ramp((self.time + dt / 2) / 0.024)
        b.targets[b.pinned, 0] = b.rest[b.pinned, 0] + self.stroke
        return b.step(dt, liquid=w)[:, 0].sum()

    def _finish(self):
        if self.name == "softscale":
            self.readings.append(self.load)
        elif self.name == "splashpad":
            self.plate.position[2] = 0.026 + self.stroke
            self.ram.position[2] = 0.007 + self.stroke
            self.rise = self.water.x[:, 2].mean() - 0.08
            self.peak_lift = max(self.peak_lift, self.rise)
        elif self.name == "wetpaddle":
            self.plate.position[0] = 0.045 + self.stroke

    def measure(self):
        v = super().measure()
        if self.name == "softscale":
            rise = self.water.x[:, 2].mean() - self.initial_height
            tare = self.pad.mass.sum()
            support = self.pad.mass @ (self.pad.x - self.pad.rest)[:, 2] / tare
            estimate = None
            if self.readings:
                estimate = mass_from_motion(
                    self.readings, 1 / self.hz, rise, tare_mass=tare, tare_rise=support
                )
            v.update(
                load_N=self.load,
                apparent_g=np.mean(self.readings[-10:]) * 1000 / 9.81 if self.readings else 0.0,
                estimated_g=estimate * 1000 if estimate is not None else 0.0,
                observed=int(estimate is not None),
                water_shift_mm=rise * 1000,
                pad_shift_mm=support * 1000,
            )
        elif self.name == "splashpad":
            v.update(
                plate_mm=self.stroke * 1000, rise_mm=self.rise * 1000, apex_mm=self.peak_lift * 1000
            )
        elif self.name == "wetbeam":
            dry = (self.dry.x[self.tip, 2].mean() - 0.07) * 1000
            wet = (self.pad.x[self.tip, 2].mean() - 0.07) * 1000
            v.update(dry_mm=dry, wet_mm=wet, gap_tip_mm=dry - wet)
        else:
            travel = self.pad.x[self.tip, 0].mean() - 0.045
            v.update(
                carriage_mm=self.stroke * 1000,
                blade_mm=travel * 1000,
                lag_mm=(self.stroke - travel) * 1000,
                drive_N=self.load,
            )
        return v
