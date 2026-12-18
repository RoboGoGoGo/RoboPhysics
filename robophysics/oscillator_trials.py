"""Bench experiments in forced vibration, isolation and wave transmission."""

from collections import deque

import numpy as np

from ._geometry import _Geometry
from .experiments import BLUE, GOLD, NAVY, RED, STEEL, TEAL, Experiment, Part
from .oscillator import Oscillator, connections


class Spring:
    """Helical wire following a pair of attachment points along one axis."""

    def __init__(self, bench, label, axis, start, end, radius, color, turns=6):
        self.axis = axis
        center = np.array(start, dtype=float)
        center[axis] = 0.0
        t = np.linspace(0, 1, turns * 10 + 1)[:, None]
        theta = 2 * np.pi * turns * t
        phi = np.arange(6) * np.pi / 3
        r = radius * (1 + 0.17 * np.cos(phi))
        a, b = (axis + 1) % 3, (axis + 2) % 3
        xyz = np.zeros((t.size, 6, 3))
        xyz[:, :, a] = r * np.cos(theta)
        xyz[:, :, b] = r * np.sin(theta)
        self.offset = 0.17 * radius * np.tile(np.sin(phi), t.size)
        self.fraction = np.repeat(t, 6)
        i = np.arange((t.size - 1) * 6)
        j = i // 6 * 6 + (i + 1) % 6
        faces = np.vstack([np.column_stack((i, i + 6, j)), np.column_stack((j, i + 6, j + 6))])
        self.part = Part(label, color, xyz.reshape(-1, 3), faces, center, dynamic=True)
        self.move(start[axis], end)
        bench.parts.append(self.part)

    def move(self, start, end):
        self.part.xyz[:, self.axis] = start + self.fraction * (end - start) + self.offset


class Bench(Experiment):
    def cylinder(self, label, color, center, axis, radius, half):
        geometry = _Geometry()
        end = half * np.eye(3)[axis]
        geometry.spindle(1, -end, end, [(0, radius), (1, radius)], (0, 0, 0), segments=36)
        xyz, _, faces, _, _ = geometry.pack()
        part = Part(label, color, xyz, faces, np.array(center, dtype=float))
        self.parts.append(part)
        return part

    def track(self, y, index):
        self.primitive(f"Track {index}", NAVY, (0, y, 0.009), half=(0.218, 0.048, 0.009))
        for i, d in enumerate((-0.022, 0.022)):
            self.cylinder(f"Rail {index}.{i}", STEEL, (0, y + d, 0.026), 0, 0.005, 0.201)

    def rotor(self, label, color, x, radius=0.072):
        center = (x, 0, 0.103)
        self.cylinder(label, color, center, 0, radius, 0.014)
        self.cylinder(label + " hub", NAVY, center, 0, 0.018, 0.019)
        return self.primitive(label + " index", GOLD, center, half=(0.016, 0.006, 0.45 * radius))

    @staticmethod
    def turn(marker, angle, radius=0.072):
        c, s = np.cos(angle), np.sin(angle)
        marker.rotation[:] = [[1, 0, 0], [0, c, -s], [0, s, c]]
        marker.position[1:] = (-s * 0.55 * radius, 0.103 + c * 0.55 * radius)


class Vibration(Bench):
    hz = 50
    substeps = 10
    controls = {
        "resonance": ("drive frequency", 0, 8, "Hz"),
        "absorber": ("drive frequency", 0, 8, "Hz"),
        "beats": ("left pulse", 0, 3, "N"),
        "isolation": ("base frequency", 0, 9, "Hz"),
        "shock": ("pulse force", 0, 4, "N"),
        "rocking": ("edge force", 0, 1.2, "N"),
        "wave": ("pulse amplitude", 0, 0.06, "N"),
        "torsion": ("drive torque", 0, 0.045, "N m"),
    }

    def __init__(self, name, hz):
        super().__init__(name, hz)
        self.sample = 0
        self.peak = self.phase = self.base = self.drive = self.acceleration = 0.0
        self.history = deque(maxlen=hz // 2)
        self.platform_work = self.platform_loss = 0.0
        if name in ("resonance", "absorber", "beats"):
            self._rail()
        elif name in ("isolation", "rocking", "shock"):
            self._vertical()
        elif name == "wave":
            # Small transverse motion of a pre-tensioned string.
            n = 17
            k = 8.0
            links = [(i, i + 1, k) for i in range(n - 1)] + [(0, None, k), (n - 1, None, k)]
            self.system = Oscillator([0.003] * n, connections(n, links), [0.001] * n)
            self.spacing = 0.026
            self.beads = []
            self.primitive("Base", NAVY, (0, 0, 0.008), half=(0.26, 0.056, 0.008))
            for i in range(n + 2):
                x = (i - (n + 1) / 2) * self.spacing
                if i in (0, n + 1):
                    self.primitive(f"Post {i}", STEEL, (x, 0, 0.068), half=(0.007, 0.016, 0.056))
                else:
                    color = RED if i == 1 else (GOLD if i == n - 2 else TEAL)
                    self.beads.append(
                        self.primitive(f"Mass {i}", color, (x, 0, 0.11), radius=0.009)
                    )
            self.segments = [
                self.cylinder(f"Link {i}", NAVY, (0, 0, 0.11), 0, 0.002, 0.013)
                for i in range(n + 1)
            ]
        else:
            self.system = Oscillator(
                [0.0004, 0.0012],
                connections(2, [(0, 1, 0.044)]),
                connections(2, [(0, 1, 0.001), (1, None, 0.0015)]),
            )
            self.primitive("Base", NAVY, (0, 0, 0.009), half=(0.205, 0.085, 0.009))
            self.cylinder("Shaft", STEEL, (0, 0, 0.103), 0, 0.012, 0.196)
            self.markers = []
            for side, x in enumerate((-0.102, 0.102)):
                self.primitive(
                    f"Bearing {side + 1}", STEEL, (1.7 * x, 0, 0.064), half=(0.015, 0.026, 0.059)
                )
                self.markers.append(self.rotor(("Driver", "Flywheel")[side], (TEAL, RED)[side], x))
        self.sync()

    def _rail(self):
        name = self.name
        self.track(0.067 if name == "absorber" else 0, 1)
        if name == "beats":
            k = connections(2, [(0, None, 64), (0, 1, 13), (1, None, 64)])
            self.system = Oscillator([0.1, 0.1], k, [0.026, 0.026])
            self.track_y = [0.0, 0.0]
        elif name == "absorber":
            f = (2 * np.pi * 4) ** 2
            self.system = Oscillator(
                [0.12, 0.12, 0.036],
                connections(3, [(0, None, 0.12 * f), (1, None, 0.12 * f), (1, 2, 0.036 * f)]),
                connections(3, [(0, None, 0.65), (1, None, 0.65), (1, 2, 0.04)]),
            )
            self.track(-0.067, 2)
            self.track_y = [0.067, -0.067, -0.067]
        else:
            self.system = Oscillator([0.16], [0.16 * (2 * np.pi * 4) ** 2], [0.52])
            self.track_y = [0.0]
        self.rest = {
            "beats": [-0.074, 0.074],
            "absorber": [-0.045, -0.045, 0.095],
            "resonance": [0.0],
        }[name]
        self.sleds = []
        self.coils = []
        for i, (x, y) in enumerate(zip(self.rest, self.track_y, strict=True)):
            aux = name == "absorber" and i == 2
            self.sleds.append(
                self.primitive(
                    ("Carriage", "Second carriage", "Absorber")[i],
                    (RED, TEAL, GOLD)[i],
                    (x, y, 0.054),
                    half=(0.024, 0.033, 0.024),
                )
            )
            left = -0.19 if i == 0 or (name == "absorber" and i == 1) else self.rest[i - 1] + 0.024
            if left == -0.19:
                self.primitive(
                    f"Anchor {i + 1}", STEEL, (-0.198, y, 0.052), half=(0.008, 0.037, 0.034)
                )
            color = BLUE if aux else GOLD
            self.coils.append(
                Spring(self, f"Spring {i + 1}", 0, (left, y, 0.054), x - 0.024, 0.012, color)
            )
        if name == "beats":
            self.primitive("End anchor", STEEL, (0.198, 0, 0.052), half=(0.008, 0.037, 0.034))
            self.coils.append(Spring(self, "End spring", 0, (0.098, 0, 0.054), 0.19, 0.012, GOLD))

    def _vertical(self):
        name = self.name
        self.primitive("Base", NAVY, (0, 0, 0.011), half=(0.146, 0.061, 0.011))
        if name == "rocking":
            # Heave and pitch about the center of mass, with two elastic supports.
            arms = np.array([[1, 0.083], [1, -0.083]])
            self.system = Oscillator(
                [0.32, 0.0015],
                arms.T @ np.diag([82, 53]) @ arms,
                arms.T @ np.diag([0.38, 0.27]) @ arms,
            )
            self.plate = self.primitive("Platform", TEAL, (0, 0, 0.155), half=(0.122, 0.048, 0.012))
            self.tip = self.primitive(
                "Load point", RED, (-0.1, 0, 0.174), half=(0.015, 0.019, 0.007)
            )
        elif name == "isolation":
            self.system = Oscillator([0.18], [64], [1.15])
            self.plate = self.primitive(
                "Isolated payload", TEAL, (0, 0, 0.19), half=(0.108, 0.048, 0.024)
            )
            self.shaker = self.primitive("Shaker", RED, (0, 0, 0.053), half=(0.112, 0.049, 0.009))
            self.cylinder("Piston housing", STEEL, (0, 0, 0.026), 2, 0.022, 0.006)
            self.rod = self.cylinder("Piston", NAVY, (0, 0, 0.0315), 2, 0.016, 0.014)
        else:
            self.system = Oscillator(
                [0.14, 0.08],
                connections(2, [(0, None, 168), (0, 1, 88)]),
                connections(2, [(0, None, 1.4), (0, 1, 0.68)]),
            )
            self.plate = self.primitive("Mount", RED, (0, 0, 0.115), half=(0.114, 0.048, 0.013))
            self.sensor = self.primitive("Sensor", TEAL, (0, 0, 0.24), half=(0.101, 0.042, 0.022))
        self.coils = [
            Spring(self, f"Spring {i}", 2, (x, 0, 0.022), 0.15, 0.017, GOLD)
            for i, x in enumerate((-0.083, 0.083))
        ]
        if name == "shock":
            self.upper = Spring(self, "Sensor spring", 2, (0, 0, 0.128), 0.218, 0.026, BLUE)

    def advance(self, u):
        s = self.system
        dt = 1 / (self.hz * self.substeps)
        for i in range(self.substeps):
            force = np.zeros(s.size)
            t = (self.sample + (i + 0.5) / self.substeps) / self.hz
            if self.name in ("resonance", "absorber", "isolation"):
                angle = 2 * np.pi * dt * u
                force[0] = 0.52 * np.sin(self.phase + 0.5 * angle)
                self.phase += angle
                if self.name == "absorber":
                    force[1] = force[0]
                elif self.name == "isolation":
                    base = 0.012 * np.sin(self.phase)
                    rate = (base - self.base) / dt
                    force[0] = 64 * 0.5 * (base + self.base) + 1.15 * rate
            elif self.name == "wave":
                force[0] = u * np.sin(np.pi * t / 0.1) if t < 0.1 else 0.0
            elif self.name == "rocking":
                force[:] = [-u, -0.1 * u]
            else:
                stop = {"beats": 0.03, "shock": 0.03, "torsion": 0.1}[self.name]
                force[0] = u if t < stop else 0.0
            self.drive = force[0]
            velocity = s.v[-1]
            mid = s.step(dt, force)
            if self.name == "isolation":
                # Use actual relative extension and speed to measure shaker
                # work and damper loss at the moving attachment.
                gap = 0.5 * (base + self.base) - s.q[0] + 0.5 * dt * mid[0]
                self.drive = 64 * gap + 1.15 * (rate - mid[0])
                self.platform_work += dt * self.drive * rate
                self.platform_loss += dt * 1.15 * (rate - mid[0]) ** 2
                self.base = base
            elif self.name == "shock":
                self.acceleration = max(self.acceleration, abs((s.v[-1] - velocity) / dt))
            self.peak = max(self.peak, abs(self.output()))
        self.sample += 1
        if self.name == "absorber":
            self.history.append(s.q[:2] ** 2)
        self.sync()

    def output(self):
        q = self.system.q
        if self.name == "torsion":
            return q[0] - q[1]
        if self.name == "wave":
            return q[-3]
        return q[0] if self.name in ("resonance", "isolation") else q[1]

    def sync(self):
        q = self.system.q
        if self.name in ("resonance", "absorber", "beats"):
            x = self.rest + q
            for i, (cart, coil) in enumerate(zip(self.sleds, self.coils[: len(x)], strict=True)):
                cart.position[0] = x[i]
                left = -0.19 if i == 0 or (self.name == "absorber" and i == 1) else x[i - 1] + 0.024
                coil.move(left, x[i] - 0.024)
            if self.name == "beats":
                self.coils[2].move(x[1] + 0.024, 0.19)
        elif self.name == "torsion":
            for theta, marker in zip(q, self.markers, strict=True):
                self.turn(marker, theta)
        elif self.name == "wave":
            for bead, z in zip(self.beads, q, strict=True):
                bead.position[2] = 0.11 + z
            h = np.r_[0, q, 0]
            for i, link in enumerate(self.segments):
                link.position[:] = ((i - 8.5) * self.spacing, 0, 0.11 + (h[i] + h[i + 1]) / 2)
                angle = np.arctan2(h[i + 1] - h[i], self.spacing)
                c, s = np.cos(angle), np.sin(angle)
                link.rotation[:] = [[c, 0, -s], [0, 1, 0], [s, 0, c]]
        elif self.name == "isolation":
            self.plate.position[2] = 0.19 + q[0]
            self.shaker.position[2] = 0.053 + self.base
            self.rod.position[2] = 0.0315 + self.base
            for spring in self.coils:
                spring.move(0.062 + self.base, 0.166 + q[0])
        elif self.name == "shock":
            self.plate.position[2] = 0.115 + q[0]
            self.sensor.position[2] = 0.24 + q[1]
            for spring in self.coils:
                spring.move(0.022, 0.102 + q[0])
            self.upper.move(0.128 + q[0], 0.218 + q[1])
        else:
            c, s = np.cos(q[1]), np.sin(q[1])
            self.plate.position[2] = 0.155 + q[0]
            self.plate.rotation[:] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
            self.tip.position[:] = self.plate.position + self.plate.rotation @ [-0.1, 0, 0.019]
            self.tip.rotation[:] = self.plate.rotation
            for spring, x in zip(self.coils, (-0.083, 0.083), strict=True):
                spring.move(0.022, 0.143 + q[0] - x * q[1])

    def measure(self):
        s = self.system
        q = s.q
        state = {
            "energy_mJ": s.energy() * 1000,
            "work_mJ": s.work * 1000,
            "heat_mJ": s.dissipated * 1000,
        }
        if self.name in ("rocking", "torsion"):
            state.update(twist_deg=np.rad2deg(self.output()), peak_twist_deg=np.rad2deg(self.peak))
        else:
            state.update(output_mm=1000 * self.output(), peak_motion_mm=1000 * self.peak)
        if self.name == "isolation":
            energy = 0.5 * 0.18 * s.v[0] ** 2 + 0.5 * 64 * (q[0] - self.base) ** 2
            state.update(
                work_mJ=1000 * self.platform_work,
                heat_mJ=1000 * self.platform_loss,
                energy_mJ=energy * 1000,
                base_mm=self.base * 1000,
            )
        elif self.name == "absorber":
            bare, fitted = np.sqrt(np.mean(self.history, axis=0)) if self.history else (0.0, 0.0)
            state.update(
                bare_mm=q[0] * 1000,
                aux_mm=q[2] * 1000,
                bare_rms_mm=bare * 1000,
                fitted_rms_mm=fitted * 1000,
                reduction_pct=100 * (1 - fitted / bare) if bare > 1e-8 else 0.0,
            )
        elif self.name == "wave":
            state.update(mid_mm=q[len(q) // 2] * 1000, first_mm=q[0] * 1000)
        elif self.name == "torsion":
            state.update(motor_rad_s=s.v[0], wheel_rad_s=s.v[1], torque_Nm=self.drive)
        elif self.name == "shock":
            state.update(mount_mm=q[0] * 1000, peak_acceleration=self.acceleration)
        elif self.name == "rocking":
            state.update(heave_mm=q[0] * 1000)
        elif self.name == "beats":
            state.update(first_mm=q[0] * 1000)
        if self.name != "torsion":
            state["drive_N"] = self.drive
        return state
