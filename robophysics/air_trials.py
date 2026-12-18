"""Pneumatic drives, thermal effects, check valves and a compliant jaw."""

import numpy as np

from ._geometry import _Geometry
from .elastic import SoftBody
from .experiments import BLUE, GOLD, NAVY, RED, STEEL, TEAL, Part
from .oscillator_trials import Bench, Spring
from .pneumatic import AIR, Chamber, Cylinder, Pneumatic, Reservoir, Valve
from .visco_trials import MEMORY, PAD


def _dial_rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _circuit(name):
    if name == "airlift":
        return Pneumatic(
            [Chamber(18e-6, conductance=0.1)],
            valves=[Valve(Reservoir(340000), 0, 0.65e-6)],
            cylinders=[Cylinder(0, 4e-4, 0.1, 2.5, stiffness=320, damping=15)],
        )
    if name == "meterout":
        return Pneumatic(
            [Chamber(15e-6), Chamber(13e-6)],
            valves=[Valve(Reservoir(290000), 0, 1.25e-6), Valve(1, AIR, 0.72e-6)],
            cylinders=[Cylinder(0, 4.5e-4, 0.12, 0.75, b=1, damping=18)],
        )
    if name == "vacuum":
        return Pneumatic(
            [Chamber(12e-6, conductance=0.04)],
            valves=[Valve(0, Reservoir(30000), 1.2e-6), Valve(AIR, 0, 0.2e-6)],
            cylinders=[
                Cylinder(
                    0, 4.5e-4, 0.058, 1.5, position=0.058, stiffness=200, neutral=0.058, damping=24
                )
            ],
        )
    if name == "airspring":
        return Pneumatic(
            [Chamber(12e-6), Chamber(12e-6, conductance=1.2)],
            cylinders=[Cylinder(i, 4e-4, 0.11, 0.5, position=0.065, damping=25) for i in range(2)],
        )
    if name == "cushion":
        return Pneumatic(
            [Chamber(8e-6)],
            valves=[Valve(0, AIR, 3.5e-6)],
            cylinders=[Cylinder(0, 5.4e-4, 0.11, 0.85, position=0.095, velocity=-1.35)],
        )
    if name == "tandem":
        return Pneumatic(
            [Chamber(15e-6), Chamber(15e-6)],
            valves=[Valve(0, 1, 3.6e-6)],
            cylinders=[
                Cylinder(0, 5e-4, 0.09, 0.45, position=0.075, damping=22),
                Cylinder(1, 3e-4, 0.09, 0.35, stiffness=250, damping=14),
            ],
        )
    if name == "compressor":
        return Pneumatic(
            [Chamber(9e-6, conductance=0.08), Chamber(80e-6, conductance=0.08)],
            valves=[Valve(AIR, 0, 4e-6, check=True), Valve(0, 1, 4e-6, check=True)],
            cylinders=[
                Cylinder(
                    0, 5e-4, 0.08, 0.25, position=0.08, neutral=0.08, stiffness=400, damping=10
                )
            ],
        )
    raise ValueError("Unknown air circuit")


class AirBench(Bench):
    hz = 100
    controls = {
        "airlift": ("supply opening", 0, 100, "%"),
        "meterout": ("exhaust opening", 0, 100, "%"),
        "vacuum": ("suction opening", 0, 100, "%"),
        "airspring": ("load per piston", 0, 22, "N"),
        "cushion": ("bleed opening", 0, 100, "%"),
        "tandem": ("driver force", 0, 24, "N"),
        "compressor": ("peak drive", 0, 65, "N"),
        "airclamp": ("supply (+) or vent (−)", -100, 100, "%"),
    }

    def __init__(self, name, hz):
        super().__init__(name, hz)
        self.time = self.peak = self.flow = 0.0
        self.substeps = 20
        if name == "airclamp":
            self._pad()
        else:
            self.system = _circuit(name)
        self.initial_mass = self.system.state.mass.copy()
        self._hardware()
        self._sync()

    def _pad(self):
        self.pad = SoftBody.block(
            (0.04,) * 3,
            (4,) * 3,
            PAD,
            origin=(-0.02, -0.02, 0),
            split="alternating",
            branches=MEMORY,
        )
        self.top = self.pad.rest[:, 2] == 0.04
        self.pad.pinned[:] = self.top | (self.pad.rest[:, 2] == 0)
        self.load = 0.0
        self.substeps = int(np.ceil(2 / self.hz / self.pad.max_dt))
        # The upper face moves rigidly with the piston. Its nodal inertia
        # belongs in the actuator balance exactly once.
        mass = 0.18 + self.pad.mass[self.top].sum()
        self.system = Pneumatic(
            [Chamber(15e-6, conductance=0.05)],
            valves=[Valve(Reservoir(155000), 0, 0.14e-6), Valve(0, AIR, 0.14e-6)],
            cylinders=[Cylinder(0, 1.1e-4, 0.008, mass, damping=12)],
        )
        self.pad_id = len(self.parts)
        self.parts.append(Part("Bonded pad", GOLD, self.pad.x, self.pad.surface[0], dynamic=True))

    def geometry(self):
        data = super().geometry()
        if self.name == "airclamp":
            stress = self.pad.fields().von_mises[self.pad.surface[1]]
            data["stress"] = {str(self.pad_id): (stress / 1000).round(5).tolist()}
        return data

    def _input(self, u, dt):
        if self.name == "airlift":
            return [u / 100], [-2.5 * 9.81]
        if self.name == "meterout":
            return [1, u / 100], [0]
        if self.name == "vacuum":
            return [u / 100, 1], [1.5 * 9.81]
        if self.name == "airspring":
            return [], [-u, -u]
        if self.name == "cushion":
            return [u / 100], [-0.85 * 9.81]
        if self.name == "tandem":
            return [1], [-u, 0]
        if self.name == "compressor":
            force = -u * (0.5 - 0.5 * np.cos(10 * np.pi * (self.time + dt / 2)))
            return [1, 1], [force]
        return [max(0, u) / 100, max(0, -u) / 100], [-self.load]

    def advance(self, u):
        dt = 1 / self.hz / self.substeps
        self.flow = 0.0
        for _ in range(self.substeps):
            ports, loads = self._input(u, dt)
            s = self.system.step(dt, ports, loads=loads)
            if self.name == "airclamp":
                self.pad.targets[self.top, 2] = 0.04 - s.q[0]
                self.pad.step(dt, gravity=(0, 0, 0))
                self.load = self.pad.internal_forces()[self.top, 2].sum()
                self.flow += s.flow[0] - s.flow[1]
            elif ports:
                self.flow += s.flow[-1 if self.name in ("meterout", "compressor") else 0]
            if self.name == "cushion":
                self.peak = max(self.peak, s.v[0])
            self.time += dt
        self.flow /= self.substeps
        self._sync()

    def measure(self):
        s = self.system.state
        p, t = s.pressure, s.temperature
        result = {
            "chamber_kPa": p[0] / 1000,
            "air_K": t[0],
            "stroke_mm": s.q[0] * 1000,
            "piston_m_s": s.v[0],
        }
        if len(p) == 2:
            result.update(second_kPa=p[1] / 1000, second_K=t[1])
        if len(s.flow):
            result.update(flow_g_s=self.flow * 1000)
        if self.name == "airlift":
            result.update(potential_mJ=s.q[0] * 24525)
        elif self.name == "meterout":
            result.update(thrust_N=(p[0] - p[1]) * 4.5e-4)
        elif self.name == "vacuum":
            result.update(rise_mm=(0.058 - s.q[0]) * 1000, suction_N=(AIR.pressure - p[0]) * 4.5e-4)
        elif self.name == "airspring":
            result.update(cooled_mm=s.q[1] * 1000, difference_mm=(s.q[0] - s.q[1]) * 1000)
        elif self.name == "cushion":
            result.update(recoil_m_s=self.peak, impact_mJ=s.impact * 1000)
        elif self.name == "tandem":
            result.update(follower_mm=s.q[1] * 1000, mass_g=s.mass.sum() * 1000)
        elif self.name == "compressor":
            result.update(pumped_mg=(s.mass[1] - self.initial_mass[1]) * 1e6)
        elif self.name == "airclamp":
            result.update(
                grip_N=self.load,
                stress_kPa=self.pad.fields().von_mises.max() / 1000,
                loss_mJ=self.pad.dissipated * 1000,
            )
        result.update(wall_mJ=s.heat * 1000, work_mJ=s.work * 1000)
        return result

    def _gauge(self, i, x, z, scale=400, *, radius=0.028, y=0):
        label = f"Gauge {i + 1}"
        self.cylinder(label, NAVY, (x, y, z), 1, radius, 0.006)
        self.cylinder(label + " face", "#f8faff", (x, y - 0.006, z), 1, 0.9 * radius, 0.001)
        marks = _Geometry()
        for angle in np.linspace(-2.2, 2.2, 11):
            r = _dial_rotation(angle)
            marks.box(
                1,
                r @ [0, 0, 0.755 * radius],
                np.array([0.023, 0.012, 0.085]) * radius,
                (0, 0, 0),
                r,
            )
        xyz, _, faces, _, _ = marks.pack()
        self.parts.append(Part(label + " scale", NAVY, xyz, faces, np.array([x, y - 0.0074, z])))
        needle = self.primitive(
            label + " needle",
            RED,
            (x, y - 0.008, z),
            half=(radius * 0.041, 0.00055, radius * 0.387),
        )
        needle.xyz[:, 2] += 0.343 * radius
        self.cylinder(label + " pin", NAVY, (x, y - 0.009, z), 1, radius * 0.11, 0.001)
        self.dials.append((needle, i, scale * 1000))

    def _actuator(self, i, origin, *, axis=2, sign=1, color=TEAL, rod=None):
        p = self.system.cylinders[i]
        label = f"Cylinder {i + 1}"
        unit = sign * np.eye(3)[axis]
        start = np.array(origin)
        length = p.stroke + 0.04
        rod = p.stroke + 0.033 if rod is None else rod
        piston = start + unit * 0.02
        for j in (0, 1):
            self.cylinder(
                label + f" head {j + 1}", NAVY, start + unit * j * length, axis, 0.024, 0.005
            )
        for j, side in enumerate((-1, 1)):
            center = start + unit * length / 2
            center[2 if axis == 0 else 0] += 0.021 * side
            self.cylinder(label + f" tie rod {j + 1}", STEEL, center, axis, 0.0023, length / 2)
        # Cutaway columns follow the swept length. Extra dead space,
        # ports and the rod cross section are schematic.
        for j, gas in enumerate([color, BLUE] if type(p.b) is int else [color]):
            part = self.cylinder(label + f" gas {j + 1}", gas, (0, 0, 0), axis, 0.016, 0.5)
            part.dynamic = True
            frac = (-sign if j else sign) * part.xyz[:, axis].copy() + 0.5
            part.xyz[:, :] += start
            anchor = start + unit * (length - 0.005 if j else 0.005)
            self.columns.append((part, i, axis, anchor[axis], sign, frac, bool(j)))
        head = self.cylinder(label + " piston", GOLD, piston, axis, 0.0185, 0.005)
        shaft = self.cylinder(
            label + " rod", STEEL, piston + 0.5 * rod * unit, axis, 0.0065, rod / 2
        )
        end = piston + rod * unit
        if self.name == "airclamp":
            output = self.primitive(
                "Pressure plate", BLUE, end + unit * 0.003, half=(0.027, 0.027, 0.003)
            )
        elif self.name == "meterout":
            output = self.primitive("Sled", GOLD, end + unit * 0.012, half=(0.012, 0.024, 0.03))
        elif self.name == "airlift":
            output = self.primitive("Load", GOLD, end + unit * 0.013, half=(0.049, 0.024, 0.013))
            self.spring_anchor = end[2]
            self.spring = Spring(
                self, "Return spring", 2, (end[0] + 0.038, 0, 0.016), end[2], 0.009, BLUE, 12
            )
        elif self.name == "cushion":
            output = self.cylinder("Falling mass", RED, end + unit * 0.018, axis, 0.034, 0.018)
            band = self.cylinder("Weight band", NAVY, output.position, axis, 0.035, 0.004)
            self.slides.append((band, i, band.position.copy(), unit))
        elif self.name == "vacuum":
            output = self.primitive("Load", GOLD, end + unit * 0.013, half=(0.030, 0.024, 0.013))
        else:
            output = self.cylinder(
                label + " button", RED if i == 0 else GOLD, end, axis, 0.029, 0.006
            )
        for part in (head, shaft, output):
            self.slides.append((part, i, part.position.copy(), unit))

    def _hardware(self):
        self.dials, self.slides, self.columns = [], [], []
        if self.name == "meterout":
            self.primitive("Rail", NAVY, (0, 0, 0.007), half=(0.174, 0.042, 0.007))
            self._actuator(0, (-0.158, 0, 0.044), axis=0)
            for i, x in enumerate((-0.143, -0.012)):
                self.cylinder(f"Riser {i + 1}", STEEL, (x, 0, 0.082), 2, 0.004, 0.024)
                self._gauge(i, x, 0.12)
            return
        if self.name in ("vacuum", "airclamp"):
            press = self.name == "airclamp"
            z = 0.113 if press else 0.216
            self.primitive("Stand", NAVY, (0, 0.033, z / 2), half=(0.012, 0.006, z / 2))
            self.primitive("Crossbar", STEEL, (0, 0.017, z + 0.006), half=(0.016, 0.024, 0.006))
            self._actuator(0, (0, 0, z), sign=-1, rod=0.047 if press else 0.092)
            self.primitive("Foot", NAVY, (-0.012, 0, -0.005), half=(0.068, 0.047, 0.005))
            self.cylinder("Line", STEEL, (-0.033, 0, z), 0, 0.004, 0.029)
            self._gauge(0, -0.057, z, 200 if press else 125, radius=0.022 if press else 0.026)
            return
        dual = self.name in ("airspring", "tandem")
        pump = self.name == "compressor"
        wide = 0.165 if dual else 0.117 if pump else 0.097
        self.primitive("Mount", NAVY, (0, 0, 0.008), half=(wide, 0.039, 0.008))
        for i in range(len(self.system.cylinders)):
            x = (i - 0.5) * 0.116 if dual else -0.061 if pump else 0.034
            self._actuator(i, (x, 0, 0.021), color=BLUE if i else TEAL)
            if not pump:
                gx = x + (0.066 if i else -0.066)
                self.cylinder(f"Port {i + 1}", STEEL, ((x + gx) / 2, 0, 0.03), 0, 0.004, 0.033)
                self.cylinder(f"Riser {i + 1}", STEEL, (gx, 0, 0.06), 2, 0.004, 0.03)
                self._gauge(i, gx, 0.098, 200 if dual else 400)
        if dual or pump:
            if self.name == "airspring":
                for j in range(5):
                    self.cylinder(
                        f"Cooling fin {j + 1}",
                        STEEL,
                        (0.058, 0, 0.035 + 0.009 * j),
                        2,
                        0.027,
                        0.0014,
                    )
            else:
                self.cylinder("Transfer line", STEEL, (0, 0, 0.03), 0, 0.004, 0.056)
                self.primitive("Valve", GOLD, (0, 0, 0.03), half=(0.009, 0.009, 0.009))
        if pump:
            self.cylinder("Receiver", BLUE, (0.055, 0, 0.082), 2, 0.035, 0.066)
            for j in (0, 1):
                self.cylinder(
                    f"Receiver band {j + 1}", STEEL, (0.055, 0, 0.03 + 0.103 * j), 2, 0.036, 0.005
                )
            self.cylinder("Receiver neck", NAVY, (0.055, 0, 0.159), 2, 0.006, 0.014)
            self._gauge(1, 0.055, 0.19, 250)

    def _sync(self):
        s = self.system.state
        pressures = s.pressure
        for part, i, origin, unit in self.slides:
            part.position[:] = origin + s.q[i] * unit
        if self.name == "airlift":
            self.spring.move(0.016, self.spring_anchor + s.q[0])
        for part, i, axis, anchor, sign, fraction, far in self.columns:
            length = self.system.cylinders[i].stroke - s.q[i] if far else s.q[i]
            part.xyz[:, axis] = anchor + (-sign if far else sign) * (length + 0.01) * fraction
        for needle, i, scale in self.dials:
            angle = -2.2 + 4.4 * np.clip(pressures[i] / scale, 0, 1)
            needle.rotation[:] = _dial_rotation(angle)
