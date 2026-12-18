"""Reciprocal electric drives, generation, reaction wheels and rolling motion."""

import numpy as np

from ._geometry import _Geometry
from .experiments import BLUE, GOLD, NAVY, RED, STEEL, TEAL, Part
from .oscillator import Oscillator, connections
from .oscillator_trials import Bench, Spring


def _rotation(axis, angle):
    i, j = (axis + 1) % 3, (axis + 2) % 3
    r = np.eye(3)
    r[i, i] = r[j, j] = np.cos(angle)
    r[j, i] = np.sin(angle)
    r[i, j] = -r[j, i]
    return r


def _drive(g):
    # G = [0, -g; g.T, 0]. Effort g i and back EMF g.T v cancel in
    # the sum of the mechanical and electrical power balances.
    a, b = g.shape
    return np.block([[np.zeros((a, a)), -g], [g.T, np.zeros((b, b))]])


class Drive(Bench):
    hz = 100
    substeps = 10
    controls = {
        "motor": ("supply", 0, 7, "V"),
        "generator": ("shaft torque", 0, 0.2, "N m"),
        "regen": ("launch torque", 0, 0.6, "N m"),
        "voicecoil": ("coil voltage", 0, 4, "V"),
        "servo": (("command angle", 0, 70, "°"), ("speed feedback", 0, 0.5, "V s/rad")),
        "differential": (("left voltage", 0, 4.5, "V"), ("right voltage", 0, 4.5, "V")),
        "winch": ("supply", 0, 4.5, "V"),
        "reaction": ("pulse voltage", 0, 4, "V"),
    }

    def __init__(self, name, hz):
        super().__init__(name, hz)
        self.sample = 0
        self.supply = self.heating = self.converted = self.peak = self.back_emf = self.angle = 0.0
        if name == "differential":
            self.rover()
        elif name == "reaction":
            self.spacecraft()
        elif name == "servo":
            self.arm()
        else:
            self.single()

    def single(self):
        # inertia, friction, coupling, resistance, inductance
        self.g = 0.1
        inertia, drag, resistance, inductance = 0.002, 0.001, 2.0, 0.015
        stiffness = [0.0, 0.0]
        if self.name == "voicecoil":
            self.g = 2.2
            inertia, drag, resistance, inductance = 0.14, 1.0, 2.4, 0.035
            stiffness[0] = 78.0
            self.track(0, 1)
            self.primitive("Yoke", NAVY, (-0.15, 0, 0.059), half=(0.042, 0.055, 0.042))
            for i in range(6):
                self.cylinder(
                    f"Winding {i + 1}", GOLD, (-0.108 + i * 0.008, 0, 0.059), 0, 0.03, 0.0035
                )
            self.slide = self.primitive(
                "Carriage", TEAL, (0.049, 0, 0.059), half=(0.031, 0.034, 0.029)
            )
            self.rod = self.cylinder("Plunger", STEEL, (-0.049, 0, 0.059), 0, 0.014, 0.07)
            self.primitive("End stop", STEEL, (0.197, 0, 0.056), half=(0.008, 0.04, 0.038))
            self.coil = Spring(self, "Return spring", 0, (0.08, 0, 0.059), 0.189, 0.015, BLUE)
        elif self.name == "winch":
            self.radius = 0.018
            self.payload = 0.18
            self.g = 0.08
            inertia = 0.00075 + self.payload * self.radius**2
            self.primitive("Foot", NAVY, (0, 0, 0.007), half=(0.13, 0.085, 0.007))
            self.primitive("Mast", STEEL, (-0.082, 0, 0.20), half=(0.026, 0.036, 0.19))
            self.cylinder("Motor", TEAL, (-0.055, 0, 0.36), 0, 0.045, 0.049)
            self.cylinder("Drum", NAVY, (0.016, 0, 0.36), 0, self.radius, 0.025)
            self.marker = self.primitive(
                "Drum index", GOLD, (0.043, 0, 0.36), half=(0.002, 0.003, 0.017)
            )
            self.weight = self.primitive(
                "Load", RED, (0.015, 0.018, 0.09), half=(0.039, 0.03, 0.028)
            )
            self.rope = self.cylinder("Line", GOLD, (0.015, 0.018, 0), 2, 0.0027, 0.5)
            self.rope.dynamic = True
            self.axial = self.rope.xyz[:, 2].copy()
        else:
            if self.name == "generator":
                self.load = 3.0
                resistance = 1.0 + self.load
            if self.name == "regen":
                inertia, drag, resistance, inductance = 0.0012, 0.00035, 0.38, 0.008
                self.capacitance = 0.035
                stiffness[1] = 1 / self.capacitance
            self.motor_bench()
        self.system = Oscillator(
            [inertia, inductance],
            stiffness,
            [drag, resistance],
            coupling=_drive(np.array([[self.g]])),
        )
        self.sync()

    def motor_bench(self):
        self.primitive("Bed", NAVY, (0, 0, 0.009), half=(0.214, 0.096, 0.009))
        self.primitive("Foot", STEEL, (-0.125, 0, 0.044), half=(0.055, 0.04, 0.035))
        self.cylinder("Housing", TEAL, (-0.125, 0, 0.103), 0, 0.057, 0.055)
        self.cylinder("Shaft", STEEL, (-0.04, 0, 0.103), 0, 0.01, 0.15)
        for i in range(6):
            self.cylinder(f"Coil {i + 1}", GOLD, (-0.065 + i * 0.008, 0, 0.103), 0, 0.045, 0.0034)
        self.marker = self.rotor("Rotor", RED, 0.055)
        if self.name == "generator":
            self.primitive("Resistive load", BLUE, (0.16, 0.018, 0.058), half=(0.032, 0.057, 0.04))
            for i in range(6):
                self.primitive(
                    f"Fin {i + 1}",
                    STEEL,
                    (0.132 + i * 0.011, 0.018, 0.113),
                    half=(0.003, 0.055, 0.015),
                )
        elif self.name == "regen":
            for i in range(2):
                self.cylinder(
                    f"Capacitor {i + 1}", BLUE, (0.16, (i - 0.5) * 0.085, 0.073), 2, 0.036, 0.055
                )
                self.cylinder(
                    f"Terminal {i + 1}", STEEL, (0.16, (i - 0.5) * 0.085, 0.133), 2, 0.019, 0.005
                )
        else:
            self.primitive("Bearing", STEEL, (0.093, 0, 0.07), half=(0.011, 0.03, 0.052))

    def spacecraft(self):
        # The motor acts across rotor and bus. There is no external torque.
        self.g = 0.055
        self.system = Oscillator(
            [0.006, 0.0008, 0.011],
            damping=connections(3, [(0, 1, 0.0005), (2, None, 1.5)]),
            coupling=_drive(np.array([[-self.g], [self.g]])),
        )
        self.bus = self.primitive("Body", STEEL, (0, 0, 0.105), half=(0.093, 0.078, 0.04))
        self.panel = []
        for sign in (-1, 1):
            self.panel.append(
                (
                    sign,
                    self.primitive(
                        ("Port" if sign < 0 else "Starboard") + " panel",
                        BLUE,
                        (sign * 0.159, 0, 0.105),
                        half=(0.069, 0.065, 0.006),
                    ),
                )
            )
        self.index = self.primitive(
            "Body index", TEAL, (0, -0.069, 0.149), half=(0.028, 0.007, 0.004)
        )
        self.cylinder("Reaction wheel", NAVY, (0, 0, 0.157), 2, 0.058, 0.012)
        self.marker = self.primitive(
            "Wheel index", GOLD, (0.027, 0, 0.172), half=(0.026, 0.006, 0.003)
        )

    def arm(self):
        # Feedback is sampled at control rate. The shaft is a torsional spring.
        self.g = 0.135
        self.stiffness = 0.36
        self.system = Oscillator(
            [0.00075, 0.0015, 0.012],
            connections(3, [(0, 1, self.stiffness), (1, None, 0.045)]),
            connections(3, [(0, 1, 0.008), (0, None, 0.002), (1, None, 0.004), (2, None, 1.6)]),
            coupling=_drive(np.array([[self.g], [0.0]])),
        )
        self.cylinder("Angle plate", STEEL, (0, 0, 0.004), 2, 0.19, 0.004)
        self.cylinder("Base", NAVY, (0, 0, 0.016), 2, 0.096, 0.008)
        for angle in range(0, 181, 15):
            mark = self.primitive(f"Scale {angle}", NAVY, (0, 0, 0), half=(0.006, 0.0014, 0.0006))
            mark.rotation[:] = _rotation(2, np.deg2rad(angle))
            mark.position[:] = mark.rotation @ [0.18, 0, 0.0086]
        self.cylinder("Motor", STEEL, (0, 0, 0.049), 2, 0.057, 0.025)
        self.cylinder("Drive plate", BLUE, (0, 0, 0.08), 2, 0.078, 0.006)
        self.cylinder("Joint", GOLD, (0, 0, 0.10), 2, 0.022, 0.017)
        self.marker = self.primitive(
            "Drive index", GOLD, (0.05, 0, 0.088), half=(0.028, 0.006, 0.002)
        )
        self.link = self.primitive("Link", TEAL, (0.077, 0, 0.113), half=(0.09, 0.019, 0.012))
        self.tip = self.cylinder("Payload", RED, (0.159, 0, 0.113), 2, 0.024, 0.025)
        self.target = self.cylinder("Command", GOLD, (0.159, 0, 0.01), 2, 0.019, 0.003)

    def rover(self):
        # Planar rolling with no slip. The center of mass lies on the axle.
        r = self.radius = 0.035
        d = self.track_width = 0.13
        wheel_inertia = 0.0002
        mass = 0.5
        yaw_inertia = 0.004
        self.g = 0.095
        M = np.diag([wheel_inertia, wheel_inertia, 0.014, 0.014])
        M[:2, :2] += mass * (0.5 * r) ** 2 + yaw_inertia * (r / d) ** 2 * np.array(
            [[1, -1], [-1, 1]]
        )
        self.system = Oscillator(
            M, damping=[0.002, 0.002, 2.0, 2.0], coupling=_drive(self.g * np.eye(2))
        )
        self.position = np.zeros(2)
        self.heading = 0.0
        self.primitive("Ground", "#ccdae3", (0.235, 0, -0.007), half=(0.381, 0.43, 0.007))
        grid = _Geometry()
        for i in range(-1, 7):
            grid.box(1, (i * 0.1, 0, 0), (0.0007, 0.43, 0.00002), (0, 0, 0))
        for i in range(-4, 5):
            grid.box(1, (0.235, i * 0.1, 0), (0.381, 0.0007, 0.00002), (0, 0, 0))
        xyz, _, faces, _, _ = grid.pack()
        self.parts.append(Part("100 mm grid", STEEL, xyz, faces))
        self.destination = np.array([0.23, 0.095])
        for i, (color, radius) in enumerate(((NAVY, 0.043), (GOLD, 0.035), (NAVY, 0.012))):
            self.cylinder(
                f"Target {i + 1}",
                color,
                (*self.destination, 0.00025 * (i + 1)),
                2,
                radius,
                0.000125,
            )
        # An outer registration ring remains visible once the robot is on target.
        idx = np.arange(64)
        angle = 2 * np.pi * idx / len(idx)
        unit = np.column_stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)))
        xyz = np.vstack([0.103 * unit, 0.108 * unit])
        nxt = (idx + 1) % len(idx)
        faces = np.vstack(
            [np.column_stack((idx, idx + 64, nxt)), np.column_stack((nxt, idx + 64, nxt + 64))]
        )
        self.parts.append(
            Part("Alignment ring", BLUE, xyz, faces, np.array([*self.destination, 0.00006]))
        )
        self.chassis = self.primitive("Chassis", TEAL, (0, 0, 0.052), half=(0.066, 0.052, 0.019))
        self.nose = self.primitive("Front", GOLD, (0.054, 0, 0.075), half=(0.01, 0.048, 0.004))
        self.wheels = []
        self.markers = []
        for sign, label in ((1, "Left"), (-1, "Right")):
            self.wheels.append(
                self.cylinder(label + " wheel", NAVY, (0, sign * 0.065, 0.035), 1, r, 0.012)
            )
            self.markers.append(
                self.primitive(
                    label + " spoke", GOLD, (0, sign * 0.079, 0.05), half=(0.004, 0.002, 0.016)
                )
            )

    def roll(self, rates, dt):
        left, right = rates
        delta = self.radius * (right - left) * dt / self.track_width
        distance = 0.5 * self.radius * (right + left) * dt
        direction = self.heading + 0.5 * delta
        self.position += (
            distance
            * np.sinc(delta / (2 * np.pi))
            * np.array([np.cos(direction), np.sin(direction)])
        )
        self.heading += delta

    def advance(self, u, secondary=0.0):
        s = self.system
        dt = 1 / (self.hz * self.substeps)
        effort = np.zeros(s.size)
        name = self.name
        if name == "differential":
            effort[2:] = u, secondary
        elif name == "servo":
            self.angle = np.deg2rad(u)
            # Static load compensation and damping feedback on the motor side.
            bias = 0.045 * self.angle * 1.6 / self.g
            effort[-1] = np.clip(bias + 3.4 * (self.angle - s.q[1]) - secondary * s.v[0], -6.0, 6.0)
        elif name == "generator":
            effort[0] = u
        elif name == "regen":
            if self.sample < 6:
                effort[0] = u
        elif name == "winch":
            effort[0] = -self.payload * 9.81 * self.radius
            effort[-1] = u
        elif name == "voicecoil":
            if self.sample < 14:
                effort[-1] = u
        elif name == "reaction":
            if self.sample < 10:
                effort[-1] = u
        else:
            effort[-1] = u
        self.supply = effort[-1]
        n = 2 if name in ("reaction", "servo", "differential") else 1
        for _ in range(self.substeps):
            mid = s.step(dt, effort)
            induced = s.coupling[n:, :n] @ mid[:n]
            self.converted += dt * (induced @ mid[n:])
            self.heating += dt * (mid[n:] @ s.damping[n:, n:] @ mid[n:])
            if name == "differential":
                self.roll(mid[:2], dt)
            elif name == "regen":
                self.peak = max(self.peak, s.q[1] ** 2 / (2 * self.capacitance))
            elif name == "servo":
                self.peak = max(self.peak, s.q[1])
            elif name == "voicecoil":
                self.peak = max(self.peak, s.q[0])
            else:
                self.peak = max(self.peak, abs(s.v[-1]))
        self.back_emf = (s.coupling[n:, :n] @ s.v[:n])[0]
        self.sample += 1
        self.sync()

    def sync(self):
        q = self.system.q
        if self.name == "differential":
            r = _rotation(2, self.heading)
            origin = np.array([*self.position, self.radius])
            self.chassis.position[:] = origin + [0, 0, 0.017]
            self.nose.position[:] = origin + r @ [0.054, 0, 0.04]
            self.chassis.rotation[:] = self.nose.rotation[:] = r
            for side, sign in enumerate((1, -1)):
                wheel = self.wheels[side]
                wheel.position[:] = origin + r @ [0, sign * self.track_width / 2, 0]
                wheel.rotation[:] = r @ _rotation(1, q[side])
                marker = self.markers[side]
                marker.rotation[:] = wheel.rotation
                marker.position[:] = wheel.position + wheel.rotation @ [0, sign * 0.014, 0.017]
        elif self.name == "reaction":
            self.bus.rotation[:] = _rotation(2, q[0])
            self.index.rotation[:] = self.bus.rotation
            self.index.position[:] = self.bus.position + self.bus.rotation @ [0, -0.069, 0.044]
            for sign, panel in self.panel:
                panel.rotation[:] = self.bus.rotation
                panel.position[:] = self.bus.position + self.bus.rotation @ [sign * 0.159, 0, 0]
            self.marker.rotation[:] = _rotation(2, q[1])
            self.marker.position[:] = self.bus.position + self.marker.rotation @ [0.027, 0, 0.067]
        elif self.name == "servo":
            self.marker.rotation[:] = _rotation(2, q[0])
            self.marker.position[:] = self.marker.rotation @ [0.05, 0, 0.088]
            self.link.rotation[:] = _rotation(2, q[1])
            self.link.position[:] = self.link.rotation @ [0.077, 0, 0.113]
            self.tip.position[:] = self.link.rotation @ [0.159, 0, 0.113]
            self.target.position[:] = _rotation(2, self.angle) @ [0.159, 0, 0.01]
        elif self.name == "voicecoil":
            self.slide.position[0] = 0.049 + q[0]
            self.rod.position[0] = -0.049 + q[0]
            self.coil.move(0.08 + q[0], 0.189)
        elif self.name == "winch":
            self.marker.rotation[:] = _rotation(0, q[0])
            self.weight.position[2] = 0.09 + self.radius * q[0]
            bottom = self.weight.position[2] + 0.028
            self.rope.xyz[:, 2] = 0.5 * (bottom + 0.36) + self.axial * (0.36 - bottom)
        else:
            self.turn(self.marker, q[0])

    def measure(self):
        s = self.system
        q, v = s.q, s.v
        name = self.name
        state = {
            "stored_mJ": s.energy() * 1000,
            "work_mJ": s.work * 1000,
            "heat_mJ": s.dissipated * 1000,
            "conversion_mJ": self.converted * 1000,
        }
        if name == "differential":
            state.update(
                left_A=v[2],
                right_A=v[3],
                left_rad_s=v[0],
                right_rad_s=v[1],
                forward_mm=1000 * self.position[0],
                side_mm=1000 * self.position[1],
                heading_deg=np.rad2deg(self.heading),
                miss_mm=1000 * np.linalg.norm(self.position - self.destination),
            )
            return state
        state.update(voltage_V=self.supply, current_A=v[-1], emf_V=self.back_emf)
        if name == "motor":
            state.update(motor_rad_s=v[0], peak_A=self.peak, coil_mJ=self.heating * 1000)
        elif name == "generator":
            state.update(
                motor_rad_s=v[0],
                load_mJ=1000 * self.heating * self.load / (1 + self.load),
                output_V=-v[1] * self.load,
            )
        elif name == "regen":
            state.update(
                motor_rad_s=v[0],
                capacitor_V=-q[1] / self.capacitance,
                capacitor_mJ=1000 * q[1] ** 2 / (2 * self.capacitance),
                recovered_mJ=self.peak * 1000,
            )
        elif name == "voicecoil":
            state.update(
                plunger_mm=1000 * q[0], peak_motion_mm=self.peak * 1000, coil_N=self.g * v[1]
            )
        elif name == "winch":
            z = self.radius * q[0]
            potential = self.payload * 9.81 * z * 1000
            state["work_mJ"] += potential
            state["stored_mJ"] += potential
            state.update(rise_mm=1000 * z, potential_mJ=potential, vertical_m_s=v[0] * self.radius)
        elif name == "reaction":
            state.update(body_deg=np.rad2deg(q[0]), wheel_rad_s=v[1], body_rad_s=v[0])
        else:
            state.update(
                link_deg=np.rad2deg(q[1]),
                tracking_deg=max(abs(48 - np.rad2deg(q[1])), np.rad2deg(self.peak) - 48),
                command_deg=np.rad2deg(self.angle),
                peak_link_deg=np.rad2deg(self.peak),
                spring_Nm=self.stiffness * (q[0] - q[1]),
            )
        return state
