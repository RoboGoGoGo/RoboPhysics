"""Temperature fields, touch, Joule heating, brake work and bending actuators."""

import numpy as np

from .conduction import Layer, Slab, strip_section
from .experiments import BLUE, GOLD, NAVY, RED, STEEL, TEAL, Part
from .oscillator_trials import Bench
from .sensors import thermal_fraction

ROOM = 293.15


def _sides(rings, count):
    """Triangles between successive cross sections and their axial cell IDs."""
    i = np.arange((rings - 1) * count)
    j = i // count * count + (i + 1) % count
    return (
        np.vstack([np.column_stack((i, j, i + count)), np.column_stack((j, j + count, i + count))]),
        np.tile(i // count, 2),
    )


class ThermalBench(Bench):
    def __init__(self, name, hz):
        super().__init__(name, hz)
        self.maps = {}
        self.sample = 0
        self.input = self.rejected = 0.0

    def geometry(self):
        return {
            **super().geometry(),
            "temperature": {
                str(i): values[index].round(4).tolist() for i, (values, index) in self.maps.items()
            },
        }

    def bar(self, name, color, origin, along, cross, temperatures, *, vertical=False):
        """Extrude a rectangular section. Each segment has one displayed temperature."""
        ring = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * cross / 2
        xyz = np.empty((len(along), 4, 3))
        xyz[:, :, 0] = along[:, None]
        xyz[:, :, 1:] = ring
        if vertical:
            xyz = xyz[:, :, [1, 2, 0]]
        faces, index = _sides(len(along), 4)
        caps = np.array([[0, 2, 1], [0, 3, 2]])
        faces = np.vstack([faces, caps, caps[:, ::-1] + xyz.size // 3 - 4])
        index = np.r_[index, 0, 0, -1, -1]
        self.maps[len(self.parts)] = temperatures, index
        self.parts.append(Part(name, color, xyz.reshape(-1, 3), faces, np.array(origin, float)))

    def advance(self, u):
        dt = 1 / self.hz / self.substeps
        for i in range(self.substeps):
            self._step(u, dt, i == 0 and self.sample == 0)
        self.sample += 1
        self._finish()

    def _finish(self):
        pass


class TouchBench(ThermalBench):
    hz = 50
    substeps = 20
    controls = {"heatprobe": ("tip temperature difference", 0, 16, "K")}

    def __init__(self, name, hz):
        super().__init__(name, hz)
        self.patches = []
        for x, label, color, k, c, t in [
            (-0.009, "A", TEAL, 0.16, 1e6, 286),
            (0.009, "B", GOLD, 4.0, 2.56e6, 300),
        ]:
            self.primitive(f"Base {label}", NAVY, (x, 0, 0.001), half=(0.006, 0.012, 0.001))
            for y, tip, handle in [(0.006, "Warm", RED), (-0.006, "Second", BLUE)]:
                slab = Slab([Layer(0.01, 200, k, c, t), Layer(0.005, 100, 0.4, 1.6e6, 310)], 1e-4)
                self.patches.append(slab)
                origin = (x, y, 0.002)
                # Decimate only the displayed mesh. Read the probe at 0.15 mm depth.
                for nm, col, lo, hi in [
                    ("Sample", color, 0, 200),
                    ("Tip", STEEL, 200, 300),
                ]:
                    self.bar(
                        f"{nm} · {tip} {label}",
                        col,
                        origin,
                        slab.edges[lo : hi + 1 : 4],
                        (0.01, 0.01),
                        slab.temperature[lo + 2 : hi : 4],
                        vertical=True,
                    )
                self.cylinder(f"{tip} shaft {label}", handle, (x, y, 0.020), 2, 0.0025, 0.003)
        self.gap = 0.0

    def _step(self, u, dt, first):
        if first:
            self.gap = u
            for slab in self.patches[1::2]:
                slab.temperature[200:] -= u
        for slab in self.patches:
            slab.step(dt)

    def measure(self):
        a, b, c, d = (np.interp(0.01015, s.x, s.temperature) for s in self.patches)
        estimate = thermal_fraction(
            [310, 310 - self.gap],
            [[a, b], [c, d]],
            self.sample / self.hz,
            depth=0.00015,
            diffusivity=0.4 / 1.6e6,
        )
        return {
            "warm_a_K": a,
            "warm_b_K": c,
            "second_a_K": b,
            "second_b_K": d,
            "warm_gap_K": abs(a - c),
            "second_gap_K": abs(b - d),
            "start_gap_K": self.gap,
            "fraction_a_pct": 0 if estimate is None else 100 * estimate[0],
            "fraction_b_pct": 0 if estimate is None else 100 * estimate[1],
            "observed": int(estimate is not None),
        }


class HeatFlow(ThermalBench):
    hz = 10
    substeps = 20
    controls = {
        "insulation": ("heater power per sample", 0, 10, "W"),
        "scanheat": ("scan speed", 0, 42, "mm/s"),
        "fin": ("added cooling", 0, 300, "W/(m² K)"),
        "cutout": ("supply", 0, 1.6, "V"),
    }

    def __init__(self, name, hz):
        super().__init__(name, hz)
        self.slabs = []
        self.travel = self.trip = self.current = self.time = 0.0
        self.peak = ROOM
        if name == "insulation":
            for x, label, col, k in [(-0.01, "Bare", STEEL, 12), (0.01, "Coated", GOLD, 0.2)]:
                slab = Slab([Layer(0.005, 25, 12, 2e6), Layer(0.001, 5, k, 2e6)], 0.000144)
                self.slabs.append(slab)
                self.primitive(label + " mount", NAVY, (x, 0, 0.002), half=(0.007, 0.007, 0.002))
                for nm, lo, hi, color in [(" core", 0, 25, TEAL), (" skin", 25, 30, col)]:
                    self.bar(
                        label + nm,
                        color,
                        (x, 0, 0.004),
                        slab.edges[lo : hi + 1],
                        (0.012, 0.012),
                        slab.temperature[lo:hi],
                        vertical=True,
                    )
                self.primitive(
                    label + " heater", RED, (x, 0.004, 0.0105), half=(0.006, 0.002, 0.0005)
                )
        elif name == "fin":
            for y, label, col in [(-0.011, "Forced", TEAL), (0.011, "Passive", GOLD)]:
                slab = Slab([Layer(0.05, 40, 150, 2.4e6, 350)], 0.012 * 0.001)
                self.slabs.append(slab)
                self.bar(label, col, (0, y, 0.014), slab.edges, (0.001, 0.012), slab.temperature)
            self.primitive("Hot block", NAVY, (-0.005, 0, 0.012), half=(0.005, 0.016, 0.012))
            self.primitive("Heater", RED, (-0.005, 0, 0.025), half=(0.004, 0.014, 0.001))
        elif name == "scanheat":
            slab = Slab([Layer(0.12, 60, 55, 2.4e6)], 0.01 * 0.002)
            self.slabs.append(slab)
            self.bar("Rail", TEAL, (0, 0, 0.008), slab.edges, (0.01, 0.002), slab.temperature)
            for x in (0.005, 0.115):
                self.primitive(f"Foot {x}", NAVY, (x, 0, 0.0035), half=(0.005, 0.009, 0.0035))
                self.primitive(f"Post {x}", NAVY, (x, 0.0115, 0.0095), half=(0.002, 0.0025, 0.0095))
            for x in (9, 70):
                self.primitive(
                    f"Sensor at {x} mm",
                    GOLD,
                    (x * 0.001, -0.006, 0.008),
                    half=(0.001, 0.001, 0.001),
                )
            self.primitive("Track", STEEL, (0.06, 0.009, 0.021), half=(0.06, 0.002, 0.002))
            self.head = self.primitive("Heater", RED, (0.006, 0, 0.012), half=(0.006, 0.005, 0.003))
            self.cart = self.primitive(
                "Carriage", NAVY, (0.006, 0.003, 0.019), half=(0.006, 0.007, 0.004)
            )
        else:
            slab = Slab([Layer(0.04, 40, 18, 2.5e6)], 1e-6)
            self.slabs.append(slab)
            self.bar("Trace", GOLD, (0, 0, 0.006), slab.edges, (0.002, 0.0005), slab.temperature)
            for x, n in [(-0.004, "Left"), (0.044, "Right")]:
                self.primitive(n + " terminal", NAVY, (x, 0, 0.004), half=(0.004, 0.006, 0.004))
                self.cylinder(n + " contact", STEEL, (x, 0, 0.009), 2, 0.002, 0.001)
            self.switch = self.primitive(
                "Breaker", RED, (0.004, 0, 0.011), half=(0.008, 0.002, 0.001)
            )
            self.primitive("Return", BLUE, (0.012, 0.002, 0.009), half=(0.002, 0.004, 0.001))
            self.primitive("Insulator", STEEL, (0.012, 0.005, 0.004), half=(0.002, 0.002, 0.004))
        self.before = sum(s.capacity @ s.temperature for s in self.slabs)

    def _step(self, u, dt, first):
        a = self.slabs[0]
        if self.name == "insulation":
            power = np.zeros_like(a.x)
            if self.sample < 20:
                power[-1] = u
            for slab in self.slabs:
                slab.step(dt, power=power)
                self.input += power[-1] * dt
        elif self.name == "fin":
            for slab, extra in zip(self.slabs, (u, 0), strict=True):
                h = (8 + extra) * 0.026 * slab.width
                q = slab.step(dt, loss=h, left=350)
                self.input += q[0] * dt
                self.rejected += h @ (slab.temperature - ROOM) * dt
        elif self.name == "scanheat":
            # The moving 12 mm contact may overlap fractions of two end cells.
            speed = u * 0.001
            start = self.travel + speed * dt / 2
            overlap = np.minimum(a.edges[1:], start + 0.012) - np.maximum(a.edges[:-1], start)
            power = 45 * np.maximum(overlap, 0) / 0.012
            a.step(dt, power=power)
            self.input += power.sum() * dt
            self.travel += speed * dt
        else:
            resistance = (0.3 / len(a.x)) * (1 + 0.0039 * (a.temperature - ROOM))
            self.current = 0.0 if self.trip else u / resistance.sum()
            q = a.step(dt, power=self.current**2 * resistance, left=ROOM, right=ROOM)
            self.input += self.current * u * dt
            self.rejected += (q[-1] - q[0]) * dt
            self.peak = max(self.peak, a.temperature.max())
            if self.peak >= 360 and not self.trip:
                self.trip = self.time + dt
                self.current = 0.0
        self.time += dt

    def _finish(self):
        if self.name == "scanheat":
            self.head.position[0] = self.cart.position[0] = self.travel + 0.006
        if self.name == "cutout" and self.trip:
            angle = min(1.0, (self.time - self.trip) * 10)
            c, s = np.cos(angle), np.sin(angle)
            self.switch.rotation[:] = [[c, 0, -s], [0, 1, 0], [s, 0, c]]
            self.switch.position[:] = (-0.004 + 0.008 * c, 0, 0.011 + 0.008 * s)

    def measure(self):
        a = self.slabs[0]
        t = a.temperature
        v = {
            "heat_J": sum(s.capacity @ s.temperature for s in self.slabs) - self.before,
            "supplied_J": self.input,
            "rejected_J": self.rejected,
        }
        if self.name == "insulation":
            b = self.slabs[1].temperature
            v.update(
                bare_K=t[20],
                coated_K=b[20],
                core_gap_K=t[20] - b[20],
                bare_skin_K=t[-1],
                coating_K=b[-1],
            )
        elif self.name == "fin":
            b = self.slabs[1].temperature
            v.update(forced_K=t[-1], passive_K=b[-1], cooling_K=b[-1] - t[-1])
        elif self.name == "scanheat":
            v.update(
                head_mm=self.travel * 1000 + 6,
                track_K=np.interp(0.07, a.x, t),
                hottest_K=t.max(),
                first_K=t[4],
            )
        else:
            v.update(
                current_A=self.current,
                center_K=t.max(),
                peak_K=self.peak,
                trip_s=self.trip,
                opened=int(self.trip > 0),
            )
        return v


class HeatStrip(ThermalBench):
    hz = 10
    substeps = 20
    length = 0.04
    width = 0.012
    clearance = 0.002
    controls = {
        "heatbend": ("surface heating per strip", 0, 10, "W"),
        "heatgrip": ("power per finger", 0, 8, "W"),
    }

    def __init__(self, name, hz):
        super().__init__(name, hz)
        layer = Layer(0.001, 8, 0.4, 1.5e6)
        self.slab = Slab([layer, layer], self.length * self.width)
        self.power = np.zeros_like(self.slab.x)
        self.flexures = []
        self.force = self.tip = self.other = self.free = 0.0
        if name == "heatbend":
            for y, label, col in [(-0.009, "Bonded strip", GOLD), (0.009, "Uniform strip", TEAL)]:
                self.primitive(
                    label + " clamp", NAVY, (-0.003, y, 0.009), half=(0.003, 0.007, 0.009)
                )
                self._strip(label, col, y, 0.013, 1)
        else:
            self.primitive("Actuator", NAVY, (-0.004, 0, 0.013), half=(0.004, 0.008, 0.013))
            self.primitive("Load cell", STEEL, (0.043, 0, 0.007), half=(0.002, 0.004, 0.007))
            self.cylinder("Test pin", TEAL, (self.length, 0, 0.014), 1, 0.003, 0.009)
            for sign, label in [(1, "Lower finger"), (-1, "Upper finger")]:
                self._strip(label, GOLD, 0, 0.014 - sign * (0.004 + self.clearance), sign)
        self._finish()

    def _strip(self, label, color, y, z, sign):
        # Two wide faces and both thickness profiles along the deforming span.
        levels = np.arange(len(self.slab.edges))
        rim = np.r_[levels, levels[::-1]]
        section = np.column_stack(
            [
                np.repeat([1, -1], len(levels)) * self.width / 2,
                sign * (self.slab.edges[rim] - 0.001),
            ]
        )
        spans = 12
        x = np.repeat(np.linspace(0, self.length, spans + 1), len(rim))
        xyz = np.column_stack([x, np.tile(section, (spans + 1, 1))])
        faces, _ = _sides(spans + 1, len(rim))
        cell = np.minimum(rim, np.roll(rim, -1)).clip(0, len(levels) - 2)
        caps = []
        for i in levels[:-1]:
            j = len(rim) - 1 - i
            caps.extend([[i, j, i + 1], [i + 1, j, j - 1]])
        caps = np.array(caps)
        faces = np.vstack([faces, caps, caps[:, ::-1] + spans * len(rim)])
        if sign < 0:
            faces = faces[:, ::-1]
        indices = np.r_[np.tile(cell, spans * 2), np.tile(np.repeat(levels[:-1], 2), 2)]
        self.maps[len(self.parts)] = self.slab.temperature, indices
        part = Part(label, color, xyz.copy(), faces, np.array([0, y, z]), dynamic=True)
        self.flexures.append((part, xyz, sign))
        self.parts.append(part)

    def _step(self, u, dt, first):
        if self.name == "heatbend":
            self.power[-1] = u if self.sample < 30 else 0.0
        else:
            self.power.fill(u / len(self.power))
        self.slab.step(dt, power=self.power)
        self.input += self.power.sum() * dt

    def _finish(self):
        layered = strip_section(self.slab, 2e9, [300e-6, 70e-6])
        length = self.length
        self.free = layered.cantilever(length, length, self.width)
        if self.name == "heatgrip":
            stiffness = 3 * layered.rigidity * self.width / length**3
            self.force = max(0, self.free - self.clearance) * stiffness
        for i, (part, rest, sign) in enumerate(self.flexures):
            section = layered
            if self.name == "heatbend" and i == 1:
                section = strip_section(self.slab, 2e9, 185e-6)
            x = rest[:, 0]
            displacement = section.cantilever(x, length, self.width, -self.force)
            slope = section.curvature * x - self.force * x * (2 * length - x) / (
                2 * self.width * section.rigidity
            )
            part.xyz[:, 0] = x * (1 + section.strain) - sign * rest[:, 2] * slope
            part.xyz[:, 2] = rest[:, 2] + sign * displacement
            if i == 0:
                self.tip = displacement[-1]
            else:
                self.other = displacement[-1]

    def measure(self):
        temp = self.slab.temperature
        state = {"heat_J": self.slab.capacity @ (temp - ROOM), "supplied_J": self.input}
        if self.name == "heatbend":
            state.update(
                top_K=temp[-1],
                base_K=temp[0],
                bend_mm=1000 * self.tip,
                uniform_mm=1000 * self.other,
            )
        else:
            state.update(
                finger_K=temp.mean(),
                free_mm=1000 * self.free,
                grip_N=self.force,
                gap_mm=1000 * (0.006 + 2 * (self.clearance - self.tip)),
            )
        return state


class Brake(ThermalBench):
    """Uniform pressure on coaxial brake rings with a remote flywheel."""

    hz = 50
    substeps = 10
    controls = {"brakeheat": ("normal load", 0, 65, "N")}
    inertia = 0.004
    inner, outer = 0.020, 0.032
    radius = (2 / 3) * (outer**3 - inner**3) / (outer**2 - inner**2)
    friction = 0.28

    def __init__(self, name, hz):
        super().__init__(name, hz)
        self.angle = self.peak = self.torque = 0.0
        self.omega = 110.0
        self.slab = Slab(
            [Layer(0.004, 12, 20, 3.6e6), Layer(0.003, 9, 0.65, 1.6e6)],
            np.pi * (self.outer**2 - self.inner**2),
        )
        # Heat generated at the interface enters both half cells in
        # proportion to their conductance to the common surface.
        self.partition = np.array(
            [s.conductivity * s.cells / s.thickness for s in self.slab.layers]
        )
        self.partition /= self.partition.sum()
        self.power = np.zeros_like(self.slab.x)
        self.cylinder("Mount", NAVY, (0, 0, 0.003), 2, 0.036, 0.003)
        self.cylinder("Drive", STEEL, (0, 0, 0.009), 2, 0.032, 0.003)
        self.cylinder("Hub", NAVY, (0, 0, 0.016), 2, 0.015, 0.004)
        self.mark = self.primitive("Index", GOLD, (0.009, 0, 0.021), half=(0.006, 0.002, 0.001))
        self.rotor = self._ring("Rotor", TEAL, 0, 12)
        self._ring("Lining", GOLD, 12, 21)
        for side in (-1, 1):
            x = 0.038 * side
            self.primitive(f"Support {side}", NAVY, (x, 0, 0.011), half=(0.003, 0.006, 0.011))
            self.primitive(
                f"Clamp {side}", RED, (0.032 * side, 0, 0.022), half=(0.009, 0.006, 0.003)
            )

    def _ring(self, label, color, lo, hi):
        segments = 28
        z = self.slab.edges[lo : hi + 1] + 0.012
        theta = np.arange(segments) * 2 * np.pi / segments
        unit = np.column_stack((np.cos(theta), np.sin(theta)))
        xyz = np.zeros((2, len(z), segments, 3))
        xyz[:, :, :, 2] = z[None, :, None]
        xyz[:, :, :, :2] = (
            np.array([self.outer, self.inner])[:, None, None, None] * unit[None, None, :, :]
        )
        side, cell = _sides(len(z), segments)
        size = len(z) * segments
        i = np.arange(segments)
        j = (i + 1) % segments
        cap = np.vstack(
            (np.column_stack((i, i + size, j)), np.column_stack((j, i + size, j + size)))
        )
        faces = np.vstack((side, side[:, ::-1] + size, cap, cap[:, ::-1] + size - segments))
        indices = np.r_[cell, cell, np.zeros(len(cap), int), np.full(len(cap), hi - lo - 1)]
        self.maps[len(self.parts)] = self.slab.temperature[lo:hi], indices
        part = Part(label, color, xyz.reshape(-1, 3), faces)
        self.parts.append(part)
        return part

    def _step(self, u, dt, first):
        self.torque = self.friction * u * self.radius
        deceleration = self.torque / self.inertia
        moving = min(dt, self.omega / deceleration) if deceleration else dt
        delta = (self.omega - 0.5 * deceleration * moving) * moving
        self.angle += delta
        self.omega = max(0.0, self.omega - deceleration * dt)
        if not self.omega:
            self.torque = 0.0
        energy = self.friction * u * self.radius * delta
        self.input += energy
        self.power[11:13] = self.partition * (energy / dt)
        self.slab.step(dt, power=self.power)
        self.peak = max(self.peak, self.slab.temperature[12] - ROOM)

    def _finish(self):
        c, s = np.cos(self.angle), np.sin(self.angle)
        self.mark.position[:2] = (0.009 * c, 0.009 * s)
        self.mark.rotation[:] = self.rotor.rotation[:] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]

    def measure(self):
        s = self.slab
        return {
            "spin_rad_s": self.omega,
            "braking_Nm": self.torque,
            "turns": self.angle / (2 * np.pi),
            "kinetic_J": 0.5 * self.inertia * self.omega**2,
            "friction_J": self.input,
            "heat_J": s.capacity @ (s.temperature - ROOM),
            "rotor_K": s.temperature[11],
            "lining_K": s.temperature[12],
            "lining_rise_K": self.peak,
        }
