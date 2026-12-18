"""Cables in tension, driven loads, floor drag and frictionless guides."""

import numpy as np

from .cable import Cable
from .experiments import BLUE, GOLD, NAVY, RED, STEEL, TEAL, Experiment, Part
from .scene import Fixed


def _tube(x, radius, normal):
    # Each experiment moves in a plane. The same binormal can be used at
    # every sample without introducing mesh flips along the visible jacket.
    tangent = np.gradient(x, axis=0)
    side = np.cross(tangent, normal)
    side /= np.maximum(1.0e-12, np.linalg.norm(side, axis=1, keepdims=True))
    angle = np.arange(8) * np.pi / 4
    offset = np.cos(angle)[None, :, None] * side[:, None] + np.sin(angle)[None, :, None] * normal
    return (x[:, None] + radius * offset).reshape(-1, 3)


def _topology(count):
    i = np.arange(8 * (count - 1))
    j = i // 8 * 8 + (i + 1) % 8
    return np.vstack((np.column_stack((i, i + 8, j)), np.column_stack((j, i + 8, j + 8))))


class CableTrial(Experiment):
    controls = {
        "pulley": ("extra right load", 0, 0.17, "N"),
        "sag": ("center load", 0, 1.3, "N"),
        "tow": ("tow speed", 0, 0.55, "m/s"),
        "pluck": ("pluck force", 0, 1.4, "N"),
        "drape": ("right-end pull", 0, 0.07, "N"),
        "hoist": ("lift speed", 0, 0.4, "m/s"),
        "route": ("anchor speed", 0, 0.45, "m/s"),
        "swing": ("side impulse force", 0, 1.8, "N"),
    }
    hz = 50

    def __init__(self, name, hz):
        super().__init__(name, hz)
        self.ticks = 0
        self.distance = self.anchor_load = self.guide_load = self.support_z = 0.0
        self.guides = []
        self.tags = []
        self.normal = np.array([0.0, 1.0, 0.0])
        self.gravity = (0.0, 0.0, -9.81)
        self.level = -np.inf
        self.drag = 3.0
        if name == "pulley":
            theta = np.linspace(np.pi, 0, 11)
            arc = np.stack(
                [0.056 * np.cos(theta), np.zeros(11), 0.235 + 0.056 * np.sin(theta)], axis=1
            )
            left = np.linspace([-0.056, 0, 0.095], arc[0], 9)[:-1]
            right = np.linspace(arc[-1], [0.056, 0, 0.095], 9)[1:]
            self.line = Cable(np.vstack([left, arc, right]), 0.05, 48, radius=0.004)
            self.guide((0, 0, 0.235), 0.051)
            self.primitive("Support", STEEL, (0, 0.066, 0.125), half=(0.012, 0.012, 0.125))
            self.primitive("Axle", NAVY, (0, 0.033, 0.235), half=(0.012, 0.033, 0.012))
            self.tag(0, "Counterweight", BLUE, mass=0.055)
            self.tag(-1, "Payload", RED, mass=0.055)
        elif name == "drape":
            self.line = Cable(
                np.linspace([-0.22, 0, 0.245], [0.22, 0, 0.245], 31),
                0.06,
                35,
                bending=1.0e-6,
                radius=0.005,
            )
            for x in (-0.088, 0.088):
                self.guide((x, 0, 0.165), 0.036)
                self.primitive(
                    "Post " + str(len(self.guides)),
                    STEEL,
                    (x, 0.044, 0.087),
                    half=(0.009, 0.009, 0.087),
                )
            self.tag(0, "Left weight", TEAL, mass=0.012)
            self.tag(-1, "Right weight", RED, mass=0.012)
        elif name in ("sag", "pluck"):
            h = 0.17
            self.line = Cable(
                np.linspace([-0.155, 0, h], [0.155, 0, h], 25), 0.07, 52, radius=0.004
            )
            if name == "pluck":
                self.line.x[:, 0] *= 1.035
                self.line.targets[:] = self.line.x
                self.gravity = (0.0, 0.0, 0.0)
                self.drag = 0.7
            else:
                self.drag = 20.0
            self.line.pinned[[0, -1]] = True
            for i in (0, -1):
                x = self.line.x[i, 0]
                self.primitive(
                    "Left post" if i == 0 else "Right post",
                    STEEL,
                    (x, 0, h / 2),
                    half=(0.008, 0.012, h / 2),
                )
                self.tag(i, "Left clip" if i == 0 else "Right clip", NAVY, pin=True)
            self.tag(
                12,
                "Payload" if name == "sag" else "Marker",
                RED,
                mass=0.03 if name == "sag" else 0.001,
            )
        elif name in ("tow", "route"):
            self.normal = np.array([0.0, 0.0, 1.0])
            self.level = 0.0
            self.primitive("Work surface", NAVY, (0, 0, -0.006), half=(0.246, 0.159, 0.006))
            if name == "route":
                self.line = Cable(
                    np.linspace([-0.187, -0.09, 0.006], [0.187, -0.09, 0.006], 29),
                    0.07,
                    20,
                    bending=0.000002,
                    radius=0.006,
                )
                self.guide((0, 0, 0.006), 0.04)
                self.tag(0, "Left clamp", TEAL, pin=True)
                self.tag(-1, "Right clamp", TEAL, pin=True)
            else:
                self.line = Cable(
                    np.linspace([-0.195, 0, 0.006], [0.02, 0, 0.006], 17), 0.12, 12, radius=0.006
                )
                self.tag(0, "Trailing load", RED, mass=0.14)
                self.tag(-1, "Tow hook", TEAL, pin=True)
        else:
            self.line = Cable(
                np.linspace([0, 0, 0.242], [0, 0, 0.049], 17), 0.095, 32, radius=0.005
            )
            self.tag(0, "Attachment", TEAL, pin=True)
            self.tag(-1, "Payload", RED, mass=0.065)
            self.primitive("Frame", STEEL, (0, 0.053, 0.19), half=(0.013, 0.013, 0.19))
            if name == "hoist":
                self.carriage = self.primitive(
                    "Hoist carriage", NAVY, (0, 0.03, 0.242), half=(0.022, 0.032, 0.012)
                )
            else:
                self.primitive("Crossbar", NAVY, (0, 0.027, 0.242), half=(0.075, 0.038, 0.009))
            self.drag = 1.0 if name == "swing" else 6.0
        line = self.line
        self.home = line.x.copy()
        line.tension[:] = line.axial * line.strain()
        self.maximum = max(0.0, float(line.tension.max()))
        self.amplitude = 0.0
        self.minimum = line.x[-1, 2]
        self.jacket = Part(
            "Cable",
            GOLD,
            _tube(line.x, line.radius, self.normal),
            _topology(len(line.x)),
            dynamic=True,
        )
        self.parts.append(self.jacket)

    def guide(self, center, radius):
        self.guides.append(Fixed(center, radius=radius))
        self.primitive(f"Guide {len(self.guides)}", TEAL, center, radius=radius)

    def tag(self, index, label, color, *, mass=0.0, pin=False):
        self.line.pinned[index] = pin
        self.line.mass[index] += mass
        position = self.line.x[index]
        if self.level == 0:
            part = self.primitive(label, color, position, half=(0.014, 0.018, 0.006))
        elif pin:
            part = self.primitive(label, color, position, half=(0.013, 0.014, 0.012))
        else:
            part = self.primitive(label, color, position, radius=0.019 if mass > 0.01 else 0.009)
        self.tags.append((index, part))

    def advance(self, u):
        line = self.line
        dt = 0.001
        support = np.zeros_like(line.x)
        reaction = 0.0
        for _ in range(20):
            self.distance += dt * u
            f = -self.drag * line.mass[:, None] * line.v
            if self.name in ("pulley", "drape"):
                f[-1, 2] -= u
            elif self.name == "sag":
                f[12, 2] -= u
            elif self.name == "pluck" and self.ticks < 35:
                f[12, 2] -= u
            elif self.name == "swing" and self.ticks < 50:
                f[-1, 0] += u
            elif self.name == "hoist":
                line.targets[0, 2] = self.home[0, 2] + min(0.12, self.distance)
            elif self.name == "route":
                line.targets[[0, -1], 1] = -0.09 + min(0.194, self.distance)
            elif self.name == "tow":
                line.targets[-1, 0] = self.home[-1, 0] + min(0.205, self.distance)
            support += line.step(
                dt,
                forces=f,
                iterations=30,
                gravity=self.gravity,
                floor=self.level,
                guides=self.guides,
                friction=0.35,
            )
            reaction += np.linalg.norm(line.guide_impulses, axis=1).sum()
            self.ticks += 1
            self.maximum = max(self.maximum, float(line.tension.max()))
            self.minimum = min(self.minimum, line.x[-1, 2])
            if self.name == "pluck":
                self.amplitude = max(self.amplitude, abs(self.home[12, 2] - line.x[12, 2]))
        if self.name == "hoist":
            self.carriage.position[2] = line.x[0, 2]
        self.anchor_load = np.linalg.norm(support, axis=1).sum() * self.hz
        self.support_z = -support[:, 2].sum() * self.hz
        self.guide_load = reaction * self.hz
        self.jacket.xyz = _tube(line.x, line.radius, self.normal)
        for i, part in self.tags:
            part.position[:] = line.x[i]

    def measure(self):
        line = self.line
        result = {
            "tension_N": max(0.0, line.tension.max()),
            "peak_tension_N": self.maximum,
            "strain_pct": 100 * line.strain().max(),
            "energy_mJ": line.energy() * 1000,
        }
        if line.pinned.any():
            result["anchor_N"] = self.anchor_load
            if self.level != 0:
                result["support_N"] = self.support_z
        if self.guides:
            result["guide_N"] = self.guide_load
        x, _, z = line.x.T
        if self.name in ("pulley", "drape"):
            result.update(
                left_mm=z[0] * 1000, right_mm=z[-1] * 1000, imbalance_mm=(z[0] - z[-1]) * 1000
            )
        elif self.name in ("sag", "pluck"):
            result.update(sag_mm=(self.home[12, 2] - z[12]) * 1000, vertical_m_s=line.v[12, 2])
        elif self.name == "tow":
            result["tow_mm"] = 1000 * (x[0] - self.home[0, 0])
        elif self.name == "route":
            result["bend_mm"] = 1000 * (line.x[0, 1] - line.x[len(x) // 2, 1])
        else:
            result.update(payload_mm=z[-1] * 1000, offset_mm=x[-1] * 1000)
        if self.name == "drape":
            result["minimum_mm"] = self.minimum * 1000
        if self.name == "pluck":
            result["amplitude_mm"] = self.amplitude * 1000
        return result
